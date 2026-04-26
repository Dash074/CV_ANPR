"""Training loop with cosine LR schedule, warmup, gradient clipping, and early stopping."""

from __future__ import annotations

import logging
import math

import torch
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from anpr.config import AppConfig
from anpr.data.dataset import build_dataloader
from anpr.models.anpr_model import ANPRModel
from anpr.tokenizer import PlateTokenizer
from anpr.training.losses import cross_entropy_sequence_loss
from anpr.training.metrics import character_accuracy, full_plate_accuracy
from anpr.utils.io import ensure_dir, write_jsonl

log = logging.getLogger(__name__)


def train_model(
    settings: AppConfig,
    epochs: int = 30,
    lr: float = 5e-4,
    patience: int = 7,
    max_grad_norm: float = 1.0,
    warmup_epochs: int = 3,
    resume: bool = False,
) -> None:
    """Execute the full training run with validation after every epoch.

    Features linear LR warmup, cosine annealing, gradient clipping, and
    early stopping based on full-plate accuracy improvement.
    """
    tok = PlateTokenizer(settings.character_set)

    training_loader = build_dataloader(
        csv_path=settings.output_dir / "splits" / "train.csv",
        tokenizer=tok,
        image_size=settings.input_resolution,
        max_label_length=settings.sequence_max_len,
        training=True,
        batch_size=settings.samples_per_batch,
        num_workers=settings.loader_workers,
    )
    validation_loader = build_dataloader(
        csv_path=settings.output_dir / "splits" / "val.csv",
        tokenizer=tok,
        image_size=settings.input_resolution,
        max_label_length=settings.sequence_max_len,
        training=False,
        batch_size=settings.samples_per_batch,
        num_workers=settings.loader_workers,
    )

    hw = torch.device(settings.compute_device)
    net = ANPRModel(
        vocab_size=tok.vocab_size,
        max_label_length=settings.sequence_max_len,
        sos_id=tok.sos_id,
        eos_id=tok.eos_id,
    ).to(hw)

    if resume and settings.weights_path.exists():
        print(f"Resuming from checkpoint: {settings.weights_path}")
        saved = torch.load(settings.weights_path, map_location=hw)
        net.load_state_dict(saved["model_state"])

    opt = optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)

    # Cosine schedule activates after the warmup phase
    lr_scheduler = CosineAnnealingLR(opt, T_max=max(1, epochs - warmup_epochs), eta_min=1e-6)

    top_full_acc = -1.0
    top_char_acc = -1.0
    stall_counter = 0
    ckpt_dir = ensure_dir(settings.weights_path.parent)
    _ = ckpt_dir
    metrics_log = settings.log_dir / "train_metrics.jsonl"

    print(f"Training for up to {epochs} epochs | patience={patience} | device={hw}")
    print(f"Backbone: ResNet18 (pretrained) | Transformer decoder | lr={lr}")

    for epoch_num in range(1, epochs + 1):
        # ── Linear warmup phase ──
        if epoch_num <= warmup_epochs:
            scale = epoch_num / warmup_epochs
            for group in opt.param_groups:
                group["lr"] = lr * scale

        net.train()
        cumulative_loss = 0.0
        batch_count = 0

        for sample in training_loader:
            pixels = sample["image"].to(hw)
            targets = sample["label"].to(hw)

            output_logits = net(pixels, targets)
            loss_val = cross_entropy_sequence_loss(output_logits, targets, tok.pad_id)

            opt.zero_grad(set_to_none=True)
            loss_val.backward()

            # Clip gradients to prevent training instabilities
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=max_grad_norm)

            opt.step()
            cumulative_loss += float(loss_val.item())
            batch_count += 1

        mean_loss = cumulative_loss / max(1, batch_count)

        # Step the cosine scheduler after warmup completes
        if epoch_num > warmup_epochs:
            lr_scheduler.step()

        active_lr = opt.param_groups[0]["lr"]

        # ── Validation ──
        net.eval()
        predicted: list[str] = []
        ground_truth: list[str] = []

        with torch.no_grad():
            for sample in validation_loader:
                pixels = sample["image"].to(hw)
                decoded = net.greedy_decode(pixels)
                predicted.extend(tok.decode(row) for row in decoded)
                ground_truth.extend(sample["label_text"])

        c_acc = character_accuracy(predicted, ground_truth)
        f_acc = full_plate_accuracy(predicted, ground_truth)

        got_better = False
        if f_acc > top_full_acc:
            got_better = True
            top_full_acc = f_acc
            top_char_acc = c_acc
        elif f_acc == top_full_acc and c_acc > top_char_acc:
            got_better = True
            top_char_acc = c_acc

        if got_better:
            stall_counter = 0
            torch.save(
                {
                    "model_state": net.state_dict(),
                    "tokenizer_charset": settings.character_set,
                    "max_label_length": settings.sequence_max_len,
                    "epoch": epoch_num,
                },
                settings.weights_path,
            )
        else:
            stall_counter += 1

        row = {
            "epoch": epoch_num,
            "train_loss": round(mean_loss, 5),
            "val_char_acc": round(c_acc, 5),
            "val_full_acc": round(f_acc, 5),
            "best_val_full_acc": round(top_full_acc, 5),
            "lr": round(active_lr, 8),
        }
        log.info(row)
        write_jsonl(metrics_log, row)

        print(
            f"Epoch {epoch_num:3d}/{epochs} | loss={mean_loss:.4f} | "
            f"char_acc={c_acc:.4f} | full_acc={f_acc:.4f} | "
            f"best_full={top_full_acc:.4f} | best_char={top_char_acc:.4f} | lr={active_lr:.2e}"
            + (" ✓ saved" if got_better else f" (patience {stall_counter}/{patience})")
        )

        # ── Early-stopping check ──
        if stall_counter >= patience:
            print(f"Early stopping triggered at epoch {epoch_num} (no improvement for {patience} epochs).")
            break

    print(f"\nTraining complete. Best full plate accuracy: {top_full_acc:.4f} | Best char accuracy: {top_char_acc:.4f}")
    print(f"Checkpoint saved to: {settings.weights_path}")
