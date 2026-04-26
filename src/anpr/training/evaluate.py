"""Model evaluation on a held-out split with detailed diagnostic output."""

from __future__ import annotations

from pathlib import Path

import torch

from anpr.config import AppConfig
from anpr.data.dataset import build_dataloader
from anpr.models.anpr_model import ANPRModel
from anpr.tokenizer import PlateTokenizer
from anpr.training.metrics import character_accuracy, full_plate_accuracy, advanced_metrics


def evaluate_model(
    settings: AppConfig,
    split: str = "test",
    csv_override: Path | None = None,
) -> dict[str, float]:
    """Load a trained checkpoint and compute recognition metrics on *split*."""
    tok = PlateTokenizer(settings.character_set)

    data_loader = build_dataloader(
        csv_path=csv_override or (settings.output_dir / "splits" / f"{split}.csv"),
        tokenizer=tok,
        image_size=settings.input_resolution,
        max_label_length=settings.sequence_max_len,
        training=False,
        batch_size=settings.samples_per_batch,
        num_workers=settings.loader_workers,
    )

    saved_state = torch.load(settings.weights_path, map_location=settings.compute_device)

    net = ANPRModel(
        vocab_size=tok.vocab_size,
        max_label_length=settings.sequence_max_len,
        sos_id=tok.sos_id,
        eos_id=tok.eos_id,
    ).to(settings.compute_device)
    net.load_state_dict(saved_state["model_state"])
    net.eval()

    predicted: list[str] = []
    ground_truth: list[str] = []

    with torch.no_grad():
        for sample_batch in data_loader:
            pixel_data = sample_batch["image"].to(settings.compute_device)
            decoded_tokens = net.greedy_decode(pixel_data)
            predicted.extend(tok.decode(row) for row in decoded_tokens)
            ground_truth.extend(sample_batch["label_text"])

    print("\n--- Evaluation Prediction Samples ---")
    exact_matches = 0
    for i, (pred_str, true_str) in enumerate(zip(predicted, ground_truth)):
        if i < 10:  # Print first 10
            outcome = "SUCCESS" if pred_str == true_str else "FAIL"
            print(f"Sample {i+1} | Ground Truth: {true_str:10} | Prediction: {pred_str:10} | {outcome}")
        if pred_str == true_str:
            exact_matches += 1
    print(f"Total Exact Matches: {exact_matches} / {len(ground_truth)}")
    print("-------------------------------------\n")

    extra = advanced_metrics(predicted, ground_truth)

    result = {
        "character_accuracy": character_accuracy(predicted, ground_truth),
        "full_plate_accuracy": full_plate_accuracy(predicted, ground_truth),
        **extra,
    }
    return result
