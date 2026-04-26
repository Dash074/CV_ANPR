"""Top-level ANPR model: CNN encoder + Transformer decoder for plate text."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from anpr.models.cnn_backbone import CNNBackbone
from anpr.models.transformer_decoder import TransformerTextDecoder


class ANPRModel(nn.Module):
    """Vision-to-sequence model that reads characters from a plate image."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        max_label_length: int = 16,
        sos_id: int = 1,
        eos_id: int = 2,
    ) -> None:
        super().__init__()
        self.visual_encoder = CNNBackbone(out_dim=d_model)
        self.text_decoder = TransformerTextDecoder(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=8,
            num_layers=3,
            max_len=max_label_length,
        )
        self.max_label_length = max_label_length
        self.sos_id = sos_id
        self.eos_id = eos_id

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """Extract spatial features and reshape into a sequence for the decoder."""
        feature_map = self.visual_encoder(image)
        b, c, h, w = feature_map.shape
        flattened = feature_map.view(b, c, h * w).permute(0, 2, 1)
        return flattened

    def forward(self, image: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Teacher-forced forward pass (training mode)."""
        encoded = self.encode_image(image)
        shifted_input = target[:, :-1]
        return self.text_decoder(shifted_input, encoded)

    @torch.no_grad()
    def greedy_decode(self, image: torch.Tensor) -> torch.Tensor:
        """Auto-regressive greedy decoding (inference mode)."""
        encoded = self.encode_image(image)
        n_samples = image.size(0)
        generated = torch.full(
            (n_samples, 1),
            fill_value=self.sos_id,
            dtype=torch.long,
            device=image.device,
        )

        for _ in range(self.max_label_length - 1):
            logit_seq = self.text_decoder(generated, encoded)
            next_tok = logit_seq[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_tok], dim=1)

            if (next_tok == self.eos_id).all():
                break

        return generated

    @torch.no_grad()
    def greedy_decode_with_confidence(
        self, image: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Greedy decoding that also returns a per-sample confidence score.

        Confidence is the arithmetic mean of the peak softmax probability at
        each decoding step.
        """
        encoded = self.encode_image(image)
        n_samples = image.size(0)
        generated = torch.full(
            (n_samples, 1),
            fill_value=self.sos_id,
            dtype=torch.long,
            device=image.device,
        )

        per_step_conf: list[torch.Tensor] = []

        for _ in range(self.max_label_length - 1):
            logit_seq = self.text_decoder(generated, encoded)
            prob_dist = F.softmax(logit_seq[:, -1, :], dim=-1)
            peak_prob, next_tok = prob_dist.max(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_tok], dim=1)
            per_step_conf.append(peak_prob.squeeze(-1))

            if (next_tok == self.eos_id).all():
                break

        if per_step_conf:
            overall_conf = torch.stack(per_step_conf, dim=1).mean(dim=1)
        else:
            overall_conf = torch.zeros((n_samples,), device=image.device)

        return generated, overall_conf
