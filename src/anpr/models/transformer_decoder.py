"""Transformer-based autoregressive text decoder with sinusoidal positions."""

from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalPositionEncoder(nn.Module):
    """Adds fixed sinusoidal position embeddings to token representations."""

    def __init__(self, d_model: int, max_len: int = 500) -> None:
        super().__init__()
        pos_table = torch.zeros(max_len, d_model)
        positions = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        angular_freq = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pos_table[:, 0::2] = torch.sin(positions * angular_freq)
        pos_table[:, 1::2] = torch.cos(positions * angular_freq)
        self.register_buffer("pos_table", pos_table.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pos_table[:, : x.size(1), :]


class TransformerTextDecoder(nn.Module):
    """Cross-attention decoder that generates characters conditioned on visual features."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 3,
        max_len: int = 32,
    ) -> None:
        super().__init__()
        self.token_embeddings = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = SinusoidalPositionEncoder(d_model=d_model, max_len=max_len)
        single_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            batch_first=True,
            dropout=0.1,
        )
        self.transformer_stack = nn.TransformerDecoder(single_layer, num_layers=num_layers)
        self.output_projection = nn.Linear(d_model, vocab_size)

    def forward(self, tgt_tokens: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """Decode *tgt_tokens* attending to *memory* (encoder output)."""
        embedded = self.token_embeddings(tgt_tokens)
        embedded = self.pos_encoder(embedded)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            tgt_tokens.size(1), device=tgt_tokens.device,
        )
        decoded = self.transformer_stack(tgt=embedded, memory=memory, tgt_mask=causal_mask)
        logits = self.output_projection(decoded)
        return logits
