"""Loss functions for sequence-to-sequence plate recognition."""

from __future__ import annotations

import torch
from torch import nn


def cross_entropy_sequence_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_id: int,
) -> torch.Tensor:
    """Standard cross-entropy loss ignoring padding positions.

    *logits* shape: ``[B, T-1, V]``; *targets* shape: ``[B, T]``.
    The target is shifted by one so position 0 is the first output token.
    """
    expected_output = targets[:, 1:]
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    return criterion(logits.reshape(-1, logits.size(-1)), expected_output.reshape(-1))


def ctc_sequence_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    target_lengths: torch.Tensor,
    blank_id: int,
) -> torch.Tensor:
    """CTC loss wrapper expecting *logits* in ``[T, B, V]`` layout."""
    log_probabilities = logits.log_softmax(dim=-1)
    seq_lengths = torch.full(
        size=(log_probabilities.size(1),),
        fill_value=log_probabilities.size(0),
        dtype=torch.long,
        device=log_probabilities.device,
    )
    criterion = nn.CTCLoss(blank=blank_id, zero_infinity=True)
    return criterion(log_probabilities, targets, seq_lengths, target_lengths)
