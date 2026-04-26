"""Batch decode helper for converting model output tokens back to strings."""

from __future__ import annotations

from anpr.tokenizer import PlateTokenizer


def decode_batch(token_sequences, tokenizer: PlateTokenizer) -> list[str]:
    """Decode every row of *token_sequences* into a plate string."""
    return [tokenizer.decode(seq) for seq in token_sequences]
