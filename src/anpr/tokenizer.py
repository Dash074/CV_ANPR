"""Character-level tokenizer for licence plate strings."""

from __future__ import annotations

from dataclasses import dataclass

import torch


# Special control tokens used for sequence boundaries and unknowns
TOKEN_PAD = "<PAD>"
TOKEN_START = "<SOS>"
TOKEN_END = "<EOS>"
TOKEN_UNKNOWN = "<UNK>"


@dataclass
class PlateTokenizer:
    """Maps individual characters to integer indices and back.

    Automatically constructs a vocabulary from *charset* plus four
    reserved control tokens.
    """

    charset: str

    def __post_init__(self) -> None:
        ordered_chars = sorted(set(self.charset))
        self.idx_to_token = [TOKEN_PAD, TOKEN_START, TOKEN_END, TOKEN_UNKNOWN] + ordered_chars
        self.token_to_idx = {tok: pos for pos, tok in enumerate(self.idx_to_token)}

        self.pad_id = self.token_to_idx[TOKEN_PAD]
        self.sos_id = self.token_to_idx[TOKEN_START]
        self.eos_id = self.token_to_idx[TOKEN_END]
        self.unk_id = self.token_to_idx[TOKEN_UNKNOWN]

    @property
    def vocab_size(self) -> int:
        """Total number of tokens including specials."""
        return len(self.idx_to_token)

    def encode(self, text: str, max_length: int) -> torch.Tensor:
        """Convert a plate string into a padded integer tensor."""
        ids = [self.sos_id]
        for character in text.upper().strip():
            ids.append(self.token_to_idx.get(character, self.unk_id))
        ids.append(self.eos_id)

        # Truncate if necessary, keeping the end-of-sequence marker
        if len(ids) > max_length:
            ids = ids[: max_length - 1] + [self.eos_id]

        # Right-pad with the padding token
        while len(ids) < max_length:
            ids.append(self.pad_id)

        return torch.tensor(ids, dtype=torch.long)

    def decode(self, indices: list[int] | torch.Tensor) -> str:
        """Reconstruct a plate string from a sequence of token indices."""
        if isinstance(indices, torch.Tensor):
            indices = indices.detach().cpu().tolist()

        result: list[str] = []
        for token_id in indices:
            symbol = self.idx_to_token[token_id]
            if symbol in {TOKEN_PAD, TOKEN_START}:
                continue
            if symbol == TOKEN_END:
                break
            result.append(symbol)
        return "".join(result)
