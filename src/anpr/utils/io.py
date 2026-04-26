"""File-system and serialisation helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def ensure_dir(directory: Path) -> Path:
    """Create *directory* (and parents) if it does not already exist."""
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_jsonl(filepath: Path, record: dict[str, Any]) -> None:
    """Append a single JSON object as one line to *filepath*."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
