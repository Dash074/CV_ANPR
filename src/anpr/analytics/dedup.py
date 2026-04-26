"""Duplicate plate detection using hashing and edit-distance approaches."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone


# ── Hash-based exact duplicate identification ──────────────────────────

def plate_hash(plate_string: str) -> str:
    """Produce a truncated SHA-256 fingerprint for a normalised plate."""
    normalised = plate_string.upper().encode()
    return hashlib.sha256(normalised).hexdigest()[:16]


def find_exact_duplicates(plates: list[str]) -> dict[str, list[int]]:
    """Cluster identical plate texts by position.

    Only groups with two or more occurrences are returned.
    """
    occurrence_map: dict[str, list[int]] = {}
    for position, plate in enumerate(plates):
        canonical = plate.upper()
        occurrence_map.setdefault(canonical, []).append(position)
    return {text: positions for text, positions in occurrence_map.items() if len(positions) > 1}


# ── Levenshtein (edit-distance) fuzzy duplicate finder ─────────────────

def _compute_edit_distance(first: str, second: str) -> int:
    """Classic dynamic-programming Levenshtein distance."""
    if first == second:
        return 0
    if not first:
        return len(second)
    if not second:
        return len(first)

    previous_row = list(range(len(second) + 1))
    for row_idx, char_a in enumerate(first, start=1):
        current_row = [row_idx]
        for col_idx, char_b in enumerate(second, start=1):
            cost_insert = current_row[col_idx - 1] + 1
            cost_delete = previous_row[col_idx] + 1
            cost_substitute = previous_row[col_idx - 1] + (0 if char_a == char_b else 1)
            current_row.append(min(cost_insert, cost_delete, cost_substitute))
        previous_row = current_row
    return previous_row[-1]


def find_duplicates(plates: list[str], max_distance: int = 1) -> list[tuple[str, str, int]]:
    """Identify plate pairs whose edit distance does not exceed *max_distance*.

    Useful for catching OCR near-misses such as ``MH12AB1234`` vs ``MH12AB1235``.
    For bit-exact matches use :func:`find_exact_duplicates` instead.
    """
    matched_pairs: list[tuple[str, str, int]] = []
    for i in range(len(plates)):
        for j in range(i + 1, len(plates)):
            dist = _compute_edit_distance(plates[i], plates[j])
            if dist <= max_distance:
                matched_pairs.append((plates[i], plates[j], dist))
    return matched_pairs


# ── Timestamped detection logging ──────────────────────────────────────

def log_detection(
    plate_string: str,
    zone: str = "Unknown",
    records: list[dict] | None = None,
) -> dict:
    """Create a timestamped record for a recognised plate.

    Optionally appends the record to *records* if a mutable list is provided.
    """
    entry = {
        "plate": plate_string.upper(),
        "zone": zone,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hash": plate_hash(plate_string),
    }
    if records is not None:
        records.append(entry)
    return entry
