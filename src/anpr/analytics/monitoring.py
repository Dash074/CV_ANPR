"""Operational monitoring: latency statistics and distribution drift."""

from __future__ import annotations

from collections import Counter
import math


class LatencyTracker:
    """Accumulates timing measurements and computes summary statistics."""

    def __init__(self) -> None:
        self.values: list[float] = []

    def add(self, seconds: float) -> None:
        """Record a single latency observation (in seconds)."""
        self.values.append(seconds)

    def summary(self) -> dict[str, float]:
        """Return count, mean (ms), and 95th-percentile (ms)."""
        if not self.values:
            return {"count": 0.0, "mean_ms": 0.0, "p95_ms": 0.0}

        ordered = sorted(self.values)
        n = len(ordered)
        avg_ms = (sum(ordered) / n) * 1000.0
        idx_p95 = min(n - 1, int(0.95 * n))
        p95_val = ordered[idx_p95] * 1000.0
        return {"count": float(n), "mean_ms": avg_ms, "p95_ms": p95_val}


def _build_probability_map(tokens: list[str]) -> dict[str, float]:
    """Convert a list of string tokens into a normalised frequency distribution."""
    if not tokens:
        return {}
    freq = Counter(tokens)
    total = sum(freq.values())
    return {token: count / total for token, count in freq.items()}


def js_divergence(reference: list[str], current: list[str]) -> float:
    """Jensen–Shannon divergence between two categorical distributions.

    A value near 0 indicates no drift; values approaching 1 signal
    significant distributional shift.
    """
    dist_p = _build_probability_map(reference)
    dist_q = _build_probability_map(current)
    all_keys = set(dist_p) | set(dist_q)
    if not all_keys:
        return 0.0

    midpoint = {k: 0.5 * dist_p.get(k, 0.0) + 0.5 * dist_q.get(k, 0.0) for k in all_keys}

    def _kl_term(src: dict[str, float], tgt: dict[str, float]) -> float:
        accumulator = 0.0
        for k in all_keys:
            p_val = src.get(k, 0.0)
            q_val = tgt.get(k, 0.0)
            if p_val > 0 and q_val > 0:
                accumulator += p_val * math.log(p_val / q_val, 2)
        return accumulator

    return 0.5 * _kl_term(dist_p, midpoint) + 0.5 * _kl_term(dist_q, midpoint)
