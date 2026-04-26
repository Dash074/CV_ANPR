"""Recognition accuracy metrics at character and plate level."""

from __future__ import annotations


def character_accuracy(predicted: list[str], ground_truth: list[str]) -> float:
    """Fraction of characters that match position-wise across all samples."""
    total = 0
    matched = 0

    for pred, truth in zip(predicted, ground_truth):
        shorter = min(len(pred), len(truth))
        matched += sum(1 for pos in range(shorter) if pred[pos] == truth[pos])
        total += len(truth)

    return matched / total if total else 0.0


def full_plate_accuracy(predicted: list[str], ground_truth: list[str]) -> float:
    """Fraction of plates that are recognised exactly."""
    if not ground_truth:
        return 0.0
    exact = sum(1 for p, g in zip(predicted, ground_truth) if p == g)
    return exact / len(ground_truth)


def advanced_metrics(predicted: list[str], ground_truth: list[str]) -> dict[str, float]:
    """Per-character precision, recall, and F1 using sklearn if available."""
    try:
        from sklearn.metrics import precision_score, recall_score, f1_score

        all_true: list[str] = []
        all_pred: list[str] = []
        for p, g in zip(predicted, ground_truth):
            longest = max(len(p), len(g))
            p_padded = p.ljust(longest, '_')
            g_padded = g.ljust(longest, '_')
            all_true.extend(list(g_padded))
            all_pred.extend(list(p_padded))

        return {
            "precision": float(precision_score(all_true, all_pred, average='macro', zero_division=0)),
            "recall": float(recall_score(all_true, all_pred, average='macro', zero_division=0)),
            "f1_score": float(f1_score(all_true, all_pred, average='macro', zero_division=0)),
        }
    except ImportError:
        return {"precision": 0.0, "recall": 0.0, "f1_score": 0.0}
