from anpr.training.metrics import character_accuracy, full_plate_accuracy


def test_metrics() -> None:
    """Smoke test for character-level and full-plate accuracy functions."""
    predictions = ["AB12", "XYZ9"]
    expectations = ["AB12", "XY99"]
    assert full_plate_accuracy(predictions, expectations) == 0.5
    assert 0.0 <= character_accuracy(predictions, expectations) <= 1.0
