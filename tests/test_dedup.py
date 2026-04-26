from anpr.analytics.dedup import find_duplicates


def test_find_duplicates() -> None:
    """Near-duplicate plates within edit distance 1 should be detected."""
    plate_list = ["KA01AB1234", "KA01AB1235", "MH12XY0001"]
    matches = find_duplicates(plate_list, max_distance=1)
    assert any(m[0] == "KA01AB1234" and m[1] == "KA01AB1235" for m in matches)
