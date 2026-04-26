from anpr.tokenizer import PlateTokenizer


def test_tokenizer_roundtrip() -> None:
    """Encoding then decoding should reproduce the original plate string."""
    tok = PlateTokenizer("ABC123")
    encoded = tok.encode("AB12", max_length=8)
    decoded = tok.decode(encoded)
    assert decoded == "AB12"
