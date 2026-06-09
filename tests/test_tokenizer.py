"""Tests for tokenizer."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tokenizer import (
    ByteLevelBPETokenizer,
    WHITESPACE_SPLITTER,
    bytes_to_unicode,
    train,
)


# ---------------------------------------------------------------------------
# bytes_to_unicode
# ---------------------------------------------------------------------------

def test_bytes_to_unicode_length():
    b2u = bytes_to_unicode()
    assert len(b2u) == 256


def test_bytes_to_unicode_printable():
    b2u = bytes_to_unicode()
    # Printable ASCII '!' (byte 33) maps to itself
    assert b2u[33] == "!"
    # Latin-1 '¡' (byte 161) maps to itself
    assert b2u[161] == "¡"


def test_bytes_to_unicode_shifted():
    b2u = bytes_to_unicode()
    # Byte 0 is not in the initial printable set, so it gets shifted >= chr(256)
    assert ord(b2u[0]) >= 256


def test_bytes_to_unicode_roundtrip():
    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}
    for byte in range(256):
        assert u2b[b2u[byte]] == byte


# ---------------------------------------------------------------------------
# WHITESPACE_SPLITTER
# ---------------------------------------------------------------------------

def test_splitter_basic():
    tokens = WHITESPACE_SPLITTER.findall("Hello, world!")
    assert len(tokens) == 4


def test_splitter_contraction():
    tokens = WHITESPACE_SPLITTER.findall("don't")
    # GPT-2 style splits contractions: "don't" → ["don", "'t"]
    assert len(tokens) == 2
    assert "'t" in tokens


def test_splitter_numbers():
    tokens = WHITESPACE_SPLITTER.findall("42 is the answer")
    assert "42" in tokens or " 42" in tokens


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------

def test_train_minimal():
    data = ["Hello world", "Hello there"]
    vocab, merges = train(data, vocab_size=258, special_tokens=["[EOS]"])
    assert len(vocab) == 258
    assert "[EOS]" in vocab
    assert len(merges) == 1  # one merge beyond the 256 base bytes + 1 special


def test_train_vocab_too_small():
    import pytest
    with pytest.raises(ValueError, match="Vocab size can't be less than 256"):
        train(["test"], vocab_size=128)


def test_train_no_special_tokens():
    data = ["Hello world"]
    vocab, merges = train(data, vocab_size=258, special_tokens=[])
    assert len(vocab) == 258


# ---------------------------------------------------------------------------
# ByteLevelBPETokenizer
# ---------------------------------------------------------------------------

@pytest.fixture
def tiny_tokenizer():
    data = ["Hello world", "Hello there", "General Kenobi"]
    vocab, merges = train(data, vocab_size=260, special_tokens=["[EOS]"])
    return ByteLevelBPETokenizer(vocab, merges)


def test_encode_decode_roundtrip(tiny_tokenizer):
    tok = tiny_tokenizer
    text = "Hello world"
    ids = tok.encode(text)
    decoded = tok.decode(ids)
    assert decoded == text


def test_encode_add_eos(tiny_tokenizer):
    tok = tiny_tokenizer
    ids_with = tok.encode("Hello", add_eos_token=True)
    ids_without = tok.encode("Hello", add_eos_token=False)
    assert len(ids_with) == len(ids_without) + 1
    assert ids_with[-1] == tok.eos_token_id


def test_decode_strips_eos(tiny_tokenizer):
    tok = tiny_tokenizer
    ids = tok.encode("Hello", add_eos_token=True)
    decoded = tok.decode(ids)
    assert decoded == "Hello"  # EOS should be stripped, not rendered


def test_bpe_merges_ordered(tiny_tokenizer):
    tok = tiny_tokenizer
    # merдges should be in priority order
    for i, pair in enumerate(tok.merges):
        assert tok.bpe_ranks[pair] == i


def test_missing_eos_raises():
    import pytest
    with pytest.raises(ValueError, match="There is no EOS token in vocab"):
        ByteLevelBPETokenizer({"a": 0, "b": 1}, [], eos_token="[EOS]")
