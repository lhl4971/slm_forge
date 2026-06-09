"""Byte-level encoding utilities for BPE tokenizer."""

import regex as re

# Regex pattern for whitespace-aware word splitting (GPT-2 style).
# Splits on contractions, letters, numbers, punctuation, and whitespace boundaries.
WHITESPACE_SPLITTER = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


def bytes_to_unicode() -> dict[int, str]:
    """Build a mapping from byte values (0-255) to unicode strings.

    The original GPT-2 scheme maps printable ASCII and Latin-1 bytes to
    themselves, and shifts the remaining bytes by +256 to visually
    unobjectionable unicode codepoints.

    Returns:
        A dict ``{byte_value: unicode_string}`` for all 256 bytes.
    """
    initial_bytes = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    initial_chars = [chr(it) for it in initial_bytes]
    n = 0
    for byte in range(2**8):
        if byte not in initial_bytes:
            initial_bytes.append(byte)
            initial_chars.append(chr(2**8 + n))
            n += 1
    return dict(sorted(zip(initial_bytes, initial_chars)))
