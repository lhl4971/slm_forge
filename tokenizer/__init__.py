"""
tokenizer — Byte-level BPE tokenizer.

Components
----------
- ``train()`` — train a BPE tokenizer from scratch.
- ``ByteLevelBPETokenizer`` — encode / decode / save / load.
- ``bytes_to_unicode()``, ``WHITESPACE_SPLITTER`` — lower-level utilities.
"""

from .bpe_tokenizer import ByteLevelBPETokenizer
from .trainer import train
from .utils import WHITESPACE_SPLITTER, bytes_to_unicode

__all__ = [
    "ByteLevelBPETokenizer",
    "WHITESPACE_SPLITTER",
    "bytes_to_unicode",
    "train",
]
