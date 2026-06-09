"""Text dataset for language modelling: encodes texts on-the-fly."""

import torch


class TextDataset(torch.utils.data.Dataset):
    """Dataset wrapping a list of strings, tokenizing on ``__getitem__``.

    Args:
        texts: List of raw text strings.
        tokenizer: A tokeniser with an ``encode(text) -> list[int]`` method.
    """

    def __init__(self, texts: list[str], tokenizer):
        self.texts = texts
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> list[int]:
        texts = self.texts[idx]
        tokenized_sequence = self.tokenizer.encode(texts)
        return tokenized_sequence
