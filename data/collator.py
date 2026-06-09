"""Collation functions for variable-length token sequences."""

from functools import partial

import torch
from torch import Tensor
from torch.utils.data import DataLoader


def data_collator(
    tokenized_sequences: list[list[int]],
    pad_token_id: int,
    max_seq_len: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Pad a batch of token sequences to the same length.

    Sequences longer than *max_seq_len* are truncated.

    Args:
        tokenized_sequences: List of token-id lists.
        pad_token_id: Id used for padding.
        max_seq_len: Maximum sequence length (default: longest in batch).

    Returns:
        ``(input_ids, attention_mask)`` both shaped ``[batch, seq_len]``.
    """
    batch_size = len(tokenized_sequences)
    max_batch_seq_len = min(
        max_seq_len or float("inf"),
        max(len(it) for it in tokenized_sequences),
    )
    max_batch_seq_len = int(max_batch_seq_len)

    input_ids = torch.full((batch_size, max_batch_seq_len), pad_token_id)
    attention_mask = torch.zeros((batch_size, max_batch_seq_len))

    for i, tok_seq in enumerate(tokenized_sequences):
        cur_len = min(len(tok_seq), max_batch_seq_len)
        input_ids[i, :cur_len] = torch.tensor(tok_seq[:cur_len])
        attention_mask[i, :cur_len] = 1

    return input_ids, attention_mask


def create_dataloader(
    dataset: torch.utils.data.Dataset,
    pad_token_id: int,
    max_seq_len: int,
    batch_size: int,
    is_train: bool,
) -> DataLoader:
    """Convenience factory for a :class:`DataLoader` with padding collation.

    Args:
        dataset: PyTorch ``Dataset`` returning token-id lists.
        pad_token_id: Id used for padding sequences.
        max_seq_len: Maximum sequence length for truncation.
        batch_size: Batch size.
        is_train: If ``True``, shuffle and drop the last incomplete batch.

    Returns:
        DataLoader that yields ``(input_ids, attention_mask)`` batches.
    """
    collate_fn = partial(
        data_collator, pad_token_id=pad_token_id, max_seq_len=max_seq_len
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        drop_last=is_train,
        collate_fn=collate_fn,
        pin_memory=True,
    )
