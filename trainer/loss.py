"""Cross-entropy loss for causal language modelling with padding masking."""

import torch
import torch.nn as nn
from torch import Tensor


def cross_entropy_loss(
    input_ids: Tensor, attention_mask: Tensor, logits: Tensor
) -> Tensor:
    """Masked cross-entropy loss for a causal language model.

    Shifts the sequence by one position (predict token *i* from tokens
    ``< i``), flattens, and averages only over non-padding positions.

    Args:
        input_ids: Ground-truth token ids ``[batch, seq_len]``.
        attention_mask: 1 for real tokens, 0 for padding ``[batch, seq_len]``.
        logits: Predicted logits ``[batch, seq_len, vocab_size]``.

    Returns:
        Scalar loss.
    """
    # Shift by one so that position i predicts token i+1
    targets = input_ids[:, 1:].contiguous()
    logits = logits[:, :-1, :].contiguous()
    mask = attention_mask[:, 1:].contiguous()

    # Flatten
    logits_flat = logits.view(-1, logits.shape[-1])
    targets_flat = targets.view(-1)
    mask_flat = mask.view(-1)

    criterion = nn.CrossEntropyLoss(reduction="none")
    loss = criterion(logits_flat, targets_flat)

    # Zero-out padding positions
    loss = loss * mask_flat
    return loss.sum() / mask_flat.sum().clamp(min=1)
