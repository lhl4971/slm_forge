"""Rotary Positional Embedding (RoPE)."""

import torch
from torch import Tensor


def _compute_freqs(head_dim: int, max_seq_len: int) -> Tensor:
    """Precompute frequency tables for RoPE.

    Returns:
        Complex-valued tensor ``[max_seq_len, head_dim // 2]``.
    """
    theta = 10000 ** (
        -torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim
    )
    pos = torch.arange(max_seq_len, dtype=torch.float)
    freqs = torch.outer(pos, theta)  # [max_seq_len, head_dim // 2]
    return freqs


def apply_rope(
    q: Tensor, k: Tensor, freqs: Tensor
) -> tuple[Tensor, Tensor]:
    """Apply rotary position embeddings to query and key.

    Args:
        q: Query ``[batch, n_head, seq_len, head_dim]``.
        k: Key   ``[batch, n_head, seq_len, head_dim]``.
        freqs: Precomputed frequency table ``[max_seq_len, head_dim // 2]``.
            Only the first ``seq_len`` rows are used.

    Returns:
        Tuple of rotated ``(q, k)``.
    """
    seq_len = q.shape[2]
    freqs = freqs[:seq_len].to(q.device)  # [seq_len, head_dim // 2]

    # Convert to complex for rotation
    # Broadcast: [1, 1, seq_len, head_dim//2]
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]

    # Reshape q, k: [bs, n_head, seq_len, head_dim//2, 2]
    q_reshaped = q.float().reshape(*q.shape[:-1], -1, 2)
    k_reshaped = k.float().reshape(*k.shape[:-1], -1, 2)

    # Rotation: (x, y) → (x*cos - y*sin, x*sin + y*cos)
    q_rot = torch.stack(
        [
            q_reshaped[..., 0] * cos - q_reshaped[..., 1] * sin,
            q_reshaped[..., 1] * cos + q_reshaped[..., 0] * sin,
        ],
        dim=-1,
    ).reshape(q.shape)

    k_rot = torch.stack(
        [
            k_reshaped[..., 0] * cos - k_reshaped[..., 1] * sin,
            k_reshaped[..., 1] * cos + k_reshaped[..., 0] * sin,
        ],
        dim=-1,
    ).reshape(k.shape)

    return q_rot.to(q.dtype), k_rot.to(k.dtype)
