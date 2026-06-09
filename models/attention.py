"""Grouped-Query Attention with RoPE positional encoding."""

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F

from .config import TransformerConfig
from .positional import _compute_freqs, apply_rope


class CausalSelfAttention(nn.Module):
    """Causal self-attention with Grouped-Query Attention and RoPE.

    * GQA reduces KV-head count vs Q-head count (``n_head / n_kv_head``
      query groups share one KV head).
    * RoPE (Rotary Positional Embedding) is applied to Q and K before
      the attention score computation.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        assert config.hidden_dim % config.n_head == 0
        assert config.n_head % config.n_kv_head == 0
        self.head_dim = config.hidden_dim // config.n_head
        self.scale = self.head_dim**-0.5
        self.q_per_kv = config.n_head // config.n_kv_head

        # Projections
        self.q_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        self.kv_proj = nn.Linear(
            config.hidden_dim, 2 * config.hidden_dim // self.q_per_kv, bias=False
        )
        self.out_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)

        # Precompute RoPE frequencies for the full context window
        freqs = _compute_freqs(self.head_dim, config.max_seq_len)
        self.register_buffer("rope_freqs", freqs)

    # ----- forward ----------------------------------------------------------

    def forward(
        self, x: Tensor, attention_mask: Tensor | None = None
    ) -> Tensor:
        """Apply self-attention.

        Args:
            x: Input tensor ``[batch, seq_len, hidden_dim]``.
            attention_mask: Padding mask, 1 for real tokens, 0 for pad.
                Shape ``[batch, seq_len]``.

        Returns:
            Output tensor ``[batch, seq_len, hidden_dim]``.
        """
        bs, seq_len = x.shape[:2]

        # Q: [bs, n_head, seq_len, head_dim]
        query = (
            self.q_proj(x)
            .view(bs, seq_len, self.config.n_head, self.head_dim)
            .transpose(1, 2)
        )

        # KV: [bs, n_kv_head, seq_len, 2 * head_dim]
        kv = (
            self.kv_proj(x)
            .view(bs, seq_len, self.config.n_kv_head, 2 * self.head_dim)
            .transpose(1, 2)
        )
        # Expand KV heads → Q heads: [bs, n_head, seq_len, 2 * head_dim]
        kv = (
            kv[:, :, None, :, :]
            .expand(bs, self.config.n_kv_head, self.q_per_kv, seq_len, 2 * self.head_dim)
            .reshape(bs, self.config.n_head, seq_len, 2 * self.head_dim)
        )
        key, value = torch.chunk(kv, 2, dim=-1)

        # Apply RoPE to query and key
        query, key = apply_rope(query, key, self.rope_freqs)

        # Attention scores
        attn_score = torch.matmul(query, key.transpose(2, 3)) * self.scale

        # Causal mask (upper triangle → -inf)
        causal = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=x.device),
            diagonal=1,
        )
        attn_score = attn_score + causal

        # Padding mask
        if attention_mask is not None:
            pad_mask = (
                attention_mask[:, None, None, :]
                .expand(bs, self.config.n_head, seq_len, seq_len)
            )
            attn_score[pad_mask == 0] = float("-inf")

        attn_probs = F.softmax(attn_score, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        out = torch.matmul(attn_probs, value)          # [bs, n_head, seq_len, head_dim]
        out = out.transpose(1, 2).reshape(bs, seq_len, self.config.hidden_dim)
        return self.out_proj(out)
