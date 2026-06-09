"""Transformer block: attention → feed-forward with pre-norm and residuals."""

import torch.nn as nn
from torch import Tensor

from .attention import CausalSelfAttention
from .config import TransformerConfig
from .rmsnorm import RMSNorm
from .swiglu import SwiGLU


class Block(nn.Module):
    """Single decoder transformer block.

    Order: ``x → RMSNorm → Attention → +dropout → RMSNorm → SwiGLU → +dropout``
    (Pre-norm with residual dropout).
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.ln_1 = RMSNorm(config.hidden_dim)
        self.res_dropout_1 = nn.Dropout(config.dropout)
        self.attn = CausalSelfAttention(config)

        self.ln_2 = RMSNorm(config.hidden_dim)
        self.res_dropout_2 = nn.Dropout(config.dropout)
        self.mlp = SwiGLU(config)

    def forward(
        self, x: Tensor, attention_mask: Tensor | None = None
    ) -> Tensor:
        x = x + self.res_dropout_1(self.attn(self.ln_1(x), attention_mask))
        x = x + self.res_dropout_2(self.mlp(self.ln_2(x)))
        return x
