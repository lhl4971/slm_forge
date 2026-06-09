"""Gated Linear Unit with Swish activation (SwiGLU)."""

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F

from .config import TransformerConfig


class SwiGLU(nn.Module):
    """Feed-forward block with SwiGLU activation.

    ``SwiGLU(x) = (SiLU(x W₁) ⊙ x W₃) W₂``

    where ``W₁`` and ``W₃`` are the two halves of ``fc1`` and ``W₂`` is
    ``fc2``.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_dim, 2 * config.intermediate_dim, bias=False)
        self.fc2 = nn.Linear(config.intermediate_dim, config.hidden_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        x1, x3 = torch.chunk(self.fc1(x), 2, dim=-1)
        return self.fc2(F.silu(x1) * x3)
