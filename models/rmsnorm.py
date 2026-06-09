"""Root Mean Square Layer Normalization."""

import torch
import torch.nn as nn
from torch import Tensor


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    :math:`\\bar{x}_i = \\frac{x_i}{\\text{RMS}(x)} g_i`
    where :math:`\\text{RMS}(x) = \\sqrt{\\frac{1}{H} \\sum_{i=1}^H x_i^2}`

    Args:
        dim: Feature dimension.
        eps: Small constant for numerical stability.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)
        return (self.scale * x / rms).to(input_dtype)
