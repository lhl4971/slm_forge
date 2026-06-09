"""Low-Rank Adaptation (LoRA) and Weight-Decomposed Low-Rank Adaptation (DoRA).

Usage
-----
LoRA mode (default)::

    layer = LinearWithLoRA(original_linear, rank=8, alpha=16)
    output = layer(x)          # original_linear(x) + lora_update(x)

DoRA mode::

    layer = LinearWithLoRA(original_linear, rank=8, alpha=16, use_dora=True)
    output = layer(x)          # magnitude_norm(original_weight + lora_update)(x)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALayer(nn.Module):
    """The low-rank update :math:`\\alpha \\cdot x A B`.

    The forward pass computes ``alpha * (x @ A @ B)`` where ``A`` is a
    ``(in_dim, rank)`` matrix (random-normal initialised, scaled by
    ``1/sqrt(rank)``) and ``B`` is a ``(rank, out_dim)`` matrix (zero-
    initialised so the update starts at zero).
    """

    def __init__(self, in_dim: int, out_dim: int, rank: int, alpha: float):
        super().__init__()
        scale = 1 / torch.sqrt(torch.tensor(rank).float())
        self.A = nn.Parameter(torch.randn(in_dim, rank) * scale)
        self.B = nn.Parameter(torch.zeros(rank, out_dim))
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Cast to input dtype so this works with bf16/fp16 base models
        return self.alpha * (x @ self.A.to(x.dtype) @ self.B.to(x.dtype))


class LinearWithLoRA(nn.Module):
    """Wraps a ``nn.Linear`` layer with an optional low-rank update.

    When ``use_dora=False`` (default), the forward pass is::

        output = linear(x) + lora(x)

    When ``use_dora=True``, the forward pass decomposes the adapted weight
    into magnitude and direction components (DoRA)::

        W' = W + alpha * A @ B
        output = magnitude * (W' / ||W'||) @ x + bias

    Args:
        linear: The original ``nn.Linear`` layer to wrap.
        rank: Rank of the low-rank adaptation.
        alpha: Scaling factor for the low-rank update.
        use_dora: If ``True``, use Weight-Decomposed Low-Rank Adaptation.
    """

    def __init__(
        self,
        linear: nn.Linear,
        rank: int,
        alpha: float,
        use_dora: bool = False,
    ):
        super().__init__()
        self.linear = linear
        self.rank = rank
        self.alpha = alpha
        self.use_dora = use_dora
        self.lora = LoRALayer(
            linear.in_features, linear.out_features, rank, alpha
        )

        if use_dora:
            # Magnitude vector — one scalar per output dimension
            self.lora_magnitude = nn.Parameter(
                self.linear.weight.norm(p=2, dim=0, keepdim=True)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_dora:
            # Decomposed weight: normalise the adapted weight per column
            dtype = self.linear.weight.dtype
            AB = (self.lora.A.to(dtype) @ self.lora.B.to(dtype)).T
            weight = self.linear.weight + self.lora.alpha * AB
            direction = weight / weight.norm(p=2, dim=0, keepdim=True).clamp(
                min=1e-12
            )
            dora_weight = self.lora_magnitude.to(dtype) * direction
            return F.linear(x, dora_weight, self.linear.bias)
        else:
            # Standard LoRA
            return self.linear(x) + self.lora(x)
