"""
trainer — Training loop, loss function, and LR scheduler.
"""

from .loss import cross_entropy_loss
from .scheduler import get_linear_schedule_with_warmup
from .trainer import Trainer

__all__ = [
    "Trainer",
    "cross_entropy_loss",
    "get_linear_schedule_with_warmup",
]
