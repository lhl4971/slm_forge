"""
alignment — Preference dataset utilities, DPO loss, and training loop.
"""

from .data import apply_chat_template, pad_collate_fn, tokenize_row
from .dpo_loss import dpo_loss, get_log_prob
from .dpo_train import train_dpo
from .utils import disable_dropout_in_model, set_seed

__all__ = [
    "apply_chat_template",
    "tokenize_row",
    "pad_collate_fn",
    "dpo_loss",
    "get_log_prob",
    "train_dpo",
    "set_seed",
    "disable_dropout_in_model",
]
