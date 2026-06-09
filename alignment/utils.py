"""Shared utilities for alignment training."""

import random

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def disable_dropout_in_model(model: nn.Module):
    """Set dropout probability to 0 for all dropout layers in model."""
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0
