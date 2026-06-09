"""Learning-rate scheduler with linear warmup and linear decay."""

import torch


def get_linear_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a schedule with linear warmup followed by linear decay.

    Args:
        optimizer: The optimiser to wrap.
        num_warmup_steps: Number of warm-up steps at the start.
        num_training_steps: Total number of training steps.

    Returns:
        A :class:`torch.optim.lr_scheduler.LambdaLR` instance.
    """
    assert num_training_steps >= num_warmup_steps

    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(
            0.0,
            float(num_training_steps - current_step)
            / float(max(1, num_training_steps - num_warmup_steps)),
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
