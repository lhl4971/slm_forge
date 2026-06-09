"""DPO loss function and log-probability extraction."""

import torch
import torch.nn.functional as F
from torch import Tensor


def get_log_prob(logits: Tensor, labels: Tensor, mask: Tensor) -> Tensor:
    """Compute per-sequence log-probability from logits.

    For each position, extracts the log-probability of the target label,
    masks out padding positions, and sums over the sequence length.

    Args:
        logits: Shape ``[batch, seq_len, vocab_size]``.
        labels: Shape ``[batch, seq_len]`` — target token ids.
        mask:   Shape ``[batch, seq_len]`` — 1 for valid tokens, 0 for
                padding / prompt to ignore.

    Returns:
        Tensor of shape ``[batch]`` — total log-probability per sequence.
    """
    log_probs = F.log_softmax(logits, dim=-1)           # [batch, seq_len, vocab]
    labels = labels.unsqueeze(-1)                        # [batch, seq_len, 1]
    target_log_probs = torch.gather(log_probs, dim=-1, index=labels).squeeze(-1)
    masked = target_log_probs * mask                     # [batch, seq_len]
    return masked.sum(dim=-1)                            # [batch]


def dpo_loss(
    chosen_logps: Tensor,
    rejected_logps: Tensor,
    ref_chosen_logps: Tensor,
    ref_rejected_logps: Tensor,
    beta: float = 0.1,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute the DPO loss and reward metrics.

    The DPO loss is defined as::

        L = -log σ(β * (Δ_chosen - Δ_rejected))

    where ``Δ_x = log π(x | prompt) - log π_ref(x | prompt)``.

    Args:
        chosen_logps:      Log-probs of chosen responses under policy,
                           shape ``[batch]``.
        rejected_logps:    Log-probs of rejected responses under policy,
                           shape ``[batch]``.
        ref_chosen_logps:  Log-probs of chosen responses under reference
                           model, shape ``[batch]``.
        ref_rejected_logps: Log-probs of rejected responses under
                           reference model, shape ``[batch]``.
        beta: Temperature / scaling factor.

    Returns:
        Tuple of ``(loss, reward_accuracies, reward_margins)``.
    """
    chosen_gap = chosen_logps - ref_chosen_logps
    rejected_gap = rejected_logps - ref_rejected_logps
    rewards = beta * (chosen_gap - rejected_gap)
    losses = -F.logsigmoid(rewards)

    reward_accuracies = (rewards > 0).float().mean()
    reward_margins = rewards.mean()

    return losses.mean(), reward_accuracies, reward_margins
