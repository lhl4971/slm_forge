"""DPO training loop."""

import numpy as np
import torch
from tqdm.auto import tqdm

from .dpo_loss import dpo_loss, get_log_prob


def train_dpo(
    model,
    ref_model,
    train_dataloader,
    optimizer: torch.optim.Optimizer,
    beta: float = 1.0,
    clip_grad_norm: float | None = 1.0,
    device: str | None = None,
):
    """Run one epoch of DPO training.

    For each batch, the function:

    1. Concatenates prompt + chosen / prompt + rejected sequences.
    2. Forwards both through the **policy model** and the **reference
       model** (gradients disabled for reference).
    3. Extracts per-sequence log-probabilities for chosen and rejected
       completions.
    4. Computes the DPO loss and backpropagates.

    Args:
        model: Policy model (trainable).
        ref_model: Reference model (frozen, ``eval()`` mode).
        train_dataloader: DataLoader yielding dicts with keys
            ``"prompt_input_ids"``, ``"prompt_attn_mask"``,
            ``"chosen_input_ids"``, ``"chosen_attn_mask"``,
            ``"rejected_input_ids"``, ``"rejected_attn_mask"``.
        optimizer: Torch optimiser (e.g. ``AdamW``).
        beta: DPO beta parameter.
        device: Device to run on (auto-detected if ``None``).

    Returns:
        Dict with ``"loss"``, ``"reward_accuracies"``,
        ``"reward_margins"`` averaged over the epoch.
    """
    if device is None:
        device = next(model.parameters()).device

    model.train()
    ref_model.eval()

    epoch_losses: list[float] = []
    epoch_accs: list[float] = []
    epoch_margins: list[float] = []

    pbar = tqdm(train_dataloader, desc="DPO", leave=False)
    for batch in pbar:
        batch = {k: v.to(device) for k, v in batch.items()}

        # 1. Concatenate prompt + completion
        chosen = torch.cat(
            (batch["prompt_input_ids"], batch["chosen_input_ids"]), dim=-1
        )
        rejected = torch.cat(
            (batch["prompt_input_ids"], batch["rejected_input_ids"]), dim=-1
        )
        chosen_mask = torch.cat(
            (batch["prompt_attn_mask"], batch["chosen_attn_mask"]), dim=-1
        )
        rejected_mask = torch.cat(
            (batch["prompt_attn_mask"], batch["rejected_attn_mask"]), dim=-1
        )

        # 2. Forward — policy model
        chosen_logits = model(chosen).logits
        rejected_logits = model(rejected).logits

        # 3. Forward — reference model (no grad)
        with torch.no_grad():
            ref_chosen_logits = ref_model(chosen).logits
            ref_rejected_logits = ref_model(rejected).logits

        # 4. Log-probabilities
        chosen_logps = get_log_prob(chosen_logits, chosen, chosen_mask)
        rejected_logps = get_log_prob(rejected_logits, rejected, rejected_mask)
        ref_chosen_logps = get_log_prob(ref_chosen_logits, chosen, chosen_mask)
        ref_rejected_logps = get_log_prob(
            ref_rejected_logits, rejected, rejected_mask
        )

        # 5. DPO loss
        loss, acc, margin = dpo_loss(
            chosen_logps,
            rejected_logps,
            ref_chosen_logps,
            ref_rejected_logps,
            beta=beta,
        )

        optimizer.zero_grad()
        loss.backward()
        if clip_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), clip_grad_norm
            )
        optimizer.step()

        epoch_losses.append(loss.item())
        epoch_accs.append(acc.item())
        epoch_margins.append(margin.item())

        pbar.set_postfix(
            margin=f"{np.mean(epoch_margins):.4f}",
            acc=f"{np.mean(epoch_accs):.4f}",
        )

    pbar.close()
    return {
        "loss": float(np.mean(epoch_losses)),
        "reward_accuracies": float(np.mean(epoch_accs)),
        "reward_margins": float(np.mean(epoch_margins)),
    }
