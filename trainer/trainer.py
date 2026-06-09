"""Trainer for causal language models: training loop, validation, live plots."""

import torch
import torch.nn as nn
from livelossplot import PlotLosses
from tqdm.auto import tqdm

from .loss import cross_entropy_loss
from .scheduler import get_linear_schedule_with_warmup


class Trainer:
    """A simple training harness for a decoder-only LM.

    Args:
        learning_rate: Peak learning rate.
        weight_decay: AdamW weight decay.
        clip_grad_norm: Max gradient norm for clipping.
        n_steps: Total number of training steps.
        val_every_n_steps: Run validation every *N* steps.
        plot_every_n_steps: Log metrics every *N* steps.
    """

    def __init__(
        self,
        learning_rate: float = 3e-4,
        weight_decay: float = 0.025,
        clip_grad_norm: float = 1.0,
        n_steps: int = 10_000,
        val_every_n_steps: int = 1_000,
        plot_every_n_steps: int = 100,
    ):
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.clip_grad_norm = clip_grad_norm
        self.n_steps = n_steps
        self.val_every_n_steps = val_every_n_steps
        self.plot_every_n_steps = plot_every_n_steps

        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        print("running on device", self.device)

    # ----- validation -------------------------------------------------------

    @torch.no_grad()
    def validate(self, model: nn.Module, val_loader) -> float:
        """Compute the average validation loss.

        Args:
            model: The model (will be set to eval mode).
            val_loader: DataLoader yielding ``(input_ids, attention_mask)``.

        Returns:
            Scalar validation loss (averaged over all batches).
        """
        model.eval()
        val_loss = 0.0
        for batch in tqdm(val_loader, desc="Validating", leave=False):
            input_ids, attention_mask = batch
            input_ids = input_ids.to(self.device, non_blocking=True)
            attention_mask = attention_mask.to(self.device, non_blocking=True)

            logits = model(input_ids, attention_mask)
            val_loss += cross_entropy_loss(input_ids, attention_mask, logits)

        return val_loss / len(val_loader)

    def run(self, model: nn.Module, train_loader, val_loader):
        """Run the full training loop.

        Args:
            model: The model to train.
            train_loader: Training DataLoader.
            val_loader: Validation DataLoader.
        """
        model = model.to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=0.1 * self.n_steps,
            num_training_steps=self.n_steps,
        )
        model.train()

        plotlosses = PlotLosses(figsize=(15, 9), step_names="Step")
        logs: dict[str, float] = {"lr": 0.0, "epoch": 0.0}

        data_iter = iter(train_loader)
        for iter_num in range(self.n_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                logs["epoch"] += 1
                batch = next(data_iter)

            input_ids, attention_mask = batch
            input_ids = input_ids.to(self.device, non_blocking=True)
            attention_mask = attention_mask.to(self.device, non_blocking=True)

            logits = model(input_ids, attention_mask)
            loss = cross_entropy_loss(input_ids, attention_mask, logits)

            # Backward
            model.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), self.clip_grad_norm
            )
            optimizer.step()
            scheduler.step()

            # Validation
            if iter_num > 0 and iter_num % self.val_every_n_steps == 0:
                val_loss = self.validate(model, val_loader)
                plotlosses.update(
                    {"val_loss": val_loss.item()}, current_step=iter_num
                )
                plotlosses.send()
                model.train()

            # Logging
            if iter_num % self.plot_every_n_steps == 0:
                logs["loss"] = loss.item()
                logs["lr"] = scheduler.get_last_lr()[0]
                plotlosses.update(logs, current_step=iter_num)
                plotlosses.send()

        # Final validation
        val_loss = self.validate(model, val_loader)
        plotlosses.update(
            {"val_loss": val_loss.item()}, current_step=iter_num
        )
        plotlosses.send()
