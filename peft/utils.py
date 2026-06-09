"""PEFT utility functions: adapter injection and layer freezing."""

import numpy as np
import torch
import torch.nn as nn


def apply_peft_to_module(
    model: nn.Module,
    adapter_class: type,
    r: int,
    alpha: float,
    target_submodules: list[str],
    **kwargs,
):
    """Recursively replace target submodules with PEFT adapter wrappers.

    This function traverses the model's children recursively.  For each
    child whose **leaf name** (not full path) matches one of the strings
    in *target_submodules*, the child is replaced with an instance of
    *adapter_class(child, r, alpha, **kwargs)*.

    Args:
        model: The model to modify (in-place).
        adapter_class: The adapter wrapper class (e.g. ``LinearWithLoRA``).
        r: Rank for the low-rank adaptation.
        alpha: Scaling factor.
        target_submodules: List of leaf-name substrings to match (e.g.
            ``["q_proj", "v_proj"]``).
        **kwargs: Additional keyword arguments forwarded to the adapter
            constructor (e.g. ``use_dora=True``).
    """
    device = next(model.parameters()).device

    def _apply(module, current_name=""):
        for name, child in module.named_children():
            layer_name = f"{current_name}.{name}" if current_name else name
            if name in target_submodules:
                # Use the child's own device — the top-level device may be
                # meta when loaded with device_map="auto".
                try:
                    child_device = next(child.parameters()).device
                except StopIteration:
                    child_device = device
                adapter_layer = adapter_class(
                    child, r, alpha, **kwargs
                ).to(child_device)
                setattr(module, name, adapter_layer)
            else:
                _apply(child, layer_name)

    _apply(model)

    # Store metadata so save_adapter / load_adapter can find it later
    model._peft_meta = {
        "adapter_class": adapter_class.__name__,
        "r": r,
        "alpha": alpha,
        "target_submodules": list(target_submodules),
        "kwargs": kwargs,
    }


def freeze_layers(
    model: nn.Module, patterns: list[str]
) -> nn.Module:
    """Freeze all model parameters whose name does **not** contain any of
    the given *patterns*.

    Parameters whose name **does** contain a pattern string remain
    trainable.  This is typically used to freeze the base model and keep
    only LoRA adapter parameters active.

    Args:
        model: The model to modify (in-place).
        patterns: List of substrings — parameters whose name contains at
            least one of these stay trainable; all others are frozen.

    Returns:
        The model (for convenience).
    """
    for name, param in model.named_parameters():
        # Freeze unless the name matches at least one pattern
        if not any(p in name for p in patterns):
            param.requires_grad = False

    total_params = 0
    trainable_params = 0
    for name, param in model.named_parameters():
        ps = np.prod(param.shape)
        total_params += ps
        if param.requires_grad:
            trainable_params += ps
        print(f"{name}: grad={param.requires_grad}")

    print(
        f"Trainable: {trainable_params:,} / {total_params:,} "
        f"({trainable_params / total_params * 100:.2f}%)"
    )
    return model
