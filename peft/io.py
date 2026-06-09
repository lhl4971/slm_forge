"""Adapter save / load and HuggingFace Hub push."""

import json
import os
import tempfile
from pathlib import Path

import torch

from .lora import LinearWithLoRA


def _collect_adapter_params(model) -> dict[str, torch.Tensor]:
    """Extract only LoRA / DoRA parameters from a model.

    Looks for all parameters whose name contains ``"lora"`` (covers
    ``lora.A``, ``lora.B``, and ``lora_magnitude``).
    """
    return {
        name: param.clone().cpu()
        for name, param in model.named_parameters()
        if "lora" in name
    }


def _collect_adapter_metadata(model) -> dict:
    """Extract adapter configuration metadata.

    Uses ``model._peft_meta`` if set by :func:`peft.utils.apply_peft_to_module`,
    otherwise scans the module tree for ``LinearWithLoRA`` instances.
    """
    if hasattr(model, "_peft_meta") and model._peft_meta is not None:
        return dict(model._peft_meta)

    # Fallback: scan for the first LinearWithLoRA and read its params
    for mod in model.modules():
        if isinstance(mod, LinearWithLoRA):
            return {
                "adapter_class": "LinearWithLoRA",
                "r": mod.rank,
                "alpha": mod.alpha,
                "use_dora": mod.use_dora,
                "target_submodules": [],
                "kwargs": {},
            }
    return {}


def save_adapter(
    model,
    save_directory: str | Path,
    metadata: dict | None = None,
) -> None:
    """Save only the LoRA/DoRA adapter parameters to *save_directory*.

    The base model weights are **not** saved — only the small low-rank
    adapter matrices are written, making this suitable for sharing or
    versioning adapters independently.

    Creates two files:

    * ``adapter_state.pt`` — the LoRA parameter dict.
    * ``adapter_config.json`` — metadata (rank, alpha, target modules…).

    Args:
        model: Model with LoRA/DoRA adapters injected.
        save_directory: Directory path (created if it does not exist).
        metadata: Optional extra metadata merged into the config (e.g.
            ``{"base_model": "..."}``).
    """
    save_directory = Path(save_directory)
    save_directory.mkdir(parents=True, exist_ok=True)

    state = _collect_adapter_params(model)
    config = _collect_adapter_metadata(model)
    if metadata:
        config.update(metadata)

    torch.save(state, save_directory / "adapter_state.pt")
    with open(save_directory / "adapter_config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)

    print(
        f"Adapter saved to {save_directory} "
        f"({sum(t.numel() for t in state.values()):,} parameters)"
    )


def load_adapter(
    model,
    save_directory: str | Path,
    adapter_class=LinearWithLoRA,
    strict: bool = True,
) -> None:
    """Load a saved LoRA/DoRA adapter state into a model.

    The model **must already have** matching ``LinearWithLoRA`` wrappers
    injected (use :func:`peft.utils.apply_peft_to_module` first).  Only
    parameters whose name contains ``"lora"`` are restored.

    Args:
        model: Model with LoRA wrappers already in place.
        save_directory: Path containing ``adapter_state.pt``.
        adapter_class: Expected adapter wrapper class (for validation).
        strict: If ``True``, raise on missing/unexpected keys.
    """
    save_directory = Path(save_directory)
    state_path = save_directory / "adapter_state.pt"
    config_path = save_directory / "adapter_config.json"

    if not state_path.exists():
        raise FileNotFoundError(f"Adapter state not found: {state_path}")

    state = torch.load(state_path, map_location="cpu", weights_only=True)

    # Validate loaded keys against model
    model_keys = {
        name for name, _ in model.named_parameters() if "lora" in name
    }
    loaded_keys = set(state.keys())

    missing = model_keys - loaded_keys
    unexpected = loaded_keys - model_keys

    if strict and missing:
        raise KeyError(
            f"Missing adapter keys in checkpoint: {missing}"
        )
    if strict and unexpected:
        raise KeyError(
            f"Unexpected adapter keys in checkpoint: {unexpected}"
        )

    # Load (only matching keys, silently skip the rest if not strict)
    for name, param in model.named_parameters():
        if name in state:
            param.data.copy_(state[name])

    # Print summary
    if config_path.exists():
        config = json.loads(config_path.read_text())
        print(
            f"Adapter loaded from {save_directory} "
            f"(rank={config.get('r', '?')}, "
            f"alpha={config.get('alpha', '?')}, "
            f"dora={config.get('use_dora', False)})"
        )
    else:
        print(f"Adapter loaded from {save_directory} (no config found)")


def push_adapter_to_hub(
    model,
    repo_id: str,
    *,
    token: str | None = None,
    private: bool = False,
    metadata: dict | None = None,
) -> str:
    """Push only the LoRA/DoRA adapter to HuggingFace Hub.

    Saves the adapter to a temporary directory and uploads it.

    Args:
        model: Model with LoRA/DoRA adapters injected.
        repo_id: HF repository identifier.
        token: HF authentication token.
        private: Whether the repository should be private.
        metadata: Optional extra metadata for ``adapter_config.json``.

    Returns:
        Commit URL.
    """
    from huggingface_hub import HfApi

    with tempfile.TemporaryDirectory() as tmp:
        save_adapter(model, tmp, metadata=metadata)
        api = HfApi()
        repo_id = api.create_repo(
            repo_id=repo_id, token=token, private=private, exist_ok=True
        ).repo_id
        url = api.upload_folder(
            repo_id=repo_id, folder_path=tmp, token=token
        )
    print(f"Adapter pushed to https://huggingface.co/{repo_id}")
    return url
