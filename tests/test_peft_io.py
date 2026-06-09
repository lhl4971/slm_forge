"""Tests for peft.io — adapter save, load, and Hub push."""

import json
import sys
import tempfile
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from peft import (
    LinearWithLoRA,
    apply_peft_to_module,
    load_adapter,
    save_adapter,
)
from peft.io import _collect_adapter_params, _collect_adapter_metadata


# ---------------------------------------------------------------------------
# Helper: a small model with LoRA injected
# ---------------------------------------------------------------------------


@pytest.fixture
def model_with_lora():
    model = torch.nn.Sequential(
        torch.nn.Linear(16, 32),
        torch.nn.Linear(32, 16),
    )
    apply_peft_to_module(
        model, LinearWithLoRA, r=4, alpha=8,
        target_submodules=["0"],  # wrap first Linear
    )
    return model


# ---------------------------------------------------------------------------
# _collect_adapter_params
# ---------------------------------------------------------------------------


class TestCollectAdapterParams:
    def test_only_lora_params(self, model_with_lora):
        params = _collect_adapter_params(model_with_lora)
        for name in params:
            assert "lora" in name, f"{name} does not contain 'lora'"

    def test_excludes_base_weights(self, model_with_lora):
        params = _collect_adapter_params(model_with_lora)
        # The first layer is wrapped → has lora.A, lora.B
        # The second is untouched → should NOT appear
        for name in params:
            assert "1." not in name, f"Second layer param leaked: {name}"


# ---------------------------------------------------------------------------
# _collect_adapter_metadata
# ---------------------------------------------------------------------------


class TestCollectAdapterMetadata:
    def test_uses_peft_meta(self, model_with_lora):
        meta = _collect_adapter_metadata(model_with_lora)
        assert meta.get("r") == 4
        assert meta.get("alpha") == 8
        assert "0" in meta.get("target_submodules", [])

    def test_fallback_scan(self):
        """Fallback when model has no _peft_meta."""
        model = torch.nn.Sequential(
            LinearWithLoRA(torch.nn.Linear(16, 32), rank=8, alpha=16),
        )
        meta = _collect_adapter_metadata(model)
        assert meta.get("r") == 8
        assert meta.get("alpha") == 16

    def test_returns_empty_if_no_lora(self):
        model = torch.nn.Linear(16, 32)
        meta = _collect_adapter_metadata(model)
        # Should not crash and return something (possibly empty)
        assert isinstance(meta, dict)


# ---------------------------------------------------------------------------
# save_adapter
# ---------------------------------------------------------------------------


class TestSaveAdapter:
    def test_creates_files(self, model_with_lora):
        with tempfile.TemporaryDirectory() as tmp:
            save_adapter(model_with_lora, tmp)
            assert (Path(tmp) / "adapter_state.pt").exists()
            assert (Path(tmp) / "adapter_config.json").exists()

    def test_state_contains_expected_keys(self, model_with_lora):
        with tempfile.TemporaryDirectory() as tmp:
            save_adapter(model_with_lora, tmp)
            state = torch.load(
                Path(tmp) / "adapter_state.pt",
                weights_only=True,
            )
            # Should contain at least lora.A and lora.B
            lora_keys = [k for k in state if "lora" in k]
            assert len(lora_keys) >= 1

    def test_config_contains_metadata(self, model_with_lora):
        with tempfile.TemporaryDirectory() as tmp:
            save_adapter(
                model_with_lora, tmp,
                metadata={"base_model": "test"},
            )
            config = json.loads(
                (Path(tmp) / "adapter_config.json").read_text()
            )
            assert config.get("r") == 4
            assert config.get("base_model") == "test"

    def test_custom_metadata_merged(self, model_with_lora):
        with tempfile.TemporaryDirectory() as tmp:
            save_adapter(
                model_with_lora, tmp,
                metadata={"notes": "my custom adapter"},
            )
            config = json.loads(
                (Path(tmp) / "adapter_config.json").read_text()
            )
            assert config["notes"] == "my custom adapter"


# ---------------------------------------------------------------------------
# load_adapter
# ---------------------------------------------------------------------------


class TestLoadAdapter:
    def test_roundtrip_output_unchanged(self, model_with_lora):
        """After save + load, the forward output should be identical."""
        model_with_lora.eval()
        x = torch.randn(2, 16)
        out_before = model_with_lora(x)

        with tempfile.TemporaryDirectory() as tmp:
            save_adapter(model_with_lora, tmp)
            # Corrupt the LoRA weights
            with torch.no_grad():
                model_with_lora[0].lora.B += 1.0
            out_corrupted = model_with_lora(x)
            assert not torch.allclose(out_before, out_corrupted, atol=1e-4)

            # Restore
            load_adapter(model_with_lora, tmp)
            out_after = model_with_lora(x)

        assert torch.allclose(out_before, out_after, atol=1e-6)

    def test_strict_missing_keys_raises(self, model_with_lora):
        with tempfile.TemporaryDirectory() as tmp:
            save_adapter(model_with_lora, tmp)
            # Remove a key from the saved state
            state_path = Path(tmp) / "adapter_state.pt"
            state = torch.load(state_path, weights_only=True)
            state.pop(list(state.keys())[0])
            torch.save(state, state_path)

            with pytest.raises(KeyError, match="Missing adapter keys"):
                load_adapter(model_with_lora, tmp, strict=True)

    def test_strict_false_skips_missing(self, model_with_lora):
        with tempfile.TemporaryDirectory() as tmp:
            save_adapter(model_with_lora, tmp)
            state_path = Path(tmp) / "adapter_state.pt"
            state = torch.load(state_path, weights_only=True)
            state.pop(list(state.keys())[0])
            torch.save(state, state_path)

            # Should not raise
            load_adapter(model_with_lora, tmp, strict=False)

    def test_missing_file_raises(self, model_with_lora):
        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(FileNotFoundError):
                load_adapter(model_with_lora, tmp)

    def test_load_preserves_dtype(self, model_with_lora):
        model_with_lora = model_with_lora.to(dtype=torch.float16)
        x = torch.randn(2, 16, dtype=torch.float16)
        out_before = model_with_lora(x)

        with tempfile.TemporaryDirectory() as tmp:
            save_adapter(model_with_lora, tmp)
            with torch.no_grad():
                model_with_lora[0].lora.B += 0.5
            load_adapter(model_with_lora, tmp)
            out_after = model_with_lora(x)

        assert torch.allclose(out_before, out_after, atol=1e-3)
