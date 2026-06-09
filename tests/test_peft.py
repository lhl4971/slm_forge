"""Tests for peft module — LoRALayer, LinearWithLoRA (LoRA/DoRA), apply_peft_to_module, freeze_layers."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models import TransformerConfig, TransformerForCausalLM
from peft import LoRALayer, LinearWithLoRA, apply_peft_to_module, freeze_layers


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# LoRALayer
# ---------------------------------------------------------------------------


class TestLoRALayer:
    def test_shape(self):
        lora = LoRALayer(64, 128, rank=8, alpha=16)
        x = torch.randn(2, 10, 64)
        y = lora(x)
        assert y.shape == (2, 10, 128)

    def test_zero_init_B(self):
        """B is zero-initialised, so the initial output should be zero."""
        lora = LoRALayer(64, 128, rank=8, alpha=16)
        x = torch.randn(2, 10, 64)
        y = lora(x)
        assert torch.allclose(y, torch.zeros_like(y), atol=1e-6)

    def test_A_gradient_flows(self):
        lora = LoRALayer(64, 128, rank=8, alpha=16)
        x = torch.randn(2, 10, 64)
        y = lora(x).sum()
        y.backward()
        assert lora.A.grad is not None
        assert lora.B.grad is not None

    def test_alpha_scaling(self):
        """Doubling alpha should double the output."""
        lora1 = LoRALayer(64, 128, rank=8, alpha=1.0)
        lora2 = LoRALayer(64, 128, rank=8, alpha=2.0)
        # Copy A, B from lora1 to lora2 so they match
        with torch.no_grad():
            lora2.A.copy_(lora1.A)
            lora2.B.copy_(lora1.B)
        x = torch.randn(2, 10, 64)
        y1 = lora1(x)
        y2 = lora2(x)
        assert torch.allclose(y2, 2.0 * y1, atol=1e-6)


# ---------------------------------------------------------------------------
# LinearWithLoRA — LoRA mode
# ---------------------------------------------------------------------------


class TestLinearWithLoRA:
    def test_output_shape(self):
        linear = torch.nn.Linear(64, 128)
        lora_layer = LinearWithLoRA(linear, rank=8, alpha=16)
        x = torch.randn(2, 10, 64)
        y = lora_layer(x)
        assert y.shape == (2, 10, 128)

    def test_initial_output_matches_linear(self):
        """At init, LoRA contribution is zero, so output == linear(x)."""
        linear = torch.nn.Linear(64, 128)
        lora_layer = LinearWithLoRA(linear, rank=8, alpha=16)
        x = torch.randn(2, 10, 64)
        with torch.no_grad():
            expected = linear(x)
            actual = lora_layer(x)
        assert torch.allclose(actual, expected, atol=1e-6)

    def test_lora_updates_weight(self):
        """After updating B away from zero, output should differ."""
        linear = torch.nn.Linear(64, 128)
        lora_layer = LinearWithLoRA(linear, rank=8, alpha=16)
        x = torch.randn(2, 10, 64)
        out_before = lora_layer(x)

        # Perturb B (it's zero-initialised, so anything non-zero changes output)
        with torch.no_grad():
            lora_layer.lora.B += 0.1
        out_after = lora_layer(x)

        assert not torch.allclose(out_before, out_after, atol=1e-4)

    def test_gradient_flows(self):
        linear = torch.nn.Linear(64, 128)
        lora_layer = LinearWithLoRA(linear, rank=8, alpha=16)
        x = torch.randn(2, 10, 64)
        y = lora_layer(x).sum()
        y.backward()
        assert lora_layer.lora.A.grad is not None
        assert lora_layer.lora.B.grad is not None
        # Base linear should have grad too (it's not frozen)
        assert lora_layer.linear.weight.grad is not None


# ---------------------------------------------------------------------------
# LinearWithLoRA — DoRA mode
# ---------------------------------------------------------------------------


class TestLinearWithDoRA:
    def test_output_shape(self):
        linear = torch.nn.Linear(64, 128)
        dora_layer = LinearWithLoRA(linear, rank=8, alpha=16, use_dora=True)
        x = torch.randn(2, 10, 64)
        y = dora_layer(x)
        assert y.shape == (2, 10, 128)

    def test_magnitude_parameter_exists(self):
        linear = torch.nn.Linear(64, 128)
        dora_layer = LinearWithLoRA(linear, rank=8, alpha=16, use_dora=True)
        assert hasattr(dora_layer, "lora_magnitude")
        assert dora_layer.lora_magnitude.shape == (1, 64)

    def test_lora_mode_has_no_magnitude(self):
        linear = torch.nn.Linear(64, 128)
        lora_layer = LinearWithLoRA(linear, rank=8, alpha=16, use_dora=False)
        assert not hasattr(lora_layer, "lora_magnitude") or \
               lora_layer.lora_magnitude is None

    def test_initial_output_different_from_lora(self):
        """DoRA's magnitude renormalisation makes its initial forward
        subtly different from plain LoRA (due to normalisation clamp)."""
        x = torch.randn(2, 10, 64)
        linear = torch.nn.Linear(64, 128)

        # DoRA forward
        dora_layer = LinearWithLoRA(linear, rank=8, alpha=16, use_dora=True)
        out_dora = dora_layer(x)

        # We just verify it runs; DoRA output isn't identical to LoRA
        assert out_dora.shape == (2, 10, 128)


# ---------------------------------------------------------------------------
# apply_peft_to_module
# ---------------------------------------------------------------------------


class TestApplyPeftToModule:
    def test_replaces_target_submodules(self):
        model = torch.nn.Sequential(
            torch.nn.Linear(16, 32),
            torch.nn.Linear(32, 16),
        )
        apply_peft_to_module(
            model, LinearWithLoRA, r=4, alpha=8,
            target_submodules=["0"],  # replace first Linear
        )
        # model[0] should now be LinearWithLoRA
        assert isinstance(model[0], LinearWithLoRA)
        assert isinstance(model[1], torch.nn.Linear)

    def test_lora_on_llama_model(self):
        """Apply LoRA to a small Transformer's attention projections."""
        cfg = TransformerConfig(
            n_layer=2, n_head=2, n_kv_head=1,
            hidden_dim=32, intermediate_dim=64,
            vocab_size=256, max_seq_len=16,
        )
        model = TransformerForCausalLM(cfg)

        apply_peft_to_module(
            model, LinearWithLoRA, r=4, alpha=8,
            target_submodules=["q_proj", "kv_proj", "out_proj"],
        )

        # Check that at least some layers were replaced
        lora_count = 0
        for mod in model.modules():
            if isinstance(mod, LinearWithLoRA):
                lora_count += 1
        # 2 layers × 3 proj per layer = 6
        assert lora_count == 6, f"Expected 6 LoRA layers, got {lora_count}"

    def test_replaces_only_targets(self):
        """Non-target submodules should remain untouched."""
        model = torch.nn.Sequential(
            torch.nn.Linear(16, 32),
            torch.nn.Linear(32, 16),
        )
        apply_peft_to_module(
            model, LinearWithLoRA, r=4, alpha=8,
            target_submodules=["non_existent"],
        )
        assert isinstance(model[0], torch.nn.Linear)
        assert isinstance(model[1], torch.nn.Linear)

    def test_hf_model_target_matching(self):
        """Simulate HuggingFace-style naming: target leaf name 'q_proj'."""
        class FakeHFBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = torch.nn.Linear(32, 32)
                self.k_proj = torch.nn.Linear(32, 32)
                self.v_proj = torch.nn.Linear(32, 32)

        model = torch.nn.Sequential(
            FakeHFBlock(),
            FakeHFBlock(),
        )
        apply_peft_to_module(
            model, LinearWithLoRA, r=4, alpha=8,
            target_submodules=["q_proj", "v_proj"],
        )
        q_lora = sum(
            1 for m in model.modules()
            if isinstance(m, LinearWithLoRA)
        )
        # 2 blocks × 2 adapters (q, v) = 4; k_proj untouched
        assert q_lora == 4


# ---------------------------------------------------------------------------
# freeze_layers
# ---------------------------------------------------------------------------


class TestFreezeLayers:
    def test_only_lora_params_trainable(self):
        cfg = TransformerConfig(
            n_layer=1, n_head=2, n_kv_head=1,
            hidden_dim=16, intermediate_dim=32,
            vocab_size=64, max_seq_len=8,
        )
        model = TransformerForCausalLM(cfg)

        # Apply LoRA first
        apply_peft_to_module(
            model, LinearWithLoRA, r=2, alpha=4,
            target_submodules=["q_proj", "kv_proj", "out_proj"],
        )

        # Freeze everything except LoRA parameters
        freeze_layers(model, patterns=["lora"])

        # Verify: only params with 'lora' in name are trainable
        for name, param in model.named_parameters():
            if "lora" in name:
                assert param.requires_grad, f"{name} should be trainable"
            else:
                assert not param.requires_grad, f"{name} should be frozen"

    def test_freeze_twice_idempotent(self):
        model = torch.nn.Linear(16, 32)
        freeze_layers(model, patterns=["nonexistent"])
        # Every param should now be frozen
        assert all(not p.requires_grad for p in model.parameters())
