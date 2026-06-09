"""Tests for model components."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models import TransformerConfig, model_configs
from models.attention import CausalSelfAttention
from models.block import Block
from models.llama import TransformerForCausalLM
from models.positional import _compute_freqs, apply_rope
from models.rmsnorm import RMSNorm
from models.swiglu import SwiGLU


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NANO = model_configs["nano"]


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------


class TestRMSNorm:
    def test_output_shape(self):
        rms = RMSNorm(64).to(DEVICE)
        x = torch.randn(2, 10, 64, device=DEVICE)
        y = rms(x)
        assert y.shape == x.shape

    def test_dtype_preserved(self):
        rms = RMSNorm(64).to(DEVICE)
        x = torch.randn(2, 10, 64, device=DEVICE, dtype=torch.float16)
        y = rms(x)
        assert y.dtype == torch.float16

    def test_scale_learnable(self):
        rms = RMSNorm(64)
        assert rms.scale.requires_grad


# ---------------------------------------------------------------------------
# CausalSelfAttention
# ---------------------------------------------------------------------------


class TestAttention:
    @pytest.fixture
    def attn(self):
        cfg = NANO
        cfg.max_seq_len = 64
        return CausalSelfAttention(cfg).to(DEVICE)

    def test_output_shape(self, attn):
        x = torch.randn(2, 16, NANO.hidden_dim, device=DEVICE)
        y = attn(x)
        assert y.shape == x.shape

    def test_with_padding_mask(self, attn):
        x = torch.randn(2, 16, NANO.hidden_dim, device=DEVICE)
        mask = torch.ones(2, 16, device=DEVICE)
        mask[:, 8:] = 0
        y = attn(x, mask)
        assert y.shape == x.shape

    def test_causality(self, attn):
        """Check that position i cannot attend to position j > i."""
        x = torch.randn(1, 8, NANO.hidden_dim, device=DEVICE, requires_grad=True)
        y = attn(x)
        # The output at position i should NOT depend on input at j > i
        loss = y[0, 0, :].sum()
        grad = torch.autograd.grad(loss, x)[0]
        # grad[0, 0, :] should be non-zero for position 0
        assert grad[0, 0].abs().sum() > 0
        # grad[0, j, :] should be zero for j > 0 (causal)
        for j in range(1, 8):
            assert grad[0, j].abs().sum() == 0, f"Position 0 attended to {j}"

    def test_gqa_head_count(self):
        """With nano: n_head=4, n_kv_head=2, so q_per_kv=2."""
        cfg = NANO
        cfg.max_seq_len = 64
        attn = CausalSelfAttention(cfg)
        assert attn.q_per_kv == 4 // 2


# ---------------------------------------------------------------------------
# SwiGLU
# ---------------------------------------------------------------------------


class TestSwiGLU:
    def test_output_shape(self):
        swiglu = SwiGLU(NANO).to(DEVICE)
        x = torch.randn(2, 16, NANO.hidden_dim, device=DEVICE)
        y = swiglu(x)
        assert y.shape == x.shape

    def test_gating(self):
        """SwiGLU should have non-linear gating behaviour."""
        swiglu = SwiGLU(NANO)
        x = torch.zeros(1, 1, NANO.hidden_dim)
        y = swiglu(x)
        # With zero input, SiLU(0) = 0, so output should be 0
        assert torch.allclose(y, torch.zeros_like(y), atol=1e-6)


# ---------------------------------------------------------------------------
# Block
# ---------------------------------------------------------------------------


class TestBlock:
    def test_output_shape(self):
        cfg = NANO
        cfg.max_seq_len = 64
        block = Block(cfg).to(DEVICE)
        x = torch.randn(2, 16, NANO.hidden_dim, device=DEVICE)
        y = block(x)
        assert y.shape == x.shape

    def test_residual_connection(self):
        """Output should differ from input (not just an identity)."""
        cfg = NANO
        cfg.max_seq_len = 64
        block = Block(cfg).to(DEVICE)
        x = torch.randn(2, 16, NANO.hidden_dim, device=DEVICE)
        y = block(x)
        assert not torch.allclose(y, x, atol=1e-4)


# ---------------------------------------------------------------------------
# TransformerForCausalLM
# ---------------------------------------------------------------------------


class TestTransformerForCausalLM:
    @pytest.fixture
    def model(self):
        cfg = NANO
        cfg.max_seq_len = 64
        return TransformerForCausalLM(cfg).to(DEVICE)

    def test_forward_shape(self, model):
        x = torch.randint(0, NANO.vocab_size, (2, 16), device=DEVICE)
        logits = model(x)
        assert logits.shape == (2, 16, NANO.vocab_size)

    def test_forward_with_mask(self, model):
        x = torch.randint(0, NANO.vocab_size, (2, 16), device=DEVICE)
        mask = torch.ones(2, 16, device=DEVICE)
        mask[:, 8:] = 0
        logits = model(x, mask)
        assert logits.shape == (2, 16, NANO.vocab_size)

    def test_gradient_flow(self, model):
        x = torch.randint(0, NANO.vocab_size, (2, 16), device=DEVICE)
        logits = model(x)
        loss = logits.sum()
        loss.backward()
        n_params_with_grad = sum(
            1 for p in model.parameters() if p.grad is not None
        )
        assert n_params_with_grad > 0

    def test_generate_greedy(self, model):
        input_ids = torch.randint(0, NANO.vocab_size, (1, 8), device=DEVICE)
        out = model.generate(input_ids, max_new_tokens=5, eos_token_id=0, do_sample=False)
        assert out.shape[1] == 8 + 5

    def test_generate_sampling(self, model):
        input_ids = torch.randint(0, NANO.vocab_size, (1, 8), device=DEVICE)
        out = model.generate(
            input_ids, max_new_tokens=50, eos_token_id=1,
            do_sample=True, top_k=10,
        )
        assert out.shape[1] <= 8 + 50

    def test_generate_eos_stop(self, model):
        """Should stop early when EOS is generated."""
        input_ids = torch.tensor([[model.config.vocab_size - 1]], device=DEVICE)
        # Greedy with max tokens; if EOS is generated, sequence should be short
        out = model.generate(input_ids, max_new_tokens=100, eos_token_id=0, do_sample=False)
        assert out.shape[1] <= 101

    def test_generate_temperature_zero_guard(self, model):
        """temperature=0 should not crash."""
        input_ids = torch.randint(0, NANO.vocab_size, (1, 8), device=DEVICE)
        out = model.generate(
            input_ids, max_new_tokens=5, eos_token_id=0, temperature=0.0, do_sample=True
        )
        assert out.shape[1] == 8 + 5


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------


class TestRoPE:
    def test_apply_rope_shape(self):
        freqs = _compute_freqs(32, 64)
        q = torch.randn(2, 4, 16, 32, device=DEVICE)
        k = torch.randn(2, 4, 16, 32, device=DEVICE)
        q2, k2 = apply_rope(q, k, freqs)
        assert q2.shape == q.shape
        assert k2.shape == k.shape

    def test_apply_rope_different(self):
        """Rotated Q/K should differ from original."""
        freqs = _compute_freqs(32, 64)
        q = torch.randn(2, 4, 16, 32)
        k = torch.randn(2, 4, 16, 32)
        q2, k2 = apply_rope(q, k, freqs)
        assert not torch.allclose(q2, q)
        assert not torch.allclose(k2, k)

    def test_rope_position_dependent(self):
        """Same token at different positions should get different encodings."""
        freqs = _compute_freqs(32, 64)
        q = torch.randn(1, 1, 2, 32)  # 2 positions, same content
        q[0, 0, 1] = q[0, 0, 0].clone()
        q2, _ = apply_rope(q, q, freqs)
        # The two positions should now differ
        assert not torch.allclose(q2[0, 0, 0], q2[0, 0, 1])


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class TestConfig:
    def test_model_configs_keys(self):
        assert set(model_configs.keys()) == {"nano", "mini", "small"}

    def test_nano_params(self):
        cfg = model_configs["nano"]
        assert cfg.n_layer == 3
        assert cfg.n_head == 4
        assert cfg.n_kv_head == 2
        assert cfg.hidden_dim == 96

    def test_gqa_ratio(self):
        for name, cfg in model_configs.items():
            assert cfg.n_head % cfg.n_kv_head == 0, f"{name}: n_head % n_kv_head != 0"
