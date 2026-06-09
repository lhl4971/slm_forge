"""
models — Decoder-only Transformer (MiniLlama-style).

Components: RMSNorm, GQA+ALiBi attention, SwiGLU, Block, TransformerForCausalLM.
"""

from .block import Block
from .config import TransformerConfig, model_configs
from .llama import TransformerForCausalLM
from .rmsnorm import RMSNorm

__all__ = [
    "TransformerConfig",
    "model_configs",
    "RMSNorm",
    "Block",
    "TransformerForCausalLM",
]
