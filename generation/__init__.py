"""
generation — Text generation interface with top-k / top-p sampling.

Convenience wrapper around ``TransformerForCausalLM.generate()`` that
adds nucleus (top-p) filtering and accepts either raw tensors or
text prompts via a tokeniser.
"""

from .generator import Generator, generate

__all__ = [
    "Generator",
    "generate",
]
