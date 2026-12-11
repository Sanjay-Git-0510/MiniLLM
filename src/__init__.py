"""
MiniGPT - A Small Language Model Built From Scratch

This package implements a GPT-style autoregressive language model.

Modules:
    - tokenizer: Character-level tokenizer
    - attention: Multi-head causal self-attention
    - transformer: Transformer blocks
    - model: Complete GPT model
    - dataset: Data loading and preprocessing
    - train: Training pipeline
    - generate: Text generation
    - utils: Utility functions
"""

from .tokenizer import Tokenizer
from .attention import MultiHeadAttention, CausalSelfAttention
from .transformer import TransformerBlock, Transformer
from .model import GPTModel
from .utils import count_parameters, set_seed


def __getattr__(name):
    """Avoid importing preprocessing while executing ``python -m src.preprocess``."""
    if name == 'TextDataset':
        from .dataset import TextDataset
        return TextDataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    'Tokenizer',
    'MultiHeadAttention',
    'CausalSelfAttention',
    'TransformerBlock',
    'Transformer',
    'GPTModel',
    'TextDataset',
    'count_parameters',
    'set_seed',
]

__version__ = '0.1.0'
