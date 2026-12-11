"""Pytest configuration for MiniGPT tests."""

import pytest
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def sample_texts():
    """Sample texts for testing."""
    return [
        "Hello world!",
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is fascinating.",
        "Natural language processing enables computers to understand text."
    ]


@pytest.fixture
def tokenizer(sample_texts):
    """Create a tokenizer for testing."""
    from src.tokenizer import Tokenizer

    tokenizer = Tokenizer()
    tokenizer.build_vocab(sample_texts)
    return tokenizer


@pytest.fixture
def model(tokenizer):
    """Create a model for testing."""
    from src.model import GPTModel

    return GPTModel(
        vocab_size=tokenizer.vocab_size,
        d_model=64,
        num_heads=4,
        num_layers=2,
        context_length=32
    )


@pytest.fixture
def device():
    """Get the available device."""
    import torch

    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')