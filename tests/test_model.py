"""
Unit tests for the Model module.

Tests verify:
1. Model accepts input token IDs
2. Output tensor has correct dimensions
3. Model parameter counting
4. Forward pass works correctly
5. Checkpoint save/load functionality
"""

import pytest
import os
import tempfile
import torch

# Import from parent directory
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import GPTModel, create_model_and_tokenizer
from src.tokenizer import Tokenizer


class TestModelArchitecture:
    """Test suite for model architecture."""

    def setup_method(self):
        """Set up test fixtures."""
        self.vocab_size = 100
        self.d_model = 64
        self.num_heads = 4
        self.num_layers = 2
        self.context_length = 32

    def test_model_creation(self):
        """Test model instantiation."""
        model = GPTModel(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            context_length=self.context_length
        )

        assert model.vocab_size == self.vocab_size
        assert model.d_model == self.d_model
        assert model.num_heads == self.num_heads
        assert model.num_layers == self.num_layers
        assert model.context_length == self.context_length

    def test_model_parameter_count(self):
        """Test parameter counting."""
        model = GPTModel(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            context_length=self.context_length
        )

        total_params = model.count_parameters()
        assert total_params > 0

        # Check that params are a reasonable number
        # For small model: should be in thousands, not millions
        assert total_params < 1_000_000

    def test_forward_pass_shape(self):
        """Test forward pass output shape."""
        model = GPTModel(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            context_length=self.context_length
        )

        batch_size = 4
        seq_len = 16

        # Create random input
        input_ids = torch.randint(0, self.vocab_size, (batch_size, seq_len))

        # Forward pass
        logits = model(input_ids)

        # Check output shape
        expected_shape = (batch_size, seq_len, self.vocab_size)
        assert logits.shape == expected_shape, f"Expected {expected_shape}, got {logits.shape}"

    def test_forward_pass_different_lengths(self):
        """Test forward pass with different sequence lengths."""
        model = GPTModel(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            context_length=self.context_length
        )

        for seq_len in [1, 8, 16, 32]:
            input_ids = torch.randint(0, self.vocab_size, (2, seq_len))
            logits = model(input_ids)
            assert logits.shape == (2, seq_len, self.vocab_size)


class TestModelDevice:
    """Test model on different devices."""

    def test_cpu_forward_pass(self):
        """Test forward pass on CPU."""
        model = GPTModel(
            vocab_size=100,
            d_model=32,
            num_heads=2,
            num_layers=1,
            context_length=16
        )

        input_ids = torch.randint(0, 100, (2, 8))
        logits = model(input_ids)

        assert logits.device.type == 'cpu'

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_forward_pass(self):
        """Test forward pass on CUDA if available."""
        device = torch.device('cuda')

        model = GPTModel(
            vocab_size=100,
            d_model=32,
            num_heads=2,
            num_layers=1,
            context_length=16
        ).to(device)

        input_ids = torch.randint(0, 100, (2, 8), device=device)
        logits = model(input_ids)

        assert logits.device.type == 'cuda'


class TestTrainingStep:
    """Test training functionality."""

    def test_training_step(self):
        """Test a single training step updates parameters."""
        model = GPTModel(
            vocab_size=100,
            d_model=64,
            num_heads=4,
            num_layers=2,
            context_length=32
        )

        # Get initial parameters
        initial_params = {name: p.clone() for name, p in model.named_parameters()}

        # Create optimizer
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

        # Create dummy data
        batch_size = 4
        seq_len = 16
        input_ids = torch.randint(0, 100, (batch_size, seq_len))
        targets = torch.randint(0, 100, (batch_size, seq_len))

        # Training step
        loss, grad_norm = model.training_step(input_ids, targets, optimizer)

        # Check parameters changed
        params_changed = False
        for name, p in model.named_parameters():
            if not torch.equal(initial_params[name], p):
                params_changed = True
                break

        assert params_changed, "Parameters should change after training step"
        assert loss > 0, "Loss should be positive"
        assert grad_norm >= 0, "Gradient norm should be non-negative"


class TestCheckpoint:
    """Test checkpoint save/load functionality."""

    def test_save_load_checkpoint(self):
        """Test saving and loading model checkpoints."""
        model = GPTModel(
            vocab_size=100,
            d_model=32,
            num_heads=2,
            num_layers=1,
            context_length=16
        )

        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            temp_path = f.name

        try:
            # Save checkpoint
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            model.save_checkpoint(temp_path, optimizer=optimizer, step=100, loss=2.5)

            assert os.path.exists(temp_path)

            # Load checkpoint (on same device as original model for comparison)
            loaded_model = GPTModel.load_checkpoint(temp_path, device=next(model.parameters()).device)

            # Compare parameters
            for (name1, p1), (name2, p2) in zip(
                model.named_parameters(), loaded_model.named_parameters()
            ):
                assert torch.allclose(p1, p2, atol=1e-6), f"Parameters differ for {name1}"

        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)


class TestModelConfig:
    """Test model configuration."""

    def test_invalid_num_heads(self):
        """Test that invalid num_heads raises error."""
        with pytest.raises(ValueError):
            GPTModel(
                vocab_size=100,
                d_model=64,
                num_heads=3,  # 64 not divisible by 3
                num_layers=2,
                context_length=16
            )

    def test_invalid_context_length(self):
        """Test that invalid context_length raises error."""
        with pytest.raises(ValueError):
            GPTModel(
                vocab_size=100,
                d_model=64,
                num_heads=4,
                num_layers=2,
                context_length=-1  # Negative length is invalid
            )


class TestModelRepresentation:
    """Test model string representation."""

    def test_repr(self):
        """Test model repr string."""
        model = GPTModel(
            vocab_size=100,
            d_model=64,
            num_heads=4,
            num_layers=2,
            context_length=32
        )

        repr_str = repr(model)

        assert 'GPTModel' in repr_str
        assert 'vocab_size=100' in repr_str
        assert 'd_model=64' in repr_str
        assert 'num_layers=2' in repr_str


class TestModelCreationFunction:
    """Test convenience factory function."""

    def test_create_model_and_tokenizer(self):
        """Test create_model_and_tokenizer function."""
        sample_text = "Hello world! Machine learning is fascinating."

        model, tokenizer = create_model_and_tokenizer(
            sample_text,
            d_model=32,
            num_heads=2,
            num_layers=1,
            context_length=16
        )

        assert isinstance(model, GPTModel)
        assert isinstance(tokenizer, Tokenizer)
        assert model.vocab_size == tokenizer.vocab_size


if __name__ == "__main__":
    pytest.main([__file__, "-v"])