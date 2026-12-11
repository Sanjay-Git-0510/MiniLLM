"""
MiniGPT Model Module

This module provides the main GPT-style language model class that combines
all components (embeddings, attention, transformer blocks, output layer).

The model is designed for autoregressive language modeling where the task is
to predict the next token given all previous tokens.

Usage:
    from src.model import GPTModel
    from config import Config

    config = Config()
    model = GPTModel(config)

    # Forward pass
    logits = model(input_ids)  # (batch, seq_len, vocab_size)
    loss = criterion(logits.view(-1, vocab_size), targets.view(-1))
"""

from typing import Optional, Tuple, Dict, Any
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import Transformer
from .tokenizer import Tokenizer
from .attention import create_causal_mask


class GPTModel(nn.Module):
    """
    GPT-style autoregressive language model.

    This model implements a decoder-only Transformer architecture
    designed for next-token prediction in autoregressive language modeling.

    Architecture Summary:
        Token IDs -> Embeddings + Positional Embeddings ->
        Multi-layer Transformer Blocks -> LayerNorm -> Linear -> Logits

    The model is trained to predict the next token in a sequence given
    all previous tokens, making it suitable for text generation.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 4,
        context_length: int = 128,
        dropout: float = 0.1,
        bias: bool = True,
        max_new_tokens: int = 256
    ):
        """
        Initialize the GPT model.

        Args:
            vocab_size: Size of the vocabulary
            d_model: Embedding dimension
            num_heads: Number of attention heads
            num_layers: Number of Transformer blocks
            context_length: Maximum sequence length (context window)
            dropout: Dropout probability
            bias: Whether to use bias in linear layers
            max_new_tokens: Maximum tokens to generate (for inference)
        """
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.context_length = context_length
        self.max_new_tokens = max_new_tokens
        self.dropout = dropout

        # Validate parameters
        if context_length <= 0:
            raise ValueError(f"context_length must be positive, got {context_length}")
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")

        # Create the Transformer backbone
        self.transformer = Transformer(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            context_length=context_length,
            dropout=dropout,
            bias=bias
        )

        # Cache for causal mask during generation
        self._device = None

    def forward(
        self,
        input_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass for language modeling.

        Args:
            input_ids: Token IDs of shape (batch, seq_len)

        Returns:
            Logits of shape (batch, seq_len, vocab_size)
            These are unnormalized scores for each token in the vocabulary
        """
        return self.transformer(input_ids)

    def training_step(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        max_grad_norm: float = 1.0,
        gradient_clipping: bool = True,
        device: torch.device = None
    ) -> Tuple[torch.Tensor, float]:
        """
        Perform a single training step.

        This method:
        1. Forward pass to get logits
        2. Compute cross-entropy loss
        3. Backward pass for gradients
        4. Optional gradient clipping
        5. Optimizer step

        Args:
            input_ids: Input token IDs (batch, seq_len)
            targets: Target token IDs (batch, seq_len)
            optimizer: AdamW optimizer
            max_grad_norm: Maximum gradient norm for clipping
            gradient_clipping: Whether to clip gradients
            device: Device to use

        Returns:
            Tuple of (loss_value, gradient_norm)
        """
        if device is None:
            device = next(self.parameters()).device

        # Move to device
        input_ids = input_ids.to(device)
        targets = targets.to(device)

        # Forward pass
        logits = self.forward(input_ids)

        # Compute loss
        # CrossEntropyLoss expects (batch * seq_len, vocab_size) for predictions
        # and (batch * seq_len) for targets
        loss = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            targets.reshape(-1),
            reduction='mean'
        )

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        grad_norm = 0.0
        if gradient_clipping:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.parameters(), max_grad_norm)

        # Optimizer step
        optimizer.step()

        return loss.item(), grad_norm

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        tokenizer: Tokenizer,
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.8,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        device: Optional[torch.device] = None
    ) -> str:
        """
        Generate text autoregressively from a prompt.

        This method:
        1. Tokenizes the prompt
        2. Iteratively predicts the next token
        3. Applies sampling with temperature and top-k/top-p
        4. Appends generated tokens to the prompt

        Args:
            prompt: Starting text string
            tokenizer: Tokenizer for encoding/decoding
            max_new_tokens: Maximum tokens to generate (uses self.max_new_tokens if None)
            temperature: Sampling temperature (higher = more random)
            top_k: Keep only top k tokens (None to disable)
            top_p: Keep tokens with cumulative probability >= top_p (None to disable)
            device: Device to use

        Returns:
            Generated text string
        """
        if device is None:
            device = next(self.parameters()).device

        # Set model to evaluation mode
        self.eval()

        # Tokenize prompt
        prompt_ids = tokenizer.encode(prompt)
        input_ids = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)  # (1, seq_len)

        if max_new_tokens is None:
            max_new_tokens = self.max_new_tokens

        # Generate tokens
        generated_ids = prompt_ids.copy()

        for _ in range(max_new_tokens):
            # Limit input to context length
            if input_ids.shape[1] > self.context_length:
                input_ids = input_ids[:, -self.context_length:]

            # Forward pass
            with torch.no_grad():
                logits = self.forward(input_ids)  # (1, seq_len, vocab_size)

            # Get logits for the last position
            last_logits = logits[0, -1, :]  # (vocab_size,)

            # Apply temperature
            if temperature > 0:
                last_logits = last_logits / temperature

            # Apply top-k filtering
            if top_k is not None:
                top_k = min(top_k, self.vocab_size)
                values, _ = torch.topk(last_logits, top_k)
                min_val = values[-1].item()
                last_logits[last_logits < min_val] = float('-inf')

            # Apply top-p (nucleus) filtering
            if top_p is not None and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(last_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                # Remove tokens with cumulative probability above threshold
                mask = cumulative_probs > top_p
                mask[1:] = mask[:-1].clone()
                mask[0] = False

                # Set filtered logits to -inf
                indices_to_remove = sorted_indices[mask]
                last_logits[indices_to_remove] = float('-inf')

            # Sample from the distribution
            probs = F.softmax(last_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()

            # Check for end of sequence
            if next_token == tokenizer.eos_id:
                break

            # Append token to generated sequence
            generated_ids.append(next_token)

            # Update input for next iteration
            input_ids = torch.cat([input_ids, torch.tensor([[next_token]], device=device)], dim=1)

        # Decode generated tokens
        generated_text = tokenizer.decode_clean(generated_ids)

        # Set model back to training mode
        self.train()

        return generated_text

    def count_parameters(self) -> int:
        """Count total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_num_layers(self) -> int:
        """Return the number of transformer layers."""
        return self.num_layers

    def save_checkpoint(
        self,
        path: str,
        optimizer: Optional[torch.optim.Optimizer] = None,
        step: Optional[int] = None,
        loss: Optional[float] = None,
        config_dict: Optional[Dict[str, Any]] = None,
        tokenizer_metadata: Optional[Dict[str, Any]] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
    ) -> None:
        """
        Save model checkpoint.

        Args:
            path: File path for checkpoint
            optimizer: Optional optimizer state
            step: Training step number
            loss: Current loss value
            config_dict: Additional configuration to save
        """
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'model_config': {
                'vocab_size': self.vocab_size,
                'd_model': self.d_model,
                'num_heads': self.num_heads,
                'num_layers': self.num_layers,
                'context_length': self.context_length,
                'dropout': self.dropout,
            }
        }

        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()

        if step is not None:
            checkpoint['step'] = step

        if loss is not None:
            checkpoint['loss'] = loss

        if config_dict is not None:
            checkpoint['config'] = config_dict

        if tokenizer_metadata is not None:
            checkpoint['tokenizer_metadata'] = tokenizer_metadata
        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        if scaler is not None:
            checkpoint['scaler_state_dict'] = scaler.state_dict()

        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")

    @classmethod
    def load_checkpoint(
        cls,
        path: str,
        device: Optional[torch.device] = None,
        **kwargs
    ) -> 'GPTModel':
        """
        Load model from checkpoint.

        Args:
            path: Path to checkpoint file
            device: Device to load model to

        Returns:
            Loaded GPTModel instance
        """
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        checkpoint = torch.load(path, map_location=device, weights_only=True)

        # Extract model config
        config = checkpoint['model_config']

        # Create model instance
        model = cls(
            vocab_size=config['vocab_size'],
            d_model=config['d_model'],
            num_heads=config['num_heads'],
            num_layers=config['num_layers'],
            context_length=config['context_length'],
            dropout=config.get('dropout', 0.1),
            max_new_tokens=kwargs.get('max_new_tokens', 256)
        )

        # Load weights
        model.load_state_dict(checkpoint['model_state_dict'])

        # Move to device
        model = model.to(device)

        print(f"Model loaded from {path}")
        print(f"  Step: {checkpoint.get('step', 'unknown')}")
        print(f"  Loss: {checkpoint.get('loss', 'unknown'):.4f}" if isinstance(checkpoint.get('loss'), float) else f"  Loss: {checkpoint.get('loss', 'unknown')}")

        return model

    def __repr__(self) -> str:
        """String representation of the model."""
        return (
            f"GPTModel(\n"
            f"  vocab_size={self.vocab_size},\n"
            f"  d_model={self.d_model},\n"
            f"  num_heads={self.num_heads},\n"
            f"  num_layers={self.num_layers},\n"
            f"  context_length={self.context_length},\n"
            f"  total_params={self.count_parameters():,}\n"
            f")"
        )


def create_model_and_tokenizer(
    text: str,
    d_model: int = 128,
    num_heads: int = 4,
    num_layers: int = 4,
    context_length: int = 128,
    dropout: float = 0.1,
    **kwargs
) -> Tuple[GPTModel, Tokenizer]:
    """
    Convenience function to create model and tokenizer from text.

    Args:
        text: Training text
        d_model: Embedding dimension
        num_heads: Number of attention heads
        num_layers: Number of transformer layers
        context_length: Context window size
        dropout: Dropout probability
        **kwargs: Additional arguments passed to GPTModel

    Returns:
        Tuple of (model, tokenizer)
    """
    # Build tokenizer
    tokenizer = Tokenizer()
    tokenizer.build_vocab([text])

    # Create model
    model = GPTModel(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        context_length=context_length,
        dropout=dropout,
        **kwargs
    )

    return model, tokenizer


if __name__ == "__main__":
    # Simple test
    print("Testing GPTModel...")

    # Create simple model
    vocab_size = 100
    model = GPTModel(
        vocab_size=vocab_size,
        d_model=64,
        num_heads=4,
        num_layers=2,
        context_length=32
    )

    print(f"\nModel: {model}")
    print(f"Parameters: {model.count_parameters():,}")

    # Test forward pass
    batch_size, seq_len = 2, 16
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))

    logits = model(input_ids)
    print(f"\nInput shape: {input_ids.shape}")
    print(f"Logits shape: {logits.shape}")

    # Test with dummy optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    targets = torch.randint(0, vocab_size, (batch_size, seq_len))

    loss, grad_norm = model.training_step(input_ids, targets, optimizer)
    print(f"\nTraining loss: {loss:.4f}")
    print(f"Gradient norm: {grad_norm:.4f}")

    print("\nModel test passed!")
