"""
MiniGPT Transformer Module

This module implements the Transformer block, the fundamental building block
of GPT-style language models.

Each Transformer block consists of:
1. Multi-head causal self-attention with residual connection and LayerNorm
2. Feed-forward network (MLP) with residual connection and LayerNorm

The Transformer architecture enables modeling of long-range dependencies
through self-attention, while the feed-forward network processes each
position independently with non-linear transformations.

Architecture Flow:
    Input -> LN1 -> MHA -> + -> LN2 -> MLP -> + -> Output
                   |                       |
                  Residual                Residual
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import CausalSelfAttention


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network (MLP).

    This is a simple two-layer neural network that processes each position
    independently. It uses GELU activation, which is a smooth approximation
    to ReLU and works well for language models.

    Architecture:
        FF(x) = W2 * GELU(W1 * x + b1) + b2

    Why GELU?
        GELU (Gaussian Error Linear Unit) = x * Φ(x) where Φ is the standard
        normal CDF. It's been found to work better than ReLU for language
        models because it's non-zero for negative inputs and has smooth gradients.

    Dimensions:
        Input:  (batch, seq_len, d_model)
        Hidden: (batch, seq_len, 4 * d_model) - 4x expansion for capacity
        Output: (batch, seq_len, d_model)
    """

    def __init__(self, d_model: int, dropout: float = 0.1):
        """
        Initialize Feed-Forward Network.

        Args:
            d_model: Input and output dimension
            dropout: Dropout probability in hidden layer
        """
        super().__init__()

        # First linear layer: expand to 4x dimension
        self.fc1 = nn.Linear(d_model, 4 * d_model)

        # Second linear layer: project back to d_model
        self.fc2 = nn.Linear(4 * d_model, d_model)

        # Activation function
        # Using approximate gelu for faster computation
        self.activation = nn.GELU(approximate='tanh')

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the feed-forward network.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model)

        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        # First linear projection with GELU activation
        x = self.fc1(x)
        x = self.activation(x)

        # Dropout for regularization
        x = self.dropout(x)

        # Second linear projection
        x = self.fc2(x)

        # Final dropout
        x = self.dropout(x)

        return x


class TransformerBlock(nn.Module):
    """
    A single Transformer block with self-attention and feed-forward layers.

    The block follows the Pre-LN Transformer design (used in GPT-2 and later):
    - LayerNorm is applied BEFORE each sub-layer (attention, MLP)
    - This improves training stability for deep networks
    - Residual connections allow gradients to flow through the network

    Architecture:
        Input
          |
        LN1  ->  Multi-Head Attention  ->  Add (residual)
          |                                        |
        LN2  ->  Feed-Forward Network    ->  Add (residual)
          |                                        |
        Output

    Why Pre-LN?
        Post-LN (LN after each sub-layer) was in the original Transformer paper
        but caused training instability for deep networks. Pre-LN moves the
        normalization before the sub-layer, making training more stable.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1,
        bias: bool = True
    ):
        """
        Initialize Transformer block.

        Args:
            d_model: Embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
            bias: Whether to use bias in linear layers
        """
        super().__init__()

        # Layer Normalization before attention
        # Normalizes across the embedding dimension at each position
        self.ln1 = nn.LayerNorm(d_model)

        # Multi-head causal self-attention
        self.attention = CausalSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            bias=bias
        )

        # Layer Normalization before feed-forward
        self.ln2 = nn.LayerNorm(d_model)

        # Feed-forward network (MLP)
        self.ffn = FeedForward(d_model, dropout=dropout)

        # Dropout for additional regularization
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the Transformer block.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model)

        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        # First sub-layer: Multi-head attention with residual connection
        # Apply LayerNorm first (Pre-LN design)
        x_norm1 = self.ln1(x)

        # Compute attention
        attn_output, _ = self.attention(x_norm1)

        # Residual connection + dropout
        x = x + self.dropout(attn_output)

        # Second sub-layer: Feed-forward network with residual connection
        # Apply LayerNorm
        x_norm2 = self.ln2(x)

        # Pass through feed-forward
        ffn_output = self.ffn(x_norm2)

        # Residual connection + dropout
        x = x + self.dropout(ffn_output)

        return x


class Transformer(nn.Module):
    """
    Stack of Transformer blocks forming a GPT-style decoder-only model.

    This model is designed for autoregressive language modeling:
    - It takes an input sequence of token embeddings
    - Processes them through multiple Transformer blocks
    - Outputs logits for the next token prediction

    The architecture is decoder-only because:
    1. There's no encoder (unlike BERT)
    2. Causal attention masks prevent looking at future tokens
    3. The model generates text autoregressively (one token at a time)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        context_length: int,
        dropout: float = 0.1,
        bias: bool = True
    ):
        """
        Initialize Transformer language model.

        Args:
            vocab_size: Size of the vocabulary
            d_model: Embedding dimension
            num_heads: Number of attention heads
            num_layers: Number of Transformer blocks
            context_length: Maximum sequence length
            dropout: Dropout probability
            bias: Whether to use bias in linear layers
        """
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.context_length = context_length

        # Token embeddings: map token IDs to dense vectors
        # Shape: (vocab_size, d_model)
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # Positional embeddings: learnable vectors for each position
        # Shape: (context_length, d_model)
        # These are added to token embeddings to give the model information
        # about the position of each token in the sequence
        self.positional_embedding = nn.Embedding(context_length, d_model)

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

        # Stack of Transformer blocks
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, dropout=dropout, bias=bias)
            for _ in range(num_layers)
        ])

        # Final LayerNorm before output projection
        # This stabilizes the output and improves training
        self.ln_f = nn.LayerNorm(d_model)

        # Language model head: projects from d_model to vocab_size
        # This produces logits for each token in the vocabulary
        # Note: We don't tie weights here, but could for efficiency
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize model weights with sensible defaults."""
        # Initialize linear layers with small random weights
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.

        Args:
            input_ids: Token IDs of shape (batch, seq_len)

        Returns:
            Logits of shape (batch, seq_len, vocab_size)
            These are unnormalized scores for each token in the vocabulary
        """
        batch_size, seq_len = input_ids.shape
        if seq_len > self.context_length:
            raise ValueError(
                f"Sequence length {seq_len} exceeds context_length {self.context_length}. "
                "Crop the input before calling the model."
            )

        # Create position indices: [0, 1, 2, ..., seq_len-1]
        positions = torch.arange(seq_len, device=input_ids.device)

        # Get embeddings
        # Token embeddings: (batch, seq_len, d_model)
        token_embeds = self.token_embedding(input_ids)

        # Positional embeddings: (seq_len, d_model)
        pos_embeds = self.positional_embedding(positions)

        # Combine embeddings: add and broadcast
        x = token_embeds + pos_embeds

        # Apply dropout for regularization
        x = self.dropout(x)

        # Pass through Transformer blocks
        for layer in self.layers:
            x = layer(x)

        # Final LayerNorm
        x = self.ln_f(x)

        # Project to vocabulary size
        # Shape: (batch, seq_len, vocab_size)
        logits = self.lm_head(x)

        return logits

    def count_parameters(self) -> int:
        """Count total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        """String representation of the model."""
        return (
            f"Transformer(\n"
            f"  vocab_size={self.vocab_size},\n"
            f"  d_model={self.d_model},\n"
            f"  num_heads={self.num_heads},\n"
            f"  num_layers={self.num_layers},\n"
            f"  context_length={self.context_length},\n"
            f"  total_params={self.count_parameters():,}\n"
            f")"
        )


if __name__ == "__main__":
    # Simple test
    print("Testing Transformer components...")

    # Create a small model
    model = Transformer(
        vocab_size=1000,
        d_model=128,
        num_heads=4,
        num_layers=4,
        context_length=128
    )

    print(f"\nModel architecture:\n{model}")

    # Test forward pass
    batch_size, seq_len = 2, 32
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))

    logits = model(input_ids)

    print(f"\nInput shape: {input_ids.shape}")
    print(f"Output logits shape: {logits.shape}")

    # Verify output is correct shape
    expected_shape = (batch_size, seq_len, 1000)
    assert logits.shape == expected_shape, f"Expected {expected_shape}, got {logits.shape}"

    print(f"\nForward pass successful!")
    print(f"Total parameters: {model.count_parameters():,}")
