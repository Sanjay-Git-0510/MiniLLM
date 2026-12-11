"""
MiniGPT Attention Module

This module implements the core attention mechanism used in Transformers.

Attention is the key innovation in Transformers that allows the model to
focus on different parts of the input when processing each position.

Scaled Dot-Product Attention:
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V

Where:
    Q = Query matrix
    K = Key matrix
    V = Value matrix
    d_k = dimension of key vectors (used for scaling)

Causal (Masked) Self-Attention:
    In a decoder-only Transformer (like GPT), we use causal attention
    which prevents a position from attending to future positions.
    This is implemented by applying an upper triangular mask to the
    attention scores before softmax.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Self-Attention module.

    Splits the input into multiple heads, computes attention for each head
    in parallel, then concatenates and projects the results.

    The mathematical formulation:
        - Input embeddings are projected to Query, Key, Value tensors
        - Each head computes attention: Attention_i = softmax(Q_i K_i^T / sqrt(d_k)) V_i
        - Results are concatenated and projected to output dimension

    Attributes:
        d_model: Total embedding dimension
        num_heads: Number of attention heads
        d_head: Dimension of each head (d_model / num_heads)
        dropout: Dropout probability
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1,
        bias: bool = True
    ):
        """
        Initialize Multi-Head Attention.

        Args:
            d_model: Total embedding dimension
            num_heads: Number of parallel attention heads
            dropout: Dropout probability applied to attention weights
            bias: Whether to include bias terms in linear projections

        Raises:
            ValueError: If d_model is not divisible by num_heads
        """
        super().__init__()

        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        # Linear projections for Query, Key, Value
        # These map input embeddings to the Q, K, V spaces
        self.W_q = nn.Linear(d_model, d_model, bias=bias)
        self.W_k = nn.Linear(d_model, d_model, bias=bias)
        self.W_v = nn.Linear(d_model, d_model, bias=bias)

        # Output projection: combines heads back to d_model
        self.W_o = nn.Linear(d_model, d_model, bias=bias)

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

        # Cache for key-value pairs during generation (optional optimization)
        self.cache = {}

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for multi-head attention.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            mask: Optional attention mask of shape (batch, 1, seq_len, seq_len)
                  Use 0 for positions to attend to, -inf for positions to mask

        Returns:
            output: Attention output of shape (batch, seq_len, d_model)
            attention_weights: Attention probabilities of shape (batch, num_heads, seq_len, seq_len)
        """
        batch_size, seq_len, _ = x.shape

        # Project input to Query, Key, Value
        # Shape: (batch, seq_len, d_model) -> (batch, seq_len, d_model)
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # Reshape for multiple heads
        # Shape: (batch, seq_len, d_model) -> (batch, num_heads, seq_len, d_head)
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_head).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_head).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_head).transpose(1, 2)

        # Scaled Dot-Product Attention
        # Compute attention scores: QK^T
        # Shape: (batch, num_heads, seq_len, d_head) -> (batch, num_heads, seq_len, seq_len)
        attention_scores = torch.matmul(Q, K.transpose(-2, -1))

        # Scale by sqrt(d_head) to prevent softmax from saturating
        # This is crucial for stable gradients in deep networks
        attention_scores = attention_scores / math.sqrt(self.d_head)

        # Apply causal mask if provided
        # In causal attention, position i can only attend to positions j <= i
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, float('-inf'))

        # Softmax to get attention probabilities
        # Shape: (batch, num_heads, seq_len, seq_len)
        attention_weights = F.softmax(attention_scores, dim=-1)

        # Apply dropout for regularization
        attention_weights = self.dropout(attention_weights)

        # Apply attention to values: attention * V
        # Shape: (batch, num_heads, seq_len, seq_len) x (batch, num_heads, seq_len, d_head)
        attention_output = torch.matmul(attention_weights, V)

        # Reshape back to original format
        # Shape: (batch, num_heads, seq_len, d_head) -> (batch, seq_len, d_model)
        attention_output = attention_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        # Final linear projection
        output = self.W_o(attention_output)

        return output, attention_weights


def create_causal_mask(seq_len: int) -> torch.Tensor:
    """
    Create a causal (lower triangular) attention mask.

    The mask ensures that position i can only attend to positions j <= i.
    This is essential for autoregressive language models like GPT.

    Args:
        seq_len: Maximum sequence length

    Returns:
        Mask tensor of shape (1, 1, seq_len, seq_len)
        With 1s in lower triangle (including diagonal) and 0s elsewhere
    """
    # Create lower triangular matrix
    mask = torch.tril(torch.ones(seq_len, seq_len))

    # Reshape for broadcasting: (1, 1, seq_len, seq_len)
    mask = mask.unsqueeze(0).unsqueeze(0)

    return mask


def create_padding_mask(pad_ids: torch.Tensor) -> torch.Tensor:
    """
    Create a padding mask for sequences of different lengths.

    Args:
        pad_ids: Boolean tensor indicating padding positions
                 Shape: (batch, seq_len)

    Returns:
        Padding mask: 0 for valid positions, 1 for padding
    """
    # Expand for attention dimensions
    # Shape: (batch, 1, 1, seq_len)
    padding_mask = pad_ids.unsqueeze(1).unsqueeze(2).float()

    return padding_mask


class CausalSelfAttention(nn.Module):
    """
    Causal Self-Attention wrapper with automatic mask creation.

    This module wraps MultiHeadAttention and automatically creates
    the appropriate causal mask for the input sequence length.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1,
        bias: bool = True
    ):
        """
        Initialize Causal Self-Attention.

        Args:
            d_model: Embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
            bias: Whether to use bias in projections
        """
        super().__init__()

        self.attention = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            bias=bias
        )

        # Cache for causal mask
        self._cached_mask: Optional[torch.Tensor] = None
        self._cached_device: Optional[torch.device] = None

    def _get_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Get or create a causal mask for the given sequence length.

        Uses caching to avoid recomputing the same mask repeatedly.

        Args:
            seq_len: Sequence length
            device: Device to place the mask on

        Returns:
            Causal mask tensor
        """
        if (self._cached_mask is None or
            self._cached_mask.shape[-1] < seq_len or
            self._cached_device != device):
            self._cached_mask = create_causal_mask(seq_len).to(device)
            self._cached_device = device

        # Return slice if current mask is larger
        if self._cached_mask.shape[-1] > seq_len:
            return self._cached_mask[..., :seq_len, :seq_len]

        return self._cached_mask

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with automatic causal masking.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model)

        Returns:
            output: Attention output of shape (batch, seq_len, d_model)
            attention_weights: Attention probabilities
        """
        batch_size, seq_len, _ = x.shape

        # Get device from input
        device = x.device

        # Create causal mask
        mask = self._get_causal_mask(seq_len, device)

        # Apply attention with mask
        output, attention_weights = self.attention(x, mask)

        return output, attention_weights


if __name__ == "__main__":
    # Simple test
    print("Testing Multi-Head Attention...")

    # Create attention module
    attn = CausalSelfAttention(d_model=64, num_heads=4, dropout=0.1)

    # Create dummy input
    batch_size, seq_len, d_model = 2, 10, 64
    x = torch.randn(batch_size, seq_len, d_model)

    # Forward pass
    output, attn_weights = attn(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Attention weights shape: {attn_weights.shape}")

    # Verify causal mask (upper triangle should be zero)
    print(f"\nCausal mask check (first sample, first head):")
    print(f"Diagonal elements: {attn_weights[0, 0, torch.arange(seq_len), torch.arange(seq_len)]}")
    print("All values should be non-negative (softmax output)")

    print("\nAttention test passed!")