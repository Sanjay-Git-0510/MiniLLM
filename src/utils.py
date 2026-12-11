"""
MiniGPT Utilities Module

This module provides utility functions for:
- Configuration management
- Logging and metrics
- Checkpoint handling
- Helper functions for training
"""

import os
import json
import time
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime
from pathlib import Path

import torch
import numpy as np


def ensure_dir(path: str) -> None:
    """Ensure a directory exists, create if it doesn't."""
    os.makedirs(path, exist_ok=True)


def save_json(data: Dict[str, Any], path: str) -> None:
    """Save dictionary to JSON file."""
    ensure_dir(os.path.dirname(path))
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


def load_json(path: str) -> Dict[str, Any]:
    """Load dictionary from JSON file."""
    with open(path, 'r') as f:
        return json.load(f)


def get_timestamp() -> str:
    """Get current timestamp string."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def format_time(seconds: float) -> str:
    """Format seconds into human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


class Logger:
    """Simple logger for training progress."""

    def __init__(self, log_file: Optional[str] = None):
        """Initialize logger."""
        self.log_file = log_file
        if log_file:
            ensure_dir(os.path.dirname(log_file))

    def log(self, message: str, print_msg: bool = True) -> None:
        """Log a message."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{timestamp}] {message}"

        if print_msg:
            print(message)

        if self.log_file:
            with open(self.log_file, 'a') as f:
                f.write(log_entry + '\n')

    def log_metric(self, name: str, value: float, step: int) -> None:
        """Log a metric value."""
        self.log(f"{name}: {value:.4f} (step {step})")


class AverageMeter:
    """Track average of values during training."""

    def __init__(self, name: str):
        """Initialize average meter."""
        self.name = name
        self.reset()

    def reset(self) -> None:
        """Reset the meter."""
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        """Update with new value."""
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def compute_perplexity(loss: float) -> float:
    """Compute perplexity from cross-entropy loss."""
    return np.exp(loss)


def compute_bpc(loss: float) -> float:
    """Compute bits per character from cross-entropy loss."""
    return loss / np.log(2)


def truncate_sequence(
    tokens: List[int],
    max_length: int,
    truncation_side: str = 'right'
) -> List[int]:
    """
    Truncate sequence to maximum length.

    Args:
        tokens: Token ID list
        max_length: Maximum allowed length
        truncation_side: 'left' or 'right'

    Returns:
        Truncated sequence
    """
    if len(tokens) <= max_length:
        return tokens

    if truncation_side == 'right':
        return tokens[-max_length:]
    else:
        return tokens[:max_length]


def pad_sequence(
    tokens: List[int],
    max_length: int,
    pad_token_id: int = 0
) -> List[int]:
    """
    Pad sequence to maximum length.

    Args:
        tokens: Token ID list
        max_length: Target length
        pad_token_id: Token ID for padding

    Returns:
        Padded sequence
    """
    if len(tokens) >= max_length:
        return tokens[:max_length]

    return tokens + [pad_token_id] * (max_length - len(tokens))


def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Collate function for DataLoader.

    Args:
        batch: List of (input, target) tuples

    Returns:
        Stacked batch tensors
    """
    inputs, targets = zip(*batch)
    return torch.stack(inputs), torch.stack(targets)


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """
    Count model parameters.

    Returns:
        Dictionary with total, trainable, and non-trainable counts
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable = total - trainable

    return {
        'total': total,
        'trainable': trainable,
        'non_trainable': non_trainable
    }


def print_model_summary(model: torch.nn.Module) -> None:
    """Print a summary of model parameters."""
    params = count_parameters(model)

    print(f"\nModel Parameters:")
    print(f"  Total: {params['total']:,}")
    print(f"  Trainable: {params['trainable']:,}")
    print(f"  Non-trainable: {params['non_trainable']:,}")
    print(f"  Memory (float32): {params['total'] * 4 / 1024**2:.2f} MB")
    print(f"  Memory (fp16): {params['total'] * 2 / 1024**2:.2f} MB")


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # For deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_lr(optimizer: torch.optim.Optimizer) -> float:
    """Get current learning rate from optimizer."""
    for param_group in optimizer.param_groups:
        return param_group['lr']
    return 0.0


def lr_lambda(step: int, warmup_steps: int, total_steps: int, min_lr: float = 0.0) -> float:
    """
    Learning rate scheduling function.

    Linear warmup followed by linear decay.

    Args:
        step: Current step
        warmup_steps: Number of warmup steps
        total_steps: Total number of training steps
        min_lr: Minimum learning rate (as fraction of base)

    Returns:
        Learning rate multiplier
    """
    if step < warmup_steps:
        # Linear warmup
        return step / max(1, warmup_steps)

    # Linear decay
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return max(min_lr, 1.0 - progress)


if __name__ == "__main__":
    # Simple test
    print("Testing utilities...")

    # Test AverageMeter
    meter = AverageMeter("test")
    for i in range(10):
        meter.update(i * 0.1)
    print(f"Average: {meter.avg:.4f}")

    # Test parameters count
    model = torch.nn.Linear(100, 100)
    params = count_parameters(model)
    print(f"Model params: {params}")

    print("\nUtilities test passed!")