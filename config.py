"""
MiniGPT Configuration Module

This module contains all configuration parameters for the MiniGPT language model.
These values can be modified to experiment with different model sizes and training settings.
"""

from dataclasses import dataclass, field
from typing import Optional
import json


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    # Embedding dimension (size of token representation vectors)
    embedding_dim: int = 128

    # Number of attention heads in multi-head attention
    num_heads: int = 4

    # Number of Transformer blocks (layers)
    num_layers: int = 4

    # Maximum sequence length (context window)
    context_length: int = 128

    # Dropout rate for regularization
    dropout: float = 0.1

    # Vocabulary size (will be set during tokenizer build)
    vocab_size: int = 0

    # Target BPE vocabulary. The actual size can be smaller for a tiny corpus.
    tokenizer_vocab_size: int = 512

    def __post_init__(self):
        """Validate configuration after initialization."""
        # Ensure embedding dimension is divisible by number of heads
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError(
                f"embedding_dim ({self.embedding_dim}) must be divisible "
                f"by num_heads ({self.num_heads})"
            )

        # Ensure context length is reasonable
        if self.context_length <= 0:
            raise ValueError("context_length must be positive")


@dataclass
class TrainingConfig:
    """Training hyperparameters configuration."""
    # Batch size for training
    batch_size: int = 32

    # Initial learning rate
    learning_rate: float = 0.0003

    # Maximum number of training iterations (not epochs)
    max_iterations: int = 5000

    # Optimizer weight decay
    weight_decay: float = 0.01

    # Gradient clipping threshold
    max_grad_norm: float = 1.0

    # Gradient clipping enabled
    gradient_clipping: bool = True

    # Early stopping patience (steps without improvement)
    early_stopping_patience: int = 12  # validation checks without improvement

    # Validation frequency (steps between validation checks)
    validation_interval: int = 100

    # Average this many randomly sampled batches for less noisy validation.
    evaluation_batches: int = 20

    # Linear warm-up then cosine learning-rate decay.
    warmup_steps: int = 100
    min_learning_rate_ratio: float = 0.1

    # Documents, rather than individual token windows, are split to avoid leak.
    train_ratio: float = 0.9

    # Checkpoint save frequency (steps between saves)
    checkpoint_interval: int = 500

    # Best model save path
    best_model_path: str = "checkpoints/best_model.pt"

    # Latest model save path
    latest_model_path: str = "checkpoints/latest_model.pt"


@dataclass
class GenerationConfig:
    """Text generation configuration."""
    # Maximum tokens to generate
    max_new_tokens: int = 256

    # Temperature for sampling (higher = more random)
    temperature: float = 0.45

    # Top-k sampling parameter (keep top k tokens)
    top_k: int = 8

    # Top-p nucleus sampling parameter
    top_p: float = 0.9

    # Prompt for generation (can be overridden at runtime)
    prompt: str = ""


@dataclass
class Config:
    """Main configuration combining all settings."""
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    # Random seed for reproducibility
    seed: int = 42

    # Device: 'cuda', 'cpu', or 'auto'
    device: str = "auto"

    # Data directory path
    data_dir: str = "data"

    # Training data file
    training_data_file: str = "data/training_data.txt"

    @property
    def latest_checkpoint(self) -> str:
        """Get the path to the latest model checkpoint."""
        return self.training.latest_model_path

    @property
    def best_checkpoint(self) -> str:
        """Get the path to the best model checkpoint."""
        return self.training.best_model_path

    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        return {
            'model': {
                'embedding_dim': self.model.embedding_dim,
                'num_heads': self.model.num_heads,
                'num_layers': self.model.num_layers,
                'context_length': self.model.context_length,
                'dropout': self.model.dropout,
                'vocab_size': self.model.vocab_size,
                'tokenizer_vocab_size': self.model.tokenizer_vocab_size,
            },
            'training': {
                'batch_size': self.training.batch_size,
                'learning_rate': self.training.learning_rate,
                'max_iterations': self.training.max_iterations,
                'weight_decay': self.training.weight_decay,
                'max_grad_norm': self.training.max_grad_norm,
                'gradient_clipping': self.training.gradient_clipping,
                'early_stopping_patience': self.training.early_stopping_patience,
                'validation_interval': self.training.validation_interval,
                'checkpoint_interval': self.training.checkpoint_interval,
                'evaluation_batches': self.training.evaluation_batches,
                'warmup_steps': self.training.warmup_steps,
                'min_learning_rate_ratio': self.training.min_learning_rate_ratio,
                'train_ratio': self.training.train_ratio,
            },
            'generation': {
                'max_new_tokens': self.generation.max_new_tokens,
                'temperature': self.generation.temperature,
                'top_k': self.generation.top_k,
                'top_p': self.generation.top_p,
            },
            'seed': self.seed,
            'device': self.device,
            'data_dir': self.data_dir,
            'training_data_file': self.training_data_file,
        }

    def save(self, path: str) -> None:
        """Save configuration to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'Config':
        """Load configuration from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)

        model = ModelConfig(**data['model'])
        training = TrainingConfig(**data['training'])
        generation = GenerationConfig(**data['generation'])

        return cls(
            model=model,
            training=training,
            generation=generation,
            seed=data.get('seed', 42),
            device=data.get('device', 'auto'),
            data_dir=data.get('data_dir', 'data'),
            training_data_file=data.get('training_data_file', 'data/training_data.txt'),
        )


# Default configuration instance
default_config = Config()


def get_config() -> Config:
    """Get the default configuration instance."""
    return default_config


def create_config_from_args(args) -> Config:
    """Create configuration from command-line arguments."""
    config = Config()

    if hasattr(args, 'embedding_dim'):
        config.model.embedding_dim = args.embedding_dim
    if hasattr(args, 'num_heads'):
        config.model.num_heads = args.num_heads
    if hasattr(args, 'num_layers'):
        config.model.num_layers = args.num_layers
    if hasattr(args, 'context_length'):
        config.model.context_length = args.context_length
    if hasattr(args, 'dropout'):
        config.model.dropout = args.dropout
    if hasattr(args, 'batch_size'):
        config.training.batch_size = args.batch_size
    if hasattr(args, 'learning_rate'):
        config.training.learning_rate = args.learning_rate
    if hasattr(args, 'max_iterations'):
        config.training.max_iterations = args.max_iterations
    if hasattr(args, 'steps'):
        config.training.max_iterations = args.steps
    if hasattr(args, 'seed'):
        config.seed = args.seed
    if hasattr(args, 'device'):
        config.device = args.device
    if hasattr(args, 'data_file'):
        config.training_data_file = args.data_file
    if hasattr(args, 'prompt'):
        config.generation.prompt = args.prompt
    if hasattr(args, 'max_new_tokens'):
        config.generation.max_new_tokens = args.max_new_tokens
    if hasattr(args, 'temperature'):
        config.generation.temperature = args.temperature
    if hasattr(args, 'top_k'):
        config.generation.top_k = args.top_k
    if hasattr(args, 'top_p'):
        config.generation.top_p = args.top_p

    return config
