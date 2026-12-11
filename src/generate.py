"""
MiniGPT Text Generation Module

This module implements text generation for a trained MiniGPT model.

Text Generation Process:
    1. Load model from checkpoint
    2. Tokenize the input prompt
    3. Autoregressively predict one token at a time
    4. Apply temperature and top-k/top-p sampling
    5. Append generated tokens to the prompt

Sampling Methods:
    - Temperature: Adjusts the sharpness of the probability distribution.
      Higher temperature = more random, Lower temperature = more deterministic.

    - Top-k: Keeps only the top k most probable tokens.

    - Top-p (nucleus): Keeps tokens until cumulative probability >= top_p.
"""

import argparse
import os
import sys
from typing import Optional, Dict, Any

import torch
import torch.nn.functional as F

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tokenizer import Tokenizer
from src.model import GPTModel
from config import Config, create_config_from_args


def load_checkpoint(model_path: str, device: torch.device) -> tuple[GPTModel, Dict[str, Any]]:
    """
    Load a model from checkpoint.

    Args:
        model_path: Path to the checkpoint file
        device: Device to load the model to

    Returns:
        Tuple of (model, checkpoint_info)
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    # Checkpoints contain tensors and plain metadata only.  Restrict loading to
    # those safe values instead of enabling pickle-based object loading.
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)

    # Extract model configuration
    config_dict = checkpoint.get('model_config', {})

    # Create model instance
    model = GPTModel(
        vocab_size=config_dict.get('vocab_size', 1000),
        d_model=config_dict.get('d_model', 128),
        num_heads=config_dict.get('num_heads', 4),
        num_layers=config_dict.get('num_layers', 4),
        context_length=config_dict.get('context_length', 128),
        dropout=config_dict.get('dropout', 0.1),
        max_new_tokens=checkpoint.get('config', {}).get('generation', {}).get('max_new_tokens', 256)
    )

    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])

    # Move to device
    model = model.to(device)
    model.eval()  # Set to evaluation mode

    return model, checkpoint


def sample_logits(
    logits: torch.Tensor,
    temperature: float = 0.45,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None
) -> torch.Tensor:
    """
    Sample from logits with temperature and top-k/top-p filtering.

    Args:
        logits: Unnormalized log probabilities
        temperature: Temperature for sampling
        top_k: Top-k sampling parameter
        top_p: Top-p (nucleus) sampling parameter

    Returns:
        Probability distribution after filtering
    """
    # Apply temperature
    if temperature > 0:
        logits = logits / temperature
    else:
        # temperature = 0 means deterministic (argmax)
        # Set to very small value to avoid division by zero
        logits = logits / 1e-10

    # Apply top-k filtering
    if top_k is not None and top_k > 0:
        top_k = min(top_k, logits.size(-1))
        # Get the k-th largest value
        kth_value = torch.topk(logits, top_k).values[-1]
        # Mask all values smaller than k-th
        logits = torch.where(
            logits >= kth_value,
            logits,
            torch.full_like(logits, float('-inf'))
        )

    # Apply top-p (nucleus) filtering
    if top_p is not None and top_p < 1.0:
        # Sort logits in descending order
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)

        # Compute cumulative probabilities
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(probs, dim=-1)

        # Find the cutoff
        cutoff = cumulative_probs > top_p

        # Shift to the right to keep the cutoff token
        cutoff[..., 1:] = cutoff[..., :-1].clone()
        cutoff[..., 0] = 0

        # Set masked tokens to -inf
        sorted_logits[cutoff] = float('-inf')

        # Restore original order
        logits = torch.zeros_like(logits).scatter_(
            -1, sorted_indices, sorted_logits
        )

    # Convert to probabilities
    probs = torch.softmax(logits, dim=-1)

    return probs


def generate_text(
    model: GPTModel,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    device: torch.device = None,
    stop_strings: Optional[list[str]] = None,
    repetition_penalty: float = 1.15,
) -> str:
    """
    Generate text from a prompt.

    Args:
        model: The trained GPT model
        tokenizer: Tokenizer for encoding/decoding
        prompt: Starting text string
        max_new_tokens: Maximum number of tokens to generate
        temperature: Sampling temperature (higher = more random)
        top_k: Keep only top k tokens
        top_p: Nucleus sampling parameter
        device: Device to use
        stop_strings: Strings at which to stop generation

    Returns:
        Generated text string
    """
    if device is None:
        device = next(model.parameters()).device

    # Set model to eval mode for generation
    model.eval()

    # A human prompt such as "The future of AI is" normally ends at a word
    # boundary. Byte BPE can otherwise continue its final token as "issued".
    # Supply the intended boundary while retaining the user's original prompt
    # in the returned text.
    tokenization_prompt = prompt
    if prompt and not prompt[-1].isspace() and (prompt[-1].isalnum() or prompt[-1] in "'\""):
        tokenization_prompt += " "
    prompt_ids = tokenizer.encode(tokenization_prompt)

    # Handle empty prompt - use BOS token as starting point
    if len(prompt_ids) == 0:
        prompt_ids = [tokenizer.bos_id]

    input_ids = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)

    # Track generated tokens
    generated_ids = prompt_ids.copy()

    # Remember if we added BOS token (don't include in final output)
    started_with_bos = (prompt == "")

    # Generate tokens
    for i in range(max_new_tokens):
        # Limit context to model's maximum
        if input_ids.shape[1] > model.context_length:
            input_ids = input_ids[:, -model.context_length:]

        # Forward pass
        with torch.no_grad():
            logits = model(input_ids)

            # Get logits for the last token
            last_logits = logits[0, -1, :]

            # Never generate control tokens that were only used as document
            # boundaries/padding during training.
            last_logits[tokenizer.pad_id] = float('-inf')
            last_logits[tokenizer.bos_id] = float('-inf')
            if tokenizer.unk_id != tokenizer.eos_id:
                last_logits[tokenizer.unk_id] = float('-inf')

            # Penalise only tokens already emitted. This is a gentle decoding
            # aid, not a substitute for a well-trained model.
            if repetition_penalty and repetition_penalty > 1.0:
                for token_id in set(generated_ids):
                    if token_id >= 4:
                        last_logits[token_id] = (last_logits[token_id] / repetition_penalty
                                                 if last_logits[token_id] > 0
                                                 else last_logits[token_id] * repetition_penalty)

            # Sample from logits
            probs = sample_logits(last_logits, temperature=temperature, top_k=top_k, top_p=top_p)

            # Sample token
            next_token = torch.multinomial(probs, num_samples=1).item()

        # Check for end of sequence
        if next_token == tokenizer.eos_id:
            break

        # Append to generated tokens
        generated_ids.append(next_token)

        # Update input for next iteration
        input_ids = torch.cat([input_ids, torch.tensor([[next_token]], device=device)], dim=1)

        # Check stop strings
        if stop_strings:
            for stop_str in stop_strings:
                if stop_str in tokenizer.decode(generated_ids):
                    break
            else:
                continue
            break

    # Decode generated text
    tokens_to_decode = generated_ids.copy()

    # If we added BOS token for empty prompt, remove it from output
    if started_with_bos:
        tokens_to_decode = tokens_to_decode[1:]

    generated_text = tokenizer.decode_clean(tokens_to_decode)

    # Always set model to eval mode after generation (standard for inference)
    model.eval()

    return generated_text


def interactive_generation(model: GPTModel, tokenizer: Tokenizer, device: torch.device):
    """
    Interactive text generation loop.

    Args:
        model: Trained model
        tokenizer: Tokenizer
        device: Device to use
    """
    print("\n" + "="*60)
    print("Interactive Text Generation")
    print("Type 'quit' to exit, 'clear' to clear context")
    print("="*60)

    context = ""

    while True:
        try:
            # Get user input
            user_input = input("\n> ").strip()

            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break

            if user_input.lower() in ['clear', 'reset']:
                context = ""
                print("Context cleared.")
                continue

            # Combine with previous context
            prompt = context + user_input

            # Generate
            print(f"\nGenerating from: {prompt[:50]}{'...' if len(prompt) > 50 else ''}")
            generated = generate_text(
                model, tokenizer, prompt,
                max_new_tokens=200,
                temperature=0.8,
                top_k=40,
                top_p=0.9,
                device=device
            )

            # Update context (keep last 512 tokens for efficiency)
            new_text = generated[len(prompt):]
            context = (prompt + generated)[-512:]

            print(f"\n{generated}")

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


def main():
    """Main entry point for text generation."""
    parser = argparse.ArgumentParser(description='Generate text with MiniGPT')

    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pt',
                        help='Path to model checkpoint')
    parser.add_argument('--tokenizer', type=str, default='data/tokenizer.pkl',
                        help='Path to tokenizer file')
    parser.add_argument('--prompt', type=str, default=None,
                        help='Text prompt for generation')
    parser.add_argument('--max-tokens', type=int, default=256,
                        help='Maximum tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.45,
                        help='Sampling temperature')
    parser.add_argument('--top-k', type=int, default=8,
                        help='Top-k sampling parameter')
    parser.add_argument('--top-p', type=float, default=0.9,
                        help='Top-p nucleus sampling parameter')
    parser.add_argument('--repetition-penalty', type=float, default=1.15,
                        help='Penalty above 1.0 discourages repeated BPE tokens')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cuda', 'cpu'],
                        help='Device to use')
    parser.add_argument('--interactive', action='store_true',
                        help='Run in interactive mode')

    args = parser.parse_args()

    # Determine device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    print(f"\nUsing device: {device}")

    # Load tokenizer
    if os.path.exists(args.tokenizer):
        print(f"Loading tokenizer from {args.tokenizer}")
        tokenizer = Tokenizer.load(args.tokenizer)
    else:
        raise FileNotFoundError(
            f"Tokenizer file not found: {args.tokenizer}. A tokenizer is part of a trained model; "
            "restore the matching file or retrain.")

    # Load model
    print(f"Loading model from {args.checkpoint}")
    model, checkpoint_info = load_checkpoint(args.checkpoint, device)
    metadata = checkpoint_info.get('tokenizer_metadata')
    if metadata:
        if metadata.get('vocab_size') != tokenizer.vocab_size:
            raise ValueError("Tokenizer vocabulary size does not match this checkpoint.")
        if metadata.get('fingerprint') != tokenizer.fingerprint:
            raise ValueError("Tokenizer contents do not match this checkpoint. Use its matching tokenizer.pkl.")
    elif tokenizer.vocab_size != model.vocab_size:
        raise ValueError("Legacy checkpoint and tokenizer have different vocabulary sizes.")

    print(f"\nModel loaded:")
    print(f"  Vocab size: {checkpoint_info['model_config']['vocab_size']}")
    print(f"  Layers: {checkpoint_info['model_config']['num_layers']}")
    if 'step' in checkpoint_info:
        print(f"  Training step: {checkpoint_info['step']}")

    # Generate text
    if args.interactive:
        interactive_generation(model, tokenizer, device)
    elif args.prompt:
        prompt = args.prompt
        generated = generate_text(
            model, tokenizer, prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            device=device
        )

        print(f"\nPrompt: {prompt}")
        print(f"Generated: {generated}")
    else:
        # Default prompt
        print("\nNo prompt provided. Use --prompt to specify text.")
        print("\nExample prompts:")
        print('  "The future of AI is"')
        print('  "Once upon a time"')
        print('  "Machine learning is"')

        # Try a default prompt
        default_prompt = "The future of artificial intelligence"
        print(f"\nTrying default prompt: {default_prompt}")

        generated = generate_text(
            model, tokenizer, default_prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            device=device
        )

        print(f"\nPrompt: {default_prompt}")
        print(f"Generated: {generated}")


if __name__ == "__main__":
    main()
