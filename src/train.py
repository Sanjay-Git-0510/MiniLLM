"""Training entry point for the from-scratch MiniGPT model."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from config import Config, create_config_from_args
from src.dataset import TextDataset, get_batch, get_train_val_documents
from src.model import GPTModel
from src.preprocess import corpus_report, load_documents
from src.tokenizer import Tokenizer


def get_device(config: Config) -> torch.device:
    if config.device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable; using CPU.")
        return torch.device("cpu")
    return torch.device("cuda" if config.device == "auto" and torch.cuda.is_available() else config.device)


def setup_seed(seed: int) -> None:
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def learning_rate_multiplier(step: int, warmup_steps: int, total_steps: int,
                             min_ratio: float) -> float:
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def estimate_loss(model: GPTModel, dataset: TextDataset, batch_size: int,
                  batches: int, device: torch.device, pad_id: int) -> float:
    model.eval()
    losses = []
    for _ in range(min(batches, max(1, len(dataset)))):
        inputs, targets = get_batch(dataset, batch_size, device)
        logits = model(inputs)
        losses.append(F.cross_entropy(logits.reshape(-1, model.vocab_size),
                                      targets.reshape(-1), ignore_index=pad_id).item())
    model.train()
    return sum(losses) / len(losses)


def save_metrics(metrics: List[Dict[str, Any]], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def train(config: Config) -> Dict[str, Any]:
    device = get_device(config)
    setup_seed(config.seed)
    if device.type == "cuda":
        # RTX cards benefit from TF32 while preserving fp32 accumulation.
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"Using device: {device}" +
          (f" ({torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory // 2**20} MiB)"
           if device.type == "cuda" else ""))

    documents = load_documents([config.training_data_file])
    report = corpus_report(documents)
    print(f"Corpus: {report['documents']} documents, {report['words']} words, {report['characters']} characters")
    train_documents, validation_documents = get_train_val_documents(
        documents, config.training.train_ratio, config.seed)

    # Crucial: build vocabulary from training documents only. Validation gets
    # byte fallback rather than vocabulary information leaked from its text.
    tokenizer = Tokenizer(vocab_size=config.model.tokenizer_vocab_size)
    tokenizer.build_vocab(train_documents)
    tokenizer_path = os.path.join(config.data_dir, "tokenizer.pkl")
    tokenizer.save(tokenizer_path)
    config.model.vocab_size = tokenizer.vocab_size

    train_dataset = TextDataset(train_documents, tokenizer, config.model.context_length)
    validation_dataset = TextDataset(validation_documents, tokenizer, config.model.context_length)
    print(f"Split: {len(train_documents)} train / {len(validation_documents)} validation documents; "
          f"{len(train_dataset)} / {len(validation_dataset)} windows")

    model = GPTModel(vocab_size=tokenizer.vocab_size, d_model=config.model.embedding_dim,
                     num_heads=config.model.num_heads, num_layers=config.model.num_layers,
                     context_length=config.model.context_length, dropout=config.model.dropout,
                     max_new_tokens=config.generation.max_new_tokens).to(device)
    print(f"Model: {model.count_parameters():,} trainable parameters; vocab={tokenizer.vocab_size}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.training.learning_rate,
                                  betas=(0.9, 0.95), weight_decay=config.training.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: learning_rate_multiplier(
            step, config.training.warmup_steps, config.training.max_iterations,
            config.training.min_learning_rate_ratio))
    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    Path(config.training.best_model_path).parent.mkdir(parents=True, exist_ok=True)
    Path(config.training.latest_model_path).parent.mkdir(parents=True, exist_ok=True)

    metrics: List[Dict[str, Any]] = []
    best_validation = float("inf")
    checks_without_improvement = 0
    start_time = time.perf_counter()
    final_step = 0
    try:
        for step in range(1, config.training.max_iterations + 1):
            final_step = step
            inputs, targets = get_batch(train_dataset, config.training.batch_size, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(inputs)
                loss = F.cross_entropy(logits.reshape(-1, tokenizer.vocab_size),
                                       targets.reshape(-1), ignore_index=tokenizer.pad_id)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            if step % config.training.validation_interval == 0 or step == 1:
                train_loss = estimate_loss(model, train_dataset, config.training.batch_size,
                                           config.training.evaluation_batches, device, tokenizer.pad_id)
                validation_loss = estimate_loss(model, validation_dataset, config.training.batch_size,
                                                config.training.evaluation_batches, device, tokenizer.pad_id)
                learning_rate = optimizer.param_groups[0]["lr"]
                metric = {"step": step, "train_loss": train_loss, "val_loss": validation_loss,
                          "perplexity": math.exp(min(validation_loss, 20)), "learning_rate": learning_rate,
                          "grad_norm": float(grad_norm), "elapsed_seconds": time.perf_counter() - start_time}
                metrics.append(metric)
                print(f"step {step:5d} | train {train_loss:.4f} | val {validation_loss:.4f} "
                      f"| ppl {metric['perplexity']:.1f} | lr {learning_rate:.2e}")
                if validation_loss < best_validation:
                    best_validation = validation_loss
                    checks_without_improvement = 0
                    model.save_checkpoint(config.training.best_model_path, optimizer=optimizer, step=step,
                                          loss=validation_loss, config_dict=config.to_dict(),
                                          tokenizer_metadata=tokenizer.metadata(), scheduler=scheduler,
                                          scaler=scaler)
                else:
                    checks_without_improvement += 1
                if checks_without_improvement >= config.training.early_stopping_patience:
                    print(f"Early stopping after {checks_without_improvement} validation checks without improvement.")
                    break
            if step % config.training.checkpoint_interval == 0:
                model.save_checkpoint(config.training.latest_model_path, optimizer=optimizer, step=step,
                                      loss=float(loss), config_dict=config.to_dict(),
                                      tokenizer_metadata=tokenizer.metadata(), scheduler=scheduler, scaler=scaler)
    except KeyboardInterrupt:
        print("Training interrupted; saving the latest state.")

    model.save_checkpoint(config.training.latest_model_path, optimizer=optimizer, step=final_step,
                          loss=float(loss) if final_step else None, config_dict=config.to_dict(),
                          tokenizer_metadata=tokenizer.metadata(), scheduler=scheduler, scaler=scaler)
    save_metrics(metrics, os.path.join(config.data_dir, "training_metrics.json"))
    elapsed = time.perf_counter() - start_time
    print(f"Finished at step {final_step} in {elapsed:.1f}s. Best validation loss: {best_validation:.4f}")
    return {"final_step": final_step, "elapsed_time": elapsed, "best_val_loss": best_validation,
            "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MiniGPT from scratch")
    parser.add_argument("--data-file", default="data/processed/training_data.txt")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--embedding-dim", "--embedding_dim", dest="embedding_dim", type=int, default=192)
    parser.add_argument("--num-heads", "--num_heads", dest="num_heads", type=int, default=4)
    parser.add_argument("--num-layers", "--num_layers", dest="num_layers", type=int, default=4)
    parser.add_argument("--context-length", "--context_length", dest="context_length", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--tokenizer-vocab-size", type=int, default=512)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=32)
    parser.add_argument("--learning-rate", "--learning_rate", dest="learning_rate", type=float, default=3e-4)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--validation-interval", type=int, default=100)
    parser.add_argument("--early-stopping-patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()
    config = create_config_from_args(args)
    config.model.tokenizer_vocab_size = args.tokenizer_vocab_size
    config.training.validation_interval = args.validation_interval
    config.training.early_stopping_patience = args.early_stopping_patience
    config.data_dir = args.data_dir
    train(config)


if __name__ == "__main__":
    main()
