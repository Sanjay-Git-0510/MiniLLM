"""Leakage-safe document datasets for next-token language modelling."""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from .preprocess import load_documents
from .tokenizer import Tokenizer


class TextDataset(Dataset):
    """Fixed-length causal examples that never cross a document boundary.

    Short final examples are padded; callers must use ``pad_id`` as the
    cross-entropy ``ignore_index``. This lets a document-level split remain
    strict instead of leaking a paragraph's neighbouring tokens into validation.
    """

    def __init__(self, documents: Sequence[str] | str, tokenizer: Tokenizer,
                 context_length: int, stride: int | None = None) -> None:
        if context_length < 2:
            raise ValueError("context_length must be at least 2")
        if isinstance(documents, str):
            documents = [documents]
        self.tokenizer, self.context_length = tokenizer, context_length
        self.stride = stride or max(1, context_length // 2)
        self._sequences: List[List[int]] = []
        self._starts: List[Tuple[int, int]] = []
        for document in documents:
            ids = tokenizer.encode(document, add_bos=True, add_eos=True)
            if len(ids) < 2:
                continue
            sequence_index = len(self._sequences)
            self._sequences.append(ids)
            for start in range(0, len(ids) - 1, self.stride):
                self._starts.append((sequence_index, start))
        if not self._starts:
            raise ValueError("Dataset contains no usable token pairs")

    def __len__(self) -> int:
        return len(self._starts)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sequence_index, start = self._starts[index]
        sequence = self._sequences[sequence_index]
        inputs = sequence[start:start + self.context_length]
        targets = sequence[start + 1:start + self.context_length + 1]
        input_pad_count = self.context_length - len(inputs)
        target_pad_count = self.context_length - len(targets)
        if input_pad_count:
            inputs += [self.tokenizer.pad_id] * input_pad_count
        if target_pad_count:
            targets += [self.tokenizer.pad_id] * target_pad_count
        return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


def load_text_data(file_path: str) -> str:
    """Compatibility helper: return a checked UTF-8 file unchanged."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Data file not found: {file_path}")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Data file is empty: {file_path}")
    return text


def get_train_val_documents(documents: Sequence[str], train_ratio: float = 0.9,
                            seed: int = 42) -> Tuple[List[str], List[str]]:
    """Deterministically split whole documents, never tokens or windows."""
    if not 0.5 <= train_ratio < 1.0:
        raise ValueError("train_ratio must be in [0.5, 1.0)")
    if len(documents) < 2:
        raise ValueError("Need at least two documents for a leakage-free train/validation split")
    order = list(range(len(documents)))
    random.Random(seed).shuffle(order)
    split = max(1, min(len(documents) - 1, int(len(documents) * train_ratio)))
    train_indices, validation_indices = order[:split], order[split:]
    return [documents[i] for i in train_indices], [documents[i] for i in validation_indices]


def get_train_val_datasets(data_path: str, tokenizer: Tokenizer, context_length: int,
                           train_ratio: float = 0.9, seed: int = 42) -> Tuple[TextDataset, TextDataset]:
    documents = load_documents([data_path])
    train_documents, validation_documents = get_train_val_documents(documents, train_ratio, seed)
    return (TextDataset(train_documents, tokenizer, context_length),
            TextDataset(validation_documents, tokenizer, context_length))


def get_batch(dataset: TextDataset, batch_size: int, device: torch.device | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
    indices = torch.randint(len(dataset), (batch_size,)).tolist()
    inputs, targets = zip(*(dataset[index] for index in indices))
    x, y = torch.stack(inputs), torch.stack(targets)
    return (x.to(device, non_blocking=True), y.to(device, non_blocking=True)) if device else (x, y)
