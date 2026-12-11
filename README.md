# MiniGPT - A Small Language Model Built From Scratch

**Educational project:** Implement and train a miniature GPT-style language model using PyTorch from randomly initialized weights.

## Current training workflow

The project now uses a from-scratch byte-level BPE tokenizer, document-level
splitting, AdamW, warm-up/cosine learning-rate decay, gradient clipping,
dropout, mixed precision on CUDA, best-validation checkpoints, and
temperature/top-k/top-p generation. No pretrained model or external LLM API is
used.

The bundled `training_data.txt` is only a small AI article. It is useful for
learning the pipeline, but cannot teach a model to write general English. For a
meaningful experiment, download raw text and combine it with the repaired local
corpus:

```powershell
python -m src.download_corpus --output data/raw/wikitext2_train.txt
python -m src.preprocess --input data/training_data.txt data/raw/wikitext2_train.txt --output data/processed/english_corpus.txt
python -m src.train --data-file data/processed/english_corpus.txt --steps 15000 --embedding-dim 192 --num-layers 4 --num-heads 4 --context-length 128 --batch-size 32 --tokenizer-vocab-size 768 --device cuda
python -m src.generate --prompt "The future of AI is" --temperature 0.45 --top-k 8 --top-p 0.9 --repetition-penalty 1.15 --device cuda
```

Use `--input` with multiple UTF-8 text files for a larger or more domain-focused
corpus. The tokenizer is built only from training documents; the validation
documents never contribute vocabulary merges or token windows.

---

## Table of Contents

1. [What is MiniGPT?](#what-is-miniGPT)
2. [What is a Language Model?](#what-is-a-language-model)
3. [Project Structure](#project-structure)
4. [Installation](#installation)
5. [Model Architecture](#model-architecture)
   - [Tokenizer](#tokenizer)
   - [Embeddings](#embeddings)
   - [Self-Attention](#self-attention)
   - [Transformer Blocks](#transformer-blocks)
   - [Output Layer](#output-layer)
6. [Training](#training)
7. [Text Generation](#text-generation)
8. [Using a Custom Dataset](#using-a-custom-dataset)
9. [Running the Project](#running-the-project)

---

## What is MiniGPT?

MiniGPT is a small-scale implementation of a GPT (Generative Pre-trained Transformer) language model. Unlike using pre-trained models from Hugging Face or other providers, MiniGPT is trained from **scratch** with randomly initialized weights.

### Learning Objectives

This project is designed to help you understand:
- How language models convert text to numerical form
- How attention mechanisms work in Transformers
- How backpropagation trains neural networks
- How autoregressive generation produces text

### Model Size

The default configuration is suitable for training on consumer GPUs:
- Embedding dimension: 128
- Attention heads: 4
- Transformer layers: 4
- Context length: 128 tokens
- Total parameters: ~100K-200K (depending on vocabulary)

---

## What is a Language Model?

A language model is a neural network trained to predict the probability of a sequence of words. When given text "The cat sat", it can predict the next word with probabilities like:
- "on" (0.4)
- "in" (0.15)  
- "the" (0.1)
- "up" (0.05)

### Next-Token Prediction

The fundamental task is **next-token prediction**:

```
Input: [The, cat, sat]
Target: [cat, sat, on]  (shifted by 1 position)
```

The model learns by trying to predict the next token at each position and adjusting its weights based on whether it was correct.

---

## Project Structure

```
MiniLLM/
│
├── data/
│   └── training_data.txt      # Sample training data
│
├── checkpoints/                  # Saved model checkpoints
│   ├── best_model.pt            # Best validation loss model
│   └── latest_model.pt          # Most recent training state
│
├── outputs/                      # Generated outputs
│   └── training_curves.png      # Training progress visualization
│
├── src/                          # Source code
│   ├── __init__.py              # Package initialization
│   ├── __main__.py              # Main entry point
│   ├── tokenizer.py             # Character-level tokenizer
│   ├── attention.py               # Multi-head causal attention
│   ├── transformer.py             # Transformer blocks
│   ├── model.py                   # Complete GPT model
│   ├── dataset.py                 # Data loading utilities
│   ├── train.py                   # Training loop
│   ├── generate.py                # Text generation
│   └── utils.py                   # Helper utilities
│
├── tests/                        # Unit tests
│   ├── __init__.py
│   ├── test_tokenizer.py
│   ├── test_model.py
│   └── test_generation.py
│
├── data/                         # Data directory (same as above, for consistency)
│   └── tokenizer.pkl              # Saved vocabulary (auto-generated)
│   └── training_metrics.json      # Training progress (auto-generated)
│
├── config.py                      # Configuration dataclasses
├── requirements.txt               # Python dependencies
├── README.md                      # This file
└── .gitignore                     # Git ignore patterns
```

---

## Installation

### Step 1: Create Virtual Environment

Open PowerShell and navigate to your project directory:

```powershell
cd D:\MiniLLM
python -m venv venv
```

### Step 2: Activate the Virtual Environment

```powershell
.\venv\Scripts\Activate.ps1
```

If you get an execution policy error, run:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```powershell
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

Or for CPU-only PyTorch:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Step 4: Verify Installation

```powershell
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

---

## Model Architecture

### Tokenizer

**File:** `src/tokenizer.py`

The tokenizer converts text to numerical token IDs:

```python
from src.tokenizer import Tokenizer

# Build vocabulary from text
tokenizer = Tokenizer()
tokenizer.build_vocab(["Hello world!", "Machine learning is powerful."])

# Encode text
token_ids = tokenizer.encode("Hello world!")  # [4, 5, 6, 7, 8]

# Decode back to text
text = tokenizer.decode(token_ids)  # "Hello world!"
```

**Key methods:**
- `encode()` - Convert text to token IDs
- `decode()` - Convert token IDs back to text
- `vocab_size` - Number of tokens in vocabulary

### Embeddings

**File:** `src/transformer.py` (in GPTModel class)

Token embeddings map each token ID to a dense vector:

```
Token ID → Embedding Vector → (d_model dimensions)
```

In PyTorch:
```python
self.token_embedding = nn.Embedding(vocab_size, d_model)
```

**Positional embeddings** add information about token positions:
```python
self.positional_embedding = nn.Embedding(context_length, d_model)
```

Mathematically:
```
Final Embedding = TokenEmbedding(token_id) + PositionalEmbedding(position)
```

### Self-Attention

**File:** `src/attention.py`

Self-attention allows each position to attend to all other positions:

```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
```

Where:
- **Query (Q)**: What the current position is looking for
- **Key (K)**: What information each position contains
- **Value (V)**: The actual content to retrieve

**Causal Mask** ensures we can't look at future tokens:

```
Score[i,j] = 0  if j > i  (can't see future)
```

Implementation:
```python
# Causal mask (lower triangular)
mask = torch.tril(torch.ones(seq_len, seq_len))  # [[1,0,0], [1,1,0], [1,1,1]]
attention_scores = attention_scores.masked_fill(mask == 0, -inf)
```

### Transformer Blocks

**File:** `src/transformer.py`

Each block contains:

1. **Multi-Head Attention** - Multiple attention heads in parallel
2. **Residual Connection** - Skip connection for easier training
3. **Layer Normalization** - Normalize across features

```
   Input
     ↓
   LN   ->  Multi-Head Attention  ->  Dropout  ->  +
     ↓                                                  ↙
   LN   ->  Feed-Forward Network  ->  Dropout  ->  +      ->  Output
     ↓                                                  ↙
   Residual                                         Residual
```

**Feed-Forward Network:**
```
FFN(x) = W2 * GELU(W1 * x + b1) + b2
```

GELU activation provides smooth, non-linear transformation.

### Output Layer

**File:** `src/model.py`

The final layers produce logits for next-token prediction:

```
Final LN -> Linear(w/ d_model * vocab_size) -> Logits
```

Cross-entropy loss compares predicted logits with actual next tokens:
```
L = -Σ log P(actual_token | context)
```

---

## Training

**File:** `src/train.py`

### Training Loop

```python
for step in range(max_iterations):
    # Get batch
    input_ids, targets = get_batch(train_data, batch_size)

    # Forward pass
    logits = model(input_ids)

    # Compute loss
    loss = cross_entropy(logits, targets)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()

    # Gradient clipping
    clip_grad_norm_(model.parameters(), max_norm=1.0)

    # Update weights
    optimizer.step()
```

### Optimizer

AdamW with:
- Learning rate: 0.0003
- Betas: (0.9, 0.95)
- Weight decay: 0.01

### Checkpointing

```python
# Save best model
if val_loss < best_val_loss:
    model.save_checkpoint('checkpoints/best_model.pt')

# Save latest
model.save_checkpoint('checkpoints/latest_model.pt')
```

---

## Text Generation

**File:** `src/generate.py`

### Sampling Methods

**Temperature:**
```python
# Lower = more deterministic, Higher = more random
probs = softmax(logits / temperature)
```

**Top-k:**
```python
# Keep only top k most probable tokens
top_k = 40
values, indices = topk(logits, k=top_k)
min_val = values[-1]
logits[logits < min_val] = -inf
```

**Top-p (Nucleus):**
```python
# Keep tokens until cumulative probability >= top_p
sorted_logits = sort(logits)
probs = softmax(sorted_logits)
cumulative = cumsum(probs)
remove_tokens_where(cumulative > top_p)
```

### Generation Process

```python
prompt = "The future of AI is"
for _ in range(max_new_tokens):
    logits = model(input_ids)
    next_token = sample(logits[-1], temperature, top_k, top_p)
    input_ids = append(input_ids, next_token)
    generated_text = decode(input_ids)
```

---

## Using a Custom Dataset

### Prepare Your Data

Create a text file with your training data:

```
data/my_data.txt
```

The file should contain plain text with newlines separating paragraphs.

### Train with Custom Data

```powershell
python -m src.train --data-file data/my_data.txt --steps 3000
```

### Dataset Considerations

**Size matters:**
- Small datasets (<10KB): Model learns only basic patterns
- Medium datasets (100KB-1MB): Model learns vocabulary and some structure
- Large datasets (>10MB): Model can learn complex patterns

**Quality matters:**
- Clean, well-written text produces better results
- Remove typos and formatting errors
- Diverse sources help model generalize

**Note:** A small model trained on small data will produce limited and potentially incoherent text. Do not expect ChatGPT-level output. The model learns by memorizing patterns, not understanding.

---

## Running the Project

### Train the Model

```powershell
cd D:\MiniLLM
python -m src.train --steps 3000
```

Options:
```powershell
python -m src.train --steps 5000 --learning_rate 0.0005 --batch_size 64
python -m src.train --embedding_dim 256 --num_layers 6
```

### Generate Text

```powershell
python -m src.generate --prompt "The future of AI is"
```

Options:
```powershell
python -m src.generate --prompt "Hello world" --max-tokens 100 --temperature 0.9 --top-k 50
python -m src.generate --checkpoint checkpoints/best_model.pt --interactive
```

### Run Tests

```powershell
python -m pytest tests/ -v
```

Or run individual test files:
```powershell
python tests/test_tokenizer.py
python tests/test_model.py
```

### Check CUDA Availability

```powershell
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0)}' if torch.cuda.is_available() else 'CPU only')"
```

---

## Key Concepts Explained

### What is Backpropagation?

Backpropagation computes gradients of the loss with respect to each weight:

```
∂L/∂W = ∂L/∂y * ∂y/∂output * ∂output/∂hidden * ... * ∂hidden/∂W
```

These gradients tell us how to adjust each weight to reduce loss.

### What is AdamW?

AdamW is an adaptive optimizer that:
1. Maintains moving averages of gradients (first moment)
2. Maintains moving averages of squared gradients (second moment)
3. Updates weights using adaptive learning rates per parameter

The "W" indicates decoupled weight decay (better L2 regularization).

### What are Epochs vs Iterations?

- **Iteration**: One forward/backward pass on one batch
- **Epoch**: One complete pass through the entire training dataset

For language models, we typically use iterations because datasets can be huge.

---

## Troubleshooting

### "CUDA out of memory"

Reduce batch size or model size:
```powershell
python -m src.train --batch_size 16 --embedding_dim 64
```

### "No such file or directory: training_data.txt"

Make sure you're in the correct directory or specify the path:
```powershell
python -m src.train --data-file data/training_data.txt
```

### "RuntimeError: CUDA error: out of memory"

Your model is too large for the GPU. Reduce the configuration:
```powershell
python -m src.train --embedding_dim 64 --num_layers 2 --num_heads 2
```

---

## License

This is an educational project. Feel free to use and modify it for learning purposes.