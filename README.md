# TinyStoriesGPT-2
# TinyStoriesGPT-2

A GPT-2 style decoder-only Transformer trained from scratch in PyTorch on the **TinyStories** dataset.

The goal of this project was to build and train a language model from the ground up while understanding the architecture and training process behind GPT-style models.

## Overview

This project implements a decoder-only Transformer based on the GPT-2 architecture.

The model is trained using next-token prediction: given a sequence of tokens, the model learns to predict the next token in the sequence.

I built the model in PyTorch and trained it on TinyStories to experiment with:

* Transformer architecture
* Causal self-attention
* Multi-head attention
* Feed-forward networks
* Token and positional embeddings
* Layer normalization
* Residual connections
* Cross-entropy language-model training
* Autoregressive text generation

## Model Configuration

The model uses a configuration comparable to the GPT-2 Medium architecture:

```python
block_size = 1024
n_embd = 768
n_head = 12
n_layer = 12
vocab_size = 50257
```

| Parameter           |  Value |
| ------------------- | -----: |
| Context Length      |   1024 |
| Embedding Dimension |    768 |
| Attention Heads     |     12 |
| Transformer Layers  |     12 |
| Vocabulary Size     | 50,257 |

The model uses approximately **355M parameters**.

## Architecture

The model follows the standard decoder-only Transformer structure:

```text
Input Text
    ↓
Tokenizer
    ↓
Token Embeddings + Positional Information
    ↓
Transformer Block
    ├── LayerNorm
    ├── Multi-Head Causal Self-Attention
    ├── Residual Connection
    ├── LayerNorm
    ├── Feed-Forward Network
    └── Residual Connection
    ↓
× 12 Transformer Blocks
    ↓
Language Model Head
    ↓
Logits
    ↓
Next Token Prediction
```

### Causal Self-Attention

Causal masking is used so that each token can only attend to previous tokens and itself.

This prevents the model from seeing future tokens during training.

### Multi-Head Attention

The attention mechanism uses **12 attention heads**, allowing the model to learn different relationships between tokens within the context window.

### Feed-Forward Network

Each Transformer block contains a position-wise feed-forward network following the attention layer.

### Residual Connections & Layer Normalization

Residual connections are used throughout the Transformer blocks to help information flow through the network, while LayerNorm stabilizes training.

## Training

The model is trained using the standard autoregressive language-model objective.

For a sequence:

```text
The cat sat on the
```

the model learns to predict:

```text
mat
```

The training objective is next-token cross entropy loss:

```text
Input:  [The, cat, sat, on, the]
Target: [cat, sat, on, the, mat]
```

During generation, the model predicts one token at a time and feeds the generated token back into itself.

## Dataset

The model was trained on **TinyStories**, a dataset consisting of short synthetic stories designed for training small language models.

The dataset provides a useful environment for experimenting with language modelling without requiring the enormous compute resources needed to train a modern large language model.

## Tokenization

The model uses the GPT-2 tokenizer with a vocabulary size of **50,257 tokens**.

Text is converted into token IDs before being passed into the Transformer.

```text
Text
 ↓
GPT-2 Tokenizer
 ↓
Token IDs
 ↓
Embedding Layer
 ↓
Transformer
```

## Text Generation

After training, the model can generate text autoregressively.

Given a prompt such as:

```text
Once upon a time
```

the model repeatedly predicts the next token until the desired sequence length is reached.

Sampling can be used to make generation less deterministic and produce different outputs from the same prompt.

## Technologies

* Python
* PyTorch
* NumPy
* tiktoken
* TinyStories
* CUDA

## What I Learned

This project helped me understand what is actually happening inside a GPT-style language model rather than treating Transformers as a black box.

Some of the main concepts I worked with were:

* How self-attention works
* How causal masking enables autoregressive generation
* How Transformer blocks are constructed
* How token embeddings represent text numerically
* How language models learn through next-token prediction
* How training configuration affects model performance
* How autoregressive generation works
* How to train a relatively large Transformer model from scratch

## Future Improvements

Possible improvements to the project include:

* Implementing more efficient attention
* Adding KV caching for faster generation
* Experimenting with different learning-rate schedules
* Training on larger datasets
* Comparing different model sizes
* Implementing more modern Transformer components
* Improving inference and generation speed

## Project Structure

```text
TinyStoriesGPT-2/
│
├── model/
│   └── ...
│
├── train.py
├── generate.py
├── config.py
├── requirements.txt
└── README.md
```

## Author

Built from scratch in **PyTorch** as part of my work learning Transformers, language models, and modern deep learning.
