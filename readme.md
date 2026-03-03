<div align="center">

#   Gemma3-270M-from-Scratch
### A From-Scratch Gemma-Style Language Model Built in One Notebook

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.x-red?style=flat&logo=pytorch" />
  <img src="https://img.shields.io/badge/Precision-bfloat16%20%7C%20float16-green" />
  <img src="https://img.shields.io/badge/Architecture-Gemma3--Inspired-blue" />
  <img src="https://img.shields.io/badge/Attention-GQA%20%2B%20Sliding-green" />
  <img src="https://img.shields.io/badge/Dataset-TinyStories-orange" />
</p>

</div>


I learned how to:

- Tokenize raw text
- Write your own memmapped dataset
- Build attention manually
- Implement RoPE
- Implement RMSNorm
- Implement Grouped Query Attention
- Build sliding + global attention masks
- Train with warmup + cosine decay
- Handle gradient scaling
- Generate text


# 🏗 Architecture Overview

Inspired by **Gemma 3 (270M class)** design principles.

Token Embedding
↓
[ Transformer Block × 18 ]
↓
Final RMSNorm
↓
Linear Head


Each Transformer Block:
```
RMSNorm
↓
Grouped Query Attention
↓
Residual
↓
RMSNorm
↓
Gated Feed Forward (SwiGLU-style)
↓
Residual
```



### Key Architectural Feature Implementations

## 1️⃣ Sliding + Global Attention Hybrid

Not all layers attend globally.

Some layers:
- Use full causal attention

Others:
- Use sliding window attention (512 tokens)

Why?

Because:
- Local context = cheaper & sharper
- Global context = long-range memory
- Mixing both gives scale without exploding compute cost
 


## 2️⃣ Grouped Query Attention (GQA)

Instead of:
```
Q = 32 heads
K = 32 heads
V = 32 heads
```

We use:
```
Q = 4 heads
K = 1 group
V = 1 group
```

Meaning:

- Many query perspectives
- Shared key/value memory
- Huge memory savings
- Nearly same quality



## 3️⃣ RoPE (Rotary Positional Embedding)

Instead of *adding* position embeddings

We **rotate vectors in space**.

Why this matters:

- Relative distance is preserved
- Long context works better
- Magnitude stays stable
- No absolute position bias


## 4️⃣ RMSNorm Instead of LayerNorm

LayerNorm:
- Computes mean
- Computes variance
- Subtracts mean
- Divides by std

RMSNorm:
- No mean subtraction
- Only scales by root mean square

Faster.
Simpler.



## 5️⃣ Memory-Mapped Dataset (Real LLM Practice)

Instead of loading entire dataset in RAM:

You:

- Tokenize TinyStories
- Store tokens in `.bin` files
- Use NumPy memmap
- Stream tokens directly from disk

This is how billion-token datasets are trained safely.


# 📦 Dataset

- **TinyStories**
- GPT-2 tokenizer (50257 vocab)
- Stored as uint16 for 2× memory efficiency
- Streamed via memmap
- size (Training.bin = 900 mb , Validation.bin = 9 mb)

Why uint16?

Because:


GPT-2 vocab size = 50257
uint16 max = 65535
→ fits perfectly
→ half memory of int32



# ⚙ Training Setup

| Component | Value |
|-----------|--------|
| Parameters | ~270M class config |
| Layers | 18 |
| Heads | 4 |
| Head Dim | 256 |
| Context Length | 32,768 |
| Sliding Window | 512 |
| Optimizer | AdamW |
| LR Schedule | Warmup + Cosine Decay |
| Precision | bfloat16 / float16 |
| Gradient Accumulation | 32 steps |
| Gradient Clipping | 0.5 |


# Text Generation

- Temperature sampling
- Top-k filtering
- Multinomial sampling
- Context cropping to max length

Avoided greedy decoding trap like:
```
"I am going to the the the the the the..."
```

### Outcomes I learned
- Transformer internals
- Attention math
- Positional encoding
- Memory-efficient training
- Modern LLM architectural tricks
- Mixed precision training
- Optimizer scheduling
- Token streaming
- Why scaling laws matter


# ▶ How To Run

### 1. Install dependencies (recommended in separate Python Environment)

```Bash
pip install torch datasets tiktoken tqdm matplotlib
```

### 2. Run notebook top to bottom
```
Data prep
    |
Tokenization
    |
Training
    |
Evaluation
    |
Generation
```

### Example Generation

Input:
```Python
Once upon a time there was a pumpkin.
```
Model continues the story.


### Future Improvements

- Flash Attention
- KV Caching for faster generation
- Multi-GPU training
- Larger dataset
- Token dropout
- Weight tying (optional)
- Fused RMSNorm kernels


# 👤 Built By

An 18-year-old engineer building systems using first principles.


# ⭐ If You Found This Useful

Star the repo.
Fork it.
Break it.
Improve it.

And build something bigger.