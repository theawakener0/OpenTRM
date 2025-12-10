# Architecture

This document provides a detailed overview of the OpenTRM architecture.

## Overview

OpenTRM consists of five main components:

```
┌─────────────────┐     ┌─────────────────┐
│  Vision Encoder │     │   Text Encoder  │
│  (Patch + CNN)  │     │  (Transformer)  │
└────────┬────────┘     └────────┬────────┘
         │                       │
         │    [B, D]             │    [B, D]
         └───────────┬───────────┘
                     │
              ┌──────▼──────┐
              │ Fusion Block│
              │ (Concat+MLP)│
              └──────┬──────┘
                     │ [B, D] (z₀)
              ┌──────▼──────┐
              │  TRM Core   │◄──┐
              │ (Recursive) │───┘ × T steps
              └──────┬──────┘
                     │ [B, D] (z_final)
              ┌──────▼──────┐
              │  Pred Head  │
              │   (MLP)     │
              └──────┬──────┘
                     │
                     ▼
              [B, vocab_size]
```

## Components

### 1. Vision Encoder

**Location:** `opentrm/vision.py`

The vision encoder converts images into fixed-size embeddings using a patch-based approach.

#### PatchEmbedding

Splits the image into non-overlapping patches and projects them to the embedding dimension.

```python
class PatchEmbedding:
    def __init__(
        self,
        img_size: int = 64,      # Input image size
        patch_size: int = 8,      # Size of each patch
        in_channels: int = 3,     # RGB channels
        embed_dim: int = 256      # Output dimension
    )
```

**Process:**
1. Apply 2D convolution with kernel_size=patch_size, stride=patch_size
2. Flatten spatial dimensions: `[B, D, H/P, W/P]` → `[B, N, D]`
3. Add learnable position embeddings

**Example:** For 64×64 images with 8×8 patches:
- Number of patches: (64/8)² = 64 patches
- Output shape: `[B, 64, 256]`

#### LightweightBlock

MobileViT-style block for efficient feature refinement.

```python
class LightweightBlock:
    def __init__(
        self,
        dim: int,           # Hidden dimension
        expansion: int = 2  # FFN expansion ratio
    )
```

**Architecture:**
```
Input → LayerNorm → Expand → GELU → Project → + (residual)
                                               ↓
                            LayerNorm → LocalMix → + (residual)
```

#### VisionEncoder

Combines patch embedding with lightweight blocks.

```python
class VisionEncoder:
    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 256,
        num_blocks: int = 2
    )
```

**Process:**
1. Patch embedding: `[B, C, H, W]` → `[B, N, D]`
2. Apply lightweight blocks
3. Layer normalization
4. Global average pooling: `[B, N, D]` → `[B, D]`

---

### 2. Text Encoder

**Location:** `opentrm/text.py`

A 2-layer Transformer encoder for processing text sequences.

#### MultiHeadAttention

Efficient multi-head self-attention (maximum 4 heads).

```python
class MultiHeadAttention:
    def __init__(
        self,
        dim: int,               # Hidden dimension
        num_heads: int = 4,     # Number of attention heads
        dropout: float = 0.1
    )
```

**Features:**
- Scaled dot-product attention
- Optional attention masking for padding
- Dropout for regularization

#### TransformerEncoderLayer

Pre-norm Transformer layer with self-attention and FFN.

```python
class TransformerEncoderLayer:
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        mlp_ratio: int = 2,
        dropout: float = 0.1
    )
```

**Architecture:**
```
Input → LayerNorm → MultiHeadAttention → + (residual)
                                          ↓
               LayerNorm → FFN (expand → GELU → project) → + (residual)
```

#### TextEncoder

Complete text encoding pipeline.

```python
class TextEncoder:
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int = 64,
        embed_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1
    )
```

**Process:**
1. Token embedding lookup
2. Add position embeddings
3. Apply Transformer layers
4. Layer normalization
5. Mean pooling (mask-aware): `[B, L, D]` → `[B, D]`

---

### 3. Fusion Block

**Location:** `opentrm/fusion.py`

Combines image and text embeddings into a unified representation.

```python
class FusionBlock:
    def __init__(self, dim: int)
```

**Architecture:**
```
[img_emb, txt_emb] → Concat → Linear → GELU → Linear → LayerNorm
     [B, D] × 2      [B, 2D]                              [B, D]
```

This produces the initial latent state z₀ for recursive refinement.

---

### 4. TRM Core

**Location:** `opentrm/core.py`

The heart of OpenTRM - recursive state refinement.

```python
class TRMCore:
    def __init__(self, dim: int)
```

**Architecture:**
```
[z, context] → Concat → Linear → GELU → Linear → z + delta → LayerNorm
   [B, D] × 2   [B, 2D]                            [B, D]       [B, D]
```

#### Recursive Refinement Loop

```python
def recursive_refine(fused, num_steps=T):
    z = fused           # Initialize z₀
    context = fused     # Context stays constant
    
    for step in range(num_steps):
        z = trm_core(z, context)
    
    return z  # z_final
```

#### Why Recursion Prevents Hallucination

1. **Re-grounding**: Each step re-attends to the original fused context
2. **Self-correction**: Multiple passes allow error correction
3. **Consistency**: Forces alignment with source multimodal input
4. **Residual updates**: Small refinements rather than complete rewrites

**Recommended T values:**
| T | Latency | Quality | Use Case |
|---|---------|---------|----------|
| 4 | Low | Good | Real-time inference |
| 8 | Medium | Better | Balanced |
| 12 | High | Best | Accuracy-critical |

---

### 5. Prediction Head

**Location:** `opentrm/head.py`

Maps the final latent state to vocabulary logits.

```python
class PredictionHead:
    def __init__(
        self,
        dim: int,
        vocab_size: int,
        hidden_mult: int = 1
    )
```

**Architecture:**
```
z_final → LayerNorm → Linear → GELU → Linear → logits
 [B, D]                                        [B, vocab_size]
```

---

## Parameter Budget

Default configuration (D=256, T=8, vocab_size=10000):

| Component | Parameters | Percentage |
|-----------|------------|------------|
| Vision Encoder | ~726K | 9.6% |
| Text Encoder | ~3.63M | 47.9% |
| Fusion Block | ~394K | 5.2% |
| TRM Core | ~198K | 2.6% |
| Prediction Head | ~2.64M | 34.8% |
| **Total** | **~7.59M** | 100% |

---

## Design Decisions

### Why Patch-based Vision?
- Simpler than full CNN
- Fewer parameters
- Good for small images (64×64)

### Why Only 2 Transformer Layers?
- Sufficient for short sequences
- Dramatically reduces parameters
- 4 heads provide enough capacity

### Why Concatenation Fusion?
- Simpler than cross-attention
- No additional attention overhead
- Works well for single-vector outputs

### Why Recursive Instead of Deeper?
- Parameter efficient (same weights used T times)
- Provides grounding at each step
- Adjustable quality/speed tradeoff
