# API Reference

Complete API documentation for OpenTRM.

## Module: opentrm

### Factory Functions

#### `create_model`

```python
def create_model(
    vocab_size: int = 10000,
    dim: int = 256,
    T: int = 8,
    img_size: int = 64
) -> MultiModalTRM
```

Create a standard MultiModalTRM model (~7.5M parameters).

**Parameters:**
- `vocab_size`: Size of the vocabulary (default: 10000)
- `dim`: Hidden dimension, must be 128 or 256 (default: 256)
- `T`: Number of recursion steps, must be 4-12 (default: 8)
- `img_size`: Input image size (default: 64)

**Returns:** Configured `MultiModalTRM` instance

**Example:**
```python
from opentrm import create_model

model = create_model(vocab_size=5000, dim=256, T=8)
```

---

#### `create_tiny_model`

```python
def create_tiny_model(vocab_size: int = 10000) -> MultiModalTRM
```

Create a smaller model variant (~3.3M parameters) for memory-constrained devices.

**Parameters:**
- `vocab_size`: Size of the vocabulary (default: 10000)

**Returns:** Configured `MultiModalTRM` instance with D=128, T=4

**Example:**
```python
from opentrm import create_tiny_model

tiny_model = create_tiny_model()
```

---

### Classes

#### `MultiModalTRM`

```python
class MultiModalTRM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        dim: int = 256,
        T: int = 8,
        img_size: int = 64,
        patch_size: int = 8,
        max_seq_len: int = 64,
        num_heads: int = 4
    )
```

Complete Multimodal Tiny Recursion Model.

**Parameters:**
- `vocab_size`: Size of the vocabulary
- `dim`: Hidden dimension, must be 128 or 256 (default: 256)
- `T`: Number of recursion steps, must be 4-12 (default: 8)
- `img_size`: Input image size (default: 64)
- `patch_size`: Patch size for vision encoder (default: 8)
- `max_seq_len`: Maximum text sequence length (default: 64)
- `num_heads`: Number of attention heads, max 4 (default: 4)

**Attributes:**
- `dim`: Hidden dimension
- `T`: Default number of recursion steps
- `vocab_size`: Vocabulary size
- `vision_encoder`: VisionEncoder instance
- `text_encoder`: TextEncoder instance
- `fusion_block`: FusionBlock instance
- `trm_core`: TRMCore instance
- `prediction_head`: PredictionHead instance

---

##### `forward`

```python
def forward(
    self,
    image: torch.Tensor,
    tokens: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    num_steps: Optional[int] = None
) -> torch.Tensor
```

Full forward pass: encode → fuse → refine → predict.

**Parameters:**
- `image`: Input image tensor `[B, C, H, W]`
- `tokens`: Input token IDs `[B, L]`
- `mask`: Attention mask `[B, L]` (optional, 1=valid, 0=padding)
- `num_steps`: Override recursion steps (optional)

**Returns:** Logits tensor `[B, vocab_size]`

---

##### `encode_image`

```python
def encode_image(self, x: torch.Tensor) -> torch.Tensor
```

Encode image to embedding vector.

**Parameters:**
- `x`: Input image `[B, C, H, W]`

**Returns:** Image embedding `[B, D]`

---

##### `encode_text`

```python
def encode_text(
    self,
    tokens: torch.Tensor,
    mask: Optional[torch.Tensor] = None
) -> torch.Tensor
```

Encode text tokens to embedding vector.

**Parameters:**
- `tokens`: Input token IDs `[B, L]`
- `mask`: Attention mask `[B, L]` (optional)

**Returns:** Text embedding `[B, D]`

---

##### `fuse`

```python
def fuse(
    self,
    img_emb: torch.Tensor,
    txt_emb: torch.Tensor
) -> torch.Tensor
```

Fuse image and text embeddings.

**Parameters:**
- `img_emb`: Image embedding `[B, D]`
- `txt_emb`: Text embedding `[B, D]`

**Returns:** Fused embedding `[B, D]`

---

##### `recursive_refine`

```python
def recursive_refine(
    self,
    fused: torch.Tensor,
    num_steps: Optional[int] = None
) -> torch.Tensor
```

Apply recursive refinement to the fused embedding.

**Parameters:**
- `fused`: Fused embedding `[B, D]`
- `num_steps`: Number of recursion steps (default: self.T)

**Returns:** Refined latent state `[B, D]`

---

##### `count_parameters`

```python
def count_parameters(self) -> int
```

Count total trainable parameters.

**Returns:** Number of trainable parameters

---

##### `get_parameter_breakdown`

```python
def get_parameter_breakdown(self) -> dict
```

Get parameter count breakdown by component.

**Returns:** Dictionary with keys: `vision_encoder`, `text_encoder`, `fusion_block`, `trm_core`, `prediction_head`, `total`

---

## Module: opentrm.vision

### `PatchEmbedding`

```python
class PatchEmbedding(nn.Module):
    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 256
    )
```

Patch-based image embedding using 2D convolution.

**Attributes:**
- `num_patches`: Number of patches (img_size // patch_size)²

**Forward:**
- Input: `[B, C, H, W]`
- Output: `[B, num_patches, embed_dim]`

---

### `LightweightBlock`

```python
class LightweightBlock(nn.Module):
    def __init__(self, dim: int, expansion: int = 2)
```

MobileViT-style lightweight block.

**Forward:**
- Input: `[B, N, D]`
- Output: `[B, N, D]`

---

### `VisionEncoder`

```python
class VisionEncoder(nn.Module):
    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 256,
        num_blocks: int = 2
    )
```

Complete vision encoder with patch embedding and lightweight blocks.

**Forward:**
- Input: `[B, C, H, W]`
- Output: `[B, D]` (pooled)

---

## Module: opentrm.text

### `MultiHeadAttention`

```python
class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        dropout: float = 0.1
    )
```

Multi-head self-attention (max 4 heads).

**Forward:**
- Input: `x [B, L, D]`, `mask [B, L]` (optional)
- Output: `[B, L, D]`

---

### `TransformerEncoderLayer`

```python
class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        mlp_ratio: int = 2,
        dropout: float = 0.1
    )
```

Pre-norm Transformer encoder layer.

**Forward:**
- Input: `x [B, L, D]`, `mask [B, L]` (optional)
- Output: `[B, L, D]`

---

### `TextEncoder`

```python
class TextEncoder(nn.Module):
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

2-layer Transformer text encoder.

**Forward:**
- Input: `tokens [B, L]`, `mask [B, L]` (optional)
- Output: `[B, D]` (pooled)

---

## Module: opentrm.fusion

### `FusionBlock`

```python
class FusionBlock(nn.Module):
    def __init__(self, dim: int)
```

Multimodal fusion via concatenation and MLP.

**Forward:**
- Input: `img_emb [B, D]`, `txt_emb [B, D]`
- Output: `[B, D]`

---

## Module: opentrm.core

### `TRMCore`

```python
class TRMCore(nn.Module):
    def __init__(self, dim: int)
```

Recursive state update module.

**Forward:**
- Input: `z [B, D]`, `context [B, D]`
- Output: `[B, D]`

---

## Module: opentrm.head

### `PredictionHead`

```python
class PredictionHead(nn.Module):
    def __init__(
        self,
        dim: int,
        vocab_size: int,
        hidden_mult: int = 1
    )
```

MLP prediction head.

**Forward:**
- Input: `z [B, D]`
- Output: `[B, vocab_size]`

---

## Module: opentrm.utils

### `count_parameters`

```python
def count_parameters(model: nn.Module) -> int
```

Count trainable parameters in any model.

---

### `print_model_summary`

```python
def print_model_summary(model: MultiModalTRM) -> None
```

Print formatted model summary with parameter breakdown.

---

### `get_memory_footprint`

```python
def get_memory_footprint(model: nn.Module) -> dict
```

Calculate memory footprint for different precisions.

**Returns:** Dictionary with keys: `fp32_mb`, `fp16_mb`, `int8_mb`, `param_count`

---

### `quantize_dynamic_int8`

```python
def quantize_dynamic_int8(model: nn.Module) -> nn.Module
```

Apply dynamic INT8 quantization to linear layers.

**Returns:** Quantized model

---

### `to_half_precision`

```python
def to_half_precision(model: nn.Module) -> nn.Module
```

Convert model to FP16 precision.

**Returns:** Model in half precision
