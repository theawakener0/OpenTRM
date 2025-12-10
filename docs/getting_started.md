# Getting Started

This guide will help you get up and running with OpenTRM.

## Installation

### From Source

```bash
# Clone the repository
git clone https://github.com/opentrm/opentrm.git
cd opentrm

# Install dependencies
pip install torch

# Optional: Install development dependencies
pip install pytest black flake8
```

### Verify Installation

```python
from opentrm import create_model, print_model_summary

model = create_model()
print_model_summary(model)
```

## Quick Start

### Basic Usage

```python
import torch
from opentrm import create_model

# Create model with default settings
model = create_model(
    vocab_size=10000,  # Vocabulary size
    dim=256,           # Hidden dimension
    T=8,               # Recursion steps
    img_size=64        # Input image size
)

# Set to evaluation mode
model.eval()

# Prepare inputs
image = torch.randn(1, 3, 64, 64)      # [batch, channels, height, width]
tokens = torch.randint(0, 10000, (1, 32))  # [batch, sequence_length]

# Forward pass
with torch.no_grad():
    logits = model(image, tokens)
    # logits shape: [1, 10000]
```

### Step-by-Step Inference

```python
# 1. Encode image
img_embedding = model.encode_image(image)  # [B, 256]

# 2. Encode text
txt_embedding = model.encode_text(tokens)  # [B, 256]

# 3. Fuse modalities
fused = model.fuse(img_embedding, txt_embedding)  # [B, 256]

# 4. Recursive refinement
refined = model.recursive_refine(fused)  # [B, 256]

# 5. Predict
logits = model.prediction_head(refined)  # [B, vocab_size]
```

### Using Attention Masks

```python
# Create attention mask (1 = valid token, 0 = padding)
mask = torch.ones(1, 32)
mask[:, 20:] = 0  # Mask out last 12 tokens

logits = model(image, tokens, mask=mask)
```

### Variable Recursion Steps

```python
# Use fewer steps for faster inference
fast_logits = model(image, tokens, num_steps=4)

# Use more steps for higher quality
quality_logits = model(image, tokens, num_steps=12)
```

## Model Variants

### Standard Model (~7.5M parameters)

```python
from opentrm import create_model

model = create_model(
    vocab_size=10000,
    dim=256,
    T=8,
    img_size=64
)
```

### Tiny Model (~3.3M parameters)

```python
from opentrm import create_tiny_model

tiny_model = create_tiny_model(vocab_size=10000)
```

### Custom Configuration

```python
from opentrm import MultiModalTRM

model = MultiModalTRM(
    vocab_size=5000,      # Smaller vocabulary
    dim=128,              # Smaller hidden dimension
    T=6,                  # Custom recursion steps
    img_size=64,          # Image size
    patch_size=16,        # Larger patches = fewer tokens
    max_seq_len=32,       # Maximum text length
    num_heads=4           # Attention heads (max 4)
)
```

## Next Steps

- [Architecture Guide](architecture.md) - Understand how the model works
- [API Reference](api_reference.md) - Complete API documentation
- [Deployment Guide](deployment.md) - Deploy on embedded devices
