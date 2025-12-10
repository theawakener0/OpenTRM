# OpenTRM - Open Tiny Recursion Model

A compact multimodal model with recursive refinement designed for CPU-only devices.

**Target:** <10M parameters, runs on Raspberry Pi 5 and similar embedded devices.

## Architecture

```
┌─────────────────┐     ┌─────────────────┐
│  Vision Encoder │     │   Text Encoder  │
│  (Patch + CNN)  │     │  (Transformer)  │
└────────┬────────┘     └────────┬────────┘
         │                       │
         └───────────┬───────────┘
                     │
              ┌──────▼──────┐
              │ Fusion Block│
              │ (Concat+MLP)│
              └──────┬──────┘
                     │
              ┌──────▼──────┐
              │  TRM Core   │◄──┐
              │ (Recursive) │───┘ x T steps
              └──────┬──────┘
                     │
              ┌──────▼──────┐
              │  Pred Head  │
              │   (MLP)     │
              └─────────────┘
```

## Installation

```bash
# Clone the repository
git clone https://github.com/opentrm/opentrm.git
cd opentrm

# Install dependencies
pip install torch
```

## Quick Start

```python
from opentrm import create_model, print_model_summary
import torch

# Create model
model = create_model(
    vocab_size=10000,
    dim=256,
    T=8,
    img_size=64
)

# Print summary
print_model_summary(model)

# Forward pass
image = torch.randn(1, 3, 64, 64)
tokens = torch.randint(0, 10000, (1, 32))
logits = model(image, tokens)
```

## Project Structure

```
OpenTRM/
├── opentrm/
│   ├── __init__.py      # Package exports
│   ├── model.py         # Main MultiModalTRM model
│   ├── vision.py        # Vision encoder components
│   ├── text.py          # Text encoder components
│   ├── fusion.py        # Multimodal fusion block
│   ├── core.py          # TRM recursive core
│   ├── head.py          # Prediction head
│   └── utils.py         # Utility functions
├── examples/
│   ├── basic_usage.py   # Basic usage example
│   └── quantization.py  # Quantization examples
└── README.md
```

## Model Variants

| Variant | Dim | T | Parameters | Use Case |
|---------|-----|---|------------|----------|
| Standard | 256 | 8 | ~5-8M | Raspberry Pi 5 (8GB) |
| Tiny | 128 | 4 | ~1-2M | Ultra-low memory devices |

```python
from opentrm import create_model, create_tiny_model

# Standard model (~5-8M params)
model = create_model()

# Tiny model (~1-2M params)
tiny_model = create_tiny_model()
```

## Quantization

For embedded deployment, quantization reduces memory and improves inference speed:

```python
from opentrm import create_model
from opentrm.utils import quantize_dynamic_int8, to_half_precision

model = create_model()

# FP16 (half precision)
model_fp16 = to_half_precision(model)

# INT8 dynamic quantization
model_int8 = quantize_dynamic_int8(model)
```

## Recursion and Hallucination Prevention

The TRM Core uses recursive refinement to prevent hallucination:

1. **Re-grounding**: Each recursion step re-grounds the latent state with the original fused context
2. **Self-correction**: The model iteratively refines its representation
3. **Consistency**: Maintains alignment with source multimodal input

Recommended recursion steps:
- `T=4`: Fast inference
- `T=8`: Balanced quality/speed
- `T=12`: Highest quality

## Batch Size Recommendations

| Device | RAM | Batch Size |
|--------|-----|------------|
| Raspberry Pi 5 | 8GB | 1-4 |
| Raspberry Pi 5 | 4GB | 1-2 |
| Other embedded | <4GB | 1 |

## License

MIT License

## Author

OpenTRM Project
