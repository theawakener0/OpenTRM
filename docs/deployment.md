# Deployment Guide

This guide covers deploying OpenTRM on embedded devices.

## Target Devices

OpenTRM is designed for CPU-only embedded devices:

| Device | RAM | Recommended Config |
|--------|-----|-------------------|
| Raspberry Pi 5 (8GB) | 8GB | D=256, T=8, batch=4 |
| Raspberry Pi 5 (4GB) | 4GB | D=256, T=8, batch=2 |
| Raspberry Pi 4 | 4GB | D=128, T=4, batch=1 |
| Jetson Nano | 4GB | D=128, T=6, batch=2 |
| Other embedded | <4GB | D=128, T=4, batch=1 |

## Quantization

Quantization reduces model size and speeds up inference.

### FP16 (Half Precision)

~50% memory reduction with minimal quality loss.

```python
from opentrm import create_model
from opentrm.utils import to_half_precision

model = create_model()
model.eval()

# Convert to FP16
model_fp16 = to_half_precision(model)

# Inference (inputs must also be FP16)
image = torch.randn(1, 3, 64, 64).half()
tokens = torch.randint(0, 10000, (1, 32))
mask = torch.ones(1, 32).half()

with torch.no_grad():
    logits = model_fp16(image, tokens, mask)
```

**Pros:**
- Simple to implement
- Minimal accuracy loss
- Works on most hardware

**Cons:**
- Some operations may fall back to FP32

### INT8 (Dynamic Quantization)

~75% memory reduction, ~2-4x speedup.

```python
from opentrm import create_model
from opentrm.utils import quantize_dynamic_int8

model = create_model()
model.eval()

# Quantize to INT8
model_int8 = quantize_dynamic_int8(model)

# Inference (inputs remain FP32)
with torch.no_grad():
    logits = model_int8(image, tokens, mask)
```

**Pros:**
- Significant memory savings
- Good speedup on CPU
- No calibration needed

**Cons:**
- Slightly more accuracy loss than FP16
- Only quantizes linear layers

### Static Quantization (Advanced)

For maximum performance with calibration data:

```python
import torch.quantization as quant

model = create_model()
model.eval()

# Set quantization config
model.qconfig = quant.get_default_qconfig('fbgemm')

# Prepare for quantization
model_prepared = quant.prepare(model)

# Run calibration data through model
for image, tokens, mask in calibration_loader:
    model_prepared(image, tokens, mask)

# Convert to quantized model
model_quantized = quant.convert(model_prepared)
```

## Saving and Loading Models

### Save Model

```python
import torch
from opentrm import create_model

model = create_model()

# Save full model
torch.save(model.state_dict(), 'model.pt')

# Save with config
torch.save({
    'state_dict': model.state_dict(),
    'config': {
        'vocab_size': model.vocab_size,
        'dim': model.dim,
        'T': model.T,
    }
}, 'model_with_config.pt')
```

### Load Model

```python
import torch
from opentrm import MultiModalTRM

# Load with config
checkpoint = torch.load('model_with_config.pt')
model = MultiModalTRM(**checkpoint['config'])
model.load_state_dict(checkpoint['state_dict'])
model.eval()
```

## Memory Optimization

### Batch Size

Smaller batch sizes reduce memory usage:

```python
# For 4GB RAM devices
batch_size = 1

# Process one sample at a time
for image, tokens in data_loader:
    image = image[:batch_size]
    tokens = tokens[:batch_size]
    logits = model(image, tokens)
```

### Gradient Checkpointing (Training)

For training on memory-constrained devices:

```python
from torch.utils.checkpoint import checkpoint

class MemoryEfficientTRM(MultiModalTRM):
    def recursive_refine(self, fused, num_steps=None):
        T = num_steps or self.T
        z = fused
        
        for step in range(T):
            # Use checkpointing to trade compute for memory
            z = checkpoint(self.trm_core, z, fused)
        
        return z
```

### Disable Gradients for Inference

Always use `torch.no_grad()` for inference:

```python
model.eval()

with torch.no_grad():
    logits = model(image, tokens)
```

## Raspberry Pi 5 Setup

### 1. Install Dependencies

```bash
# Update system
sudo apt update && sudo apt upgrade -y

# Install Python and pip
sudo apt install python3 python3-pip -y

# Install PyTorch (CPU version)
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 2. Clone and Setup

```bash
git clone https://github.com/opentrm/opentrm.git
cd opentrm
```

### 3. Run Example

```python
import torch
from opentrm import create_model

# Use smaller model for Pi
model = create_model(dim=256, T=4)  # Fewer recursion steps
model.eval()

# Single sample inference
image = torch.randn(1, 3, 64, 64)
tokens = torch.randint(0, 10000, (1, 32))

with torch.no_grad():
    logits = model(image, tokens)
    prediction = logits.argmax(dim=-1)
    print(f"Prediction: {prediction.item()}")
```

### 4. Optimize for Speed

```python
# Use INT8 quantization
from opentrm.utils import quantize_dynamic_int8

model_int8 = quantize_dynamic_int8(model)

# Benchmark
import time

start = time.time()
for _ in range(100):
    with torch.no_grad():
        _ = model_int8(image, tokens)
elapsed = time.time() - start

print(f"Average inference time: {elapsed/100*1000:.2f}ms")
```

## Performance Benchmarks

Typical inference times (single sample, 64×64 image, 32 tokens):

| Device | Precision | T=4 | T=8 | T=12 |
|--------|-----------|-----|-----|------|
| Raspberry Pi 5 | FP32 | ~50ms | ~80ms | ~110ms |
| Raspberry Pi 5 | INT8 | ~25ms | ~40ms | ~55ms |
| Raspberry Pi 4 | FP32 | ~120ms | ~200ms | ~280ms |
| Raspberry Pi 4 | INT8 | ~60ms | ~100ms | ~140ms |

*Times are approximate and depend on specific workload.*

## ONNX Export (Optional)

Export to ONNX for broader deployment options:

```python
import torch
from opentrm import create_model

model = create_model()
model.eval()

# Dummy inputs
image = torch.randn(1, 3, 64, 64)
tokens = torch.randint(0, 10000, (1, 32))
mask = torch.ones(1, 32)

# Export
torch.onnx.export(
    model,
    (image, tokens, mask),
    "model.onnx",
    input_names=['image', 'tokens', 'mask'],
    output_names=['logits'],
    dynamic_axes={
        'image': {0: 'batch'},
        'tokens': {0: 'batch', 1: 'seq_len'},
        'mask': {0: 'batch', 1: 'seq_len'},
        'logits': {0: 'batch'}
    }
)
```

## Troubleshooting

### Out of Memory

1. Reduce batch size to 1
2. Use INT8 quantization
3. Use tiny model variant (D=128)
4. Reduce recursion steps (T=4)

### Slow Inference

1. Use INT8 quantization
2. Reduce recursion steps
3. Use larger patch size (16 instead of 8)
4. Ensure `torch.no_grad()` is used

### Model Loading Errors

1. Verify PyTorch version compatibility
2. Check that model config matches saved checkpoint
3. Use `map_location='cpu'` when loading on CPU-only devices:

```python
checkpoint = torch.load('model.pt', map_location='cpu')
```
