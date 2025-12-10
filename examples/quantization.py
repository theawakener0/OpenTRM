"""
Quantization Example
====================
Demonstrates FP16 and INT8 quantization for embedded deployment.
"""

import torch
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from opentrm import create_model, print_model_summary
from opentrm.utils import (
    get_memory_footprint,
    quantize_dynamic_int8,
    to_half_precision,
)


def main():
    print("\n" + "=" * 60)
    print("Quantization Examples for Embedded Deployment")
    print("=" * 60 + "\n")
    
    # Create model
    vocab_size = 10000
    model = create_model(vocab_size=vocab_size)
    model.eval()
    
    # Create dummy inputs
    batch_size = 1
    img_size = 64
    seq_len = 32
    
    dummy_image = torch.randn(batch_size, 3, img_size, img_size)
    dummy_tokens = torch.randint(0, vocab_size, (batch_size, seq_len))
    dummy_mask = torch.ones(batch_size, seq_len)
    
    # Original model memory
    print("Original Model (FP32):")
    memory_fp32 = get_memory_footprint(model)
    print(f"  - Size: {memory_fp32['fp32_mb']:.2f} MB")
    
    # FP16 Quantization
    print("\n" + "-" * 40)
    print("FP16 Quantization")
    print("-" * 40)
    
    model_fp16 = to_half_precision(model)
    
    # Run inference
    with torch.no_grad():
        logits_fp16 = model_fp16(
            dummy_image.half(), 
            dummy_tokens, 
            dummy_mask.half()
        )
    
    print(f"  - Output shape: {logits_fp16.shape}")
    print(f"  - Estimated size: {memory_fp32['fp16_mb']:.2f} MB")
    print("  ✓ FP16 inference successful!")
    
    # INT8 Dynamic Quantization
    print("\n" + "-" * 40)
    print("INT8 Dynamic Quantization")
    print("-" * 40)
    
    # Reload model in FP32 for INT8 quantization
    model = create_model(vocab_size=vocab_size)
    model.eval()
    
    model_int8 = quantize_dynamic_int8(model)
    
    # Run inference
    with torch.no_grad():
        logits_int8 = model_int8(dummy_image, dummy_tokens, dummy_mask)
    
    print(f"  - Output shape: {logits_int8.shape}")
    print(f"  - Estimated size: {memory_fp32['int8_mb']:.2f} MB")
    print("  ✓ INT8 inference successful!")
    
    # Compare outputs
    print("\n" + "-" * 40)
    print("Output Comparison")
    print("-" * 40)
    
    # Get FP32 baseline
    model = create_model(vocab_size=vocab_size)
    model.eval()
    
    with torch.no_grad():
        logits_fp32 = model(dummy_image, dummy_tokens, dummy_mask)
    
    # Note: Direct comparison not meaningful due to random initialization
    # This just demonstrates the quantization workflow
    print(f"  - FP32 logits range: [{logits_fp32.min():.4f}, {logits_fp32.max():.4f}]")
    print(f"  - INT8 logits range: [{logits_int8.min():.4f}, {logits_int8.max():.4f}]")
    
    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"""
Quantization reduces model size and speeds up inference:

  Format  |  Size   | Speedup (approx)
  --------|---------|------------------
  FP32    | {memory_fp32['fp32_mb']:.1f} MB | 1x (baseline)
  FP16    | {memory_fp32['fp16_mb']:.1f} MB | ~1.5-2x
  INT8    | {memory_fp32['int8_mb']:.1f} MB | ~2-4x

For Raspberry Pi 5 deployment:
  - FP16 recommended for best quality/speed tradeoff
  - INT8 for maximum memory savings with minimal quality loss
""")


if __name__ == "__main__":
    main()
