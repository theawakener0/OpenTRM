"""
Basic Usage Example
===================
Demonstrates model creation, forward pass, and parameter counting.
"""

import torch
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from opentrm import (
    MultiModalTRM,
    create_model,
    create_tiny_model,
    print_model_summary,
)
from opentrm.utils import get_memory_footprint


def main():
    """
    Example demonstrating model creation, forward pass, and parameter counting.
    """
    print("\n" + "=" * 60)
    print("MultiModal TRM - Example Usage")
    print("=" * 60 + "\n")
    
    # Configuration
    vocab_size = 10000  # Vocabulary size
    dim = 256           # Hidden dimension (use 128 for smaller model)
    T = 8               # Recursion steps
    batch_size = 2      # Batch size (use 1-4 for embedded devices)
    img_size = 64       # Image size
    seq_len = 32        # Text sequence length
    
    # Create model
    print("Creating MultiModalTRM model...")
    model = create_model(
        vocab_size=vocab_size,
        dim=dim,
        T=T,
        img_size=img_size
    )
    
    # Set to evaluation mode
    model.eval()
    
    # Print model summary
    print_model_summary(model)
    
    # Create dummy inputs
    print("Creating dummy inputs...")
    dummy_image = torch.randn(batch_size, 3, img_size, img_size)  # [B, C, H, W]
    dummy_tokens = torch.randint(0, vocab_size, (batch_size, seq_len))  # [B, L]
    dummy_mask = torch.ones(batch_size, seq_len)  # [B, L] - all tokens valid
    
    print(f"  - Image shape: {dummy_image.shape}")
    print(f"  - Tokens shape: {dummy_tokens.shape}")
    print(f"  - Mask shape: {dummy_mask.shape}")
    
    # Forward pass
    print("\nRunning forward pass...")
    with torch.no_grad():
        # Full forward pass
        logits = model(dummy_image, dummy_tokens, dummy_mask)
        print(f"  - Output logits shape: {logits.shape}")
        
        # Step-by-step demonstration
        print("\nStep-by-step breakdown:")
        
        # 1. Encode image
        img_emb = model.encode_image(dummy_image)
        print(f"  1. Image embedding: {img_emb.shape}")
        
        # 2. Encode text
        txt_emb = model.encode_text(dummy_tokens, dummy_mask)
        print(f"  2. Text embedding: {txt_emb.shape}")
        
        # 3. Fuse
        fused = model.fuse(img_emb, txt_emb)
        print(f"  3. Fused embedding (z0): {fused.shape}")
        
        # 4. Recursive refinement
        z_final = model.recursive_refine(fused)
        print(f"  4. Refined latent (z_final): {z_final.shape}")
        
        # 5. Predict
        logits = model.prediction_head(z_final)
        print(f"  5. Prediction logits: {logits.shape}")
    
    # Demonstrate variable recursion steps
    print("\nDemonstrating variable recursion steps:")
    with torch.no_grad():
        for steps in [4, 8, 12]:
            logits = model(dummy_image, dummy_tokens, dummy_mask, num_steps=steps)
            print(f"  - T={steps}: logits shape = {logits.shape}")
    
    # Memory usage estimate
    print("\nMemory Footprint Estimate:")
    memory = get_memory_footprint(model)
    print(f"  - FP32 Model Size: {memory['fp32_mb']:.2f} MB")
    print(f"  - FP16 Model Size: {memory['fp16_mb']:.2f} MB")
    print(f"  - INT8 Model Size: {memory['int8_mb']:.2f} MB")
    
    print("\n" + "=" * 60)
    print("Example complete! Model is ready for deployment.")
    print("=" * 60 + "\n")
    
    return model


if __name__ == "__main__":
    # Run main example
    model = main()
    
    # Also show tiny variant
    print("\n" + "=" * 60)
    print("Tiny Variant (D=128, T=4)")
    print("=" * 60)
    tiny_model = create_tiny_model()
    print_model_summary(tiny_model)
