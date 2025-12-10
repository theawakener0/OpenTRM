"""
Utility Functions
=================
Helper functions for model analysis and deployment.
"""

import torch
import torch.nn as nn
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import MultiModalTRM


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model: "MultiModalTRM"):
    """Print a summary of the model architecture and parameters."""
    print("=" * 60)
    print("MultiModal TRM (Tiny Recursion Model) Summary")
    print("=" * 60)
    
    breakdown = model.get_parameter_breakdown()
    
    print(f"\nModel Configuration:")
    print(f"  - Hidden Dimension (D): {model.dim}")
    print(f"  - Recursion Steps (T): {model.T}")
    print(f"  - Vocabulary Size: {model.vocab_size}")
    
    print(f"\nParameter Breakdown:")
    for component, count in breakdown.items():
        if component != 'total':
            print(f"  - {component}: {count:,} ({count/1e6:.2f}M)")
    
    print(f"\n{'=' * 40}")
    print(f"Total Parameters: {breakdown['total']:,} ({breakdown['total']/1e6:.2f}M)")
    print(f"{'=' * 40}")
    
    # Check if under 10M
    if breakdown['total'] < 10_000_000:
        print("✓ Model is under 10M parameters - suitable for embedded devices!")
    else:
        print("✗ Warning: Model exceeds 10M parameters")
    
    print()


def get_memory_footprint(model: nn.Module) -> dict:
    """
    Calculate memory footprint for different precision formats.
    
    Returns:
        Dictionary with memory sizes in MB for FP32, FP16, and INT8.
    """
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    param_count = sum(p.numel() for p in model.parameters())
    
    return {
        'fp32_mb': param_bytes / (1024**2),
        'fp16_mb': param_bytes / (2 * 1024**2),
        'int8_mb': param_bytes / (4 * 1024**2),
        'param_count': param_count
    }


def quantize_dynamic_int8(model: nn.Module) -> nn.Module:
    """
    Apply dynamic INT8 quantization to the model.
    
    Args:
        model: The model to quantize
        
    Returns:
        Quantized model with ~4x smaller memory footprint
    """
    import torch.quantization
    return torch.quantization.quantize_dynamic(
        model, 
        {nn.Linear}, 
        dtype=torch.qint8
    )


def to_half_precision(model: nn.Module) -> nn.Module:
    """
    Convert model to FP16 for inference.
    
    Args:
        model: The model to convert
        
    Returns:
        Model in FP16 precision
    """
    return model.half()
