"""
OpenTRM - Open Tiny Recursion Model
====================================
A compact multimodal model with recursive refinement designed for CPU-only devices.
Target: <10M parameters, runs on Raspberry Pi 5 and similar embedded devices.

Author: OpenTRM Project
License: MIT
"""

from .model import MultiModalTRM, create_model, create_tiny_model
from .vision import VisionEncoder, PatchEmbedding, LightweightBlock
from .text import TextEncoder, TransformerEncoderLayer, MultiHeadAttention
from .fusion import FusionBlock
from .core import TRMCore
from .head import PredictionHead
from .utils import count_parameters, print_model_summary

__version__ = "0.1.0"
__author__ = "OpenTRM Project"

__all__ = [
    # Main model
    "MultiModalTRM",
    "create_model",
    "create_tiny_model",
    # Vision components
    "VisionEncoder",
    "PatchEmbedding",
    "LightweightBlock",
    # Text components
    "TextEncoder",
    "TransformerEncoderLayer",
    "MultiHeadAttention",
    # Fusion
    "FusionBlock",
    # Core
    "TRMCore",
    # Head
    "PredictionHead",
    # Utilities
    "count_parameters",
    "print_model_summary",
]
