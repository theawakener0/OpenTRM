"""
MultiModal TRM Model
====================
Complete Multimodal Tiny Recursion Model assembling all components.
"""

import torch
import torch.nn as nn
from typing import Optional

from .vision import VisionEncoder
from .text import TextEncoder
from .fusion import FusionBlock
from .core import TRMCore
from .head import PredictionHead


class MultiModalTRM(nn.Module):
    """
    Complete Multimodal Tiny Recursion Model.
    
    A compact (<10M parameters) multimodal model with recursive refinement
    designed for CPU-only embedded devices like Raspberry Pi 5.
    
    Architecture:
        1. Vision Encoder: Patch-based CNN → lightweight blocks → pooling
        2. Text Encoder: 2-layer Transformer with 4 attention heads
        3. Fusion Block: Concatenation + MLP fusion
        4. TRM Core: T recursive refinement steps (4-12)
        5. Prediction Head: MLP decoder
    
    Args:
        vocab_size: Size of the vocabulary
        dim: Hidden dimension (128 or 256 recommended)
        T: Number of recursion steps (4-12)
        img_size: Input image size (default 64x64)
        patch_size: Patch size for vision encoder
        max_seq_len: Maximum text sequence length
        num_heads: Number of attention heads (max 4)
    """
    def __init__(
        self,
        vocab_size: int,
        dim: int = 256,
        T: int = 8,
        img_size: int = 64,
        patch_size: int = 8,
        max_seq_len: int = 64,
        num_heads: int = 4
    ):
        super().__init__()
        
        # Validate parameters
        assert 4 <= T <= 12, "Recursion steps T must be in [4, 12]"
        assert dim in [128, 256], "Dimension D should be 128 or 256"
        assert num_heads <= 4, "Maximum 4 attention heads for efficiency"
        
        self.dim = dim
        self.T = T
        self.vocab_size = vocab_size
        
        # 1. Vision Encoder
        self.vision_encoder = VisionEncoder(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=3,
            embed_dim=dim,
            num_blocks=2
        )
        
        # 2. Text Encoder
        self.text_encoder = TextEncoder(
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            embed_dim=dim,
            num_layers=2,
            num_heads=num_heads
        )
        
        # 3. Fusion Block
        self.fusion_block = FusionBlock(dim)
        
        # 4. TRM Recursion Core
        self.trm_core = TRMCore(dim)
        
        # 5. Prediction Head
        self.prediction_head = PredictionHead(dim, vocab_size)
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module: nn.Module):
        """Initialize weights with small values for stable training."""
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.trunc_normal_(module.weight, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
    
    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode image to embedding vector.
        
        Args:
            x: [B, C, H, W] input image (normalized to [-1, 1] or [0, 1])
        Returns:
            [B, D] image embedding
        """
        return self.vision_encoder(x)
    
    def encode_text(
        self,
        tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Encode text tokens to embedding vector.
        
        Args:
            tokens: [B, L] input token IDs
            mask: [B, L] attention mask (optional)
        Returns:
            [B, D] text embedding
        """
        return self.text_encoder(tokens, mask)
    
    def fuse(
        self,
        img_emb: torch.Tensor,
        txt_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Fuse image and text embeddings.
        
        Args:
            img_emb: [B, D] image embedding
            txt_emb: [B, D] text embedding
        Returns:
            [B, D] fused embedding (initial latent state z0)
        """
        return self.fusion_block(img_emb, txt_emb)
    
    def recursive_refine(
        self,
        fused: torch.Tensor,
        num_steps: Optional[int] = None
    ) -> torch.Tensor:
        """
        Apply recursive refinement to the fused embedding.
        
        The recursive loop re-grounds the latent state with the fused context
        at each step, which helps prevent hallucination by maintaining
        consistency with the original multimodal input.
        
        Args:
            fused: [B, D] fused embedding (serves as both z0 and context)
            num_steps: Override number of recursion steps (default: self.T)
        Returns:
            [B, D] final refined latent state
        """
        T = num_steps if num_steps is not None else self.T
        
        # Initialize latent state with fused embedding
        z = fused
        
        # Recursive refinement loop
        # Each iteration re-grounds z with the original fused context
        for step in range(T):
            z = self.trm_core(z, fused)
        
        return z
    
    def forward(
        self,
        image: torch.Tensor,
        tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None
    ) -> torch.Tensor:
        """
        Full forward pass: encode → fuse → refine → predict.
        
        Args:
            image: [B, C, H, W] input image
            tokens: [B, L] input token IDs
            mask: [B, L] attention mask (optional)
            num_steps: Override recursion steps (optional)
        Returns:
            [B, vocab_size] logits over vocabulary
        """
        # 1. Encode modalities
        img_emb = self.encode_image(image)    # [B, D]
        txt_emb = self.encode_text(tokens, mask)  # [B, D]
        
        # 2. Fuse embeddings
        fused = self.fuse(img_emb, txt_emb)   # [B, D]
        
        # 3. Recursive refinement
        z_final = self.recursive_refine(fused, num_steps)  # [B, D]
        
        # 4. Predict
        logits = self.prediction_head(z_final)  # [B, vocab_size]
        
        return logits
    
    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_parameter_breakdown(self) -> dict:
        """Get parameter count breakdown by component."""
        breakdown = {
            'vision_encoder': sum(p.numel() for p in self.vision_encoder.parameters()),
            'text_encoder': sum(p.numel() for p in self.text_encoder.parameters()),
            'fusion_block': sum(p.numel() for p in self.fusion_block.parameters()),
            'trm_core': sum(p.numel() for p in self.trm_core.parameters()),
            'prediction_head': sum(p.numel() for p in self.prediction_head.parameters()),
        }
        breakdown['total'] = sum(breakdown.values())
        return breakdown


def create_model(
    vocab_size: int = 10000,
    dim: int = 256,
    T: int = 8,
    img_size: int = 64
) -> MultiModalTRM:
    """
    Factory function to create a MultiModalTRM model.
    
    Default configuration targets ~5-8M parameters for embedded deployment.
    """
    model = MultiModalTRM(
        vocab_size=vocab_size,
        dim=dim,
        T=T,
        img_size=img_size,
        patch_size=8,
        max_seq_len=64,
        num_heads=4
    )
    return model


def create_tiny_model(vocab_size: int = 10000) -> MultiModalTRM:
    """
    Create an even smaller model variant with D=128.
    Suitable for extremely memory-constrained devices.
    """
    return MultiModalTRM(
        vocab_size=vocab_size,
        dim=128,
        T=4,  # Fewer recursion steps
        img_size=64,
        patch_size=16,  # Larger patches = fewer tokens
        max_seq_len=32,
        num_heads=4
    )
