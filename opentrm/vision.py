"""
Vision Encoder Components
=========================
Patch-based image encoding with lightweight blocks for efficient processing.
"""

import torch
import torch.nn as nn
from typing import Optional


class PatchEmbedding(nn.Module):
    """
    Patch-based image embedding using 2D convolution.
    Converts image into a sequence of patch embeddings, then pools to single vector.
    """
    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 256
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        
        # 2D convolution to extract patches and project
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
        
        # Learnable position embeddings for patches
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.num_patches, embed_dim) * 0.02
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W] input image
        Returns:
            [B, num_patches, embed_dim] patch embeddings
        """
        B = x.shape[0]
        # [B, embed_dim, H/patch, W/patch]
        x = self.proj(x)
        # [B, embed_dim, num_patches] -> [B, num_patches, embed_dim]
        x = x.flatten(2).transpose(1, 2)
        # Add positional embeddings
        x = x + self.pos_embed
        return x


class LightweightBlock(nn.Module):
    """
    MobileViT-style lightweight block with depthwise separable convolutions.
    Efficient for embedded devices while maintaining representational power.
    """
    def __init__(self, dim: int, expansion: int = 2):
        super().__init__()
        hidden_dim = dim * expansion
        
        # Depthwise separable convolution simulation via linear layers
        self.norm1 = nn.LayerNorm(dim)
        self.expand = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.project = nn.Linear(hidden_dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        
        # Local mixing (simulates spatial attention efficiently)
        self.local_mix = nn.Linear(dim, dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, N, D] input features
        Returns:
            [B, N, D] refined features
        """
        # FFN-style expansion
        residual = x
        x = self.norm1(x)
        x = self.expand(x)
        x = self.act(x)
        x = self.project(x)
        x = residual + x
        
        # Local mixing with residual
        residual = x
        x = self.norm2(x)
        x = self.local_mix(x)
        x = residual + x
        
        return x


class VisionEncoder(nn.Module):
    """
    Compact vision encoder combining patch embedding with lightweight blocks.
    Outputs a single image embedding vector.
    """
    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 256,
        num_blocks: int = 2
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim
        )
        
        # Stack of lightweight blocks
        self.blocks = nn.ModuleList([
            LightweightBlock(embed_dim, expansion=2)
            for _ in range(num_blocks)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        
        # Global average pooling is applied in forward
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W] input image
        Returns:
            [B, D] image embedding
        """
        # Patch embedding: [B, num_patches, D]
        x = self.patch_embed(x)
        
        # Apply lightweight blocks
        for block in self.blocks:
            x = block(x)
        
        # Layer norm
        x = self.norm(x)
        
        # Global average pooling: [B, D]
        x = x.mean(dim=1)
        
        return x
