"""
Fusion Block
============
Multimodal fusion of image and text embeddings.
"""

import torch
import torch.nn as nn


class FusionBlock(nn.Module):
    """
    Fuses image and text embeddings via concatenation and MLP.
    Produces initial latent state z0 for recursive refinement.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(dim * 2, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim)
        )
        self.norm = nn.LayerNorm(dim)
        
    def forward(
        self,
        img_emb: torch.Tensor,
        txt_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            img_emb: [B, D] image embedding
            txt_emb: [B, D] text embedding
        Returns:
            [B, D] fused initial latent state z0
        """
        # Concatenate image and text embeddings
        combined = torch.cat([img_emb, txt_emb], dim=-1)  # [B, 2D]
        # Fuse via MLP
        fused = self.fusion(combined)  # [B, D]
        # Normalize
        fused = self.norm(fused)
        return fused
