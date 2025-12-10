"""
TRM Recursion Core
==================
The heart of the Tiny Recursion Model - iterative state refinement.
"""

import torch
import torch.nn as nn


class TRMCore(nn.Module):
    """
    Recursive state update module.
    
    The core of the Tiny Recursion Model that iteratively refines the latent
    state by re-grounding with the fused multimodal context at each step.
    
    This recursive refinement helps prevent hallucination by:
    1. Repeatedly attending to the original fused context
    2. Allowing the model to self-correct across iterations
    3. Enforcing consistency with source multimodal input
    """
    def __init__(self, dim: int):
        super().__init__()
        self.update = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )
        self.norm = nn.LayerNorm(dim)
        
    def forward(
        self,
        z: torch.Tensor,
        context: torch.Tensor
    ) -> torch.Tensor:
        """
        Single recursive update step.
        
        Args:
            z: [B, D] current latent state
            context: [B, D] fused multimodal context (constant across steps)
        Returns:
            [B, D] updated latent state
        """
        # Concatenate current state with context for re-grounding
        combined = torch.cat([z, context], dim=-1)  # [B, 2D]
        # Compute update
        delta = self.update(combined)  # [B, D]
        # Residual connection for stable training
        z_new = z + delta
        # Normalize
        z_new = self.norm(z_new)
        return z_new
