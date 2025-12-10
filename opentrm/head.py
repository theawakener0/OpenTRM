"""
Prediction Head
===============
Output projection from latent state to vocabulary logits.
"""

import torch
import torch.nn as nn


class PredictionHead(nn.Module):
    """
    MLP that maps the final refined latent state to vocabulary logits.
    Uses weight tying friendly architecture for parameter efficiency.
    """
    def __init__(self, dim: int, vocab_size: int, hidden_mult: int = 1):
        super().__init__()
        hidden_dim = dim * hidden_mult
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, vocab_size)
        )
        
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: [B, D] final latent state
        Returns:
            [B, vocab_size] logits over vocabulary
        """
        return self.head(z)
