"""
Text Encoder Components
=======================
Transformer-based text encoding with multi-head attention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class MultiHeadAttention(nn.Module):
    """
    Multi-head self-attention with 4 heads maximum for efficiency.
    """
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        assert num_heads <= 4, "Maximum 4 attention heads for efficiency"
        
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: [B, L, D] input sequence
            mask: [B, L] attention mask (1 = attend, 0 = ignore)
        Returns:
            [B, L, D] output sequence
        """
        B, L, D = x.shape
        
        # Compute Q, K, V
        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, heads, L, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, heads, L, L]
        
        # Apply mask if provided
        if mask is not None:
            # Expand mask for broadcasting: [B, 1, 1, L]
            mask = mask.unsqueeze(1).unsqueeze(2)
            attn = attn.masked_fill(mask == 0, float('-inf'))
        
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, L, D)
        x = self.proj(x)
        
        return x


class TransformerEncoderLayer(nn.Module):
    """
    Single Transformer encoder layer with pre-norm architecture.
    """
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        mlp_ratio: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        
        mlp_hidden = dim * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout)
        )
        
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: [B, L, D] input sequence
            mask: [B, L] attention mask
        Returns:
            [B, L, D] output sequence
        """
        # Self-attention with residual
        x = x + self.attn(self.norm1(x), mask)
        # FFN with residual
        x = x + self.mlp(self.norm2(x))
        return x


class TextEncoder(nn.Module):
    """
    2-layer Transformer text encoder with token embeddings.
    Uses 4 attention heads for efficiency on embedded devices.
    """
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int = 64,
        embed_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.embed_dim = embed_dim
        
        # Token and position embeddings
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Parameter(
            torch.randn(1, max_seq_len, embed_dim) * 0.02
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # 2-layer Transformer encoder
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(embed_dim, num_heads, mlp_ratio=2, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        
    def forward(
        self,
        tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            tokens: [B, L] input token IDs
            mask: [B, L] attention mask (1 = valid, 0 = padding)
        Returns:
            [B, D] text embedding (pooled)
        """
        B, L = tokens.shape
        
        # Token + position embeddings
        x = self.token_embed(tokens)
        x = x + self.pos_embed[:, :L, :]
        x = self.dropout(x)
        
        # Apply Transformer layers
        for layer in self.layers:
            x = layer(x, mask)
        
        x = self.norm(x)
        
        # Mean pooling over sequence (respecting mask if provided)
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).float()
            x = (x * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
        else:
            x = x.mean(dim=1)
        
        return x
