# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Multi-head self-attention with a key-padding mask.

Padding keys get zero attention weight, so [PAD] never changes a real token's
representation. The fused kernel (`scaled_dot_product_attention`) computes the
same thing as the explicit path; the explicit one is kept for tests and for
returning attention weights.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, attention_dropout: float = 0.1, dropout: float = 0.1):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError(f"hidden_dim={hidden_dim} not divisible by num_heads={num_heads}")
        self.num_heads, self.head_dim = num_heads, hidden_dim // num_heads
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.attention_dropout = attention_dropout
        self.resid_dropout = nn.Dropout(dropout)
        self.use_fused = hasattr(F, "scaled_dot_product_attention")

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor, return_weights: bool = False):
        """x: (batch, seq, hidden); attention_mask: (batch, seq), 1 = real token, 0 = padding."""
        b, n, h = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        keep = attention_mask[:, None, None, :].to(torch.bool)  # broadcast over heads and queries
        p = self.attention_dropout if self.training else 0.0
        weights = None
        if self.use_fused and not return_weights:
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=keep, dropout_p=p)
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(~keep, torch.finfo(scores.dtype).min)
            weights = scores.softmax(dim=-1)
            ctx = F.dropout(weights, p=p) @ v
        ctx = ctx.transpose(1, 2).reshape(b, n, h)
        return self.resid_dropout(self.out(ctx)), weights
