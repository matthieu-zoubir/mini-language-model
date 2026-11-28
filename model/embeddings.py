# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Token + learned absolute position embeddings, randomly initialised (no GloVe, nothing pre-trained)."""

import torch
from torch import nn

from config import ModelConfig


class TransformerEmbeddings(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.token = nn.Embedding(cfg.vocab_size, cfg.hidden_dim, padding_idx=cfg.pad_token_id)
        self.position = nn.Embedding(cfg.max_seq_len, cfg.hidden_dim)
        self.norm = nn.LayerNorm(cfg.hidden_dim, eps=cfg.layer_norm_eps)
        self.dropout = nn.Dropout(cfg.dropout)
        self.max_seq_len = cfg.max_seq_len

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.size(1)
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence of {seq_len} tokens > max_seq_len={self.max_seq_len}: chunk it first.")
        positions = torch.arange(seq_len, device=input_ids.device)
        x = self.token(input_ids) + self.position(positions)[None, :, :]
        return self.dropout(self.norm(x))
