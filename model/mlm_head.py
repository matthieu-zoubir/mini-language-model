# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""BERT-style masked-language-model head: dense -> GELU -> LayerNorm -> vocabulary logits."""

import torch
import torch.nn.functional as F
from torch import nn

from config import ModelConfig


class MLMHead(nn.Module):
    def __init__(self, cfg: ModelConfig, token_embedding: nn.Embedding = None):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.norm = nn.LayerNorm(cfg.hidden_dim, eps=cfg.layer_norm_eps)
        self.decoder = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        nn.init.normal_(self.dense.weight, std=cfg.initializer_range)
        nn.init.zeros_(self.dense.bias)
        if cfg.tie_embeddings and token_embedding is not None:
            self.decoder.weight = token_embedding.weight  # one matrix for input and output (-3 M parameters)
        else:
            nn.init.normal_(self.decoder.weight, std=cfg.initializer_range)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.norm(F.gelu(self.dense(hidden)))) + self.bias
