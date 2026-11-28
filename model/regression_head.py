# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Document-level valence / arousal regression on top of the encoder.

tokens --(masked mean or [CLS])--> chunk vector --(mean or max over chunks)--> document
vector [+ standardised GloVe / engineered features] --> MLP --> (valence, arousal).
"""

import torch
from torch import nn

from config import FinetuneConfig


def masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)


def pool_tokens(hidden, mask, method: str = "mean"):
    if method == "mean":
        return masked_mean(hidden, mask)
    if method == "cls":
        return hidden[:, 0]
    raise ValueError(f"token_pooling must be mean|cls, got {method!r}")


def pool_chunks(chunk_vectors, doc_index, num_docs: int, method: str = "mean"):
    """Aggregate chunk vectors (n_chunks, H) into document vectors (num_docs, H)."""
    vecs = chunk_vectors.float()
    if method == "mean":
        out = torch.zeros(num_docs, vecs.size(1), device=vecs.device).index_add_(0, doc_index, vecs)
        counts = torch.bincount(doc_index, minlength=num_docs).clamp(min=1).unsqueeze(1)
        return out / counts
    if method == "max":
        out = torch.full((num_docs, vecs.size(1)), float("-inf"), device=vecs.device)
        return out.scatter_reduce(0, doc_index[:, None].expand_as(vecs), vecs, reduce="amax")
    raise ValueError(f"chunk_pooling must be mean|max, got {method!r}")


class RegressionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float, output_activation: str):
        super().__init__()
        if output_activation not in ("none", "sigmoid"):
            raise ValueError(f"output_activation must be none|sigmoid, got {output_activation!r}")
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, out_dim)
        )
        self.output_activation = output_activation

    def forward(self, x):
        y = self.net(x)
        return torch.sigmoid(y) if self.output_activation == "sigmoid" else y


class DocumentRegressor(nn.Module):
    """mode = features (A) | transformer (B) | fusion (C)."""

    def __init__(self, encoder, num_features: int, num_targets: int, cfg: FinetuneConfig):
        super().__init__()
        if cfg.mode not in ("features", "transformer", "fusion"):
            raise ValueError(f"mode must be features|transformer|fusion, got {cfg.mode!r}")
        if cfg.mode != "features" and encoder is None:
            raise ValueError(f"mode={cfg.mode} needs a pre-trained encoder (--encoder)")
        if cfg.mode != "transformer" and num_features == 0:
            raise ValueError(f"mode={cfg.mode} needs feature columns (--feature-columns / --feature-prefixes)")
        self.mode, self.cfg = cfg.mode, cfg
        self.encoder = encoder if cfg.mode != "features" else None
        self.freeze_encoder = cfg.freeze_encoder
        if self.encoder is not None and self.freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad_(False)
        in_dim = (encoder.cfg.hidden_dim if self.encoder is not None else 0) + (
            num_features if cfg.mode != "transformer" else 0
        )
        self.head = RegressionHead(in_dim, cfg.head_hidden_dim, num_targets, cfg.head_dropout, cfg.output_activation)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.encoder is not None and self.freeze_encoder:
            self.encoder.eval()  # frozen = no dropout either
        return self

    def document_vectors(self, input_ids, attention_mask, doc_index, num_docs):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_encoder):
            hidden = self.encoder(input_ids, attention_mask)
        chunks = pool_tokens(hidden, attention_mask, self.cfg.token_pooling)
        return pool_chunks(chunks, doc_index, num_docs, self.cfg.chunk_pooling)

    def forward(self, input_ids=None, attention_mask=None, doc_index=None, features=None, num_docs=None):
        parts = []
        if self.encoder is not None:
            parts.append(self.document_vectors(input_ids, attention_mask, doc_index, num_docs))
        if self.mode != "transformer":
            parts.append(features.float())
        return self.head(torch.cat(parts, dim=-1))
