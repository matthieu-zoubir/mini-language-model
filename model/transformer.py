# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Encoder-only Transformer (pre-LayerNorm, GELU, residuals) and its MLM wrapper.

Contextual representation model, BERT-like: it is not a text generator.
"""

from dataclasses import asdict

import torch
import torch.nn.functional as F
from torch import nn

from config import IGNORE_INDEX, ModelConfig
from model.attention import MultiHeadSelfAttention
from model.embeddings import TransformerEmbeddings
from model.mlm_head import MLMHead


class FeedForward(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.hidden_dim, cfg.ffn_dim)
        self.fc2 = nn.Linear(cfg.ffn_dim, cfg.hidden_dim)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


class EncoderLayer(nn.Module):
    """Pre-LN block: x + Attn(LN(x)), then x + FFN(LN(x)) — stable without careful warmup tuning."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.hidden_dim, eps=cfg.layer_norm_eps)
        self.attn = MultiHeadSelfAttention(cfg.hidden_dim, cfg.num_heads, cfg.attention_dropout, cfg.dropout)
        self.norm2 = nn.LayerNorm(cfg.hidden_dim, eps=cfg.layer_norm_eps)
        self.ffn = FeedForward(cfg)

    def forward(self, x, attention_mask):
        x = x + self.attn(self.norm1(x), attention_mask)[0]
        return x + self.ffn(self.norm2(x))


class TransformerEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embeddings = TransformerEmbeddings(cfg)
        self.layers = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg.num_layers))
        self.final_norm = nn.LayerNorm(cfg.hidden_dim, eps=cfg.layer_norm_eps)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        std = self.cfg.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=std)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, input_ids, attention_mask=None):
        """Returns contextual token states (batch, seq, hidden)."""
        if attention_mask is None:
            attention_mask = (input_ids != self.cfg.pad_token_id).long()
        x = self.embeddings(input_ids)
        for layer in self.layers:
            x = layer(x, attention_mask)
        return self.final_norm(x)


class MaskedLanguageModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = TransformerEncoder(cfg)
        self.mlm_head = MLMHead(cfg, self.encoder.embeddings.token)

    def forward(self, input_ids, attention_mask=None, labels=None):
        hidden = self.encoder(input_ids, attention_mask)
        if labels is None:
            return {"logits": self.mlm_head(hidden)}
        selected = labels != IGNORE_INDEX
        # Vocabulary projection on the ~15 % selected positions only: same loss, far less compute.
        logits = self.mlm_head(hidden[selected])
        targets = labels[selected]
        loss = F.cross_entropy(logits.float(), targets) if targets.numel() else hidden.sum() * 0.0
        return {"loss": loss, "logits": logits, "targets": targets, "n_masked": int(targets.numel())}

    def model_config(self) -> dict:
        return asdict(self.cfg)


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)
