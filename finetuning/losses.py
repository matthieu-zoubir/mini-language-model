# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
"""Concordance correlation coefficient (the competition metric) and the training losses.

CCC = 2 cov(x, y) / (var x + var y + (mean x - mean y)^2), population moments, per target.
Unlike Pearson it also punishes a wrong mean or a wrong scale. On a small minibatch it is
noisy: report it on the WHOLE validation set (finetuning/evaluate.py), use it in the loss
only mixed with MSE or with batches of a decent size.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def ccc(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """CCC per column. pred, target: (n, k) or (n,). Returns (k,) or a scalar."""
    pred, target = pred.float(), target.float()
    mp, mt = pred.mean(0), target.mean(0)
    vp, vt = pred.var(0, unbiased=False), target.var(0, unbiased=False)
    cov = ((pred - mp) * (target - mt)).mean(0)
    return 2 * cov / (vp + vt + (mp - mt) ** 2 + eps)


def ccc_numpy(pred, target) -> np.ndarray:
    """Float64 reference used for reporting."""
    pred, target = np.asarray(pred, dtype=np.float64), np.asarray(target, dtype=np.float64)
    mp, mt = pred.mean(0), target.mean(0)
    cov = ((pred - mp) * (target - mt)).mean(0)
    return 2 * cov / (pred.var(0) + target.var(0) + (mp - mt) ** 2)


class RegressionLoss(nn.Module):
    """mse | ccc (mean of 1 - CCC over targets) | mse_ccc = (1 - w) * MSE + w * (1 - CCC)."""

    def __init__(self, kind: str = "mse_ccc", ccc_weight: float = 0.5):
        super().__init__()
        if kind not in ("mse", "ccc", "mse_ccc"):
            raise ValueError(f"loss must be mse|ccc|mse_ccc, got {kind!r}")
        self.kind, self.ccc_weight = kind, ccc_weight

    def forward(self, pred, target):
        pred, target = pred.float(), target.float()
        if self.kind == "mse":
            return F.mse_loss(pred, target)
        ccc_term = (1 - ccc(pred, target)).mean()
        if self.kind == "ccc":
            return ccc_term
        return (1 - self.ccc_weight) * F.mse_loss(pred, target) + self.ccc_weight * ccc_term
