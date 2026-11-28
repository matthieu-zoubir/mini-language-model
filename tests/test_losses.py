# The present code is developed during a contest called « HI!CKATHON » organized
# at the request of HEC Paris and Institut Polytechnique de Paris, in the context
# of the Hi ! PARIS Center.
# License: GNU LGPL v3.
import numpy as np
import torch

from finetuning.losses import RegressionLoss, ccc, ccc_numpy


def reference_ccc(x, y):
    """Textbook formula, written independently of finetuning/losses.py."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    cov = np.mean((x - x.mean()) * (y - y.mean()))
    return 2 * cov / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)


def test_ccc_matches_reference_per_column():
    rng = np.random.default_rng(0)
    y = rng.random((500, 2))
    x = 0.6 * y + 0.2 + 0.05 * rng.standard_normal((500, 2))
    got = ccc(torch.tensor(x), torch.tensor(y)).numpy()
    for j in range(2):
        assert abs(got[j] - reference_ccc(x[:, j], y[:, j])) < 1e-6
        assert abs(ccc_numpy(x, y)[j] - reference_ccc(x[:, j], y[:, j])) < 1e-12


def test_ccc_bounds_and_penalties():
    y = torch.linspace(0, 1, 100)
    assert abs(ccc(y, y).item() - 1) < 1e-6
    assert abs(ccc(1 - y, y).item() + 1) < 1e-6  # same mean and scale, reversed order
    pearson_one_but_shifted = ccc(y + 0.3, y).item()
    pearson_one_but_squeezed = ccc(0.5 * y + 0.25, y).item()
    assert pearson_one_but_shifted < 1 and pearson_one_but_squeezed < 1  # CCC punishes mean and scale
    assert abs(ccc(torch.full_like(y, 0.5), y).item()) < 1e-6  # constant prediction -> 0


def test_losses_have_finite_gradients():
    torch.manual_seed(0)
    target = torch.rand(64, 2)
    for kind in ("mse", "ccc", "mse_ccc"):
        pred = torch.rand(64, 2, requires_grad=True)
        loss = RegressionLoss(kind)(pred, target)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(pred.grad).all()
