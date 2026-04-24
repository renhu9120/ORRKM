from __future__ import annotations

import torch

from algorithms.algs.alg_orkm import alg_orkm
from core.octonion_inner import intensity_measurements_explicit
from core.octonion_ops import normalize_oct_signal


def test_alg_orkm_smoke_runs_and_returns_history() -> None:
    torch.manual_seed(7)
    d = 8
    n = 4 * d
    A = torch.randn(n, d, 8, dtype=torch.float64)
    x_true = normalize_oct_signal(torch.randn(d, 8, dtype=torch.float64))
    y = intensity_measurements_explicit(A, x_true)

    x_est, info = alg_orkm(
        A=A,
        y=y,
        T=3,
        seed=7,
        verbose=False,
        progress_every=1,
    )

    assert x_est.shape == (d, 8)
    assert "iter" in info
    assert isinstance(info["iter"], list)
    assert len(info["iter"]) >= 1
