from __future__ import annotations

import torch

from core.octonion_ops import oct_abs_sq, oct_conj, oct_mul


def test_oct_conjugate_involution() -> None:
    z = torch.randn(10, 8, dtype=torch.float64)
    z2 = oct_conj(oct_conj(z))
    assert torch.allclose(z, z2)


def test_oct_mul_identity() -> None:
    one = torch.zeros(8, dtype=torch.float64)
    one[0] = 1.0
    z = torch.randn(5, 8, dtype=torch.float64)

    left = oct_mul(one, z)
    right = oct_mul(z, one)
    assert torch.allclose(left, z)
    assert torch.allclose(right, z)


def test_norm_multiplicative_property() -> None:
    x = torch.randn(8, dtype=torch.float64)
    y = torch.randn(8, dtype=torch.float64)
    prod = oct_mul(x, y)

    lhs = oct_abs_sq(prod)
    rhs = oct_abs_sq(x) * oct_abs_sq(y)
    assert torch.allclose(lhs, rhs, atol=1e-9, rtol=1e-7)
