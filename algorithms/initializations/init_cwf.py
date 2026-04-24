from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor

from core.octonion_base import ensure_octonion_tensor
from core.octonion_ops import oct_conj, oct_mul


def build_cwf_row_operators(A: Tensor) -> Tensor:
    """
    Build per-row linear maps G_l in R^{8 x 8d} such that
    vec_R(sum_j conj(a_lj) * x_j) = G_l z with z = vec(x) row-major (d,8) -> (8d,).

    Returns:
        G: (n, 8, 8*d)
    """
    A_std = ensure_octonion_tensor(A, name="A")
    if A_std.ndim != 3:
        raise ValueError(f"A must be (n, d, 8), got {tuple(A_std.shape)}")
    n, d, _ = A_std.shape
    device, dtype = A_std.device, A_std.dtype
    eye = torch.eye(8, device=device, dtype=dtype).view(1, 1, 8, 8)
    a_conj = oct_conj(A_std).unsqueeze(2)
    block = oct_mul(a_conj, eye)
    return block.permute(0, 3, 1, 2).reshape(n, 8, 8 * d)


def apply_G(G: Tensor, z: Tensor) -> Tensor:
    """V = G z with G: (n,8,8d), z: (8d,) -> V: (n,8)."""
    return torch.einsum("lmd,d->lm", G, z)


def apply_Gt_from_V(G: Tensor, W: Tensor) -> Tensor:
    """sum_l G_l^T W_l with W: (n,8) -> (8d,)."""
    return torch.einsum("lm,lmd->d", W, G)


def apply_Gt_weighted(G: Tensor, V: Tensor, R: Tensor) -> Tensor:
    """sum_l R_l G_l^T V_l with V: (n,8), R: (n,) -> (8d,)."""
    return torch.einsum("l,lm,lmd->d", R, V, G)


def forward_cwf(G: Tensor, z: Tensor) -> Tensor:
    """Predicted intensities yhat_l = ||G_l z||^2, shape (n,)."""
    v = apply_G(G, z)
    return (v * v).sum(dim=1)


def spectral_init_cwf(
        G: Tensor,
        y: Tensor,
        power_iters: int,
        init_scale_mode: Literal["generalized_wf", "sqrt_mean_y"],
        *,
        eps: float = 1e-18,
) -> Tensor:
    """
    Leading eigenvector of Y_gen = (1/n) sum_l y_l G_l^T G_l via power iteration,
    then scale per init_scale_mode. Returns z0 in R^{8d}.
    """
    if G.ndim != 3 or G.shape[1] != 8:
        raise ValueError(f"G must be (n, 8, 8d), got {tuple(G.shape)}")
    n = G.shape[0]
    d8 = G.shape[2]
    if d8 % 8 != 0:
        raise ValueError(f"G last dim must be multiple of 8, got {d8}")
    y_std = torch.as_tensor(y, dtype=torch.float64, device=G.device).reshape(-1)
    if y_std.shape[0] != n:
        raise ValueError(f"y must have shape ({n},), got {tuple(y_std.shape)}")
    if power_iters < 0:
        raise ValueError(f"power_iters must be non-negative, got {power_iters}")

    y_pos = torch.clamp(y_std, min=0.0)

    z = torch.randn(d8, dtype=torch.float64, device=G.device)
    z = z / z.norm().clamp_min(eps)

    for _ in range(power_iters):
        v = apply_G(G, z)
        z_next = apply_Gt_weighted(G, v, y_pos) / float(n)
        nn = z_next.norm()
        if bool(nn <= eps):
            z = torch.randn(d8, dtype=torch.float64, device=G.device)
            z = z / z.norm().clamp_min(eps)
            continue
        z = z_next / nn

    if init_scale_mode == "generalized_wf":
        n_dim = float(d8)
        sum_y = y_pos.sum()
        trace_per_row = (G * G).sum(dim=(1, 2))
        trace_sum = trace_per_row.sum().clamp_min(eps)
        lam_sq = n_dim * sum_y / trace_sum
        lam = torch.sqrt(lam_sq.clamp_min(0.0))
        z0 = lam * z
    elif init_scale_mode == "sqrt_mean_y":
        scale = torch.sqrt(torch.mean(y_pos))
        z0 = scale * z
    else:
        raise ValueError(
            f"init_scale_mode must be 'generalized_wf' or 'sqrt_mean_y', got {init_scale_mode!r}"
        )
    return z0
