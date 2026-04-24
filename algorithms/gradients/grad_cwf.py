from __future__ import annotations

import torch
from torch import Tensor

from algorithms.initializations.init_cwf import apply_G, apply_Gt_weighted


def _cwf_apply_G_batched(G: Tensor, z: Tensor) -> Tensor:
    """V = G z with G: (B,n,8,8d), z: (B,8d) -> V: (B,n,8). Uses bmm on CUDA-friendly layouts."""
    if G.ndim != 4 or z.ndim != 2:
        raise ValueError(f"G must be (B,n,8,8d) and z must be (B,8d), got {tuple(G.shape)}, {tuple(z.shape)}")
    bsz, n, eight, d8 = G.shape
    if eight != 8:
        raise ValueError(f"G dim 2 must be 8, got {eight}")
    if G.shape[0] != z.shape[0] or d8 != z.shape[1]:
        raise ValueError(f"G/z shape mismatch: G{tuple(G.shape)}, z{tuple(z.shape)}")
    z_rep = z.unsqueeze(1).expand(bsz, n, d8).reshape(bsz * n, d8, 1)
    g_flat = G.reshape(bsz * n, 8, d8)
    v_flat = torch.bmm(g_flat, z_rep).squeeze(-1)
    return v_flat.view(bsz, n, 8)


def cwf_loss_from_G(G: Tensor, z: Tensor, y: Tensor) -> Tensor:
    """
    f(z) = (1/(4n)) * sum_l (||G_l z||^2 - y_l)^2.
    """
    v = apply_G(G, z)
    q = (v * v).sum(dim=1)
    y_std = torch.as_tensor(y, dtype=torch.float64, device=G.device).reshape(-1)
    r = q - y_std
    n = G.shape[0]
    return (r * r).sum() / (4.0 * float(n))


def cwf_grad_from_G(G: Tensor, z: Tensor, y: Tensor) -> Tensor:
    """
    grad f(z) = (1/n) * sum_l (||G_l z||^2 - y_l) * G_l^T (G_l z).
    """
    v = apply_G(G, z)
    q = (v * v).sum(dim=1)
    y_std = torch.as_tensor(y, dtype=torch.float64, device=G.device).reshape(-1)
    r = (q - y_std) / float(G.shape[0])
    return apply_Gt_weighted(G, v, r)


def cwf_loss_from_G_batched(G: Tensor, z: Tensor, y: Tensor) -> Tensor:
    """
    Per-trial CWF loss for independent batches:
        f_b(z_b) = (1/(4n)) * sum_l (||G_{b,l} z_b||^2 - y_{b,l})^2.

    Args:
        G: (B, n, 8, 8d)
        z: (B, 8d)
        y: (B, n)

    Returns:
        (B,) tensor of losses.
    """
    if G.ndim != 4 or z.ndim != 2:
        raise ValueError(f"G must be (B,n,8,8d) and z must be (B,8d), got {tuple(G.shape)}, {tuple(z.shape)}")
    if G.shape[0] != z.shape[0] or G.shape[3] != z.shape[1]:
        raise ValueError(f"G/z shape mismatch: G{tuple(G.shape)}, z{tuple(z.shape)}")
    v = _cwf_apply_G_batched(G, z)
    q = (v * v).sum(dim=2)
    y_std = torch.as_tensor(y, dtype=torch.float64, device=G.device)
    if y_std.shape != (G.shape[0], G.shape[1]):
        raise ValueError(f"y must be (B,n)=({G.shape[0]},{G.shape[1]}), got {tuple(y_std.shape)}")
    r = q - y_std
    n = int(G.shape[1])
    return (r * r).sum(dim=1) / (4.0 * float(n))


def cwf_grad_from_G_batched(G: Tensor, z: Tensor, y: Tensor) -> Tensor:
    """
    Per-trial CWF gradient for independent batches.

    Args:
        G: (B, n, 8, 8d)
        z: (B, 8d)
        y: (B, n)

    Returns:
        (B, 8d) tensor of gradients.
    """
    if G.ndim != 4 or z.ndim != 2:
        raise ValueError(f"G must be (B,n,8,8d) and z must be (B,8d), got {tuple(G.shape)}, {tuple(z.shape)}")
    if G.shape[0] != z.shape[0] or G.shape[3] != z.shape[1]:
        raise ValueError(f"G/z shape mismatch: G{tuple(G.shape)}, z{tuple(z.shape)}")
    v = _cwf_apply_G_batched(G, z)
    q = (v * v).sum(dim=2)
    y_std = torch.as_tensor(y, dtype=torch.float64, device=G.device)
    if y_std.shape != (G.shape[0], G.shape[1]):
        raise ValueError(f"y must be (B,n)=({G.shape[0]},{G.shape[1]}), got {tuple(y_std.shape)}")
    n = int(G.shape[1])
    r = (q - y_std) / float(n)
    # sum_n r_bn * (v_bn^T G_bn) with v_bn in R^8, G_bn in R^{8 x 8d}
    piece = (v.unsqueeze(-1) * G).sum(dim=2)
    return (r.unsqueeze(2) * piece).sum(dim=1)
