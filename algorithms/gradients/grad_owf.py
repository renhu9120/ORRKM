from __future__ import annotations

import torch
from torch import Tensor


def apply_B_batched(B_op: Tensor, z: Tensor) -> Tensor:
    """Apply lifted operator: (B,n,8,8d) x (B,8d) -> (B,n,8)."""
    if (
        B_op.ndim != 4
        or z.ndim != 2
        or B_op.shape[0] != z.shape[0]
        or B_op.shape[3] != z.shape[1]
    ):
        raise ValueError(
            f"expected B_op (B,n,8,8d), z (B,8d); got {tuple(B_op.shape)}, {tuple(z.shape)}"
        )
    return torch.einsum("bnmd,bd->bnm", B_op, z)


def apply_Bt_weighted_batched(B_op: Tensor, v: Tensor, r: Tensor) -> Tensor:
    """
    Weighted adjoint application:
      sum_l r[b,l] * B_op[b,l]^T v[b,l]
    """
    if B_op.ndim != 4 or v.ndim != 3 or r.ndim != 2:
        raise ValueError("B_op, v, r must be rank-4, rank-3, rank-2 respectively.")
    if B_op.shape[:3] != v.shape or B_op.shape[:2] != r.shape:
        raise ValueError("B_op, v, r leading dimensions must match.")
    return torch.einsum("bn,bnm,bnmd->bd", r, v, B_op)


def owf_loss_from_B_batched(B_op: Tensor, z: Tensor, y: Tensor) -> Tensor:
    """
    Per-trial OWF loss:
      f_b(z_b) = (1/(4n)) * sum_l (||B_{b,l} z_b||^2 - y_{b,l})^2
    """
    v = apply_B_batched(B_op, z)
    q = (v * v).sum(dim=2)
    n = B_op.shape[1]
    r = q - y
    return (r * r).sum(dim=1) / (4.0 * float(n))


def owf_grad_from_B_batched(B_op: Tensor, z: Tensor, y: Tensor) -> Tensor:
    """
    Per-trial OWF gradient:
      grad f_b(z_b) = (1/n) * sum_l (||B_{b,l} z_b||^2 - y_{b,l}) * B_{b,l}^T(B_{b,l} z_b)
    """
    v = apply_B_batched(B_op, z)
    q = (v * v).sum(dim=2)
    n = B_op.shape[1]
    r = (q - y) / float(n)
    return apply_Bt_weighted_batched(B_op, v, r)
