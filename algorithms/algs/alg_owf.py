from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from algorithms.gradients.grad_owf import (
    apply_B_batched,
    apply_Bt_weighted_batched,
    owf_grad_from_B_batched,
    owf_loss_from_B_batched,
)
from torch import Tensor

from core.octonion_inner import intensity_measurements_explicit
from core.octonion_ops import normalize_oct_signal
from core.octonion_sign import sign_aligned_distance, right_phase_distance
from utils.utils_plt import plot_conv_curvs

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _ensure_float64_tensor(x: Any, name: str, device: torch.device) -> Tensor:
    """Return float64 tensor on device."""
    t = x if isinstance(x, Tensor) else torch.as_tensor(x)
    t = t.to(device=device, dtype=torch.float64)
    if t.numel() == 0:
        raise ValueError(f"{name} must be non-empty.")
    return t


def _check_A_shape(A: Tensor) -> Tuple[int, int, int]:
    if A.ndim != 4:
        raise ValueError(f"A must have shape (B, n, d, 8), got {tuple(A.shape)}")
    B, n, d, c = A.shape
    if c != 8:
        raise ValueError(f"A last dimension must be 8, got {c}")
    return B, n, d


def _check_x_shape(x: Tensor, B: int, d: int, name: str = "x") -> None:
    if x.shape != (B, d, 8):
        raise ValueError(f"{name} must have shape ({B}, {d}, 8), got {tuple(x.shape)}")


def _check_y_shape(y: Tensor, B: int, n: int) -> None:
    if y.shape != (B, n):
        raise ValueError(f"y must have shape ({B}, {n}), got {tuple(y.shape)}")
    if bool((y < 0.0).any().item()):
        raise ValueError(
            "y must be nonnegative for OWF intensity measurements, but negative entries were found."
        )


def _quat_conj(q: Tensor) -> Tensor:
    out = q.clone()
    out[..., 1:] = -out[..., 1:]
    return out


def _quat_mul(a: Tensor, b: Tensor) -> Tensor:
    a0, a1, a2, a3 = [a[..., i] for i in range(4)]
    b0, b1, b2, b3 = [b[..., i] for i in range(4)]
    return torch.stack(
        [
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ],
        dim=-1,
    )


def oct_conj(x: Tensor) -> Tensor:
    out = x.clone()
    out[..., 1:] = -out[..., 1:]
    return out


def oct_mul(a: Tensor, b: Tensor) -> Tensor:
    """Cayley-Dickson octonion product on last dim 8."""
    a_l, a_r = a[..., :4], a[..., 4:]
    b_l, b_r = b[..., :4], b[..., 4:]
    left = _quat_mul(a_l, b_l) - _quat_mul(_quat_conj(b_r), a_r)
    right = _quat_mul(b_r, a_l) + _quat_mul(a_r, _quat_conj(b_l))
    return torch.cat([left, right], dim=-1)


def normalize_oct_signal_batched(x: Tensor) -> Tensor:
    """Normalize each trial using whole-vector L2 norm."""
    norms = torch.linalg.norm(x.reshape(x.shape[0], -1), dim=1)
    if bool((norms == 0.0).any().item()):
        raise ValueError("Cannot normalize zero-norm octonion signal.")
    return x / norms.unsqueeze(1).unsqueeze(2)


def octonion_to_real_vector_batched(x: Tensor) -> Tensor:
    return x.reshape(x.shape[0], -1)


def real_vector_to_octonion_batched(z: Tensor, d: int) -> Tensor:
    if z.ndim != 2 or z.shape[1] != 8 * d:
        raise ValueError(f"z must have shape (B, {8 * d}), got {tuple(z.shape)}")
    return z.reshape(z.shape[0], d, 8)


def intensity_measurements_independent_batches(A: Tensor, x: Tensor) -> Tensor:
    """y[b,l] = |sum_j conj(A[b,l,j]) * x[b,j]|^2."""
    B, n, d = _check_A_shape(A)
    _check_x_shape(x, B, d, name="x")
    terms = oct_mul(oct_conj(A), x.unsqueeze(1))
    s = terms.sum(dim=2)
    return (s * s).sum(dim=2)


def _left_mult_real_repr_batch(o_batch: Tensor) -> Tensor:
    """G(o): vec(o*x)=G(o)vec(x), output (N,8,8)."""
    N = o_batch.shape[0]
    basis = torch.eye(8, dtype=o_batch.dtype, device=o_batch.device)
    cols = []
    for j in range(8):
        e = basis[j].unsqueeze(0).expand(N, 8)
        cols.append(oct_mul(o_batch, e))
    return torch.stack(cols, dim=2)


def build_owf_lifted_operator_batched(A: Tensor) -> Tensor:
    """Build B_op with shape (B, n, 8, 8d)."""
    B, n, d = _check_A_shape(A)
    ac = oct_conj(A).reshape(-1, 8)
    g_all = _left_mult_real_repr_batch(ac)  # (B*n*d, 8, 8)
    blocks = g_all.reshape(B, n, d, 8, 8)
    return blocks.permute(0, 1, 3, 2, 4).reshape(B, n, 8, 8 * d).contiguous()


def spectral_init_owf_batched(B_op: Tensor, y: Tensor, power_iters: int = 5) -> Tensor:
    """
    Paper-style spectral initialization consistent with the current project's OWF formulation.
    """
    if power_iters < 0:
        raise ValueError(f"power_iters must be non-negative, got {power_iters}")
    Bsz, n, _, d8 = B_op.shape
    z = torch.randn(Bsz, d8, dtype=torch.float64, device=B_op.device)
    z = z / torch.linalg.norm(z, dim=1, keepdim=True)
    for _ in range(power_iters):
        v = apply_B_batched(B_op, z)
        z_next = apply_Bt_weighted_batched(B_op, v, y) / float(n)
        norms = torch.linalg.norm(z_next, dim=1)
        if bool((norms == 0.0).any().item()):
            raise ValueError("Power iteration produced zero vector in spectral initialization.")
        z = z_next / norms.unsqueeze(1)
    sum_y = y.sum(dim=1)
    trace_sum = (B_op * B_op).sum(dim=(1, 2, 3))
    if bool((trace_sum == 0.0).any().item()):
        raise ValueError("Invalid lifted operator: sum(||B_l||_F^2) is zero.")
    lam_sq = float(d8) * sum_y / trace_sum
    lam = torch.sqrt(lam_sq)
    return lam.unsqueeze(1) * z


def sign_aligned_distance_batched(x_true: Tensor, x_est: Tensor) -> Tensor:
    d_plus = torch.linalg.norm((x_true - x_est).reshape(x_true.shape[0], -1), dim=1)
    d_minus = torch.linalg.norm((x_true + x_est).reshape(x_true.shape[0], -1), dim=1)
    return torch.minimum(d_plus, d_minus)


def right_phase_distance_batched(x_true: Tensor, x_est: Tensor) -> Tensor:
    """Placeholder only; not a true right-phase distance; not used in current tests."""
    return torch.linalg.norm((x_true - x_est).reshape(x_true.shape[0], -1), dim=1)


def raw_distance_batched(x_true: Tensor, x_est: Tensor) -> Tensor:
    return torch.linalg.norm((x_true - x_est).reshape(x_true.shape[0], -1), dim=1)


def resolve_alpha_eff_paper_batched(y: Tensor, n: int) -> Tensor:
    sum_y = y.sum(dim=1)
    if bool((sum_y == 0.0).any().item()):
        raise ValueError("paper_exact alpha undefined: some trials have sum(y) == 0.")
    return (5.0 * float(n)) / sum_y


def resolve_alpha_eff_manual_batched(alpha: float, B: int, device: torch.device) -> Tensor:
    return torch.full((B,), float(alpha), dtype=torch.float64, device=device)


@torch.no_grad()
def alg_owf_batched(
        A: Tensor,
        y: Tensor,
        T: int,
        *,
        power_iters: int = 5,
        alpha_mode: str = "paper_exact",
        alpha: Optional[float] = None,
        x_true: Optional[Tensor] = None,
        stop_err: float = 0.0,
        record_history: bool = True,
        verbose: bool = False,
        progress_every: int = 100,
) -> Tuple[Tensor, Dict[str, Any]]:
    if T < 0:
        raise ValueError(f"T must be non-negative, got {T}")
    if progress_every <= 0:
        raise ValueError(f"progress_every must be positive, got {progress_every}")

    if not isinstance(A, Tensor):
        A = torch.as_tensor(A)
    device = A.device
    A = _ensure_float64_tensor(A, "A", device)
    B, n, d = _check_A_shape(A)

    y = _ensure_float64_tensor(y, "y", device)
    _check_y_shape(y, B, n)

    x_true_std: Optional[Tensor] = None
    if x_true is not None:
        x_true_std = _ensure_float64_tensor(x_true, "x_true", device)
        _check_x_shape(x_true_std, B, d, name="x_true")

    if alpha_mode == "paper_exact":
        alpha_eff = resolve_alpha_eff_paper_batched(y, n)
    elif alpha_mode == "manual":
        if alpha is None:
            raise ValueError("alpha is required when alpha_mode='manual'.")
        alpha_eff = resolve_alpha_eff_manual_batched(alpha, B, device)
    else:
        raise ValueError(f"alpha_mode must be 'paper_exact' or 'manual', got {alpha_mode!r}")

    B_op = build_owf_lifted_operator_batched(A)
    z0 = spectral_init_owf_batched(B_op, y, power_iters=power_iters)
    z = z0.clone()

    per_trial_hit_epoch = torch.full((B,), int(T), dtype=torch.int64, device=device)
    hit_mask = torch.zeros(B, dtype=torch.bool, device=device)

    loss_hist = []
    grad_norm_hist = []
    dist_hist_sign = []

    # t=0 diagnostics/history.
    loss_0 = owf_loss_from_B_batched(B_op, z, y)
    g = owf_grad_from_B_batched(B_op, z, y)
    grad_norm_0 = torch.linalg.norm(g, dim=1)
    loss_hist.append(loss_0)
    grad_norm_hist.append(grad_norm_0)
    if x_true_std is not None:
        x_est_0 = real_vector_to_octonion_batched(z, d)
        dist_0 = sign_aligned_distance_batched(x_true_std, x_est_0)
        dist_hist_sign.append(dist_0)

    if verbose:
        z0_norm = torch.linalg.norm(z0, dim=1)
        sum_y = y.sum(dim=1)
        msg = (
            f"[alg_owf_batched] start: B={B}, n={n}, d={d}, T={T}, alpha_mode={alpha_mode}, "
            f"alpha_eff[min,med,max]=({float(alpha_eff.min().item()):.6e},"
            f"{float(torch.median(alpha_eff).item()):.6e},{float(alpha_eff.max().item()):.6e}), "
            f"z0_norm[min,med,max]=({float(z0_norm.min().item()):.6e},"
            f"{float(torch.median(z0_norm).item()):.6e},{float(z0_norm.max().item()):.6e}), "
            f"initial_loss[min,med,max]=({float(loss_0.min().item()):.6e},"
            f"{float(torch.median(loss_0).item()):.6e},{float(loss_0.max().item()):.6e}), "
            f"sum_y[min,med,max]=({float(sum_y.min().item()):.6e},"
            f"{float(torch.median(sum_y).item()):.6e},{float(sum_y.max().item()):.6e})"
        )
        if x_true_std is not None:
            msg += (
                f", initial_dist_sign[min,med,max]=({float(dist_0.min().item()):.6e},"
                f"{float(torch.median(dist_0).item()):.6e},{float(dist_0.max().item()):.6e})"
            )
        print(msg)

    for t in range(1, T + 1):
        z = z - alpha_eff.unsqueeze(1) * g

        if record_history:
            # Record epoch=t using post-update state.
            loss_t = owf_loss_from_B_batched(B_op, z, y)
            g = owf_grad_from_B_batched(B_op, z, y)
            grad_norm_t = torch.linalg.norm(g, dim=1)
            loss_hist.append(loss_t)
            grad_norm_hist.append(grad_norm_t)
            if x_true_std is not None:
                x_est_t = real_vector_to_octonion_batched(z, d)
                dist_t = sign_aligned_distance_batched(x_true_std, x_est_t)
                dist_hist_sign.append(dist_t)
        else:
            g = owf_grad_from_B_batched(B_op, z, y)

        if x_true_std is not None and stop_err > 0.0:
            x_est_t = real_vector_to_octonion_batched(z, d)
            dist_t = sign_aligned_distance_batched(x_true_std, x_est_t)
            newly = (~hit_mask) & (dist_t <= float(stop_err))
            per_trial_hit_epoch = torch.where(newly, torch.full_like(per_trial_hit_epoch, int(t)), per_trial_hit_epoch)
            hit_mask = hit_mask | newly

        if verbose and (t % progress_every == 0 or t == 1 or t == T):
            msg = f"[alg_owf_batched] epoch={t}/{T}"
            if record_history and len(loss_hist) > 0:
                msg += f", median_loss={float(torch.median(loss_hist[-1]).item()):.6e}"
                msg += f", median_grad_norm={float(torch.median(grad_norm_hist[-1]).item()):.6e}"
                if x_true_std is not None and len(dist_hist_sign) > 0:
                    msg += f", median_dist_sign={float(torch.median(dist_hist_sign[-1]).item()):.6e}"
            print(msg)

    x_est = real_vector_to_octonion_batched(z, d)
    final_loss = owf_loss_from_B_batched(B_op, z, y)
    final_dist_sign = (
        sign_aligned_distance_batched(x_true_std, x_est) if x_true_std is not None else torch.full((B,), float("nan"),
                                                                                                   dtype=torch.float64,
                                                                                                   device=device)
    )

    info: Dict[str, Any] = {
        "z0_proc": real_vector_to_octonion_batched(z0, d),
        "alpha_eff": alpha_eff,
        "final_dist_sign": final_dist_sign,
        "final_loss": final_loss,
        "per_trial_hit_epoch": per_trial_hit_epoch,
        "nan_flag": torch.isnan(z).any(dim=1),
        "inf_flag": torch.isinf(z).any(dim=1),
    }
    if record_history:
        info["loss_hist"] = torch.stack(loss_hist, dim=0) if len(loss_hist) > 0 else torch.empty((0, B),
                                                                                                 dtype=torch.float64,
                                                                                                 device=device)
        info["grad_norm_hist"] = (
            torch.stack(grad_norm_hist, dim=0) if len(grad_norm_hist) > 0 else torch.empty((0, B), dtype=torch.float64,
                                                                                           device=device)
        )
        if x_true_std is not None:
            info["dist_hist_sign"] = (
                torch.stack(dist_hist_sign, dim=0) if len(dist_hist_sign) > 0 else torch.empty((0, B),
                                                                                               dtype=torch.float64,
                                                                                               device=device)
            )
    return x_est, info


@torch.no_grad()
def alg_owf_cuda_success_rate_batched(
        A: Tensor,
        y: Tensor,
        T: int,
        *,
        seed: Optional[int] = None,
        power_iters: int = 5,
        alpha_mode: str = "manual",
        alpha: Optional[float] = 1e-2,
        x_true: Optional[Tensor] = None,
        stop_err: float = 1e-5,
        verbose: bool = False,
        progress_every: int = 1,
        record_history: bool = False,
) -> Tuple[Tensor, Dict[str, Any]]:
    """
    Batched success-rate driver for the pure paper OWF implementation in this module.

    Same measurement / lifted operator / loss / gradient / spectral init as
    ``alg_owf_batched``. No gradient sanitization, no NaN rollback, no alpha cap.

    For ``stop_err > 0``, converged trials stop updating (``z`` frozen) and the loop may
    exit early once all trials are done, matching the contract expected by
    ``scripts/main_2_sr.py`` (``info['per_trial_epochs']``).

    Returns ``per_trial_epochs`` as a ``list[int]`` (length ``B``), same as
    ``algorithms.algs.alg_owf.alg_owf_cuda_success_rate_batched``.
    """
    if seed is not None:
        torch.manual_seed(seed)
        if A.is_cuda:
            torch.cuda.manual_seed_all(seed)
    if T < 0:
        raise ValueError(f"T must be non-negative, got {T}")
    if progress_every <= 0:
        raise ValueError(f"progress_every must be positive, got {progress_every}")
    want_stop = stop_err > 0.0
    if want_stop and x_true is None:
        raise ValueError("x_true is required when stop_err > 0")

    if not isinstance(A, Tensor):
        A = torch.as_tensor(A)
    device = A.device
    A = _ensure_float64_tensor(A, "A", device)
    B, n, d = _check_A_shape(A)

    y = _ensure_float64_tensor(y, "y", device)
    _check_y_shape(y, B, n)

    if alpha_mode == "paper_exact":
        alpha_eff = resolve_alpha_eff_paper_batched(y, n)
    elif alpha_mode == "manual":
        if alpha is None:
            raise ValueError("alpha is required when alpha_mode='manual'.")
        alpha_eff = resolve_alpha_eff_manual_batched(alpha, B, device)
    else:
        raise ValueError(f"alpha_mode must be 'paper_exact' or 'manual', got {alpha_mode!r}")

    B_op = build_owf_lifted_operator_batched(A)
    z0 = spectral_init_owf_batched(B_op, y, power_iters=power_iters)
    z = z0.clone()
    g = owf_grad_from_B_batched(B_op, z, y)

    done = torch.zeros(B, dtype=torch.bool, device=device)
    conv_epoch = torch.full((B,), int(T), dtype=torch.int64, device=device)
    x_true_std: Optional[Tensor] = None
    if want_stop:
        x_true_std = _ensure_float64_tensor(x_true, "x_true", device)
        _check_x_shape(x_true_std, B, d, name="x_true")

    loss_hist: list[Tensor] = []
    grad_norm_hist: list[Tensor] = []
    dist_hist_sign: list[Tensor] = []

    if record_history:
        loss_hist.append(owf_loss_from_B_batched(B_op, z, y))
        grad_norm_hist.append(torch.linalg.norm(g, dim=1))
        if x_true_std is not None:
            dist_hist_sign.append(
                sign_aligned_distance_batched(x_true_std, real_vector_to_octonion_batched(z, d))
            )

    if verbose:
        print(
            f"[alg_owf_cuda_success_rate_batched] B={B}, n={n}, d={d}, T={T}, "
            f"alpha_mode={alpha_mode}, alpha_eff[min,med,max]=("
            f"{float(alpha_eff.min().item()):.6e},"
            f"{float(torch.median(alpha_eff).item()):.6e},"
            f"{float(alpha_eff.max().item()):.6e})"
        )

    thr = torch.as_tensor(stop_err, dtype=torch.float64, device=device)

    for t in range(1, int(T) + 1):
        if want_stop and bool(done.all().item()):
            break
        z_new = z - alpha_eff.unsqueeze(1) * g
        z = torch.where(done.unsqueeze(1), z, z_new) if want_stop else z_new
        g = owf_grad_from_B_batched(B_op, z, y)

        if x_true_std is not None:
            x_est = real_vector_to_octonion_batched(z, d)
            d_pm = sign_aligned_distance_batched(x_true_std, x_est)
            if want_stop:
                newly = (~done) & (d_pm <= thr)
                if bool(newly.any().item()):
                    conv_epoch = torch.where(newly, torch.full_like(conv_epoch, int(t)), conv_epoch)
                    done = done | newly
            if record_history:
                loss_hist.append(owf_loss_from_B_batched(B_op, z, y))
                grad_norm_hist.append(torch.linalg.norm(g, dim=1))
                dist_hist_sign.append(d_pm)

        if verbose and (t % progress_every == 0 or t == 1 or t == int(T)):
            msg = f"[alg_owf_cuda_success_rate_batched] epoch={t}/{T}"
            if x_true_std is not None:
                msg += (
                    f", max_dist_sign={float(d_pm.max().item()):.6e}, "
                    f"done={int(done.sum().item())}/{B}"
                )
            print(msg)

    x_est_final = real_vector_to_octonion_batched(z, d)
    info: Dict[str, Any] = {
        "per_trial_epochs": [int(x) for x in conv_epoch.detach().cpu().tolist()],
        "z0_proc": real_vector_to_octonion_batched(z0, d),
        "alpha_eff": alpha_eff,
    }
    if record_history and len(loss_hist) > 0:
        info["loss_hist"] = torch.stack(loss_hist, dim=0)
        info["grad_norm_hist"] = torch.stack(grad_norm_hist, dim=0)
        if x_true_std is not None and len(dist_hist_sign) > 0:
            info["dist_hist_sign"] = torch.stack(dist_hist_sign, dim=0)
    return x_est_final, info


@torch.no_grad()
def alg_owf_cuda_batched(
        A: Tensor,
        y: Tensor,
        T: int,
        *,
        seed: Optional[int] = None,
        power_iters: int = 5,
        alpha: Optional[float] = 1e-2,
        alpha_mode: str = "manual",
        beta: Optional[Tensor] = None,
        verbose: bool = False,
        progress_every: int = 1,
) -> Tuple[Tensor, Dict[str, Any]]:
    """
    Real-image unified entrypoint: shared ``A`` and batched ``y``.

    ``beta`` is accepted for API symmetry with ORKM-family batched drivers and is unused.
    """
    del beta
    y_std = torch.as_tensor(y, dtype=torch.float64, device=A.device)
    if y_std.ndim != 2:
        raise ValueError(f"y must be (B, n), got {tuple(y_std.shape)}")
    Bsz = int(y_std.shape[0])
    A_std = _ensure_float64_tensor(A, "A", A.device)
    if A_std.ndim != 3:
        raise ValueError(f"A must be (n, d, 8), got {tuple(A_std.shape)}")
    A_batched = A_std.unsqueeze(0).expand(Bsz, -1, -1, -1).contiguous()
    return alg_owf_cuda_success_rate_batched(
        A=A_batched,
        y=y_std,
        T=T,
        seed=seed,
        power_iters=power_iters,
        alpha_mode=alpha_mode,
        alpha=alpha,
        x_true=None,
        stop_err=0.0,
        verbose=verbose,
        progress_every=progress_every,
        record_history=False,
    )


@torch.no_grad()
def alg_owf_cuda_slice(
        A: Tensor,
        y: Tensor,
        T: int,
        *,
        seed: Optional[int] = None,
        power_iters: int = 5,
        alpha: Optional[float] = 1e-2,
        alpha_mode: str = "manual",
        beta: Optional[Tensor] = None,
        verbose: bool = False,
        progress_every: int = 1,
        checkpoint_steps: Optional[list[int]] = None,
) -> Tuple[Tensor, Dict[str, Any]]:
    del beta
    if seed is not None:
        torch.manual_seed(seed)
        if A.is_cuda:
            torch.cuda.manual_seed_all(seed)
    if T < 0:
        raise ValueError(f"T must be non-negative, got {T}")
    if progress_every <= 0:
        raise ValueError(f"progress_every must be positive, got {progress_every}")
    if checkpoint_steps is None or len(checkpoint_steps) == 0:
        raise ValueError("checkpoint_steps must be a non-empty list of positive ints")
    ck_sorted = sorted({int(t) for t in checkpoint_steps if int(t) > 0})
    if not ck_sorted:
        raise ValueError("checkpoint_steps must contain at least one positive int")
    if ck_sorted[-1] > int(T):
        raise ValueError(f"checkpoint_steps must be within [1, T={T}], got {ck_sorted}")

    y_std = torch.as_tensor(y, dtype=torch.float64, device=A.device)
    if y_std.ndim != 2:
        raise ValueError(f"y must be (B, n), got {tuple(y_std.shape)}")
    Bsz = int(y_std.shape[0])
    A_std = _ensure_float64_tensor(A, "A", A.device)
    if A_std.ndim != 3:
        raise ValueError(f"A must be (n, d, 8), got {tuple(A_std.shape)}")
    A_batched = A_std.unsqueeze(0).expand(Bsz, -1, -1, -1).contiguous()
    _, n, d = _check_A_shape(A_batched)

    if alpha_mode == "paper_exact":
        alpha_eff = resolve_alpha_eff_paper_batched(y_std, n)
    elif alpha_mode == "manual":
        if alpha is None:
            raise ValueError("alpha is required when alpha_mode='manual'.")
        alpha_eff = resolve_alpha_eff_manual_batched(alpha, Bsz, A_batched.device)
    else:
        raise ValueError(f"alpha_mode must be 'paper_exact' or 'manual', got {alpha_mode!r}")

    B_op = build_owf_lifted_operator_batched(A_batched)
    z0 = spectral_init_owf_batched(B_op, y_std, power_iters=power_iters)
    z = z0.clone()
    g = owf_grad_from_B_batched(B_op, z, y_std)
    checkpoints: Dict[int, Tensor] = {}

    for t in range(1, int(T) + 1):
        z = z - alpha_eff.unsqueeze(1) * g
        g = owf_grad_from_B_batched(B_op, z, y_std)
        if t in ck_sorted:
            checkpoints[t] = real_vector_to_octonion_batched(z, d).detach().clone()
        if verbose and (t % progress_every == 0 or t == 1 or t == int(T)):
            print(f"[alg_owf_cuda_slice] epoch={t}/{T}")

    x_est_final = real_vector_to_octonion_batched(z, d)
    info: Dict[str, Any] = {
        "z0_proc": real_vector_to_octonion_batched(z0, d),
        "slice_checkpoints": checkpoints,
    }
    return x_est_final, info


def _finite_difference_grad_check() -> None:
    torch.manual_seed(7)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, n, d = 2, 12, 4
    A = torch.randn(B, n, d, 8, dtype=torch.float64, device=device)
    x_true = normalize_oct_signal_batched(torch.randn(B, d, 8, dtype=torch.float64, device=device))
    y = intensity_measurements_independent_batches(A, x_true)
    B_op = build_owf_lifted_operator_batched(A)
    z = torch.randn(B, 8 * d, dtype=torch.float64, device=device)
    g = owf_grad_from_B_batched(B_op, z, y)

    eps = 1e-7
    b, k = 0, 3
    e = torch.zeros_like(z)
    e[b, k] = 1.0
    f_plus = owf_loss_from_B_batched(B_op, z + eps * e, y)[b]
    f_minus = owf_loss_from_B_batched(B_op, z - eps * e, y)[b]
    fd = (f_plus - f_minus) / (2.0 * eps)
    ad = g[b, k]
    rel = torch.abs(fd - ad) / torch.maximum(torch.tensor(1.0, dtype=torch.float64, device=device), torch.abs(fd))
    print(f"[grad_check] finite_diff={float(fd):.6e}, analytic={float(ad):.6e}, rel_err={float(rel):.6e}")


def run_owf_main() -> None:
    seed = 11
    d = 100
    n_over_d = 20
    n = n_over_d * d
    T = 2000
    power_iters = 500
    alpha_mode = "manual"
    alpha = 1e-2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dist_tol = 1e-5
    progress_every = max(1, T // 10)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    print(
        f"[run_owf_paper] config: device={device}, seed={seed}, d={d}, n={n}, T={T}, "
        f"power_iters={power_iters}, alpha_mode={alpha_mode}, alpha={alpha:.3e}, dist_tol={dist_tol:.1e}"
    )

    # Build single-trial data then lift to batched shape B=1.
    A_single = torch.randn(n, d, 8, dtype=torch.float64, device=device)
    x_true_single = normalize_oct_signal(torch.randn(d, 8, dtype=torch.float64, device=device))
    y_single = intensity_measurements_explicit(A_single, x_true_single)
    A = A_single.unsqueeze(0)
    x_true = x_true_single.unsqueeze(0)
    y = y_single.unsqueeze(0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    x_est_b, history = alg_owf_batched(
        A=A,
        y=y,
        T=T,
        power_iters=power_iters,
        alpha_mode=alpha_mode,
        alpha=alpha,
        x_true=x_true,
        stop_err=0.0,
        record_history=True,
        verbose=True,
        progress_every=progress_every,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    wall = time.time() - t0
    x_est = x_est_b[0]
    dist = float(sign_aligned_distance(x_true_single, x_est).item())
    dist_rphase = float(right_phase_distance(x_true_single, x_est).item())

    dist_hist = history.get("dist_hist_sign", None)
    csv_saved = None
    if isinstance(dist_hist, torch.Tensor) and dist_hist.ndim == 2 and dist_hist.shape[1] >= 1:
        dist_one = torch.clamp(dist_hist[:, 0], min=1e-300).detach().cpu().numpy()
        ln_vals = np.log(dist_one)
        x_steps = np.arange(dist_one.shape[0], dtype=float)
        loss_hist = history.get("loss_hist", None)
        grad_hist = history.get("grad_norm_hist", None)
        loss_one: Optional[np.ndarray] = None
        grad_one: Optional[np.ndarray] = None
        if isinstance(loss_hist, torch.Tensor) and loss_hist.ndim == 2 and loss_hist.shape[1] >= 1:
            loss_one = loss_hist[:, 0].detach().cpu().numpy()
        if isinstance(grad_hist, torch.Tensor) and grad_hist.ndim == 2 and grad_hist.shape[1] >= 1:
            grad_one = grad_hist[:, 0].detach().cpu().numpy()

        out_dir = PROJECT_ROOT / "output" / "convergence_curves"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = out_dir / f"owf_paper_curve_d{d}_n{n}_T{T}_seed{seed}_{stamp}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "dist_sign", "ln_dist_sign", "loss", "grad_norm"])
            for i in range(int(x_steps.shape[0])):
                lv = float(loss_one[i]) if loss_one is not None and i < int(loss_one.shape[0]) else float("nan")
                gv = float(grad_one[i]) if grad_one is not None and i < int(grad_one.shape[0]) else float("nan")
                w.writerow([int(i), float(dist_one[i]), float(ln_vals[i]), lv, gv])
        csv_saved = csv_path

        plot_conv_curvs(
            x=x_steps,
            data_series=[{"y": ln_vals, "label": "OWF-paper", "style": "-", "color": "seagreen"}],
            title="OWF-paper: ln(dist_sign) vs epochs",
            xlabel=f"full-gradient epochs (d={d}, n={n})",
            ylabel="ln(dist_sign)",
            figsize=(8, 4),
            show_preview=True,
        )

    print(
        f"[run_owf_paper] final_dist_sign={dist:.6e}, final_right_phase_dist={dist_rphase:.6e}, "
        f"success={bool(dist <= dist_tol)}, epochs={T}, "
        f"wall={wall:.3f}s"
    )
    if csv_saved is not None:
        print(f"[run_owf_paper] curve CSV saved: {csv_saved}")


if __name__ == "__main__":
    run_owf_main()
