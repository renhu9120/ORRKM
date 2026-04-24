from __future__ import annotations

import torch
from torch import Tensor

from algorithms.constants import DEFAULT_BETA_EPS, DEFAULT_PHASE_EPS
from core.octonion_base import ensure_octonion_tensor
from core.octonion_inner import intensity_measurements_explicit, row_energy_batch, row_inner_fast
from core.octonion_inner import row_energy_explicit
from core.octonion_ops import raw_distance, estimate_global_right_phase, apply_global_right_phase
from core.octonion_ops import oct_abs_sq, oct_conj, oct_mul, oct_phase
from core.octonion_sign import (
    absolute_inner_product_similarity,
    sign_aligned_distance,
    sign_aligned_distance_batched,
)


def _to_scalar_float64(value: float | Tensor, *, device: torch.device, name: str) -> Tensor:
    scalar = torch.as_tensor(value, dtype=torch.float64, device=device)
    if scalar.numel() != 1:
        raise ValueError(f"{name} must be a scalar, got shape {tuple(scalar.shape)}")
    return scalar.reshape(())


def _orkm_row_sampling_probs(beta_vec: Tensor) -> Tensor:
    """Fixed ORKM sampling law: p_l = beta_l / sum_m beta_m (must sum to a positive total)."""
    b = torch.as_tensor(beta_vec, dtype=torch.float64).reshape(-1)
    s = float(b.sum().item())
    if s <= 0.0:
        raise ValueError("ORKM row sampling requires positive total row energy sum(beta) > 0")
    return b / b.sum()


def _orkm_row_sampling_probs_batched(beta_bn: Tensor) -> Tensor:
    """
    Batched ORKM sampling law: for each batch row b, p_{b,l} = beta_{b,l} / sum_m beta_{b,m}.

    ``beta_bn`` must be (B, n) float64; every trial must have sum_b row energy strictly positive.
    """
    b = torch.as_tensor(beta_bn, dtype=torch.float64)
    if b.ndim != 2:
        raise ValueError(f"beta_bn must have shape (B, n), got {tuple(b.shape)}")
    sums = b.sum(dim=1, keepdim=True)
    if bool((sums <= 0.0).any().item()):
        raise ValueError(
            "ORKM batched row sampling requires sum(beta[b, :]) > 0 for every batch index b"
        )
    return b / sums


def presample_orkm_row_indices(
        beta_vec: Tensor,
        max_iters: int,
        n: int,
        *,
        generator: torch.Generator | None = None,
) -> Tensor:
    """
    Pre-draw ORKM row indices for ``max_iters`` epochs (``n`` i.i.d. draws per epoch,
    with replacement, ``p_l ∝ beta_l``).

    Returns ``(max_iters, n)`` int64 on the same device as ``beta_vec``.
    """
    if max_iters < 0:
        raise ValueError(f"max_iters must be non-negative, got {max_iters}")
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    b = torch.as_tensor(beta_vec, dtype=torch.float64)
    row_probs = _orkm_row_sampling_probs(b.reshape(-1))
    if int(row_probs.numel()) != int(n):
        raise ValueError(f"beta_vec must encode n={n} rows, got {int(row_probs.numel())}")
    device = row_probs.device
    out = torch.empty((max_iters, n), dtype=torch.long, device=device)
    for ep in range(max_iters):
        out[ep] = torch.multinomial(
            row_probs, num_samples=n, replacement=True, generator=generator
        )
    return out


def _validate_presampled_rows_2d(rows: Tensor, *, max_iters: int, n: int, device: torch.device) -> None:
    r = torch.as_tensor(rows, device=device)
    if r.dtype not in (torch.int64, torch.int32, torch.long):
        raise ValueError(f"presampled_rows must be integer dtype, got {r.dtype}")
    if r.ndim != 2 or int(r.shape[0]) != int(max_iters) or int(r.shape[1]) != int(n):
        raise ValueError(
            f"presampled_rows must have shape (max_iters, n)=({max_iters}, {n}), got {tuple(r.shape)}"
        )
    if bool((r < 0).any().item()) or bool((r >= n).any().item()):
        raise ValueError("presampled_rows entries must be in [0, n-1]")


def _validate_presampled_rows_batched(rows: Tensor, *, max_iters: int, B: int, n: int, device: torch.device) -> None:
    r = torch.as_tensor(rows, device=device)
    if r.dtype not in (torch.int64, torch.int32, torch.long):
        raise ValueError(f"presampled_rows_batched must be integer dtype, got {r.dtype}")
    if r.ndim != 3 or int(r.shape[0]) != int(max_iters) or int(r.shape[1]) != int(B) or int(r.shape[2]) != int(n):
        raise ValueError(
            "presampled_rows_batched must have shape (max_iters, B, n)="
            f"({max_iters}, {B}, {n}), got {tuple(r.shape)}"
        )
    if bool((r < 0).any().item()) or bool((r >= n).any().item()):
        raise ValueError("presampled_rows_batched entries must be in [0, n-1]")


def _epoch_row_index_fingerprints_1d(sampled_rows_1d: Tensor) -> tuple[int, float]:
    idx = torch.as_tensor(sampled_rows_1d, dtype=torch.int64).reshape(-1)
    s1 = int(idx.sum().item())
    s2 = float((idx.to(dtype=torch.float64) ** 2).sum().item())
    return s1, s2


def orkm_single_row_update_fast(
        x: Tensor,
        a_row: Tensor,
        y_l: float | Tensor,
        *,
        omega: float | Tensor = 1.0,
        phase_eps: float = DEFAULT_PHASE_EPS,
        beta_eps: float = DEFAULT_BETA_EPS,
        return_info: bool = False,
) -> Tensor | tuple[Tensor, dict[str, float | int | bool | str]]:
    """
    One explicit-octonion ORKM row update (no relaxation): x <- x + beta_l^{-1} a_l r_l.

    If the row response has undefined phase (|u_l| ~ 0) or beta_l is below ``beta_eps``,
    the step is skipped (part of the mathematical definition under degeneracy).
    """
    x_std = ensure_octonion_tensor(x, name="x")
    a_row_std = ensure_octonion_tensor(a_row, name="a_row")
    if x_std.ndim != 2 or a_row_std.ndim != 2:
        raise ValueError(
            f"x and a_row must both have shape (d, 8), got {tuple(x_std.shape)} and {tuple(a_row_std.shape)}"
        )
    if x_std.shape != a_row_std.shape:
        raise ValueError(
            f"Shape mismatch: x{tuple(x_std.shape)} vs a_row{tuple(a_row_std.shape)}"
        )

    y_scalar = _to_scalar_float64(y_l, device=x_std.device, name="y_l")
    b_l = torch.sqrt(torch.clamp(y_scalar, min=0.0))

    s = row_inner_fast(a_row_std, x_std)
    phase_s, valid = oct_phase(s, eps=phase_eps)
    if not bool(valid.item()):
        x_out = x_std.clone()
        if return_info:
            info = {
                "skipped": True,
                "skip_reason": "phase_invalid",
                "phase_valid": False,
                "beta_value": float("nan"),
            }
            return x_out, info
        return x_out

    s_target = b_l * phase_s
    r = s_target - s

    beta_l = row_energy_explicit(a_row_std)
    if bool(beta_l <= beta_eps):
        x_out = x_std.clone()
        if return_info:
            info = {
                "skipped": True,
                "skip_reason": "beta_too_small",
                "phase_valid": True,
                "beta_value": float(beta_l.item()),
            }
            return x_out, info
        return x_out

    omega_t = _to_scalar_float64(omega, device=x_std.device, name="omega")
    if not bool((omega_t > 0).item()):
        raise ValueError("omega must be a positive scalar")
    step_scale = omega_t / beta_l
    delta = oct_mul(a_row_std, r)
    x_new = x_std + step_scale * delta

    if return_info:
        info = {
            "skipped": False,
            "skip_reason": "none",
            "phase_valid": True,
            "beta_value": float(beta_l.item()),
        }
        return x_new, info
    return x_new


def grad_orkm(
        A: Tensor,
        y: Tensor,
        x0: Tensor,
        max_iters: int,
        *,
        omega: float | Tensor = 1.0,
        presampled_rows: Tensor | None = None,
        x_true_proc: Tensor | None = None,
        record_meas_rel: bool = False,
        stop_err: float = 0.0,
        verbose: bool = False,
        progress_every: int = 1,
        return_info: bool = False,
) -> Tensor | tuple[Tensor, dict[str, object]]:
    """
    Explicit-octonion ORKM baseline: each epoch runs ``n`` i.i.d. row draws with replacement
    from p_l ∝ beta_l, then applies one row update per draw. No relaxation parameter.

    Optional ``presampled_rows`` of shape ``(max_iters, n)`` (indices in ``[0, n-1]``) fixes the
    per-epoch row draws (for controlled ORKM vs ORRKM comparisons on the same orbit).

    Oracle early-stop (optional) uses ``sign_aligned_distance`` only.

    If ``record_meas_rel`` is True, measurement relative error may use auxiliary right-phase
    alignment for continuity with legacy logs; it is an engineering diagnostic only—not for
    stopping, success, or primary reporting.
    """
    A_std = ensure_octonion_tensor(A, name="A")
    x_std = ensure_octonion_tensor(x0, name="x0")
    if A_std.ndim != 3:
        raise ValueError(f"A must have shape (n, d, 8), got {tuple(A_std.shape)}")
    if x_std.ndim != 2:
        raise ValueError(f"x0 must have shape (d, 8), got {tuple(x_std.shape)}")
    if A_std.shape[1] != x_std.shape[0]:
        raise ValueError(
            f"Incompatible dimensions: A.shape={tuple(A_std.shape)}, x0.shape={tuple(x_std.shape)}"
        )
    if max_iters < 0:
        raise ValueError(f"max_iters must be non-negative, got {max_iters}")
    if progress_every <= 0:
        raise ValueError(f"progress_every must be positive, got {progress_every}")

    n = A_std.shape[0]
    y_std = torch.as_tensor(y, dtype=torch.float64, device=A_std.device).reshape(-1)
    if y_std.shape[0] != n:
        raise ValueError(f"y must have shape ({n},), got {tuple(y_std.shape)}")

    beta_vec = row_energy_batch(A_std).reshape(-1)
    row_probs = _orkm_row_sampling_probs(beta_vec)
    if presampled_rows is not None:
        _validate_presampled_rows_2d(
            presampled_rows, max_iters=int(max_iters), n=int(n), device=A_std.device
        )

    x_est = x_std.clone()
    skip_count_total = 0
    total_row_updates = 0
    epoch_skip_counts: list[int] = []
    epoch_row_update_counts: list[int] = []
    epoch_draw_counts: list[int] = []
    epoch_effective_update_counts: list[int] = []
    iter_hist: list[int] = [0]
    orbit_log_iters: list[int] = []
    orbit_log_ln: list[float] = []
    orbit_log_raw: list[float] = []
    orbit_log_pm: list[float] = []
    orbit_log_absip: list[float] = []
    orbit_log_meas_rel: list[float] = []
    epoch_row_index_sum: list[int] = []
    epoch_row_index_sq_sum: list[float] = []

    if x_true_proc is not None:
        x_true_std = ensure_octonion_tensor(x_true_proc, name="x_true_proc")
        if x_true_std.shape != x_est.shape:
            raise ValueError(
                f"Shape mismatch: x_true_proc{tuple(x_true_std.shape)} vs x0{tuple(x_est.shape)}"
            )
        d0 = sign_aligned_distance(x_true_std, x_est).item()
        d0_raw = raw_distance(x_true_std, x_est).item()
        absip0 = absolute_inner_product_similarity(x_true_std, x_est).item()
        orbit_log_iters.append(0)
        orbit_log_ln.append(float(torch.log(torch.tensor(max(d0, 1e-300), dtype=torch.float64)).item()))
        orbit_log_raw.append(float(d0_raw))
        orbit_log_pm.append(float(d0))
        orbit_log_absip.append(float(absip0))
        if record_meas_rel:
            q0 = estimate_global_right_phase(x_true_std, x_est)
            x0_al = apply_global_right_phase(x_est, q0)
            y_hat0 = intensity_measurements_explicit(A_std, x0_al)
            mr0 = float((torch.linalg.norm(y_hat0 - y_std) / torch.linalg.norm(y_std)).item())
            orbit_log_meas_rel.append(mr0)
    else:
        x_true_std = None
    if verbose:
        print(f"[grad_orkm] start: n={n}, max_epochs={max_iters}, row_sampling=p_l ∝ beta_l (with replacement)")

    for ep in range(max_iters):
        if presampled_rows is None:
            sampled_rows = torch.multinomial(row_probs, num_samples=n, replacement=True)
        else:
            sampled_rows = torch.as_tensor(
                presampled_rows[ep], device=A_std.device, dtype=torch.long
            ).reshape(n)
        if return_info:
            fp1, fp2 = _epoch_row_index_fingerprints_1d(sampled_rows)
            epoch_row_index_sum.append(fp1)
            epoch_row_index_sq_sum.append(fp2)
        epoch_skips = 0
        for l in sampled_rows.tolist():
            x_est, row_info = orkm_single_row_update_fast(
                x_est,
                A_std[l],
                y_std[l],
                omega=omega,
                return_info=True,
            )
            if bool(row_info["skipped"]):
                epoch_skips += 1
        total_row_updates += n
        skip_count_total += epoch_skips
        epoch_skip_counts.append(epoch_skips)
        epoch_row_update_counts.append(n)
        epoch_draw_counts.append(n)
        epoch_effective_update_counts.append(n - epoch_skips)
        iter_hist.append(ep + 1)

        d_pm = None
        if x_true_std is not None:
            d_pm = sign_aligned_distance(x_true_std, x_est).item()
            d_raw = raw_distance(x_true_std, x_est).item()
            absip = absolute_inner_product_similarity(x_true_std, x_est).item()
            orbit_log_iters.append(ep + 1)
            orbit_log_ln.append(
                float(torch.log(torch.tensor(max(d_pm, 1e-300), dtype=torch.float64)).item())
            )
            orbit_log_raw.append(float(d_raw))
            orbit_log_pm.append(float(d_pm))
            orbit_log_absip.append(float(absip))
            if record_meas_rel:
                q_it = estimate_global_right_phase(x_true_std, x_est)
                x_al = apply_global_right_phase(x_est, q_it)
                y_hat = intensity_measurements_explicit(A_std, x_al)
                mr = float((torch.linalg.norm(y_hat - y_std) / torch.linalg.norm(y_std)).item())
                orbit_log_meas_rel.append(mr)
            if stop_err > 0.0 and d_pm <= stop_err:
                if verbose:
                    log_pm_stop = float(
                        torch.log(torch.tensor(max(d_pm, 1e-300), dtype=torch.float64)).item()
                    )
                    print(
                        f"[grad_orkm] epoch={ep + 1}/{max_iters}, skip={epoch_skips}/{n}, "
                        f"dist_sign={d_pm:.6e}, log(dist_sign)={log_pm_stop:.6e}, "
                        f"early_stop=True"
                    )
                break
        if verbose and ((ep + 1) % progress_every == 0 or (ep + 1) == max_iters or ep == 0):
            msg = f"[grad_orkm] epoch={ep + 1}/{max_iters}"
            if d_pm is not None:
                log_pm = float(
                    torch.log(torch.tensor(max(d_pm, 1e-300), dtype=torch.float64)).item()
                )
                msg += f", dist_sign={d_pm:.6e}, log(dist_sign)={log_pm:.6e}"
                if orbit_log_meas_rel:
                    msg += f", meas_rel={orbit_log_meas_rel[-1]:.6e}"
            else:
                msg += ", dist_sign=N/A, log(dist_sign)=N/A"
            print(msg)

    if not return_info:
        return x_est

    skip_ratio = 0.0 if total_row_updates == 0 else skip_count_total / total_row_updates
    # epoch_row_update_counts: legacy-compatible alias of epoch_draw_counts (n draws/epoch).
    info = {
        "skip_count_total": int(skip_count_total),
        "total_row_updates": int(total_row_updates),
        "skip_ratio": float(skip_ratio),
        "epoch_skip_counts": epoch_skip_counts,
        "epoch_row_update_counts": epoch_row_update_counts,
        "epoch_draw_counts": epoch_draw_counts,
        "epoch_effective_update_counts": epoch_effective_update_counts,
        "iter": iter_hist,
        "orbit_log_iters": orbit_log_iters,
        "orbit_log_ln": orbit_log_ln,
        "orbit_log_raw": orbit_log_raw,
        "orbit_log_pm": orbit_log_pm,
        "orbit_log_absip": orbit_log_absip,
        "orbit_log_meas_rel": orbit_log_meas_rel,
        "epoch_row_index_sum": epoch_row_index_sum,
        "epoch_row_index_sq_sum": epoch_row_index_sq_sum,
    }
    if verbose:
        print(
            f"[grad_orkm] done: executed_epochs={len(epoch_row_update_counts)}, "
            f"total_skip_ratio={skip_ratio:.2%}"
        )
    return x_est, info


def orkm_single_row_update_fast_beta(
        x: Tensor,
        a_row: Tensor,
        y_l: float | Tensor,
        beta_l: float | Tensor,
        *,
        omega: float | Tensor = 1.0,
        phase_eps: float = DEFAULT_PHASE_EPS,
        beta_eps: float = DEFAULT_BETA_EPS,
        return_info: bool = False,
) -> Tensor | tuple[Tensor, dict[str, float | int | bool | str]]:
    """
    Same ORKM row update as ``orkm_single_row_update_fast``, but ``beta_l`` is supplied
    (row energy) instead of recomputed from ``a_row``. Step scale is fixed at ``1/beta_l``.
    """
    x_std = ensure_octonion_tensor(x, name="x")
    a_row_std = ensure_octonion_tensor(a_row, name="a_row")
    if x_std.ndim != 2 or a_row_std.ndim != 2:
        raise ValueError(
            f"x and a_row must both have shape (d, 8), got {tuple(x_std.shape)} and {tuple(a_row_std.shape)}"
        )
    if x_std.shape != a_row_std.shape:
        raise ValueError(
            f"Shape mismatch: x{tuple(x_std.shape)} vs a_row{tuple(a_row_std.shape)}"
        )

    y_scalar = _to_scalar_float64(y_l, device=x_std.device, name="y_l")
    b_l = torch.sqrt(torch.clamp(y_scalar, min=0.0))

    beta_tensor = torch.as_tensor(beta_l, dtype=torch.float64, device=x_std.device).reshape(())

    s = row_inner_fast(a_row_std, x_std)
    phase_s, valid = oct_phase(s, eps=phase_eps)
    if not bool(valid.item()):
        x_out = x_std.clone()
        if return_info:
            info = {
                "skipped": True,
                "skip_reason": "phase_invalid",
                "phase_valid": False,
                "beta_value": float("nan"),
            }
            return x_out, info
        return x_out

    s_target = b_l * phase_s
    r = s_target - s

    if bool(beta_tensor <= beta_eps):
        x_out = x_std.clone()
        if return_info:
            info = {
                "skipped": True,
                "skip_reason": "beta_too_small",
                "phase_valid": True,
                "beta_value": float(beta_tensor.item()),
            }
            return x_out, info
        return x_out

    omega_t = _to_scalar_float64(omega, device=x_std.device, name="omega")
    if not bool((omega_t > 0).item()):
        raise ValueError("omega must be a positive scalar")
    step_scale = omega_t / beta_tensor
    delta = oct_mul(a_row_std, r)
    x_new = x_std + step_scale * delta

    if return_info:
        info = {
            "skipped": False,
            "skip_reason": "none",
            "phase_valid": True,
            "beta_value": float(beta_tensor.item()),
        }
        return x_new, info
    return x_new


def _row_inner_batched_for_fixed_row(x_batch: Tensor, a_row: Tensor) -> Tensor:
    """
    x_batch: (B, d, 8), a_row: (d, 8) -> s: (B, 8)
    s_b = sum_j conj(a_row[j]) * x_batch[b, j]
    """
    xb = ensure_octonion_tensor(x_batch, name="x_batch")
    ar = ensure_octonion_tensor(a_row, name="a_row")
    if xb.ndim != 3 or ar.ndim != 2:
        raise ValueError(f"expected x_batch (B,d,8) and a_row (d,8), got {tuple(xb.shape)}, {tuple(ar.shape)}")
    if xb.shape[1:] != ar.shape:
        raise ValueError(f"shape mismatch x_batch{tuple(xb.shape)} vs a_row{tuple(ar.shape)}")
    terms = oct_mul(oct_conj(ar).unsqueeze(0), xb)
    return terms.sum(dim=1)


def orkm_single_row_update_fast_beta_batched(
        x_batch: Tensor,
        a_row: Tensor,
        y_l: Tensor,
        beta_l: float | Tensor,
        *,
        omega: float | Tensor = 1.0,
        phase_eps: float = DEFAULT_PHASE_EPS,
        beta_eps: float = DEFAULT_BETA_EPS,
) -> tuple[Tensor, int]:
    """
    One ORKM row update for batch ``x_batch`` (B, d, 8), shared ``a_row`` (d, 8).
    ``y_l`` has shape (B,). Returns updated ``x`` and number of skipped batch elements.
    """
    xb = ensure_octonion_tensor(x_batch, name="x_batch")
    ar = ensure_octonion_tensor(a_row, name="a_row")
    B = int(xb.shape[0])
    yv = torch.as_tensor(y_l, dtype=torch.float64, device=xb.device).reshape(B)
    beta_tensor = torch.as_tensor(beta_l, dtype=torch.float64, device=xb.device).reshape(())

    b_l = torch.sqrt(torch.clamp(yv, min=0.0))
    s = _row_inner_batched_for_fixed_row(xb, ar)
    phase_s, valid = oct_phase(s, eps=phase_eps)
    s_target = b_l.unsqueeze(-1) * phase_s
    r = s_target - s
    skipped = ~valid | (beta_tensor <= beta_eps)
    n_skipped = int(skipped.sum().item())
    if n_skipped == B:
        return xb.clone(), n_skipped

    omega_t = _to_scalar_float64(omega, device=xb.device, name="omega")
    if not bool((omega_t > 0).item()):
        raise ValueError("omega must be a positive scalar")
    step_scale = omega_t / beta_tensor
    delta = oct_mul(ar.unsqueeze(0), r.unsqueeze(1))
    upd = step_scale * delta
    x_new = torch.where(skipped.unsqueeze(-1).unsqueeze(-1), xb, xb + upd)
    return x_new, n_skipped


def orkm_single_row_update_fast_beta_batched_independent(
        x_batch: Tensor,
        a_rows: Tensor,
        y_l: Tensor,
        beta_row: Tensor,
        *,
        omega: float | Tensor = 1.0,
        phase_eps: float = DEFAULT_PHASE_EPS,
        beta_eps: float = DEFAULT_BETA_EPS,
) -> tuple[Tensor, int]:
    """
    ORKM row update for batch where each index has its own measurement row ``a_rows[b]`` (B, d, 8).
    """
    xb = ensure_octonion_tensor(x_batch, name="x_batch")
    ar = ensure_octonion_tensor(a_rows, name="a_rows")
    if xb.ndim != 3 or ar.ndim != 3:
        raise ValueError(f"expected (B,d,8), got x_batch{tuple(xb.shape)}, a_rows{tuple(ar.shape)}")
    if xb.shape != ar.shape:
        raise ValueError(f"shape mismatch x_batch{tuple(xb.shape)} vs a_rows{tuple(ar.shape)}")
    B = int(xb.shape[0])
    yv = torch.as_tensor(y_l, dtype=torch.float64, device=xb.device).reshape(B)
    beta_b = torch.as_tensor(beta_row, dtype=torch.float64, device=xb.device).reshape(B)

    b_l = torch.sqrt(torch.clamp(yv, min=0.0))
    terms = oct_mul(oct_conj(ar), xb)
    s = terms.sum(dim=1)
    phase_s, valid = oct_phase(s, eps=phase_eps)
    s_target = b_l.unsqueeze(-1) * phase_s
    r = s_target - s
    skipped = ~valid | (beta_b <= beta_eps)
    n_skipped = int(skipped.sum().item())
    if n_skipped == B:
        return xb.clone(), n_skipped

    omega_t = _to_scalar_float64(omega, device=xb.device, name="omega")
    if not bool((omega_t > 0).item()):
        raise ValueError("omega must be a positive scalar")
    step_scale = (omega_t / beta_b).view(B, 1, 1)
    delta = oct_mul(ar, r.unsqueeze(1))
    upd = step_scale * delta
    x_new = torch.where(skipped.unsqueeze(-1).unsqueeze(-1), xb, xb + upd)
    return x_new, n_skipped


def grad_orkm_cuda(
        A: Tensor,
        y: Tensor,
        x0: Tensor,
        max_iters: int,
        *,
        omega: float | Tensor = 1.0,
        beta: Tensor | None = None,
        presampled_rows: Tensor | None = None,
        x_true_proc: Tensor | None = None,
        record_orbit_metrics: bool = False,
        record_meas_rel: bool = False,
        stop_err: float = 0.0,
        verbose: bool = False,
        progress_every: int = 1,
        return_info: bool = False,
) -> Tensor | tuple[Tensor, dict[str, object]]:
    """
    CUDA-oriented ORKM loop: optional cached ``beta``, fixed p_l ∝ beta_l sampling with replacement
    (``n`` draws per epoch). No relaxation parameter. Oracle early-stop uses ``sign_aligned_distance``.

    Optional ``presampled_rows`` of shape ``(max_iters, n)`` fixes per-epoch draws (same contract as
    ``grad_orkm``).

    If ``record_meas_rel`` is True, measurement relative error may use auxiliary right-phase
    alignment; engineering diagnostic only—not for stopping, success, or primary reporting.
    """
    A_std = ensure_octonion_tensor(A, name="A")
    x_std = ensure_octonion_tensor(x0, name="x0")
    if A_std.ndim != 3:
        raise ValueError(f"A must have shape (n, d, 8), got {tuple(A_std.shape)}")
    if x_std.ndim != 2:
        raise ValueError(f"x0 must have shape (d, 8), got {tuple(x_std.shape)}")
    if A_std.shape[1] != x_std.shape[0]:
        raise ValueError(
            f"Incompatible dimensions: A.shape={tuple(A_std.shape)}, x0.shape={tuple(x_std.shape)}"
        )
    if max_iters < 0:
        raise ValueError(f"max_iters must be non-negative, got {max_iters}")
    if progress_every <= 0:
        raise ValueError(f"progress_every must be positive, got {progress_every}")

    n = A_std.shape[0]
    y_std = torch.as_tensor(y, dtype=torch.float64, device=A_std.device).reshape(-1)
    if y_std.shape[0] != n:
        raise ValueError(f"y must have shape ({n},), got {tuple(y_std.shape)}")

    if beta is None:
        beta_vec = row_energy_batch(A_std).reshape(-1)
    else:
        beta_vec = torch.as_tensor(beta, dtype=torch.float64, device=A_std.device).reshape(-1)
        if beta_vec.shape[0] != n:
            raise ValueError(f"beta must have shape ({n},), got {tuple(beta_vec.shape)}")
    row_probs = _orkm_row_sampling_probs(beta_vec)
    if presampled_rows is not None:
        _validate_presampled_rows_2d(
            presampled_rows, max_iters=int(max_iters), n=int(n), device=A_std.device
        )

    x_est = x_std.clone()
    skip_count_total = 0
    total_row_updates = 0
    epoch_skip_counts: list[int] = []
    epoch_row_update_counts: list[int] = []
    epoch_draw_counts: list[int] = []
    epoch_effective_update_counts: list[int] = []
    iter_hist: list[int] = [0]
    orbit_log_iters: list[int] = []
    orbit_log_ln: list[float] = []
    orbit_log_raw: list[float] = []
    orbit_log_pm: list[float] = []
    orbit_log_absip: list[float] = []
    orbit_log_meas_rel: list[float] = []
    epoch_row_index_sum: list[int] = []
    epoch_row_index_sq_sum: list[float] = []

    want_orbit = record_orbit_metrics and (x_true_proc is not None)
    want_meas = record_meas_rel and (x_true_proc is not None)
    need_x_true = x_true_proc is not None and (
            record_orbit_metrics or record_meas_rel or stop_err > 0.0
    )
    x_true_std: Tensor | None = None
    if need_x_true:
        x_true_std = ensure_octonion_tensor(x_true_proc, name="x_true_proc")
        if x_true_std.shape != x_est.shape:
            raise ValueError(
                f"Shape mismatch: x_true_proc{tuple(x_true_std.shape)} vs x0{tuple(x_est.shape)}"
            )
    if want_orbit:
        assert x_true_std is not None
        d0 = sign_aligned_distance(x_true_std, x_est).item()
        d0_raw = raw_distance(x_true_std, x_est).item()
        absip0 = absolute_inner_product_similarity(x_true_std, x_est).item()
        orbit_log_iters.append(0)
        orbit_log_ln.append(float(torch.log(torch.tensor(max(d0, 1e-300), dtype=torch.float64)).item()))
        orbit_log_raw.append(float(d0_raw))
        orbit_log_pm.append(float(d0))
        orbit_log_absip.append(float(absip0))
        if record_meas_rel:
            q0 = estimate_global_right_phase(x_true_std, x_est)
            x0_al = apply_global_right_phase(x_est, q0)
            y_hat0 = intensity_measurements_explicit(A_std, x0_al)
            mr0 = float((torch.linalg.norm(y_hat0 - y_std) / torch.linalg.norm(y_std)).item())
            orbit_log_meas_rel.append(mr0)
    elif want_meas:
        assert x_true_std is not None
        q0 = estimate_global_right_phase(x_true_std, x_est)
        x0_al = apply_global_right_phase(x_est, q0)
        y_hat0 = intensity_measurements_explicit(A_std, x0_al)
        mr0 = float((torch.linalg.norm(y_hat0 - y_std) / torch.linalg.norm(y_std)).item())
        orbit_log_meas_rel.append(mr0)

    if verbose:
        print(f"[grad_orkm_cuda] start: n={n}, max_epochs={max_iters}, row_sampling=p_l ∝ beta_l (with replacement)")

    for ep in range(max_iters):
        if presampled_rows is None:
            sampled_rows = torch.multinomial(row_probs, num_samples=n, replacement=True)
        else:
            sampled_rows = torch.as_tensor(
                presampled_rows[ep], device=A_std.device, dtype=torch.long
            ).reshape(n)
        if return_info:
            fp1, fp2 = _epoch_row_index_fingerprints_1d(sampled_rows)
            epoch_row_index_sum.append(fp1)
            epoch_row_index_sq_sum.append(fp2)
        epoch_skips = 0
        for l in sampled_rows.tolist():
            x_est, row_info = orkm_single_row_update_fast_beta(
                x_est,
                A_std[l],
                y_std[l],
                beta_vec[l],
                omega=omega,
                return_info=True,
            )
            if bool(row_info["skipped"]):
                epoch_skips += 1
        total_row_updates += n
        skip_count_total += epoch_skips
        epoch_skip_counts.append(epoch_skips)
        epoch_row_update_counts.append(n)
        epoch_draw_counts.append(n)
        epoch_effective_update_counts.append(n - epoch_skips)
        iter_hist.append(ep + 1)

        d_pm = None
        if x_true_std is not None:
            d_pm = sign_aligned_distance(x_true_std, x_est).item()
            if want_orbit:
                assert x_true_std is not None
                d_raw = raw_distance(x_true_std, x_est).item()
                absip = absolute_inner_product_similarity(x_true_std, x_est).item()
                orbit_log_iters.append(ep + 1)
                orbit_log_ln.append(
                    float(torch.log(torch.tensor(max(d_pm, 1e-300), dtype=torch.float64)).item())
                )
                orbit_log_raw.append(float(d_raw))
                orbit_log_pm.append(float(d_pm))
                orbit_log_absip.append(float(absip))
            if record_meas_rel:
                q_it = estimate_global_right_phase(x_true_std, x_est)
                x_al = apply_global_right_phase(x_est, q_it)
                y_hat = intensity_measurements_explicit(A_std, x_al)
                mr = float((torch.linalg.norm(y_hat - y_std) / torch.linalg.norm(y_std)).item())
                orbit_log_meas_rel.append(mr)
            if stop_err > 0.0 and d_pm <= stop_err:
                if verbose:
                    log_pm_stop = float(
                        torch.log(torch.tensor(max(d_pm, 1e-300), dtype=torch.float64)).item()
                    )
                    print(
                        f"[grad_orkm_cuda] epoch={ep + 1}/{max_iters}, skip={epoch_skips}/{n}, "
                        f"dist_sign={d_pm:.6e}, log(dist_sign)={log_pm_stop:.6e}, early_stop=True"
                    )
                break
        if verbose and ((ep + 1) % progress_every == 0 or (ep + 1) == max_iters or ep == 0):
            msg = f"[grad_orkm_cuda] epoch={ep + 1}/{max_iters}"
            if d_pm is not None:
                log_pm = float(
                    torch.log(torch.tensor(max(d_pm, 1e-300), dtype=torch.float64)).item()
                )
                msg += f", dist_sign={d_pm:.6e}, log(dist_sign)={log_pm:.6e}"
                if orbit_log_meas_rel:
                    msg += f", meas_rel={orbit_log_meas_rel[-1]:.6e}"
            else:
                msg += ", dist_sign=N/A, log(dist_sign)=N/A"
            print(msg)

    if not return_info:
        return x_est

    skip_ratio = 0.0 if total_row_updates == 0 else skip_count_total / total_row_updates
    # epoch_row_update_counts: legacy-compatible alias of epoch_draw_counts (n draws/epoch).
    info = {
        "skip_count_total": int(skip_count_total),
        "total_row_updates": int(total_row_updates),
        "skip_ratio": float(skip_ratio),
        "epoch_skip_counts": epoch_skip_counts,
        "epoch_row_update_counts": epoch_row_update_counts,
        "epoch_draw_counts": epoch_draw_counts,
        "epoch_effective_update_counts": epoch_effective_update_counts,
        "iter": iter_hist,
        "orbit_log_iters": orbit_log_iters,
        "orbit_log_ln": orbit_log_ln,
        "orbit_log_raw": orbit_log_raw,
        "orbit_log_pm": orbit_log_pm,
        "orbit_log_absip": orbit_log_absip,
        "orbit_log_meas_rel": orbit_log_meas_rel,
        "epoch_row_index_sum": epoch_row_index_sum,
        "epoch_row_index_sq_sum": epoch_row_index_sq_sum,
    }
    if verbose:
        print(
            f"[grad_orkm_cuda] done: executed_epochs={len(epoch_row_update_counts)}, "
            f"total_skip_ratio={skip_ratio:.2%}"
        )
    return x_est, info


def grad_orkm_cuda_batched(
        A: Tensor,
        y: Tensor,
        x0: Tensor,
        max_iters: int,
        *,
        omega: float | Tensor = 1.0,
        beta: Tensor | None = None,
        record_orbit_metrics: bool = False,
        record_meas_rel: bool = False,
        stop_err: float = 0.0,
        verbose: bool = False,
        progress_every: int = 1,
        return_info: bool = False,
) -> Tensor | tuple[Tensor, dict[str, object]]:
    """
    Batched ORKM: ``x0`` / ``y`` have leading batch dim ``B``; all patches share the same ``A``.
    Each epoch draws ``n`` row indices i.i.d. from p_l ∝ beta_l with replacement; the same
    sequence is applied to every batch element (synchronized updates).
    """
    if record_orbit_metrics or record_meas_rel or stop_err > 0.0:
        raise NotImplementedError(
            "grad_orkm_cuda_batched only supports production mode: "
            "record_orbit_metrics=False, record_meas_rel=False, stop_err=0"
        )

    A_std = ensure_octonion_tensor(A, name="A")
    if A_std.ndim != 3:
        raise ValueError(f"A must have shape (n, d, 8), got {tuple(A_std.shape)}")
    n, d, _ = A_std.shape

    xb = ensure_octonion_tensor(x0, name="x0")
    if xb.ndim != 3:
        raise ValueError(f"x0 must have shape (B, d, 8), got {tuple(xb.shape)}")
    if xb.shape[1] != d:
        raise ValueError(f"x0 d mismatch: got {xb.shape[1]}, A has d={d}")
    B = int(xb.shape[0])

    y_std = torch.as_tensor(y, dtype=torch.float64, device=A_std.device)
    if y_std.ndim != 2 or y_std.shape[0] != B or y_std.shape[1] != n:
        raise ValueError(f"y must be (B, {n}), got {tuple(y_std.shape)}")

    if max_iters < 0:
        raise ValueError(f"max_iters must be non-negative, got {max_iters}")
    if progress_every <= 0:
        raise ValueError(f"progress_every must be positive, got {progress_every}")

    if beta is None:
        beta_vec = row_energy_batch(A_std).reshape(-1)
    else:
        beta_vec = torch.as_tensor(beta, dtype=torch.float64, device=A_std.device).reshape(-1)
        if beta_vec.shape[0] != n:
            raise ValueError(f"beta must have shape ({n},), got {tuple(beta_vec.shape)}")
    row_probs = _orkm_row_sampling_probs(beta_vec)

    x_est = xb.clone()
    skip_count_total = 0
    total_row_updates = 0
    epoch_skip_counts: list[int] = []
    epoch_row_update_counts: list[int] = []
    epoch_draw_counts: list[int] = []
    epoch_effective_update_counts: list[int] = []

    if verbose:
        print(
            f"[grad_orkm_cuda_batched] B={B}, n={n}, d={d}, max_epochs={max_iters}, "
            f"shared row draws per epoch, p_l ∝ beta_l"
        )

    for ep in range(max_iters):
        sampled_rows = torch.multinomial(row_probs, num_samples=n, replacement=True)
        epoch_skips = 0
        for l in sampled_rows.tolist():
            x_est, n_sk = orkm_single_row_update_fast_beta_batched(
                x_est,
                A_std[l],
                y_std[:, l],
                beta_vec[l],
                omega=omega,
            )
            epoch_skips += n_sk
        total_row_updates += n * B
        skip_count_total += epoch_skips
        epoch_skip_counts.append(epoch_skips)
        epoch_row_update_counts.append(n)
        epoch_draw_counts.append(n)
        epoch_effective_update_counts.append(n * B - epoch_skips)

        if verbose and ((ep + 1) % progress_every == 0 or (ep + 1) == max_iters or ep == 0):
            print(f"[grad_orkm_cuda_batched] epoch={ep + 1}/{max_iters}, epoch_element_skips={epoch_skips}")

    if not return_info:
        return x_est

    skip_ratio = 0.0 if total_row_updates == 0 else skip_count_total / total_row_updates
    # epoch_row_update_counts: legacy-compatible alias of epoch_draw_counts (n draws/epoch).
    info = {
        "skip_count_total": int(skip_count_total),
        "total_row_updates": int(total_row_updates),
        "skip_ratio": float(skip_ratio),
        "epoch_skip_counts": epoch_skip_counts,
        "epoch_row_update_counts": epoch_row_update_counts,
        "epoch_draw_counts": epoch_draw_counts,
        "epoch_effective_update_counts": epoch_effective_update_counts,
    }
    return x_est, info


def grad_orkm_cuda_batched_checkpointed(
        A: Tensor,
        y: Tensor,
        x0: Tensor,
        max_iters: int,
        *,
        omega: float | Tensor = 1.0,
        beta: Tensor | None = None,
        verbose: bool = False,
        progress_every: int = 1,
        return_info: bool = False,
        checkpoint_epochs: list[int] | None = None,
) -> Tensor | tuple[Tensor, dict[str, object]]:
    """
    Same production-mode behavior as ``grad_orkm_cuda_batched``, but additionally records
    ``x_est`` snapshots at the end of selected epochs.

    ``checkpoint_epochs`` uses **1-based** epoch indices, i.e. values in ``[1, max_iters]``.
    A snapshot is taken **after** completing that epoch's ``n`` shared row draws.
    """
    if checkpoint_epochs is None or len(checkpoint_epochs) == 0:
        raise ValueError("checkpoint_epochs must be a non-empty list of positive ints")

    A_std = ensure_octonion_tensor(A, name="A")
    if A_std.ndim != 3:
        raise ValueError(f"A must have shape (n, d, 8), got {tuple(A_std.shape)}")
    n, d, _ = A_std.shape

    xb = ensure_octonion_tensor(x0, name="x0")
    if xb.ndim != 3:
        raise ValueError(f"x0 must have shape (B, d, 8), got {tuple(xb.shape)}")
    if xb.shape[1] != d:
        raise ValueError(f"x0 d mismatch: got {xb.shape[1]}, A has d={d}")
    B = int(xb.shape[0])

    y_std = torch.as_tensor(y, dtype=torch.float64, device=A_std.device)
    if y_std.ndim != 2 or y_std.shape[0] != B or y_std.shape[1] != n:
        raise ValueError(f"y must be (B, {n}), got {tuple(y_std.shape)}")

    if max_iters < 0:
        raise ValueError(f"max_iters must be non-negative, got {max_iters}")
    if progress_every <= 0:
        raise ValueError(f"progress_every must be positive, got {progress_every}")

    ck_sorted = sorted({int(t) for t in checkpoint_epochs if int(t) > 0})
    if not ck_sorted:
        raise ValueError("checkpoint_epochs must contain at least one positive int")
    if ck_sorted[-1] > int(max_iters):
        raise ValueError(
            f"checkpoint_epochs must be within [1, max_iters={int(max_iters)}], got {ck_sorted}"
        )

    if beta is None:
        beta_vec = row_energy_batch(A_std).reshape(-1)
    else:
        beta_vec = torch.as_tensor(beta, dtype=torch.float64, device=A_std.device).reshape(-1)
        if beta_vec.shape[0] != n:
            raise ValueError(f"beta must have shape ({n},), got {tuple(beta_vec.shape)}")
    row_probs = _orkm_row_sampling_probs(beta_vec)

    x_est = xb.clone()
    skip_count_total = 0
    total_row_updates = 0
    epoch_skip_counts: list[int] = []
    epoch_row_update_counts: list[int] = []
    epoch_draw_counts: list[int] = []
    epoch_effective_update_counts: list[int] = []

    checkpoints: dict[int, Tensor] = {}
    ck_ptr = 0
    next_ck = ck_sorted[ck_ptr]

    if verbose:
        print(
            f"[grad_orkm_cuda_batched_checkpointed] B={B}, n={n}, d={d}, max_epochs={max_iters}, "
            f"checkpoints={ck_sorted}, shared row draws per epoch, p_l ∝ beta_l"
        )

    for ep in range(max_iters):
        sampled_rows = torch.multinomial(row_probs, num_samples=n, replacement=True)
        epoch_skips = 0
        for l in sampled_rows.tolist():
            x_est, n_sk = orkm_single_row_update_fast_beta_batched(
                x_est,
                A_std[l],
                y_std[:, l],
                beta_vec[l],
                omega=omega,
            )
            epoch_skips += n_sk
        total_row_updates += n * B
        skip_count_total += epoch_skips
        epoch_skip_counts.append(epoch_skips)
        epoch_row_update_counts.append(n)
        epoch_draw_counts.append(n)
        epoch_effective_update_counts.append(n * B - epoch_skips)

        epoch_idx_1based = ep + 1
        if epoch_idx_1based == next_ck:
            checkpoints[int(epoch_idx_1based)] = x_est.detach().clone()
            ck_ptr += 1
            if ck_ptr >= len(ck_sorted):
                next_ck = None
            else:
                next_ck = ck_sorted[ck_ptr]

        if verbose and (
            (epoch_idx_1based) % progress_every == 0
            or epoch_idx_1based == max_iters
            or ep == 0
        ):
            print(
                f"[grad_orkm_cuda_batched_checkpointed] epoch={epoch_idx_1based}/{max_iters}, "
                f"epoch_element_skips={epoch_skips}"
            )

    if not return_info:
        return x_est

    skip_ratio = 0.0 if total_row_updates == 0 else skip_count_total / total_row_updates
    info = {
        "skip_count_total": int(skip_count_total),
        "total_row_updates": int(total_row_updates),
        "skip_ratio": float(skip_ratio),
        "epoch_skip_counts": epoch_skip_counts,
        "epoch_row_update_counts": epoch_row_update_counts,
        "epoch_draw_counts": epoch_draw_counts,
        "epoch_effective_update_counts": epoch_effective_update_counts,
        "checkpoints": checkpoints,
        "checkpoint_epochs": ck_sorted,
    }
    return x_est, info


def grad_orkm_cuda_batched_independent_A(
        A: Tensor,
        y: Tensor,
        x0: Tensor,
        max_iters: int,
        *,
        omega: float | Tensor = 1.0,
        presampled_rows_batched: Tensor | None = None,
        x_true: Tensor | None = None,
        stop_err: float = 0.0,
        verbose: bool = False,
        progress_every: int = 1,
        return_info: bool = False,
) -> Tensor | tuple[Tensor, dict[str, object]]:
    """
    Batched ORKM with a **different** measurement tensor per batch index:
    ``A`` is ``(B, n, d, 8)``, ``y`` / ``x0`` are ``(B, n)`` / ``(B, d, 8)``.

    Optional ``presampled_rows_batched`` of shape ``(max_iters, B, n)`` fixes all per-epoch,
    per-trial row draws (for controlled comparisons vs ORRKM).

    **Mathematically** this is equivalent to running ORKM independently on each batch
    slice ``b``, up to shared batched tensor execution: trial ``b`` uses
    ``beta_{b,l} = sum_j |A[b,l,j]|^2``, row law     ``p_{b,l} = beta_{b,l} / sum_m beta_{b,m}``,
    and each epoch performs ``n`` i.i.d. with-replacement draws from that trial's law.
    Inner steps gather ``(B, d, 8)`` rows so ``orkm_single_row_update_fast_beta_batched_independent``
    applies vectorized updates.

    If ``stop_err > 0``, pass ``x_true`` (B, d, 8): oracle early-stop when
    ``sign_aligned_distance <= stop_err`` (per batch element). Converged indices stop
    receiving state updates (masked); for tensor-shape reasons the batched kernel may
    still run. Skip-related counters in ``return_info`` are therefore **element-level
    implementation statistics**, not exact post-convergence process counts for frozen trials.
    """
    A_std = ensure_octonion_tensor(A, name="A")
    if A_std.ndim != 4:
        raise ValueError(f"A must have shape (B, n, d, 8), got {tuple(A_std.shape)}")
    B, n, d, _ = A_std.shape
    if _ != 8:
        raise ValueError(f"A last dim must be 8, got {tuple(A_std.shape)}")

    xb = ensure_octonion_tensor(x0, name="x0")
    if xb.shape != (B, d, 8):
        raise ValueError(f"x0 must be (B, d, 8) with B={B}, d={d}, got {tuple(xb.shape)}")

    y_std = torch.as_tensor(y, dtype=torch.float64, device=A_std.device)
    if y_std.shape != (B, n):
        raise ValueError(f"y must be (B, n)=({B},{n}), got {tuple(y_std.shape)}")

    if max_iters < 0:
        raise ValueError(f"max_iters must be non-negative, got {max_iters}")
    if progress_every <= 0:
        raise ValueError(f"progress_every must be positive, got {progress_every}")

    want_stop = stop_err > 0.0
    x_true_std: Tensor | None = None
    if want_stop:
        if x_true is None:
            raise ValueError("x_true is required when stop_err > 0")
        x_true_std = ensure_octonion_tensor(x_true, name="x_true")
        if x_true_std.shape != (B, d, 8):
            raise ValueError(f"x_true must be (B, d, 8)=({B},{d},8), got {tuple(x_true_std.shape)}")

    beta_bn = oct_abs_sq(A_std).sum(dim=2)
    row_probs_bn = _orkm_row_sampling_probs_batched(beta_bn)
    if presampled_rows_batched is not None:
        _validate_presampled_rows_batched(
            presampled_rows_batched,
            max_iters=int(max_iters),
            B=int(B),
            n=int(n),
            device=A_std.device,
        )

    x_est = xb.clone()
    skip_count_total = 0
    total_row_updates = 0
    epoch_skip_counts: list[int] = []
    epoch_row_update_counts: list[int] = []
    epoch_draw_counts: list[int] = []
    epoch_effective_update_counts: list[int] = []
    epoch_row_index_sum: list[int] = []
    epoch_row_index_sq_sum: list[float] = []

    done = torch.zeros(B, dtype=torch.bool, device=A_std.device)
    conv_epoch = torch.zeros(B, dtype=torch.int64, device=A_std.device)

    if verbose:
        print(
            f"[grad_orkm_cuda_batched_independent_A] B={B}, n={n}, d={d}, max_epochs={max_iters}, "
            f"stop_err={stop_err}, per-trial independent row draws, p_{{b,l}} ∝ row energy beta_{{b,l}}, "
            f"batched vectorized updates"
        )

    batch_idx = torch.arange(B, device=A_std.device, dtype=torch.long)
    d_pm: Tensor | None = None
    for ep in range(max_iters):
        if want_stop and bool(done.all().item()):
            break
        if presampled_rows_batched is None:
            sampled_rows = torch.multinomial(row_probs_bn, num_samples=n, replacement=True)
        else:
            sampled_rows = torch.as_tensor(
                presampled_rows_batched[ep], device=A_std.device, dtype=torch.long
            ).reshape(B, n)
        if return_info:
            fp1, fp2 = _epoch_row_index_fingerprints_1d(sampled_rows.reshape(-1))
            epoch_row_index_sum.append(fp1)
            epoch_row_index_sq_sum.append(fp2)
        epoch_skips = 0
        for t in range(n):
            active = ~done if want_stop else torch.ones(B, dtype=torch.bool, device=A_std.device)
            if want_stop and not bool(active.any().item()):
                break
            row_idx = sampled_rows[:, t]
            a_rows = A_std[batch_idx, row_idx, :, :]
            y_l = y_std[batch_idx, row_idx]
            beta_l = beta_bn[batch_idx, row_idx]
            x_new, n_sk = orkm_single_row_update_fast_beta_batched_independent(
                x_est,
                a_rows,
                y_l,
                beta_l,
                omega=omega,
            )
            if want_stop:
                m = active.unsqueeze(-1).unsqueeze(-1)
                x_est = torch.where(m, x_new, x_est)
            else:
                x_est = x_new
            epoch_skips += n_sk
        total_row_updates += n * B
        skip_count_total += epoch_skips
        epoch_skip_counts.append(epoch_skips)
        epoch_row_update_counts.append(n)
        epoch_draw_counts.append(n)
        epoch_effective_update_counts.append(n * B - epoch_skips)

        if want_stop and x_true_std is not None:
            d_pm = sign_aligned_distance_batched(x_true_std, x_est)
            thr = torch.as_tensor(stop_err, dtype=torch.float64, device=A_std.device)
            newly = (~done) & (d_pm <= thr)
            if bool(newly.any().item()):
                conv_epoch = torch.where(newly, torch.full_like(conv_epoch, ep + 1), conv_epoch)
                done = done | newly
            if bool(done.all().item()):
                if verbose:
                    print(f"[grad_orkm_cuda_batched_independent_A] all converged at epoch={ep + 1}")
                break

        if verbose and ((ep + 1) % progress_every == 0 or (ep + 1) == max_iters or ep == 0):
            msg = f"[grad_orkm_cuda_batched_independent_A] epoch={ep + 1}/{max_iters}, epoch_element_skips={epoch_skips}"
            if want_stop and x_true_std is not None and d_pm is not None:
                dm = float(d_pm.max().item())
                msg += f", max_dist_sign={dm:.6e}, done={int(done.sum().item())}/{B}"
            print(msg)

    if want_stop:
        not_done = ~done
        if bool(not_done.any().item()):
            conv_epoch = torch.where(not_done, torch.full_like(conv_epoch, max_iters), conv_epoch)

    if not return_info:
        return x_est

    skip_ratio = 0.0 if total_row_updates == 0 else skip_count_total / total_row_updates
    # epoch_row_update_counts: legacy-compatible alias of epoch_draw_counts (n draws/epoch).
    info: dict[str, object] = {
        "skip_count_total": int(skip_count_total),
        "total_row_updates": int(total_row_updates),
        "skip_ratio": float(skip_ratio),
        "epoch_skip_counts": epoch_skip_counts,
        "epoch_row_update_counts": epoch_row_update_counts,
        "epoch_draw_counts": epoch_draw_counts,
        "epoch_effective_update_counts": epoch_effective_update_counts,
        "per_trial_epochs": conv_epoch.detach().cpu().tolist() if want_stop else [max_iters] * B,
        "epoch_row_index_sum": epoch_row_index_sum,
        "epoch_row_index_sq_sum": epoch_row_index_sq_sum,
    }
    return x_est, info
