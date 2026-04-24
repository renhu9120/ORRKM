from __future__ import annotations

import torch
from torch import Tensor

from algorithms.constants import (
    DEFAULT_BETA_EPS,
    DEFAULT_ORRKM_CONF_BETA,
    DEFAULT_ORRKM_ETA_CONF,
    DEFAULT_ORRKM_OMEGA0,
    DEFAULT_ORRKM_S_MAX,
    DEFAULT_ORRKM_WEIGHT_EPS_CONF,
    DEFAULT_PHASE_EPS,
)
from algorithms.gradients.grad_orkm import (
    _epoch_row_index_fingerprints_1d,
    _orkm_row_sampling_probs,
    _orkm_row_sampling_probs_batched,
    _row_inner_batched_for_fixed_row,
    _validate_presampled_rows_2d,
    _validate_presampled_rows_batched,
)
from core.octonion_base import ensure_octonion_tensor
from core.octonion_inner import intensity_measurements_explicit, row_energy_batch, row_inner_fast
from core.octonion_inner import row_energy_explicit
from core.octonion_ops import raw_distance, estimate_global_right_phase, apply_global_right_phase
from core.octonion_ops import oct_abs, oct_abs_sq, oct_conj, oct_mul, oct_phase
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


def orrkm_single_row_update_fast(
        x: Tensor,
        a_row: Tensor,
        y_l: float | Tensor,
        *,
        omega0: float | Tensor = DEFAULT_ORRKM_OMEGA0,
        eta_conf: float | Tensor = DEFAULT_ORRKM_ETA_CONF,
        conf_beta: float | Tensor = DEFAULT_ORRKM_CONF_BETA,
        weight_eps_conf: float | Tensor = DEFAULT_ORRKM_WEIGHT_EPS_CONF,
        s_max: float | Tensor = DEFAULT_ORRKM_S_MAX,
        phase_eps: float = DEFAULT_PHASE_EPS,
        beta_eps: float = DEFAULT_BETA_EPS,
        return_info: bool = False,
) -> Tensor | tuple[Tensor, dict[str, float | int | bool | str]]:
    """
    One ORRKM row update: same direction ``a_row * r`` as ORKM, step scale ``s_eff / beta_l`` with
        s_raw = omega0 * (1 + eta_conf * w_conf),
        w_conf = |u| / (|u| + conf_beta * b + weight_eps_conf),
        s_eff = min(s_raw, s_max).
    Skips when phase is invalid or ``beta_l <= beta_eps`` (no ``w_conf`` computed on skips).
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

    omega0_t = _to_scalar_float64(omega0, device=x_std.device, name="omega0")
    if not bool((omega0_t > 0).item()):
        raise ValueError("omega0 must be a positive scalar")
    eta_conf_t = _to_scalar_float64(eta_conf, device=x_std.device, name="eta_conf")
    if bool((eta_conf_t < 0).item()):
        raise ValueError("eta_conf must be non-negative")
    conf_beta_t = _to_scalar_float64(conf_beta, device=x_std.device, name="conf_beta")
    if bool((conf_beta_t < 0).item()):
        raise ValueError("conf_beta must be non-negative")
    weight_eps_conf_t = _to_scalar_float64(
        weight_eps_conf, device=x_std.device, name="weight_eps_conf"
    )
    if bool((weight_eps_conf_t < 0).item()):
        raise ValueError("weight_eps_conf must be non-negative")
    s_max_t = _to_scalar_float64(s_max, device=x_std.device, name="s_max")
    if not bool((s_max_t > 0).item()):
        raise ValueError("s_max must be a positive scalar")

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
                "abs_u_value": float("nan"),
                "b_value": float("nan"),
                "weight_conf_value": float("nan"),
                "step_scale_raw": float("nan"),
                "step_scale_eff": float("nan"),
                "cap_hit": False,
            }
            return x_out, info
        return x_out

    beta_l = row_energy_explicit(a_row_std)
    if bool(beta_l <= beta_eps):
        x_out = x_std.clone()
        if return_info:
            info = {
                "skipped": True,
                "skip_reason": "beta_too_small",
                "phase_valid": True,
                "beta_value": float(beta_l.item()),
                "abs_u_value": float("nan"),
                "b_value": float("nan"),
                "weight_conf_value": float("nan"),
                "step_scale_raw": float("nan"),
                "step_scale_eff": float("nan"),
                "cap_hit": False,
            }
            return x_out, info
        return x_out

    abs_u = oct_abs(s)
    denom = abs_u + conf_beta_t * b_l + weight_eps_conf_t
    w_conf = abs_u / denom
    s_raw = omega0_t * (1.0 + eta_conf_t * w_conf)
    s_eff = torch.minimum(s_raw, s_max_t)
    cap_hit = bool((s_raw > s_max_t).item())

    s_target = b_l * phase_s
    r = s_target - s
    step_scale = s_eff / beta_l
    delta = oct_mul(a_row_std, r)
    x_new = x_std + step_scale * delta

    if return_info:
        info = {
            "skipped": False,
            "skip_reason": "none",
            "phase_valid": True,
            "beta_value": float(beta_l.item()),
            "abs_u_value": float(abs_u.item()),
            "b_value": float(b_l.item()),
            "weight_conf_value": float(w_conf.item()),
            "step_scale_raw": float(s_raw.item()),
            "step_scale_eff": float(s_eff.item()),
            "cap_hit": cap_hit,
        }
        return x_new, info
    return x_new


def grad_orrkm(
        A: Tensor,
        y: Tensor,
        x0: Tensor,
        max_iters: int,
        *,
        omega0: float | Tensor = DEFAULT_ORRKM_OMEGA0,
        eta_conf: float | Tensor = DEFAULT_ORRKM_ETA_CONF,
        conf_beta: float | Tensor = DEFAULT_ORRKM_CONF_BETA,
        weight_eps_conf: float | Tensor = DEFAULT_ORRKM_WEIGHT_EPS_CONF,
        s_max: float | Tensor = DEFAULT_ORRKM_S_MAX,
        presampled_rows: Tensor | None = None,
        x_true_proc: Tensor | None = None,
        record_meas_rel: bool = False,
        stop_err: float = 0.0,
        verbose: bool = False,
        progress_every: int = 1,
        return_info: bool = False,
) -> Tensor | tuple[Tensor, dict[str, object]]:
    """
    ORRKM serial loop: same row law ``p_l ∝ beta_l`` and ORKM geometry; per-row step uses
    confidence gate ``w_conf`` and cap ``s_max`` (see ``orrkm_single_row_update_fast``).

    Optional ``presampled_rows`` of shape ``(max_iters, n)`` fixes the row orbit (pair with
    ``grad_orkm(..., presampled_rows=...)`` for controlled comparisons).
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
    epoch_mean_weight_conf: list[float] = []
    epoch_min_weight_conf: list[float] = []
    epoch_max_weight_conf: list[float] = []
    epoch_mean_step_scale: list[float] = []
    epoch_max_step_scale: list[float] = []
    epoch_cap_hit_ratio: list[float] = []
    epoch_mean_abs_u: list[float] = []
    epoch_mean_b: list[float] = []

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
        print(
            f"[grad_orrkm] start: n={n}, max_epochs={max_iters}, row_sampling=p_l ∝ beta_l (with replacement), "
            f"omega0={float(torch.as_tensor(omega0).double().item()):.6g}, "
            f"eta_conf={float(torch.as_tensor(eta_conf).double().item()):.6g}, "
            f"conf_beta={float(torch.as_tensor(conf_beta).double().item()):.6g}"
        )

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
        sum_w = 0.0
        min_w = float("inf")
        max_w = float("-inf")
        sum_s = 0.0
        max_s = float("-inf")
        cap_hits = 0
        sum_abs_u = 0.0
        sum_b = 0.0
        n_eff = 0

        for l in sampled_rows.tolist():
            x_est, row_info = orrkm_single_row_update_fast(
                x_est,
                A_std[l],
                y_std[l],
                omega0=omega0,
                eta_conf=eta_conf,
                conf_beta=conf_beta,
                weight_eps_conf=weight_eps_conf,
                s_max=s_max,
                return_info=True,
            )
            if bool(row_info["skipped"]):
                epoch_skips += 1
            else:
                wv = float(row_info["weight_conf_value"])
                sv = float(row_info["step_scale_eff"])
                sum_w += wv
                min_w = min(min_w, wv)
                max_w = max(max_w, wv)
                sum_s += sv
                max_s = max(max_s, sv)
                if bool(row_info["cap_hit"]):
                    cap_hits += 1
                sum_abs_u += float(row_info["abs_u_value"])
                sum_b += float(row_info["b_value"])
                n_eff += 1

        total_row_updates += n
        skip_count_total += epoch_skips
        epoch_skip_counts.append(epoch_skips)
        epoch_row_update_counts.append(n)
        epoch_draw_counts.append(n)
        epoch_effective_update_counts.append(n - epoch_skips)

        if n_eff > 0:
            epoch_mean_weight_conf.append(sum_w / n_eff)
            epoch_min_weight_conf.append(min_w)
            epoch_max_weight_conf.append(max_w)
            epoch_mean_step_scale.append(sum_s / n_eff)
            epoch_max_step_scale.append(max_s)
            epoch_cap_hit_ratio.append(cap_hits / n_eff)
            epoch_mean_abs_u.append(sum_abs_u / n_eff)
            epoch_mean_b.append(sum_b / n_eff)
        else:
            nan_f = float("nan")
            epoch_mean_weight_conf.append(nan_f)
            epoch_min_weight_conf.append(nan_f)
            epoch_max_weight_conf.append(nan_f)
            epoch_mean_step_scale.append(nan_f)
            epoch_max_step_scale.append(nan_f)
            epoch_cap_hit_ratio.append(nan_f)
            epoch_mean_abs_u.append(nan_f)
            epoch_mean_b.append(nan_f)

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
                        f"[grad_orrkm] epoch={ep + 1}/{max_iters}, skip={epoch_skips}/{n}, "
                        f"dist_sign={d_pm:.6e}, log(dist_sign)={log_pm_stop:.6e}, early_stop=True"
                    )
                break
        if verbose and ((ep + 1) % progress_every == 0 or (ep + 1) == max_iters or ep == 0):
            msg = f"[grad_orrkm] epoch={ep + 1}/{max_iters}"
            mw = epoch_mean_weight_conf[-1]
            if mw == mw:
                msg += (
                    f", mean_w_conf={mw:.6e}, min_w_conf={epoch_min_weight_conf[-1]:.6e}, "
                    f"max_w_conf={epoch_max_weight_conf[-1]:.6e}"
                )
                msg += (
                    f", mean_step={epoch_mean_step_scale[-1]:.6e}, max_step={epoch_max_step_scale[-1]:.6e}, "
                    f"cap_hit_ratio={epoch_cap_hit_ratio[-1]:.6e}"
                )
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
        "epoch_mean_weight_conf": epoch_mean_weight_conf,
        "epoch_min_weight_conf": epoch_min_weight_conf,
        "epoch_max_weight_conf": epoch_max_weight_conf,
        "epoch_mean_step_scale": epoch_mean_step_scale,
        "epoch_max_step_scale": epoch_max_step_scale,
        "epoch_cap_hit_ratio": epoch_cap_hit_ratio,
        "epoch_mean_abs_u": epoch_mean_abs_u,
        "epoch_mean_b": epoch_mean_b,
    }
    if verbose:
        print(
            f"[grad_orrkm] done: executed_epochs={len(epoch_row_update_counts)}, "
            f"total_skip_ratio={skip_ratio:.2%}"
        )
    return x_est, info


def orrkm_single_row_update_fast_beta_batched(
        x_batch: Tensor,
        a_row: Tensor,
        y_l: Tensor,
        beta_l: float | Tensor,
        *,
        omega0: float | Tensor = DEFAULT_ORRKM_OMEGA0,
        eta_conf: float | Tensor = DEFAULT_ORRKM_ETA_CONF,
        conf_beta: float | Tensor = DEFAULT_ORRKM_CONF_BETA,
        weight_eps_conf: float | Tensor = DEFAULT_ORRKM_WEIGHT_EPS_CONF,
        s_max: float | Tensor = DEFAULT_ORRKM_S_MAX,
        phase_eps: float = DEFAULT_PHASE_EPS,
        beta_eps: float = DEFAULT_BETA_EPS,
) -> tuple[Tensor, int]:
    """
    One ORRKM row update for ``x_batch`` (B, d, 8) with a **shared** measurement row ``a_row`` (d, 8).

    ``y_l`` has shape (B,) (per-trial intensity at this row). ``beta_l`` is the scalar row energy
    of ``a_row`` (same convention as ``orkm_single_row_update_fast_beta_batched``).
    """
    xb = ensure_octonion_tensor(x_batch, name="x_batch")
    ar = ensure_octonion_tensor(a_row, name="a_row")
    if xb.ndim != 3 or ar.ndim != 2:
        raise ValueError(
            f"expected x_batch (B,d,8) and a_row (d,8), got {tuple(xb.shape)}, {tuple(ar.shape)}"
        )
    if xb.shape[1:] != ar.shape:
        raise ValueError(f"shape mismatch x_batch{tuple(xb.shape)} vs a_row{tuple(ar.shape)}")
    B = int(xb.shape[0])
    yv = torch.as_tensor(y_l, dtype=torch.float64, device=xb.device).reshape(B)
    beta_tensor = torch.as_tensor(beta_l, dtype=torch.float64, device=xb.device).reshape(())

    omega0_t = _to_scalar_float64(omega0, device=xb.device, name="omega0")
    if not bool((omega0_t > 0).item()):
        raise ValueError("omega0 must be a positive scalar")
    eta_conf_t = _to_scalar_float64(eta_conf, device=xb.device, name="eta_conf")
    if bool((eta_conf_t < 0).item()):
        raise ValueError("eta_conf must be non-negative")
    conf_beta_t = _to_scalar_float64(conf_beta, device=xb.device, name="conf_beta")
    if bool((conf_beta_t < 0).item()):
        raise ValueError("conf_beta must be non-negative")
    weight_eps_conf_t = _to_scalar_float64(
        weight_eps_conf, device=xb.device, name="weight_eps_conf"
    )
    if bool((weight_eps_conf_t < 0).item()):
        raise ValueError("weight_eps_conf must be non-negative")
    s_max_t = _to_scalar_float64(s_max, device=xb.device, name="s_max")
    if not bool((s_max_t > 0).item()):
        raise ValueError("s_max must be a positive scalar")

    b_l = torch.sqrt(torch.clamp(yv, min=0.0))
    s = _row_inner_batched_for_fixed_row(xb, ar)
    phase_s, valid = oct_phase(s, eps=phase_eps)
    skipped = ~valid | (beta_tensor <= beta_eps)
    n_skipped = int(skipped.sum().item())
    if n_skipped == B:
        return xb.clone(), n_skipped

    s_abs = oct_abs(s)
    denom = s_abs + conf_beta_t * b_l + weight_eps_conf_t
    w_conf = s_abs / denom
    s_raw = omega0_t * (1.0 + eta_conf_t * w_conf)
    s_eff = torch.minimum(s_raw, s_max_t)
    s_target = b_l.unsqueeze(-1) * phase_s
    r = s_target - s
    step_scale = (s_eff / beta_tensor).view(B, 1, 1)
    delta = oct_mul(ar.unsqueeze(0), r.unsqueeze(1))
    upd = step_scale * delta
    x_new = torch.where(skipped.unsqueeze(-1).unsqueeze(-1), xb, xb + upd)
    return x_new, n_skipped


def orrkm_single_row_update_fast_beta_batched_independent(
        x_batch: Tensor,
        a_rows: Tensor,
        y_l: Tensor,
        beta_row: Tensor,
        *,
        omega0: float | Tensor = DEFAULT_ORRKM_OMEGA0,
        eta_conf: float | Tensor = DEFAULT_ORRKM_ETA_CONF,
        conf_beta: float | Tensor = DEFAULT_ORRKM_CONF_BETA,
        weight_eps_conf: float | Tensor = DEFAULT_ORRKM_WEIGHT_EPS_CONF,
        s_max: float | Tensor = DEFAULT_ORRKM_S_MAX,
        phase_eps: float = DEFAULT_PHASE_EPS,
        beta_eps: float = DEFAULT_BETA_EPS,
) -> tuple[Tensor, int]:
    """
    ORRKM row update for batch ``(B, d, 8)`` with independent rows ``a_rows`` ``(B, d, 8)``.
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

    omega0_t = _to_scalar_float64(omega0, device=xb.device, name="omega0")
    if not bool((omega0_t > 0).item()):
        raise ValueError("omega0 must be a positive scalar")
    eta_conf_t = _to_scalar_float64(eta_conf, device=xb.device, name="eta_conf")
    if bool((eta_conf_t < 0).item()):
        raise ValueError("eta_conf must be non-negative")
    conf_beta_t = _to_scalar_float64(conf_beta, device=xb.device, name="conf_beta")
    if bool((conf_beta_t < 0).item()):
        raise ValueError("conf_beta must be non-negative")
    weight_eps_conf_t = _to_scalar_float64(
        weight_eps_conf, device=xb.device, name="weight_eps_conf"
    )
    if bool((weight_eps_conf_t < 0).item()):
        raise ValueError("weight_eps_conf must be non-negative")
    s_max_t = _to_scalar_float64(s_max, device=xb.device, name="s_max")
    if not bool((s_max_t > 0).item()):
        raise ValueError("s_max must be a positive scalar")

    b_l = torch.sqrt(torch.clamp(yv, min=0.0))
    terms = oct_mul(oct_conj(ar), xb)
    s = terms.sum(dim=1)
    phase_s, valid = oct_phase(s, eps=phase_eps)
    skipped = ~valid | (beta_b <= beta_eps)
    n_skipped = int(skipped.sum().item())
    if n_skipped == B:
        return xb.clone(), n_skipped, float("nan"), float("nan"), float("nan")

    s_abs = oct_abs(s)
    denom = s_abs + conf_beta_t * b_l + weight_eps_conf_t
    w_conf = s_abs / denom
    s_raw = omega0_t * (1.0 + eta_conf_t * w_conf)
    s_eff = torch.minimum(s_raw, s_max_t)

    s_target = b_l.unsqueeze(-1) * phase_s
    r = s_target - s
    step_scale = (s_eff / beta_b).view(B, 1, 1)
    delta = oct_mul(ar, r.unsqueeze(1))
    upd = step_scale * delta
    x_new = torch.where(skipped.unsqueeze(-1).unsqueeze(-1), xb, xb + upd)

    active = ~skipped
    n_act = int(active.sum().item())
    if n_act == 0:
        return x_new, n_skipped, float("nan"), float("nan"), float("nan")
    mw = float(w_conf[active].mean().item())
    ms = float(s_eff[active].mean().item())
    capf = float(((s_raw > s_max_t) & active).sum().item() / float(n_act))
    return x_new, n_skipped, mw, ms, capf


def grad_orrkm_batched_independent_A(
        A: Tensor,
        y: Tensor,
        x0: Tensor,
        max_iters: int,
        *,
        omega0: float | Tensor = DEFAULT_ORRKM_OMEGA0,
        eta_conf: float | Tensor = DEFAULT_ORRKM_ETA_CONF,
        conf_beta: float | Tensor = DEFAULT_ORRKM_CONF_BETA,
        weight_eps_conf: float | Tensor = DEFAULT_ORRKM_WEIGHT_EPS_CONF,
        s_max: float | Tensor = DEFAULT_ORRKM_S_MAX,
        presampled_rows_batched: Tensor | None = None,
        x_true: Tensor | None = None,
        stop_err: float = 0.0,
        verbose: bool = False,
        progress_every: int = 1,
        return_info: bool = False,
) -> Tensor | tuple[Tensor, dict[str, object]]:
    """
    Batched ORRKM with independent ``A[b]``: ``A`` is ``(B, n, d, 8)``.

    Same contract as ``grad_orkm_cuda_batched_independent_A`` / ``grad_owrkm_batched_independent_A``.
    Optional ``presampled_rows_batched`` of shape ``(max_iters, B, n)`` fixes draws per epoch.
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
    epoch_mean_weight_conf: list[float] = []
    epoch_mean_step_scale: list[float] = []
    epoch_cap_hit_ratio: list[float] = []

    done = torch.zeros(B, dtype=torch.bool, device=A_std.device)
    conv_epoch = torch.zeros(B, dtype=torch.int64, device=A_std.device)

    if verbose:
        print(
            f"[grad_orrkm_batched_independent_A] B={B}, n={n}, d={d}, max_epochs={max_iters}, "
            f"stop_err={stop_err}, per-trial row draws, p_{{b,l}} ∝ beta_{{b,l}}, "
            f"omega0={float(torch.as_tensor(omega0).double().item()):.6g}, "
            f"eta_conf={float(torch.as_tensor(eta_conf).double().item()):.6g}"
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
        sum_w_ep = 0.0
        sum_s_ep = 0.0
        sum_cap_ep = 0.0
        n_diag_steps = 0
        for t in range(n):
            active = ~done if want_stop else torch.ones(B, dtype=torch.bool, device=A_std.device)
            if want_stop and not bool(active.any().item()):
                break
            row_idx = sampled_rows[:, t]
            a_rows = A_std[batch_idx, row_idx, :, :]
            y_l = y_std[batch_idx, row_idx]
            beta_l = beta_bn[batch_idx, row_idx]
            x_new, n_sk, mw, ms, capf = orrkm_single_row_update_fast_beta_batched_independent(
                x_est,
                a_rows,
                y_l,
                beta_l,
                omega0=omega0,
                eta_conf=eta_conf,
                conf_beta=conf_beta,
                weight_eps_conf=weight_eps_conf,
                s_max=s_max,
            )
            if want_stop:
                m = active.unsqueeze(-1).unsqueeze(-1)
                x_est = torch.where(m, x_new, x_est)
            else:
                x_est = x_new
            epoch_skips += n_sk
            if return_info and mw == mw:
                sum_w_ep += mw
                sum_s_ep += ms
                sum_cap_ep += capf
                n_diag_steps += 1
        if return_info:
            if n_diag_steps > 0:
                epoch_mean_weight_conf.append(sum_w_ep / n_diag_steps)
                epoch_mean_step_scale.append(sum_s_ep / n_diag_steps)
                epoch_cap_hit_ratio.append(sum_cap_ep / n_diag_steps)
            else:
                nan_f = float("nan")
                epoch_mean_weight_conf.append(nan_f)
                epoch_mean_step_scale.append(nan_f)
                epoch_cap_hit_ratio.append(nan_f)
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
                    print(f"[grad_orrkm_batched_independent_A] all converged at epoch={ep + 1}")
                break

        if verbose and ((ep + 1) % progress_every == 0 or (ep + 1) == max_iters or ep == 0):
            msg = f"[grad_orrkm_batched_independent_A] epoch={ep + 1}/{max_iters}, epoch_element_skips={epoch_skips}"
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
        "epoch_mean_weight_conf": epoch_mean_weight_conf,
        "epoch_mean_step_scale": epoch_mean_step_scale,
        "epoch_cap_hit_ratio": epoch_cap_hit_ratio,
    }
    return x_est, info


def grad_orrkm_cuda_batched(
        A: Tensor,
        y: Tensor,
        x0: Tensor,
        max_iters: int,
        *,
        omega0: float | Tensor = DEFAULT_ORRKM_OMEGA0,
        eta_conf: float | Tensor = DEFAULT_ORRKM_ETA_CONF,
        conf_beta: float | Tensor = DEFAULT_ORRKM_CONF_BETA,
        weight_eps_conf: float | Tensor = DEFAULT_ORRKM_WEIGHT_EPS_CONF,
        s_max: float | Tensor = DEFAULT_ORRKM_S_MAX,
        beta: Tensor | None = None,
        x_true_proc: Tensor | None = None,
        record_meas_rel: bool = False,
        stop_err: float = 0.0,
        verbose: bool = False,
        progress_every: int = 1,
        return_info: bool = False,
) -> Tensor | tuple[Tensor, dict[str, object]]:
    """
    Batched ORRKM: ``x0`` / ``y`` have leading batch dim ``B``; all trials share the same ``A``.

    Each epoch draws ``n`` row indices i.i.d. from p_l ∝ beta_l with replacement; the **same**
    index sequence is applied to every batch element (synchronized draws), matching
    ``grad_orkm_cuda_batched`` / ``grad_owrkm_cuda_batched`` real-image semantics.

    Production-only driver: ``x_true_proc``, ``record_meas_rel``, and ``stop_err`` must be
    disabled (same contract as ``grad_owrkm_cuda_batched``).
    """
    if x_true_proc is not None or record_meas_rel or stop_err > 0.0:
        raise NotImplementedError(
            "grad_orrkm_cuda_batched only supports production mode: "
            "x_true_proc=None, record_meas_rel=False, stop_err=0"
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
            f"[grad_orrkm_cuda_batched] B={B}, n={n}, d={d}, max_epochs={max_iters}, "
            f"shared row draws per epoch, p_l ∝ beta_l, "
            f"omega0={float(torch.as_tensor(omega0).double().item()):.6g}, "
            f"eta_conf={float(torch.as_tensor(eta_conf).double().item()):.6g}"
        )

    for ep in range(max_iters):
        sampled_rows = torch.multinomial(row_probs, num_samples=n, replacement=True)
        epoch_skips = 0
        for l in sampled_rows.tolist():
            x_est, n_sk = orrkm_single_row_update_fast_beta_batched(
                x_est,
                A_std[l],
                y_std[:, l],
                beta_vec[l],
                omega0=omega0,
                eta_conf=eta_conf,
                conf_beta=conf_beta,
                weight_eps_conf=weight_eps_conf,
                s_max=s_max,
            )
            epoch_skips += n_sk
        total_row_updates += n * B
        skip_count_total += epoch_skips
        epoch_skip_counts.append(epoch_skips)
        epoch_row_update_counts.append(n)
        epoch_draw_counts.append(n)
        epoch_effective_update_counts.append(n * B - epoch_skips)

        if verbose and ((ep + 1) % progress_every == 0 or (ep + 1) == max_iters or ep == 0):
            print(
                f"[grad_orrkm_cuda_batched] epoch={ep + 1}/{max_iters}, "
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
    }
    return x_est, info


def grad_orrkm_cuda_batched_checkpointed(
        A: Tensor,
        y: Tensor,
        x0: Tensor,
        max_iters: int,
        *,
        omega0: float | Tensor = DEFAULT_ORRKM_OMEGA0,
        eta_conf: float | Tensor = DEFAULT_ORRKM_ETA_CONF,
        conf_beta: float | Tensor = DEFAULT_ORRKM_CONF_BETA,
        weight_eps_conf: float | Tensor = DEFAULT_ORRKM_WEIGHT_EPS_CONF,
        s_max: float | Tensor = DEFAULT_ORRKM_S_MAX,
        beta: Tensor | None = None,
        verbose: bool = False,
        progress_every: int = 1,
        return_info: bool = False,
        checkpoint_epochs: list[int] | None = None,
) -> Tensor | tuple[Tensor, dict[str, object]]:
    if checkpoint_epochs is None or len(checkpoint_epochs) == 0:
        raise ValueError("checkpoint_epochs must be a non-empty list of positive ints")
    ck_sorted = sorted({int(t) for t in checkpoint_epochs if int(t) > 0})
    if not ck_sorted:
        raise ValueError("checkpoint_epochs must contain at least one positive int")
    if ck_sorted[-1] > int(max_iters):
        raise ValueError(f"checkpoint_epochs must be within [1, max_iters={max_iters}], got {ck_sorted}")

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

    if beta is None:
        beta_vec = row_energy_batch(A_std).reshape(-1)
    else:
        beta_vec = torch.as_tensor(beta, dtype=torch.float64, device=A_std.device).reshape(-1)
        if beta_vec.shape[0] != n:
            raise ValueError(f"beta must have shape ({n},), got {tuple(beta_vec.shape)}")
    row_probs = _orkm_row_sampling_probs(beta_vec)

    checkpoints: dict[int, Tensor] = {}
    x_run = xb.clone()
    skip_count_total = 0
    total_row_updates = 0
    epoch_skip_counts: list[int] = []
    for ep in range(int(max_iters)):
        sampled_rows = torch.multinomial(row_probs, num_samples=n, replacement=True)
        epoch_skips = 0
        for l in sampled_rows.tolist():
            x_run, n_sk = orrkm_single_row_update_fast_beta_batched(
                x_run,
                A_std[l],
                y_std[:, l],
                beta_vec[l],
                omega0=omega0,
                eta_conf=eta_conf,
                conf_beta=conf_beta,
                weight_eps_conf=weight_eps_conf,
                s_max=s_max,
            )
            epoch_skips += n_sk
        total_row_updates += n * B
        skip_count_total += epoch_skips
        epoch_skip_counts.append(epoch_skips)
        t = ep + 1
        if t in ck_sorted:
            checkpoints[t] = x_run.detach().clone()
        if verbose and (t % progress_every == 0 or t == 1 or t == int(max_iters)):
            print(f"[grad_orrkm_cuda_batched_checkpointed] epoch={t}/{max_iters}, epoch_element_skips={epoch_skips}")

    if not return_info:
        return x_run
    skip_ratio = 0.0 if total_row_updates == 0 else skip_count_total / total_row_updates
    info: dict[str, object] = {
        "skip_count_total": int(skip_count_total),
        "total_row_updates": int(total_row_updates),
        "skip_ratio": float(skip_ratio),
        "epoch_skip_counts": epoch_skip_counts,
        "checkpoints": checkpoints,
    }
    return x_run, info
