from __future__ import annotations

import csv
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from algorithms.constants import (
    DEFAULT_ORRKM_CONF_BETA,
    DEFAULT_ORRKM_ETA_CONF,
    DEFAULT_ORRKM_OMEGA0,
    DEFAULT_ORRKM_S_MAX,
    DEFAULT_ORRKM_WEIGHT_EPS_CONF,
)
from algorithms.constants import DEFAULT_POWER_ITERS
from algorithms.gradients.grad_orrkm import (
    grad_orrkm,
    grad_orrkm_batched_independent_A,
    grad_orrkm_cuda_batched,
    grad_orrkm_cuda_batched_checkpointed,
)
from algorithms.initializations.init_osi import init_osi
from algorithms.initializations.init_osi import init_osi_cuda_batched, init_osi_cuda_batched_A
from core.octonion_inner import intensity_measurements_explicit
from core.octonion_ops import normalize_oct_signal
from core.octonion_sign import sign_aligned_distance
from utils.utils_plt import plot_conv_curvs

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def alg_orrkm(
        A: Tensor,
        y: Tensor,
        T: int,
        *,
        seed: Optional[int] = None,
        passes: int = 50,
        power_iters: int = 5,
        omega0: float | Tensor = DEFAULT_ORRKM_OMEGA0,
        eta_conf: float | Tensor = DEFAULT_ORRKM_ETA_CONF,
        conf_beta: float | Tensor = DEFAULT_ORRKM_CONF_BETA,
        weight_eps_conf: float | Tensor = DEFAULT_ORRKM_WEIGHT_EPS_CONF,
        s_max: float | Tensor = DEFAULT_ORRKM_S_MAX,
        presampled_rows: Optional[Tensor] = None,
        record_meas_rel: bool = False,
        x_true_proc: Optional[Tensor] = None,
        stop_err: float = 0.0,
        verbose: bool = False,
        progress_every: int = 1,
) -> Tuple[Tensor, Dict[str, Any]]:
    """
    ORRKM driver (serial): OSI init + ``grad_orrkm`` with optional fixed row orbit ``presampled_rows``.
    """
    if seed is not None:
        torch.manual_seed(seed)
        if A.is_cuda:
            torch.cuda.manual_seed_all(seed)
    if T < 0:
        raise ValueError(f"T must be non-negative, got {T}")
    max_iters = int(T)

    x0 = init_osi(
        A,
        y,
        power_iters=power_iters,
        verbose=verbose,
        progress_every=progress_every,
    )

    x_est, info = grad_orrkm(
        A=A,
        y=y,
        x0=x0,
        max_iters=max_iters,
        omega0=omega0,
        eta_conf=eta_conf,
        conf_beta=conf_beta,
        weight_eps_conf=weight_eps_conf,
        s_max=s_max,
        presampled_rows=presampled_rows,
        record_meas_rel=record_meas_rel,
        x_true_proc=x_true_proc,
        stop_err=stop_err,
        verbose=verbose,
        progress_every=progress_every,
        return_info=True,
    )
    info["z0_proc"] = x0
    return x_est, info


@torch.no_grad()
def alg_orrkm_batched_independent_A(
        A: Tensor,
        y: Tensor,
        T: int,
        *,
        seed: Optional[int] = None,
        power_iters: int = 5,
        omega0: float | Tensor = DEFAULT_ORRKM_OMEGA0,
        eta_conf: float | Tensor = DEFAULT_ORRKM_ETA_CONF,
        conf_beta: float | Tensor = DEFAULT_ORRKM_CONF_BETA,
        weight_eps_conf: float | Tensor = DEFAULT_ORRKM_WEIGHT_EPS_CONF,
        s_max: float | Tensor = DEFAULT_ORRKM_S_MAX,
        presampled_rows_batched: Optional[Tensor] = None,
        x_true: Optional[Tensor] = None,
        stop_err: float = 0.0,
        verbose: bool = False,
        progress_every: int = 1,
) -> Tuple[Tensor, Dict[str, Any]]:
    """
    Batched ORRKM with independent ``A[b]`` (same layout as ``alg_owrkm_batched_independent_A``).
    """
    if seed is not None:
        torch.manual_seed(seed)
        if A.is_cuda:
            torch.cuda.manual_seed_all(seed)
    if T < 0:
        raise ValueError(f"T must be non-negative, got {T}")
    max_iters = int(T)
    if stop_err > 0.0 and x_true is None:
        raise ValueError("x_true is required when stop_err > 0")

    x0 = init_osi_cuda_batched_A(
        A,
        y,
        power_iters=power_iters,
        verbose=verbose,
        progress_every=progress_every,
    )
    x_est, info = grad_orrkm_batched_independent_A(
        A=A,
        y=y,
        x0=x0,
        max_iters=max_iters,
        omega0=omega0,
        eta_conf=eta_conf,
        conf_beta=conf_beta,
        weight_eps_conf=weight_eps_conf,
        s_max=s_max,
        presampled_rows_batched=presampled_rows_batched,
        x_true=x_true,
        stop_err=stop_err,
        verbose=verbose,
        progress_every=progress_every,
        return_info=True,
    )
    info["z0_proc"] = x0
    return x_est, info


@torch.no_grad()
def alg_orrkm_cuda_batched(
        A: Tensor,
        y: Tensor,
        T: int,
        *,
        seed: Optional[int] = None,
        power_iters: int = 5,
        omega0: float | Tensor = DEFAULT_ORRKM_OMEGA0,
        eta_conf: float | Tensor = DEFAULT_ORRKM_ETA_CONF,
        conf_beta: float | Tensor = DEFAULT_ORRKM_CONF_BETA,
        weight_eps_conf: float | Tensor = DEFAULT_ORRKM_WEIGHT_EPS_CONF,
        s_max: float | Tensor = DEFAULT_ORRKM_S_MAX,
        beta: Optional[Tensor] = None,
        verbose: bool = False,
        progress_every: int = 1,
) -> Tuple[Tensor, Dict[str, Any]]:
    """
    Real-image style batched ORRKM: ``y`` is (B, n), returns ``x_est`` (B, d, 8). Shared ``A``;
    each epoch uses the same sampled row sequence across the batch (see ``grad_orrkm_cuda_batched``).

    Symmetric entry point to ``alg_orkm_cuda_batched`` / ``alg_owrkm_cuda_batched`` aside from
    ORRKM hyperparameters (defaults from ``algorithms.constants``).
    """
    if seed is not None:
        torch.manual_seed(seed)
        if A.is_cuda:
            torch.cuda.manual_seed_all(seed)
    if T < 0:
        raise ValueError(f"T must be non-negative, got {T}")
    max_iters = int(T)

    x0 = init_osi_cuda_batched(
        A,
        y,
        power_iters=power_iters,
        beta=beta,
        verbose=verbose,
        progress_every=progress_every,
    )
    x_est, info = grad_orrkm_cuda_batched(
        A=A,
        y=y,
        x0=x0,
        max_iters=max_iters,
        omega0=omega0,
        eta_conf=eta_conf,
        conf_beta=conf_beta,
        weight_eps_conf=weight_eps_conf,
        s_max=s_max,
        beta=beta,
        verbose=verbose,
        progress_every=progress_every,
        return_info=True,
    )
    info["z0_proc"] = x0
    return x_est, info


@torch.no_grad()
def alg_orrkm_cuda_slice(
        A: Tensor,
        y: Tensor,
        T: int,
        *,
        seed: Optional[int] = None,
        power_iters: int = 5,
        omega0: float | Tensor = DEFAULT_ORRKM_OMEGA0,
        eta_conf: float | Tensor = DEFAULT_ORRKM_ETA_CONF,
        conf_beta: float | Tensor = DEFAULT_ORRKM_CONF_BETA,
        weight_eps_conf: float | Tensor = DEFAULT_ORRKM_WEIGHT_EPS_CONF,
        s_max: float | Tensor = DEFAULT_ORRKM_S_MAX,
        beta: Optional[Tensor] = None,
        verbose: bool = False,
        progress_every: int = 1,
        checkpoint_steps: Optional[list[int]] = None,
) -> Tuple[Tensor, Dict[str, Any]]:
    if seed is not None:
        torch.manual_seed(seed)
        if A.is_cuda:
            torch.cuda.manual_seed_all(seed)
    if T < 0:
        raise ValueError(f"T must be non-negative, got {T}")
    max_iters = int(T)
    if checkpoint_steps is None or len(checkpoint_steps) == 0:
        raise ValueError("checkpoint_steps must be a non-empty list of positive ints")
    ck_sorted = sorted({int(t) for t in checkpoint_steps if int(t) > 0})
    if not ck_sorted:
        raise ValueError("checkpoint_steps must contain at least one positive int")
    if ck_sorted[-1] > max_iters:
        raise ValueError(f"checkpoint_steps must be within [1, T=max_iters={max_iters}], got {ck_sorted}")

    x0 = init_osi_cuda_batched(
        A,
        y,
        power_iters=power_iters,
        beta=beta,
        verbose=verbose,
        progress_every=progress_every,
    )
    x_est, info = grad_orrkm_cuda_batched_checkpointed(
        A=A,
        y=y,
        x0=x0,
        max_iters=max_iters,
        omega0=omega0,
        eta_conf=eta_conf,
        conf_beta=conf_beta,
        weight_eps_conf=weight_eps_conf,
        s_max=s_max,
        beta=beta,
        verbose=verbose,
        progress_every=progress_every,
        return_info=True,
        checkpoint_epochs=ck_sorted,
    )
    info = dict(info)
    info["z0_proc"] = x0
    ck_map = info.get("checkpoints")
    if not isinstance(ck_map, dict):
        raise RuntimeError("checkpointed gradient did not return checkpoints dict")
    info["slice_checkpoints"] = {int(k): v for k, v in ck_map.items()}
    return x_est, info


@torch.no_grad()
def alg_orrkm_cuda_success_rate_batched(
        A: Tensor,
        y: Tensor,
        T: int,
        *,
        seed: Optional[int] = None,
        power_iters: int = 5,
        omega0: float | Tensor = DEFAULT_ORRKM_OMEGA0,
        eta_conf: float | Tensor = DEFAULT_ORRKM_ETA_CONF,
        conf_beta: float | Tensor = DEFAULT_ORRKM_CONF_BETA,
        weight_eps_conf: float | Tensor = DEFAULT_ORRKM_WEIGHT_EPS_CONF,
        s_max: float | Tensor = DEFAULT_ORRKM_S_MAX,
        presampled_rows_batched: Optional[Tensor] = None,
        x_true: Optional[Tensor] = None,
        stop_err: float = 0.0,
        verbose: bool = False,
        progress_every: int = 1,
) -> Tuple[Tensor, Dict[str, Any]]:
    """
    Success-rate entry point (``main_2_sr`` style): batched independent ``A``, same as
    ``alg_orrkm_batched_independent_A`` with explicit ORRKM hyperparameters.
    """
    return alg_orrkm_batched_independent_A(
        A,
        y,
        T,
        seed=seed,
        power_iters=power_iters,
        omega0=omega0,
        eta_conf=eta_conf,
        conf_beta=conf_beta,
        weight_eps_conf=weight_eps_conf,
        s_max=s_max,
        presampled_rows_batched=presampled_rows_batched,
        x_true=x_true,
        stop_err=stop_err,
        verbose=verbose,
        progress_every=progress_every,
    )


def run_orrkm_main() -> None:
    seed = 11
    d = 30
    n_over_d = 20
    n = n_over_d * d
    passes = 80

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dist_tol = 1e-5
    progress_every = 20

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    print(
        f"[run_orrkm] config: device={device}, seed={seed}, d={d}, n={n}, "
        f"epochs={passes}, dist_tol={dist_tol:.1e}"
    )

    A = torch.randn(n, d, 8, dtype=torch.float64, device=device)
    x_true = normalize_oct_signal(torch.randn(d, 8, dtype=torch.float64, device=device))
    y = intensity_measurements_explicit(A, x_true)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    zt, history = alg_orrkm(
        A=A,
        y=y,
        T=passes,
        passes=passes,
        power_iters=DEFAULT_POWER_ITERS,
        x_true_proc=x_true,
        verbose=True,
        progress_every=progress_every,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    wall = time.time() - t0
    dist = sign_aligned_distance(x_true, zt).item()


    iters = [int(k) for k in history.get("orbit_log_iters", [])]
    ln_vals = [float(v) for v in history.get("orbit_log_ln", [])]
    pm_vals = [float(v) for v in history.get("orbit_log_pm", [])]
    loss_hist = [float(v) for v in history.get("loss_hist", [])]
    grad_hist = [float(v) for v in history.get("grad_norm_hist", [])]

    csv_saved = None
    if len(iters) > 0 and len(ln_vals) > 0:
        csv_dir = PROJECT_ROOT / "output" / "convergence_curves"
        csv_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = csv_dir / f"orrkm_curve_d{d}_n{n}_T{passes}_seed{seed}_{stamp}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "dist_sign", "ln_dist_sign", "loss", "grad_norm"])
            for i, ep in enumerate(iters):
                d_pm = float(pm_vals[i]) if i < len(pm_vals) else float("nan")
                l_v = float(loss_hist[i]) if i < len(loss_hist) else float("nan")
                g_v = float(grad_hist[i]) if i < len(grad_hist) else float("nan")
                w.writerow([int(ep), d_pm, float(ln_vals[i]), l_v, g_v])
        csv_saved = csv_path

    x_steps = np.asarray(iters, dtype=float)
    data_series = [
        {"y": np.asarray(ln_vals, dtype=float), "label": "ORKM", "style": "-", "color": "darkorange"},
    ]
    if len(iters) > 0 and len(ln_vals) > 0:
        plot_conv_curvs(
            x=x_steps,
            data_series=data_series,
            title="ORRKM: ln(dist) vs epochs",
            xlabel=f"epochs (each: n={n} row draws), d={d}, n={n}",
            ylabel="ln(dist_sign)",
            figsize=(8, 4),
            show_preview=True,
        )
    print(
        f"[alg_orkm] final_dist_sign={dist:.6e}, success={bool(float(dist) <= dist_tol)}, "
        f"epochs={len(history.get('iter', [])) - 1}, wall={wall:.3f}s"
    )
    if csv_saved is not None:
        print(f"[alg_orrkm] curve CSV saved: {csv_saved}")


if __name__ == "__main__":
    run_orrkm_main()
