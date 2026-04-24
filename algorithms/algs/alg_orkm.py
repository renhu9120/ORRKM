from __future__ import annotations

import csv
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from algorithms.gradients.grad_orkm import (
    grad_orkm_cuda,
    grad_orkm_cuda_batched,
    grad_orkm_cuda_batched_checkpointed,
    grad_orkm_cuda_batched_independent_A,
)
from algorithms.initializations.init_osi import (
    init_osi_cuda,
    init_osi_cuda_batched,
    init_osi_cuda_batched_A,
)
from torch import Tensor

from algorithms.constants import T_UNI, DEFAULT_POWER_ITERS, DEFAULT_ORKM_OMEGA
from algorithms.gradients.grad_orkm import grad_orkm
from algorithms.initializations.init_osi import init_osi
from core.octonion_inner import intensity_measurements_explicit
from core.octonion_ops import normalize_oct_signal
from core.octonion_sign import sign_aligned_distance
from utils.utils_plt import plot_conv_curvs

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def alg_orkm(
        A: Tensor,
        y: Tensor,
        T: int,
        *,
        seed: Optional[int] = None,
        passes: int = 50,
        power_iters: int = 5,
        omega: float | Tensor = DEFAULT_ORKM_OMEGA,
        presampled_rows: Optional[Tensor] = None,
        record_meas_rel: bool = False,
        x_true_proc: Optional[Tensor] = None,
        stop_err: float = 0.0,
        verbose: bool = False,
        progress_every: int = 1,
) -> Tuple[Tensor, Dict[str, Any]]:
    """
    Canonical explicit-octonion ORKM baseline driver:

      1) Octonion spectral initialization from intensity ``y`` (``init_osi``), same row
         inner product convention as ORKM, no pseudo-real lifting.
      2) Amplitude targets ``b_l = sqrt(max(y_l, 0))`` consistent with the intensity model.
      3) ORKM iterations (``grad_orkm``): fixed-probability row sampling with replacement
         (``p_l ∝ beta_l``), ``n`` row draws per epoch, no relaxation parameter.

    Optional ``presampled_rows`` with shape ``(T, n)`` is forwarded to ``grad_orkm`` to fix the
    per-epoch row draws (for controlled comparisons, e.g. vs ORRKM).

    Primary metric for oracle early-stop (when enabled) is ``sign_aligned_distance`` only.

    If ``record_meas_rel`` is True, optional measurement-relative diagnostics may use
    auxiliary right-phase alignment; they are engineering-only—not for primary reporting.

    Returns:
      x_est: (d, 8) explicit octonion iterate
      history: diagnostics from ``grad_orkm``, plus ``z0_proc`` (alias for initial ``x0``).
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

    x_est, info = grad_orkm(
        A=A,
        y=y,
        x0=x0,
        max_iters=max_iters,
        omega=omega,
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
def alg_orkm_cuda(
        A: Tensor,
        y: Tensor,
        T: int,
        *,
        seed: Optional[int] = None,
        power_iters: int = 5,
        omega: float | Tensor = DEFAULT_ORKM_OMEGA,
        beta: Optional[Tensor] = None,
        presampled_rows: Optional[Tensor] = None,
        x_true_proc: Optional[Tensor] = None,
        stop_err: float = 0.0,
        verbose: bool = False,
        progress_every: int = 1,
        record_orbit_metrics: bool = False,
        record_meas_rel: bool = False,
) -> Tuple[Tensor, Dict[str, Any]]:
    """
    CUDA/production ORKM driver: same frozen baseline as ``alg_orkm`` (explicit octonions,
    no relaxation, ``p_l ∝ beta_l`` sampling with replacement). Optional cached ``beta``.

    Optional ``presampled_rows`` of shape ``(T, n)`` is forwarded to ``grad_orkm_cuda``.

    Oracle early-stop uses ``sign_aligned_distance`` only when ``stop_err > 0`` and
    ``x_true_proc`` is provided.
    """
    if seed is not None:
        torch.manual_seed(seed)
        if A.is_cuda:
            torch.cuda.manual_seed_all(seed)
    if T < 0:
        raise ValueError(f"T must be non-negative, got {T}")
    max_iters = int(T)

    x0 = init_osi_cuda(
        A,
        y,
        power_iters=power_iters,
        beta=beta,
        verbose=verbose,
        progress_every=progress_every,
    )

    x_est, info = grad_orkm_cuda(
        A=A,
        y=y,
        x0=x0,
        max_iters=max_iters,
        omega=omega,
        beta=beta,
        presampled_rows=presampled_rows,
        x_true_proc=x_true_proc
        if (record_orbit_metrics or record_meas_rel or stop_err > 0.0)
        else None,
        record_orbit_metrics=record_orbit_metrics,
        record_meas_rel=record_meas_rel,
        stop_err=stop_err,
        verbose=verbose,
        progress_every=progress_every,
        return_info=True,
    )
    info["z0_proc"] = x0
    return x_est, info


@torch.no_grad()
def alg_orkm_cuda_success_rate_batched(
        A: Tensor,
        y: Tensor,
        T: int,
        *,
        seed: Optional[int] = None,
        power_iters: int = 5,
        omega: float | Tensor = DEFAULT_ORKM_OMEGA,
        presampled_rows_batched: Optional[Tensor] = None,
        x_true: Optional[Tensor] = None,
        stop_err: float = 1e-5,
        verbose: bool = False,
        progress_every: int = 1,
) -> Tuple[Tensor, Dict[str, Any]]:
    """
    Batched driver with independent ``A[b]``: ``A`` is ``(B, n, d, 8)``, ``y`` is ``(B, n)``.

    Row sampling is **truly independent per trial**: each ``b`` uses ``p_{b,l}`` proportional
    to its own row energies ``beta_{b,l} = sum_j |A[b,l,j]|^2``, with ``n`` with-replacement
    draws per epoch; updates are still executed as batched GPU tensor ops (see
    ``grad_orkm_cuda_batched_independent_A``). Mathematically equivalent to independent
    ORKM on each batch slice, up to vectorized execution.

    The end-to-end RNG stream under a non-``None`` ``seed`` is shared: ``init_osi_cuda_batched_A``
    runs first, then ORKM sampling, so changes to random draw count or order inside OSI also
    change the subsequent row-sampling sequence for the same seed.

    If ``stop_err > 0`` and ``x_true`` is provided, oracle early-stop uses
    ``sign_aligned_distance``. If ``stop_err <= 0``, runs ``T`` full epochs with
    no oracle stopping.

    Optional ``presampled_rows_batched`` of shape ``(T, B, n)`` is forwarded to
    ``grad_orkm_cuda_batched_independent_A`` to fix per-trial row draws.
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
    x_est, info = grad_orkm_cuda_batched_independent_A(
        A=A,
        y=y,
        x0=x0,
        max_iters=max_iters,
        omega=omega,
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
def alg_orkm_cuda_batched(
        A: Tensor,
        y: Tensor,
        T: int,
        *,
        seed: Optional[int] = None,
        power_iters: int = 5,
        omega: float | Tensor = DEFAULT_ORKM_OMEGA,
        beta: Optional[Tensor] = None,
        verbose: bool = False,
        progress_every: int = 1,
) -> Tuple[Tensor, Dict[str, Any]]:
    """
    Batched driver: ``y`` is (B, n), returns ``x_est`` (B, d, 8). Shared ``A``; each epoch
    uses the same sampled row sequence across the batch (see ``grad_orkm_cuda_batched``).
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
    x_est, info = grad_orkm_cuda_batched(
        A=A,
        y=y,
        x0=x0,
        max_iters=max_iters,
        omega=omega,
        beta=beta,
        verbose=verbose,
        progress_every=progress_every,
        return_info=True,
    )
    info["z0_proc"] = x0
    return x_est, info


@torch.no_grad()
def alg_orkm_cuda_slice(
        A: Tensor,
        y: Tensor,
        T: int,
        *,
        seed: Optional[int] = None,
        power_iters: int = 5,
        omega: float | Tensor = DEFAULT_ORKM_OMEGA,
        beta: Optional[Tensor] = None,
        verbose: bool = False,
        progress_every: int = 1,
        checkpoint_steps: Optional[list[int]] = None,
) -> Tuple[Tensor, Dict[str, Any]]:
    """
    Slice-oriented batched ORKM driver.

    Runs the same initialization + batched ORKM loop as ``alg_orkm_cuda_batched`` for ``T``
    epochs, but records intermediate ``x_est`` states at the end of epochs listed in
    ``checkpoint_steps`` (1-based indices, subset of ``[1, T]``).

    Returns:
      x_est: final iterate after ``T`` epochs
      info: includes ``z0_proc`` plus ``slice_checkpoints`` mapping epoch -> Tensor snapshot
    """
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
        raise ValueError(
            f"checkpoint_steps must be within [1, T=max_iters={max_iters}], got {ck_sorted}"
        )

    x0 = init_osi_cuda_batched(
        A,
        y,
        power_iters=power_iters,
        beta=beta,
        verbose=verbose,
        progress_every=progress_every,
    )
    x_est, info = grad_orkm_cuda_batched_checkpointed(
        A=A,
        y=y,
        x0=x0,
        max_iters=max_iters,
        omega=omega,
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


def run_orkm_main() -> None:
    seed = 11
    d = 30
    n_over_d = 20
    n = n_over_d * d
    passes = 80

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dist_tol = 1e-5
    progress_every = max(1, passes // 10)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    print(
        f"[run_orkm] config: device={device}, seed={seed}, d={d}, n={n}, "
        f"epochs={passes}, dist_tol={dist_tol:.1e}"
    )

    A = torch.randn(n, d, 8, dtype=torch.float64, device=device)
    x_true = normalize_oct_signal(torch.randn(d, 8, dtype=torch.float64, device=device))
    y = intensity_measurements_explicit(A, x_true)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    zt, history = alg_orkm_cuda(
        A=A,
        y=y,
        T=passes,
        power_iters=DEFAULT_POWER_ITERS,
        x_true_proc=x_true,
        record_orbit_metrics=True,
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
        csv_path = csv_dir / f"orkm_curve_d{d}_n{n}_T{passes}_seed{seed}_{stamp}.csv"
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
            title="ORKM: ln(dist) vs epochs",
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
        print(f"[alg_orkm] curve CSV saved: {csv_saved}")


if __name__ == "__main__":
    run_orkm_main()
