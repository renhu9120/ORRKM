from __future__ import annotations

import csv
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from algorithms.constants import DEFAULT_MU_MAX, T_UNI, DEFAULT_POWER_ITERS
from algorithms.gradients.grad_cwf import (
    cwf_grad_from_G,
    cwf_grad_from_G_batched,
    cwf_loss_from_G,
)
from algorithms.initializations.init_cwf import build_cwf_row_operators, spectral_init_cwf
from core.octonion_base import ensure_octonion_tensor
from core.octonion_inner import intensity_measurements_explicit
from core.octonion_ops import (
    apply_global_right_phase,
    estimate_global_right_phase,
    raw_distance, normalize_oct_signal,
)
from core.octonion_sign import absolute_inner_product_similarity, sign_aligned_distance
from core.octonion_sign import sign_aligned_distance_batched
from utils.utils_plt import plot_conv_curvs

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def alg_cwf(
        A: Tensor,
        y: Tensor,
        T: int,
        *,
        seed: Optional[int] = None,
        power_iters: int = 5,
        mu_max: float = 0.1,
        tau0: float = 330.0,
        record_meas_rel: bool = False,
        meas_rel_orkm_align: bool = False,
        x_true_proc: Optional[Tensor] = None,
        stop_err: float = 0.0,
        verbose: bool = False,
        progress_every: int = 1,
        init_scale_mode: Literal["generalized_wf", "sqrt_mean_y"] = "generalized_wf",
) -> Tuple[Tensor, Dict[str, Any]]:
    """
    Concatenated generalized Wirtinger Flow (CWF) on z in R^{8d}, reshaped to (d,8).

    Primary metric and optional early stop: ``sign_aligned_distance`` only.

    Note: with ``init_scale_mode="generalized_wf"``, ``||z_0||`` can be modest while the
    initial gradient norm is large on some draws; if ``loss_hist`` diverges or hits NaN,
    reduce ``mu_max`` (e.g. toward ``0.01``) per the frozen tuning grid.
    """
    if seed is not None:
        torch.manual_seed(seed)
        if A.is_cuda:
            torch.cuda.manual_seed_all(seed)

    if T < 0:
        raise ValueError(f"T must be non-negative, got {T}")
    if progress_every <= 0:
        raise ValueError(f"progress_every must be positive, got {progress_every}")
    if stop_err > 0.0 and x_true_proc is None:
        raise ValueError("x_true_proc is required when stop_err > 0")

    A_std = ensure_octonion_tensor(A, name="A")
    if A_std.ndim != 3:
        raise ValueError(f"A must be (n, d, 8), got {tuple(A_std.shape)}")
    n, d, _ = A_std.shape
    y_std = torch.as_tensor(y, dtype=torch.float64, device=A_std.device).reshape(-1)
    if y_std.shape[0] != n:
        raise ValueError(f"y must have shape ({n},), got {tuple(y_std.shape)}")

    G = build_cwf_row_operators(A_std)
    z0 = spectral_init_cwf(
        G,
        y_std,
        power_iters=power_iters,
        init_scale_mode=init_scale_mode,
    )
    z0_norm_sq = (z0 * z0).sum().clamp_min(1e-300)

    z = z0.clone()
    g = cwf_grad_from_G(G, z, y_std)
    loss = cwf_loss_from_G(G, z, y_std)
    grad_norm = torch.linalg.norm(g, ord=2)

    iter_hist: list[int] = [0]
    loss_hist: list[float] = [float(loss.item())]
    grad_norm_hist: list[float] = [float(grad_norm.item())]
    mu_hist: list[float] = [0.0]

    orbit_log_iters: list[int] = []
    orbit_log_ln: list[float] = []
    orbit_log_raw: list[float] = []
    orbit_log_pm: list[float] = []
    orbit_log_absip: list[float] = []
    orbit_log_meas_rel: list[float] = []

    x_true_std: Tensor | None = None
    if x_true_proc is not None:
        x_true_std = ensure_octonion_tensor(x_true_proc, name="x_true_proc")
        if x_true_std.shape != (d, 8):
            raise ValueError(
                f"x_true_proc must have shape ({d}, 8), got {tuple(x_true_std.shape)}"
            )

    def _log_orbit(x_est: Tensor, epoch: int) -> None:
        if x_true_std is None:
            return
        d_pm = float(sign_aligned_distance(x_true_std, x_est).item())
        d_raw = float(raw_distance(x_true_std, x_est).item())
        absip = float(absolute_inner_product_similarity(x_true_std, x_est).item())
        orbit_log_iters.append(epoch)
        orbit_log_ln.append(
            float(torch.log(torch.tensor(max(d_pm, 1e-300), dtype=torch.float64)).item())
        )
        orbit_log_raw.append(d_raw)
        orbit_log_pm.append(d_pm)
        orbit_log_absip.append(absip)
        if record_meas_rel:
            if meas_rel_orkm_align:
                q_ph = estimate_global_right_phase(x_true_std, x_est)
                x_al = apply_global_right_phase(x_est, q_ph)
                y_hat = intensity_measurements_explicit(A_std, x_al)
            else:
                y_hat = intensity_measurements_explicit(A_std, x_est)
            mr = float(
                (torch.linalg.norm(y_hat - y_std) / torch.linalg.norm(y_std).clamp_min(1e-300)).item()
            )
            orbit_log_meas_rel.append(mr)

    x0_proc = z0.view(d, 8)
    _log_orbit(x0_proc, 0)

    if verbose:
        msg = f"[alg_cwf] start: n={n}, d={d}, T={T}, mu_max={mu_max}, tau0={tau0}"
        if orbit_log_pm:
            msg += f", dist_sign_0={orbit_log_pm[-1]:.6e}"
        print(msg)

    executed = T
    for t in range(1, T + 1):
        mu_t = min(1.0 - math.exp(-t / tau0), mu_max)
        z = z - (mu_t * 0.9 / z0_norm_sq) * g
        g = cwf_grad_from_G(G, z, y_std)
        loss = cwf_loss_from_G(G, z, y_std)
        grad_norm = torch.linalg.norm(g, ord=2)

        iter_hist.append(t)
        loss_hist.append(float(loss.item()))
        grad_norm_hist.append(float(grad_norm.item()))
        mu_hist.append(float(mu_t))

        x_est = z.view(d, 8)
        _log_orbit(x_est, t)

        if verbose and (t % progress_every == 0 or t == 1 or t == T):
            msg = f"[alg_cwf] epoch={t}/{T}, "
            if orbit_log_pm:
                msg += f", dist_sign={orbit_log_pm[-1]:.6e}, log(dist_sign)={orbit_log_ln[-1]:.6e}"
            if orbit_log_meas_rel:
                msg += f", meas_rel={orbit_log_meas_rel[-1]:.6e}"
            print(msg)

        if stop_err > 0.0 and orbit_log_pm and orbit_log_pm[-1] <= stop_err:
            if verbose:
                print(f"[alg_cwf] early_stop=True at epoch={t}, dist_sign={orbit_log_pm[-1]:.6e}")
            executed = t
            break

    x_est_final = z.view(d, 8)
    info: Dict[str, Any] = {
        "z0_proc": x0_proc,
        "z0_real": z0,
        "iter": iter_hist,
        "orbit_log_iters": orbit_log_iters,
        "orbit_log_ln": orbit_log_ln,
        "orbit_log_raw": orbit_log_raw,
        "orbit_log_pm": orbit_log_pm,
        "orbit_log_absip": orbit_log_absip,
        "orbit_log_meas_rel": orbit_log_meas_rel,
        "loss_hist": loss_hist,
        "grad_norm_hist": grad_norm_hist,
        "mu_hist": mu_hist,
        "executed_epochs": int(executed),
    }
    return x_est_final, info


@torch.no_grad()
def alg_cwf_cuda_success_rate_batched(
        A: Tensor,
        y: Tensor,
        T: int,
        *,
        seed: Optional[int] = None,
        power_iters: int = DEFAULT_POWER_ITERS,
        mu_max: float = DEFAULT_MU_MAX,
        tau0: float = 330.0,
        x_true: Optional[Tensor] = None,
        stop_err: float = 1e-5,
        verbose: bool = False,
        progress_every: int = 1,
        init_scale_mode: Literal["generalized_wf", "sqrt_mean_y"] = "generalized_wf",
) -> Tuple[Tensor, Dict[str, Any]]:
    """
    Batched CWF success-rate driver with independent ``A[b]``.

    Contract mirrors other ``*_cuda_success_rate_batched`` APIs:
      - ``A``: (B, n, d, 8), ``y``: (B, n)
      - returns ``x_est``: (B, d, 8)
      - when ``stop_err > 0`` and ``x_true`` provided, ``info['per_trial_epochs']`` records
        oracle convergence epochs under ``sign_aligned_distance``.
    """
    if seed is not None:
        torch.manual_seed(seed)
        if A.is_cuda:
            torch.cuda.manual_seed_all(seed)
    if T < 0:
        raise ValueError(f"T must be non-negative, got {T}")
    if progress_every <= 0:
        raise ValueError(f"progress_every must be positive, got {progress_every}")
    if tau0 <= 0.0:
        raise ValueError(f"tau0 must be positive, got {tau0}")
    if mu_max < 0.0:
        raise ValueError(f"mu_max must be non-negative, got {mu_max}")
    want_stop = stop_err > 0.0
    if want_stop and x_true is None:
        raise ValueError("x_true is required when stop_err > 0")

    A_std = ensure_octonion_tensor(A, name="A")
    if A_std.ndim != 4:
        raise ValueError(f"A must be (B, n, d, 8), got {tuple(A_std.shape)}")
    Bsz, n, d, _ = A_std.shape
    y_std = torch.as_tensor(y, dtype=torch.float64, device=A_std.device)
    if y_std.shape != (Bsz, n):
        raise ValueError(f"y must be (B, n)=({Bsz},{n}), got {tuple(y_std.shape)}")

    G_rows: list[Tensor] = []
    z0_rows: list[Tensor] = []
    for b in range(Bsz):
        G_b = build_cwf_row_operators(A_std[b])
        z0_b = spectral_init_cwf(
            G_b,
            y_std[b],
            power_iters=power_iters,
            init_scale_mode=init_scale_mode,
        )
        G_rows.append(G_b)
        z0_rows.append(z0_b)
    G = torch.stack(G_rows, dim=0)
    z0 = torch.stack(z0_rows, dim=0)
    z0_norm_sq = (z0 * z0).sum(dim=1).clamp_min(1e-300)

    z = z0.clone()
    g = cwf_grad_from_G_batched(G, z, y_std)

    done = torch.zeros(Bsz, dtype=torch.bool, device=A_std.device)
    conv_epoch = torch.full((Bsz,), int(T), dtype=torch.int64, device=A_std.device)
    x_true_std: Optional[Tensor] = None
    if want_stop:
        x_true_std = ensure_octonion_tensor(x_true, name="x_true")
        if x_true_std.shape != (Bsz, d, 8):
            raise ValueError(f"x_true must be (B, d, 8)=({Bsz},{d},8), got {tuple(x_true_std.shape)}")
    thr = torch.as_tensor(stop_err, dtype=torch.float64, device=A_std.device)

    if verbose:
        print(
            f"[alg_cwf_cuda_success_rate_batched] B={Bsz}, n={n}, d={d}, T={T}, "
            f"mu_max={mu_max:.6g}, tau0={tau0:.6g}, init_scale_mode={init_scale_mode}"
        )

    for t in range(1, int(T) + 1):
        if want_stop and bool(done.all().item()):
            break
        mu_t = min(1.0 - math.exp(-t / float(tau0)), float(mu_max))
        step = (mu_t / z0_norm_sq).unsqueeze(1)
        z_new = z - step * g
        row_ok = torch.isfinite(z_new).all(dim=1)
        z_new = torch.where(row_ok.unsqueeze(1), z_new, z)
        if want_stop:
            z = torch.where(done.unsqueeze(1), z, z_new)
        else:
            z = z_new

        g = cwf_grad_from_G_batched(G, z, y_std)
        if not torch.isfinite(g).all():
            g = torch.where(torch.isfinite(g), g, torch.zeros_like(g))

        if want_stop and x_true_std is not None:
            x_est = z.view(Bsz, d, 8)
            d_pm = sign_aligned_distance_batched(x_true_std, x_est)
            newly = (~done) & (d_pm <= thr)
            if bool(newly.any().item()):
                conv_epoch = torch.where(newly, torch.full_like(conv_epoch, int(t)), conv_epoch)
                done = done | newly
            if verbose and (t % progress_every == 0 or t == 1 or t == int(T)):
                print(
                    f"[alg_cwf_cuda_success_rate_batched] epoch={t}/{T}, "
                    f"mu_t={mu_t:.6e}, max_dist_sign={float(d_pm.max().item()):.6e}, "
                    f"done={int(done.sum().item())}/{Bsz}"
                )
            if bool(done.all().item()):
                break
        elif verbose and (t % progress_every == 0 or t == 1 or t == int(T)):
            print(f"[alg_cwf_cuda_success_rate_batched] epoch={t}/{T}, mu_t={mu_t:.6e}")

    x_est_final = z.view(Bsz, d, 8)
    x0_proc = z0.view(Bsz, d, 8)
    info: Dict[str, Any] = {
        "per_trial_epochs": [int(x) for x in conv_epoch.detach().cpu().tolist()],
        "z0_proc": x0_proc,
        "z0_real": z0,
    }
    return x_est_final, info


@torch.no_grad()
def alg_cwf_cuda_batched(
        A: Tensor,
        y: Tensor,
        T: int,
        *,
        seed: Optional[int] = None,
        power_iters: int = DEFAULT_POWER_ITERS,
        mu_max: float = DEFAULT_MU_MAX,
        tau0: float = 330.0,
        beta: Optional[Tensor] = None,
        verbose: bool = False,
        progress_every: int = 1,
) -> Tuple[Tensor, Dict[str, Any]]:
    """
    Real-image unified entrypoint: shared ``A`` and batched ``y``.

    CWF is full-gradient per epoch (no row-sampling law), so this wrapper maps shared-``A``
    batches to the existing batched implementation by expanding ``A`` along batch dim.
    ``beta`` is accepted for API symmetry with ORKM-family batched drivers and is unused.
    """
    del beta  # unused; kept for a unified call signature in experiment scripts
    y_std = torch.as_tensor(y, dtype=torch.float64, device=A.device)
    if y_std.ndim != 2:
        raise ValueError(f"y must be (B, n), got {tuple(y_std.shape)}")
    Bsz = int(y_std.shape[0])
    A_std = ensure_octonion_tensor(A, name="A")
    if A_std.ndim != 3:
        raise ValueError(f"A must be (n, d, 8), got {tuple(A_std.shape)}")
    A_batched = A_std.unsqueeze(0).expand(Bsz, -1, -1, -1).contiguous()
    return alg_cwf_cuda_success_rate_batched(
        A=A_batched,
        y=y_std,
        T=T,
        seed=seed,
        power_iters=power_iters,
        mu_max=mu_max,
        tau0=tau0,
        x_true=None,
        stop_err=0.0,
        verbose=verbose,
        progress_every=progress_every,
    )


@torch.no_grad()
def alg_cwf_cuda_slice(
        A: Tensor,
        y: Tensor,
        T: int,
        *,
        seed: Optional[int] = None,
        power_iters: int = DEFAULT_POWER_ITERS,
        mu_max: float = DEFAULT_MU_MAX,
        tau0: float = 330.0,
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
    A_std = ensure_octonion_tensor(A, name="A")
    if A_std.ndim != 3:
        raise ValueError(f"A must be (n, d, 8), got {tuple(A_std.shape)}")
    A_batched = A_std.unsqueeze(0).expand(Bsz, -1, -1, -1).contiguous()
    _, n, d, _ = A_batched.shape

    G_rows: list[Tensor] = []
    z0_rows: list[Tensor] = []
    for b in range(Bsz):
        G_b = build_cwf_row_operators(A_batched[b])
        z0_b = spectral_init_cwf(G_b, y_std[b], power_iters=power_iters, init_scale_mode="generalized_wf")
        G_rows.append(G_b)
        z0_rows.append(z0_b)
    G = torch.stack(G_rows, dim=0)
    z0 = torch.stack(z0_rows, dim=0)
    z0_norm_sq = (z0 * z0).sum(dim=1).clamp_min(1e-300)
    z = z0.clone()
    g = cwf_grad_from_G_batched(G, z, y_std)
    checkpoints: Dict[int, Tensor] = {}

    for t in range(1, int(T) + 1):
        mu_t = min(1.0 - math.exp(-t / float(tau0)), float(mu_max))
        step = (mu_t / z0_norm_sq).unsqueeze(1)
        z_new = z - step * g
        row_ok = torch.isfinite(z_new).all(dim=1)
        z = torch.where(row_ok.unsqueeze(1), z_new, z)
        g = cwf_grad_from_G_batched(G, z, y_std)
        if not torch.isfinite(g).all():
            g = torch.where(torch.isfinite(g), g, torch.zeros_like(g))
        if t in ck_sorted:
            checkpoints[t] = z.view(Bsz, d, 8).detach().clone()
        if verbose and (t % progress_every == 0 or t == 1 or t == int(T)):
            print(f"[alg_cwf_cuda_slice] epoch={t}/{T}, mu_t={mu_t:.6e}")

    x_est_final = z.view(Bsz, d, 8)
    info: Dict[str, Any] = {"z0_proc": z0.view(Bsz, d, 8), "z0_real": z0, "slice_checkpoints": checkpoints}
    return x_est_final, info


def run_cwf_main() -> None:
    seed = 11
    d = 100
    n_over_d = 20
    n = n_over_d * d
    T = 2000
    # ``mu_max=0.1`` matches the frozen protocol default on ``alg_cwf``; on some synthetic
    # draws ``generalized_wf`` yields a small ``||z_0||`` and gradients are large, so a
    # smaller step is often needed for a stable demo curve (see alg_cwf docstring).
    mu_max = DEFAULT_MU_MAX

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dist_tol = 1e-5
    progress_every = max(1, T // 10)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    print(
        f"[run_cwf] config: device={device}, seed={seed}, d={d}, n={n}, "
        f"T={T} (full-gradient epochs), mu_max={mu_max}, dist_tol={dist_tol:.1e}"
    )

    A = torch.randn(n, d, 8, dtype=torch.float64, device=device)
    x_true = normalize_oct_signal(torch.randn(d, 8, dtype=torch.float64, device=device))
    y = intensity_measurements_explicit(A, x_true)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    x_est, history = alg_cwf(
        A=A,
        y=y,
        T=T,
        seed=seed,
        power_iters=DEFAULT_POWER_ITERS,
        mu_max=mu_max,
        tau0=330.0,
        x_true_proc=x_true,
        verbose=True,
        progress_every=progress_every,
        init_scale_mode="generalized_wf",
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    wall = time.time() - t0
    dist = sign_aligned_distance(x_true, x_est).item()


    iters = [int(k) for k in history.get("orbit_log_iters", [])]
    ln_vals = [float(v) for v in history.get("orbit_log_ln", [])]
    pm_vals = [float(v) for v in history.get("orbit_log_pm", [])]
    loss_hist = [float(v) for v in history.get("loss_hist", [])]
    grad_hist = [float(v) for v in history.get("grad_norm_hist", [])]
    mu_hist = [float(v) for v in history.get("mu_hist", [])]

    csv_saved = None
    if len(iters) > 0 and len(ln_vals) > 0:
        csv_dir = PROJECT_ROOT / "output" / "convergence_curves"
        csv_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = csv_dir / f"cwf_curve_d{d}_n{n}_T{T}_seed{seed}_{stamp}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "dist_sign", "ln_dist_sign", "loss", "grad_norm", "mu"])
            for i, ep in enumerate(iters):
                d_pm = float(pm_vals[i]) if i < len(pm_vals) else float("nan")
                l_v = float(loss_hist[i]) if i < len(loss_hist) else float("nan")
                g_v = float(grad_hist[i]) if i < len(grad_hist) else float("nan")
                m_v = float(mu_hist[i]) if i < len(mu_hist) else float("nan")
                w.writerow([int(ep), d_pm, float(ln_vals[i]), l_v, g_v, m_v])
        csv_saved = csv_path

    x_steps = np.asarray(iters, dtype=float)
    data_series = [
        {"y": np.asarray(ln_vals, dtype=float), "label": "CWF", "style": "-", "color": "steelblue"},
    ]
    if len(iters) > 0 and len(ln_vals) > 0:
        plot_conv_curvs(
            x=x_steps,
            data_series=data_series,
            title="CWF: ln(dist_sign) vs epochs",
            xlabel=f"full-gradient epochs (d={d}, n={n})",
            ylabel="ln(dist_sign)",
            figsize=(8, 4),
        )
    print(
        f"[alg_cwf] final_dist_sign={dist:.6e}, success={bool(float(dist) <= dist_tol)}, "
        f"epochs={history.get('executed_epochs', T)}, wall={wall:.3f}s"
    )
    if csv_saved is not None:
        print(f"[alg_cwf] curve CSV saved: {csv_saved}")


if __name__ == "__main__":
    run_cwf_main()
