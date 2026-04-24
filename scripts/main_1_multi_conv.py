from __future__ import annotations

from algorithms.algs.alg_cwf import alg_cwf
from algorithms.algs.alg_orrkm import alg_orrkm
from algorithms.algs.alg_owf import alg_owf_batched

"""
``main_1_multi_conv``: one synthetic instance ``(A, y, x_true)``, run several single-trial
solvers on the **same** data, overlay ``ln(dist_sign)`` vs each solver's logged iteration
index on one figure.

Edit ``ALGO_LIST`` and ``# === RUN CONFIG`` at the bottom. Iteration semantics differ by
algorithm (e.g. ORKM/OWRKM: one index = one epoch of ``n`` row draws; CWF/OWF: one index =
one full-batch gradient step); the horizontal axis is whatever each solver writes to
``info['orbit_log_iters']``.
"""

import sys
import time
import csv
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
from torch import Tensor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from algorithms.algs.alg_orkm import alg_orkm
from algorithms.constants import DEFAULT_ALPHA_SCALE, DEFAULT_CRKM_OMEGA, DEFAULT_MU_MAX
from algorithms.constants import DEFAULT_ORKM_OMEGA_PROBE, DEFAULT_POWER_ITERS
from core.octonion_inner import intensity_measurements_explicit
from core.octonion_ops import normalize_oct_signal
from core.octonion_sign import sign_aligned_distance
from utils.utils_plt import plot_conv_curvs

AlgoRow = Dict[str, Any]
SolverFn = Callable[..., Tuple[Tensor, Dict[str, Any]]]


def _progress_every(passes: int) -> int:
    return max(1, int(passes) // 10)


def _build_problem(
        *,
        device: torch.device,
        dtype: torch.dtype,
        d: int,
        n: int,
        seed: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    A = torch.randn((n, d, 8), dtype=dtype, device=device, generator=gen)
    x_true = normalize_oct_signal(torch.randn((d, 8), dtype=dtype, device=device, generator=gen))
    y = intensity_measurements_explicit(A, x_true)
    return A, y, x_true


def _call_solver(
        fn: SolverFn,
        A: Tensor,
        y: Tensor,
        T: int,
        x_true: Tensor,
        *,
        seed: int,
        progress_every: int,
        extra: Dict[str, Any],
        verbose: bool = False,
) -> Tuple[Tensor, Dict[str, Any]]:
    """
    Dispatch single-trial drivers with ``stop_err=0`` so every solver runs the full ``T``
    budget while still recording ``orbit_log_*`` whenever ``x_true_proc`` / ``x_true`` is passed.
    """
    kw = dict(extra)
    name = getattr(fn, "__name__", "")

    if name == "alg_orkm":
        return fn(
            A,
            y,
            T,
            seed=seed,
            passes=int(T),
            power_iters=int(kw.pop("power_iters", DEFAULT_POWER_ITERS)),
            x_true_proc=x_true,
            stop_err=0.0,
            verbose=verbose,
            progress_every=progress_every,
            **kw,
        )
    if name == "alg_orkm_cuda":
        return fn(
            A,
            y,
            T,
            seed=seed,
            power_iters=int(kw.pop("power_iters", DEFAULT_POWER_ITERS)),
            beta=kw.pop("beta", None),
            x_true_proc=x_true,
            stop_err=0.0,
            verbose=verbose,
            progress_every=progress_every,
            record_orbit_metrics=True,
            record_meas_rel=bool(kw.pop("record_meas_rel", False)),
            **kw,
        )
    if name == "alg_orkm_omega":
        return fn(
            A,
            y,
            T,
            seed=seed,
            passes=int(T),
            power_iters=int(kw.pop("power_iters", DEFAULT_POWER_ITERS)),
            omega=kw.pop("omega", DEFAULT_ORKM_OMEGA_PROBE),
            x_true_proc=x_true,
            stop_err=0.0,
            verbose=verbose,
            progress_every=progress_every,
            **kw,
        )
    if name == "alg_owrkm":
        return fn(
            A,
            y,
            T,
            seed=seed,
            passes=int(T),
            power_iters=int(kw.pop("power_iters", DEFAULT_POWER_ITERS)),
            x_true_proc=x_true,
            stop_err=0.0,
            verbose=verbose,
            progress_every=progress_every,
            **kw,
        )
    if name == "alg_orrkm":
        return fn(
            A,
            y,
            T,
            seed=seed,
            passes=int(T),
            power_iters=int(kw.pop("power_iters", DEFAULT_POWER_ITERS)),
            x_true_proc=x_true,
            stop_err=0.0,
            verbose=verbose,
            progress_every=progress_every,
            **kw,
        )
    if name == "alg_crkm":
        return fn(
            A,
            y,
            T,
            seed=seed,
            power_iters=int(kw.pop("power_iters", DEFAULT_POWER_ITERS)),
            omega=kw.pop("omega", DEFAULT_CRKM_OMEGA),
            x_true_proc=x_true,
            stop_err=0.0,
            verbose=verbose,
            progress_every=progress_every,
            init_scale_mode=str(kw.pop("init_scale_mode", "generalized_wf")),
            **kw,
        )
    if name == "alg_real_rkm_cat_from_oct_signal":
        return fn(
            A,
            y,
            T,
            seed=seed,
            omega=float(kw.pop("omega", 1.0)),
            x_true_proc=x_true,
            stop_err=float(kw.pop("stop_err", 0.0)),
            verbose=verbose,
            progress_every=progress_every,
            record_every=int(kw.pop("record_every", 1)),
            m_factor=int(kw.pop("m_factor", 8)),
            mode=str(kw.pop("mode", "oracle_linear")),
            **kw,
        )
    if name == "alg_cwf":
        return fn(
            A,
            y,
            T,
            seed=seed,
            power_iters=int(kw.pop("power_iters", DEFAULT_POWER_ITERS)),
            mu_max=float(kw.pop("mu_max", DEFAULT_MU_MAX)),
            tau0=float(kw.pop("tau0", 330.0)),
            x_true_proc=x_true,
            stop_err=0.0,
            verbose=verbose,
            progress_every=progress_every,
            init_scale_mode=str(kw.pop("init_scale_mode", "generalized_wf")),
            **kw,
        )
    if name == "alg_owf":
        return fn(
            A,
            y,
            T,
            seed=seed,
            power_iters=int(kw.pop("power_iters", DEFAULT_POWER_ITERS)),
            alpha_mode=str(kw.pop("alpha_mode", "scaled_paper")),
            alpha_scale=float(kw.pop("alpha_scale", DEFAULT_ALPHA_SCALE)),
            alpha=kw.pop("alpha", None),
            eps_alpha=float(kw.pop("eps_alpha", 1e-18)),
            x_true_proc=x_true,
            stop_err=0.0,
            verbose=verbose,
            progress_every=progress_every,
            init_scale_mode=str(kw.pop("init_scale_mode", "paper")),
            **kw,
        )
    if name == "alg_owf_batched":
        # Adapter: main_1_multi_conv uses a single-trial (A, y), while paper OWF uses batched tensors.
        # ``paper_exact`` step size often diverges on synthetic draws; ``manual`` + fixed alpha is stable here.
        #
        # Do **not** use ``DEFAULT_POWER_ITERS`` here: in ``algorithms/constants.py`` it is ``1`` for ORKM-style
        # drivers, which makes paper-OWF spectral init far too weak compared to ``run_owf_main`` (50).
        # Spectral init also uses global ``torch.randn``; re-seed so OWF matches a standalone run regardless
        # of which other solvers ran earlier in the same script.
        owf_power_iters = int(kw.pop("power_iters", 50))
        alpha_mode = str(kw.pop("alpha_mode", "manual"))
        alpha = kw.pop("alpha", 1e-2)
        if alpha is None:
            alpha = 1e-2
        torch.manual_seed(int(seed))
        if A.is_cuda:
            torch.cuda.manual_seed_all(int(seed))
        x_est_b, info_b = fn(
            A.unsqueeze(0),
            y.unsqueeze(0),
            T,
            power_iters=owf_power_iters,
            alpha_mode=alpha_mode,
            alpha=float(alpha),
            x_true=x_true.unsqueeze(0),
            stop_err=0.0,
            record_history=True,
            verbose=verbose,
            progress_every=progress_every,
            **kw,
        )
        x_est = x_est_b[0]
        info: Dict[str, Any] = dict(info_b)

        # Convert paper history into the orbit_log format expected by plot/export.
        dist_hist = info_b.get("dist_hist_sign", None)
        if isinstance(dist_hist, torch.Tensor) and dist_hist.ndim == 2 and dist_hist.shape[1] >= 1:
            dist_one = torch.clamp(dist_hist[:, 0], min=1e-300).detach().cpu().numpy()
            info["orbit_log_iters"] = list(range(int(dist_one.shape[0])))
            info["orbit_log_ln"] = np.log(dist_one).tolist()
        return x_est, info

    raise TypeError(
        f"Unsupported solver {fn!r} (__name__={name!r}). "
        f"Add a branch in _call_solver, or wrap your method in a thin callable."
    )


def _series_from_info(info: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    it = info.get("orbit_log_iters") or []
    ln = info.get("orbit_log_ln") or []
    return np.asarray(it, dtype=float), np.asarray(ln, dtype=float)


def _export_multi_conv_csv(*, out_stem: Path, data_series: List[Dict[str, Any]]) -> Path:
    csv_path = out_stem.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["algorithm", "iter", "ln_dist_sign", "linestyle", "color"])
        for series in data_series:
            label = str(series.get("label", ""))
            linestyle = str(series.get("linestyle", ""))
            color = series.get("color", "")
            x_arr = np.asarray(series.get("x", []), dtype=float).ravel()
            y_arr = np.asarray(series.get("y", []), dtype=float).ravel()
            if x_arr.shape != y_arr.shape:
                continue
            for xi, yi in zip(x_arr, y_arr):
                writer.writerow([label, float(xi), float(yi), linestyle, color])
    return csv_path


def run_multi_conv(
        *,
        algo_list: List[AlgoRow],
        device: torch.device,
        d: int,
        n: int,
        passes: int,
        seed: int,
        out_stem: Path,
        xlabel: str,
        ylabel: str,
        yscale: str,
        show_preview: bool,
) -> None:
    dtype = torch.float64
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    A, y, x_true = _build_problem(device=device, dtype=dtype, d=d, n=n, seed=seed)
    pe = _progress_every(passes)

    data_series: List[Dict[str, Any]] = []
    for row in algo_list:
        fn: SolverFn = row["fn"]
        label = str(row.get("label", getattr(fn, "__name__", "solver")))
        linestyle = str(row.get("linestyle", row.get("style", "-")))
        color = row.get("color", None)
        extra = dict(row.get("kwargs", {}))

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            x_est, info = _call_solver(fn, A, y, passes, x_true, seed=seed, progress_every=pe, extra=extra,
                                       verbose=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall = time.perf_counter() - t0

        dist = float(sign_aligned_distance(x_true, x_est).item())
        xs, ys = _series_from_info(info)
        if xs.size == 0 or ys.size == 0 or xs.shape != ys.shape:
            print(f"[main_1_multi_conv] skip plot series {label!r}: missing orbit_log (iters={xs.size}, ln={ys.size})")
            continue

        print(f"[main_1_multi_conv] {label}: wall={wall:.3f}s, final_dist_sign={dist:.6e}, points={xs.size}")
        series: Dict[str, Any] = {
            "x": xs,
            "y": ys,
            "label": label,
            "linestyle": linestyle,
            "markevery": 100,
        }
        if color is not None:
            series["color"] = color
        data_series.append(series)

    if not data_series:
        raise RuntimeError("No plottable series: every run lacked orbit_log_iters / orbit_log_ln.")

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path = _export_multi_conv_csv(out_stem=out_stem, data_series=data_series)
    print(f"[main_1_multi_conv] CSV saved as {csv_path}")
    plot_conv_curvs(
        x=np.array([0.0], dtype=float),
        data_series=data_series,
        xlabel=xlabel,
        ylabel=ylabel,
        yscale=yscale,
        figsize=(3.6, 2.4),
        filename=str(out_stem),
        show_preview=show_preview,
    )


# =============================================================================
# === RUN CONFIG — edit here ==================================================
# =============================================================================
# ``"cuda"`` | ``"cpu"`` | ``"auto"`` (pick CUDA when available).
RUN_DEVICE = "auto"
D = 30
N_OVER_D = 20
# Paper OWF needs a long full-gradient budget (see ``run_owf_main``: T=2000). Shorter runs often look
# ``unconverged'' even with a good step size.
PASSES = 120
SEED = 12
SHOW_PREVIEW = True
YSCALE = "linear"
XLABEL = "epoch"
YLABEL = r"$\ln(\mathrm{dist}_{\pm})$"

ALGO_LIST: List[AlgoRow] = [
    {"label": "OWF", "fn": alg_owf_batched, "linestyle": "-*", "color": "tab:blue",
     "kwargs": {"alpha_mode": "manual", "alpha": 1e-2, "power_iters": 500}, },
    {"label": "Concatenated WF", "fn": alg_cwf, "linestyle": "-x", "color": "tab:brown"},
    {"label": "ORKM", "fn": alg_orkm, "linestyle": "-", "color": "tab:orange"},
    {"label": "ORRKM", "fn": alg_orrkm, "linestyle": "--", "color": "tab:red"},
]


def main() -> None:
    rd = str(RUN_DEVICE).lower()
    if rd == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(rd)
    n = int(N_OVER_D) * int(D)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / "output" / "multi_conv"
    stem = out_dir / f"multi_conv_d{D}_n{n}_T{PASSES}_{stamp}"

    run_multi_conv(
        algo_list=ALGO_LIST,
        device=device,
        d=int(D),
        n=n,
        passes=int(PASSES),
        seed=int(SEED),
        out_stem=stem,
        xlabel=str(XLABEL),
        ylabel=str(YLABEL),
        yscale=str(YSCALE),
        show_preview=bool(SHOW_PREVIEW),
    )


if __name__ == "__main__":
    main()
