from __future__ import annotations

from algorithms.algs.alg_cwf import alg_cwf_cuda_success_rate_batched
from algorithms.algs.alg_orrkm import alg_orrkm_cuda_success_rate_batched

"""
Synthetic success-rate sweeps (``main_2_sr``).

**One-click:** edit ``# === RUN CONFIG`` and run (PyCharm / IDE). No CLI.

For ``alg_owf_cuda_success_rate_batched``, OWF hyperparameters are exposed in ``RUN CONFIG``
(``OWF_*``) and passed through to the batched driver so success-rate sweeps can tune stability
without editing ``alg_owf.py``. When ``QUICK_DEBUG`` is True, ``passes`` still follows ``PASSES``,
and OWF verbose diagnostics are forced on for that solver.

For ``alg_owf_cuda_success_rate_batched`` (pure paper OWF in ``algorithms/algs/alg_owf.py``),
use ``OWF_PAPER_ALPHA_MODE`` / ``OWF_PAPER_ALPHA`` in ``RUN CONFIG`` (``manual`` vs ``paper_exact``).
Legacy ``OWF_ALPHA_SCALE`` / ``OWF_ALPHA_EFF_MAX`` / ``OWF_INIT_SCALE_MODE`` do not apply to this driver.

For ``alg_orkm_omega_cuda_success_rate_batched`` (diagnostic ORKM with fixed ``omega``),
optional CLI ``--omega-probe`` overrides the ``OMEGA_PROBE`` value in ``RUN CONFIG`` (default
from ``algorithms.constants.DEFAULT_ORKM_OMEGA_PROBE``).

For ``alg_owrkm_cuda_success_rate_batched``, the script passes only the sweep parameters
(``passes``, ``stop_err``, ``power_iters``, ``seed``, ``x_true``); ``eta`` / ``weight_eps``
follow defaults in ``algorithms/algs/alg_owrkm.py`` (via ``alg_owrkm_cuda_success_rate_batched``).

When ``NO_STOP_ON_ZERO`` is False, the sweep stops as soon as some ``n/d`` finishes with
``successes == 0`` (success rate exactly zero). Remaining grid nodes are not simulated; the
script appends placeholder rows (all numeric fields zero, ``trials=0``) so the CSV / figure
keep one row per configured ``n/d`` node for fair cross-algorithm comparison.
"""

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from algorithms.algs.alg_orkm import alg_orkm
from algorithms.algs.alg_orkm import alg_orkm_cuda_success_rate_batched
from algorithms.algs.alg_owf import alg_owf_cuda_success_rate_batched
from algorithms.constants import DEFAULT_ALPHA_SCALE, OMEGA_PROBE
from core.octonion_inner import intensity_measurements_explicit, intensity_measurements_independent_batches
from core.octonion_ops import normalize_oct_signal
from core.octonion_sign import sign_aligned_distance

TrialFn = Callable[..., Any]

# Every name here is a ``*_cuda_success_rate_batched`` driver: ``sweep_success_rate`` uses the
# vectorized CUDA batch path iff ``device.type == "cuda"`` and ``solver_name in SOLVER_REGISTRY``.
# (No parallel allow-list to update when adding a solver.)
SOLVER_REGISTRY: Dict[str, TrialFn] = {
    "alg_orkm_cuda_success_rate_batched": alg_orkm_cuda_success_rate_batched,
    "alg_orrkm_cuda_success_rate_batched": alg_orrkm_cuda_success_rate_batched,
    "alg_owf_cuda_success_rate_batched": alg_owf_cuda_success_rate_batched,
    "alg_cwf_cuda_success_rate_batched": alg_cwf_cuda_success_rate_batched,
}




# =============================================================================
# === RUN CONFIG — edit here only =================================================
# =============================================================================
SOLVER_NAME = "alg_owf_cuda_success_rate_batched"
DEVICE = "cuda"
D = 100
TRIALS_PER_RATE = 20
TRIAL_BATCH_SIZE = 20
PASSES = 2000
STOP_ERR = 1e-5
POWER_ITERS = 50
SEED: Optional[int] = 2
# Used only when SOLVER_NAME is ``alg_orkm_omega_cuda_success_rate_batched`` (diagnostic probe).
QUIET = False
NO_SAVE_FIG = False
# False: stop after the first n/d with 0 successes and pad remaining rates with zero rows
# (same grid length for all solvers). True: always run every n/d in the grid.
NO_STOP_ON_ZERO = False
OUT_DIR = PROJECT_ROOT / "output" / "success_rate"

SMOKE = False
QUICK_DEBUG = False

# OWF batched success-rate only (``alg_owf_cuda_success_rate_batched``).
OWF_ALPHA_MODE = "scaled_paper"
OWF_ALPHA_SCALE = DEFAULT_ALPHA_SCALE
OWF_ALPHA_EFF_MAX: Optional[float] = None
OWF_INIT_SCALE_MODE = "paper"
OWF_VERBOSE_DEBUG = False
OWF_PROGRESS_EVERY = 10

# Pure paper OWF (``algorithms/algs/alg_owf.py``) success-rate driver only.
OWF_PAPER_ALPHA_MODE = "manual"  # "manual" | "paper_exact"
OWF_PAPER_ALPHA: Optional[float] = 1e-2  # required when OWF_PAPER_ALPHA_MODE == "manual"


def default_param_list() -> np.ndarray:
    range1 = np.arange(13, 5.9, 1)
    range2 = np.arange(16, 9.9, 1)
    range3 = np.arange(20.0, 20.01, 0.5)
    return np.concatenate([range1, range2, range3])
    # return np.concatenate([range3])


def nd_grid_descending(param_list: np.ndarray) -> List[float]:
    u = np.unique(np.asarray(param_list, dtype=float))
    return u[::-1].tolist()


def success_rate_placeholder_row(
        *,
        solver_name: str,
        d: int,
        nd_rate: float,
) -> Dict[str, Any]:
    """CSV/plot row for an ``n/d`` node not evaluated after early stop on zero successes."""
    return {
        "solver_name": solver_name,
        "d": int(d),
        "nd_rate": float(nd_rate),
        "trials": 0,
        "successes": 0,
        "success_rate": 0.0,
        "mean_steps": 0.0,
        "std_steps": 0.0,
        "mean_time_s": 0.0,
        "std_time_s": 0.0,
        "mean_dist_sign": 0.0,
        "median_dist_sign": 0.0,
        "max_dist_sign": 0.0,
    }


def run_trial_batch_cuda(
        *,
        solver_name: str,
        nd_rate: float,
        d: int,
        batch_size: int,
        passes: int,
        stop_err: float,
        device: torch.device,
        dtype: torch.dtype,
        seed_offset: int,
        power_iters: int,
        omega_probe: float,
        owf_alpha_mode: str,
        owf_alpha_scale: float,
        owf_alpha_eff_max: Optional[float],
        owf_init_scale_mode: str,
        owf_verbose_debug: bool,
        owf_progress_every: int,
        owf_paper_alpha_mode: str,
        owf_paper_alpha: Optional[float],
) -> Dict[str, Any]:
    n = int(np.floor(float(nd_rate) * float(d)))
    if n < 1:
        raise ValueError(f"invalid n/d={nd_rate} with d={d} -> n={n}")
    B = int(batch_size)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed_offset))

    A = torch.randn((B, n, d, 8), dtype=dtype, device=device, generator=gen)
    x_true = torch.randn((B, d, 8), dtype=dtype, device=device, generator=gen)
    for b in range(B):
        x_true[b] = normalize_oct_signal(x_true[b])
    y = intensity_measurements_independent_batches(A, x_true)

    trial_fn = SOLVER_REGISTRY[solver_name]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        if solver_name == "alg_owf_cuda_success_rate_batched":
            x_est, info = trial_fn(
                A,
                y,
                int(passes),
                seed=int(seed_offset),
                power_iters=int(power_iters),
                alpha_mode=str(owf_alpha_mode),
                alpha_scale=float(owf_alpha_scale),
                alpha_eff_max=(
                    None if owf_alpha_eff_max is None else float(owf_alpha_eff_max)
                ),
                init_scale_mode=str(owf_init_scale_mode),
                x_true=x_true,
                stop_err=float(stop_err),
                verbose=bool(owf_verbose_debug),
                progress_every=int(owf_progress_every),
            )
        elif solver_name == "alg_owf_cuda_success_rate_batched":
            x_est, info = trial_fn(
                A,
                y,
                int(passes),
                seed=int(seed_offset),
                power_iters=int(power_iters),
                alpha_mode=str(owf_paper_alpha_mode),
                alpha=owf_paper_alpha,
                x_true=x_true,
                stop_err=float(stop_err),
                verbose=bool(owf_verbose_debug),
                progress_every=int(owf_progress_every),
                record_history=False,
            )
        elif solver_name == "alg_orkm_omega_cuda_success_rate_batched":
            x_est, info = trial_fn(
                A,
                y,
                int(passes),
                seed=int(seed_offset),
                power_iters=int(power_iters),
                omega=float(omega_probe),
                x_true=x_true,
                stop_err=float(stop_err),
                verbose=False,
                progress_every=1,
            )
        else:
            x_est, info = trial_fn(
                A,
                y,
                int(passes),
                seed=int(seed_offset),
                power_iters=int(power_iters),
                x_true=x_true,
                stop_err=float(stop_err),
                verbose=False,
                progress_every=1,
            )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall = time.perf_counter() - t0

    d_plus = torch.linalg.norm((x_true - x_est).reshape(B, -1), ord=2, dim=1)
    d_minus = torch.linalg.norm((x_true + x_est).reshape(B, -1), ord=2, dim=1)
    d_sign_v = torch.minimum(d_plus, d_minus)
    d_sign_list = [float(d_sign_v[i].item()) for i in range(B)]

    thr = float(stop_err)
    succ_list = [1 if d_sign_list[i] <= thr else 0 for i in range(B)]
    steps_list = [int(x) for x in info["per_trial_epochs"]]  # type: ignore[index]
    time_each = wall / float(B)
    times_list = [time_each] * B

    return {
        "successes": int(sum(succ_list)),
        "d_sign_list": d_sign_list,
        "steps_list": steps_list,
        "times_list": times_list,
        "wall_batch": wall,
    }


def run_trial_single_cpu(
        *,
        nd_rate: float,
        d: int,
        passes: int,
        stop_err: float,
        device: torch.device,
        dtype: torch.dtype,
        seed_val: Optional[int],
        power_iters: int,
) -> Dict[str, Any]:
    n = int(np.floor(float(nd_rate) * float(d)))
    if seed_val is not None:
        torch.manual_seed(int(seed_val))
    A = torch.randn((n, d, 8), dtype=dtype, device=device)
    x_true = normalize_oct_signal(torch.randn((d, 8), dtype=dtype, device=device))
    y = intensity_measurements_explicit(A, x_true)
    t0 = time.perf_counter()
    with torch.inference_mode():
        x_est, info = alg_orkm(
            A,
            y,
            int(passes),
            seed=None,
            power_iters=int(power_iters),
            record_meas_rel=False,
            x_true_proc=x_true,
            stop_err=float(stop_err),
            verbose=False,
        )
    wall = time.perf_counter() - t0
    d_sign = float(sign_aligned_distance(x_true, x_est).item())
    thr = float(stop_err)
    succ = 1 if d_sign <= thr else 0
    ec = info.get("epoch_row_update_counts")
    steps = int(len(ec)) if isinstance(ec, list) else int(passes)
    return {
        "successes": succ,
        "d_sign_list": [d_sign],
        "steps_list": [steps],
        "times_list": [wall],
        "wall_batch": wall,
    }


def aggregate_trial_stats(
        *,
        d_sign_list: List[float],
        steps_list: List[int],
        times_list: List[float],
        successes: int,
        trials: int,
        stop_err: float,
) -> Dict[str, float]:
    sr = float(successes) / float(trials) if trials > 0 else float("nan")
    ds = np.asarray(d_sign_list, dtype=float)
    st = np.asarray(steps_list, dtype=float)
    tm = np.asarray(times_list, dtype=float)
    succ_mask = ds <= float(stop_err)
    tm_succ = tm[succ_mask]
    out: Dict[str, float] = {
        "success_rate": float(sr),
        "mean_steps": float(np.mean(st)),
        "std_steps": float(np.std(st, ddof=1)) if st.size > 1 else 0.0,
        # Fair timing metric: only average successful trials.
        "mean_time_s": float(np.mean(tm_succ)) if tm_succ.size > 0 else 0.0,
        "std_time_s": float(np.std(tm_succ, ddof=1)) if tm_succ.size > 1 else 0.0,
        "mean_dist_sign": float(np.mean(ds)),
        "median_dist_sign": float(np.median(ds)),
        "max_dist_sign": float(np.max(ds)),
    }
    return out


def sweep_success_rate(
        *,
        solver_name: str,
        d: int,
        param_list: np.ndarray,
        trials_per_rate: int,
        trial_batch_size: int,
        passes: int,
        stop_err: float,
        power_iters: int,
        device: torch.device,
        dtype: torch.dtype,
        base_seed: Optional[int],
        out_csv: Path,
        out_fig: Optional[Path],
        no_stop_on_zero: bool,
        verbose: bool,
        omega_probe: float,
        owf_alpha_mode: str,
        owf_alpha_scale: float,
        owf_alpha_eff_max: Optional[float],
        owf_init_scale_mode: str,
        owf_verbose_debug: bool,
        owf_progress_every: int,
        owf_paper_alpha_mode: str,
        owf_paper_alpha: Optional[float],
) -> List[Dict[str, Any]]:
    grid = nd_grid_descending(param_list)
    if solver_name not in SOLVER_REGISTRY:
        raise KeyError(f"unknown solver {solver_name!r}; known: {sorted(SOLVER_REGISTRY)}")

    use_cuda_batched = device.type == "cuda" and solver_name in SOLVER_REGISTRY
    rows: List[Dict[str, Any]] = []

    for r_idx, nd_rate in enumerate(grid, start=1):
        if verbose:
            print(f"[Main2-SR] [{r_idx}/{len(grid)}] n/d={nd_rate:.4f} (n={int(np.floor(nd_rate * d))})")

        d_sign_all: List[float] = []
        steps_all: List[int] = []
        times_all: List[float] = []
        successes = 0
        processed = 0
        n_batches = (trials_per_rate + trial_batch_size - 1) // trial_batch_size

        for b_idx in range(n_batches):
            bs = min(trial_batch_size, trials_per_rate - processed)
            seed_off = (hash((nd_rate, d, base_seed, b_idx)) % (2**31)) if base_seed is None else int(
                base_seed + r_idx * 100_003 + b_idx * 1_009
            )
            if use_cuda_batched:
                pack = run_trial_batch_cuda(
                    solver_name=solver_name,
                    nd_rate=nd_rate,
                    d=d,
                    batch_size=bs,
                    passes=passes,
                    stop_err=stop_err,
                    device=device,
                    dtype=dtype,
                    seed_offset=seed_off,
                    power_iters=power_iters,
                    omega_probe=float(omega_probe),
                    owf_alpha_mode=str(owf_alpha_mode),
                    owf_alpha_scale=float(owf_alpha_scale),
                    owf_alpha_eff_max=owf_alpha_eff_max,
                    owf_init_scale_mode=str(owf_init_scale_mode),
                    owf_verbose_debug=bool(owf_verbose_debug),
                    owf_progress_every=int(owf_progress_every),
                    owf_paper_alpha_mode=str(owf_paper_alpha_mode),
                    owf_paper_alpha=owf_paper_alpha,
                )
                d_sign_all.extend(pack["d_sign_list"])
                steps_all.extend(pack["steps_list"])
                times_all.extend(pack["times_list"])
                successes += int(pack["successes"])
                processed += bs
            else:
                wall_batch = 0.0
                for j in range(bs):
                    pack = run_trial_single_cpu(
                        nd_rate=nd_rate,
                        d=d,
                        passes=passes,
                        stop_err=stop_err,
                        device=device,
                        dtype=dtype,
                        seed_val=seed_off + j,
                        power_iters=power_iters,
                    )
                    d_sign_all.extend(pack["d_sign_list"])
                    steps_all.extend(pack["steps_list"])
                    times_all.extend(pack["times_list"])
                    successes += int(pack["successes"])
                    wall_batch += float(pack["wall_batch"])
                processed += bs
                pack = {"wall_batch": wall_batch}
            if verbose:
                print(
                    f"  batch {b_idx + 1}/{n_batches} wall={pack['wall_batch']:.3f}s "
                    f"processed={processed}/{trials_per_rate} successes_so_far={successes}"
                )

        stats = aggregate_trial_stats(
            d_sign_list=d_sign_all,
            steps_list=steps_all,
            times_list=times_all,
            successes=successes,
            trials=trials_per_rate,
            stop_err=float(stop_err),
        )
        row = {
            "solver_name": solver_name,
            "d": int(d),
            "nd_rate": float(nd_rate),
            "trials": int(trials_per_rate),
            "successes": int(successes),
            **{k: float(v) for k, v in stats.items()},
        }
        rows.append(row)

        if verbose:
            print(
                f"  -> success {successes}/{trials_per_rate} ({stats['success_rate'] * 100:.1f}%), "
                f"mean_steps={stats['mean_steps']:.2f}, mean_time_s={stats['mean_time_s']:.4f}"
            )

        if successes == 0 and not no_stop_on_zero:
            tail = grid[r_idx:]
            for nd_rem in tail:
                rows.append(
                    success_rate_placeholder_row(
                        solver_name=solver_name,
                        d=int(d),
                        nd_rate=float(nd_rem),
                    )
                )
            if verbose:
                print(
                    f"[Main2-SR] successes==0 at n/d={nd_rate:.6g}: stopped sweep; "
                    f"appended {len(tail)} placeholder row(s) for remaining grid (metrics 0, trials=0)."
                )
            break

    save_success_stats_csv(rows, out_csv)
    if out_fig is not None and len(rows) > 0:
        plot_rows_to_fig(rows, out_fig)
        if verbose:
            print(f"[Main2-SR] figure saved: {out_fig}")
    return rows


def save_success_stats_csv(rows: List[Dict[str, Any]], csv_path: Path) -> Path:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "solver_name",
        "d",
        "nd_rate",
        "trials",
        "successes",
        "success_rate",
        "mean_steps",
        "std_steps",
        "mean_time_s",
        "std_time_s",
        "mean_dist_sign",
        "median_dist_sign",
        "max_dist_sign",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"[Main2-SR] csv saved: {csv_path}")
    return csv_path


def plot_rows_to_fig(rows: List[Dict[str, Any]], out_path: Path) -> None:
    rs = sorted(rows, key=lambda x: float(x["nd_rate"]))
    nd = np.array([float(r["nd_rate"]) for r in rs], dtype=float)
    p = np.array([float(r["success_rate"]) for r in rs], dtype=float)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.0, 2.8), dpi=150)
    ax.plot(nd, p, marker="o", linewidth=1.2, markersize=3.5)
    ax.set_xlabel(r"$n/d$")
    ax.set_ylabel("Success rate")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main(omega_probe_override: Optional[float] = None) -> None:
    verbose = not bool(QUIET)
    device = torch.device(str(DEVICE))
    dtype = torch.float64
    solver_name = str(SOLVER_NAME)
    omega_probe = float(omega_probe_override) if omega_probe_override is not None else float(OMEGA_PROBE)

    if solver_name in SOLVER_REGISTRY and device.type != "cuda":
        raise SystemExit(
            f"{solver_name} requires CUDA; set DEVICE = \"cuda\" "
            f"or use solver alg_orkm for CPU."
        )

    d_run = int(D)
    if bool(SMOKE):
        param_list = np.array([10.0], dtype=float)
        trials_per_rate = 1
        trial_batch_size = 1
        passes = 12
        d_run = min(d_run, 8)
    elif bool(QUICK_DEBUG):
        param_list = np.array([30.0, 25.0, 20.0], dtype=float)
        trials_per_rate = 4
        trial_batch_size = 4
        passes = int(PASSES)
    else:
        param_list = default_param_list()
        trials_per_rate = int(TRIALS_PER_RATE)
        trial_batch_size = int(TRIAL_BATCH_SIZE)
        passes = int(PASSES)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(str(OUT_DIR))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"sr_{solver_name}_d{d_run}_{stamp}"
    out_csv = out_dir / f"{stem}.csv"
    out_fig = None if bool(NO_SAVE_FIG) else out_dir / f"{stem}.pdf"

    grid = nd_grid_descending(param_list)
    owf_verbose_effective = bool(OWF_VERBOSE_DEBUG) or (
        bool(QUICK_DEBUG)
        and solver_name
        in ("alg_owf_cuda_success_rate_batched", "alg_owf_cuda_success_rate_batched")
    )
    if verbose:
        print("[Main2-SR] start (edit RUN CONFIG at top of this file)")
        print(f"[Main2-SR] solver={solver_name}")
        print(f"[Main2-SR] d={d_run}")
        print(f"[Main2-SR] nd_grid(desc)={grid[: min(8, len(grid))]}{'...' if len(grid) > 8 else ''} (len={len(grid)})")
        print(f"[Main2-SR] trials_per_rate={trials_per_rate}, trial_batch_size={trial_batch_size}")
        print(f"[Main2-SR] passes={passes}, stop_err={float(STOP_ERR)}")
        print(f"[Main2-SR] device={device}, dtype={dtype}")
        if solver_name == "alg_orkm_omega_cuda_success_rate_batched":
            print(f"[Main2-SR] ORKM_omega diagnostic: omega_probe={omega_probe}")
        if solver_name == "alg_owf_cuda_success_rate_batched":
            print(
                f"[Main2-SR] OWF config: alpha_mode={OWF_ALPHA_MODE}, "
                f"alpha_scale={OWF_ALPHA_SCALE}, alpha_eff_max={OWF_ALPHA_EFF_MAX}, "
                f"init_scale_mode={OWF_INIT_SCALE_MODE}, "
                f"verbose_debug_RUN_CONFIG={bool(OWF_VERBOSE_DEBUG)}, "
                f"verbose_debug_effective={owf_verbose_effective}, "
                f"progress_every={OWF_PROGRESS_EVERY}"
            )
        if solver_name == "alg_owf_cuda_success_rate_batched":
            print(
                f"[Main2-SR] OWF-paper config: alpha_mode={OWF_PAPER_ALPHA_MODE}, "
                f"alpha={OWF_PAPER_ALPHA}, "
                f"verbose_debug_RUN_CONFIG={bool(OWF_VERBOSE_DEBUG)}, "
                f"verbose_debug_effective={owf_verbose_effective}, "
                f"progress_every={OWF_PROGRESS_EVERY}"
            )
        if solver_name == "alg_owrkm_cuda_success_rate_batched":
            print("[Main2-SR] OWRKM: eta/weight_eps defaults from algorithms/algs/alg_owrkm.py (no script overrides)")

    t0 = time.perf_counter()
    sweep_success_rate(
        solver_name=solver_name,
        d=d_run,
        param_list=param_list,
        trials_per_rate=trials_per_rate,
        trial_batch_size=trial_batch_size,
        passes=passes,
        stop_err=float(STOP_ERR),
        power_iters=int(POWER_ITERS),
        device=device,
        dtype=dtype,
        base_seed=SEED,
        out_csv=out_csv,
        out_fig=out_fig,
        no_stop_on_zero=bool(NO_STOP_ON_ZERO),
        verbose=verbose,
        omega_probe=omega_probe,
        owf_alpha_mode=str(OWF_ALPHA_MODE),
        owf_alpha_scale=float(OWF_ALPHA_SCALE),
        owf_alpha_eff_max=OWF_ALPHA_EFF_MAX,
        owf_init_scale_mode=str(OWF_INIT_SCALE_MODE),
        owf_verbose_debug=owf_verbose_effective,
        owf_progress_every=int(OWF_PROGRESS_EVERY),
        owf_paper_alpha_mode=str(OWF_PAPER_ALPHA_MODE),
        owf_paper_alpha=OWF_PAPER_ALPHA,
    )
    if verbose:
        print(f"[Main2-SR] done wall={time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    _ap = argparse.ArgumentParser(
        description="Synthetic success-rate sweeps (main_2_sr). Optional flags override RUN CONFIG.",
    )
    _ap.add_argument(
        "--omega-probe",
        type=float,
        default=None,
        help=(
            "Fixed ORKM_omega row-step factor (diagnostic). Used only for "
            "alg_orkm_omega_cuda_success_rate_batched; default follows RUN CONFIG / constants."
        ),
    )
    _cli, _unknown = _ap.parse_known_args()
    main(omega_probe_override=_cli.omega_probe)
