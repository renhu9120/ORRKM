"""
Real-image convergence curve (PSNR / SSIM vs iteration step).

- Dense checkpoints: steps 1..T_MAX (inclusive), no slice PNG export.
- Whole-image PSNR/SSIM each step (same pseudo-RGB + skimage convention as slice scripts).
- Checkpoints moved to CPU as float64 after each batch forward to reduce GPU residency
  of the aggregated trajectory dict (per-batch offload); dtype remains float64 end-to-end.
- No patch retry (clean single forward per patch batch).

Edit the configuration block at the top, then run:

    python scripts/main_4_img_convergence_curve.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
from matplotlib import pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from core.octonion_inner import intensity_measurements_batched, row_energy_batch
from core.octonion_ops import oct_array_norm
from core.octonion_sign import sign_aligned_estimate
from core.patch_whitening import prepare_x_true_batched, recover_from_whitened
from utils.utils_img import (
    apply_global_seed,
    aux_for_batch_index,
    compute_reconstruct_region,
    enumerate_patch_jobs,
    load_8band_image,
    patches8_to_x_true,
    pseudo_rgb_from_8bands,
    select_8_indices,
    x_true_to_patches8,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from algorithms.algs.alg_cwf import alg_cwf_cuda_slice
from algorithms.algs.alg_orkm import alg_orkm_cuda_slice
from algorithms.algs.alg_orrkm import alg_orrkm_cuda_slice
from algorithms.algs.alg_owf import alg_owf_cuda_slice
from algorithms.algs.alg_owrkm import alg_owrkm_cuda_slice

# ---------------------------------------------------------------------------
# Experiment configuration (edit here)
# ---------------------------------------------------------------------------
FOLDER = str(PROJECT_ROOT / "dataset" / "complete_ms_data" / "beads_ms" / "beads_ms")
OBJ_NAME_PREFIX = "beads"
DEVICE = "cuda"
OUT_DIR_BASE = str(PROJECT_ROOT / "output" / "real_img_exp_curve")

ALGORITHM_NAME = "alg_orkm_cuda_slice"

SIGNAL_MODE = "whitened"
PATCH_SIZE = 8
N_OVER_D = 20
POWER_ITERS = 20
WHITEN_EPS = 1e-10
RECONSTRUCT_RATIO = 1.0
PATCH_BATCH_SIZE = 128
SEED = None

T_MAX = 300

ALGORITHM_SLICE_REGISTRY: Dict[str, Callable[..., Tuple[torch.Tensor, Dict[str, Any]]]] = {
    "alg_orkm_cuda_slice": alg_orkm_cuda_slice,
    "alg_orrkm_cuda_slice": alg_orrkm_cuda_slice,
    "alg_owf_cuda_slice": alg_owf_cuda_slice,
    "alg_cwf_cuda_slice": alg_cwf_cuda_slice,
    "alg_owrkm_cuda_slice": alg_owrkm_cuda_slice,
}


def _short_algorithm_name(algorithm_name: str) -> str:
    s = str(algorithm_name)
    if s.startswith("alg_"):
        s = s[4:]
    for suf in ("_cuda_slice", "_cuda_batched", "_batched", "_cuda", "_slice"):
        if s.endswith(suf):
            s = s[: -len(suf)]
            break
    return s


def _safe_rel_l2(ref: torch.Tensor, rec: torch.Tensor) -> float:
    denom = float(oct_array_norm(ref).item())
    if denom <= 1e-30:
        return 0.0
    return float((oct_array_norm(ref - rec) / oct_array_norm(ref)).item())


def _assemble_region_rec_for_epoch(
        *,
        patch_jobs: List[Tuple[int, int, int, int, int]],
        patch_batch_size: int,
        S8_region_t: torch.Tensor,
        y0: int,
        x0: int,
        patch_size: int,
        signal_mode: str,
        whiten_eps: float,
        epoch: int,
        batch_ckpts: List[Dict[int, torch.Tensor]],
        log_prefix: str,
        verbose_metrics: bool,
) -> np.ndarray:
    """Assemble reconstructed 8-band region at a given 1-based epoch from CPU float64 checkpoints."""
    S8_region_rec = np.zeros(
        (8, int(S8_region_t.shape[1]), int(S8_region_t.shape[2])),
        dtype=np.float64,
    )
    proc_dist: List[float] = []
    proc_rel: List[float] = []
    raw_rel: List[float] = []

    P = len(patch_jobs)
    num_batches = (P + patch_batch_size - 1) // patch_batch_size
    if len(batch_ckpts) != num_batches:
        raise RuntimeError(f"internal batch_ckpts length mismatch: {len(batch_ckpts)} vs {num_batches}")

    dev = S8_region_t.device

    for b_idx in range(num_batches):
        sl = patch_jobs[b_idx * patch_batch_size: (b_idx + 1) * patch_batch_size]
        B = len(sl)
        patch8_batch = torch.stack(
            [
                S8_region_t[:, py0 - y0: py0 - y0 + patch_size, px0 - x0: px0 - x0 + patch_size]
                for _, _, _, py0, px0 in sl
            ],
            dim=0,
        )
        X_raw = torch.stack([patches8_to_x_true(patch8_batch[i]) for i in range(B)], dim=0)
        x_true_b, aux_b = prepare_x_true_batched(X_raw, mode=signal_mode, eps=whiten_eps)

        ck_map = batch_ckpts[b_idx]
        if int(epoch) not in ck_map:
            raise KeyError(f"missing checkpoint epoch={epoch} for batch={b_idx}")
        x_est_b = ck_map[int(epoch)]
        if x_est_b.dtype != torch.float64:
            raise RuntimeError(f"expected float64 checkpoints, got {x_est_b.dtype} at epoch={epoch}")
        if x_est_b.device != dev:
            x_est_b = x_est_b.to(device=dev, dtype=torch.float64, non_blocking=True)
        if x_est_b.shape != x_true_b.shape:
            raise RuntimeError(
                f"batched shape mismatch at epoch={epoch}: x_est {tuple(x_est_b.shape)} "
                f"vs x_true {tuple(x_true_b.shape)}"
            )

        for i in range(B):
            patch_index, gr, gc, py0, px0 = sl[i]
            _ = (patch_index, gr, gc)
            x_est_aligned = sign_aligned_estimate(x_true_b[i], x_est_b[i])
            aux_i = aux_for_batch_index(aux_b, i, signal_mode)
            x_rec_raw = recover_from_whitened(x_est_aligned, signal_mode, aux_i)
            x_ref_raw = X_raw[i]
            proc_dist.append(float(torch.linalg.norm(x_est_aligned - x_true_b[i]).item()))
            proc_rel.append(_safe_rel_l2(x_true_b[i], x_est_aligned))
            raw_rel.append(_safe_rel_l2(x_ref_raw, x_rec_raw))

            ly0 = int(py0 - y0)
            lx0 = int(px0 - x0)
            patch8_rec = x_true_to_patches8(x_rec_raw, patch_size).detach().cpu().numpy()
            S8_region_rec[:, ly0: ly0 + patch_size, lx0: lx0 + patch_size] = patch8_rec

    if verbose_metrics and proc_dist:
        print(
            f"{log_prefix} epoch={epoch:03d} patch-metrics "
            f"proc_dist_mean={float(np.mean(proc_dist)):.3e} "
            f"proc_rel_mean={float(np.mean(proc_rel)):.3e} "
            f"raw_rel_mean={float(np.mean(raw_rel)):.3e}"
        )

    return S8_region_rec


def _plot_curve(
        *,
        steps: np.ndarray,
        values: np.ndarray,
        ylabel: str,
        title: str,
        out_png: Path,
) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(6.0, 3.6), dpi=170)
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(steps, values, color="tab:blue", linewidth=1.2)
    ax.set_xlabel("step (1-based epoch)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def run_convergence_curve_experiment() -> None:
    if str(ALGORITHM_NAME) not in ALGORITHM_SLICE_REGISTRY:
        raise ValueError(
            f"unknown ALGORITHM_NAME={ALGORITHM_NAME!r}; known={sorted(ALGORITHM_SLICE_REGISTRY)}"
        )
    if SIGNAL_MODE != "whitened":
        raise ValueError("This experiment expects signal_mode='whitened'.")
    if int(T_MAX) < 1:
        raise ValueError("T_MAX must be >= 1")

    torch.set_default_dtype(torch.float64)

    scene_name = OBJ_NAME_PREFIX
    short_alg = _short_algorithm_name(ALGORITHM_NAME)
    run_tag = f"{scene_name}_{short_alg}_T{int(T_MAX)}"
    out_root = Path(OUT_DIR_BASE) / run_tag
    out_root.mkdir(parents=True, exist_ok=True)

    ck_steps = list(range(1, int(T_MAX) + 1))

    log0 = "[RealImgExp-ConvergenceCurve]"
    alg_slice_fn = ALGORITHM_SLICE_REGISTRY[str(ALGORITHM_NAME)]
    print(f"{log0} start | algorithm={ALGORITHM_NAME} T_MAX={T_MAX} steps=1..{T_MAX}")
    print(f"{log0} scene={scene_name} folder={FOLDER} out={out_root}")

    device_t = torch.device(DEVICE)
    dtype = torch.float64
    idx8 = select_8_indices()

    S8_full, _ = load_8band_image(FOLDER, OBJ_NAME_PREFIX)
    H, W = int(S8_full.shape[1]), int(S8_full.shape[2])
    y0, y1, x0, x1, gh_use, gw_use = compute_reconstruct_region(H, W, PATCH_SIZE, RECONSTRUCT_RATIO)
    patch_jobs = enumerate_patch_jobs(y0, y1, x0, x1, PATCH_SIZE)
    P = len(patch_jobs)
    if P == 0:
        raise RuntimeError("no patches to process")
    if PATCH_BATCH_SIZE < 1:
        raise ValueError("PATCH_BATCH_SIZE must be >= 1")

    apply_global_seed(SEED)

    d = PATCH_SIZE * PATCH_SIZE
    n = N_OVER_D * d
    A = torch.randn((n, d, 8), dtype=dtype, device=device_t)
    beta = row_energy_batch(A)

    S8_region_t = torch.as_tensor(S8_full, dtype=dtype, device=device_t)[:, y0:y1, x0:x1]

    S8_region_gt_raw = S8_full[:, y0:y1, x0:x1].copy()
    rgb_gt_raw = pseudo_rgb_from_8bands([S8_region_gt_raw[k] for k in range(8)], idx8)

    num_batches = (P + PATCH_BATCH_SIZE - 1) // PATCH_BATCH_SIZE
    batch_ckpts: List[Dict[int, torch.Tensor]] = []

    t0 = time.perf_counter()
    print(f"{log0} forward with dense checkpoints: batches={num_batches}, P={P}, device={DEVICE}")

    for b_idx in range(num_batches):
        t_b0 = time.perf_counter()
        sl = patch_jobs[b_idx * PATCH_BATCH_SIZE: (b_idx + 1) * PATCH_BATCH_SIZE]
        B = len(sl)

        patch8_batch = torch.stack(
            [
                S8_region_t[:, py0 - y0: py0 - y0 + PATCH_SIZE, px0 - x0: px0 - x0 + PATCH_SIZE]
                for _, _, _, py0, px0 in sl
            ],
            dim=0,
        )
        X_raw = torch.stack([patches8_to_x_true(patch8_batch[i]) for i in range(B)], dim=0)
        x_true_b, _aux_unused = prepare_x_true_batched(X_raw, mode=SIGNAL_MODE, eps=WHITEN_EPS)
        y_b = intensity_measurements_batched(A, x_true_b)

        x_final_b, info_b = alg_slice_fn(
            A=A,
            y=y_b,
            T=int(T_MAX),
            seed=None,
            power_iters=int(POWER_ITERS),
            beta=beta,
            verbose=False,
            checkpoint_steps=ck_steps,
        )
        if x_final_b.shape != x_true_b.shape:
            raise RuntimeError(
                f"batched shape mismatch: x_est {tuple(x_final_b.shape)} vs x_true {tuple(x_true_b.shape)}"
            )

        ck_map = info_b.get("slice_checkpoints")
        if not isinstance(ck_map, dict):
            raise RuntimeError("algorithm did not return slice_checkpoints dict")
        cpu_map: Dict[int, torch.Tensor] = {}
        for k, v in ck_map.items():
            t_cpu = v.detach().cpu()
            if t_cpu.dtype != torch.float64:
                raise RuntimeError(f"checkpoint step={k} dtype {t_cpu.dtype} != float64")
            cpu_map[int(k)] = t_cpu.clone()
        batch_ckpts.append(cpu_map)

        del info_b, ck_map, x_final_b
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

        dt_b = time.perf_counter() - t_b0
        print(f"{log0} batch {b_idx + 1}/{num_batches} done | patches={(b_idx + 1) * B}/{P} | wall={dt_b:.2f}s")

    wall_fwd = time.perf_counter() - t0
    print(f"{log0} all batches forward done wall={wall_fwd:.2f}s")

    steps_list: List[int] = []
    psnr_list: List[float] = []
    ssim_list: List[float] = []
    assemble_wall_list: List[float] = []

    t_curve0 = time.perf_counter()
    for ep in ck_steps:
        t_ep0 = time.perf_counter()
        S8_rec = _assemble_region_rec_for_epoch(
            patch_jobs=patch_jobs,
            patch_batch_size=PATCH_BATCH_SIZE,
            S8_region_t=S8_region_t,
            y0=y0,
            x0=x0,
            patch_size=PATCH_SIZE,
            signal_mode=SIGNAL_MODE,
            whiten_eps=WHITEN_EPS,
            epoch=int(ep),
            batch_ckpts=batch_ckpts,
            log_prefix=f"{log0} scene={scene_name}",
            verbose_metrics=(int(ep) == 1 or int(ep) == int(T_MAX) or int(ep) % 50 == 0),
        )
        rgb_rec = pseudo_rgb_from_8bands([S8_rec[k] for k in range(8)], idx8)
        psnr = float(peak_signal_noise_ratio(rgb_gt_raw, rgb_rec, data_range=1.0))
        ssim = float(structural_similarity(rgb_gt_raw, rgb_rec, data_range=1.0, channel_axis=-1))
        wall_ep = time.perf_counter() - t_ep0

        steps_list.append(int(ep))
        psnr_list.append(psnr)
        ssim_list.append(ssim)
        assemble_wall_list.append(wall_ep)

        if int(ep) == 1 or int(ep) == int(T_MAX) or int(ep) % 50 == 0:
            print(f"{log0} step={int(ep):03d} psnr={psnr:.4f} ssim={ssim:.4f} assemble_wall={wall_ep:.2f}s")

    wall_curve = time.perf_counter() - t_curve0
    print(f"{log0} curve evaluation wall={wall_curve:.2f}s")

    csv_path = out_root / "metrics_curve.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "psnr", "ssim", "assemble_wall_sec"])
        for s, p, m, aw in zip(steps_list, psnr_list, ssim_list, assemble_wall_list):
            w.writerow([s, f"{p:.8f}", f"{m:.8f}", f"{aw:.6f}"])

    steps_np = np.asarray(steps_list, dtype=np.float64)
    psnr_np = np.asarray(psnr_list, dtype=np.float64)
    ssim_np = np.asarray(ssim_list, dtype=np.float64)

    _plot_curve(
        steps=steps_np,
        values=psnr_np,
        ylabel="PSNR (dB)",
        title=f"{scene_name} | {short_alg} | PSNR vs step",
        out_png=out_root / "curve_psnr.png",
    )
    _plot_curve(
        steps=steps_np,
        values=ssim_np,
        ylabel="SSIM",
        title=f"{scene_name} | {short_alg} | SSIM vs step",
        out_png=out_root / "curve_ssim.png",
    )

    run_config: Dict[str, Any] = {
        "script": "main_4_img_convergence_curve.py",
        "run_tag": run_tag,
        "folder": FOLDER,
        "obj_name_prefix": OBJ_NAME_PREFIX,
        "algorithm_name": ALGORITHM_NAME,
        "T_MAX": int(T_MAX),
        "signal_mode": SIGNAL_MODE,
        "patch_size": PATCH_SIZE,
        "n_over_d": N_OVER_D,
        "power_iters": POWER_ITERS,
        "whiten_eps": WHITEN_EPS,
        "reconstruct_ratio": RECONSTRUCT_RATIO,
        "patch_batch_size": PATCH_BATCH_SIZE,
        "seed": SEED,
        "device": DEVICE,
        "dtype": "float64",
        "region": {"y0": y0, "y1": y1, "x0": x0, "x1": x1, "patches": P},
        "forward_wall_sec": wall_fwd,
        "curve_eval_wall_sec": wall_curve,
        "outputs": {
            "csv": str(csv_path),
            "psnr_plot": str(out_root / "curve_psnr.png"),
            "ssim_plot": str(out_root / "curve_ssim.png"),
        },
    }
    (out_root / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    print(f"{log0} wrote {csv_path}")
    print(f"{log0} wrote {out_root / 'curve_psnr.png'}")
    print(f"{log0} wrote {out_root / 'curve_ssim.png'}")
    print(f"{log0} wrote {out_root / 'run_config.json'}")
    print(f"{log0} done")


if __name__ == "__main__":
    run_convergence_curve_experiment()
