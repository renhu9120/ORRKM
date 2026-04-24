"""
Patch-whitened real-image experiment with exact raw-domain inverse recovery.

Compared to unified baseline:
1) GT display/metrics use raw region directly.
2) No patch-wise normalize in raw/back domain.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from matplotlib import pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from core.octonion_inner import intensity_measurements_batched, intensity_measurements_explicit, row_energy_batch
from core.octonion_ops import oct_array_norm
from core.octonion_sign import sign_aligned_distance, sign_aligned_estimate
from core.patch_whitening import prepare_x_true_batched, recover_from_whitened
from utils.utils_img import (
    AlgorithmFn,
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

from algorithms.algs.alg_cwf import alg_cwf_cuda_batched
from algorithms.algs.alg_orkm import alg_orkm_cuda_batched
from algorithms.algs.alg_orrkm import alg_orrkm_cuda_batched
# ---------------------------------------------------------------------------
# Explicit experiment configuration (edit here)
# ---------------------------------------------------------------------------
FOLDER = os.path.join(str(PROJECT_ROOT), "dataset", "complete_ms_data", "balloons_ms", "balloons_ms")
OBJ_NAME_PREFIX = "balloons"
DEVICE = "cuda"
OUT_DIR = str(PROJECT_ROOT / "output" / "real_img_exp")

ALGORITHM_NAME = "alg_cwf_cuda_batched"

SIGNAL_MODE = "whitened"
PATCH_SIZE = 8
N_OVER_D = 20
PASSES = 8
POWER_ITERS = 20
WHITEN_EPS = 1e-10
RECONSTRUCT_RATIO = 0.25
PATCH_BATCH_SIZE = 128

INTERACTIVE_SHOW = True
SAVE_NPY = False
SAVE_PNG = True
LOG_PATCHES = False
SEED = None
DIAGNOSTIC_IDENTITY = False

ALGORITHM_REGISTRY: Dict[str, AlgorithmFn] = {
    "alg_orkm_cuda_batched": alg_orkm_cuda_batched,
    "alg_orrkm_cuda_batched": alg_orrkm_cuda_batched,
    "alg_owrkm_cuda_batched": alg_owrkm_cuda_batched,
    "alg_cwf_cuda_batched": alg_cwf_cuda_batched,
    "alg_owf_cuda_batched": alg_owf_cuda_batched,
}


def _safe_rel_l2(ref: torch.Tensor, rec: torch.Tensor) -> float:
    denom = float(oct_array_norm(ref).item())
    if denom <= 1e-30:
        return 0.0
    return float((oct_array_norm(ref - rec) / oct_array_norm(ref)).item())


def process_patch_metrics_and_write_raw_inverse(
    *,
    log_prefix: str,
    patch_index: int,
    gr: int,
    gc: int,
    py0: int,
    px0: int,
    y0: int,
    x0: int,
    patch_size: int,
    x_true: torch.Tensor,
    x_est: torch.Tensor,
    x_patch_raw: torch.Tensor,
    y: torch.Tensor,
    A: torch.Tensor,
    aux: dict,
    signal_mode: str,
    S8_region_rec: np.ndarray,
    log_patches: bool,
    patch_proc_dist: List[float],
    patch_proc_rel: List[float],
    patch_proc_meas: List[float],
    patch_raw_rel: List[float],
) -> None:
    x_est_aligned = sign_aligned_estimate(x_true, x_est)
    proc_dist = float(sign_aligned_distance(x_true, x_est).item())
    proc_rel = _safe_rel_l2(x_true, x_est_aligned)
    y_hat = intensity_measurements_explicit(A, x_est_aligned)
    proc_meas = float((torch.linalg.norm(y_hat - y) / torch.linalg.norm(y)).item())

    if signal_mode != "whitened":
        raise ValueError(f"expected signal_mode='whitened', got {signal_mode!r}")
    x_rec_raw = recover_from_whitened(x_est_aligned, signal_mode, aux)
    x_ref_raw = x_patch_raw
    raw_rel = _safe_rel_l2(x_ref_raw, x_rec_raw)

    ly0 = int(py0 - y0)
    lx0 = int(px0 - x0)
    patch8_rec = x_true_to_patches8(x_rec_raw, patch_size).detach().cpu().numpy()
    S8_region_rec[:, ly0 : ly0 + patch_size, lx0 : lx0 + patch_size] = patch8_rec

    patch_proc_dist.append(proc_dist)
    patch_proc_rel.append(proc_rel)
    patch_proc_meas.append(proc_meas)
    patch_raw_rel.append(raw_rel)

    if log_patches:
        print(
            f"{log_prefix} patch_index={patch_index:05d} (gr={gr},gc={gc}) "
            f"proc_dist_sign={proc_dist:.6e}, proc_rel_l2={proc_rel:.6e}, "
            f"proc_meas_rel={proc_meas:.6e}, raw_rel_l2={raw_rel:.6e}"
        )


def _stats(x: List[float], name: str) -> Dict[str, float]:
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        raise RuntimeError(f"empty metrics for {name}")
    return {
        f"{name}_mean": float(np.mean(arr)),
        f"{name}_median": float(np.median(arr)),
        f"{name}_max": float(np.max(arr)),
    }


def run_real_img_exp(
    *,
    folder: str,
    obj_name_prefix: str,
    device: str,
    out_dir: str,
    algorithm_name: str,
    algorithm_registry: Dict[str, AlgorithmFn],
    signal_mode: str,
    patch_size: int,
    n_over_d: int,
    passes: int,
    power_iters: int,
    whiten_eps: float,
    reconstruct_ratio: float,
    patch_batch_size: int,
    interactive_show: bool,
    save_npy: bool,
    save_png: bool,
    log_patches: bool,
    seed: int | None,
    diagnostic_identity: bool,
    log_prefix: str = "[RealImgExp-PatchWhitenedRawInverse]",
) -> None:
    if algorithm_name not in algorithm_registry:
        raise KeyError(f"unknown algorithm_name={algorithm_name!r}; known: {sorted(algorithm_registry)}")
    if not str(algorithm_name).endswith("_batched"):
        raise ValueError("This experiment expects *_batched algorithms.")
    if signal_mode != "whitened":
        raise ValueError("This experiment expects signal_mode='whitened'.")

    alg_fn = algorithm_registry[algorithm_name]
    device_t = torch.device(device)
    dtype = torch.float64
    idx8 = select_8_indices()

    print(f"{log_prefix} start")
    print(f"{log_prefix} algorithm={algorithm_name} signal_mode={signal_mode} diagnostic_identity={diagnostic_identity}")

    S8_full, _ = load_8band_image(folder, obj_name_prefix)
    H, W = int(S8_full.shape[1]), int(S8_full.shape[2])
    y0, y1, x0, x1, gh_use, gw_use = compute_reconstruct_region(H, W, patch_size, reconstruct_ratio)
    patch_jobs = enumerate_patch_jobs(y0, y1, x0, x1, patch_size)
    P = len(patch_jobs)
    if P == 0:
        raise RuntimeError("no patches to process")

    print(f"{log_prefix} image(H,W)=({H},{W}) region=[{y0}:{y1},{x0}:{x1}) grid=({gh_use},{gw_use}) P={P}")

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    time_tag = time.strftime("%m%d_%H%M%S", time.localtime())
    safe_alg = algorithm_name.replace(os.sep, "_")
    if safe_alg.endswith("_cuda_batched"):
        safe_alg = safe_alg[: -len("_cuda_batched")]
    if safe_alg.startswith("alg_"):
        safe_alg = safe_alg[len("alg_") :]
    safe_obj = obj_name_prefix.replace(os.sep, "_").replace(" ", "_")

    apply_global_seed(seed)

    d = patch_size * patch_size
    n = n_over_d * d
    A = torch.randn((n, d, 8), dtype=dtype, device=device_t)
    beta = row_energy_batch(A)

    S8_region_gt = S8_full[:, y0:y1, x0:x1].copy()
    S8_region_rec = np.zeros_like(S8_region_gt, dtype=np.float64)
    S8_region_t = torch.as_tensor(S8_full, dtype=dtype, device=device_t)[:, y0:y1, x0:x1]

    patch_proc_dist: List[float] = []
    patch_proc_rel: List[float] = []
    patch_proc_meas: List[float] = []
    patch_raw_rel: List[float] = []

    t0 = time.perf_counter()
    num_batches = (P + patch_batch_size - 1) // patch_batch_size
    processed = 0
    batch_times: List[float] = []

    for b_idx in range(num_batches):
        tb0 = time.perf_counter()
        sl = patch_jobs[b_idx * patch_batch_size : (b_idx + 1) * patch_batch_size]
        B = len(sl)

        patch8_batch = torch.stack(
            [S8_region_t[:, py0 - y0 : py0 - y0 + patch_size, px0 - x0 : px0 - x0 + patch_size] for _, _, _, py0, px0 in sl],
            dim=0,
        )
        X_raw = torch.stack([patches8_to_x_true(patch8_batch[i]) for i in range(B)], dim=0)
        x_true_b, aux_b = prepare_x_true_batched(X_raw, mode=signal_mode, eps=whiten_eps)
        y_b = intensity_measurements_batched(A, x_true_b)

        if diagnostic_identity:
            x_est_b = x_true_b.detach().clone()
        else:
            x_est_b, _ = alg_fn(
                A=A,
                y=y_b,
                T=int(passes),
                seed=None,
                power_iters=int(power_iters),
                beta=beta,
                verbose=False,
            )
        if x_est_b.shape != x_true_b.shape:
            raise RuntimeError(f"batched shape mismatch: x_est {tuple(x_est_b.shape)} vs x_true {tuple(x_true_b.shape)}")

        for i in range(B):
            patch_index, gr, gc, py0, px0 = sl[i]
            process_patch_metrics_and_write_raw_inverse(
                log_prefix=log_prefix,
                patch_index=patch_index,
                gr=gr,
                gc=gc,
                py0=py0,
                px0=px0,
                y0=y0,
                x0=x0,
                patch_size=patch_size,
                x_true=x_true_b[i],
                x_est=x_est_b[i],
                x_patch_raw=X_raw[i],
                y=y_b[i],
                A=A,
                aux=aux_for_batch_index(aux_b, i, signal_mode),
                signal_mode=signal_mode,
                S8_region_rec=S8_region_rec,
                log_patches=log_patches,
                patch_proc_dist=patch_proc_dist,
                patch_proc_rel=patch_proc_rel,
                patch_proc_meas=patch_proc_meas,
                patch_raw_rel=patch_raw_rel,
            )

        processed += B
        tb1 = time.perf_counter()
        dt_b = tb1 - tb0
        batch_times.append(dt_b)
        elapsed = tb1 - t0
        avg_bt = float(np.mean(batch_times))
        rem = (num_batches - (b_idx + 1)) * avg_bt
        print(
            f"{log_prefix} batch {b_idx + 1}/{num_batches} done\n"
            f"  patches processed = {processed}/{P}\n"
            f"  elapsed = {elapsed:.2f}s\n"
            f"  batch_time = {dt_b:.2f}s, avg_batch_time = {avg_bt:.2f}s\n"
            f"  est_remaining ~ {rem:.1f}s"
        )

    wall = time.perf_counter() - t0

    rgb_gt_raw = pseudo_rgb_from_8bands([S8_region_gt[k] for k in range(8)], idx8)
    rgb_rec = pseudo_rgb_from_8bands([S8_region_rec[k] for k in range(8)], idx8)
    psnr = float(peak_signal_noise_ratio(rgb_gt_raw, rgb_rec, data_range=1.0))
    ssim = float(structural_similarity(rgb_gt_raw, rgb_rec, data_range=1.0, channel_axis=-1))

    vmin = float(rgb_gt_raw.min())
    vmax = float(rgb_gt_raw.max())
    denom = vmax - vmin + 1e-30
    disp_gt = np.clip((rgb_gt_raw - vmin) / denom, 0.0, 1.0)
    disp_rec = np.clip((rgb_rec - vmin) / denom, 0.0, 1.0)

    png_name_rec = f"rec_{safe_obj}_{safe_alg}_{time_tag}.png"
    png_name_gt = f"gt_{safe_obj}_{safe_alg}_{time_tag}.png"
    png_path_rec = out_root / png_name_rec
    png_path_gt = out_root / png_name_gt
    npy_path = out_root / f"{safe_obj}_{safe_alg}_{time_tag}.npy"

    summary: Dict[str, Any] = {
        "folder": folder,
        "obj_name_prefix": obj_name_prefix,
        "device": str(device_t),
        "algorithm_name": algorithm_name,
        "diagnostic_identity": bool(diagnostic_identity),
        "signal_mode": signal_mode,
        "patch_size": patch_size,
        "n_over_d": n_over_d,
        "passes": passes,
        "power_iters": power_iters,
        "whiten_eps": whiten_eps,
        "reconstruct_ratio": reconstruct_ratio,
        "patch_batch_size": patch_batch_size,
        "seed": seed,
        "H": H,
        "W": W,
        "region": {"y0": y0, "y1": y1, "x0": x0, "x1": x1, "P": P},
        "wall_time_sec": wall,
        "psnr": psnr,
        "ssim": ssim,
    }
    summary.update(_stats(patch_proc_dist, "proc_dist"))
    summary.update(_stats(patch_proc_meas, "proc_meas_rel"))
    summary.update(_stats(patch_proc_rel, "proc_rel_l2"))
    summary.update(_stats(patch_raw_rel, "raw_rel_l2"))
    summary["bad_patch_counts"] = {
        "count_proc_dist_gt_1e_3": int(np.sum(np.asarray(patch_proc_dist) > 1e-3)),
        "count_proc_dist_gt_1e_2": int(np.sum(np.asarray(patch_proc_dist) > 1e-2)),
        "count_proc_dist_gt_1e_1": int(np.sum(np.asarray(patch_proc_dist) > 1e-1)),
        "count_raw_rel_gt_1e_2": int(np.sum(np.asarray(patch_raw_rel) > 1e-2)),
        "count_raw_rel_gt_1e_1": int(np.sum(np.asarray(patch_raw_rel) > 1e-1)),
        "count_raw_rel_gt_1": int(np.sum(np.asarray(patch_raw_rel) > 1.0)),
    }
    summary["paths"] = {
        "png": str(png_path_rec) if save_png else None,
        "png_gt": str(png_path_gt) if save_png else None,
        "npy": str(npy_path) if save_npy else None,
    }

    print(f"{log_prefix} done")
    print(f"{log_prefix} wall_time_sec={wall:.2f}")
    print(f"{log_prefix} total_patches={P}")
    print(
        f"{log_prefix} proc_domain dist_sign: mean={summary['proc_dist_mean']:.6e}, "
        f"median={summary['proc_dist_median']:.6e}, max={summary['proc_dist_max']:.6e}"
    )
    print(
        f"{log_prefix} proc_domain meas_rel: mean={summary['proc_meas_rel_mean']:.6e}, "
        f"median={summary['proc_meas_rel_median']:.6e}, max={summary['proc_meas_rel_max']:.6e}"
    )
    print(
        f"{log_prefix} proc_domain rel_l2: mean={summary['proc_rel_l2_mean']:.6e}, "
        f"median={summary['proc_rel_l2_median']:.6e}, max={summary['proc_rel_l2_max']:.6e}"
    )
    print(
        f"{log_prefix} raw_domain rel_l2: mean={summary['raw_rel_l2_mean']:.6e}, "
        f"median={summary['raw_rel_l2_median']:.6e}, max={summary['raw_rel_l2_max']:.6e}"
    )
    print(f"{log_prefix} region Raw-GT pseudo-RGB: PSNR={psnr:.3f}, SSIM={ssim:.6f}")
    bp = summary["bad_patch_counts"]
    print(f"{log_prefix} bad patch counts:")
    print(
        f"  proc_dist > 1e-3: {bp['count_proc_dist_gt_1e_3']}, "
        f"> 1e-2: {bp['count_proc_dist_gt_1e_2']}, > 1e-1: {bp['count_proc_dist_gt_1e_1']}"
    )
    print(
        f"  raw_rel_l2 > 1e-2: {bp['count_raw_rel_gt_1e_2']}, "
        f"> 1e-1: {bp['count_raw_rel_gt_1e_1']}, > 1: {bp['count_raw_rel_gt_1']}"
    )

    if save_png:
        for disp_arr, out_path in (
            (disp_rec, png_path_rec),
            (disp_gt, png_path_gt),
        ):
            fig_save = plt.figure(figsize=(4.6, 4.6), dpi=170)
            ax_save = fig_save.add_axes([0.0, 0.0, 1.0, 1.0])
            ax_save.imshow(disp_arr)
            ax_save.axis("off")
            fig_save.savefig(out_path, bbox_inches="tight", pad_inches=0.0)
            plt.close(fig_save)

    if save_npy:
        np.save(
            npy_path,
            {
                "rgb_gt_raw": rgb_gt_raw,
                "rgb_rec": rgb_rec,
                "S8_gt_region_raw": S8_region_gt,
                "S8_rec_region": S8_region_rec,
                "summary": summary,
            },
            allow_pickle=True,
        )

    if save_png:
        print(f"{log_prefix} saved png (recon): {png_path_rec}")
        print(f"{log_prefix} saved png (gt): {png_path_gt}")
    if save_npy:
        print(f"{log_prefix} saved npy: {npy_path}")

    if interactive_show:
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=160)
        axes[0].imshow(disp_gt)
        axes[0].axis("off")
        axes[1].imshow(disp_rec)
        axes[1].axis("off")
        plt.tight_layout()
        print(f"{log_prefix} showing Raw GT vs recon preview (close window to continue)...")
        plt.show(block=True)
        plt.close(fig)


if __name__ == "__main__":
    run_real_img_exp(
        folder=FOLDER,
        obj_name_prefix=OBJ_NAME_PREFIX,
        device=DEVICE,
        out_dir=OUT_DIR,
        algorithm_name=ALGORITHM_NAME,
        algorithm_registry=ALGORITHM_REGISTRY,
        signal_mode=SIGNAL_MODE,
        patch_size=PATCH_SIZE,
        n_over_d=N_OVER_D,
        passes=PASSES,
        power_iters=POWER_ITERS,
        whiten_eps=WHITEN_EPS,
        reconstruct_ratio=RECONSTRUCT_RATIO,
        patch_batch_size=PATCH_BATCH_SIZE,
        interactive_show=INTERACTIVE_SHOW,
        save_npy=SAVE_NPY,
        save_png=SAVE_PNG,
        log_patches=LOG_PATCHES,
        seed=SEED,
        diagnostic_identity=DIAGNOSTIC_IDENTITY,
    )
