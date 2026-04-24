"""
Real-image slice experiment (paper-oriented), rebuilt from main_3_real_img_exp.py.

Core behavior:
1) Use patch-whitened measurements and exact raw-domain inverse recovery.
2) Run one shared random A for all patches.
3) Use alg_orkm_cuda_slice checkpoints to export reconstruction PNGs at SLICE_STEPS.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

from algorithms.algs.alg_orkm import alg_orkm_cuda_slice

# ---------------------------------------------------------------------------
# Explicit experiment configuration (edit here, PyCharm-friendly)
# ---------------------------------------------------------------------------
FOLDER = str(PROJECT_ROOT / "dataset" / "complete_ms_data" / "beads_ms" / "beads_ms")
OBJ_NAME_PREFIX = "beads"
DEVICE = "cuda"
OUT_DIR = str(PROJECT_ROOT / "output" / "real_img_exp_slice")

# Slice driver (checkpointed ORKM batched, shared-A trajectory).
ALGORITHM_NAME = "alg_orkm_cuda_slice"

SIGNAL_MODE = "whitened"
PATCH_SIZE = 8
N_OVER_D = 20
POWER_ITERS = 20
WHITEN_EPS = 1e-10
RECONSTRUCT_RATIO = 1.0
PATCH_BATCH_SIZE = 256
SEED = None  # keep random behavior by default

# ORKM epochs at which to snapshot reconstructions (1-based, must be <= max(SLICE_STEPS)).
SLICE_STEPS = [1, 30, 60, 90, 180, 300]


def _short_algorithm_name(algorithm_name: str) -> str:
    s = str(algorithm_name)
    if s.startswith("alg_"):
        s = s[4:]
    for suf in ("_cuda_slice", "_cuda_batched", "_batched", "_cuda", "_slice"):
        if s.endswith(suf):
            s = s[: -len(suf)]
            break
    return s


def _save_clean_image(rgb: np.ndarray, out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(4.8, 3.8), dpi=170)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(rgb)
    ax.axis("off")
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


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
        A: torch.Tensor,
        epoch: int,
        batch_ckpts: List[Dict[int, torch.Tensor]],
        log_prefix: str,
) -> np.ndarray:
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
        if x_est_b.shape != x_true_b.shape:
            raise RuntimeError(
                f"batched shape mismatch at epoch={epoch}: x_est {tuple(x_est_b.shape)} "
                f"vs x_true {tuple(x_true_b.shape)}"
            )

        for i in range(B):
            patch_index, gr, gc, py0, px0 = sl[i]
            _ = (patch_index, gr, gc)  # keep tuple schema explicit and stable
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

    if proc_dist:
        print(
            f"{log_prefix} epoch={epoch:03d} patch-metrics "
            f"proc_dist_mean={float(np.mean(proc_dist)):.3e} "
            f"proc_rel_mean={float(np.mean(proc_rel)):.3e} "
            f"raw_rel_mean={float(np.mean(raw_rel)):.3e}"
        )

    return S8_region_rec


def run_checkpoint_slice_experiment() -> None:
    if str(ALGORITHM_NAME) != "alg_orkm_cuda_slice":
        raise ValueError(
            "This script is wired for alg_orkm_cuda_slice only (checkpointed shared-A ORKM). "
            f"Got ALGORITHM_NAME={ALGORITHM_NAME!r}"
        )

    scene_name = OBJ_NAME_PREFIX
    out_root = Path(OUT_DIR)
    out_root.mkdir(parents=True, exist_ok=True)

    ck_steps = sorted({int(t) for t in SLICE_STEPS if int(t) > 0})
    if not ck_steps:
        raise ValueError("SLICE_STEPS must contain at least one positive integer")
    T_max = int(max(ck_steps))

    print("[RealImgExp-SliceRawInverse] start (checkpointed trajectory)")
    print(f"[RealImgExp-SliceRawInverse] scene={scene_name}")
    print(f"[RealImgExp-SliceRawInverse] folder={FOLDER}")
    print(f"[RealImgExp-SliceRawInverse] obj_name_prefix={OBJ_NAME_PREFIX}")
    print(f"[RealImgExp-SliceRawInverse] algorithm={ALGORITHM_NAME}")
    print(f"[RealImgExp-SliceRawInverse] checkpoint_epochs={ck_steps} T_max={T_max}")
    print(f"[RealImgExp-SliceRawInverse] device={DEVICE} dtype=torch.float64")

    device_t = torch.device(DEVICE)
    dtype = torch.float64
    idx8 = select_8_indices()
    short_alg = _short_algorithm_name(ALGORITHM_NAME)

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
    vmin = float(rgb_gt_raw.min())
    vmax = float(rgb_gt_raw.max())

    num_batches = (P + PATCH_BATCH_SIZE - 1) // PATCH_BATCH_SIZE
    batch_ckpts: List[Dict[int, torch.Tensor]] = []

    t0 = time.perf_counter()
    batch_times: List[float] = []
    processed = 0

    print(f"[RealImgExp-SliceRawInverse] forward ORKM with checkpoints: batches={num_batches}, P={P}")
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

        x_final_b, info_b = alg_orkm_cuda_slice(
            A=A,
            y=y_b,
            T=int(T_max),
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
            raise RuntimeError("alg_orkm_cuda_slice did not return slice_checkpoints dict")
        batch_ckpts.append({int(k): v for k, v in ck_map.items()})

        processed += B
        dt_b = time.perf_counter() - t_b0
        batch_times.append(dt_b)
        elapsed = time.perf_counter() - t0
        avg_bt = float(np.mean(batch_times))
        rem_batches = num_batches - (b_idx + 1)
        est_rem = avg_bt * rem_batches
        print(
            f"[RealImgExp-SliceRawInverse] ORKM batch {b_idx + 1}/{num_batches} done | "
            f"patches={processed}/{P} | elapsed={elapsed:.1f}s | "
            f"batch={dt_b:.2f}s avg_batch={avg_bt:.2f}s | est_rem={est_rem:.1f}s"
        )

    wall_fwd = time.perf_counter() - t0
    print(f"[RealImgExp-SliceRawInverse] ORKM forward done wall={wall_fwd:.2f}s")

    # Export per-epoch reconstructions.
    all_metrics: List[Dict[str, Any]] = []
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
            A=A,
            epoch=int(ep),
            batch_ckpts=batch_ckpts,
            log_prefix=f"[RealImgExp-SliceRawInverse scene={scene_name}]",
        )
        rgb_rec = pseudo_rgb_from_8bands([S8_rec[k] for k in range(8)], idx8)
        psnr = float(peak_signal_noise_ratio(rgb_gt_raw, rgb_rec, data_range=1.0))
        ssim = float(structural_similarity(rgb_gt_raw, rgb_rec, data_range=1.0, channel_axis=-1))

        denom = vmax - vmin + 1e-30
        disp_rec = np.clip((rgb_rec - vmin) / denom, 0.0, 1.0)

        psnr2 = f"{psnr:.2f}".replace(".", "p")
        ssim2 = f"{ssim:.2f}".replace(".", "p")
        png_name = f"rec_{scene_name}_{short_alg}_step_{int(ep):03d}_psnr_{psnr2}_ssim_{ssim2}.png"
        png_path = out_root / png_name
        _save_clean_image(disp_rec, png_path)

        wall_ep = time.perf_counter() - t_ep0
        print(
            f"[RealImgExp-SliceRawInverse] saved epoch={int(ep):03d} | psnr={psnr:.2f} ssim={ssim:.2f} "
            f"assemble_wall={wall_ep:.2f}s | {png_path}"
        )
        all_metrics.append(
            {
                "step": int(ep),
                "psnr": psnr,
                "ssim": ssim,
                "wall_time_sec": wall_ep,
                "png_path": str(png_path),
            }
        )

    print("[RealImgExp-SliceRawInverse] summary")
    for m in all_metrics:
        print(
            f"  epoch={m['step']:03d} psnr={m['psnr']:.2f} "
            f"ssim={m['ssim']:.2f} assemble_wall={m['wall_time_sec']:.2f}s"
        )
    print("[RealImgExp-SliceRawInverse] done")


if __name__ == "__main__":
    run_checkpoint_slice_experiment()
