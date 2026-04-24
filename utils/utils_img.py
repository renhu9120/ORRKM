"""
Shared hyperspectral (8-band) helpers for CAVE-style balloons experiments.

Kept separate from octonion algebra (`core/o_funcs.py`) because these are NumPy / IO utilities.
"""

from __future__ import annotations

from PIL import Image

"""
Shared real-image experiment helpers for scripts/main_3_real_img_exp_unified.py.

``scripts/main_3_real_img_exp.py`` is intentionally not modified; logic may duplicate
that file until a future refactor.
"""

import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
from matplotlib import pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from core.octonion_sign import sign_aligned_distance, sign_aligned_estimate
from core.octonion_inner import intensity_measurements_batched, intensity_measurements_explicit, row_energy_batch
from core.octonion_ops import oct_array_norm, normalize_oct_signal
from core.patch_whitening import prepare_x_true, recover_from_whitened
from core.patch_whitening import prepare_x_true_batched

AlgorithmFn = Callable[..., Tuple[torch.Tensor, Dict[str, Any]]]


def apply_global_seed(seed: int | None) -> None:
    if seed is None:
        return
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))


def robust_display_rgb(
        rgb: np.ndarray,
        *,
        p_low: float = 1.0,
        p_high: float = 99.0,
        gamma: float = 1.0,
) -> np.ndarray:
    """
    Robust pseudo-RGB display mapping.

    Uses per-channel percentile stretch to avoid washed-out look caused by
    global min-max scaling dominated by outliers.
    """
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f"rgb must be (H,W,3), got {rgb.shape}")
    if not (0.0 <= p_low < p_high <= 100.0):
        raise ValueError(f"invalid percentile range: ({p_low}, {p_high})")
    x = np.asarray(rgb, dtype=np.float64)
    lo = np.percentile(x, p_low, axis=(0, 1), keepdims=True)
    hi = np.percentile(x, p_high, axis=(0, 1), keepdims=True)
    y = (x - lo) / (hi - lo + 1e-30)
    y = np.clip(y, 0.0, 1.0)
    if gamma != 1.0:
        y = np.power(y, 1.0 / float(gamma))
    return y


def load_8band_image(folder: str, obj_name_prefix: str) -> Tuple[np.ndarray, List[int]]:
    """Return S8_full (8,H,W) float64 and band indices."""
    folder_path = Path(folder)
    if not folder_path.is_dir():
        raise FileNotFoundError(f"folder is not a directory: {folder}")
    idx8 = select_8_indices()
    paths = band_paths(str(folder_path), obj_name_prefix, idx8)
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"missing band file(s), first: {missing[0]}")
    bands = [read_png16_to_float64_01(p) for p in paths]
    shapes = {b.shape for b in bands}
    if len(shapes) != 1:
        raise ValueError(f"band shape mismatch: {shapes}")
    S8 = np.stack(bands, axis=0).astype(np.float64, copy=False)
    if S8.ndim != 3 or S8.shape[0] != 8:
        raise ValueError(f"expected (8,H,W), got {S8.shape}")
    return S8, idx8


def compute_reconstruct_region(
        H: int,
        W: int,
        patch_size: int,
        reconstruct_ratio: float,
) -> Tuple[int, int, int, int, int, int]:
    """
    Top-left region only. Returns y0, y1, x0, x1, gh_use, gw_use (patch grid counts).
    """
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")
    if H < patch_size or W < patch_size:
        raise ValueError(f"image (H,W)=({H},{W}) smaller than patch_size={patch_size}")
    h_use = int(np.floor(float(H) * float(reconstruct_ratio)))
    w_use = int(np.floor(float(W) * float(reconstruct_ratio)))
    h_use = max(patch_size, (h_use // patch_size) * patch_size)
    w_use = max(patch_size, (w_use // patch_size) * patch_size)
    h_use = min(h_use, (H // patch_size) * patch_size)
    w_use = min(w_use, (W // patch_size) * patch_size)
    if h_use < patch_size or w_use < patch_size:
        raise ValueError(f"reconstruct region collapsed: h_use={h_use}, w_use={w_use}")
    y0, x0 = 0, 0
    y1, x1 = h_use, w_use
    gh_use = h_use // patch_size
    gw_use = w_use // patch_size
    return y0, y1, x0, x1, gh_use, gw_use


def enumerate_patch_jobs(
        y0: int,
        y1: int,
        x0: int,
        x1: int,
        patch_size: int,
) -> List[Tuple[int, int, int, int, int]]:
    """
    Row-major patch grid in [y0,y1) x [x0,x1).

    Returns list of (patch_index, gr, gc, py0, px0) with pixel origins py0,px0.
    """
    if (y1 - y0) % patch_size != 0 or (x1 - x0) % patch_size != 0:
        raise ValueError("region size must be divisible by patch_size")
    gh = (y1 - y0) // patch_size
    gw = (x1 - x0) // patch_size
    jobs: List[Tuple[int, int, int, int, int]] = []
    idx = 0
    for gr in range(gh):
        for gc in range(gw):
            py0 = y0 + gr * patch_size
            px0 = x0 + gc * patch_size
            jobs.append((idx, gr, gc, py0, px0))
            idx += 1
    return jobs


def patches8_to_x_true(patch8: torch.Tensor) -> torch.Tensor:
    if patch8.ndim != 3 or patch8.shape[0] != 8:
        raise ValueError(f"patch8 must be (8,p,p), got {tuple(patch8.shape)}")
    p = int(patch8.shape[1])
    if patch8.shape[2] != p:
        raise ValueError(f"patch8 must be square, got {tuple(patch8.shape)}")
    return patch8.permute(1, 2, 0).contiguous().view(p * p, 8)


def x_true_to_patches8(x_true: torch.Tensor, patch_size: int) -> torch.Tensor:
    if x_true.ndim != 2 or x_true.shape[1] != 8:
        raise ValueError(f"x_true must be (d,8), got {tuple(x_true.shape)}")
    d = patch_size * patch_size
    if x_true.shape[0] != d:
        raise ValueError(f"x_true d mismatch: got {x_true.shape[0]}, expected {d}")
    return x_true.view(patch_size, patch_size, 8).permute(2, 0, 1).contiguous()


def aux_for_batch_index(aux_batch: dict, b: int, signal_mode: str) -> dict:
    if signal_mode == "raw":
        return {"mode": "raw"}
    if signal_mode == "normalized":
        return {"mode": "normalized", "Sigma_raw": aux_batch["Sigma_raw"][b]}
    if signal_mode == "whitened":
        return {
            "mode": "whitened",
            "W": aux_batch["W"][b],
            "Winv": aux_batch["Winv"][b],
            "raw_scale": aux_batch.get("raw_scale", None)[b] if aux_batch.get("raw_scale", None) is not None else None,
            "white_scale": aux_batch.get("white_scale", None)[b] if aux_batch.get("white_scale", None) is not None else None,
            "Sigma_raw": aux_batch["Sigma_raw"][b],
            "Sigma_white": aux_batch["Sigma_white"][b],
        }
    raise ValueError(signal_mode)


def process_patch_metrics_and_write(
        *,
        log_prefix: str,
        patch_index: int,
        gr: int,
        gc: int,
        py0: int,
        px0: int,
        patch_size: int,
        x_true: torch.Tensor,
        x_est: torch.Tensor,
        x_patch_raw: torch.Tensor,
        y: torch.Tensor,
        A: torch.Tensor,
        signal_mode: str,
        aux: dict,
        S8_region_gt_metric: np.ndarray,
        S8_region_rec: np.ndarray,
        log_patches: bool,
        patch_white_dist: List[float],
        patch_white_rel: List[float],
        patch_white_meas: List[float],
        patch_back_dist: List[float],
        patch_back_rel: List[float],
) -> None:
    x_est_sign_aligned = sign_aligned_estimate(x_true, x_est)
    dist_sign_w = float(sign_aligned_distance(x_true, x_est).item())
    rel_l2_w = float((oct_array_norm(x_true - x_est_sign_aligned) / oct_array_norm(x_true)).item())
    log_dist_w = float(np.log(max(dist_sign_w, 1e-300)))
    y_hat_w = intensity_measurements_explicit(A, x_est_sign_aligned)
    meas_rel_w = float((torch.linalg.norm(y_hat_w - y) / torch.linalg.norm(y)).item())
    x_rec_for_image = recover_from_whitened(x_est_sign_aligned, signal_mode, aux)
    if signal_mode == "whitened":
        x_ref_back = normalize_oct_signal(x_patch_raw)
        x_rec_back = normalize_oct_signal(x_rec_for_image)
    else:
        x_ref_back = x_true
        x_rec_back = x_rec_for_image
    patch8_gt_metric = x_true_to_patches8(x_ref_back, patch_size).detach().cpu().numpy()
    S8_region_gt_metric[:, py0 : py0 + patch_size, px0 : px0 + patch_size] = patch8_gt_metric
    x_rec_back_aligned = sign_aligned_estimate(x_ref_back, x_rec_back)
    dist_sign_b = float(sign_aligned_distance(x_ref_back, x_rec_back).item())
    rel_l2_b = float(
        (oct_array_norm(x_ref_back - x_rec_back_aligned) / oct_array_norm(x_ref_back)).item()
    )
    log_dist_b = float(np.log(max(dist_sign_b, 1e-300)))
    patch_white_dist.append(dist_sign_w)
    patch_white_rel.append(rel_l2_w)
    patch_white_meas.append(meas_rel_w)
    patch_back_dist.append(dist_sign_b)
    patch_back_rel.append(rel_l2_b)
    patch8_rec = x_true_to_patches8(x_rec_back_aligned, patch_size).detach().cpu().numpy()
    S8_region_rec[:, py0:py0 + patch_size, px0:px0 + patch_size] = patch8_rec
    if log_patches:
        print(
            f"{log_prefix} patch_index={patch_index:05d} (gr={gr},gc={gc})\n"
            f"  dist_sign_white={dist_sign_w:.6e}, log(dist_sign)={log_dist_w:.6e}, "
            f"white_rel_l2={rel_l2_w:.6e}, white_meas_rel={meas_rel_w:.6e}\n"
            f"  dist_sign_back={dist_sign_b:.6e}, log(dist_sign)={log_dist_b:.6e}, back_rel_l2={rel_l2_b:.6e}"
        )


def read_png16_to_float64_01(path: str) -> np.ndarray:
    """Read a single-band PNG as float64; uint16/uint8 mapped to approximately [0, 1]."""
    im = Image.open(path)
    arr = np.asarray(im)
    if arr.ndim != 2:
        raise ValueError(f"expect grayscale band image, got {arr.shape} for {path}")
    if arr.dtype == np.uint16:
        return arr.astype(np.float64) / 65535.0
    if arr.dtype == np.uint8:
        return arr.astype(np.float64) / 255.0
    mx = float(arr.max()) if arr.max() > 0 else 1.0
    return arr.astype(np.float64) / mx


def select_8_indices() -> List[int]:
    """Eight band indices (0..30); must stay aligned across experiments."""
    return torch.linspace(0, 30, steps=8).round().to(torch.long).tolist()


def idx_to_wavelength_nm(idx0: int) -> int:
    return 400 + 10 * int(idx0)


def pseudo_rgb_from_8bands(bands8: List[np.ndarray], idx8: List[int]) -> np.ndarray:
    """
    Pseudo-RGB by interpolating the eight hyperspectral bands at 450/550/650 nm.

    Output: ``(H, W, 3)`` float64 (not clipped).
    """
    wls = np.array([idx_to_wavelength_nm(i) for i in idx8], dtype=np.float64)
    order = np.argsort(wls)
    wl_sorted = wls[order]
    B_sorted = [bands8[i] for i in order]

    def interp_at(target_nm: float) -> np.ndarray:
        if target_nm <= wl_sorted[0]:
            return B_sorted[0]
        if target_nm >= wl_sorted[-1]:
            return B_sorted[-1]
        j = int(np.searchsorted(wl_sorted, target_nm))
        wl0, wl1 = float(wl_sorted[j - 1]), float(wl_sorted[j])
        t = (target_nm - wl0) / (wl1 - wl0)
        return (1.0 - t) * B_sorted[j - 1] + t * B_sorted[j]

    B = interp_at(450.0)
    G = interp_at(550.0)
    R = interp_at(650.0)
    return np.stack([R, G, B], axis=-1).astype(np.float64)


def band_paths(folder: str, obj_name_prefix: str, idx8: List[int]) -> List[str]:
    """PNG paths for the eight selected bands (1-based file index = idx + 1)."""
    paths = []
    for idx in idx8:
        band_id = idx + 1
        paths.append(os.path.join(folder, f"{obj_name_prefix}_ms_{band_id:02d}.png"))
    return paths



