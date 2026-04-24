from __future__ import annotations

from algorithms.algs.alg_owf import alg_owf_cuda_batched
from utils.utils_img import AlgorithmFn

"""Batch driver for ``scripts.main_3_real_img_exp.run_real_img_exp``."""

import csv
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

# Make sure project root is importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Email defaults (can still be overridden by real environment variables).
# Replace OWKM_EMAIL_PASSWORD with your SMTP authorization code.
os.environ.setdefault("OWKM_EMAIL_SENDER", "mosheng_88@163.com")
os.environ.setdefault("OWKM_EMAIL_PASSWORD", "GVfC8utuJiLPSc8G")
os.environ.setdefault("OWKM_EMAIL_RECIPIENT", "renhu@gbu.edu.cn")
os.environ.setdefault("OWKM_EMAIL_SMTP_HOST", "smtp.163.com")
os.environ.setdefault("OWKM_EMAIL_SMTP_PORT", "25")
os.environ.setdefault("OWKM_EMAIL_STARTTLS", "1")

import scripts.main_3_real_img_exp as exp_mod

from algorithms.algs.alg_cwf import alg_cwf_cuda_batched
from algorithms.algs.alg_orkm import alg_orkm_cuda_batched
from algorithms.algs.alg_orrkm import alg_orrkm_cuda_batched
from utils.utils_ctrl import send_progress_email_from_env


def _safe_scene_to_obj_prefix(scene: str) -> str:
    # Experiment script expects obj_name_prefix to build band file names: {prefix}_ms_{id:02d}.png.
    # For scenes like "balloons_ms", prefix becomes "balloons".
    if scene.endswith("_ms"):
        return scene[: -len("_ms")]
    return scene


def _compute_run_tag(*, scene: str, algorithm_name: str, params: Dict[str, Any]) -> str:
    # Deterministic identifier for a run (so we can resume/skip safely).
    payload = {
        "scene": scene,
        "algorithm_name": algorithm_name,
        "params": params,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    digest = hashlib.sha1(raw).hexdigest()[:16]
    scene_short = scene[:-3] if scene.endswith("_ms") else scene
    alg_short = algorithm_name
    if alg_short.endswith("_cuda_batched"):
        alg_short = alg_short[: -len("_cuda_batched")]
    if alg_short.startswith("alg_"):
        alg_short = alg_short[len("alg_"):]
    scene_short = scene_short.replace(os.sep, "_").replace(" ", "_")
    alg_short = alg_short.replace(os.sep, "_").replace(" ", "_")
    return f"{scene_short}_{alg_short}_{digest}"


def _latest_matching_npy(run_dir: Path, *, safe_alg: str) -> Optional[Path]:
    patterns = [
        f"*_{safe_alg}_*.npy",
        "*.npy",
        f"rec_{safe_alg}_*.npy",  # backward compatibility
    ]
    candidates = []
    for patt in patterns:
        candidates.extend(list(run_dir.glob(patt)))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _latest_matching_png(run_dir: Path, *, safe_alg: str) -> Optional[Path]:
    # Prefer reconstruction exports; gt_* are saved alongside for paper figures.
    preferred = sorted(
        run_dir.glob(f"rec_*_{safe_alg}_*.png"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if preferred:
        return preferred[0]

    patterns = [
        f"*_{safe_alg}_*.png",
        "*.png",
        f"rec_{safe_alg}_*.png",  # backward compatibility
    ]
    candidates: list[Path] = []
    for patt in patterns:
        for p in run_dir.glob(patt):
            name = p.name.lower()
            if name.startswith("gt_"):
                continue
            candidates.append(p)
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _load_summary_from_npy(npy_path: Path) -> Tuple[Dict[str, Any], np.ndarray]:
    data = np.load(str(npy_path), allow_pickle=True)
    # Experiment scripts use np.save(npy_path, { ... }, allow_pickle=True).
    # numpy may return an ndarray object when pickling a dict; handle both.
    if isinstance(data, np.ndarray) and data.shape == ():
        # 0-d array holding a dict
        data = data.item()
    if not isinstance(data, dict):
        raise TypeError(f"Unexpected npy payload type: {type(data)} for {npy_path}")
    summary = data.get("summary")
    if summary is None or not isinstance(summary, dict):
        raise KeyError(f"Missing 'summary' in {npy_path}")
    return summary, data


def _ensure_csv_header(csv_path: Path) -> None:
    if csv_path.exists():
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "run_tag",
                "scene",
                "algorithm_name",
                "signal_mode",
                "patch_size",
                "n_over_d",
                "passes",
                "power_iters",
                "whiten_eps",
                "reconstruct_ratio",
                "patch_batch_size",
                "seed",
                "psnr",
                "ssim",
                "wall_time_sec",
                "png_path",
                "npy_path",
            ]
        )


def _append_csv_row(csv_path: Path, row: Dict[str, Any]) -> None:
    _ensure_csv_header(csv_path)
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                row.get("run_tag"),
                row.get("scene"),
                row.get("algorithm_name"),
                row.get("signal_mode"),
                row.get("patch_size"),
                row.get("n_over_d"),
                row.get("passes"),
                row.get("power_iters"),
                row.get("whiten_eps"),
                row.get("reconstruct_ratio"),
                row.get("patch_batch_size"),
                row.get("seed"),
                row.get("psnr"),
                row.get("ssim"),
                row.get("wall_time_sec"),
                row.get("png_path"),
                row.get("npy_path"),
            ]
        )


def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=True, indent=2)


def _notify_scene_progress(
        *,
        scene: str,
        run_tag: str,
        status: str,
        summary_csv: Path,
        summary: Optional[Dict[str, Any]] = None,
        error_path: Optional[Path] = None,
) -> None:
    """Send short progress email after each scene finishes/resumes/errors."""
    parts = [f"scene={scene}", f"run_tag={run_tag}", f"status={status}"]
    if summary is not None:
        psnr = summary.get("psnr")
        ssim = summary.get("ssim")
        wall = summary.get("wall_time_sec")
        parts.extend([f"psnr={psnr}", f"ssim={ssim}", f"wall_time_sec={wall}"])
    if error_path is not None:
        parts.append(f"error={error_path}")
    body = "\n".join(parts)
    sent = send_progress_email_from_env(
        subject=f"[OWKM] {scene} {status}",
        body=body,
        attachment=str(summary_csv) if summary_csv.exists() else None,
    )
    if sent:
        print(f"[Batch] email sent: scene={scene} status={status}")
    else:
        print("[Batch] email skipped (set OWKM_EMAIL_SENDER/OWKM_EMAIL_PASSWORD/OWKM_EMAIL_RECIPIENT)")


def run_batch() -> None:
    # ---------------------------
    # Batch configuration
    # ---------------------------
    scenes = ["thread_spools_ms", "glass_tiles_ms", "fake_and_real_peppers_ms", "oil_painting_ms", "paints_ms",
              "pompoms_ms", "feathers_ms"]  # edit as needed
    # scenes = ["stuffed_toys_ms"]

    # Default algorithm follows the current experiment backend script choice.
    algorithm_name: str = "alg_owf_cuda_batched"
    algorithm_registry: Dict[str, AlgorithmFn] = {
        "alg_orkm_cuda_batched": alg_orkm_cuda_batched,
        "alg_orrkm_cuda_batched": alg_orrkm_cuda_batched,
        "alg_owrkm_cuda_batched": alg_owrkm_cuda_batched,
        "alg_cwf_cuda_batched": alg_cwf_cuda_batched,
        "alg_owf_cuda_batched": alg_owf_cuda_batched,
        "alg_owf_cuda_batched": alg_owf_cuda_batched,
    }

    # Keep these values aligned with patch-whitened raw-inverse defaults.
    params = {
        "signal_mode": "whitened",
        "patch_size": 8,
        "n_over_d": 20,
        "passes": 80,
        "power_iters": 20,
        "whiten_eps": 1e-10,
        "reconstruct_ratio": 0.25,
        "patch_batch_size": 64,
        "seed": None,
    }

    # Output structure:
    #   output/real_img_exp_patch_whitened_raw_inverse_batch/<run_tag>/
    #     {done.json,error.json,<obj>_<alg>_<MMDD_HHMMSS>.png,npy,...}
    batch_out_root = PROJECT_ROOT / "output" / "real_img_exp" / algorithm_name
    summary_csv = batch_out_root / "summary_all.csv"
    # Execution options for each run.
    device = "cuda"
    interactive_show = False
    save_png = True
    save_npy = True
    log_patches = False

    for scene in scenes:
        run_dir = None
        try:
            folder = str(PROJECT_ROOT / "dataset" / "complete_ms_data" / scene / scene)
            obj_name_prefix = _safe_scene_to_obj_prefix(scene)

            # Validate dataset availability early (fail fast per scene).
            folder_path = Path(folder)
            if not folder_path.is_dir():
                raise FileNotFoundError(f"dataset folder missing: {folder}")

            # We cannot perfectly validate all 8-band files without duplicating select_8_indices.
            # But we can validate the 8 band PNGs that experiment backend will load.
            idx8 = exp_mod.select_8_indices() if hasattr(exp_mod, "select_8_indices") else None
            if idx8 is None:
                raise RuntimeError("select_8_indices() not found on experiment module; cannot validate band files")
            missing = []
            for idx in idx8:
                band_id = int(idx) + 1  # utils uses 1-based band id in file names
                p = folder_path / f"{obj_name_prefix}_ms_{band_id:02d}.png"
                if not p.exists():
                    missing.append(str(p))
            if missing:
                raise FileNotFoundError(f"missing band file(s), first: {missing[0]}")

            run_tag = _compute_run_tag(scene=scene, algorithm_name=algorithm_name, params=params)
            run_dir = batch_out_root / run_tag
            run_dir.mkdir(parents=True, exist_ok=True)

            done_path = run_dir / "done.json"
            if done_path.exists():
                print(f"[Batch] skip (done exists): scene={scene} run_tag={run_tag}")
                continue

            safe_alg = algorithm_name.replace(os.sep, "_")
            if safe_alg.endswith("_cuda_batched"):
                safe_alg = safe_alg[: -len("_cuda_batched")]
            if safe_alg.startswith("alg_"):
                safe_alg = safe_alg[len("alg_"):]
            candidate_npy = _latest_matching_npy(run_dir, safe_alg=safe_alg)
            if candidate_npy is not None:
                # Attempt to resume from an existing npy even if done.json wasn't written.
                try:
                    summary, _payload = _load_summary_from_npy(candidate_npy)
                    png_path_obj = _latest_matching_png(run_dir, safe_alg=safe_alg)
                    png_path = str(png_path_obj) if png_path_obj is not None else None

                    done_obj = {
                        "scene": scene,
                        "algorithm_name": algorithm_name,
                        "params": params,
                        "run_tag": run_tag,
                        "resumed_from_npy": str(candidate_npy),
                        "summary": summary,
                    }
                    _write_json(done_path, done_obj)

                    row = {
                        "run_tag": run_tag,
                        "scene": scene,
                        "algorithm_name": algorithm_name,
                        **params,
                        "psnr": summary.get("psnr"),
                        "ssim": summary.get("ssim"),
                        "wall_time_sec": summary.get("wall_time_sec"),
                        "png_path": png_path,
                        "npy_path": str(candidate_npy),
                    }
                    _append_csv_row(summary_csv, row)
                    print(f"[Batch] resumed: scene={scene} run_tag={run_tag}")
                    _notify_scene_progress(
                        scene=scene,
                        run_tag=run_tag,
                        status="resumed",
                        summary_csv=summary_csv,
                        summary=summary,
                    )
                    continue
                except Exception:
                    # Corrupted or incomplete npy; fall through to rerun.
                    err_path = run_dir / "error.json"
                    _write_json(
                        err_path,
                        {
                            "scene": scene,
                            "stage": "resume_load_summary",
                            "algorithm_name": algorithm_name,
                            "params": params,
                            "npy_path": str(candidate_npy),
                            "exception": traceback.format_exc(),
                        },
                    )

            print(f"[Batch] running: scene={scene} run_tag={run_tag}")

            # Call backend in-process (keeps algorithm/parameter logic consistent).
            exp_mod.run_real_img_exp(
                folder=folder,
                obj_name_prefix=obj_name_prefix,
                device=device,
                out_dir=str(run_dir),
                algorithm_name=algorithm_name,
                algorithm_registry=algorithm_registry,
                signal_mode=params["signal_mode"],
                patch_size=int(params["patch_size"]),
                n_over_d=int(params["n_over_d"]),
                passes=int(params["passes"]),
                power_iters=int(params["power_iters"]),
                whiten_eps=float(params["whiten_eps"]),
                reconstruct_ratio=float(params["reconstruct_ratio"]),
                patch_batch_size=int(params["patch_batch_size"]),
                interactive_show=bool(interactive_show),
                save_npy=bool(save_npy),
                save_png=bool(save_png),
                log_patches=bool(log_patches),
                seed=params["seed"],
                log_prefix=f"[RealImgExp-Batch scene={scene}]",
                diagnostic_identity=False,
            )

            # After completion, load summary and write done.json.
            candidate_npy = _latest_matching_npy(run_dir, safe_alg=safe_alg)
            if candidate_npy is None:
                raise FileNotFoundError(f"No npy output found in {run_dir} for alg={algorithm_name}")

            summary, _payload = _load_summary_from_npy(candidate_npy)
            png_path_obj = _latest_matching_png(run_dir, safe_alg=safe_alg)
            png_path = str(png_path_obj) if png_path_obj is not None else None

            done_obj = {
                "scene": scene,
                "algorithm_name": algorithm_name,
                "params": params,
                "run_tag": run_tag,
                "summary": summary,
                "paths": {"png": png_path, "npy": str(candidate_npy)},
            }
            _write_json(done_path, done_obj)

            row = {
                "run_tag": run_tag,
                "scene": scene,
                "algorithm_name": algorithm_name,
                **params,
                "psnr": summary.get("psnr"),
                "ssim": summary.get("ssim"),
                "wall_time_sec": summary.get("wall_time_sec"),
                "png_path": png_path,
                "npy_path": str(candidate_npy),
            }
            _append_csv_row(summary_csv, row)

            print(f"[Batch] done: scene={scene} run_tag={run_tag}")
            _notify_scene_progress(
                scene=scene,
                run_tag=run_tag,
                status="done",
                summary_csv=summary_csv,
                summary=summary,
            )

        except Exception:
            if run_dir is None:
                run_dir = batch_out_root / "UNKNOWN_RUN_DIR"
            err_path = run_dir / "error.json"
            _write_json(
                err_path,
                {
                    "scene": scene,
                    "stage": "run_scene",
                    "algorithm_name": algorithm_name,
                    "params": params,
                    "exception": traceback.format_exc(),
                },
            )
            print(f"[Batch] ERROR: scene={scene} (see {err_path})")
            _notify_scene_progress(
                scene=scene,
                run_tag=run_dir.name,
                status="error",
                summary_csv=summary_csv,
                error_path=err_path,
            )
            # Failure strategy: continue next scene.
            continue

    print(f"[Batch] all scenes processed. summary_csv={summary_csv}")


if __name__ == "__main__":
    run_batch()
