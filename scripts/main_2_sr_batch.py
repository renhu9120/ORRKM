from __future__ import annotations

"""
Batch runner for ``scripts/main_2_sr.py`` success-rate experiments.

Edit ``# === BATCH RUN CONFIG`` only:
- Provide a list of parameter combos.
- For each combo, only specified keys are overridden in ``main_2_sr.py``.
- Any variable not listed keeps ``main_2_sr.py`` defaults.
"""

import importlib.util
from pathlib import Path
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAIN_2_SR_PATH = PROJECT_ROOT / "scripts" / "main_2_sr.py"

# Allowed override keys for each run item.
OVERRIDE_KEYS = {
    "SOLVER_NAME",
    "D",
    "TRIALS_PER_RATE",
    "TRIAL_BATCH_SIZE",
}


# =============================================================================
# === BATCH RUN CONFIG — edit here only =======================================
# =============================================================================
BATCH_RUNS: List[Dict[str, Any]] = [
    # {
    #     "SOLVER_NAME": "alg_orkm_cuda_success_rate_batched",
    #     "D": 64,
    #     "TRIALS_PER_RATE": 100,
    #     "TRIAL_BATCH_SIZE": 100,
    # },
    # {
    #     "SOLVER_NAME": "alg_orrkm_cuda_success_rate_batched",
    #     "D": 64,
    #     "TRIALS_PER_RATE": 100,
    #     "TRIAL_BATCH_SIZE": 100,
    # },
    # {
    #     "SOLVER_NAME": "alg_owf_cuda_success_rate_batched",
    #     "D": 64,
    #     "TRIALS_PER_RATE": 100,
    #     "TRIAL_BATCH_SIZE": 50,
    # },
    # {
    #     "SOLVER_NAME": "alg_cwf_cuda_success_rate_batched",
    #     "D": 64,
    #     "TRIALS_PER_RATE": 100,
    #     "TRIAL_BATCH_SIZE": 50,
    # },
    # {
    #     "SOLVER_NAME": "alg_orkm_cuda_success_rate_batched",
    #     "D": 100,
    #     "TRIALS_PER_RATE": 100,
    #     "TRIAL_BATCH_SIZE": 100,
    # },
    # {
    #     "SOLVER_NAME": "alg_orrkm_cuda_success_rate_batched",
    #     "D": 100,
    #     "TRIALS_PER_RATE": 100,
    #     "TRIAL_BATCH_SIZE": 100,
    # },
    {
        "SOLVER_NAME": "alg_owf_cuda_success_rate_batched",
        "D": 100,
        "TRIALS_PER_RATE": 100,
        "TRIAL_BATCH_SIZE": 50,
    },
    # {
    #     "SOLVER_NAME": "alg_cwf_cuda_success_rate_batched",
    #     "D": 100,
    #     "TRIALS_PER_RATE": 100,
    #     "TRIAL_BATCH_SIZE": 50,
    # },

]


def _load_main_2_sr_module():
    spec = importlib.util.spec_from_file_location("main_2_sr_module", str(MAIN_2_SR_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load module spec from {MAIN_2_SR_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _validate_run_item(item: Dict[str, Any], idx: int) -> None:
    unknown = set(item.keys()) - OVERRIDE_KEYS
    if unknown:
        raise ValueError(
            f"BATCH_RUNS[{idx}] has unsupported keys {sorted(unknown)}; "
            f"only {sorted(OVERRIDE_KEYS)} are allowed."
        )
    required = {"SOLVER_NAME", "D", "TRIALS_PER_RATE", "TRIAL_BATCH_SIZE"}
    missing = required - set(item.keys())
    if missing:
        raise ValueError(f"BATCH_RUNS[{idx}] missing required keys: {sorted(missing)}")


def _run_one(module: Any, item: Dict[str, Any], idx: int, total: int) -> None:
    # Snapshot defaults/current values in module, then restore after this run.
    backup = {k: getattr(module, k) for k in OVERRIDE_KEYS}
    try:
        for k, v in item.items():
            setattr(module, k, v)
        print(
            f"[Main2-SR-Batch] ({idx}/{total}) "
            f"SOLVER_NAME={item['SOLVER_NAME']}, D={item['D']}, "
            f"TRIALS_PER_RATE={item['TRIALS_PER_RATE']}, TRIAL_BATCH_SIZE={item['TRIAL_BATCH_SIZE']}"
        )
        module.main(omega_probe_override=None)
    finally:
        for k, v in backup.items():
            setattr(module, k, v)


def main() -> None:
    if len(BATCH_RUNS) == 0:
        print("[Main2-SR-Batch] BATCH_RUNS is empty; nothing to run.")
        return

    for i, item in enumerate(BATCH_RUNS, start=1):
        _validate_run_item(item, i - 1)

    module = _load_main_2_sr_module()
    total = len(BATCH_RUNS)
    print(f"[Main2-SR-Batch] start total_runs={total}")
    for i, item in enumerate(BATCH_RUNS, start=1):
        _run_one(module, item, i, total)
    print("[Main2-SR-Batch] all runs completed.")


if __name__ == "__main__":
    main()
