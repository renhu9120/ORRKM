# ORRKM: Octonion Phase Retrieval Algorithms

ORRKM is a research codebase for octonion-valued phase retrieval and related row-action / gradient algorithms.
The repository includes:

- Core octonion algebra utilities.
- Multiple reconstruction solvers (ORKM, ORRKM, CWF, OWF).
- Synthetic and real-image experiment scripts.
- Plotting and result-export helpers.

## Project Structure

- `core/`: octonion operations, inner products, signal utilities, whitening helpers.
- `algorithms/`: solver drivers, gradient loops, and initialization methods.
- `scripts/`: experiment entry points for convergence, success rate, and real-image benchmarks.
- `utils/`: plotting, image IO/metrics, and misc controls.
- `tests/`: minimal unit and smoke tests.

## Environment Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Quick Start

Run a synthetic multi-algorithm convergence comparison:

```bash
python scripts/main_1_multi_conv.py
```

Run success-rate experiments:

```bash
python scripts/main_2_sr.py
python scripts/main_2_sr_batch.py
```

Run real-image experiments:

```bash
python scripts/main_3_real_img_exp.py
python scripts/main_3_real_img_exp_batch.py
python scripts/main_3_real_img_exp_slice.py
```

Generated outputs are written under `output/` by default.

## Testing

```bash
pytest -q
```

## Reproducibility Notes

- Most drivers expose `seed` arguments and default to `torch.float64`.
- CUDA execution is used when available in selected scripts.
- Dataset and output folders are intentionally git-ignored.

## License

This project is licensed under the MIT License. See `LICENSE` for details.
