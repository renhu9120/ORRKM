from __future__ import annotations

"""
Overlay convergence curves from several pre-exported CSV files (same layout as
``main_1_multi_conv`` archives: ``epoch``, ``ln_dist_sign``, …). The merged export is a
**wide** table: one ``epoch`` column plus one column per algorithm (``<label>_ln_dist_sign``).

Edit ``CONV_CURV_LIST`` and ``# === RUN CONFIG`` below. Paths resolve relative to
``PROJECT_ROOT`` when not absolute.

Set ``T`` to an integer to plot only rows with ``epoch <= T`` (after sorting) for **every**
series, so all curves share the same horizontal extent. Use ``T = None`` for the full CSV.

Adjust ``LEGEND_*`` constants for legend position and typography (passed to ``plt.legend``).

Run:
    python scripts/main_1_multi_plt.py
"""

import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.utils_plt import plot_conv_curvs

SeriesRow = Dict[str, Any]


def _resolve_csv_path(p: str | Path) -> Path:
    path = Path(p)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _load_conv_curve_csv(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load ``epoch`` (x) and ``ln_dist_sign`` (y). Rows with non-finite ``ln_dist_sign`` are dropped.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    required = {"epoch", "ln_dist_sign"}
    xs: list[float] = []
    ys: list[float] = []

    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"{csv_path}: expected columns including {sorted(required)}, got {reader.fieldnames!r}"
            )
        for row in reader:
            try:
                ep = float(row["epoch"])
                lv = float(row["ln_dist_sign"])
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"{csv_path}: bad numeric row {row!r}") from e
            if not np.isfinite(lv):
                continue
            xs.append(ep)
            ys.append(lv)

    if not xs:
        raise ValueError(f"{csv_path}: no rows with finite ln_dist_sign")

    order = np.argsort(np.asarray(xs, dtype=float))
    x_arr = np.asarray(xs, dtype=float)[order]
    y_arr = np.asarray(ys, dtype=float)[order]
    return x_arr, y_arr


def _truncate_to_max_epoch(x_arr: np.ndarray, y_arr: np.ndarray, t_max: int) -> Tuple[np.ndarray, np.ndarray]:
    """Keep points with ``epoch <= t_max`` (inclusive). Requires sorted ``x_arr``."""
    if t_max < 0:
        raise ValueError(f"T must be non-negative, got {t_max}")
    mask = x_arr <= float(t_max)
    x_out = x_arr[mask]
    y_out = y_arr[mask]
    if x_out.size == 0:
        raise ValueError(f"no points with epoch <= {t_max}; check T vs CSV epoch range")
    return x_out, y_out


def _header_slug(label: str, used: set[str]) -> str:
    """Build a unique CSV header fragment from a plot label."""
    base = str(label).strip().replace("/", "_").replace("\\", "_") or "series"
    h = f"{base}_ln_dist_sign"
    j = 1
    out = h
    while out in used:
        out = f"{base}_{j}_ln_dist_sign"
        j += 1
    used.add(out)
    return out


def _export_overlay_csv_wide(*, out_stem: Path, data_series: List[Dict[str, Any]]) -> Path:
    """
    Wide table: first column ``epoch`` (union over series, sorted), then one column per
    algorithm with ``ln_dist_sign`` at that epoch (empty cell if that series has no row).
    """
    csv_path = out_stem.with_suffix(".csv")
    used_headers: set[str] = set()
    headers: List[str] = ["epoch"]
    lookups: List[Dict[float, float]] = []
    for series in data_series:
        raw_label = str(series.get("label", "method"))
        col = _header_slug(raw_label, used_headers)
        headers.append(col)
        x_arr = np.asarray(series.get("x", []), dtype=float).ravel()
        y_arr = np.asarray(series.get("y", []), dtype=float).ravel()
        if x_arr.shape != y_arr.shape:
            lookups.append({})
            continue
        d: Dict[float, float] = {}
        for xi, yi in zip(x_arr, y_arr):
            d[float(xi)] = float(yi)
        lookups.append(d)

    all_epochs: set[float] = set()
    for d in lookups:
        all_epochs.update(d.keys())
    if not all_epochs:
        raise ValueError("wide CSV export: no epoch keys in any series")
    epochs_sorted = sorted(all_epochs)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for ep in epochs_sorted:
            row: List[Any] = [ep]
            key = float(ep)
            for d in lookups:
                row.append(d.get(key, ""))
            writer.writerow(row)
    return csv_path


def plot_multi_conv_from_csv(
        series_list: List[SeriesRow],
        *,
        out_stem: Path,
        xlabel: str,
        ylabel: str,
        yscale: str,
        figsize: Tuple[float, float],
        show_preview: bool,
        markevery: int,
        t_max: Optional[int],
        legend_loc: str,
        legend_fontsize: Optional[float],
        legend_frameon: Optional[bool],
        legend_borderpad: Optional[float],
        legend_handlelength: Optional[float],
        legend_labelspacing: Optional[float],
) -> None:
    data_series: List[Dict[str, Any]] = []
    for entry in series_list:
        label = str(entry.get("label", "method"))
        linestyle = str(entry.get("linestyle", entry.get("style", "-")))
        color = entry.get("color", None)
        csv_path = _resolve_csv_path(str(entry["path"]))
        x_arr, y_arr = _load_conv_curve_csv(csv_path)
        if t_max is not None:
            x_arr, y_arr = _truncate_to_max_epoch(x_arr, y_arr, int(t_max))
        t_note = f", epoch<={t_max}" if t_max is not None else ""
        print(f"[main_1_multi_plt] loaded {label!r}: {csv_path} ({len(x_arr)} points{t_note})")
        item: Dict[str, Any] = {
            "x": x_arr,
            "y": y_arr,
            "label": label,
            "linestyle": linestyle,
            "markevery": int(markevery),
        }
        if color is not None:
            item["color"] = color
        data_series.append(item)

    if not data_series:
        raise RuntimeError("No series to plot.")

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    merged_csv = _export_overlay_csv_wide(out_stem=out_stem, data_series=data_series)
    print(f"[main_1_multi_plt] wide overlay CSV saved as {merged_csv}")

    plot_conv_curvs(
        x=np.array([0.0], dtype=float),
        data_series=data_series,
        xlabel=xlabel,
        ylabel=ylabel,
        yscale=yscale,
        figsize=figsize,
        filename=str(out_stem),
        show_preview=show_preview,
        legend_loc=str(legend_loc),
        legend_fontsize=legend_fontsize,
        legend_frameon=legend_frameon,
        legend_borderpad=legend_borderpad,
        legend_handlelength=legend_handlelength,
        legend_labelspacing=legend_labelspacing,
    )


# =============================================================================
# === RUN CONFIG — edit here ==================================================
# =============================================================================
OUT_DIR = PROJECT_ROOT / "output" / "official"/ "1. convergence_curves" / "figures"
SHOW_PREVIEW = True
YSCALE = "linear"
XLABEL = "epoch"
YLABEL = r"$\ln(\mathrm{dist}_{\pm})$"
FIGSIZE = (4.0, 2.8)
MARKEVERY = 100
# ``None`` → use every row in each CSV. Integer ``T`` → keep only ``epoch <= T`` for all curves.
T: Optional[int] = 2000

# Legend (``matplotlib.pyplot.legend``). Set optional entries to ``None`` to use matplotlib defaults.
LEGEND_LOC = "upper right"
LEGEND_FONTSIZE: Optional[float] = 4.0
LEGEND_FRAMEON: Optional[bool] = True
LEGEND_BORDERPAD: Optional[float] = None
LEGEND_HANDLELENGTH: Optional[float] = None
LEGEND_LABELSPACING: Optional[float] = None

CONV_CURV_LIST: List[SeriesRow] = [
    {
        "label": "ORKM",
        "path": "output/official/1. convergence_curves/orkm_curve_d100_n1600_T2000_seed11_20260423_100202.csv",
        "linestyle": "-",
        "color": "tab:orange",
    },
    {
        "label": "ORRKM",
        "path": "output/official/1. convergence_curves/orrkm_curve_d100_n1600_T2000_seed11_20260424_020628.csv",
        "linestyle": "--",
        "color": "tab:red",
    },
    {
        "label": "OWF",
        "path": "output/official/1. convergence_curves/owf_paper_curve_d100_n2000_T2000_seed11_20260423_055212.csv",
        "linestyle": "-*",
        "color": "tab:blue",
    },
    {
        "label": "Concatenated WF",
        "path": "output/official/1. convergence_curves/cwf_curve_d100_n2000_T2000_seed11_20260423_000651.csv",
        "linestyle": "-x",
        "color": "tab:brown",
    },
]


def main() -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    t_tag = "full" if T is None else f"T{T}"
    stem = OUT_DIR / f"multi_conv_overlay_{t_tag}_{stamp}"
    plot_multi_conv_from_csv(
        CONV_CURV_LIST,
        out_stem=stem,
        xlabel=str(XLABEL),
        ylabel=str(YLABEL),
        yscale=str(YSCALE),
        figsize=(float(FIGSIZE[0]), float(FIGSIZE[1])),
        show_preview=bool(SHOW_PREVIEW),
        markevery=int(MARKEVERY),
        t_max=T,
        legend_loc=str(LEGEND_LOC),
        legend_fontsize=LEGEND_FONTSIZE,
        legend_frameon=LEGEND_FRAMEON,
        legend_borderpad=LEGEND_BORDERPAD,
        legend_handlelength=LEGEND_HANDLELENGTH,
        legend_labelspacing=LEGEND_LABELSPACING,
    )


if __name__ == "__main__":
    main()
