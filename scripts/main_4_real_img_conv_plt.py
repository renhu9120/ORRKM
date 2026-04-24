from __future__ import annotations

"""
Overlay real-image convergence curves from several metrics_curve CSV files.

Behavior:
- Preview in one window using subplot(1, 2): PSNR | SSIM.
- Save two standalone figures (NOT subplot): one for PSNR, one for SSIM.
- No figure title is added (paper-friendly for LaTeX layout).

Run:
    python scripts/main_4_real_img_conv_plt.py
"""

import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SeriesRow = Dict[str, Any]
PreparedSeries = Dict[str, Any]

_PURE_LINE_STYLES = {
    "-",
    "--",
    "-.",
    ":",
    "None",
    " ",
    "",
    "solid",
    "dashed",
    "dashdot",
    "dotted",
}


def _resolve_csv_path(p: str | Path) -> Path:
    path = Path(p)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _load_curve_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    steps: List[float] = []
    psnr: List[float] = []
    ssim: List[float] = []

    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"step", "psnr", "ssim"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"{csv_path}: expected columns including {sorted(required)}, got {reader.fieldnames!r}"
            )
        for row in reader:
            try:
                steps.append(float(row["step"]))
                psnr.append(float(row["psnr"]))
                ssim.append(float(row["ssim"]))
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"{csv_path}: bad numeric row {row!r}") from e

    if not steps:
        raise ValueError(f"{csv_path}: no parsable data rows")

    order = np.argsort(np.asarray(steps, dtype=float))
    step_arr = np.asarray(steps, dtype=float)[order]
    psnr_arr = np.asarray(psnr, dtype=float)[order]
    ssim_arr = np.asarray(ssim, dtype=float)[order]
    return step_arr, psnr_arr, ssim_arr


def _prepare_series(series_list: List[SeriesRow]) -> List[PreparedSeries]:
    prepared: List[PreparedSeries] = []
    for row in series_list:
        csv_path = _resolve_csv_path(str(row["path"]))
        steps, psnr, ssim = _load_curve_csv(csv_path)
        entry = dict(row)
        entry["steps"] = steps
        entry["psnr"] = psnr
        entry["ssim"] = ssim
        prepared.append(entry)
    return prepared


def _plot_series(
        ax: plt.Axes,
        prepared: List[PreparedSeries],
        *,
        y_key: str,
        xlabel: str,
        ylabel: str,
        linewidth: float,
        markersize: float,
        markevery: Optional[int],
        grid: bool,
        legend_loc: str,
        legend_frameon: bool,
        legend_fontsize: float,
        show_legend: bool,
) -> None:
    for entry in prepared:
        label = str(entry.get("label", "method"))
        steps = entry["steps"]
        y = entry[y_key]
        linestyle = str(entry.get("linestyle", "-"))
        color = entry.get("color", None)
        line_w = float(entry.get("linewidth", linewidth))
        marker_sz = float(entry.get("markersize", markersize))
        me = entry.get("markevery", markevery)
        me_i = int(me) if me is not None else None

        kw: Dict[str, Any] = {
            "label": label,
            "linewidth": line_w,
            "markersize": marker_sz,
        }
        if color is not None:
            kw["color"] = color
        if me_i is not None:
            kw["markevery"] = me_i

        if linestyle in _PURE_LINE_STYLES:
            kw["linestyle"] = linestyle
            ax.plot(steps, y, **kw)
        else:
            ax.plot(steps, y, linestyle, **kw)

    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    if grid:
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.55)
    if show_legend:
        ax.legend(
            loc=str(legend_loc),
            fontsize=float(legend_fontsize),
            frameon=bool(legend_frameon),
        )


def plot_real_img_conv(
        series_list: List[SeriesRow],
        *,
        out_stem: Path,
        dpi: int,
        figsize_single: tuple[float, float],
        figsize_preview: tuple[float, float],
        xlabel: str,
        show_preview: bool,
        grid: bool,
        legend_loc: str,
        legend_frameon: bool,
        legend_fontsize: float,
        linewidth: float,
        markersize: float,
        markevery: Optional[int],
) -> None:
    prepared = _prepare_series(series_list)
    out_stem.parent.mkdir(parents=True, exist_ok=True)

    fig_p, ax_p = plt.subplots(figsize=figsize_single, dpi=dpi)
    _plot_series(
        ax_p,
        prepared,
        y_key="psnr",
        xlabel=xlabel,
        ylabel="PSNR (dB)",
        linewidth=linewidth,
        markersize=markersize,
        markevery=markevery,
        grid=grid,
        legend_loc=legend_loc,
        legend_frameon=legend_frameon,
        legend_fontsize=legend_fontsize,
        show_legend=True,
    )
    fig_p.tight_layout()
    out_psnr = out_stem.parent / f"{out_stem.name}_psnr.pdf"
    fig_p.savefig(out_psnr, format="pdf", bbox_inches="tight")
    print(f"[main_4_real_img_conv_plt] saved: {out_psnr}")
    plt.close(fig_p)

    fig_s, ax_s = plt.subplots(figsize=figsize_single, dpi=dpi)
    _plot_series(
        ax_s,
        prepared,
        y_key="ssim",
        xlabel=xlabel,
        ylabel="SSIM",
        linewidth=linewidth,
        markersize=markersize,
        markevery=markevery,
        grid=grid,
        legend_loc=legend_loc,
        legend_frameon=legend_frameon,
        legend_fontsize=legend_fontsize,
        show_legend=True,
    )
    fig_s.tight_layout()
    out_ssim = out_stem.parent / f"{out_stem.name}_ssim.pdf"
    fig_s.savefig(out_ssim, format="pdf", bbox_inches="tight")
    print(f"[main_4_real_img_conv_plt] saved: {out_ssim}")
    plt.close(fig_s)

    if show_preview:
        fig_pre, axes = plt.subplots(1, 2, figsize=figsize_preview, dpi=dpi)
        _plot_series(
            axes[0],
            prepared,
            y_key="psnr",
            xlabel=xlabel,
            ylabel="PSNR (dB)",
            linewidth=linewidth,
            markersize=markersize,
            markevery=markevery,
            grid=grid,
            legend_loc=legend_loc,
            legend_frameon=legend_frameon,
            legend_fontsize=legend_fontsize,
            show_legend=True,
        )
        _plot_series(
            axes[1],
            prepared,
            y_key="ssim",
            xlabel=xlabel,
            ylabel="SSIM",
            linewidth=linewidth,
            markersize=markersize,
            markevery=markevery,
            grid=grid,
            legend_loc=legend_loc,
            legend_frameon=legend_frameon,
            legend_fontsize=legend_fontsize,
            show_legend=False,
        )
        fig_pre.tight_layout()
        plt.show()
        plt.close(fig_pre)


# =============================================================================
# === RUN CONFIG — edit here ==================================================
# =============================================================================
OUT_DIR = PROJECT_ROOT / "output" / "official" / "real_img_exp_curve" / "figures"
SHOW_PREVIEW = True
DPI = 300
FIGSIZE_SINGLE = (3.6, 2.4)
FIGSIZE_PREVIEW = (8.2, 3.1)
XLABEL = "step"
GRID = True
LEGEND_LOC = "lower right"#"upper left"
LEGEND_FRAMEON = True
LEGEND_FONTSIZE = 4.0
LINEWIDTH = 1.35
MARKERSIZE = 4.0
MARKEVERY: Optional[int] = 30

IMG_CONV_CURV_LIST: List[SeriesRow] = [
    {
        "label": "ORKM",
        "path": "output/official/real_img_exp_curve/beads_orkm_T300/metrics_curve.csv",
        "linestyle": "-",
        "color": "tab:orange",
    },
    {
        "label": "ORRKM",
        "path": "output/official/real_img_exp_curve/beads_orrkm_T300/metrics_curve.csv",
        "linestyle": "--",
        "color": "tab:red",
    },
    {
        "label": "OWF",
        "path": "output/official/real_img_exp_curve/beads_owf_paper_T300/metrics_curve.csv",
        "linestyle": "-*",
        "color": "tab:blue",
    },
    {
        "label": "Concatenated WF",
        "path": "output/official/real_img_exp_curve/beads_cwf_T300/metrics_curve.csv",
        "linestyle": "-x",
        "color": "tab:brown",
    },
]


def main() -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_stem = OUT_DIR / f"real_img_conv_overlay_{stamp}"
    plot_real_img_conv(
        IMG_CONV_CURV_LIST,
        out_stem=out_stem,
        dpi=int(DPI),
        figsize_single=(float(FIGSIZE_SINGLE[0]), float(FIGSIZE_SINGLE[1])),
        figsize_preview=(float(FIGSIZE_PREVIEW[0]), float(FIGSIZE_PREVIEW[1])),
        xlabel=str(XLABEL),
        show_preview=bool(SHOW_PREVIEW),
        grid=bool(GRID),
        legend_loc=str(LEGEND_LOC),
        legend_frameon=bool(LEGEND_FRAMEON),
        legend_fontsize=float(LEGEND_FONTSIZE),
        linewidth=float(LINEWIDTH),
        markersize=float(MARKERSIZE),
        markevery=MARKEVERY,
    )


if __name__ == "__main__":
    main()
