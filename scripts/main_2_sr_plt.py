from __future__ import annotations

"""
Overlay curves from several ``main_2_sr`` CSV exports (paper figures).

For each run, saves **three** PDFs: ``success_rate``, ``mean_steps``, and ``mean_time_s`` vs
``n/d``. When ``SHOW_PREVIEW`` is True, opens one window with ``subplot(1, 3)`` for all three.

Edit ``SUCCESS_RATE_LIST`` and ``# === RUN CONFIG`` below. Paths are resolved relative to
``PROJECT_ROOT`` when not absolute. Every row with parsable numeric fields is plotted—including
``trials == 0`` placeholders—so the full grid appears.
"""

import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SeriesRow = Dict[str, Any]
PreparedSeries = Dict[str, Any]

# Pure line styles accepted by ``linestyle=``.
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

_METRIC_KEYS: Tuple[str, ...] = ("success_rate", "mean_steps", "mean_time_s")


def _resolve_csv_path(p: str | Path) -> Path:
    path = Path(p)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _load_sweep_columns(csv_path: Path) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Returns ``nd`` ascending and a dict of aligned float arrays for each metric column.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    required = {"nd_rate", "success_rate", "mean_steps", "mean_time_s", "trials"}
    nd_list: list[float] = []
    cols: Dict[str, list[float]] = {k: [] for k in _METRIC_KEYS}

    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"{csv_path}: expected columns including {sorted(required)}, got {reader.fieldnames!r}"
            )
        for row in reader:
            try:
                _ = int(float(row["trials"]))
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"{csv_path}: bad trials in row {row!r}") from e
            try:
                nd_list.append(float(row["nd_rate"]))
                for k in _METRIC_KEYS:
                    cols[k].append(float(row[k]))
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"{csv_path}: bad numeric field in row {row!r}") from e

    if not nd_list:
        raise ValueError(f"{csv_path}: no parsable data rows")

    order = np.argsort(np.asarray(nd_list, dtype=float))
    nd = np.asarray(nd_list, dtype=float)[order]
    out_arrays = {k: np.asarray(cols[k], dtype=float)[order] for k in _METRIC_KEYS}
    return nd, out_arrays


def _prepare_series_list(series_list: List[SeriesRow]) -> List[PreparedSeries]:
    prepared: List[PreparedSeries] = []
    for entry in series_list:
        csv_path = _resolve_csv_path(str(entry["path"]))
        nd, arrays = _load_sweep_columns(csv_path)
        row = dict(entry)
        row["nd"] = nd
        row["_y"] = arrays
        prepared.append(row)
    return prepared


def _plot_one_series_on_ax(
        ax: plt.Axes,
        nd: np.ndarray,
        y: np.ndarray,
        *,
        label: str,
        linestyle: str,
        color: Optional[str],
        linewidth: float,
        markersize: float,
        markevery: Optional[int],
        marker: Optional[str],
) -> None:
    ls = str(linestyle).strip()
    kw: dict[str, Any] = {"label": label, "linewidth": linewidth, "markersize": markersize}
    if color is not None:
        kw["color"] = color
    if markevery is not None:
        kw["markevery"] = markevery
    if marker is not None:
        kw["marker"] = marker

    # If ls is a pure linestyle (or marker is explicitly provided), use keyword path.
    # Otherwise treat ls as matplotlib fmt, e.g. "-*", "-x", "--o".
    if (ls in _PURE_LINE_STYLES) or (marker is not None):
        kw["linestyle"] = ls
        ax.plot(nd, y, **kw)
    else:
        ax.plot(nd, y, ls, **kw)


def _apply_metric_axes(
        ax: plt.Axes,
        *,
        xlabel: str,
        ylabel: str,
        title: str,
        ylim: Optional[Tuple[float, float]],
        grid: bool,
        legend_loc: str,
        legend_frameon: bool,
        legend_fontsize: float,
        legend_handlelength: float,
        legend_labelspacing: float,
        legend_borderpad: float,
        show_legend: bool,
) -> None:
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    if title:
        ax.set_title(title, fontsize=11)
    if ylim is not None:
        ax.set_ylim(float(ylim[0]), float(ylim[1]))
    if grid:
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.55)
    if show_legend:
        ax.legend(
            loc=str(legend_loc),
            fontsize=float(legend_fontsize),
            frameon=bool(legend_frameon),
            handlelength=float(legend_handlelength),
            labelspacing=float(legend_labelspacing),
            borderpad=float(legend_borderpad),
        )


def _plot_metric_on_ax(
        ax: plt.Axes,
        prepared: List[PreparedSeries],
        y_key: str,
        *,
        xlabel: str,
        ylabel: str,
        title: str,
        ylim: Optional[Tuple[float, float]],
        grid: bool,
        legend_loc: str,
        legend_frameon: bool,
        legend_fontsize: float,
        legend_handlelength: float,
        legend_labelspacing: float,
        legend_borderpad: float,
        show_legend: bool,
        linewidth: float,
        markersize: float,
        markevery: Optional[int],
) -> None:
    for entry in prepared:
        label = str(entry.get("label", "method"))
        nd = entry["nd"]
        y = entry["_y"][y_key]
        linestyle = str(entry.get("linestyle", entry.get("style", "-")))
        color = entry.get("color", None)
        lw = float(entry.get("linewidth", linewidth))
        ms = float(entry.get("markersize", markersize))
        me = entry.get("markevery", markevery)
        me_i = int(me) if me is not None else None
        mk = entry.get("marker", None)
        _plot_one_series_on_ax(
            ax,
            nd,
            y,
            label=label,
            linestyle=linestyle,
            color=color if color is not None else None,
            linewidth=lw,
            markersize=ms,
            markevery=me_i,
            marker=mk if mk is not None else None,
        )
    _apply_metric_axes(
        ax,
        xlabel=xlabel,
        ylabel=ylabel,
        title=title,
        ylim=ylim,
        grid=grid,
        legend_loc=legend_loc,
        legend_frameon=legend_frameon,
        legend_fontsize=legend_fontsize,
        legend_handlelength=legend_handlelength,
        legend_labelspacing=legend_labelspacing,
        legend_borderpad=legend_borderpad,
        show_legend=show_legend,
    )


def plot_sr_metrics(
        series_list: List[SeriesRow],
        *,
        stem: Path,
        xlabel: str,
        titles: Dict[str, str],
        ylabels: Dict[str, str],
        ylims: Dict[str, Optional[Tuple[float, float]]],
        figsize_single: Tuple[float, float],
        figsize_preview: Tuple[float, float],
        dpi: int,
        grid: bool,
        legend_loc: str,
        legend_frameon: bool,
        legend_fontsize: float,
        legend_handlelength: float,
        legend_labelspacing: float,
        legend_borderpad: float,
        show_preview: bool,
        linewidth: float,
        markersize: float,
        markevery: Optional[int],
        preview_legend_subplot: int,
) -> None:
    prepared = _prepare_series_list(series_list)
    stem.parent.mkdir(parents=True, exist_ok=True)

    for y_key in _METRIC_KEYS:
        fig, ax = plt.subplots(figsize=figsize_single, dpi=dpi)
        _plot_metric_on_ax(
            ax,
            prepared,
            y_key,
            xlabel=xlabel,
            ylabel=str(ylabels[y_key]),
            title=str(titles.get(y_key, "")),
            ylim=ylims.get(y_key),
            grid=grid,
            legend_loc=legend_loc,
            legend_frameon=legend_frameon,
            legend_fontsize=legend_fontsize,
            legend_handlelength=legend_handlelength,
            legend_labelspacing=legend_labelspacing,
            legend_borderpad=legend_borderpad,
            show_legend=True,
            linewidth=linewidth,
            markersize=markersize,
            markevery=markevery,
        )
        out_pdf = stem.parent / f"{stem.name}_{y_key}.pdf"
        fig.tight_layout()
        fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
        print(f"[main_2_sr_plt] saved: {out_pdf}")
        plt.close(fig)

    if show_preview:
        fig_p, axes = plt.subplots(1, 3, figsize=figsize_preview, dpi=dpi)
        for idx, y_key in enumerate(_METRIC_KEYS):
            ax = axes[idx]
            _plot_metric_on_ax(
                ax,
                prepared,
                y_key,
                xlabel=xlabel,
                ylabel=str(ylabels[y_key]),
                title=str(titles.get(y_key, "")),
                ylim=ylims.get(y_key),
                grid=grid,
                legend_loc=legend_loc,
                legend_frameon=legend_frameon,
                legend_fontsize=legend_fontsize,
                legend_handlelength=legend_handlelength,
                legend_labelspacing=legend_labelspacing,
                legend_borderpad=legend_borderpad,
                show_legend=(idx == int(preview_legend_subplot)),
                linewidth=linewidth,
                markersize=markersize,
                markevery=markevery,
            )
        fig_p.suptitle("Preview: success rate | mean steps | mean time", fontsize=12, y=1.02)
        fig_p.tight_layout()
        plt.show()
        plt.close(fig_p)


# =============================================================================
# === RUN CONFIG — edit here ==================================================
# =============================================================================
XLABEL = r"$n/d$"
# Per-metric figure title (optional; empty string hides).
TITLES: Dict[str, str] = {
    "success_rate": "",
    "mean_steps": "",
    "mean_time_s": "",
}
YLABELS: Dict[str, str] = {
    "success_rate": "Success rate",
    "mean_steps": "Mean steps",
    "mean_time_s": "Mean time (s)",
}
# ``None`` → matplotlib autoscale for that axis.
YLIM_SUCCESS_RATE: Optional[Tuple[float, float]] = (-0.02, 1.02)
YLIM_MEAN_STEPS: Optional[Tuple[float, float]] = None
YLIM_MEAN_TIME_S: Optional[Tuple[float, float]] = None

FIGSIZE_SINGLE = (3.6, 2.4)
FIGSIZE_PREVIEW = (11.0, 3.2)
DPI = 300
GRID = True
LEGEND_LOC = "upper left"  # "lower right"
LEGEND_FRAMEON = True
# Smaller legend for dense paper figures (pt).
LEGEND_FONTSIZE = 4.0
# Tighter legend box (matplotlib units; smaller => more compact).
LEGEND_HANDLELENGTH = 1.35
LEGEND_LABELSPACING = 0.22
LEGEND_BORDERPAD = 0.35
SHOW_PREVIEW = True
LINEWIDTH = 1.35
MARKERSIZE = 4.0
MARKEVERY: Optional[int] = 3
# Which subplot index (0, 1, or 2) shows the legend in preview mode (others avoid overlap).
PREVIEW_LEGEND_SUBPLOT = 0

OUT_DIR = PROJECT_ROOT / "output" / "official" / "success_rate" / "figures"

SUCCESS_RATE_LIST: List[SeriesRow] = [
    {
        "label": "ORKM",
        "path": "output/official/success_rate/sr_alg_orkm_cuda_success_rate_batched_d100_20260420_073849.csv",
        "linestyle": "-",
        "color": "tab:orange",
    },
    {
        "label": "ORRKM",
        "path": "output/official/success_rate/sr_alg_orrkm_cuda_success_rate_batched_d100_20260421_185718.csv",
        "linestyle": "--",
        "color": "tab:red",
    },
    # {
    #     "label": "OWF",
    #     "path": "output/official/success_rate/sr_alg_owf_cuda_success_rate_batched_d100_20260420_174143.csv",
    #     "linestyle": "-*",
    #     "color": "tab:blue",
    # },
    {
        "label": "OWF",
        "path": "output/official/success_rate/sr_alg_owf_paper_cuda_success_rate_batched_d100_20260422_151314.csv",
        "linestyle": "-*",
        "color": "tab:blue",
    },
    {
        "label": "Concatenated WF",
        "path": "output/official/success_rate/sr_alg_cwf_cuda_success_rate_batched_d100_20260420_184525.csv",
        "linestyle": "-x",
        "color": "tab:brown",
    },
]


def main() -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = OUT_DIR / f"sr_overlay_{stamp}"
    ylims: Dict[str, Optional[Tuple[float, float]]] = {
        "success_rate": YLIM_SUCCESS_RATE,
        "mean_steps": YLIM_MEAN_STEPS,
        "mean_time_s": YLIM_MEAN_TIME_S,
    }
    plot_sr_metrics(
        SUCCESS_RATE_LIST,
        stem=stem,
        xlabel=str(XLABEL),
        titles={k: str(TITLES.get(k, "")) for k in _METRIC_KEYS},
        ylabels={k: str(YLABELS[k]) for k in _METRIC_KEYS},
        ylims=ylims,
        figsize_single=(float(FIGSIZE_SINGLE[0]), float(FIGSIZE_SINGLE[1])),
        figsize_preview=(float(FIGSIZE_PREVIEW[0]), float(FIGSIZE_PREVIEW[1])),
        dpi=int(DPI),
        grid=bool(GRID),
        legend_loc=str(LEGEND_LOC),
        legend_frameon=bool(LEGEND_FRAMEON),
        legend_fontsize=float(LEGEND_FONTSIZE),
        legend_handlelength=float(LEGEND_HANDLELENGTH),
        legend_labelspacing=float(LEGEND_LABELSPACING),
        legend_borderpad=float(LEGEND_BORDERPAD),
        show_preview=bool(SHOW_PREVIEW),
        linewidth=float(LINEWIDTH),
        markersize=float(MARKERSIZE),
        markevery=MARKEVERY,
        preview_legend_subplot=int(PREVIEW_LEGEND_SUBPLOT),
    )


if __name__ == "__main__":
    main()
