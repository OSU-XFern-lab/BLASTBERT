#!/usr/bin/env python3
"""Plot full-set correctness from a newly generated benchmark metrics CSV."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", f"/tmp/figure4b-mpl-{os.getuid()}")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


from publication_plot_style import (  # noqa: E402
    save_figure,
    set_publication_style,
    style_axis,
    style_legend,
)


RANKS = ["Domain", "Kingdom", "Phylum", "Class", "Order", "Family", "Genus"]
DATASET_ORDER = ["mbarc26", "shakya64", "hm276d", "nibsc_gut_mix"]
DISPLAY = {
    "mbarc26": "MBARC-26",
    "shakya64": "Shakya64",
    "hm276d": "HM-276D",
    "nibsc_gut_mix": "NIBSC Gut-Mix",
}

# Every method uses the same point-and-uncertainty-eye grammar. This keeps the
# real bootstrap spread visible without implying continuity between ranks.
METHOD_STYLE = {
    "BLASTBERT": {"color": "#009E73", "marker": "P", "linestyle": "-"},
    "BLASTBERT (no prefix)": {"color": "#0072B2", "marker": "D", "linestyle": "-"},
    "BLAST + unanimous LCA": {"color": "#D55E00", "marker": "s", "linestyle": "-"},
    "MMseqs2 taxonomy": {"color": "#CC79A7", "marker": "o", "linestyle": "--"},
    "CAT": {"color": "#E69F00", "marker": "^", "linestyle": "-."},
    "Kraken2": {"color": "#56B4E9", "marker": "X", "linestyle": ":"},
    "Metabuli": {"color": "#7651A8", "marker": "v", "linestyle": "--", "label": "Metabuli*"},
}
METHOD_OFFSETS = {m: o for m, o in zip(METHOD_STYLE, np.linspace(-0.20, 0.20, len(METHOD_STYLE)))}; METHOD_OFFSETS.update({"BLASTBERT": 0.20, "BLASTBERT (no prefix)": 0.133})
UNCONNECTED_METHODS = {"BLASTBERT", "BLASTBERT (no prefix)"}


def draw_ci_eye(ax, x: float, mean: float, low: float, high: float, style: dict) -> None:
    """Draw a Figure-4-like uncertainty eye from an actual bootstrap CI."""
    if high > low:
        y = np.linspace(low, high, 80)
        mid = (low + high) / 2.0
        radius = max((high - low) / 2.0, np.finfo(float).eps)
        width = 0.052 * np.sqrt(np.clip(1.0 - ((y - mid) / radius) ** 2, 0.0, 1.0))
        ax.fill_betweenx(y, x - width, x + width, color=style["color"], alpha=0.22, zorder=3)
    ax.vlines(x, low, high, color=style["color"], linewidth=2.2, zorder=7)
    ax.hlines([low, high], x - 0.02, x + 0.02, color=style["color"], linewidth=1.8, zorder=7)
    ax.plot(
        x,
        mean,
        linestyle="none",
        marker=style["marker"],
        color=style["color"],
        markerfacecolor=style["color"],
        markeredgecolor="#222222",
        markeredgewidth=0.8,
        markersize=12.0,
        zorder=8,
    )


def plot(
    source_csv: Path,
    output_stem: Path,
    subset: str = "all",
    ylabel: str | None = None,
) -> None:
    set_publication_style()
    data = pd.read_csv(source_csv)
    if "subset" in data.columns:
        available = set(data["subset"].unique())
        if subset not in available:
            raise ValueError(f"Subset {subset!r} is unavailable; choose from {sorted(available)}")
        data = data[data["subset"] == subset].copy()
    required = {"dataset", "method", "rank", "accuracy", "ci95_low", "ci95_high"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Source table is missing columns: {sorted(missing)}")
    unknown_methods=set(data['method'])-set(METHOD_STYLE)
    if unknown_methods:raise ValueError(f'Unknown methods: {sorted(unknown_methods)}')
    methods=[m for m in METHOD_STYLE if m in set(data['method'])]

    present = set(data["dataset"].unique())
    datasets = [dataset for dataset in DATASET_ORDER if dataset in present]
    datasets.extend(sorted(present.difference(datasets)))
    if not datasets:
        raise ValueError("No benchmark datasets are present in the source table")

    ncols = 2 if len(datasets) >= 4 else len(datasets)
    nrows = math.ceil(len(datasets) / ncols)
    figsize = (22.0, 17.0) if nrows == 2 else (25.0, 9.2)
    fig, axes_array = plt.subplots(
        nrows, ncols, figsize=figsize, sharex=True, sharey=False, squeeze=False
    )
    axes = np.asarray(axes_array).ravel()
    rank_x = np.arange(len(RANKS), dtype=float)

    for panel_index, (ax, dataset) in enumerate(zip(axes, datasets)):
        panel = data[data["dataset"] == dataset]
        panel_values: list[float] = []

        for method, style in METHOD_STYLE.items():
            if method not in set(panel['method']):continue
            rows = panel[panel["method"] == method].set_index("rank").reindex(RANKS)
            center = rows["accuracy"].to_numpy(float)
            low = rows["ci95_low"].to_numpy(float)
            high = rows["ci95_high"].to_numpy(float)
            panel_values.extend(low.tolist())
            panel_values.extend(high.tolist())

            offset = METHOD_OFFSETS[method]
            if method not in UNCONNECTED_METHODS:
                ax.plot(
                    rank_x + offset,
                    center,
                    color=style["color"],
                    linestyle=style["linestyle"],
                    linewidth=2.6,
                    alpha=0.90,
                    zorder=2,
                )
            for x, mean, lo, hi in zip(rank_x + offset, center, low, high):
                if all(np.isfinite(value) for value in (mean, lo, hi)):
                    draw_ci_eye(ax, x, mean, lo, hi, style)

        finite = np.asarray([value for value in panel_values if np.isfinite(value)])
        if len(finite):
            span = max(0.035, float(finite.max() - finite.min()))
            ax.set_ylim(max(0.0, float(finite.min()) - 0.14 * span), min(1.005, float(finite.max()) + 0.18 * span))
        ax.set_title(DISPLAY.get(dataset, dataset), fontsize=22, fontweight="bold", pad=12)
        if panel_index % ncols == 0:
            axis_label = ylabel or (
                "Reference-supported accuracy"
                if subset == "reference-supported"
                else "Full-set accuracy"
            )
            ax.set_ylabel(axis_label, fontsize=20, fontweight="bold")
        ax.set_xticks(rank_x)
        ax.set_xticklabels(RANKS, rotation=28, ha="right", fontsize=16, fontweight="bold")
        ax.tick_params(axis="y", labelsize=17)
        style_axis(ax, grid_axis="y")

    for ax in axes[: len(datasets)]:
        ax.set_xlabel("Taxonomic rank", fontsize=20, fontweight="bold", labelpad=10)
    for ax in axes[len(datasets) :]:
        ax.set_visible(False)

    handles = []
    for method, style in METHOD_STYLE.items():
        if method not in methods:continue
        handles.append(
            Line2D(
                [0], [0],
                color=style["color"],
                linestyle="None" if method in UNCONNECTED_METHODS else style["linestyle"],
                linewidth=2.6,
                marker=style["marker"],
                markersize=10,
                markerfacecolor=style["color"],
                markeredgecolor="#222222",
                label=style.get('label',method),
            )
        )
    legend = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.002),
        ncol=3,
        title="Methods",
        fontsize=19,
        title_fontsize=22,
        columnspacing=2.0,
        handlelength=2.4,
        frameon=True,
    )
    style_legend(legend)
    if nrows == 2:
        fig.subplots_adjust(left=0.085, right=0.985, bottom=0.19, top=0.97, wspace=0.14, hspace=0.42)
    else:
        fig.subplots_adjust(left=0.075, right=0.985, bottom=0.38 if len(methods)>6 else 0.32, top=0.95, wspace=0.15)
    save_figure(fig, output_stem)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=Path("figure4b_external_benchmark"),
    )
    args = parser.parse_args()
    plot(args.source, args.output_stem)


if __name__ == "__main__":
    main()
