"""Shared visual style for short-contig publication figures."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt


RANKS_7 = ["Domain", "Kingdom", "Phylum", "Class", "Order", "Family", "Genus"]
RANKS_4 = ["Domain", "Phylum", "Order", "Genus"]
HOLDOUTS = [0.2, 0.4, 0.6, 0.8]

COLORS = {
    "mean": "tab:blue",
    "attn": "tab:orange",
    "max": "tab:green",
    "blast": "tab:brown",
    "diamond": "tab:gray",
    "spatial": "#2878B5",
    "alignment_informed": "#E07B39",
    "hybrid": "#222222",
    "blast_vote_unweighted": "#8E5CB7",
    "blast_vote_weighted": "#6A3D9A",
    "raw_confidence": "tab:orange",
    "recalibrated_confidence": "tab:blue",
    "accuracy": "#222222",
}

BACKBONE_COLORS = {
    "esm2": "#4C78A8",
    "dnabert2": "#F58518",
    "glm": "#54A24B",
    "glm2_token": "#B279A2",
    "glm2_gene": "#E45756",
}

BACKBONE_MARKERS = {
    "esm2": "o",
    "dnabert2": "s",
    "glm": "^",
    "glm2_token": "D",
    "glm2_gene": "X",
}

POOLING_MARKERS = {"mean": "o", "attn": "s", "max": "^"}


def set_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 15,
            "figure.titleweight": "bold",
            "axes.linewidth": 1.15,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axis(ax, *, grid_axis: str = "both") -> None:
    ax.grid(
        True,
        which="major",
        axis=grid_axis,
        linestyle="--",
        linewidth=0.55,
        color="#3A3A3A",
        alpha=0.28,
        zorder=0,
    )
    ax.tick_params(axis="both", width=1.1, length=4)
    for tick in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        tick.set_fontweight("bold")
    for spine in ax.spines.values():
        spine.set_color("#3A3A3A")
        spine.set_linewidth(1.15)


def style_legend(legend) -> None:
    if legend is None:
        return
    frame = legend.get_frame()
    frame.set_edgecolor("#3A3A3A")
    frame.set_linewidth(1.1)
    frame.set_alpha(1.0)
    if legend.get_title() is not None:
        legend.get_title().set_fontweight("bold")


def save_figure(fig, output_stem: Path, formats: Iterable[str] = ("png", "pdf")) -> None:
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in formats:
        fig.savefig(output_stem.with_suffix(f".{suffix}"), dpi=300, bbox_inches="tight")

