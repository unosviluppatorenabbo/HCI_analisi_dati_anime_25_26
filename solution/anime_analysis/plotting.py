"""Consistent visual style and small plotting helpers.

Design choices (HCI): one colour-blind-friendly palette across all notebooks,
large readable labels, titles that state the *finding* rather than the chart
type, thousands separators on axes, and every figure saved to the report.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from . import config

PALETTE = "colorblind"
SEQUENTIAL = "viridis"
DIVERGING = "vlag"


def setup() -> None:
    """Apply the shared style. Call once at the top of every notebook."""
    sns.set_theme(style="whitegrid", palette=PALETTE, context="notebook")
    plt.rcParams.update({
        "figure.figsize": (11, 5.5),
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def thousands(ax, axis: str = "y") -> None:
    """Format an axis with thousands separators (12,345)."""
    formatter = mticker.FuncFormatter(lambda x, _: f"{x:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(formatter)


def percent(ax, axis: str = "y", decimals: int = 0) -> None:
    """Format an axis holding fractions (0-1) as percentages."""
    formatter = mticker.PercentFormatter(xmax=1, decimals=decimals)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(formatter)


def finish(fig, title: str | None = None, source: str = "Source: MyAnimeList dataset",
           save_as: str | None = None) -> None:
    """Add a suptitle and data-source note; optionally save to report/figures."""
    if title:
        fig.suptitle(title, fontsize=15, fontweight="bold", x=0.01, ha="left")
    fig.text(0.99, -0.01, source, ha="right", va="top", fontsize=8, color="grey")
    fig.tight_layout()
    if save_as:
        config.FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(config.FIG_DIR / f"{save_as}.png")
