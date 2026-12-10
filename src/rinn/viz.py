"""Shared plotting style for report and README figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# Light palette for documents.
COLORS = {
    "baseline": "#9aa0a6",
    "logistic": "#4c3fd1",
    "knn": "#0f766e",
    "naive_bayes": "#b45309",
    "decision_tree": "#b91c1c",
    "svm": "#1d4ed8",
}

# Dark palette for the portfolio preview.
DARK = {
    "background": "#0f1118",
    "text": "#ecebe4",
    "grid": "#1f2330",
    "lines": ["#b5a0ff", "#5ee0c8", "#ffbe5c", "#ff8a6b", "#76aaff"],
}


def apply_style() -> None:
    """Minimal, print-friendly defaults."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#d0d0d0",
        "axes.labelcolor": "#222222",
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e8e8e8",
        "grid.linewidth": 0.8,
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2.0,
        "font.family": "DejaVu Sans",
        "savefig.facecolor": "white",
    })


def despine(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#d0d0d0")
    ax.spines["bottom"].set_color("#d0d0d0")


def save(fig, path: str | Path, dpi: int = 160, transparent: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", transparent=transparent)
    plt.close(fig)
    return path
