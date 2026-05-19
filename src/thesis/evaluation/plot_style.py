"""Shared matplotlib style settings used by every figure in the thesis."""

from __future__ import annotations

import matplotlib.pyplot as plt

# Semantic colours tied to roles, not just slots.
COLOURS = {
    "relaxation": "#1f4e79",  # deep navy blue, the hero method
    "greedy": "#d97706",  # warm orange, the secondary method
    "uniform": "#9ca3af",  # neutral grey, baseline
    "proportional": "#4b5563",  # darker grey, baseline
}

# Sequential muted palette for the 5 banking products in the allocation chart.
# Distinct enough to read on a projector, muted enough not to fight each other.
PRODUCT_PALETTE = [
    "#1f4e79",  # debit card    - deep navy
    "#2e75b6",  # credit card   - mid blue
    "#5b9bd5",  # consumer loan - light blue
    "#a5a5a5",  # mortgage      - grey
    "#7f7f7f",  # term deposit  - dark grey
]


def apply_thesis_style():
    """Apply the thesis-wide matplotlib rcParams.

    Sets figure size, serif font family, font sizes, grid styling, and
    frameless legends so that all generated figures share a consistent
    look across chapters. Call once before plotting.
    """
    plt.rcParams.update(
        {
            "figure.figsize": (8, 5),
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.frameon": False,
            "lines.linewidth": 2.0,
            "lines.markersize": 6,
        }
    )
