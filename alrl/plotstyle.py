# -*- coding: utf-8 -*-
"""Figure style shared by both case studies.

Serif text at the paper's point sizes so the PDFs drop into the LaTeX source
without rescaling; recessive chrome (light grid, no top/right spines) so the
data carries the contrast.  Importing this module selects the Agg backend, so
import it before `matplotlib.pyplot`.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical hues are assigned in the fixed order BLUE, AQUA, YELLOW,
# VIOLET; RED is reserved for the observed statistic against a null.
BLUE = "#2a78d6"
AQUA = "#1baf7a"
YELLOW = "#eda100"
VIOLET = "#4a3aa7"
RED = "#e34948"
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
BASE = "#c3c2b7"

RCPARAMS = {
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.edgecolor": BASE,
    "axes.linewidth": 0.7,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
}


def use_paper_style():
    """Apply the paper's rcParams to the global matplotlib state."""
    plt.rcParams.update(RCPARAMS)


def despine(ax):
    """Drop the top and right spines of an axis."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
