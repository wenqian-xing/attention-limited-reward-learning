# -*- coding: utf-8 -*-
"""Repository paths, so every script writes to the same places."""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")

ARENA_CSV = os.path.join(DATA, "arena55k.csv")
ADDM_TRIALS_CSV = os.path.join(DATA, "addm_expdata.csv")
ADDM_FIXATIONS_CSV = os.path.join(DATA, "addm_fixations.csv")


def ensure_output_dirs():
    """Create `results/` and `figures/` if a fresh checkout lacks them."""
    for d in (RESULTS, FIGURES):
        os.makedirs(d, exist_ok=True)


def require(path, hint="python scripts/download_data.py"):
    """Fail with an actionable message when an input file is missing."""
    if not os.path.exists(path):
        raise SystemExit(
            "missing input file: %s\n"
            "The raw data is not bundled with this repository; fetch it with:"
            "\n    %s" % (path, hint))
    return path
