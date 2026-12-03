# -*- coding: utf-8 -*-
"""Case study 2: measured attention in a perceptual comparison task.

Reproduces Appendix E of the extended version: Figure 3 and every number
quoted there.

Data
----
The perceptual decision dataset distributed with the aDDM toolbox (Tavares,
Perona and Rangel, 2017): 25 participants, ~31.8k binary comparisons between
two rotated bars, choosing the one closer to a target orientation.  Angular
distances lie in {-15, ..., 15} degrees in steps of 5, so item quality is
q = (15 - |angle|) / 5 in {0, 1, 2, 3} and the deliberative gap
Delta = q_left - q_right in {-3, ..., 3} is experimenter-controlled ground
truth rather than a rating proxy.  Each trial records the choice, the
response time in milliseconds, and the gaze fixations.

Analyses
--------
1. Per-participant psychometric slopes beta_s.  The same objective gap
   passes through channels of different gain: this is the heterogeneous beta
   of Definition 1 measured directly, and it is the edge-level heterogeneity
   that generates the cyclic energy found in case study 1.
2. Information decomposition.  Because the design is symmetric, the label
   reveals the sign of the gap but almost nothing about its magnitude, while
   response time carries substantial magnitude information.  This is the
   empirical face of Proposition 5: repeated labels reveal only the
   confounded index beta * Delta, so no number of labels separates
   hard-because-close from hard-because-hidden, whereas a measurement from
   outside the label channel does.  Mutual information is the plug-in
   estimate with a within-participant permutation correction.
3. Gaze advantage at fixed Delta, i.e. the additive default eta of
   Definition 1 (consistent with Krajbich, Armel and Rangel, 2010).

Outputs
-------
figures/fig_attention.pdf, results/attention_results.json

Run with
--------
    python scripts/case_study_2_attention.py
"""

import _bootstrap  # noqa: F401  (puts the repository root on sys.path)

import json
import os

import numpy as np
import pandas as pd
from scipy.special import expit as sigmoid

from alrl import paths
from alrl.plotstyle import BLUE, GRID, MUTED, despine, plt, use_paper_style

RNG = np.random.default_rng(20260705)

N_PERM = 500     # permutation replicates for the mutual-information null
RESULTS = {}

use_paper_style()


# ----------------------------------------------------------------------------
# Estimators
# ----------------------------------------------------------------------------

def logistic_fit(X, y, iters=100, tol=1e-10):
    """MLE for ``logit P(y = 1) = X @ b``.  Returns coefficients and SEs.

    With ``X = [1, Delta]`` the slope is the channel gain beta of
    Definition 1; adding a gaze column estimates the additive default eta at
    fixed Delta.
    """
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = sigmoid(X @ b)
        g = X.T @ (y - p)
        H = (X * (p * (1 - p))[:, None]).T @ X
        step = np.linalg.solve(H + 1e-9 * np.eye(len(b)), g)
        b = b + step
        if np.max(np.abs(step)) < tol:
            break
    p = sigmoid(X @ b)
    H = (X * (p * (1 - p))[:, None]).T @ X
    se = np.sqrt(np.diag(np.linalg.inv(H + 1e-9 * np.eye(len(b)))))
    return b, se


def mutual_info_bits(a, b):
    """Plug-in mutual information between two discrete arrays, in bits."""
    tab = pd.crosstab(a, b).to_numpy().astype(float)
    p = tab / tab.sum()
    px = p.sum(axis=1, keepdims=True)
    py = p.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = p * np.log2(p / (px * py))
    return float(np.nansum(t))


def perm_corrected_mi(target, proxy, groups, n_perm):
    """MI(target; proxy) against a within-participant permutation null.

    The plug-in estimate is upward biased on finite samples, and the bias is
    exactly what the null reproduces, so the reported value subtracts the
    null mean.  Shuffling within participants preserves each participant's
    base rates, so the null removes composition effects rather than signal.
    Returns (observed, bias-corrected, p-value).
    """
    obs = mutual_info_bits(target, proxy)
    null = np.empty(n_perm)
    proxy = np.asarray(proxy)
    idx_by_g = {g: np.where(groups == g)[0] for g in np.unique(groups)}
    for k in range(n_perm):
        shuffled = proxy.copy()
        for g, idx in idx_by_g.items():
            shuffled[idx] = RNG.permutation(shuffled[idx])
        null[k] = mutual_info_bits(target, shuffled)
    return obs, float(obs - null.mean()), float((null >= obs).mean())


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def load_trials():
    """Trials joined with per-trial dwell time on each item.

    ``dq`` is the ground-truth quality gap Delta, ``left`` the binary choice,
    and ``gaze_adv`` the relative dwell toward the left item in seconds.
    Fixation codes 1 and 2 are the two items; other codes (fixation cross,
    transitions) are excluded from the dwell totals.
    """
    e = pd.read_csv(paths.require(paths.ADDM_TRIALS_CSV))
    f = pd.read_csv(paths.require(paths.ADDM_FIXATIONS_CSV))

    def quality(angle):
        return (15 - np.abs(angle)) / 5.0

    e["dq"] = quality(e.item_left) - quality(e.item_right)
    e["left"] = (e.choice == -1).astype(int)
    e["absdq"] = np.abs(e.dq)

    dwell = f[f.fix_item.isin([1, 2])].pivot_table(
        index=["parcode", "trial"], columns="fix_item", values="fix_time",
        aggfunc="sum", fill_value=0.0)
    dwell.columns = ["dwell_left", "dwell_right"]
    e = e.merge(dwell, on=["parcode", "trial"], how="left")
    e[["dwell_left", "dwell_right"]] = e[["dwell_left",
                                          "dwell_right"]].fillna(0.0)
    e["gaze_adv"] = (e.dwell_left - e.dwell_right) / 1000.0  # seconds
    return e


# ----------------------------------------------------------------------------
# Figure 3
# ----------------------------------------------------------------------------

def make_figure(e, curves, b_pool):
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.5))

    # left: psychometric curves, per participant and pooled
    ax = axes[0]
    for pc, c in curves.items():
        ax.plot(c.index, c.values, color=MUTED, lw=0.6, alpha=0.45)
    pooled = e.groupby("dq").left.mean()
    grid = np.linspace(-3, 3, 200)
    ax.plot(grid, sigmoid(b_pool[0] + b_pool[1] * grid), color=BLUE, lw=2.0)
    ax.plot(pooled.index, pooled.values, "o", color=BLUE, ms=4)
    ax.axhline(0.5, color=GRID, lw=0.8)
    ax.set_xlabel(r"quality gap $\Delta$ (levels)")
    ax.set_ylabel(r"P(choose left)")
    ax.set_ylim(-0.03, 1.03)
    despine(ax)

    # right: response time against gap magnitude
    ax = axes[1]
    for pc, g in e.groupby("parcode"):
        m = g.groupby("absdq").rt.mean() / 1000.0
        ax.plot(m.index, m.values, color=MUTED, lw=0.6, alpha=0.45)
    m = e.groupby("absdq").rt.mean() / 1000.0
    ci = 1.96 * e.groupby("absdq").rt.sem() / 1000.0
    ax.errorbar(m.index, m.values, yerr=ci.values, fmt="o-", color=BLUE,
                lw=2.0, ms=4, capsize=0)
    ax.set_xlabel(r"gap magnitude $|\Delta|$")
    ax.set_ylabel("response time (s)")
    ax.set_xticks([0, 1, 2, 3])
    despine(ax)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(paths.FIGURES, "fig_attention.pdf"))
    plt.close(fig)


# ----------------------------------------------------------------------------

def main():
    paths.ensure_output_dirs()
    e = load_trials()
    RESULTS["participants"] = int(e.parcode.nunique())
    RESULTS["trials"] = int(len(e))

    # ---- 1. per-participant psychometric slopes -----------------------------
    slopes, curves = {}, {}
    for pc, g in e.groupby("parcode"):
        X = np.column_stack([np.ones(len(g)), g.dq.to_numpy()])
        b, _ = logistic_fit(X, g.left.to_numpy())
        slopes[pc] = b[1]
        curves[pc] = g.groupby("dq").left.mean()
    sl = np.array(sorted(slopes.values()))
    X = np.column_stack([np.ones(len(e)), e.dq.to_numpy()])
    b_pool, se_pool = logistic_fit(X, e.left.to_numpy())
    RESULTS["slope_pooled"] = float(b_pool[1])
    RESULTS["slope_min"] = float(sl.min())
    RESULTS["slope_max"] = float(sl.max())
    RESULTS["slope_ratio_max_min"] = float(sl.max() / sl.min())
    RESULTS["slope_iqr"] = [float(np.quantile(sl, .25)),
                            float(np.quantile(sl, .75))]

    # ---- 2. label vs response time: information about the gap magnitude -----
    # RT quartile within participant, so base-rate differences are removed
    e["rt_bin"] = e.groupby("parcode").rt.transform(
        lambda s: pd.qcut(s, 4, labels=False, duplicates="drop"))
    groups = e.parcode.to_numpy()
    absdq = e.absdq.to_numpy()

    obs, corr, p = perm_corrected_mi(absdq, e.left.to_numpy(), groups, N_PERM)
    RESULTS["mi_absgap_label_bits"] = {"observed": obs, "corrected": corr,
                                       "p": p}
    obs, corr, p = perm_corrected_mi(absdq, e.rt_bin.to_numpy(), groups,
                                     N_PERM)
    RESULTS["mi_absgap_rt_bits"] = {"observed": obs, "corrected": corr,
                                    "p": p}
    # signed gap for contrast: the label does carry the sign
    obs, corr, p = perm_corrected_mi(e.dq.to_numpy(), e.left.to_numpy(),
                                     groups, N_PERM)
    RESULTS["mi_signedgap_label_bits"] = {"observed": obs, "corrected": corr,
                                          "p": p}
    rt_by_gap = e.groupby("absdq").rt.mean()
    RESULTS["mean_rt_ms_by_absgap"] = {str(k): float(v)
                                       for k, v in rt_by_gap.items()}

    # ---- 3. gaze advantage as an additive default ---------------------------
    X = np.column_stack([np.ones(len(e)), e.dq.to_numpy(),
                         e.gaze_adv.to_numpy()])
    b, se = logistic_fit(X, e.left.to_numpy())
    RESULTS["gaze_coef_per_second"] = float(b[2])
    RESULTS["gaze_coef_se"] = float(se[2])
    RESULTS["gaze_coef_z"] = float(b[2] / se[2])
    RESULTS["dq_coef_in_gaze_model"] = float(b[1])

    print(json.dumps(RESULTS, indent=2))

    make_figure(e, curves, b_pool)

    out = os.path.join(paths.RESULTS, "attention_results.json")
    with open(out, "w") as fh:
        json.dump(RESULTS, fh, indent=2, default=float)
    print("Done. Figure figures/fig_attention.pdf, numbers %s" % out)


if __name__ == "__main__":
    main()
