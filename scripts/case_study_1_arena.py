# -*- coding: utf-8 -*-
"""Case study 1: cyclic comparison information in Chatbot Arena votes.

Reproduces Section 5 of the paper (and the robustness checks of Appendix D
of the extended version):
Figure 2 and every number quoted in the text.

Pipeline
--------
1. Build the model-comparison graph from the LMArena human preference data
   (`lmarena-ai/arena-human-preference-55k`).  Items are language models,
   edges are model pairs, labels are human votes.  The main specification
   drops ties, keeps pairs with at least N_MIN decisive votes, and restricts
   to the largest connected component.
2. Form the empirical log-odds field with the Haldane--Anscombe estimate and
   the weight matrix W = diag(n_e / sum n_e), which is the empirical
   sampling distribution rho_e of Section 3.2.
3. Hodge-decompose the field (Eq. 17) and record the cyclic energy share.
   Under Proposition 1 a scalar-representable field has none.
4. Fit Bradley--Terry by weighted MLE (Eq. 5); record the exact minimum
   weighted KL per comparison and the (1/8)||ell_cyc||_W^2 prediction of
   Proposition 7.
5. Parametric bootstrap under the fitted Bradley--Terry model (same n_e,
   binomial votes) for the sampling-noise null of the cyclic share and of
   the deviance; report bootstrap p-values, with the chi-square p-value as a
   cross-check.
6. Rank triangles by circulation z-score.
7. Robustness (Appendix D): vote thresholds 50 / 100 / 200, and ties counted
   as half wins both on the re-thresholded graph and on the main edge set.

Outputs
-------
figures/fig_arena.pdf, results/arena_results.json

Run with
--------
    python scripts/case_study_1_arena.py
"""

import _bootstrap  # noqa: F401  (puts the repository root on sys.path)

import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit as sigmoid

from alrl import paths
from alrl.graph import bt_fit, build_graph, field_stats
from alrl.plotstyle import BLUE, GRID, INK, MUTED, RED, despine, plt, \
    use_paper_style

RNG = np.random.default_rng(20260705)

N_MIN = 100      # minimum decisive votes per pair, main specification
N_BOOT = 2000    # parametric bootstrap replicates
RESULTS = {}

use_paper_style()


# ----------------------------------------------------------------------------
# Load votes
# ----------------------------------------------------------------------------

def load_pairs():
    """Aggregate battles into per-pair vote counts.

    Returns a dict mapping an unordered pair ``(a, b)`` with ``a < b`` to
    ``(wins for a among decisive votes, decisive battles, tied battles)``.
    """
    df = pd.read_csv(paths.require(paths.ARENA_CSV),
                     usecols=["model_a", "model_b", "winner_model_a",
                              "winner_model_b", "winner_tie"])
    pw = {}
    for a, b, wa, wb, wt in df.itertuples(index=False):
        key = (a, b) if a < b else (b, a)
        first_wins = wa if a < b else wb
        w0, n0, t0 = pw.get(key, (0.0, 0.0, 0.0))
        if wt == 1:
            pw[key] = (w0, n0, t0 + 1)
        else:
            pw[key] = (w0 + first_wins, n0 + 1, t0)
    stats_ = {
        "battles": int(len(df)),
        "models": int(pd.concat([df.model_a, df.model_b]).nunique()),
        "pairs": int(len(pw)),
        "tie_fraction": float(df.winner_tie.mean()),
    }
    return pw, stats_


def analyze(pw, n_min, ties, bootstrap):
    """Run the full pipeline for one specification.

    With ``ties=False`` the null regenerates binomial votes at the fitted
    Bradley--Terry probabilities.  With ``ties=True`` the null is trinomial:
    Bradley--Terry on the decisive votes, empirical tie rates held fixed, so
    the tie treatment is tested rather than assumed away.
    """
    items, E, B, wn, nn, nt = build_graph(pw, n_min, ties)
    if ties:
        n = nn + nt
        w = wn + 0.5 * nt
    else:
        n, w = nn, wn
    s = field_stats(B, w, n)
    m, ne = len(items), len(E)
    df_cyc = ne - (m - 1)            # dimension of the cycle space
    out = {
        "n_min": n_min, "ties_as_half": ties, "models": m, "edges": ne,
        "votes": float(n.sum()), "cycle_df": df_cyc,
        "cyclic_share": s["share"],
        "kl_bits_per_comparison": s["kl"] / np.log(2),
        "eighth_law_prediction_bits": s["cyc8"] / np.log(2),
        "eighth_law_ratio": s["kl"] / s["cyc8"],
        "deviance": s["dev"],
        "max_abs_log_odds": float(np.abs(s["ell"]).max()),
        # Part of the raw KL is sampling noise. Under the scalar-score null
        # the deviance has mean equal to its degrees of freedom, so the
        # excess is the population-level misfit; halving converts the
        # likelihood-ratio scale back to summed KL.
        "excess_deviance_bits_per_comparison":
            (s["dev"] - df_cyc) / 2.0 / n.sum() / np.log(2),
    }
    if not ties:
        out["chi2_p"] = float(stats.chi2.sf(s["dev"], df_cyc))
    if bootstrap:
        shares, devs = [], []
        if ties:
            q_nontie = (wn + 0.5) / (nn + 1.0)
            rho = n / n.sum()
            p0 = sigmoid(B @ bt_fit(B, rho, q_nontie))
            tau = nt / n
            for _ in range(N_BOOT):
                tb = RNG.binomial(n.astype(int), tau)
                wb = RNG.binomial((n - tb).astype(int), p0) + 0.5 * tb
                sb = field_stats(B, wb, n)
                shares.append(sb["share"])
                devs.append(sb["dev"])
        else:
            p0 = sigmoid(s["fitted"])
            for _ in range(N_BOOT):
                wb = RNG.binomial(n.astype(int), p0).astype(float)
                sb = field_stats(B, wb, n)
                shares.append(sb["share"])
                devs.append(sb["dev"])
        shares, devs = np.array(shares), np.array(devs)
        out["boot_p_share"] = float((shares >= s["share"]).mean())
        out["boot_p_dev"] = float((devs >= s["dev"]).mean())
        out["null_share_mean"] = float(shares.mean())
        out["null_share_q95"] = float(np.quantile(shares, 0.95))
        out["_null_shares"] = shares
    return out, (items, E, B, w, n, s)


def top_triangles(items, E, s, n, k=5):
    """Rank triangles by |circulation| / standard error.

    The circulation around a triangle is the direct, cycle-by-cycle version
    of the cycle test of Proposition 1; ranking them shows that the evidence
    is a global excess rather than one outlying triple.
    """
    eidx = {}
    for e, (a, b) in enumerate(E):
        eidx[(a, b)] = (e, +1.0)
        eidx[(b, a)] = (e, -1.0)
    q_plain = s["q"]
    var_ell = 1.0 / (n * q_plain * (1 - q_plain))     # delta-method variance
    tris = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            for k_ in range(j + 1, len(items)):
                a, b, c = items[i], items[j], items[k_]
                if (a, b) in eidx and (b, c) in eidx and (a, c) in eidx:
                    circ, var = 0.0, 0.0
                    for (u, v) in ((a, b), (b, c), (c, a)):
                        e, sgn = eidx[(u, v)]
                        circ += sgn * s["ell"][e]
                        var += var_ell[e]
                    tris.append((abs(circ) / np.sqrt(var), circ, (a, b, c)))
    tris.sort(reverse=True)
    return tris[:k], var_ell


# ----------------------------------------------------------------------------
# Figure 2
# ----------------------------------------------------------------------------

def make_figure(s, var_ell, observed_share, null_shares):
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.5))

    # left: observed log odds against the best scalar score, +-2 SE
    ax = axes[0]
    se = np.sqrt(var_ell)
    ax.errorbar(s["fitted"], s["ell"], yerr=2 * se, fmt="o", ms=3,
                color=BLUE, ecolor=BLUE, elinewidth=0.6, alpha=0.75,
                capsize=0)
    lim = 1.05 * max(np.abs(s["ell"]).max(), np.abs(s["fitted"]).max())
    ax.plot([-lim, lim], [-lim, lim], color=INK, lw=0.9, ls="--")
    ax.set_xlabel(r"Bradley–Terry fit $(Br^\dagger)_e$")
    ax.set_ylabel(r"observed log odds $\hat\ell_e$")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    despine(ax)

    # right: observed cyclic share against its sampling-noise null
    ax = axes[1]
    ax.hist(null_shares, bins=40, color=MUTED, alpha=0.55, density=True)
    ax.axvline(observed_share, color=RED, lw=1.8)
    ax.text(observed_share - 0.005, ax.get_ylim()[1] * 0.94, "observed",
            color=RED, fontsize=8, ha="right", va="top")
    ax.set_xlabel(
        r"cyclic energy share $\|\hat\ell^{\rm cyc}\|_W^2/\|\hat\ell\|_W^2$")
    ax.set_ylabel("null density")
    despine(ax)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(paths.FIGURES, "fig_arena.pdf"))
    plt.close(fig)


# ----------------------------------------------------------------------------

def main():
    paths.ensure_output_dirs()
    pw, dataset = load_pairs()
    RESULTS["dataset"] = dataset
    print("dataset: %(battles)d battles, %(models)d models, %(pairs)d pairs, "
          "%(tie_fraction).3f ties" % dataset)

    print("Main run: n_min=%d, ties dropped ..." % N_MIN)
    res, (items, E, B, w, n, s) = analyze(pw, N_MIN, ties=False,
                                          bootstrap=True)
    null_shares = res.pop("_null_shares")
    RESULTS["main"] = res
    print(json.dumps(res, indent=2))

    tris, var_ell = top_triangles(items, E, s, n)
    RESULTS["top_triangles"] = [
        {"models": t[2], "circulation": float(t[1]), "z": float(t[0])}
        for t in tris]
    print("top triangles:")
    for t in tris:
        print("  z=%.2f circ=%+.2f %s" % (t[0], t[1], " / ".join(t[2])))

    # --- robustness (Appendix D) --------------------------------------------
    for n_min, ties in ((50, False), (200, False), (100, True)):
        print("Robustness: n_min=%d ties=%s ..." % (n_min, ties))
        r, _ = analyze(pw, n_min, ties, bootstrap=True)
        r.pop("_null_shares", None)
        RESULTS["robust_nmin%d_ties%d" % (n_min, int(ties))] = r

    # Ties as half wins on the SAME edge set as the main run, so the tie
    # treatment is isolated from the change in graph composition.
    print("Robustness: ties as half wins, fixed edge set ...")
    mo, Ee, Bf, wn, nn, nt = build_graph(pw, N_MIN, ties=False)
    nf = nn + nt
    wf = wn + 0.5 * nt
    sf = field_stats(Bf, wf, nf)
    q_nontie = (wn + 0.5) / (nn + 1.0)
    rhof = nf / nf.sum()
    p0 = sigmoid(Bf @ bt_fit(Bf, rhof, q_nontie))
    tau = nt / nf
    sh = []
    for _ in range(N_BOOT):
        tb = RNG.binomial(nf.astype(int), tau)
        wb = RNG.binomial((nf - tb).astype(int), p0) + 0.5 * tb
        sh.append(field_stats(Bf, wb, nf)["share"])
    sh = np.array(sh)
    RESULTS["robust_ties_fixed_edges"] = {
        "models": len(mo), "edges": len(Ee),
        "cyclic_share": sf["share"],
        "boot_p_share": float((sh >= sf["share"]).mean()),
        "null_share_mean": float(sh.mean()),
        "null_share_q95": float(np.quantile(sh, 0.95)),
        "eighth_law_ratio": sf["kl"] / sf["cyc8"],
    }

    make_figure(s, var_ell, res["cyclic_share"], null_shares)

    out = os.path.join(paths.RESULTS, "arena_results.json")
    with open(out, "w") as f:
        json.dump(RESULTS, f, indent=2, default=float)
    print("Done. Figure figures/fig_arena.pdf, numbers %s" % out)


if __name__ == "__main__":
    main()
