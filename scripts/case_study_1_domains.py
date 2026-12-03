# -*- coding: utf-8 -*-
"""Case study 1, domain stratification (Appendix D of the extended version).

If cyclic comparison information reflects attention limits, it should be
concentrated in domains where evaluation is hard -- coding above all --
rather than in domains where surface reading suffices.  This script
classifies each battle's prompt by keyword rules into
{coding, math, creative, general}, rebuilds the comparison graph within each
domain, and repeats the pipeline of `case_study_1_arena.py`:
Haldane--Anscombe log odds, Hodge decomposition (Eq. 17), weighted
Bradley--Terry fit (Eq. 5), and a parametric bootstrap null for the cyclic
energy share.

Per-domain graphs are sparser than the pooled graph, so the edge threshold
is lowered to N_MIN_DOMAIN votes per pair; the bootstrap null is computed at
the observed per-edge counts, so smaller counts widen the null rather than
bias the test.  The paper reports the resulting ordering as suggestive
rather than confirmatory, and the per-domain p-values below are the reason.

Outputs
-------
results/arena_domain_results.json

Run with
--------
    python scripts/case_study_1_domains.py
"""

import _bootstrap  # noqa: F401  (puts the repository root on sys.path)

import json
import os
import re

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit as sigmoid

from alrl import paths
from alrl.graph import build_graph, field_stats

RNG = np.random.default_rng(20260719)

N_MIN_DOMAIN = 30
N_BOOT = 2000

# Keyword rules, applied with priority coding > math > creative > general.
# They are coarse by design: the stratification is a robustness check on the
# ordering of point estimates, not a claim about prompt taxonomy.
CODING = re.compile(
    r"```|\bdef\b|\bpython\b|\bjavascript\b|\btypescript\b|\bjava\b|\bc\+\+\b"
    r"|\bc#\b|\bsql\b|\bregex\b|\bhtml\b|\bcss\b|\bjson\b|\bbash\b|\bgit\b"
    r"|\bcode\b|\bcoding\b|\bprogram(?:ming)?\b|\bscript\b|\bfunction\b"
    r"|\bcompile[rd]?\b|\bdebug(?:ging)?\b|\bapi\b|\balgorithm\b|\bdocker\b"
    r"|\bkubernetes\b|\bnumpy\b|\bpandas\b|\breact\b|\bstack trace\b",
    re.IGNORECASE)
MATH = re.compile(
    r"\bsolve\b|\bequation\b|\bcalculate\b|\bintegral\b|\bderivative\b"
    r"|\bprove\b|\btheorem\b|\bprobability\b|\bmatrix\b|\bgeometry\b"
    r"|\balgebra\b|\barithmetic\b|\bmath(?:s|ematics|ematical)?\b"
    r"|\bhow many\b|\bsum of\b|\bpercent(?:age)?\b|\bfraction\b"
    r"|\d\s*[-+*/^=]\s*\d",
    re.IGNORECASE)
CREATIVE = re.compile(
    r"\bstory\b|\bpoem\b|\bpoetry\b|\bhaiku\b|\bessay\b|\bsong\b|\blyrics\b"
    r"|\bnovel\b|\bfiction\b|\broleplay\b|\brole-play\b|\bcreative writing\b"
    r"|\bwrite (?:a|an|me|some)\b|\bjoke\b|\bscreenplay\b|\bdialogue\b"
    r"|\bcharacter\b|\bplot\b",
    re.IGNORECASE)

DOMAINS = ("coding", "math", "creative", "general")


def classify(prompt_text):
    """Priority: coding > math > creative > general."""
    t = prompt_text if isinstance(prompt_text, str) else ""
    if CODING.search(t):
        return "coding"
    if MATH.search(t):
        return "math"
    if CREATIVE.search(t):
        return "creative"
    return "general"


def load_pairs_by_domain():
    """Per-domain version of `case_study_1_arena.load_pairs`."""
    df = pd.read_csv(paths.require(paths.ARENA_CSV),
                     usecols=["model_a", "model_b", "prompt",
                              "winner_model_a", "winner_model_b",
                              "winner_tie"])
    pw = {d: {} for d in DOMAINS}
    counts = {d: 0 for d in pw}
    for a, b, prompt, wa, wb, wt in df.itertuples(index=False):
        d = classify(prompt)
        counts[d] += 1
        key = (a, b) if a < b else (b, a)
        first_wins = wa if a < b else wb
        w0, n0, t0 = pw[d].get(key, (0.0, 0.0, 0.0))
        if wt == 1:
            pw[d][key] = (w0, n0, t0 + 1)
        else:
            pw[d][key] = (w0 + first_wins, n0 + 1, t0)
    return pw, counts


def analyze_domain(pair_wins, n_min):
    """Cyclic-share test within one domain, or None if the graph is too thin.

    A graph with no cycle space (``|E| <= m - 1``, a tree) can always be fit
    exactly by a scalar score, so it carries no information about
    Proposition 1 and is skipped rather than reported as a null result.
    """
    items, E, B, wn, nn, nt = build_graph(pair_wins, n_min, ties=False)
    if len(E) == 0 or len(items) < 3:
        return None
    n, w = nn, wn
    s = field_stats(B, w, n)
    m, ne = len(items), len(E)
    df_cyc = ne - (m - 1)
    if df_cyc <= 0:
        return None
    shares, devs = [], []
    p0 = sigmoid(s["fitted"])
    for _ in range(N_BOOT):
        wb = RNG.binomial(n.astype(int), p0).astype(float)
        sb = field_stats(B, wb, n)
        shares.append(sb["share"])
        devs.append(sb["dev"])
    shares, devs = np.array(shares), np.array(devs)
    return {
        "models": m, "edges": ne, "votes": float(n.sum()),
        "cycle_df": df_cyc,
        "cyclic_share": s["share"],
        "null_share_mean": float(shares.mean()),
        "null_share_q95": float(np.quantile(shares, 0.95)),
        "boot_p_share": float((shares >= s["share"]).mean()),
        "boot_p_dev": float((devs >= s["dev"]).mean()),
        "deviance": s["dev"],
        "chi2_p": float(stats.chi2.sf(s["dev"], df_cyc)),
        "kl_bits_per_comparison": s["kl"] / np.log(2),
        "eighth_law_prediction_bits": s["cyc8"] / np.log(2),
        "eighth_law_ratio": s["kl"] / s["cyc8"] if s["cyc8"] > 0 else None,
        "excess_share": s["share"] - float(shares.mean()),
    }


def main():
    paths.ensure_output_dirs()
    pw, counts = load_pairs_by_domain()
    results = {"battle_counts": counts, "n_min_domain": N_MIN_DOMAIN,
               "n_boot": N_BOOT, "domains": {}}
    print("battles by domain:", counts)
    for d in DOMAINS:
        for n_min in (N_MIN_DOMAIN, 50):
            print("analyzing %s (n_min=%d) ..." % (d, n_min))
            r = analyze_domain(pw[d], n_min)
            key = d if n_min == N_MIN_DOMAIN else "%s_nmin%d" % (d, n_min)
            results["domains"][key] = r
            if r:
                print("  models=%d edges=%d votes=%d df=%d share=%.3f "
                      "null=%.3f p=%.3f" % (
                          r["models"], r["edges"], r["votes"], r["cycle_df"],
                          r["cyclic_share"], r["null_share_mean"],
                          r["boot_p_share"]))
            else:
                print("  graph too sparse; skipped")
    out = os.path.join(paths.RESULTS, "arena_domain_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print("Done. Numbers in", out)


if __name__ == "__main__":
    main()
