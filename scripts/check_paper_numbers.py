# -*- coding: utf-8 -*-
"""Check every number the paper quotes against the JSON in `results/`.

Each row below is one claim in the paper, its location, and the tolerance at
which it should reproduce.  Section numbers refer to the paper; appendix
letters refer to the extended version, whose main text is identical.  Rows
marked "Not in paper" are supporting diagnostics that the final text no
longer quotes.  Tolerances are set just wide enough to absorb the
paper's own rounding; a number that drifts further has genuinely changed.
Bootstrap and permutation p-values are seeded, so they reproduce exactly on
a re-run and the tolerance covers only rounding.

    python scripts/check_paper_numbers.py

Exit status is 0 when every claim holds and 1 otherwise, so the script works
as a regression test after any edit to the analysis code.
"""

import _bootstrap  # noqa: F401  (puts the repository root on sys.path)

import json
import os
import sys

from alrl import paths


def get(obj, dotted):
    """Look up 'a.b.0.c' in nested dicts and lists.

    Matches the longest key first at each level, so a dict key that itself
    contains a dot -- the gap magnitudes are stored as '0.0', '3.0' -- is
    still addressable.
    """
    parts = dotted.split(".")
    cur, i = obj, 0
    while i < len(parts):
        if isinstance(cur, list):
            cur = cur[int(parts[i])]
            i += 1
            continue
        for j in range(len(parts), i, -1):
            key = ".".join(parts[i:j])
            if key in cur:
                cur, i = cur[key], j
                break
        else:
            raise KeyError(dotted)
    return cur


# (results file, dotted key, expected, tolerance, where the paper says it)
CLAIMS = [
    # --- Case study 1: dataset and graph (Section 5) ----------------------
    ("arena", "dataset.battles", 57477, 0, "Sec. 5: 57,477 battles"),
    ("arena", "dataset.models", 64, 0, "Sec. 5: 64 language models"),
    ("arena", "dataset.tie_fraction", 0.31, 0.005, "Sec. 5: 31% ties"),
    ("arena", "main.models", 32, 0, "Sec. 5: m = 32 models"),
    ("arena", "main.edges", 74, 0, "Sec. 5: 74 pairs"),
    ("arena", "main.votes", 15001, 0, "Sec. 5: 15,001 votes"),
    ("arena", "main.cycle_df", 43, 0, "Sec. 5: cycle space of dimension 43"),

    # --- Case study 1: the cycle test (Section 5, Figure 2) ---------------
    ("arena", "main.cyclic_share", 0.042, 5e-4,
     "Sec. 5: observed share 4.2%"),
    ("arena", "main.null_share_mean", 0.025, 5e-4,
     "Sec. 5: null mean 2.5%"),
    ("arena", "main.null_share_q95", 0.035, 5e-4,
     "Sec. 5: null 95th percentile 3.5%"),
    ("arena", "main.boot_p_share", 0.008, 1e-3,
     "Sec. 5 / Fig. 2: bootstrap p = 0.008"),
    ("arena", "main.deviance", 70.6, 0.05,
     "Sec. 5: likelihood-ratio statistic 70.6"),
    ("arena", "main.boot_p_dev", 0.007, 1e-3,
     "Sec. 5: deviance bootstrap p = 0.007"),

    # --- Case study 1: the one-eighth law (Prop. 7) -----------------------
    ("arena", "main.kl_bits_per_comparison", 0.0034, 5e-5,
     "Sec. 5: best scalar fit loses 0.0034 bits"),
    ("arena", "main.eighth_law_prediction_bits", 0.0038, 5e-5,
     "Sec. 5: (1/8)||l_cyc||^2 = 0.0038 bits"),
    ("arena", "main.eighth_law_ratio", 0.89, 5e-3,
     "Sec. 1: one-eighth law within about ten percent"),
    ("arena", "main.max_abs_log_odds", 1.8, 0.1,
     "Sec. 5: largest observed log odds near 1.8"),
    ("arena", "main.excess_deviance_bits_per_comparison", 0.0013, 5e-5,
     "Sec. 5: population-level misfit near 0.0013 bits"),
    ("arena", "top_triangles.0.z", 3.0, 0.05,
     "Not in paper: largest triangle circulation z ~ 3.0"),

    # --- Case study 1: robustness (Appendix D) ----------------------------
    ("arena", "robust_nmin50_ties0.boot_p_share", 0.046, 2e-3,
     "App. D: threshold 50 gives p = 0.046"),
    ("arena", "robust_nmin200_ties0.boot_p_share", 0.008, 1e-3,
     "App. D: threshold 200 gives p = 0.008"),
    ("arena", "robust_ties_fixed_edges.boot_p_share", 0.06, 5e-3,
     "App. D: ties as half wins, same graph, p = 0.06"),

    # --- Case study 1: domain stratification (Appendix D) -----------------
    ("domains", "domains.coding.cyclic_share", 0.081, 1e-3,
     "App. D: coding excess share 8.1%"),
    ("domains", "domains.coding.null_share_mean", 0.045, 1e-3,
     "App. D: coding null mean 4.5%"),
    ("domains", "domains.coding.boot_p_share", 0.088, 2e-3,
     "App. D: coding bootstrap p = 0.088"),
    ("domains", "domains.creative.cyclic_share", 0.041, 1e-3,
     "App. D: creative share 4.1%"),
    ("domains", "domains.creative.null_share_mean", 0.029, 1e-3,
     "App. D: creative null mean 2.9%"),

    # --- Case study 2: the sample (Appendix E) ----------------------------
    ("attention", "participants", 25, 0, "App. E: 25 participants"),
    ("attention", "trials", 31854, 0, "App. E: 31,854 trials"),

    # --- Case study 2: heterogeneous channel gain (Definition 1) ----------
    ("attention", "slope_pooled", 1.14, 5e-3, "App. E: pooled slope 1.14"),
    ("attention", "slope_min", 0.45, 5e-3, "App. E: slopes from 0.45"),
    ("attention", "slope_max", 2.70, 5e-3, "App. E: slopes to 2.70"),
    ("attention", "slope_ratio_max_min", 6.0, 0.1,
     "App. E: a factor of six"),

    # --- Case study 2: information decomposition (Prop. 5) ----------------
    ("attention", "mi_signedgap_label_bits.corrected", 0.33, 5e-3,
     "App. E: label carries 0.33 bits about signed gap"),
    ("attention", "mi_absgap_label_bits.corrected", 0.0001, 5e-5,
     "App. E: label carries 0.0001 bits about the magnitude"),
    ("attention", "mi_absgap_rt_bits.corrected", 0.035, 5e-4,
     "App. E: response time carries 0.035 bits"),
    ("attention", "mean_rt_ms_by_absgap.0.0", 2200, 50,
     "App. E: 2.2 s on ties"),
    ("attention", "mean_rt_ms_by_absgap.3.0", 1400, 50,
     "App. E: 1.4 s at the largest gap"),

    # --- Case study 2: gaze as an additive default (Definition 1) ---------
    ("attention", "gaze_coef_per_second", 0.91, 5e-3,
     "App. E: 0.91 increase in choice log odds per second of dwell"),
    ("attention", "gaze_coef_se", 0.03, 5e-3,
     "App. E: standard error 0.03"),
]


def check_inequalities(res):
    """Claims the paper states as comparisons rather than as numbers."""
    a, d, t = res["arena"], res["domains"], res["attention"]
    return [
        ("App. E: response-time information is significant, p < 0.002",
         t["mi_absgap_rt_bits"]["p"] < 0.002),
        ("App. E: one second of dwell is worth about one quality level",
         0.7 <= (t["gaze_coef_per_second"] / t["dq_coef_in_gaze_model"])
         <= 1.2),
        ("Not in paper: chi-square cross-check rejects at 1%",
         a["main"]["chi2_p"] < 0.01),
        ("Sec. 5: observed share exceeds the null 95th percentile",
         a["main"]["cyclic_share"] > a["main"]["null_share_q95"]),
        ("App. D: ties as half wins with a re-thresholded graph is "
         "insignificant",
         a["robust_nmin100_ties1"]["boot_p_share"] > 0.10),
        ("App. D: excess is largest on coding, smaller on creative, "
         "absent on math",
         d["domains"]["coding"]["excess_share"]
         > d["domains"]["creative"]["excess_share"]
         > d["domains"]["math"]["excess_share"]
         and d["domains"]["math"]["excess_share"] < 0.005),
    ]


def main():
    files = {
        "arena": "arena_results.json",
        "domains": "arena_domain_results.json",
        "attention": "attention_results.json",
    }
    res = {}
    for key, name in files.items():
        path = os.path.join(paths.RESULTS, name)
        if not os.path.exists(path):
            raise SystemExit(
                "missing %s -- run the case-study scripts first "
                "(see the README, or `make all`)" % path)
        with open(path) as fh:
            res[key] = json.load(fh)

    failures = 0
    print("%-6s %-52s %12s %12s" % ("", "claim", "expected", "found"))
    print("-" * 86)
    for which, key, expected, tol, where in CLAIMS:
        try:
            found = float(get(res[which], key))
        except (KeyError, IndexError):
            print("%-6s %-52s %12s %12s" % ("MISS", where, expected, "-"))
            failures += 1
            continue
        ok = abs(found - expected) <= tol
        failures += not ok
        print("%-6s %-52s %12.6g %12.6g"
              % ("ok" if ok else "FAIL", where, expected, found))

    print("-" * 86)
    inequalities = check_inequalities(res)
    for where, ok in inequalities:
        failures += not ok
        print("%-6s %s" % ("ok" if ok else "FAIL", where))

    print("-" * 86)
    n = len(CLAIMS) + len(inequalities)
    if failures:
        print("%d of %d claims did NOT reproduce." % (failures, n))
        return 1
    print("All %d claims reproduce." % n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
