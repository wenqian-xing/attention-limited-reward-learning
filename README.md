# Attention-Limited Reward Learning

Code and results for the two case studies in

> Wenqian Xing. **Attention-Limited Reward Learning: Information-Theoretic
> Limits of Human Comparisons.** In *Proceedings of the AAAI Conference on
> Artificial Intelligence* (AAAI-27, Special Track on AI Alignment), 2027.
>
> [Paper](#) · [Extended version with appendices (arXiv)](https://arxiv.org/abs/XXXX.XXXXX)
<!-- TODO: fill in the proceedings and arXiv links once they are live. -->

Both case studies are analyses of existing public datasets. There is no
training, no GPU, and no model: every result is a statistic of human
comparison data, and everything runs on a laptop CPU in under a minute once
the data is downloaded.

| | Case study 1 | Case study 2 |
|---|---|---|
| **Where in the paper** | Section 5, Figure 2; robustness in Appendix D\* | Appendix E\*, Figure 3 |
| **Question** | Does real comparison data carry cyclic information that no scalar reward can represent? | Does a measurement of the evaluation process carry gap information the label does not? |
| **Data** | 57,477 Chatbot Arena battles between 64 language models | 31,854 perceptual comparisons by 25 participants, with response times and gaze |
| **Headline** | Cyclic energy share 4.2% against a 2.5% sampling-noise null, bootstrap *p* = 0.008; the one-eighth law of Proposition 7 prices the misfit to a ratio of 0.89 | The label carries 0.33 bits about the signed gap Δ and 0.0001 bits about its magnitude \|Δ\|; response time carries 0.035 bits about the magnitude |
| **Script** | `scripts/case_study_1_arena.py`, `scripts/case_study_1_domains.py` | `scripts/case_study_2_attention.py` |
| **Runtime** | ~20 s and ~25 s | ~5 s |

\* The appendices are in the extended version; its main text is the same as
the proceedings paper's.

## Quick start

```bash
pip install -r requirements.txt
python scripts/download_data.py        # ~180 MB, from HuggingFace and GitHub
make all                               # both case studies, then the checks
```

Without `make`:

```bash
python scripts/case_study_1_arena.py       # -> figures/fig_arena.pdf,     results/arena_results.json
python scripts/case_study_1_domains.py     # ->                            results/arena_domain_results.json
python scripts/case_study_2_attention.py   # -> figures/fig_attention.pdf, results/attention_results.json
python scripts/check_paper_numbers.py      # every number in the paper, against results/
```

`check_paper_numbers.py` is the fastest way to audit the results. It lists
each quantity the paper quotes, where in the paper it appears, and whether
the JSON in `results/` still matches, and it exits non-zero if anything has
drifted. The `results/` and `figures/` directories are shipped populated, so
the check runs before you download anything.

Re-running overwrites `results/` with byte-identical JSON and `figures/`
with PDFs whose drawn content is byte-identical to the shipped ones; only
matplotlib's embedded creation date changes.

**Figures in the published paper.** AAAI does not accept Type 3 fonts, which
matplotlib's PDF backend embeds by default, so the paper includes these PDFs
with their text converted to outlines. `make aaai-figures` (requires
[Ghostscript](https://www.ghostscript.com/)) writes those versions to
`figures/aaai/`; nothing drawn changes.

## Layout

```
alrl/                       shared library
  graph.py                  comparison-graph estimators: Haldane-Anscombe log
                            odds, weighted Bradley-Terry MLE (Eq. 5), Hodge
                            decomposition (Eq. 17), cyclic share and the
                            one-eighth law statistic (Prop. 7)
  plotstyle.py              the figures' matplotlib style
  paths.py                  repository paths
scripts/
  download_data.py          fetch and checksum both datasets
  case_study_1_arena.py     Section 5 and Figure 2; robustness of Appendix D
  case_study_1_domains.py   domain stratification of Appendix D
  case_study_2_attention.py Appendix E and Figure 3
  check_paper_numbers.py    the paper's numbers vs. results/
data/                       datasets land here; only SHA256SUMS is tracked
results/                    JSON output, as used in the paper
figures/                    fig_arena.pdf and fig_attention.pdf
```

The pooled Arena analysis and the per-domain analysis import the same
estimators from `alrl/graph.py`, so a change to the method cannot silently
apply to one and not the other.

## Reproducibility

**Seeds.** Every script fixes its own generator at import
(`np.random.default_rng(20260705)` for the two main case studies,
`20260719` for the domain stratification) and draws from it in a fixed
order, so the bootstrap and permutation p-values reproduce exactly rather
than approximately. Re-running any script overwrites its JSON with values
identical to the shipped ones.

**Data.** Neither dataset is redistributed here — both are third-party
releases under their own licences, and one is 176 MB.
`scripts/download_data.py` fetches them from the original sources and
verifies each against `data/SHA256SUMS`, which holds the digests of the
exact files behind the published results:

- Chatbot Arena votes: `lmarena-ai/arena-human-preference-55k` on
  HuggingFace (Chiang et al., 2024).
- Perceptual comparison task: `expdata.csv` and `fixations.csv` from the
  aDDM toolbox, https://github.com/goptavares/aDDM-Toolbox (Tavares, Perona
  and Rangel, 2017).

If a digest ever stops matching, the upstream file has changed since
publication; the shipped `results/` correspond to the digests listed.

**Environment.** Python 3.9.16 with numpy 1.25.2, scipy 1.11.1,
pandas 2.0.3, matplotlib 3.7.2, on macOS (Apple Silicon), CPU only, under
2 GB of memory. Nothing here is version-sensitive; any recent release of
those four packages reproduces the numbers. The 176 MB Arena CSV is the only
appreciable resource cost.

**Known non-determinism.** None. The only randomness is the seeded bootstrap
and permutation draws.

## Notes on interpretation

The two caveats the paper states are worth repeating next to the code.
Arena votes aggregate over prompts and annotators, so cyclic energy can also
arise from aggregation rather than from per-query attention, and the
analysis conditions on the pairs the platform chose to sample; what case
study 1 establishes is a statistical rejection of every scalar score for this
comparison data, which is consistent with, but not unique evidence for, the
attention mechanism. Case study 2's task is perceptual rather than
preferential, and response time is endogenous to difficulty, so it shows the
channel's ingredients in a controlled comparison task rather than in RLHF
annotation itself.

The domain stratification in Appendix D is reported as suggestive rather
than confirmatory, and the per-domain p-values in
`results/arena_domain_results.json` are why: per-domain graphs are too
sparse for a powered test, and only the ordering of the point estimates is
claimed.

## Citation

```bibtex
@inproceedings{xing2027attention,
  title     = {Attention-Limited Reward Learning: Information-Theoretic Limits of Human Comparisons},
  author    = {Xing, Wenqian},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Licence

MIT, see `LICENSE`. The datasets are covered by their own upstream licences.
