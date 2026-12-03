# Datasets

Both datasets are public third-party releases. Neither is redistributed
here; `python scripts/download_data.py` fetches them into this directory and
verifies them against `SHA256SUMS`, which holds the digests of the exact
files behind the results in `../results/`. Only `SHA256SUMS` and this file
are tracked.

## `arena55k.csv` — case study 1 (176 MB)

Human preference votes from Chatbot Arena, released as
[`lmarena-ai/arena-human-preference-55k`](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-55k)
(Chiang et al., 2024). Downloaded as `train.csv` and renamed.

57,477 battles between 64 language models. The analysis uses five columns —
`model_a`, `model_b`, `winner_model_a`, `winner_model_b`, `winner_tie` — and
`prompt` additionally for the domain stratification. Prompts and responses
are otherwise untouched; nothing is generated, scored, or re-annotated.

The dataset is chosen because its votes are real human comparisons of the
kind RLHF pipelines consume, at enough volume per model pair for the cycle
test to have power. Whatever it aggregates over — prompts, annotators — it
is the comparison data that scalar reward models are actually fit to.

## `addm_expdata.csv`, `addm_fixations.csv` — case study 2 (5 MB together)

The perceptual decision dataset distributed with the
[aDDM toolbox](https://github.com/goptavares/aDDM-Toolbox) (Tavares, Perona
and Rangel, 2017), as `addm_toolbox/data/expdata.csv` and
`addm_toolbox/data/fixations.csv`.

25 participants, 31,854 trials. `expdata.csv` gives `parcode`, `trial`,
`rt` (ms), `choice`, and the two stimulus angles `item_left` / `item_right`;
`fixations.csv` gives per-trial dwell time by fixated item.

This dataset is used because it measures both things the theory needs at
once, which preference datasets do not: the deliberative gap is
experimenter-controlled ground truth rather than a rating proxy, and the
evaluator's information acquisition is recorded as response time and gaze.
The cost is that the task is perceptual rather than preferential — a caveat
the paper states in Appendix E of the extended version.
