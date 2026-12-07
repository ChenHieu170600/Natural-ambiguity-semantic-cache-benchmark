# Pre-registration: cascade on fresh data

Written and committed 2026-11-08, before the box is started and before any score exists for this data.

## Question

Does the cascade (NLI first, LLM judge only in NLI's unsure zone) beat both NLI alone and the LLM judge alone on messy queries, on questions never used before?
The method and its calibration procedure are frozen from `i2_jev_test/sim_cascade.py` (feasibility: PROMISING, 4.2% vs 8.6% / 9.4%).

## Fresh data (`prep_fresh.py`, deterministic; md5 printed and checked on the box)

| Set | Source | Questions | Calibration / test | Wrong-meaning pairs |
|---|---|---|---|---|
| **Primary** | ASQA **train** (never used), seed 1 | 1,200 | 400 / 800 | 6,842 (2,196 / 4,646) |
| Replication | AmbigQA dev (light), questions also in ASQA removed, seed 2 | 224 | 74 / 150 | 7,070 (4,060 / 3,010) |

Licences: ASQA Apache-2.0, AmbigQA CC BY-SA 3.0. AmbigQA keeps only 224 questions after removing ASQA overlap, and a few questions with many readings contribute many pairs; CIs bootstrap over questions.

Paraphrases: Mistral-7B-Instruct-v0.2-AWQ, prompt and sampling identical to FacetCache v2 (2 per entry).

## Scores (`box_fresh.py`, all on the L4 box)

- Judge: Qwen3-8B-FP8, prompt identical to the judge stress test; P(yes) from first-token top-20 log-probs.
- NLI: `cross-encoder/nli-deberta-v3-large`, minimum of both entailment directions, fp32 on GPU with plain `transformers`.
- Conditions clean, K, KT with the noise functions copied verbatim from `run_checkers.py`.

**Sanity check (else the NLI arm is invalid):** on 300 random ASQA clean items, the box NLI scores match a local CPU `CrossEncoder` run (as in `run_checkers.py`) within 0.01 absolute.

## Analysis (`analyze_fresh.py`)

- NLI alone and judge alone: cut-off for 70% paraphrase reuse on calibration, applied to test.
- Cascade: grid calibration copied unchanged from `sim_cascade.py`; budgets 10/20/30/50/100%.
- CIs: bootstrap over ambiguous questions, 2,000 resamples, seed 0.

## Decision rule (primary: ASQA train test, KT, budget 20%)

Let best = min(NLI alone, judge alone) wrong reuse on the same test pairs.

| Verdict | Rule |
|---|---|
| **PASS** | cascade wrong ≤ 0.6 × best, **and** cascade CI upper < best, **and** paraphrase reuse ≥ 65%, **and** judge calls ≤ 25% |
| **FAIL** | cascade wrong ≥ 0.85 × best |
| **PARTIAL** | Otherwise |

The same rule on AmbigQA is reported as the replication verdict. Clean and K conditions, other budgets (including whether wrong reuse falls as the budget grows) and the judge's plain yes/no point are descriptive only.

No threshold above changes after seeing results. The GPU machine (1× NVIDIA L4), stopped after outputs are fetched and checked. Expected cost under $2.
