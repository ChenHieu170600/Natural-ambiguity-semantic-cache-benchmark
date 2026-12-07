# Pre-registration: query rewrite + cascade

Written and committed 2026-11-08, before the box starts and before any data for this test exists.

## Question

If a small model first rewrites each incoming query into a full, correctly spelled question, does the cascade
(NLI first, LLM judge only in NLI's unsure zone) clearly beat both NLI alone and the LLM judge alone on messy queries?

## Method (new piece: the rewrite step)

1. **Rewrite:** `Qwen/Qwen3-1.7B` (Apache-2.0), thinking off, temperature 0, max 64 tokens, prompt fixed in `box_rw.py`.
   It sees **only the incoming query**, never the stored question, so it cannot copy the stored question.
   It is applied to every incoming query (clean ones too), because a real cache cannot tell which queries are messy.
   Empty output → the raw query is used.
2. **Cascade** on (stored question, rewritten query): unchanged from `i2_cascade_fresh` (same NLI, same judge prompt,
   same calibration grid and budgets, calibrated on the calibration split only).

## Fresh data (`prep_rw.py`, deterministic)

| Set | Source | Questions | Calibration / test |
|---|---|---|---|
| **Primary** | ASQA **train**, rows 1200-2399 of the same seed-1 order (disjoint from the 1,200 used in `i2_cascade_fresh`; overlap printed and must be 0) | 1,200 | 400 / 800 |
| Replication | AmbigQA **train** (light; never used), questions also in ASQA removed, seed 3 | 300 | 100 / 200 |

Paraphrases: Mistral-7B-Instruct-v0.2-AWQ, same prompt and sampling as before. Noise K and KT: functions copied verbatim.

## Arms (all on the same pairs)

NLI alone, judge alone, cascade, each on **raw** and on **rewritten** incoming queries. Single checkers: cut-off for 70% paraphrase reuse.

## Decision rule (primary: ASQA, keywords + typos, cascade with rewrite, 20% budget)

Let best = min(NLI alone **raw**, judge alone **raw**), i.e. the best existing single checker without our pipeline.

| Verdict | Rule |
|---|---|
| **PASS** | wrong ≤ 0.6 × best, **and** CI upper < best, **and** paraphrase reuse ≥ 65%, **and** judge calls ≤ 25% |
| **FAIL** | wrong ≥ 0.85 × best |
| **PARTIAL** | Otherwise |

**Rewrite's own contribution (secondary):** paired bootstrap of (raw cascade − rewrite cascade) wrong reuse at 20% budget on the primary set. "Rewrite helps" if the 95% CI lower bound is > 0.
The same rule on AmbigQA is the replication verdict. Clean and keywords-only cells, other budgets, rewrite-only single checkers and rewrite speed are descriptive.

**Harm check (descriptive, reported prominently):** on clean queries, whether the rewrite cascade serves more wrong answers than the raw cascade.

CIs: bootstrap over ambiguous questions, 2,000 resamples, seed 0. No threshold changes after seeing results.
The GPU machine (1× NVIDIA L4), stopped after outputs are fetched and checked. Expected cost under $2.
