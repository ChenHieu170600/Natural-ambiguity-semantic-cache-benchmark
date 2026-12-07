# Pre-registration: our checkers on an existing benchmark (Cliffs and Slopes)

Written and committed 2026-11-08, before any checker is scored on this data.

## Question

Do the reuse checkers rank the same way on the existing Cliffs and Slopes benchmark as on our ASQA pairs?
In particular, does our method (Laya gating) beat the off-the-shelf NLI baseline here?

## Data (fixed)

- `tedbelford/cliffs-and-slopes-semantic-cache`, `data/benchmark.jsonl`.
- Only the English CC BY 4.0 domains: `academic_nlp`, `tech_docs`, `medical`
  (excludes `university_admin`, CC BY-NC-SA, and `vietnamese_admin_edu`, because the NLI model is English-only).
- Sample 600 seeds, 200 per domain, `random.Random(20261108)` over sorted seed ids. All variants of each sampled seed are used.
- Split by seed: the first 67 shuffled seeds of each domain are calibration (201 seeds), the other 133 per domain are test (399 seeds).
- Pair = (seed_question as the stored question, variation as the new question). Label from the benchmark:
  invariant axes P1-P3 = should reuse (HIT); slope N1-N2 and cliff N3-N6 = should not reuse (MISS).
  P3 is the benchmark's own "surface noise" axis (messy user typing), so it doubles as an existing messy-query test.

## Arms (frozen code from `i2_jev_test/run_checkers.py`, same prompts, no tuning)

| Arm | Role |
|---|---|
| `cos` MiniLM-L6-v2 cosine | Baseline (plain cache) |
| `cosbge` bge-small-en-v1.5 cosine | Baseline (plain cache) |
| `xenc` bge-reranker-v2-m3 | Baseline (cheap checker) |
| `nli` DeBERTa-v3-large, min of both entailment directions | Baseline (cheap checker) |
| `laya` Laya, same instruction and criteria as before | **Ours** (decision-model gating) |

FacetCache v2 (ours) is not run: it needs GPU generation of look-alike questions per stored answer. Qwen readouts are not run (too slow on CPU, and informational only).

## Procedure and metrics

1. On calibration seeds, set each arm's cut-off so it reuses 70% of HIT pairs (also 50% and 90%).
2. Apply unchanged to test seeds.
3. **Primary metric:** share of MISS pairs reused (wrong reuse) on test seeds at the 70% cut-off.
   Secondary: per group (slope, cliff), per axis, HIT reuse per axis (especially P3), error-target check (cut-off for ≤5% wrong on calibration, measured on test).
4. 95% CIs: cluster bootstrap over test seeds, 2,000 replicates, seed 0.

## Decision rules (fixed now)

- **Method alive on this benchmark:** Laya's wrong-reuse rate is at least 30% lower than NLI's, and the CI of the paired difference (NLI − Laya) excludes 0.
- **NLI confirmed:** NLI's rate is lower than Laya's and the paired-difference CI excludes 0.
- Otherwise: **tie**.
- **Ranking consistency:** report whether the order of the five arms on the primary metric matches the ASQA clean order
  (nli < laya < xenc < cosbge < cos). Spearman correlation is reported; no threshold, descriptive only.
- **Benchmark gap:** report the ratio of each arm's wrong reuse on ASQA (clean, 70%) to its wrong reuse here. Descriptive only.

No threshold above will be changed after seeing results.
