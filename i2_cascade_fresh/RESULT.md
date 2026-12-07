# Result: cascade on fresh data

Pre-registration: `PREREG.md` (commit 40bdf9a, before the box started). Output: `results.json`; NLI sanity check: `sanity_nli.json`.
The GPU machine (1× NVIDIA L4) ran 11:47-12:39 UTC on 2026-11-08, about $0.70, and is stopped.
The analysis ran on the GPU machine because the local environment was unavailable; `results.json` md5 matches between box and local copy.

**Sanity check: passed.** Box GPU NLI vs local CPU CrossEncoder on 300 items: max abs diff 0.00003.

## Verdicts

| | Rule result |
|---|---|
| **Primary: ASQA train, keywords + typos, 20% budget** | **PARTIAL** |
| Replication: AmbigQA, keywords + typos, 20% budget | **FAIL** |

## Primary: ASQA train (800 test questions, 4,646 wrong pairs, 4,453 paraphrases)

| Keywords + typos | Wrong reuse (CI) | Paraphrase reuse | Judge calls |
|---|---|---|---|
| NLI alone | 7.4% (6.0-8.9) | 68% | 0% |
| Judge alone | 6.7% (5.7-7.8) | 72% | 100% |
| Cascade 10% | 5.3% (4.2-6.6) | 68% | 9% |
| **Cascade 20% (primary)** | **4.35% (3.3-5.5)** | 69% | 16% |
| Cascade 30% | 3.6% (2.8-4.5) | 69% | 23% |
| Cascade 50%/100% | 3.2% (2.5-3.9) | 68% | 38% |

Best single = 6.7%. PASS needed ≤ 4.0% (0.6 × 6.7); the cascade gave 4.35%, with CI upper 5.5% < 6.7%. FAIL line was 5.7%. → PARTIAL (a 35% reduction, short of the 40% bar).

## Replication: AmbigQA (150 test questions, 3,010 wrong pairs, 1,324 paraphrases)

| Keywords + typos | Wrong reuse (CI) | Paraphrase reuse | Judge calls |
|---|---|---|---|
| NLI alone | 6.3% (4.3-8.6) | 68% | 0% |
| Judge alone | 3.2% (2.2-4.3) | 69% | 100% |
| **Cascade 20%** | **2.8% (1.9-3.9)** | 72% | 27% |

Best single = 3.2% (the judge). FAIL line 2.7%; the cascade gave 2.8%, and used 27% judge calls (> 25%). → FAIL.

## Descriptive

| Wrong reuse | ASQA NLI / judge / cascade 20% | AmbigQA NLI / judge / cascade 20% |
|---|---|---|
| Clean | 0.86% / 0.56% / 0.34% | 0.86% / 0.30% / 0.23% |
| Keywords | 3.3% / 5.1% / 2.0% | 2.9% / 3.0% / 1.4% |

- With the 3x larger calibration set, results now improve as the budget grows (ASQA: 5.3 → 4.35 → 3.6 → 3.2%). The non-monotonic pattern in the feasibility run was overfitting.
- The cascade is lowest of the three in every one of the 6 dataset × query-style cells, but the margin over the better single checker varies: large where NLI and the judge are similar (ASQA KT, both K cells), small where the judge alone is already strong (AmbigQA KT).
- On AmbigQA the judge alone is about twice as safe as on ASQA under keywords + typos (3.2% vs 6.7%), so which single checker is best depends on the dataset.
