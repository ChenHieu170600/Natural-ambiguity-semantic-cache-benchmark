# Result: E1 repeated-query stream — **C5 holds**

Run 2026-11-11 on CPU (14 workers, 20 min). Rules: `PREREG.md` (commit 5c7bf09), applied exactly; no rescue.
Data: i2_rewrite_cascade test splits (ASQA 800 q, AmbigQA 200 q), existing NLI/judge/cosine scores. Each incoming
query recurs with Zipf(1.0) frequency, stream length 10x the distinct queries (ASQA 88,830 and AmbigQA 64,360 requests
per seed), 5 seeds. Every method is calibrated on the calibration streams to >= 70% occurrence-weighted paraphrase reuse.
vCache: per-entry logistic thresholds, delta = 0.05, gold feedback after every served answer. Krites: static cosine plus
background judge promotion that applies only to later identical keys.

Run notes: the committed code was run unchanged (`validate` reproduced the earlier vCache thresholds exactly, 168 compared, max diff 0.0), then `run`.

## Decision rule

- **A** (cascade lowest wrong reuse among feasible methods in >= 5 of 6 cells): **6 of 6. Holds.**
- **B** (KT cells: paired 95% CI of best vCache/Krites minus cascade entirely above 0): ASQA KT lower bound +2.9 points
  (vCache) and +7.7 points (Krites); AmbigQA KT +3.3 (vCache) and +2.2 (Krites). **Holds.**
- **C5 holds.**

## Wrong reuse on test wrong-meaning pairs over the stream (lower is better)

| Dataset | Noise | Cascade | NLI | Judge | Krites (best emb.) | vCache (best emb.) | Cosine (best emb.) |
|---|---|---:|---:|---:|---:|---:|---:|
| ASQA | clean | **0.39%** [0.18, 0.66] | 0.71% | 0.54% | 1.57% | 5.97% (infeasible: 11.8% reuse) | 31.3% |
| ASQA | K | **1.08%** [0.70, 1.56] | 1.74% | 6.91% | 9.79% | 6.10% (infeasible) | 27.7% |
| ASQA | KT | **2.23%** [1.55, 3.11] | 3.59% | 6.23% | 15.07% | 5.98% (infeasible) | 26.2% |
| AmbigQA | clean | **0.06%** [0.01, 0.13] | 0.29% | 0.14% | 0.27% | 5.68% (infeasible) | 14.5% |
| AmbigQA | K | **0.76%** [0.21, 1.62] | 1.15% | 3.69% | 3.53% | 5.70% (infeasible) | 11.3% |
| AmbigQA | KT | **1.48%** [0.70, 2.50] | 2.93% | 5.96% | 6.32% | 5.76% (infeasible) | 33.4% |

Paraphrase reuse on test: cascade 59-78%, others 64-83% (AmbigQA KT cascade 59.0% is the lowest; calibration reached
70% but test reuse dropped). Judge calls per request: cascade 0.09-0.19 (0.011-0.023 with answer memoisation on
repeated keys), Krites 0.10 background, judge 1.0.

## Reading

1. **vCache never reaches 70% paraphrase reuse even with repeats and perfect feedback.** It holds its error bound
   (about 6% wrong, near delta = 0.05) by reusing only 11-19% of paraphrases. In this workload the bound is kept by
   refusing, not by separating meanings. This is a fair-setting confirmation of the earlier result, not an artefact
   of unrepeated queries.
2. **Krites with repeats is better than plain cosine but still 4-7x worse than the cascade on messy queries**, because
   the background judge only helps later repeats of the same key.
3. **Against NLI alone, the cascade cuts wrong reuse by 35-80%** (paired CI excludes 0 in 5 of 6 cells; ASQA clean vs
   the judge is inconclusive).
4. Caveat: scores come from the same NLI/judge model outputs as earlier runs; the stream changes which pairs are
   weighted and how vCache/Krites learn, not the underlying checker scores. Noise is still rule-made (K, KT); E2 adds
   real misspellings.
