# Result: query rewrite + cascade

Pre-registration: `PREREG.md` (commit d473ef8, before the box started). Output: `results.json`, `rewrites.json`, `rewrite_timing.json`.
The GPU machine (1× NVIDIA L4) ran 15:55-17:34 UTC on 2026-11-08, about $1.30, and is stopped. Analysis ran on the box; archive md5 matched after transfer.
Fresh data: ASQA train rows 1200-2399 (0 overlap with the earlier 1,200), AmbigQA train 300 questions.

## Verdicts

| | Result |
|---|---|
| **Primary: ASQA, keywords + typos, rewrite cascade, 20% budget** | **PARTIAL** |
| Rewrite's own contribution (paired CI of raw − rewrite cascade) | **Does not help** (−0.09 to +1.18 points; includes 0) |
| Replication: AmbigQA, keywords + typos | **PARTIAL** |

## Primary: ASQA (800 test questions, 4,498 wrong pairs, 4,385 paraphrases), keywords + typos

| Method | Wrong reuse (CI) | Paraphrase reuse | Judge calls |
|---|---|---|---|
| NLI alone, raw | 6.9% (5.7-8.1) | 69% | 0% |
| Judge alone, raw | 8.6% (7.3-10.0) | 72% | 100% |
| NLI alone, rewritten | 5.4% (4.5-6.4) | 69% | 0% |
| Judge alone, rewritten | 10.5% (9.2-12.0) | 70% | 100% |
| Cascade, raw (20%) | 4.85% (3.9-5.8) | 70% | 22% |
| **Cascade, rewritten (20%)** | **4.27% (3.5-5.1)** | 70% | 18% |

best = 6.87%; PASS needed ≤ 4.12% (0.6 × best). 4.27% is 0.62 × best, CI upper 5.1% < 6.87%, FAIL line 5.84% → PARTIAL.

## Replication: AmbigQA (200 test questions, 4,562 wrong pairs, 1,874 paraphrases), keywords + typos

| Method | Wrong reuse (CI) | Judge calls |
|---|---|---|
| NLI alone, raw | 3.6% (2.5-4.9) | 0% |
| Judge alone, raw | 4.3% (3.0-5.8) | 100% |
| Cascade, raw (20%) | 2.0% (1.1-3.1) | 14% |
| **Cascade, rewritten (20%)** | **2.6% (1.8-3.6)** | 14% |

best = 3.57%; rewrite cascade is 0.74 × best → PARTIAL. Paired raw − rewrite: −1.27 to −0.02 points, so here the rewrite made the cascade slightly worse.

## Harm check and other cells (descriptive)

| Wrong reuse, cascade 20% | ASQA raw / rewritten | AmbigQA raw / rewritten |
|---|---|---|
| Clean | 0.42% / 0.47% | 0.22% / 0.20% |
| Keywords only | **2.07% / 2.89%** (rewrite worse, CI −1.33 to −0.36) | 0.72% / 0.88% |

## Why the rewrite step did not work

The 1.7B rewriter often did not produce a question and sometimes "corrected" typos into the wrong word (random ASQA examples):

| Clean original | Rewriter output from the messy query |
|---|---|
| When did nationwide colour tv start in the uk? | Nationwide **cloud** tv strat uk |
| Who played teen diana in the movie lights out? | **Laid** teen Diana movie lights out |
| Who was the country that won the gold medal for women's curling in sochi? | **County** won gold medal in women's curling sochi |
| Who won the men's FIFA world cup in 2010? | Won men's FIFA World Cup 2010 |

It helps NLI a little on typo queries (6.9% → 5.4%) but makes the judge worse (8.6% → 10.5%) and hurts keyword-only queries. Speed was fine: about 220-280 rewrites per second on the L4 (batched).

## Notes

- The plain cascade (no rewrite) again beats both single checkers in every cell, on fresh data for the second time: ASQA KT 4.85% vs 6.87% (29% fewer), AmbigQA KT 2.0% vs 3.57% (44% fewer), at 14-22% judge calls. These are descriptive here; the cascade's own pre-registered test was `i2_cascade_fresh`.
- Single-checker rankings flip between test sets (here NLI beats the judge on KT; in `i2_cascade_fresh` the judge beat NLI). The cascade is stable across both.
