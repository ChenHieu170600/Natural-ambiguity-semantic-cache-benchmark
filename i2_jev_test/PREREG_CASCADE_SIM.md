# Pre-registration: cascade simulation on existing outputs

Written and committed 2026-11-08, before the simulation runs. CPU only, no new model calls.

## Honest status of this test

This is a **feasibility check on data we have already looked at**. The exploratory note (`ANALYSIS_2026-11-08.md`) already saw that NLI and judge errors barely overlap. A pass here only justifies building the method and testing it on fresh data; it is not evidence for the paper.

## Method simulated

For each (stored, new) pair, with NLI score n and judge P(yes) j (existing outputs `out/nli*.json`, `out/judge_*.json`):

- n ≥ hi → reuse (no judge call)
- n < lo → do not reuse (no judge call)
- otherwise → call the judge; reuse if j ≥ tj

The query-rewrite step is NOT included (it needs new model runs).

## Calibration (calibration split only)

Grid: lo and hi over the 0, 2.5, ..., 100th percentiles of n on calibration pairs (lo ≤ hi); tj over the same percentiles of j.
Pick the setting that minimises calibration wrong reuse, subject to calibration paraphrase reuse ≥ 70% and the share of calibration pairs sent to the judge ≤ budget B. Ties: fewer judge calls, then higher paraphrase reuse.
Budgets reported: 10%, 20% (primary), 30%, 50%, 100%.

## Metrics (test split)

Wrong reuse on facet pairs, paraphrase reuse, share of pairs sent to the judge, 95% CI by bootstrap over ambiguous questions (2,000 resamples, seed 0).
Reference rows: NLI alone and judge alone, both at 70% reuse (from earlier results).

## Decision rule (primary: keywords + typos, B = 20%)

| Verdict | Rule |
|---|---|
| **PROMISING** | Test wrong reuse ≤ 5.0%, test paraphrase reuse ≥ 65%, judge calls ≤ 25% of test pairs |
| **NOT WORTH IT** | Test wrong reuse ≥ 7.5% |
| **MARGINAL** | Otherwise |

Clean and keywords-only conditions are reported, descriptive only.
