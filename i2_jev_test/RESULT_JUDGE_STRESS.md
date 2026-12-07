# Result: LLM judge on messy queries

Pre-registration: `PREREG_JUDGE_STRESS.md` (commit 4237754, before the box started). Analysis: `analyze_judge_stress.py`, output `results_judge_stress.json`.
The GPU machine (1× NVIDIA L4) ran 11:17-11:31 UTC on 2026-11-08, about $0.25, and is stopped. Judge scoring took 54-68 s per condition for 4,324 pairs.

**Sanity check: passed.** Clean yes/no decisions agree with the earlier judge run on 99.9% of 4,324 pairs.

## Verdict: JUDGE ALSO BREAKS

Primary (keywords + typos, recalibrated to 70% paraphrase reuse, test split): **9.4% wrong reuse** (CI 6.8-12.1%), at or above the 6.2% "breaks" line.

| Condition | Judge, wrong reuse at ~70% reuse | NLI (from RESULT_STRESS.md) |
|---|---|---|
| Clean | 0.55% (CI 0.1-1.2%), at 66% reuse* | 0.8% |
| Keywords | 7.7% (CI 5.6-10.0%) | 3.6% |
| Keywords + typos | **9.4%** (CI 6.8-12.1%) | **8.6%** |

\* On clean pairs, P(yes) saturates at 1.0 for many pairs, so the cut-off cannot be placed exactly at 70%.

Judge used as a plain yes/no (no cut-off), descriptive: clean 12.6% wrong at 96% reuse; keywords 6.8% at 63%; keywords + typos 4.3% at 51%.

## Notes

- The earlier "LLM judge 5.7%" figure combined the cosine threshold with a yes/no veto. Read as a calibrated probability, the same judge is about as safe as NLI on clean pairs (0.55% vs 0.8%).
- On messy queries, the 8B judge is no safer than NLI: it is worse on keywords (7.7% vs 3.6%) and similar on keywords + typos (9.4% vs 8.6%; CIs overlap).
- No existing checker we tested (cosine, cross-encoder, NLI, Laya, 8B judge) stays below about 8% wrong on keywords + typos at 70% reuse.
- Messy queries come from our own rule-based transform, not real user logs.
