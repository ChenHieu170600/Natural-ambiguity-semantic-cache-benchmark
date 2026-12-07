# Stress-test result (primary variant KT): **PARTIAL**. NLI degrades about 10× but is still the best checker

**Run:** 2026-11-08, CPU only, no cost. Rule: `PREREG_STRESS.md` (commit 2942257, written before scoring). Numbers: `results_stress.json`.

Variant K (keyword-style without typos) is secondary and was **still running** when this was written. Its results will be appended.

## Primary: KT (keyword-style + 2 typos), θ recalibrated on stressed calibration paraphrases, 70% target

| Checker | Unsafe, clean inputs (step 1) | **Unsafe, KT inputs** | 95% CI | Paraphrase acceptance on test |
|---|---|---|---|---|
| **NLI mutual entailment** | 0.8% | **8.6%** | 6.2–11.2% | 70% |
| Laya | 4.3% | 19.9% | 16.1–23.9% | 71% |
| Cross-encoder | 9.4% | 27.2% | 22.0–33.0% | 67% |
| Cosine (MiniLM) | 39.3% | 45.2% | 39.0–51.7% | 66% |

**Verdict: PARTIAL.**
- NLI's 8.6% is above the 3% HOLD bar and below the 10% BREAK bar.
- No other arm comes within 30% of it.

## Carry-over: the threshold tuned on clean paraphrases, applied to KT inputs

| Checker | Paraphrases still reused | Unsafe |
|---|---|---|
| NLI | **23%** (down from 70%) | 0.4% |
| Laya | 24% | 3.0% |
| Cross-encoder | 0.2% | 0.2% |
| Cosine | 1.5% | 0.3% |

A cache tuned on clean paraphrases stays safe on sloppy queries, but **loses most of its savings**: NLI reuses only 23% of true paraphrases.

## Reading

1. **Sloppy user queries break every checker.** On clean paraphrases NLI looked solved at 0.8%. On keyword-style queries with typos it rises to 8.6% at the same reuse rate. Laya and the cross-encoder fall much further, to 20% and 27%.
2. **NLI is still clearly the best** cheap checker, about 2.3× better than Laya.
3. **The problem is not solved.** At realistic query messiness, the best cheap check either:
   - serves about 9% wrong answers, or
   - keeps the error near zero but reuses only about a quarter of paraphrases.
4. **This reopens room for a method:** a checker that stays safe on messy, keyword-style queries without losing reuse. Any such method needs its own new pre-registration; it must not be tuned on this test.

## Limitations

- The transforms are synthetic: keyword-style queries plus typos.
- Under-specified queries, which drop a needed qualifier, are not covered.
- One dataset.

## Secondary: K (keyword-style, no typos), recalibrated, 70% target (added after the run finished)

| Checker | Unsafe | 95% CI | Carry-over paraphrase acceptance |
|---|---|---|---|
| NLI | 3.6% | 2.4–5.2% | 26% |
| Laya | 9.7% | 7.2–12.4% | 31% |
| Cross-encoder | 20.3% | 15.7–25.4% | 1.4% |
| Cosine | 36.3% | 30.2–42.8% | 19% |

Keyword style alone raises NLI from 0.8% to 3.6%. Typos add the rest, up to 8.6%. The ranking does not change.

## Also completed: Qwen3-1.7B readout on clean inputs (descriptive, step 1)

| Measure | Value |
|---|---|
| Unsafe | 1.2% |
| Paraphrase acceptance | 64%; the 70% target was not reached because of tied scores |
| CPU time | 934 ms per check |
