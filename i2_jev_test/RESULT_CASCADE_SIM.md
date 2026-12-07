# Result: cascade simulation (NLI first, LLM judge only when unsure)

Pre-registration: `PREREG_CASCADE_SIM.md` (commit fd48e55). Code: `sim_cascade.py`. Output: `results_cascade_sim.json`. CPU, 9 s, no new model calls.

## Verdict: PROMISING (feasibility only)

Primary (keywords + typos, judge budget 20%, test split): **4.2% wrong reuse** (CI 2.9-5.7%), 70.2% paraphrase reuse, judge called on 21.7% of pairs.

| Keywords + typos, test | Wrong reuse | Paraphrase reuse | Judge calls |
|---|---|---|---|
| NLI alone | 8.6% | ~70% | 0% |
| LLM judge alone | 9.4% | ~67% | 100% |
| **Cascade, 10% budget** | 6.0% | 69.8% | 8.3% |
| **Cascade, 20% budget (primary)** | **4.2%** | 70.2% | 21.7% |
| Cascade, 30% budget | 5.4% | 69.4% | 32.5% |
| Cascade, 50% / 100% budget | 5.9% | 68.7% | 52.6% |

Descriptive: keywords only, 2.8% at 15% judge calls (NLI alone 3.6%); clean, 0.55% at 14% judge calls (NLI alone 0.8%).

## Caveats

- Feasibility on data already inspected: the complementary-error pattern was seen before this test was written. Confirmation needs fresh data.
- Results are not monotonic in the budget: allowing more judge calls gives worse test results (5.4-5.9%). The calibration set (~100 ambiguous questions) is small and the three-cut-off grid overfits it. The primary CI upper bound (5.7%) is above the 5% bar.
- The judge alone is 9.4%, yet the cascade is 4.2%: the gain comes from using each model where it is reliable, not from the judge being better.
- No query-rewrite step; messy queries are rule-generated.
