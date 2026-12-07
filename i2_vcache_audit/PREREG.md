# Preregistration: vCache audit rerun

Date fixed: 2026-11-10, before the audit rerun.

The rerun uses the original ASQA/AmbigQA items, split assignments, `clean`/`K`/`KT` score arrays, delta grid, seeds 0–4, fixed-pair shuffles, repeated 20x Zipf(1.0) streams, 70% calibration paraphrase-reuse feasibility rule, and test/bootstrap procedures. It invokes no model and changes no source experiment.

The vCache policy changes are limited to repository-fidelity corrections identified in `AUDIT.md`: fitted `t_hat` and `gamma` are rounded to three decimals before the confidence calculation, and a fitted non-positive slope is floored at `1e-6` rather than rejected. The logistic sign, upper confidence bound on `t`, 50-point epsilon grid, variance calculation/table, six-observation cold start, randomized `U > tau` exploitation, and exploration-only feedback remain unchanged.

The original conditional metrics remain: paraphrase reuse is `hits / paraphrase requests`, and wrong reuse is `incorrect hits / wrong-meaning requests`. The rerun additionally reports the paper's metrics: error rate is `incorrect hits / all requests`, and cache-hit rate is `all hits / all requests`. Explorations are misses, return a fresh correct answer, and enter neither numerator. Delta selection still uses the original conditional operating rule; the added metrics do not affect selection.

The fixed-pair rerun preserves the original rule that an infeasible calibration cell has no test estimate. The stream rerun preserves the original fallback rule and reports test diagnostics even for infeasible cells. The toy sanity test uses five seeded streams of 10,000 i.i.d. similarities with deterministic correctness `similarity >= 0.95`, `delta = 0.05`, and one cache entry. Its pass criterion is mean marginal returned-answer error at most `delta + 0.005`; the expected value is close to, usually slightly below, delta because approximately 95% of requests are wrong below the clean threshold.

All code is CPU-only. Native math libraries are limited to one thread and policy stream evaluation uses no more than five worker processes.
