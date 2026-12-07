# Published-baseline comparison

Wrong reuse is the percentage of held-out wrong-meaning pairs served from cache; lower is better. Brackets are the preregistered 95% `aid`-cluster bootstrap interval. Every feasible method is calibrated to at least 70% paraphrase reuse on calibration data. `cascade` is the existing raw-query 20% judge-budget result.

| Dataset | Style | Method | Wrong reuse [95% CI] | Test paraphrase reuse | Versus cascade (paired CI) |
|---|---|---|---:|---:|---|
| asqa | clean | cascade | 0.42% [0.20, 0.68] | 71.68% | reference |
| asqa | clean | nli | 0.58% [0.28, 0.93] | 68.78% | inconclusive |
| asqa | clean | judge | 0.58% [0.35, 0.84] | 72.25% | inconclusive |
| asqa | clean | cosine_minilm | 43.26% [39.42, 47.12] | 69.51% | cascade_better |
| asqa | clean | cosine_bge_small | 26.90% [23.84, 29.99] | 69.58% | cascade_better |
| asqa | clean | vcache_minilm | infeasible | — | — |
| asqa | clean | vcache_bge_small | infeasible | — | — |
| asqa | clean | krites_minilm | 43.26% [39.42, 47.12] | 69.51% | cascade_better |
| asqa | clean | krites_bge_small | 26.90% [23.84, 29.99] | 69.58% | cascade_better |
| asqa | clean | groundedcache | 43.80% [40.00, 47.63] | 70.03% | cascade_better |
| asqa | K | cascade | 2.07% [1.55, 2.70] | 70.33% | reference |
| asqa | K | nli | 3.05% [2.34, 3.80] | 69.85% | cascade_better |
| asqa | K | judge | 6.36% [5.24, 7.61] | 73.11% | cascade_better |
| asqa | K | cosine_minilm | 41.42% [37.76, 44.91] | 69.26% | cascade_better |
| asqa | K | cosine_bge_small | 28.72% [25.79, 31.94] | 70.56% | cascade_better |
| asqa | K | vcache_minilm | infeasible | — | — |
| asqa | K | vcache_bge_small | infeasible | — | — |
| asqa | K | krites_minilm | 41.42% [37.76, 44.91] | 69.26% | cascade_better |
| asqa | K | krites_bge_small | 28.72% [25.79, 31.94] | 70.56% | cascade_better |
| asqa | K | groundedcache | 41.46% [37.83, 44.96] | 69.35% | cascade_better |
| asqa | KT | cascade | 4.85% [3.91, 5.80] | 70.19% | reference |
| asqa | KT | nli | 6.87% [5.72, 8.11] | 69.14% | cascade_better |
| asqa | KT | judge | 8.58% [7.27, 9.96] | 72.36% | cascade_better |
| asqa | KT | cosine_minilm | 48.15% [45.10, 51.25] | 70.47% | cascade_better |
| asqa | KT | cosine_bge_small | 37.57% [34.67, 40.48] | 70.88% | cascade_better |
| asqa | KT | vcache_minilm | infeasible | — | — |
| asqa | KT | vcache_bge_small | infeasible | — | — |
| asqa | KT | krites_minilm | 48.15% [45.10, 51.25] | 70.47% | cascade_better |
| asqa | KT | krites_bge_small | 37.57% [34.67, 40.48] | 70.88% | cascade_better |
| asqa | KT | groundedcache | 50.11% [47.06, 53.29] | 72.04% | cascade_better |
| ambig | clean | cascade | 0.22% [0.07, 0.43] | 69.10% | reference |
| ambig | clean | nli | 0.31% [0.05, 0.61] | 66.97% | inconclusive |
| ambig | clean | judge | 0.24% [0.09, 0.44] | 74.55% | inconclusive |
| ambig | clean | cosine_minilm | 27.05% [22.46, 31.99] | 70.49% | cascade_better |
| ambig | clean | cosine_bge_small | 12.32% [9.86, 14.88] | 70.33% | cascade_better |
| ambig | clean | vcache_minilm | infeasible | — | — |
| ambig | clean | vcache_bge_small | infeasible | — | — |
| ambig | clean | krites_minilm | 27.05% [22.46, 31.99] | 70.49% | cascade_better |
| ambig | clean | krites_bge_small | 12.32% [9.86, 14.88] | 70.33% | cascade_better |
| ambig | clean | groundedcache | not_run | — | — |
| ambig | K | cascade | 0.72% [0.35, 1.17] | 66.65% | reference |
| ambig | K | nli | 0.92% [0.41, 1.62] | 67.77% | inconclusive |
| ambig | K | judge | 2.43% [1.60, 3.37] | 67.18% | cascade_better |
| ambig | K | cosine_minilm | 30.73% [25.30, 36.70] | 75.51% | cascade_better |
| ambig | K | cosine_bge_small | 14.99% [11.83, 18.54] | 72.31% | cascade_better |
| ambig | K | vcache_minilm | infeasible | — | — |
| ambig | K | vcache_bge_small | infeasible | — | — |
| ambig | K | krites_minilm | 30.73% [25.30, 36.70] | 75.51% | cascade_better |
| ambig | K | krites_bge_small | 14.99% [11.83, 18.54] | 72.31% | cascade_better |
| ambig | K | groundedcache | not_run | — | — |
| ambig | KT | cascade | 1.99% [1.14, 3.06] | 70.38% | reference |
| ambig | KT | nli | 3.57% [2.47, 4.94] | 68.41% | cascade_better |
| ambig | KT | judge | 4.32% [3.01, 5.76] | 69.58% | cascade_better |
| ambig | KT | cosine_minilm | 43.49% [38.31, 49.08] | 74.97% | cascade_better |
| ambig | KT | cosine_bge_small | 31.89% [27.28, 36.67] | 76.04% | cascade_better |
| ambig | KT | vcache_minilm | infeasible | — | — |
| ambig | KT | vcache_bge_small | infeasible | — | — |
| ambig | KT | krites_minilm | 43.49% [38.31, 49.08] | 74.97% | cascade_better |
| ambig | KT | krites_bge_small | 31.89% [27.28, 36.67] | 76.04% | cascade_better |
| ambig | KT | groundedcache | not_run | — | — |

## Verdicts

- **vCache:** Infeasible at the 70% operating point for both CPU embedders. The pair-controlled fresh stream gives each cached question too little feedback to clear vCache's six-observation cold start often enough. Ground-truth feedback on explorations was optimistic, so this is a workload-fit failure rather than a verifier-quality failure.
- **Krites:** Identical to its static cosine serving policy on every fresh pair, by design. Its asynchronous judge can improve only later reuse of a promoted key; there are no repeated incoming keys here. It therefore adds background judge work without changing current-request safety.
- **GroundedCache:** See ASQA rows. AmbigQA is not run because the supplied data has no licensed evidence corpus. The implementation uses ASQA annotation `knowledge.content`, BM25 top-5 evidence, evidence-set overlap, fixed corpus versions, and the paper's default lexical support gate.
- **Static cosine:** Included as the serving baseline underlying Krites and to expose embedding sensitivity.

A baseline is declared worse than the cascade only where `baseline - cascade` has a paired bootstrap interval entirely above zero. `inconclusive` means that interval includes zero; it does not establish equivalence.

## Cost and implementation notes

- MiniLM embedding pass: 82.034 CPU-s total. BGE-small pass: 157.243 CPU-s total. Each policy check then needs one dot product.
- GroundedCache: 350.675 CPU-s for BM25 retrieval and 3.212 CPU-s for lexical evidence-support scoring over all ASQA conditions. Each pair uses two BM25 lookups (stored and incoming, memoized in this run) and one lexical support check.
- Krites `background_judge_calls` in `results.json` is calls per test request. Judge scores were precomputed, so no new judge latency is claimed.
- vCache `policy_cpu_ms_per_request` excludes embedding time and reports online logistic-policy CPU cost. Exploration invokes the answer backend in deployment; this experiment supplies correctness feedback directly and does not run a generator.
- Cascade and single-check costs were generated by the source experiment; this report preserves its judge-call fraction and does not invent missing wall-clock measurements.

## Deviations and caveats

- The official [vCache repository](https://github.com/vcache-project/vCache) is CC BY-NC-ND 3.0, not permissively licensed. This experiment independently implements the published policy equations instead of copying or importing that code. The inspected revision was `50694eebf0c870231030f73707cb6543d47f0411`.
- vCache is pair-controlled to retain exactly the cascade candidates. Its full system would add incorrect explorations to a global mutable nearest-neighbor cache, which can change later candidates; that behavior is intentionally excluded because it would stop measuring the same pairs.
- The official package default embedder is OpenAI `text-embedding-3-small`, which is proprietary, API-only, and outside the CPU/no-credential rules. The paper's GTE-large model was not added because the two requested small CPU models already consumed the bounded run and GTE-large is not the package default.
- GroundedCache is a policy-level adaptation. The source paper uses a RAG system and defaults to lexical answer support. The preregistered CPU DeBERTa-large NLI support run did not finish within the fixed 30-minute command budget and produced no scores, so the completed run uses the paper's deterministic lexical content-token support gate rather than changing to a smaller unregistered NLI model. ASQA's `knowledge` field is nested under annotations; records with null content are excluded. G3 always passes because this is a static corpus.
- Krites verifier thresholds are recorded but cannot affect a triggering request. Counting its precomputed judge as a synchronous hit would contradict the published algorithm.

## Sources

- [vCache paper](https://arxiv.org/abs/2502.03771) and [official code](https://github.com/vcache-project/vCache)
- [GroundedCache paper](https://arxiv.org/abs/2605.27494)
- [Krites paper](https://arxiv.org/abs/2602.13165)

Content from the linked papers and repository was rephrased for compliance with licensing restrictions.
