# Repeated-request stream comparison

Each split uses five 20x Zipf(1.0) streams. Wrong reuse is the share of wrong-meaning requests served a cached answer; lower is better. Reuse is paraphrase reuse. Intervals are paired-design 95% `aid`-cluster bootstrap intervals. Calibration reuse shows whether the fixed 70% operating target was reached.

| Dataset | Style | Policy | All-request wrong reuse [95% CI] | All reuse | First-occurrence wrong reuse [95% CI] | First reuse | Calibration reuse | Calibration expensive-call rate | Versus cascade (all) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| asqa | clean | cascade | 0.83% [0.24%, 1.78%] | 75.68% | 0.62% [0.34%, 0.95%] | 81.32% | 79.34% (feasible) | 17.38% judge | reference |
| asqa | clean | vcache_minilm | 42.93% [38.55%, 46.95%] | 57.27% | 16.01% [14.80%, 17.21%] | 14.05% | 51.92% (infeasible) | 52.60% explore | cascade_better |
| asqa | clean | vcache_bge_small | 52.73% [48.52%, 56.18%] | 68.31% | 18.66% [17.42%, 19.84%] | 17.05% | 61.51% (infeasible) | 43.30% explore | cascade_better |
| asqa | clean | krites_minilm | 1.12% [0.57%, 2.01%] | 81.15% | 0.09% [0.00%, 0.23%] | 0.00% | 70.96% (feasible) | 62.52% background judge | inconclusive |
| asqa | clean | krites_bge_small | 1.09% [0.55%, 2.00%] | 81.17% | 0.09% [0.00%, 0.23%] | 0.07% | 70.96% (feasible) | 62.52% background judge | inconclusive |
| asqa | K | cascade | 1.62% [0.92%, 2.72%] | 71.33% | 2.16% [1.57%, 2.77%] | 67.91% | 74.36% (feasible) | 7.64% judge | reference |
| asqa | K | vcache_minilm | 45.72% [41.09%, 49.63%] | 61.47% | 16.55% [15.29%, 17.71%] | 15.02% | 54.73% (infeasible) | 49.91% explore | cascade_better |
| asqa | K | vcache_bge_small | 54.73% [50.55%, 58.00%] | 69.82% | 19.04% [17.73%, 20.16%] | 17.36% | 63.48% (infeasible) | 41.17% explore | cascade_better |
| asqa | K | krites_minilm | 11.15% [8.41%, 14.77%] | 78.14% | 0.00% [0.00%, 0.00%] | 0.00% | 76.72% (feasible) | 56.16% background judge | cascade_better |
| asqa | K | krites_bge_small | 9.87% [7.19%, 13.43%] | 76.21% | 0.51% [0.24%, 0.84%] | 3.99% | 70.94% (feasible) | 59.37% background judge | cascade_better |
| asqa | KT | cascade | 2.58% [1.66%, 3.84%] | 64.40% | 3.31% [2.63%, 4.05%] | 63.40% | 70.10% (feasible) | 18.33% judge | reference |
| asqa | KT | vcache_minilm | 41.83% [37.95%, 45.83%] | 57.63% | 15.24% [14.24%, 16.24%] | 13.58% | 55.41% (infeasible) | 52.04% explore | cascade_better |
| asqa | KT | vcache_bge_small | 46.84% [43.16%, 50.58%] | 64.58% | 17.13% [16.02%, 18.18%] | 15.71% | 58.37% (infeasible) | 47.18% explore | cascade_better |
| asqa | KT | krites_minilm | 9.91% [7.11%, 13.37%] | 66.84% | 0.07% [0.00%, 0.16%] | 0.18% | 70.02% (feasible) | 60.95% background judge | cascade_better |
| asqa | KT | krites_bge_small | 9.86% [7.09%, 13.32%] | 66.26% | 0.00% [0.00%, 0.00%] | 0.02% | 70.02% (feasible) | 60.95% background judge | cascade_better |
| ambig | clean | cascade | 0.28% [0.04%, 0.60%] | 67.65% | 0.22% [0.07%, 0.43%] | 69.10% | 71.57% (feasible) | 9.30% judge | reference |
| ambig | clean | vcache_minilm | 49.91% [46.21%, 53.16%] | 66.76% | 28.25% [26.42%, 29.97%] | 24.13% | 69.08% (infeasible) | 44.96% explore | cascade_better |
| ambig | clean | vcache_bge_small | 55.70% [52.75%, 58.07%] | 71.66% | 31.16% [29.84%, 32.30%] | 28.37% | 78.07% (feasible) | 36.52% explore | cascade_better |
| ambig | clean | krites_minilm | 0.22% [0.07%, 0.42%] | 66.72% | 0.09% [0.00%, 0.24%] | 0.00% | 74.04% (feasible) | 80.54% background judge | inconclusive |
| ambig | clean | krites_bge_small | 0.22% [0.07%, 0.42%] | 66.72% | 0.04% [0.00%, 0.14%] | 0.00% | 74.04% (feasible) | 80.54% background judge | inconclusive |
| ambig | K | cascade | 0.53% [0.04%, 1.25%] | 58.13% | 0.39% [0.11%, 0.76%] | 58.70% | 71.56% (feasible) | 17.50% judge | reference |
| ambig | K | vcache_minilm | 50.22% [46.72%, 52.99%] | 69.25% | 28.47% [26.78%, 30.05%] | 25.61% | 73.59% (feasible) | 43.63% explore | cascade_better |
| ambig | K | vcache_bge_small | 57.42% [54.65%, 59.79%] | 74.61% | 32.08% [30.85%, 33.21%] | 29.00% | 78.22% (feasible) | 36.99% explore | cascade_better |
| ambig | K | krites_minilm | 2.93% [1.46%, 5.05%] | 65.35% | 0.07% [0.00%, 0.18%] | 0.05% | 72.63% (feasible) | 80.24% background judge | cascade_better |
| ambig | K | krites_bge_small | 2.93% [1.46%, 5.04%] | 65.49% | 0.02% [0.00%, 0.07%] | 1.01% | 72.63% (feasible) | 80.24% background judge | cascade_better |
| ambig | KT | cascade | 1.62% [0.44%, 3.58%] | 64.59% | 1.25% [0.67%, 1.98%] | 59.82% | 70.34% (feasible) | 12.81% judge | reference |
| ambig | KT | vcache_minilm | 45.16% [41.78%, 48.74%] | 63.80% | 26.43% [24.98%, 27.76%] | 22.82% | 65.60% (infeasible) | 48.25% explore | cascade_better |
| ambig | KT | vcache_bge_small | 51.24% [48.57%, 54.00%] | 68.42% | 29.37% [27.90%, 30.69%] | 25.40% | 69.53% (infeasible) | 43.29% explore | cascade_better |
| ambig | KT | krites_minilm | 4.45% [2.68%, 6.68%] | 69.90% | 0.13% [0.00%, 0.32%] | 0.21% | 71.30% (feasible) | 79.42% background judge | cascade_better |
| ambig | KT | krites_bge_small | 4.43% [2.67%, 6.66%] | 69.87% | 0.00% [0.00%, 0.00%] | 0.11% | 71.30% (feasible) | 79.42% background judge | cascade_better |

## Verdicts

- **Primary all-request comparison:** the cascade is safer in 20 of 24 baseline cells, a baseline is safer in 0, and 4 are inconclusive under the preregistered paired-CI rule.
- **First-user diagnostic:** without matching first-user reuse, the cascade has lower first-occurrence wrong reuse in 12 of 24 cells, a baseline has lower wrong reuse in 11, and 1 are inconclusive. Krites obtains its low first-occurrence wrong reuse by serving almost none of those requests; promotions cannot help an exact key's first occurrence.
- **vCache feasibility:** 3 of 12 dataset/style/embedder cells reached 70% calibration reuse. This is the preregistered cell-wise answer to whether repetition makes vCache feasible.

## Caveats

- Requests reuse fixed stored/incoming candidate pairs. The test does not model global nearest-neighbor candidate changes or adding generated answers to a mutable cache.
- Popularity rank and arrival order vary over five seeds, but the only registered popularity shape is Zipf exponent 1.0 and every item is forced to appear once.
- Judge work is simulated from existing pair scores. No new model inference or latency measurement is claimed.
- vCache receives optimistic oracle feedback only when it explores. Its implementation is independent and uses the equations and numerical choices already documented in `i2_baselines`; official CC BY-NC-ND code was neither copied nor imported.
