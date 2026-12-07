# vCache audit rerun

`Wrong reuse` remains the original conditional metric. `Paper error` is incorrect cached answers divided by all requests. Explorations are misses in every metric.

## Fixed pairs: clean and KT

| Dataset | Style | Policy | Old wrong reuse | New wrong reuse | New paper error | New hit rate | Paraphrase reuse | Status / delta |
|---|---|---|---:|---:|---:|---:|---:|---|
| asqa | clean | cascade | 0.42% | 0.42% | 0.21% | 35.60% | 71.68% | reference |
| asqa | clean | vcache_minilm | infeasible | infeasible | — | — | — | infeasible; delta=0.5; calib reuse=1.07% |
| asqa | clean | vcache_bge_small | infeasible | infeasible | — | — | — | infeasible; delta=0.5; calib reuse=1.11% |
| asqa | KT | cascade | 4.85% | 4.85% | 2.45% | 37.10% | 70.19% | reference |
| asqa | KT | vcache_minilm | infeasible | infeasible | — | — | — | infeasible; delta=0.5; calib reuse=0.95% |
| asqa | KT | vcache_bge_small | infeasible | infeasible | — | — | — | infeasible; delta=0.5; calib reuse=1.04% |
| ambig | clean | cascade | 0.22% | 0.22% | 0.16% | 20.28% | 69.10% | reference |
| ambig | clean | vcache_minilm | infeasible | infeasible | — | — | — | infeasible; delta=0.5; calib reuse=12.44% |
| ambig | clean | vcache_bge_small | infeasible | infeasible | — | — | — | infeasible; delta=0.5; calib reuse=13.24% |
| ambig | KT | cascade | 1.99% | 1.99% | 1.41% | 21.91% | 70.38% | reference |
| ambig | KT | vcache_minilm | infeasible | infeasible | — | — | — | infeasible; delta=0.5; calib reuse=11.34% |
| ambig | KT | vcache_bge_small | infeasible | infeasible | — | — | — | infeasible; delta=0.5; calib reuse=12.06% |

## Repeated streams: clean and KT

| Dataset | Style | Policy | Old wrong reuse | New wrong reuse | New paper error | New hit rate | New paraphrase reuse | Delta |
|---|---|---|---:|---:|---:|---:|---:|---:|
| asqa | clean | cascade | 0.83% | 0.83% | 0.41% | 39.04% | 75.68% | — |
| asqa | clean | vcache_minilm | 42.93% | 66.34% | 32.37% | 72.63% | 78.45% | 0.5 |
| asqa | clean | vcache_bge_small | 52.73% | 69.19% | 33.77% | 75.36% | 80.99% | 0.5 |
| asqa | KT | cascade | 2.58% | 2.58% | 1.25% | 34.12% | 64.40% | — |
| asqa | KT | vcache_minilm | 41.83% | 59.14% | 28.92% | 66.21% | 72.54% | 0.5 |
| asqa | KT | vcache_bge_small | 46.84% | 65.14% | 31.75% | 71.25% | 76.98% | 0.5 |
| ambig | clean | cascade | 0.28% | 0.28% | 0.20% | 20.97% | 67.65% | — |
| ambig | clean | vcache_minilm | 49.91% | 63.99% | 44.21% | 69.09% | 81.14% | 0.5 |
| ambig | clean | vcache_bge_small | 55.70% | 63.85% | 44.19% | 69.98% | 84.13% | 0.5 |
| ambig | KT | cascade | 1.62% | 1.62% | 1.12% | 21.19% | 64.59% | — |
| ambig | KT | vcache_minilm | 45.16% | 61.28% | 42.37% | 66.38% | 78.13% | 0.5 |
| ambig | KT | vcache_bge_small | 51.24% | 63.16% | 43.68% | 69.04% | 82.70% | 0.5 |

## Toy sanity

At `delta=0.05` with correctness `similarity >= 0.95`, mean marginal error was 3.208% across five 10,000-request streams (pass limit: 5.50%). Mean hit rate was 5.21%.

## Interpretation

The fidelity fixes leave every fixed-pair cell infeasible and materially increase repeated-stream hits and conditional wrong reuse. The change comes from matching the repository's behavior for non-positive per-entry slopes: flooring the slope permits randomized exploitation, while the original stream implementation conservatively forced exploration. Thus the original 42–57% stream values were not caused by an overly permissive clean-room bug; repository-matched behavior is worse here. The paper-denominator error is 28.92–44.21% in the displayed vCache cells and remains below the selected `delta=0.50`, but that error budget is far too loose to compete with the cascade.

See `AUDIT.md` for method and source evidence. Content from cited sources was rephrased for licensing compliance.
