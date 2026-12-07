# Robustness experiments

Wrong reuse is measured on held-out wrong-meaning pairs at an operating point calibrated to 70% paraphrase reuse. Lower is better. Intervals are the preregistered 95% `aid`-cluster bootstrap intervals.

## S7a: stronger plain-cache embedders

| Model | Dataset | Condition | Wrong reuse [95% CI] | Test paraphrase reuse | Threshold |
|---|---|---|---:|---:|---:|
| qwen06 | asqa | clean | 45.84% [42.20, 49.35] | 68.51% | 0.871903 |
| qwen06 | asqa | K | 40.71% [37.07, 44.64] | 69.67% | 0.751737 |
| qwen06 | asqa | KT | 42.77% [39.38, 46.31] | 70.54% | 0.675830 |
| qwen06 | ambig | clean | 28.17% [23.59, 32.84] | 73.05% | 0.869412 |
| qwen06 | ambig | K | 26.46% [21.25, 32.53] | 70.49% | 0.753491 |
| qwen06 | ambig | KT | 33.47% [27.97, 38.90] | 72.04% | 0.670325 |
| bge_large | asqa | clean | 16.59% [14.44, 18.97] | 69.40% | 0.919958 |
| bge_large | asqa | K | 19.30% [16.82, 22.03] | 69.03% | 0.843455 |
| bge_large | asqa | KT | 31.77% [28.87, 34.90] | 70.51% | 0.739138 |
| bge_large | ambig | clean | 7.32% [5.61, 9.29] | 74.97% | 0.917235 |
| bge_large | ambig | K | 9.21% [6.83, 11.96] | 74.97% | 0.841677 |
| bge_large | ambig | KT | 26.37% [21.69, 31.59] | 76.25% | 0.732143 |

| Model | Dataset | Fresh/Cliffs N1 gap | Below 2× |
|---|---|---:|---|
| qwen06 | asqa | 1.99× | YES |
| qwen06 | ambig | 1.15× | YES |
| bge_large | asqa | 2.45× | NO |
| bge_large | ambig | 0.96× | YES |

**S7a overall: NO.**

## S7b: independent Phi judge

| Dataset | Condition | NLI wrong | Phi wrong | Cascade wrong | NLI−cascade CI | Phi−cascade CI | Lower than both |
|---|---|---:|---:|---:|---:|---:|---|
| asqa | clean | 0.58% [0.28, 0.93] | 1.40% [0.99, 1.86] | 0.56% [0.26, 0.89] | [-0.0027, 0.0031] | [0.0047, 0.0124] | NO |
| asqa | K | 3.05% [2.34, 3.80] | 12.98% [11.24, 14.86] | 2.36% [1.79, 2.97] | [0.0029, 0.011] | [0.0911, 0.1222] | YES |
| asqa | KT | 6.87% [5.72, 8.11] | 23.43% [21.22, 26.02] | 6.47% [5.39, 7.64] | [-0.0036, 0.0116] | [0.1506, 0.1897] | NO |
| ambig | clean | 0.31% [0.05, 0.61] | 0.96% [0.55, 1.45] | 0.31% [0.10, 0.56] | [-0.0021, 0.0022] | [0.0036, 0.01] | NO |
| ambig | K | 0.92% [0.41, 1.62] | 9.47% [6.98, 12.21] | 0.64% [0.26, 1.19] | [0.0, 0.0062] | [0.0647, 0.1133] | NO |
| ambig | KT | 3.57% [2.47, 4.94] | 21.09% [16.99, 25.41] | 2.72% [1.78, 3.98] | [0.0052, 0.0122] | [0.146, 0.2214] | YES |

**S7b overall: NO.**

## S1: listed real misspellings

| Dataset | Changed pairs | NLI KR wrong | Relative to K–KT range | Qwen cascade wrong | Phi cascade wrong |
|---|---:|---:|---|---:|---:|
| asqa | 82.04% | 3.96% [3.14, 4.85] | inside | 3.18% [2.43, 4.05] | 3.67% [2.86, 4.55] |
| ambig | 81.32% | 1.78% [1.02, 2.74] | inside | 1.23% [0.67, 1.89] | 1.51% [0.89, 2.37] |

## S3: GroundedCache-NLI

| Condition | GroundedCache wrong | Cascade wrong | Grounded−cascade CI | Beats cascade |
|---|---:|---:|---:|---|
| clean | 43.75% [39.95, 47.59] | 0.42% [0.20, 0.68] | [0.3946, 0.4719] | NO |
| K | 41.44% [37.80, 44.92] | 2.07% [1.55, 2.70] | [0.3577, 0.429] | NO |
| KT | 48.44% [45.39, 51.55] | 4.85% [3.91, 5.80] | [0.4061, 0.4663] | NO |

**S3 overall: NO.**

## Sources and licences

- [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B): Apache-2.0.
- [bge-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5): MIT.
- [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct): MIT.
- [Wikipedia machine-readable common misspellings](https://en.wikipedia.org/w/index.php?title=Wikipedia:Lists_of_common_misspellings/For_machines&action=raw): CC BY-SA 4.0; exact snapshot hash and attribution are in `misspellings_provenance.json`.

Model-card and source descriptions were rephrased for compliance with licensing restrictions.
