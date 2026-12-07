# Round-2 reviewer analyses

Protocol: `PREREG.md`. All calculations use existing scores only. Wrong reuse is acceptance on a held-out wrong-meaning facet pair; lower is better.

Run-1 cosine cells are unavailable: the supplied cosine arrays match run 2, while run 1 has different item sets and lengths. They are not misapplied across runs.

## Calibration-selected operating points

Thresholds are selected from calibration data at at least 70% calibration paraphrase reuse. Intervals are 95% held-out paraphrase cluster-bootstrap intervals with fixed thresholds.

| Run | Dataset | Style | Method | Threshold(s) | Test para reuse [95% CI] | Test wrong reuse |
|---|---|---|---|---|---:|---:|
| run1 | asqa | clean | nli | 0.995231 | 69.64% [67.65%, 71.61%] | 0.86% |
| run1 | asqa | clean | judge | 1.000000 | 73.14% [71.04%, 75.15%] | 0.56% |
| run1 | asqa | clean | cascade | 0.9818/0.9985/1.0000 | 70.78% [68.80%, 72.71%] | 0.34% |
| run1 | asqa | K | nli | 0.075701 | 69.30% [67.35%, 71.34%] | 3.29% |
| run1 | asqa | K | judge | 0.470154 | 70.83% [68.88%, 72.58%] | 5.10% |
| run1 | asqa | K | cascade | 0.0044/0.9689/0.8859 | 69.71% [67.74%, 71.58%] | 2.04% |
| run1 | asqa | KT | nli | 0.026037 | 67.93% [66.01%, 69.78%] | 7.36% |
| run1 | asqa | KT | judge | 0.026670 | 71.57% [69.69%, 73.32%] | 6.69% |
| run1 | asqa | KT | cascade | 0.0084/0.9501/0.0086 | 68.76% [66.89%, 70.59%] | 4.35% |
| run1 | ambig | clean | nli | 0.995010 | 65.86% [60.91%, 70.48%] | 0.86% |
| run1 | ambig | clean | judge | 1.000000 | 71.83% [66.64%, 76.59%] | 0.30% |
| run1 | ambig | clean | cascade | 0.0031/0.9988/1.0000 | 71.00% [65.99%, 75.53%] | 0.23% |
| run1 | ambig | K | nli | 0.054330 | 70.39% [66.20%, 74.26%] | 2.89% |
| run1 | ambig | K | judge | 0.269196 | 73.72% [69.93%, 77.46%] | 2.96% |
| run1 | ambig | K | cascade | 0.0184/0.9941/0.0019 | 70.54% [66.56%, 74.35%] | 1.43% |
| run1 | ambig | KT | nli | 0.038413 | 67.52% [63.85%, 71.07%] | 6.31% |
| run1 | ambig | KT | judge | 0.037700 | 69.49% [65.40%, 73.42%] | 3.19% |
| run1 | ambig | KT | cascade | 0.0016/0.9775/0.0374 | 71.68% [68.08%, 75.30%] | 2.79% |
| run2 | asqa | clean | cosine_minilm | 0.897570 | 69.51% [67.21%, 71.75%] | 43.26% |
| run2 | asqa | clean | cosine_bge_small | 0.920300 | 69.58% [67.33%, 71.87%] | 26.90% |
| run2 | asqa | clean | cosine_bge_large | 0.919958 | 69.40% [67.09%, 71.72%] | 16.59% |
| run2 | asqa | clean | cosine_qwen06 | 0.871903 | 68.51% [66.11%, 70.95%] | 45.84% |
| run2 | asqa | clean | nli | 0.995275 | 68.78% [66.75%, 70.82%] | 0.58% |
| run2 | asqa | clean | judge | 1.000000 | 72.25% [70.12%, 74.30%] | 0.58% |
| run2 | asqa | clean | cascade | 0.1686/0.9983/1.0000 | 71.68% [69.69%, 73.63%] | 0.42% |
| run2 | asqa | K | cosine_minilm | 0.813942 | 69.26% [67.06%, 71.47%] | 41.42% |
| run2 | asqa | K | cosine_bge_small | 0.863233 | 70.56% [68.29%, 72.66%] | 28.72% |
| run2 | asqa | K | cosine_bge_large | 0.843455 | 69.03% [66.84%, 71.21%] | 19.30% |
| run2 | asqa | K | cosine_qwen06 | 0.751737 | 69.67% [67.50%, 71.92%] | 40.71% |
| run2 | asqa | K | nli | 0.099349 | 69.85% [67.80%, 71.81%] | 3.05% |
| run2 | asqa | K | judge | 0.338958 | 73.11% [71.23%, 74.91%] | 6.36% |
| run2 | asqa | K | cascade | 0.0032/0.9674/0.9623 | 70.33% [68.44%, 72.15%] | 2.07% |
| run2 | asqa | KT | cosine_minilm | 0.649967 | 70.47% [68.51%, 72.40%] | 48.15% |
| run2 | asqa | KT | cosine_bge_small | 0.764239 | 70.88% [68.98%, 72.76%] | 37.57% |
| run2 | asqa | KT | cosine_bge_large | 0.739138 | 70.51% [68.57%, 72.35%] | 31.77% |
| run2 | asqa | KT | cosine_qwen06 | 0.675830 | 70.54% [68.49%, 72.59%] | 42.77% |
| run2 | asqa | KT | nli | 0.029378 | 69.14% [67.34%, 70.82%] | 6.87% |
| run2 | asqa | KT | judge | 0.023225 | 72.36% [70.64%, 74.07%] | 8.58% |
| run2 | asqa | KT | cascade | 0.0090/0.9802/0.0019 | 70.19% [68.46%, 71.85%] | 4.85% |
| run2 | ambig | clean | cosine_minilm | 0.897909 | 70.49% [66.07%, 74.48%] | 27.05% |
| run2 | ambig | clean | cosine_bge_small | 0.923366 | 70.33% [66.03%, 74.55%] | 12.32% |
| run2 | ambig | clean | cosine_bge_large | 0.917235 | 74.97% [70.79%, 78.80%] | 7.32% |
| run2 | ambig | clean | cosine_qwen06 | 0.869412 | 73.05% [68.83%, 77.23%] | 28.17% |
| run2 | ambig | clean | nli | 0.995295 | 66.97% [62.60%, 71.19%] | 0.31% |
| run2 | ambig | clean | judge | 1.000000 | 74.55% [70.27%, 78.74%] | 0.24% |
| run2 | ambig | clean | cascade | 0.9930/0.9986/0.9961 | 69.10% [64.73%, 73.36%] | 0.22% |
| run2 | ambig | K | cosine_minilm | 0.807909 | 75.51% [71.26%, 79.37%] | 30.73% |
| run2 | ambig | K | cosine_bge_small | 0.865029 | 72.31% [68.02%, 76.48%] | 14.99% |
| run2 | ambig | K | cosine_bge_large | 0.841677 | 74.97% [71.04%, 78.75%] | 9.21% |
| run2 | ambig | K | cosine_qwen06 | 0.753491 | 70.49% [65.97%, 74.68%] | 26.46% |
| run2 | ambig | K | nli | 0.206648 | 67.77% [63.71%, 71.80%] | 0.92% |
| run2 | ambig | K | judge | 0.632700 | 67.18% [62.88%, 71.26%] | 2.43% |
| run2 | ambig | K | cascade | 0.0058/0.9929/0.5230 | 66.65% [62.66%, 70.67%] | 0.72% |
| run2 | ambig | KT | cosine_minilm | 0.647951 | 74.97% [71.50%, 78.15%] | 43.49% |
| run2 | ambig | KT | cosine_bge_small | 0.759985 | 76.04% [72.52%, 79.29%] | 31.89% |
| run2 | ambig | KT | cosine_bge_large | 0.732143 | 76.25% [72.83%, 79.47%] | 26.37% |
| run2 | ambig | KT | cosine_qwen06 | 0.670324 | 72.04% [68.31%, 75.44%] | 33.47% |
| run2 | ambig | KT | nli | 0.034442 | 68.41% [64.63%, 72.11%] | 3.57% |
| run2 | ambig | KT | judge | 0.037806 | 69.58% [65.84%, 73.14%] | 4.32% |
| run2 | ambig | KT | cascade | 0.0055/0.9411/0.0606 | 70.38% [67.01%, 73.59%] | 1.99% |

## Oracle matched held-out utility

**Oracle diagnostic:** each threshold below is chosen using held-out test paraphrases only. Boundary ties are fractionally randomized to attain the stated utility exactly. These values are descriptive risk-at-equal-utility comparisons, not deployable test estimates.

| Run | Dataset | Style | Method | Wrong @50% | @60% | @70% | @80% | Mean wrong, 50–90% | Feasible reuse range |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| run1 | asqa | clean | nli | 0.30% | 0.47% | 0.90% | 1.98% | 1.48% | 0.00%–100.00% |
| run1 | asqa | clean | judge | 0.38% | 0.46% | 0.54% | 0.83% | 0.79% | 0.00%–100.00% |
| run1 | asqa | clean | cascade | 0.21% | 0.24% | 0.32% | -- | -- | 37.35%–78.44% |
| run1 | asqa | K | nli | 1.01% | 1.76% | 3.40% | 6.52% | 4.46% | 0.00%–100.00% |
| run1 | asqa | K | judge | 1.57% | 2.67% | 4.95% | 8.18% | 6.15% | 0.00%–100.00% |
| run1 | asqa | K | cascade | -- | 1.38% | 2.07% | 3.94% | -- | 53.81%–84.77% |
| run1 | asqa | KT | nli | 2.99% | 4.46% | 8.09% | 12.87% | 9.52% | 0.00%–100.00% |
| run1 | asqa | KT | judge | 2.17% | 3.77% | 6.22% | 11.54% | 8.23% | 0.00%–100.00% |
| run1 | asqa | KT | cascade | -- | 3.47% | 4.67% | -- | -- | 51.16%–76.35% |
| run1 | ambig | clean | nli | 0.33% | 0.80% | 0.86% | 1.66% | 1.36% | 0.00%–100.00% |
| run1 | ambig | clean | judge | 0.21% | 0.25% | 0.29% | 0.52% | 0.46% | 0.00%–100.00% |
| run1 | ambig | clean | cascade | 0.13% | 0.18% | 0.23% | 0.47% | -- | 24.09%–89.50% |
| run1 | ambig | K | nli | 0.73% | 1.30% | 2.82% | 4.68% | 3.60% | 0.00%–100.00% |
| run1 | ambig | K | judge | 0.76% | 1.23% | 2.29% | 4.52% | 3.50% | 0.00%–100.00% |
| run1 | ambig | K | cascade | 0.23% | 0.40% | 1.36% | -- | -- | 28.55%–75.83% |
| run1 | ambig | KT | nli | 2.06% | 4.19% | 6.84% | 11.26% | 8.44% | 0.00%–100.00% |
| run1 | ambig | KT | judge | 0.86% | 1.63% | 3.32% | 8.07% | 5.18% | 0.00%–100.00% |
| run1 | ambig | KT | cascade | 1.43% | 1.66% | 2.33% | 5.78% | -- | 43.20%–88.29% |
| run2 | asqa | clean | cosine_minilm | 30.68% | 37.31% | 43.71% | 53.89% | 45.66% | 0.00%–100.00% |
| run2 | asqa | clean | cosine_bge_small | 14.67% | 19.65% | 27.35% | 35.79% | 28.43% | 0.00%–100.00% |
| run2 | asqa | clean | cosine_bge_large | 8.94% | 11.83% | 16.90% | 24.06% | 18.76% | 0.00%–100.00% |
| run2 | asqa | clean | cosine_qwen06 | 32.77% | 39.62% | 47.02% | 55.18% | 47.90% | 0.00%–100.00% |
| run2 | asqa | clean | nli | 0.22% | 0.36% | 0.62% | 1.42% | 1.06% | 0.00%–100.00% |
| run2 | asqa | clean | judge | 0.40% | 0.48% | 0.56% | 1.14% | 0.92% | 0.00%–100.00% |
| run2 | asqa | clean | cascade | 0.26% | 0.33% | 0.41% | 0.76% | -- | 45.47%–85.79% |
| run2 | asqa | K | cosine_minilm | 25.08% | 33.13% | 41.93% | 52.36% | 43.32% | 0.00%–100.00% |
| run2 | asqa | K | cosine_bge_small | 15.21% | 20.79% | 28.30% | 37.95% | 30.07% | 0.00%–100.00% |
| run2 | asqa | K | cosine_bge_large | 9.74% | 13.87% | 20.08% | 30.44% | 22.65% | 0.00%–100.00% |
| run2 | asqa | K | cosine_qwen06 | 24.41% | 31.95% | 41.08% | 51.16% | 42.22% | 0.00%–100.00% |
| run2 | asqa | K | nli | 1.02% | 1.65% | 3.07% | 5.45% | 3.89% | 0.00%–100.00% |
| run2 | asqa | K | judge | 2.22% | 3.27% | 5.25% | 9.98% | 7.20% | 0.00%–100.00% |
| run2 | asqa | K | cascade | -- | 1.47% | 2.07% | 3.67% | -- | 54.39%–88.67% |
| run2 | asqa | KT | cosine_minilm | 28.10% | 37.24% | 47.60% | 60.74% | 49.13% | 0.00%–100.00% |
| run2 | asqa | KT | cosine_bge_small | 21.65% | 27.95% | 36.59% | 48.93% | 38.80% | 0.00%–100.00% |
| run2 | asqa | KT | cosine_bge_large | 16.45% | 23.41% | 31.55% | 42.86% | 33.58% | 0.00%–100.00% |
| run2 | asqa | KT | cosine_qwen06 | 25.52% | 33.21% | 42.00% | 54.18% | 43.98% | 0.00%–100.00% |
| run2 | asqa | KT | nli | 2.51% | 4.22% | 7.20% | 11.72% | 8.63% | 0.00%–100.00% |
| run2 | asqa | KT | judge | 2.80% | 4.62% | 7.58% | 13.41% | 9.53% | 0.00%–100.00% |
| run2 | asqa | KT | cascade | 1.87% | 2.67% | 4.76% | -- | -- | 42.30%–77.83% |
| run2 | ambig | clean | cosine_minilm | 18.37% | 21.96% | 26.65% | 35.38% | 29.67% | 0.00%–100.00% |
| run2 | ambig | clean | cosine_bge_small | 4.95% | 6.80% | 11.84% | 18.33% | 13.42% | 0.00%–100.00% |
| run2 | ambig | clean | cosine_bge_large | 3.07% | 4.21% | 5.92% | 9.43% | 7.20% | 0.00%–100.00% |
| run2 | ambig | clean | cosine_qwen06 | 16.18% | 20.30% | 25.16% | 35.03% | 27.89% | 0.00%–100.00% |
| run2 | ambig | clean | nli | 0.04% | 0.22% | 0.39% | 0.61% | 0.49% | 0.00%–100.00% |
| run2 | ambig | clean | judge | 0.16% | 0.19% | 0.23% | 0.35% | 0.34% | 0.00%–100.00% |
| run2 | ambig | clean | cascade | 0.06% | 0.09% | 0.24% | -- | -- | 29.08%–71.13% |
| run2 | ambig | K | cosine_minilm | 14.66% | 19.62% | 25.73% | 34.74% | 27.91% | 0.00%–100.00% |
| run2 | ambig | K | cosine_bge_small | 5.81% | 9.10% | 13.59% | 20.71% | 15.93% | 0.00%–100.00% |
| run2 | ambig | K | cosine_bge_large | 3.24% | 4.52% | 7.01% | 13.37% | 9.66% | 0.00%–100.00% |
| run2 | ambig | K | cosine_qwen06 | 12.71% | 18.98% | 26.06% | 37.37% | 29.00% | 0.00%–100.00% |
| run2 | ambig | K | nli | 0.26% | 0.53% | 1.05% | 2.76% | 1.98% | 0.00%–100.00% |
| run2 | ambig | K | judge | 0.79% | 1.53% | 2.83% | 5.61% | 3.90% | 0.00%–100.00% |
| run2 | ambig | K | cascade | 0.18% | 0.42% | 0.94% | 1.97% | -- | 32.92%–84.95% |
| run2 | ambig | KT | cosine_minilm | 18.30% | 26.00% | 36.23% | 52.37% | 39.55% | 0.00%–100.00% |
| run2 | ambig | KT | cosine_bge_small | 12.74% | 17.08% | 25.52% | 37.55% | 28.56% | 0.00%–100.00% |
| run2 | ambig | KT | cosine_bge_large | 8.26% | 12.69% | 19.60% | 30.43% | 22.41% | 0.00%–100.00% |
| run2 | ambig | KT | cosine_qwen06 | 15.59% | 22.64% | 31.24% | 41.89% | 33.46% | 0.00%–100.00% |
| run2 | ambig | KT | nli | 0.94% | 1.89% | 3.97% | 8.00% | 5.53% | 0.00%–100.00% |
| run2 | ambig | KT | judge | 1.29% | 2.63% | 4.43% | 8.02% | 5.68% | 0.00%–100.00% |
| run2 | ambig | KT | cascade | -- | 1.18% | 1.91% | 5.00% | -- | 53.04%–82.34% |

A missing cascade value means that the fixed calibration-fitted NLI band makes that exact test utility unattainable by changing only the judge threshold. The 50–90% mean is omitted unless every one-point target in that range is feasible.

## Full-pipeline bootstrap

Differences are cascade minus the calibration-selected best of NLI and judge. Negative values favor the cascade. Calibration, comparator selection, and test clusters are resampled in every replicate (1,000 replicates, seed 0).

| Run | Dataset | Style | Selected single | Point diff (pp) | Bootstrap median (pp) | 95% interval (pp) | Cascade wins | NLI / judge selections | Valid / infeasible |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| run1 | asqa | clean | judge | -0.22 | -0.20 | [-0.61, 0.24] | 80.6% | 12 / 988 | 1000 / 0 |
| run1 | asqa | K | nli | -1.25 | -1.37 | [-2.27, -0.62] | 100.0% | 996 / 4 | 1000 / 0 |
| run1 | asqa | KT | nli | -3.01 | -2.83 | [-4.08, -0.92] | 100.0% | 607 / 393 | 1000 / 0 |
| run1 | ambig | clean | judge | -0.07 | -0.09 | [-0.96, 0.35] | 74.2% | 387 / 613 | 1000 / 0 |
| run1 | ambig | K | nli | -1.46 | -1.34 | [-3.11, -0.16] | 98.9% | 955 / 45 | 1000 / 0 |
| run1 | ambig | KT | nli | -3.52 | -2.52 | [-4.89, 1.02] | 86.8% | 707 / 293 | 1000 / 0 |
| run2 | asqa | clean | judge | -0.16 | -0.24 | [-0.72, 0.04] | 94.1% | 307 / 693 | 1000 / 0 |
| run2 | asqa | K | nli | -0.98 | -0.84 | [-1.52, -0.26] | 99.9% | 1000 / 0 | 1000 / 0 |
| run2 | asqa | KT | nli | -2.02 | -2.38 | [-4.69, -1.32] | 100.0% | 793 / 207 | 1000 / 0 |
| run2 | ambig | clean | judge | -0.02 | -0.07 | [-0.30, 0.18] | 72.8% | 226 / 774 | 1000 / 0 |
| run2 | ambig | K | judge | -1.71 | -1.60 | [-3.09, 0.17] | 92.8% | 214 / 786 | 1000 / 0 |
| run2 | ambig | KT | judge | -2.32 | -2.37 | [-4.39, -0.83] | 100.0% | 59 / 941 | 1000 / 0 |

## Findings

- Full-pipeline intervals favor the cascade in 6 of 12 cells: run1 asqa K, run1 asqa KT, run1 ambig K, run2 asqa K, run2 asqa KT, run2 ambig KT.
- The cascade advantage is unresolved in 6 cells: run1 asqa clean, run1 ambig clean, run1 ambig KT, run2 asqa clean, run2 ambig clean, run2 ambig K.
- Exact utility matching removes coverage as an explanation for differences among feasible cells. Cascade curve summaries remain unavailable where its calibration-fixed NLI band cannot span the full 50–90% test-utility range.
- Run-1 cosine comparisons cannot be completed from the supplied score archives; generating them would violate the no-new-inference constraint.
