# Reviewer-requested paper analyses

Protocol: `./i2_paper_analyses/PREREG.md`. Machine-readable results: `./i2_paper_analyses/results.json`.

All rates below are held-out test rates. Wrong reuse means a wrong cached answer was served; lower is better. Paraphrase reuse measures cache utility; higher is better.

## 1. Clean-fixed versus style-retuned cut-offs

Both wrong reuse and paraphrase reuse include 95% ambiguous-question-cluster bootstrap intervals. The cascade uses the 20% calibration judge-call budget; its displayed calls are the actual test share.

| Dataset | Style | Checker | Clean-fixed wrong | Clean-fixed para | Retuned wrong | Retuned para | Fixed / retuned test judge calls |
|---|---|---|---:|---:|---:|---:|---:|
| asqa | K | cosine_minilm | 7.29% [5.86%, 8.90%] | 20.91% [18.87%, 23.10%] | 41.42% [37.76%, 44.91%] | 69.26% [67.06%, 71.47%] | 0% / 0% |
| asqa | K | cosine_bge_small | 4.20% [3.18%, 5.30%] | 22.05% [20.08%, 24.19%] | 28.72% [25.79%, 31.94%] | 70.56% [68.29%, 72.66%] | 0% / 0% |
| asqa | K | cosine_bge_large | 1.47% [0.97%, 2.01%] | 14.57% [13.02%, 16.16%] | 19.30% [16.82%, 22.03%] | 69.03% [66.84%, 71.21%] | 0% / 0% |
| asqa | K | cosine_qwen06 | 3.22% [2.27%, 4.32%] | 10.63% [9.19%, 12.17%] | 40.71% [37.07%, 44.64%] | 69.67% [67.50%, 71.92%] | 0% / 0% |
| asqa | K | nli | 0.27% [0.09%, 0.50%] | 26.29% [24.49%, 28.30%] | 3.05% [2.34%, 3.80%] | 69.85% [67.80%, 71.81%] | 0% / 0% |
| asqa | K | judge_qwen | 0.02% [0.00%, 0.07%] | 6.27% [5.22%, 7.34%] | 6.36% [5.24%, 7.61%] | 73.11% [71.23%, 74.91%] | 100% / 100% |
| asqa | K | cascade | 0.02% [0.00%, 0.07%] | 11.77% [10.54%, 13.07%] | 2.07% [1.55%, 2.70%] | 70.33% [68.44%, 72.15%] | 31.50% / 21.20% |
| asqa | KT | cosine_minilm | 0.58% [0.30%, 0.90%] | 1.53% [1.09%, 2.00%] | 48.15% [45.10%, 51.25%] | 70.47% [68.51%, 72.40%] | 0% / 0% |
| asqa | KT | cosine_bge_small | 0.40% [0.22%, 0.60%] | 1.48% [1.08%, 1.93%] | 37.57% [34.67%, 40.48%] | 70.88% [68.98%, 72.76%] | 0% / 0% |
| asqa | KT | cosine_bge_large | 0.07% [0.00%, 0.15%] | 0.82% [0.54%, 1.15%] | 31.77% [28.87%, 34.90%] | 70.51% [68.57%, 72.35%] | 0% / 0% |
| asqa | KT | cosine_qwen06 | 0.56% [0.28%, 0.86%] | 1.85% [1.33%, 2.43%] | 42.77% [39.38%, 46.31%] | 70.54% [68.49%, 72.59%] | 0% / 0% |
| asqa | KT | nli | 0.60% [0.35%, 0.88%] | 21.12% [19.57%, 22.75%] | 6.87% [5.72%, 8.11%] | 69.14% [67.34%, 70.82%] | 0% / 0% |
| asqa | KT | judge_qwen | 0.00% [0.00%, 0.00%] | 1.78% [1.32%, 2.30%] | 8.58% [7.27%, 9.96%] | 72.36% [70.64%, 74.07%] | 100% / 100% |
| asqa | KT | cascade | 0.07% [0.00%, 0.15%] | 6.54% [5.67%, 7.50%] | 4.85% [3.91%, 5.80%] | 70.19% [68.46%, 71.85%] | 30.86% / 22.09% |
| ambig | K | cosine_minilm | 4.08% [2.75%, 5.78%] | 21.93% [17.86%, 25.87%] | 30.73% [25.30%, 36.70%] | 75.51% [71.26%, 79.37%] | 0% / 0% |
| ambig | K | cosine_bge_small | 1.49% [0.83%, 2.27%] | 22.31% [18.30%, 26.41%] | 14.99% [11.83%, 18.54%] | 72.31% [68.02%, 76.48%] | 0% / 0% |
| ambig | K | cosine_bge_large | 0.79% [0.32%, 1.42%] | 18.04% [14.58%, 21.81%] | 9.21% [6.83%, 11.96%] | 74.97% [71.04%, 78.75%] | 0% / 0% |
| ambig | K | cosine_qwen06 | 1.21% [0.57%, 1.98%] | 8.86% [6.40%, 11.72%] | 26.46% [21.25%, 32.53%] | 70.49% [65.97%, 74.68%] | 0% / 0% |
| ambig | K | nli | 0.02% [0.00%, 0.07%] | 24.97% [21.41%, 28.57%] | 0.92% [0.41%, 1.62%] | 67.77% [63.71%, 71.80%] | 0% / 0% |
| ambig | K | judge_qwen | 0.00% [0.00%, 0.00%] | 7.58% [5.21%, 10.09%] | 2.43% [1.60%, 3.37%] | 67.18% [62.88%, 71.26%] | 100% / 100% |
| ambig | K | cascade | 0.02% [0.00%, 0.07%] | 20.65% [17.41%, 23.73%] | 0.72% [0.35%, 1.17%] | 66.65% [62.66%, 70.67%] | 8.58% / 18.26% |
| ambig | KT | cosine_minilm | 0.44% [0.14%, 0.83%] | 1.71% [1.09%, 2.43%] | 43.49% [38.31%, 49.08%] | 74.97% [71.50%, 78.15%] | 0% / 0% |
| ambig | KT | cosine_bge_small | 0.09% [0.02%, 0.18%] | 1.01% [0.56%, 1.51%] | 31.89% [27.28%, 36.67%] | 76.04% [72.52%, 79.29%] | 0% / 0% |
| ambig | KT | cosine_bge_large | 0.04% [0.00%, 0.12%] | 0.85% [0.45%, 1.32%] | 26.37% [21.69%, 31.59%] | 76.25% [72.83%, 79.47%] | 0% / 0% |
| ambig | KT | cosine_qwen06 | 0.11% [0.00%, 0.30%] | 2.08% [1.21%, 3.03%] | 33.47% [27.97%, 38.90%] | 72.04% [68.31%, 75.44%] | 0% / 0% |
| ambig | KT | nli | 0.15% [0.02%, 0.33%] | 19.85% [16.71%, 23.18%] | 3.57% [2.47%, 4.94%] | 68.41% [64.63%, 72.11%] | 0% / 0% |
| ambig | KT | judge_qwen | 0.00% [0.00%, 0.00%] | 2.08% [1.13%, 3.22%] | 4.32% [3.01%, 5.76%] | 69.58% [65.84%, 73.14%] | 100% / 100% |
| ambig | KT | cascade | 0.02% [0.00%, 0.07%] | 12.75% [10.21%, 15.41%] | 1.99% [1.14%, 3.06%] | 70.38% [67.01%, 73.59%] | 7.05% / 14.31% |

**Finding.** Carrying clean thresholds into messy traffic nearly eliminates wrong reuse, but it also collapses test paraphrase reuse. Under KT, clean-fixed paraphrase reuse is 0.82--2.08% for cosine, 19.85--21.12% for NLI, 1.78--2.08% for the judge, and 6.55--12.75% for the cascade. The low fixed-threshold error therefore comes from refusing most useful hits, not from retaining the paper's 70% operating point. Clean-calibrated cascade call share also drifts above its fitted budget on ASQA (30.86% KT, 31.50% K).

## 2. Paired cascade comparison with calibration-only comparator selection

Differences are cascade minus the selected single checker in percentage points. Negative values favor the cascade. The selected single is chosen from NLI and Qwen judge using calibration wrong reuse only.

| Run | Dataset | Style | Calibration-selected single | Single wrong | Cascade wrong | Difference [paired 95% CI] | Cascade calls |
|---|---|---|---|---:|---:|---:|---:|
| run1 | asqa | clean | judge | 0.56% | 0.34% | -0.22 [-0.62, 0.19] | 20.88% |
| run1 | asqa | K | nli | 3.29% | 2.04% | -1.25 [-1.95, -0.62] | 18.83% |
| run1 | asqa | KT | nli | 7.36% | 4.35% | -3.01 [-3.84, -2.24] | 16.17% |
| run1 | ambig | clean | judge | 0.30% | 0.23% | -0.07 [-0.17, 0.00] | 22.66% |
| run1 | ambig | K | nli | 2.89% | 1.43% | -1.46 [-2.43, -0.67] | 17.12% |
| run1 | ambig | KT | nli | 6.31% | 2.79% | -3.52 [-5.04, -2.10] | 27.18% |
| run2 | asqa | clean | judge | 0.58% | 0.42% | -0.16 [-0.41, 0.09] | 21.07% |
| run2 | asqa | K | nli | 3.05% | 2.07% | -0.98 [-1.47, -0.50] | 21.20% |
| run2 | asqa | KT | nli | 6.87% | 4.85% | -2.02 [-2.84, -1.25] | 22.09% |
| run2 | ambig | clean | judge | 0.24% | 0.22% | -0.02 [-0.21, 0.17] | 12.52% |
| run2 | ambig | K | judge | 2.43% | 0.72% | -1.71 [-2.48, -1.05] | 18.26% |
| run2 | ambig | KT | judge | 4.32% | 1.99% | -2.32 [-3.41, -1.41] | 14.31% |

Full-pipeline bootstrap for the primary ASQA-KT cells, with calibration and comparator selection repeated in every replicate:

| Run | Difference 95% CI (points) | Valid / infeasible | Comparator selections (NLI / judge) |
|---|---:|---:|---:|
| run1 | [-4.10, -1.01] | 2000 / 0 | 1202 / 798 |
| run2 | [-4.67, -1.34] | 2000 / 0 | 1571 / 429 |

**Finding.** The cascade advantage is statistically resolved in all eight messy dataset × run cells after selecting the comparator on calibration. It is unresolved in every clean cell. Re-running calibration widens the primary KT intervals, but both remain below zero: run 1 is −4.10 to −1.01 points and run 2 is −4.67 to −1.34 points. Comparator identity is unstable: bootstrap calibration chooses the judge in 39.9% of run-1 and 21.4% of run-2 primary replicates.

## 3. Actual utility and judge-call share for Table 1

Dashes and non-applicable cells in the paper are omitted. Judge-call share counts only the LLM judge, not embeddings, retrieval, NLI, or answer-backend calls.

| Dataset | Style | Method | Test paraphrase reuse | Test LLM-judge-call share |
|---|---|---|---:|---:|
| asqa | clean | cosine_minilm | 69.51% | 0.00% |
| asqa | clean | cosine_bge_small | 69.58% | 0.00% |
| asqa | clean | cosine_qwen06 | 68.51% | 0.00% |
| asqa | clean | cosine_bge_large | 69.40% | 0.00% |
| asqa | clean | groundedcache_nli | 69.97% | 0.00% |
| asqa | clean | nli | 68.78% | 0.00% |
| asqa | clean | judge_qwen | 72.25% | 100.00% |
| asqa | clean | cascade_qwen | 71.68% | 21.07% |
| asqa | clean | judge_phi | 69.05% | 100.00% |
| asqa | clean | cascade_phi | 69.67% | 21.07% |
| asqa | K | cosine_minilm | 69.26% | 0.00% |
| asqa | K | cosine_bge_small | 70.56% | 0.00% |
| asqa | K | cosine_qwen06 | 69.67% | 0.00% |
| asqa | K | cosine_bge_large | 69.03% | 0.00% |
| asqa | K | groundedcache_nli | 69.28% | 0.00% |
| asqa | K | nli | 69.85% | 0.00% |
| asqa | K | judge_qwen | 73.11% | 100.00% |
| asqa | K | cascade_qwen | 70.33% | 21.20% |
| asqa | K | judge_phi | 73.04% | 100.00% |
| asqa | K | cascade_phi | 69.71% | 10.89% |
| asqa | KT | cosine_minilm | 70.47% | 0.00% |
| asqa | KT | cosine_bge_small | 70.88% | 0.00% |
| asqa | KT | cosine_qwen06 | 70.54% | 0.00% |
| asqa | KT | cosine_bge_large | 70.51% | 0.00% |
| asqa | KT | groundedcache_nli | 70.33% | 0.00% |
| asqa | KT | nli | 69.14% | 0.00% |
| asqa | KT | judge_qwen | 72.36% | 100.00% |
| asqa | KT | cascade_qwen | 70.19% | 22.09% |
| asqa | KT | judge_phi | 72.13% | 100.00% |
| asqa | KT | cascade_phi | 69.56% | 19.59% |
| asqa | KR | nli | 68.89% | 0.00% |
| asqa | KR | judge_qwen | 72.63% | 100.00% |
| asqa | KR | judge_phi | 72.70% | 100.00% |
| asqa | KR | cascade_qwen | 70.22% | 21.82% |
| asqa | KR | cascade_phi | 69.44% | 16.23% |
| ambig | clean | cosine_minilm | 70.49% | 0.00% |
| ambig | clean | cosine_bge_small | 70.33% | 0.00% |
| ambig | clean | cosine_qwen06 | 73.05% | 0.00% |
| ambig | clean | cosine_bge_large | 74.97% | 0.00% |
| ambig | clean | nli | 66.97% | 0.00% |
| ambig | clean | judge_qwen | 74.55% | 100.00% |
| ambig | clean | cascade_qwen | 69.10% | 12.52% |
| ambig | clean | judge_phi | 77.75% | 100.00% |
| ambig | clean | cascade_phi | 73.48% | 18.92% |
| ambig | K | cosine_minilm | 75.51% | 0.00% |
| ambig | K | cosine_bge_small | 72.31% | 0.00% |
| ambig | K | cosine_qwen06 | 70.49% | 0.00% |
| ambig | K | cosine_bge_large | 74.97% | 0.00% |
| ambig | K | nli | 67.77% | 0.00% |
| ambig | K | judge_qwen | 67.18% | 100.00% |
| ambig | K | cascade_qwen | 66.65% | 18.26% |
| ambig | K | judge_phi | 76.68% | 100.00% |
| ambig | K | cascade_phi | 67.24% | 8.78% |
| ambig | KT | cosine_minilm | 74.97% | 0.00% |
| ambig | KT | cosine_bge_small | 76.04% | 0.00% |
| ambig | KT | cosine_qwen06 | 72.04% | 0.00% |
| ambig | KT | cosine_bge_large | 76.25% | 0.00% |
| ambig | KT | nli | 68.41% | 0.00% |
| ambig | KT | judge_qwen | 69.58% | 100.00% |
| ambig | KT | cascade_qwen | 70.38% | 14.31% |
| ambig | KT | judge_phi | 78.66% | 100.00% |
| ambig | KT | cascade_phi | 67.72% | 10.22% |
| ambig | KR | nli | 67.56% | 0.00% |
| ambig | KR | judge_qwen | 70.65% | 100.00% |
| ambig | KR | judge_phi | 80.31% | 100.00% |
| ambig | KR | cascade_qwen | 69.26% | 17.09% |
| ambig | KR | cascade_phi | 70.22% | 6.99% |

**Finding.** Calibration to at least 70% does not guarantee 70% held-out reuse. Several verifier cells fall below 70%; the lowest Qwen-cascade utility is 66.65% (AmbigQA K). Qwen-cascade test judge shares across clean/K/KT are 12.52--22.09% in run 2. Phi-cascade shares and KR shares are reported above rather than inferred from the nominal 20% calibration cap.

## 4. Multi-entry cache simulation

### Retrieval composition for facet requests

| Retriever | Dataset | Style | Cache state | Own entry top-1 | Wrong sibling top-1 | Distractor top-1 | Facet requests |
|---|---|---|---|---:|---:|---:|---:|
| minilm | asqa | K | exact_present | 99.02% | 0.84% | 0.14% | 2145 |
| minilm | asqa | K | exact_absent | 0.00% | 97.11% | 2.89% | 2145 |
| minilm | asqa | KT | exact_present | 89.65% | 8.58% | 1.77% | 2145 |
| minilm | asqa | KT | exact_absent | 0.00% | 91.24% | 8.76% | 2145 |
| minilm | ambig | K | exact_present | 98.62% | 1.38% | 0.00% | 939 |
| minilm | ambig | K | exact_absent | 0.00% | 99.25% | 0.75% | 939 |
| minilm | ambig | KT | exact_present | 87.11% | 12.25% | 0.64% | 939 |
| minilm | ambig | KT | exact_absent | 0.00% | 95.42% | 4.58% | 939 |
| bge_large | asqa | K | exact_present | 99.07% | 0.89% | 0.05% | 2145 |
| bge_large | asqa | K | exact_absent | 0.00% | 96.18% | 3.82% | 2145 |
| bge_large | asqa | KT | exact_present | 89.56% | 8.25% | 2.19% | 2145 |
| bge_large | asqa | KT | exact_absent | 0.00% | 88.30% | 11.70% | 2145 |
| bge_large | ambig | K | exact_present | 99.36% | 0.64% | 0.00% | 939 |
| bge_large | ambig | K | exact_absent | 0.00% | 99.04% | 0.96% | 939 |
| bge_large | ambig | KT | exact_present | 88.07% | 11.82% | 0.11% | 939 |
| bge_large | ambig | KT | exact_absent | 0.00% | 96.17% | 3.83% | 939 |

With the own entry present, K retrieves it first for 98.62--99.36% of facet requests; KT lowers this to 87.11--89.65%. With the own entry absent, a wrong-meaning sibling is nearest for 96.18--99.25% under K and 88.30--96.17% under KT. The remainder is a cross-group distractor.

### Serving outcomes at requested prevalence mixes

Each prevalence cell is `wrong answers / fresh calls` per 1,000 total requests. Coverage is the share of facet/paraphrase requests with at least one candidate for which the policy has an available score. The cosine policy has complete coverage. Existing-score policies skip uncovered candidates.

| Retriever | Data | Style | State | k | Policy | Score coverage facet / para | 5% near-miss W/F | 20% near-miss W/F | 50% near-miss W/F |
|---|---|---|---|---:|---|---:|---:|---:|---:|
| minilm | asqa | K | exact_present | 1 | cosine | 100.00% / 100.00% | 41.6 / 281.2 | 36.5 / 240.3 | 26.3 / 158.4 |
| minilm | asqa | K | exact_present | 1 | nli | 0.79% / 91.58% | 0.1 / 381.0 | 0.3 / 478.5 | 0.7 / 673.5 |
| minilm | asqa | K | exact_present | 1 | judge | 0.79% / 91.58% | 0.1 / 358.0 | 0.4 / 459.1 | 0.9 / 661.2 |
| minilm | asqa | K | exact_present | 1 | cascade | 0.79% / 91.58% | 0.1 / 377.1 | 0.3 / 475.2 | 0.7 / 671.5 |
| minilm | asqa | K | exact_present | 5 | cosine | 100.00% / 100.00% | 41.6 / 281.2 | 36.5 / 240.3 | 26.3 / 158.4 |
| minilm | asqa | K | exact_present | 5 | nli | 99.67% / 99.86% | 3.0 / 334.1 | 11.8 / 429.9 | 29.6 / 621.5 |
| minilm | asqa | K | exact_present | 5 | judge | 99.67% / 99.86% | 5.4 / 301.1 | 21.4 / 394.6 | 53.6 / 581.4 |
| minilm | asqa | K | exact_present | 5 | cascade | 99.67% / 99.86% | 2.0 / 330.5 | 8.1 / 429.8 | 20.3 / 628.4 |
| minilm | asqa | K | exact_absent | 1 | cosine | 100.00% / 100.00% | 69.4 / 301.9 | 147.7 / 322.9 | 304.2 / 364.9 |
| minilm | asqa | K | exact_absent | 1 | nli | 94.50% / 91.58% | 2.4 / 378.6 | 9.7 / 469.1 | 24.2 / 650.0 |
| minilm | asqa | K | exact_absent | 1 | judge | 94.50% / 91.58% | 4.3 / 353.8 | 17.2 / 442.2 | 43.1 / 619.0 |
| minilm | asqa | K | exact_absent | 1 | cascade | 94.50% / 91.58% | 1.7 / 375.4 | 6.9 / 468.6 | 17.2 / 654.9 |
| minilm | asqa | K | exact_absent | 5 | cosine | 100.00% / 100.00% | 69.4 / 301.9 | 147.7 / 322.9 | 304.2 / 364.9 |
| minilm | asqa | K | exact_absent | 5 | nli | 99.77% / 99.86% | 3.0 / 334.1 | 11.8 / 429.9 | 29.6 / 621.5 |
| minilm | asqa | K | exact_absent | 5 | judge | 99.77% / 99.86% | 5.4 / 301.1 | 21.4 / 394.6 | 53.6 / 581.4 |
| minilm | asqa | K | exact_absent | 5 | cascade | 99.77% / 99.86% | 2.0 / 330.5 | 8.1 / 429.8 | 20.3 / 628.4 |
| minilm | asqa | KT | exact_present | 1 | cosine | 100.00% / 100.00% | 91.9 / 277.5 | 87.9 / 268.6 | 79.7 / 250.7 |
| minilm | asqa | KT | exact_present | 1 | nli | 8.34% / 83.72% | 1.0 / 431.4 | 3.9 / 518.1 | 9.8 / 691.5 |
| minilm | asqa | KT | exact_present | 1 | judge | 8.34% / 83.72% | 0.5 / 414.3 | 2.1 / 505.1 | 5.4 / 686.7 |
| minilm | asqa | KT | exact_present | 1 | cascade | 8.34% / 83.72% | 0.7 / 421.9 | 2.9 / 510.9 | 7.2 / 688.9 |
| minilm | asqa | KT | exact_present | 5 | cosine | 100.00% / 100.00% | 91.9 / 277.5 | 87.9 / 268.6 | 79.7 / 250.7 |
| minilm | asqa | KT | exact_present | 5 | nli | 96.22% / 98.59% | 6.0 / 342.8 | 24.0 / 427.6 | 59.9 / 597.3 |
| minilm | asqa | KT | exact_present | 5 | judge | 96.22% / 98.59% | 6.8 / 313.8 | 27.3 / 400.6 | 68.3 / 574.1 |
| minilm | asqa | KT | exact_present | 5 | cascade | 96.22% / 98.59% | 4.3 / 335.6 | 17.2 / 426.9 | 42.9 / 609.7 |
| minilm | asqa | KT | exact_absent | 1 | cosine | 100.00% / 100.00% | 117.6 / 287.5 | 190.5 / 308.5 | 336.4 / 350.5 |
| minilm | asqa | KT | exact_absent | 1 | nli | 88.67% / 83.72% | 4.5 / 427.9 | 18.1 / 503.9 | 45.2 / 656.0 |
| minilm | asqa | KT | exact_absent | 1 | judge | 88.67% / 83.72% | 5.1 / 409.8 | 20.2 / 487.0 | 50.6 / 641.4 |
| minilm | asqa | KT | exact_absent | 1 | cascade | 88.67% / 83.72% | 3.4 / 419.2 | 13.5 / 500.3 | 33.8 / 662.3 |
| minilm | asqa | KT | exact_absent | 5 | cosine | 100.00% / 100.00% | 117.6 / 287.5 | 190.5 / 308.5 | 336.4 / 350.5 |
| minilm | asqa | KT | exact_absent | 5 | nli | 96.64% / 98.59% | 6.0 / 342.7 | 24.1 / 427.4 | 60.4 / 596.9 |
| minilm | asqa | KT | exact_absent | 5 | judge | 96.64% / 98.59% | 6.9 / 313.7 | 27.6 / 400.3 | 69.0 / 573.4 |
| minilm | asqa | KT | exact_absent | 5 | cascade | 96.64% / 98.59% | 4.3 / 335.6 | 17.2 / 426.9 | 43.1 / 609.4 |
| minilm | ambig | K | exact_present | 1 | cosine | 100.00% / 100.00% | 41.2 / 226.6 | 36.9 / 193.8 | 28.3 / 128.3 |
| minilm | ambig | K | exact_present | 1 | nli | 1.28% / 92.90% | 0.2 / 393.5 | 0.8 / 488.6 | 2.1 / 678.8 |
| minilm | ambig | K | exact_present | 1 | judge | 1.28% / 92.90% | 0.3 / 402.1 | 1.1 / 495.6 | 2.7 / 682.8 |
| minilm | ambig | K | exact_present | 1 | cascade | 1.28% / 92.90% | 0.3 / 401.6 | 1.1 / 495.2 | 2.7 / 682.5 |
| minilm | ambig | K | exact_present | 5 | cosine | 100.00% / 100.00% | 41.2 / 226.6 | 36.9 / 193.8 | 28.3 / 128.3 |
| minilm | ambig | K | exact_present | 5 | nli | 100.00% / 99.84% | 1.6 / 355.1 | 6.6 / 451.7 | 16.5 / 644.9 |
| minilm | ambig | K | exact_present | 5 | judge | 100.00% / 99.84% | 3.9 / 358.3 | 15.8 / 447.2 | 39.4 / 625.0 |
| minilm | ambig | K | exact_present | 5 | cascade | 100.00% / 99.84% | 1.6 / 365.8 | 6.4 / 460.9 | 16.0 / 651.0 |
| minilm | ambig | K | exact_absent | 1 | cosine | 100.00% / 100.00% | 69.4 / 246.7 | 149.6 / 274.5 | 309.9 / 330.1 |
| minilm | ambig | K | exact_absent | 1 | nli | 94.46% / 92.90% | 1.2 / 392.5 | 4.7 / 484.8 | 11.7 / 669.2 |
| minilm | ambig | K | exact_absent | 1 | judge | 94.46% / 92.90% | 2.6 / 399.8 | 10.2 / 486.5 | 25.6 / 659.9 |
| minilm | ambig | K | exact_absent | 1 | cascade | 94.46% / 92.90% | 1.0 / 400.8 | 4.0 / 492.2 | 10.1 / 675.0 |
| minilm | ambig | K | exact_absent | 5 | cosine | 100.00% / 100.00% | 69.4 / 246.7 | 149.6 / 274.5 | 309.9 / 330.1 |
| minilm | ambig | K | exact_absent | 5 | nli | 100.00% / 99.84% | 1.7 / 355.0 | 6.8 / 451.5 | 17.0 / 644.4 |
| minilm | ambig | K | exact_absent | 5 | judge | 100.00% / 99.84% | 4.1 / 358.2 | 16.4 / 446.6 | 41.0 / 623.4 |
| minilm | ambig | K | exact_absent | 5 | cascade | 100.00% / 99.84% | 1.6 / 365.8 | 6.4 / 460.9 | 16.0 / 651.0 |
| minilm | ambig | KT | exact_present | 1 | cosine | 100.00% / 100.00% | 101.7 / 236.4 | 99.2 / 233.2 | 94.4 / 226.8 |
| minilm | ambig | KT | exact_present | 1 | nli | 11.61% / 84.04% | 0.5 / 440.8 | 2.1 / 527.4 | 5.3 / 700.6 |
| minilm | ambig | KT | exact_present | 1 | judge | 11.61% / 84.04% | 0.6 / 437.2 | 2.3 / 524.2 | 5.9 / 698.2 |
| minilm | ambig | KT | exact_present | 1 | cascade | 11.61% / 84.04% | 0.5 / 422.6 | 1.9 / 512.3 | 4.8 / 691.6 |
| minilm | ambig | KT | exact_present | 5 | cosine | 100.00% / 100.00% | 101.7 / 236.4 | 99.2 / 233.2 | 94.4 / 226.8 |
| minilm | ambig | KT | exact_present | 5 | nli | 98.62% / 98.19% | 5.2 / 352.5 | 20.9 / 438.2 | 52.2 / 609.8 |
| minilm | ambig | KT | exact_present | 5 | judge | 98.62% / 98.19% | 5.8 / 343.3 | 23.0 / 428.9 | 57.5 / 599.9 |
| minilm | ambig | KT | exact_present | 5 | cascade | 98.62% / 98.19% | 3.0 / 336.0 | 11.9 / 431.4 | 29.8 / 622.3 |
| minilm | ambig | KT | exact_absent | 1 | cosine | 100.00% / 100.00% | 128.1 / 244.8 | 205.1 / 266.9 | 359.0 / 311.0 |
| minilm | ambig | KT | exact_absent | 1 | nli | 90.84% / 84.04% | 2.8 / 438.6 | 11.1 / 518.5 | 27.7 / 678.3 |
| minilm | ambig | KT | exact_absent | 1 | judge | 90.84% / 84.04% | 3.6 / 434.2 | 14.3 / 512.3 | 35.7 / 668.4 |
| minilm | ambig | KT | exact_absent | 1 | cascade | 90.84% / 84.04% | 1.7 / 421.4 | 6.8 / 507.4 | 17.0 / 679.3 |
| minilm | ambig | KT | exact_absent | 5 | cosine | 100.00% / 100.00% | 128.1 / 244.8 | 205.1 / 266.9 | 359.0 / 311.0 |
| minilm | ambig | KT | exact_absent | 5 | nli | 98.83% / 98.19% | 5.8 / 352.0 | 23.0 / 436.1 | 57.5 / 604.5 |
| minilm | ambig | KT | exact_absent | 5 | judge | 98.83% / 98.19% | 6.0 / 343.1 | 24.1 / 427.8 | 60.2 / 597.2 |
| minilm | ambig | KT | exact_absent | 5 | cascade | 98.83% / 98.19% | 3.2 / 335.8 | 12.8 / 430.6 | 31.9 / 620.1 |
| bge_large | asqa | K | exact_present | 1 | cosine | 100.00% / 100.00% | 30.0 / 292.0 | 26.4 / 262.8 | 19.1 / 204.5 |
| bge_large | asqa | K | exact_present | 1 | nli | 0.84% / 93.98% | 0.1 / 365.2 | 0.2 / 465.3 | 0.5 / 665.4 |
| bge_large | asqa | K | exact_present | 1 | judge | 0.84% / 93.98% | 0.2 / 341.6 | 0.8 / 444.9 | 2.1 / 651.5 |
| bge_large | asqa | K | exact_present | 1 | cascade | 0.84% / 93.98% | 0.1 / 361.9 | 0.2 / 462.5 | 0.5 / 663.7 |
| bge_large | asqa | K | exact_present | 5 | cosine | 100.00% / 100.00% | 30.0 / 292.0 | 26.4 / 262.8 | 19.1 / 204.5 |
| bge_large | asqa | K | exact_present | 5 | nli | 99.81% / 99.89% | 3.0 / 333.9 | 11.8 / 429.7 | 29.6 / 621.4 |
| bge_large | asqa | K | exact_present | 5 | judge | 99.81% / 99.89% | 5.4 / 301.1 | 21.5 / 394.5 | 53.9 / 581.2 |
| bge_large | asqa | K | exact_present | 5 | cascade | 99.81% / 99.89% | 2.0 / 330.5 | 8.1 / 429.8 | 20.3 / 628.4 |
| bge_large | asqa | K | exact_absent | 1 | cosine | 100.00% / 100.00% | 45.6 / 320.7 | 88.7 / 377.7 | 174.8 / 491.6 |
| bge_large | asqa | K | exact_absent | 1 | nli | 93.38% / 93.98% | 2.4 / 362.8 | 9.7 / 455.8 | 24.2 / 641.7 |
| bge_large | asqa | K | exact_absent | 1 | judge | 93.38% / 93.98% | 4.3 / 337.5 | 17.2 / 428.6 | 42.9 / 610.7 |
| bge_large | asqa | K | exact_absent | 1 | cascade | 93.38% / 93.98% | 1.7 / 360.3 | 6.8 / 455.9 | 17.0 / 647.2 |
| bge_large | asqa | K | exact_absent | 5 | cosine | 100.00% / 100.00% | 45.6 / 320.7 | 88.7 / 377.7 | 174.8 / 491.6 |
| bge_large | asqa | K | exact_absent | 5 | nli | 99.91% / 99.89% | 3.0 / 333.9 | 11.8 / 429.7 | 29.6 / 621.4 |
| bge_large | asqa | K | exact_absent | 5 | judge | 99.91% / 99.89% | 5.4 / 301.1 | 21.6 / 394.4 | 54.1 / 580.9 |
| bge_large | asqa | K | exact_absent | 5 | cascade | 99.91% / 99.89% | 2.0 / 330.5 | 8.1 / 429.8 | 20.3 / 628.4 |
| bge_large | asqa | KT | exact_present | 1 | cosine | 100.00% / 100.00% | 69.0 / 282.3 | 67.3 / 281.0 | 63.9 / 278.2 |
| bge_large | asqa | KT | exact_present | 1 | nli | 7.93% / 87.34% | 0.9 / 409.4 | 3.6 / 499.8 | 9.1 / 680.5 |
| bge_large | asqa | KT | exact_present | 1 | judge | 7.93% / 87.34% | 0.7 / 390.9 | 2.8 / 484.9 | 7.0 / 672.8 |
| bge_large | asqa | KT | exact_present | 1 | cascade | 7.93% / 87.34% | 0.8 / 400.0 | 3.1 / 492.3 | 7.7 / 676.9 |
| bge_large | asqa | KT | exact_present | 5 | cosine | 100.00% / 100.00% | 69.0 / 282.3 | 67.3 / 281.0 | 63.9 / 278.2 |
| bge_large | asqa | KT | exact_present | 5 | nli | 94.92% / 99.13% | 6.0 / 340.6 | 24.1 / 425.6 | 60.4 / 595.7 |
| bge_large | asqa | KT | exact_present | 5 | judge | 94.92% / 99.13% | 6.9 / 310.2 | 27.7 / 397.3 | 69.2 / 571.4 |
| bge_large | asqa | KT | exact_present | 5 | cascade | 94.92% / 99.13% | 4.4 / 332.2 | 17.6 / 423.8 | 44.1 / 606.8 |
| bge_large | asqa | KT | exact_absent | 1 | cosine | 100.00% / 100.00% | 87.5 / 297.2 | 141.2 / 340.6 | 248.8 / 427.4 |
| bge_large | asqa | KT | exact_absent | 1 | nli | 85.92% / 87.34% | 4.7 / 405.6 | 18.6 / 484.8 | 46.6 / 643.0 |
| bge_large | asqa | KT | exact_absent | 1 | judge | 85.92% / 87.34% | 5.4 / 386.2 | 21.7 / 466.0 | 54.3 / 625.5 |
| bge_large | asqa | KT | exact_absent | 1 | cascade | 85.92% / 87.34% | 3.5 / 397.2 | 14.2 / 481.2 | 35.4 / 649.2 |
| bge_large | asqa | KT | exact_absent | 5 | cosine | 100.00% / 100.00% | 87.5 / 297.2 | 141.2 / 340.6 | 248.8 / 427.4 |
| bge_large | asqa | KT | exact_absent | 5 | nli | 95.29% / 99.13% | 6.0 / 340.6 | 24.1 / 425.6 | 60.4 / 595.7 |
| bge_large | asqa | KT | exact_absent | 5 | judge | 95.29% / 99.13% | 6.9 / 310.2 | 27.7 / 397.3 | 69.2 / 571.4 |
| bge_large | asqa | KT | exact_absent | 5 | cascade | 95.29% / 99.13% | 4.4 / 332.2 | 17.6 / 423.8 | 44.1 / 606.8 |
| bge_large | ambig | K | exact_present | 1 | cosine | 100.00% / 100.00% | 15.4 / 241.7 | 13.7 / 222.4 | 10.1 / 183.7 |
| bge_large | ambig | K | exact_present | 1 | nli | 0.64% / 95.62% | 0.2 / 379.4 | 0.6 / 476.8 | 1.6 / 671.8 |
| bge_large | ambig | K | exact_present | 1 | judge | 0.64% / 95.62% | 0.2 / 385.9 | 0.8 / 482.2 | 2.1 / 674.8 |
| bge_large | ambig | K | exact_present | 1 | cascade | 0.64% / 95.62% | 0.2 / 388.4 | 0.8 / 484.3 | 2.1 / 676.1 |
| bge_large | ambig | K | exact_present | 5 | cosine | 100.00% / 100.00% | 15.4 / 241.7 | 13.7 / 222.4 | 10.1 / 183.7 |
| bge_large | ambig | K | exact_present | 5 | nli | 100.00% / 99.89% | 1.7 / 354.5 | 6.8 / 451.0 | 17.0 / 644.1 |
| bge_large | ambig | K | exact_present | 5 | judge | 100.00% / 99.89% | 4.0 / 357.7 | 16.2 / 446.4 | 40.5 / 623.6 |
| bge_large | ambig | K | exact_present | 5 | cascade | 100.00% / 99.89% | 1.6 / 365.2 | 6.4 / 460.4 | 16.0 / 650.8 |
| bge_large | ambig | K | exact_absent | 1 | cosine | 100.00% / 100.00% | 29.0 / 271.9 | 68.0 / 343.3 | 145.9 / 486.1 |
| bge_large | ambig | K | exact_absent | 1 | nli | 94.36% / 95.62% | 1.3 / 378.2 | 5.3 / 472.2 | 13.3 / 660.1 |
| bge_large | ambig | K | exact_absent | 1 | judge | 94.36% / 95.62% | 3.0 / 383.1 | 11.9 / 471.1 | 29.8 / 647.1 |
| bge_large | ambig | K | exact_absent | 1 | cascade | 94.36% / 95.62% | 1.2 / 387.4 | 4.9 / 480.3 | 12.2 / 666.0 |
| bge_large | ambig | K | exact_absent | 5 | cosine | 100.00% / 100.00% | 29.0 / 271.9 | 68.0 / 343.3 | 145.9 / 486.1 |
| bge_large | ambig | K | exact_absent | 5 | nli | 100.00% / 99.89% | 1.7 / 354.5 | 6.8 / 451.0 | 17.0 / 644.1 |
| bge_large | ambig | K | exact_absent | 5 | judge | 100.00% / 99.89% | 4.1 / 357.7 | 16.4 / 446.1 | 41.0 / 623.1 |
| bge_large | ambig | K | exact_absent | 5 | cascade | 100.00% / 99.89% | 1.6 / 365.2 | 6.4 / 460.4 | 16.0 / 650.8 |
| bge_large | ambig | KT | exact_present | 1 | cosine | 100.00% / 100.00% | 71.3 / 223.3 | 72.1 / 228.9 | 73.8 / 240.1 |
| bge_large | ambig | KT | exact_present | 1 | nli | 11.40% / 87.67% | 0.9 / 416.1 | 3.6 / 505.4 | 9.1 / 684.1 |
| bge_large | ambig | KT | exact_present | 1 | judge | 11.40% / 87.67% | 0.7 / 412.8 | 2.8 / 503.3 | 6.9 / 684.4 |
| bge_large | ambig | KT | exact_present | 1 | cascade | 11.40% / 87.67% | 0.8 / 400.1 | 3.0 / 492.4 | 7.5 / 677.2 |
| bge_large | ambig | KT | exact_present | 5 | cosine | 100.00% / 100.00% | 71.3 / 223.3 | 72.1 / 228.9 | 73.8 / 240.1 |
| bge_large | ambig | KT | exact_present | 5 | nli | 98.30% / 99.09% | 5.8 / 347.4 | 23.0 / 432.3 | 57.5 / 602.0 |
| bge_large | ambig | KT | exact_present | 5 | judge | 98.30% / 99.09% | 6.1 / 338.9 | 24.5 / 424.0 | 61.2 / 594.0 |
| bge_large | ambig | KT | exact_present | 5 | cascade | 98.30% / 99.09% | 3.3 / 332.1 | 13.2 / 427.1 | 33.0 / 617.2 |
| bge_large | ambig | KT | exact_absent | 1 | cosine | 100.00% / 100.00% | 91.0 / 236.8 | 150.9 / 283.0 | 270.8 / 375.4 |
| bge_large | ambig | KT | exact_absent | 1 | nli | 91.69% / 87.67% | 3.5 / 413.5 | 14.1 / 495.0 | 35.1 / 658.0 |
| bge_large | ambig | KT | exact_absent | 1 | judge | 91.69% / 87.67% | 4.5 / 409.0 | 17.9 / 488.2 | 44.7 / 646.6 |
| bge_large | ambig | KT | exact_absent | 1 | cascade | 91.69% / 87.67% | 2.1 / 398.7 | 8.5 / 486.9 | 21.3 / 663.3 |
| bge_large | ambig | KT | exact_absent | 5 | cosine | 100.00% / 100.00% | 91.0 / 236.8 | 150.9 / 283.0 | 270.8 / 375.4 |
| bge_large | ambig | KT | exact_absent | 5 | nli | 98.72% / 99.09% | 6.2 / 346.9 | 24.9 / 430.4 | 62.3 / 597.2 |
| bge_large | ambig | KT | exact_absent | 5 | judge | 98.72% / 99.09% | 6.2 / 338.9 | 24.7 / 423.8 | 61.8 / 593.5 |
| bge_large | ambig | KT | exact_absent | 5 | cascade | 98.72% / 99.09% | 3.4 / 332.1 | 13.4 / 426.9 | 33.5 / 616.7 |

**Key simulation findings.** At 20% near-miss prevalence with exact entries present, cosine top-1 produces 13.7--99.2 wrong answers and 193.8--281.0 fresh calls per 1,000, depending on dataset, style, and retriever. The restricted cascade top-1 produces 0.2--3.1 wrong answers but 462.5--512.3 fresh calls because the own facet candidate has no designated-pair checker score. Cascade top-5 lowers fresh calls to 423.8--460.9 but raises wrong answers to 6.4--17.6 by reaching scored siblings. Removing the own facet entry raises cosine top-1 wrong answers to 68.0--205.1 per 1,000 at the same prevalence. These restricted-checker numbers should not be read as a deployable full-retrieval estimate.

CPU embedding validation reproduced committed designated-pair cosine scores with correlation 1.0 and maximum absolute difference 0.00000226. MiniLM took 36.9s; bge-large took 820.1s, with at most six CPU threads.

### Simulation simplifications

- The cache is static and contains every clean test entry in a dataset; no insertion, eviction, or answer generation is simulated.
- Facet requests are unique incoming entries, not pair-weighted ordered facet-pair rows.
- All non-own accepted candidates are counted wrong; cross-group answer coincidences are not credited.
- NLI, Qwen-judge, and cascade policies skip candidates without a committed designated-pair score and make a fresh call if no covered candidate passes.
- Top-5 checks candidates in retrieval order and reuses the first passing candidate.
- Exact-absent removes only a facet request's own entry; paraphrases retain their source entry.
- The prevalence calculation treats facet requests as near misses and paraphrases as safe repeats, then linearly mixes their empirical conditional rates.
- Top-5 checks candidates sequentially and can therefore accept a lower-ranked wrong candidate after rejecting a higher-ranked candidate.

## What weakens or qualifies the paper's claims

- The clean-fixed alternative is not a like-for-like safety win: under KT it retains at most 21.12% of paraphrases for the evaluated single verifiers and at most 12.75% for the cascade.
- The paper's statement that the cascade is lowest in all cells survives calibration-only comparator selection for the observed point estimates, and all messy paired intervals exclude zero. The clean-cell advantages remain unresolved.
- Threshold-selection uncertainty does not erase the primary ASQA-KT gain, but comparator identity changes often across bootstrap calibration samples. Claims about which single checker is best should be conditional on calibration uncertainty.
- Realistic multi-entry retrieval changes the task substantially. Exact entries usually protect K traffic but fail to rank first for roughly 10--13% of KT facet requests. If the exact entry is absent, a sibling dominates retrieval. The existing pairwise NLI/judge scores do not cover exact or cross-group candidates, so the score-only cascade simulation necessarily has high fresh-call rates and cannot establish end-to-end multi-entry performance.
