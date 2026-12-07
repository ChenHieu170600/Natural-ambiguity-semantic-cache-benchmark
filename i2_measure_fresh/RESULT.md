# Fresh-data semantic-cache headline measurement

The preregistered comparison **does not replicate under either threshold rule**. ASQA clears the 2× bar with both embedders, but AmbigQA clears it only with MiniLM; bge-small gives 1.17× under the original rule and 1.20× under own-dataset calibration.

## Headline results

Fresh-data cells are wrong reuse with 95% ambiguous-question cluster-bootstrap intervals. Cliffs N1 is the wrong-reuse comparator. Ratios are fresh/Cliffs.

### Original rule: threshold from 70% Cliffs paraphrase reuse

| Embedder | Threshold | ASQA fresh | AmbigQA | Cliffs N1 | ASQA/Cliffs | Ambig/Cliffs |
|---|---:|---:|---:|---:|---:|---:|
| minilm | 0.877623 | 53.18% [49.14, 57.41] | 35.69% [30.40, 41.45] | 9.01% | 5.90× | 3.96× |
| bge_small | 0.924037 | 24.50% [21.70, 27.37] | 11.84% [9.43, 14.38] | 10.08% | 2.43× | 1.17× |

**Verdict: DOES NOT REPLICATE.**

### Paper protocol: each dataset's own 70% calibration paraphrases

Each dataset selects a different threshold, so the Cliffs N1 comparator is evaluated separately at that threshold.

| Embedder | Dataset | Threshold | Fresh wrong reuse | Cliffs N1 | Ratio | Calibration paraphrase reuse |
|---|---|---:|---:|---:|---:|---:|
| minilm | asqa | 0.897570 | 43.26% [39.42, 47.12] | 5.50% | 7.87× | 70.01% |
| minilm | ambig | 0.897909 | 27.05% [22.46, 31.99] | 5.50% | 4.92× | 70.04% |
| bge_small | asqa | 0.920300 | 26.90% [23.84, 29.99] | 11.40% | 2.36× | 70.01% |
| bge_small | ambig | 0.923366 | 12.32% [9.86, 14.88] | 10.28% | 1.20× | 70.04% |

**Verdict: DOES NOT REPLICATE.**

## Threshold sweep

| Embedder | Threshold rule | Threshold | Cliffs paraphrase reuse | ASQA wrong | Ambig wrong | Cliffs N1 wrong | ASQA/Cliffs | Ambig/Cliffs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| minilm | fixed 0.80 | 0.800000 | 87.68% | 77.19% | 68.04% | 31.49% | 2.45× | 2.16× |
| minilm | fixed 0.85 | 0.850000 | 78.48% | 63.58% | 50.15% | 15.19% | 4.19× | 3.30× |
| minilm | fixed 0.90 | 0.900000 | 60.52% | 41.97% | 26.00% | 5.26% | 7.98× | 4.94× |
| minilm | fixed 0.95 | 0.950000 | 27.11% | 16.14% | 10.08% | 0.64% | 25.31× | 15.81× |
| minilm | Cliffs recall 50% | 0.918995 | 50.00% | 32.73% | 19.47% | 3.11% | 10.53× | 6.26× |
| minilm | Cliffs recall 70% | 0.877623 | 70.00% | 53.18% | 35.69% | 9.01% | 5.90× | 3.96× |
| minilm | Cliffs recall 90% | 0.781662 | 90.00% | 80.39% | 73.65% | 37.58% | 2.14× | 1.96× |
| bge_small | fixed 0.80 | 0.800000 | 97.94% | 85.10% | 77.82% | 73.93% | 1.15× | 1.05× |
| bge_small | fixed 0.85 | 0.850000 | 94.21% | 65.54% | 48.93% | 47.27% | 1.39× | 1.04× |
| bge_small | fixed 0.90 | 0.900000 | 82.49% | 36.99% | 21.00% | 20.17% | 1.83× | 1.04× |
| bge_small | fixed 0.95 | 0.950000 | 48.81% | 10.58% | 4.21% | 3.55% | 2.98× | 1.19× |
| bge_small | Cliffs recall 50% | 0.948816 | 50.00% | 11.07% | 4.60% | 3.83% | 2.89× | 1.20× |
| bge_small | Cliffs recall 70% | 0.924037 | 70.00% | 24.50% | 11.84% | 10.08% | 2.43× | 1.17× |
| bge_small | Cliffs recall 90% | 0.875301 | 90.00% | 50.78% | 33.19% | 33.08% | 1.53× | 1.00× |

## Data and checks

- Fresh test facet pairs: ASQA 4,498 from 771 ambiguous questions; AmbigQA 4,562 from 195 ambiguous questions.
- Own calibration paraphrases: ASQA 2,281; AmbigQA 831.
- Cliffs English CC BY domains: 15,030 invariant paraphrases and 2,509 N1 aspect changes.
- Existing fresh cosine arrays passed key, length, structural-boundary order, and direct-score checks against the exact `box_rw.py` item construction. Cliffs cosine scores were recomputed on CPU because no complete reusable raw-score arrays existed.
- Confidence intervals use 2,000 ambiguous-question cluster-bootstrap replicates with seed 0 and preregistered order statistics 50 and 1949.

Raw machine-readable values and provenance are in `results.json`; full Cliffs arrays are in `scores_cliffs.npz`.
