# Answer-aware judge and paraphrase validation

Wrong reuse is measured on held-out wrong-meaning facet pairs. Checker thresholds and cascades are calibrated to 70% calibration-paraphrase reuse. Lower wrong reuse is better.

## Paraphrase validation

| Dataset | n | Qwen same | Phi same | Agreement | Cohen’s κ | Flagged by both |
|---|---:|---:|---:|---:|---:|---:|
| asqa | 6666 | 92.66% | 96.67% | 93.02% | 0.3146 | 123 (1.85%) |
| ambig | 2705 | 93.01% | 94.97% | 92.79% | 0.3627 | 65 (2.40%) |
| overall | 9371 | 92.76% | 96.18% | 92.96% | 0.3294 | 188 (2.01%) |

## Wrong-pair label noise

The preregistered primary estimate is the union of a clean answer-aware judge positive and a normalized answer string match.

| Dataset | Cached answer | Judge-positive | String match | Union estimate [Wilson 95% CI] |
|---|---|---:|---:|---:|
| asqa | generated | 6.45% | 6.40% | 11.47% [10.57, 12.44] |
| asqa | gold | 7.09% | 1.80% | 8.54% [7.76, 9.39] |
| ambig | generated | 2.41% | 3.27% | 5.26% [4.65, 5.95] |
| ambig | gold | 4.06% | 1.18% | 5.06% [4.46, 5.74] |

## Checker comparison

`answer_generated` is the preregistered answer-aware judge; `answer_gold` is its gold-answer sensitivity analysis; `question_only` is the prior judge reference.

| Dataset | Noise | Filter | Judge | NLI wrong | Judge wrong | Cascade wrong | Para reuse | Calls | Beats both |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| asqa | clean | unfiltered | question_only | 0.58% [0.28, 0.93] | 0.58% [0.35, 0.84] | 0.42% [0.20, 0.68] | 71.68% | 21.07% | NO |
| asqa | clean | unfiltered | answer_generated | 0.58% [0.28, 0.93] | 3.38% [2.63, 4.20] | 0.56% [0.28, 0.88] | 68.89% | 7.41% | NO |
| asqa | clean | unfiltered | answer_gold | 0.58% [0.28, 0.93] | 1.40% [1.02, 1.84] | 0.40% [0.18, 0.65] | 69.40% | 18.33% | NO |
| asqa | clean | filtered | question_only | 0.53% [0.26, 0.88] | 0.58% [0.35, 0.84] | 0.33% [0.13, 0.57] | 70.30% | 18.17% | NO |
| asqa | clean | filtered | answer_generated | 0.53% [0.26, 0.88] | 3.29% [2.56, 4.09] | 0.56% [0.28, 0.87] | 69.21% | 12.57% | NO |
| asqa | clean | filtered | answer_gold | 0.53% [0.26, 0.88] | 1.27% [0.91, 1.68] | 0.47% [0.22, 0.75] | 68.30% | 15.42% | NO |
| asqa | K | unfiltered | question_only | 3.05% [2.34, 3.80] | 6.36% [5.24, 7.61] | 2.07% [1.55, 2.70] | 70.33% | 21.20% | YES |
| asqa | K | unfiltered | answer_generated | 3.05% [2.34, 3.80] | 11.76% [10.13, 13.48] | 2.38% [1.80, 3.02] | 69.12% | 15.97% | YES |
| asqa | K | unfiltered | answer_gold | 3.05% [2.34, 3.80] | 6.11% [5.09, 7.24] | 2.05% [1.51, 2.63] | 69.90% | 13.49% | YES |
| asqa | K | filtered | question_only | 2.85% [2.17, 3.57] | 6.14% [5.07, 7.34] | 1.89% [1.38, 2.50] | 69.70% | 16.19% | YES |
| asqa | K | filtered | answer_generated | 2.85% [2.17, 3.57] | 11.47% [9.85, 13.17] | 2.18% [1.61, 2.80] | 69.35% | 18.62% | YES |
| asqa | K | filtered | answer_gold | 2.85% [2.17, 3.57] | 6.00% [4.98, 7.14] | 1.89% [1.40, 2.45] | 69.60% | 15.86% | YES |
| asqa | KT | unfiltered | question_only | 6.87% [5.72, 8.11] | 8.58% [7.27, 9.96] | 4.85% [3.91, 5.80] | 70.19% | 22.09% | YES |
| asqa | KT | unfiltered | answer_generated | 6.87% [5.72, 8.11] | 14.45% [12.64, 16.31] | 5.18% [4.21, 6.23] | 69.81% | 21.16% | YES |
| asqa | KT | unfiltered | answer_gold | 6.87% [5.72, 8.11] | 8.49% [7.29, 9.79] | 4.96% [4.05, 5.95] | 69.60% | 22.42% | YES |
| asqa | KT | filtered | question_only | 6.83% [5.68, 8.05] | 8.14% [6.87, 9.45] | 4.54% [3.68, 5.45] | 69.93% | 22.07% | YES |
| asqa | KT | filtered | answer_generated | 6.83% [5.68, 8.05] | 14.27% [12.44, 16.12] | 5.29% [4.34, 6.30] | 69.86% | 16.20% | YES |
| asqa | KT | filtered | answer_gold | 6.83% [5.68, 8.05] | 8.34% [7.17, 9.67] | 4.71% [3.80, 5.66] | 69.21% | 22.35% | YES |
| ambig | clean | unfiltered | question_only | 0.31% [0.05, 0.61] | 0.24% [0.09, 0.44] | 0.22% [0.07, 0.43] | 69.10% | 12.52% | NO |
| ambig | clean | unfiltered | answer_generated | 0.31% [0.05, 0.61] | 1.16% [0.68, 1.71] | 0.20% [0.04, 0.40] | 69.21% | 11.75% | NO |
| ambig | clean | unfiltered | answer_gold | 0.31% [0.05, 0.61] | 0.59% [0.32, 0.91] | 0.15% [0.02, 0.34] | 65.26% | 19.41% | NO |
| ambig | clean | filtered | question_only | 0.31% [0.05, 0.61] | 0.24% [0.09, 0.44] | 0.22% [0.07, 0.43] | 70.68% | 12.50% | NO |
| ambig | clean | filtered | answer_generated | 0.31% [0.05, 0.61] | 1.05% [0.61, 1.55] | 0.20% [0.04, 0.40] | 70.73% | 11.63% | NO |
| ambig | clean | filtered | answer_gold | 0.31% [0.05, 0.61] | 0.59% [0.32, 0.91] | 0.18% [0.04, 0.36] | 68.49% | 12.50% | NO |
| ambig | K | unfiltered | question_only | 0.92% [0.41, 1.62] | 2.43% [1.60, 3.37] | 0.72% [0.35, 1.17] | 66.65% | 18.26% | NO |
| ambig | K | unfiltered | answer_generated | 0.92% [0.41, 1.62] | 5.79% [4.18, 7.64] | 1.29% [0.67, 2.09] | 69.48% | 18.26% | NO |
| ambig | K | unfiltered | answer_gold | 0.92% [0.41, 1.62] | 2.72% [1.58, 3.98] | 0.70% [0.28, 1.22] | 66.81% | 15.66% | NO |
| ambig | K | filtered | question_only | 0.81% [0.36, 1.41] | 2.32% [1.53, 3.24] | 0.72% [0.35, 1.17] | 67.89% | 18.18% | NO |
| ambig | K | filtered | answer_generated | 0.81% [0.36, 1.41] | 5.52% [3.98, 7.27] | 1.01% [0.50, 1.70] | 70.19% | 15.54% | NO |
| ambig | K | filtered | answer_gold | 0.81% [0.36, 1.41] | 2.63% [1.53, 3.86] | 0.88% [0.39, 1.48] | 68.11% | 18.18% | NO |
| ambig | KT | unfiltered | question_only | 3.57% [2.47, 4.94] | 4.32% [3.01, 5.76] | 1.99% [1.14, 3.06] | 70.38% | 14.31% | YES |
| ambig | KT | unfiltered | answer_generated | 3.57% [2.47, 4.94] | 10.06% [8.10, 12.35] | 2.41% [1.53, 3.53] | 68.73% | 19.66% | YES |
| ambig | KT | unfiltered | answer_gold | 3.57% [2.47, 4.94] | 4.38% [3.24, 5.78] | 2.19% [1.38, 3.24] | 69.58% | 18.65% | YES |
| ambig | KT | filtered | question_only | 3.27% [2.20, 4.61] | 3.97% [2.73, 5.38] | 1.71% [0.95, 2.58] | 69.58% | 19.39% | YES |
| ambig | KT | filtered | answer_generated | 3.27% [2.20, 4.61] | 8.75% [6.91, 10.84] | 2.13% [1.29, 3.17] | 69.42% | 14.29% | YES |
| ambig | KT | filtered | answer_gold | 3.27% [2.20, 4.61] | 4.30% [3.16, 5.65] | 1.86% [1.05, 2.91] | 69.91% | 14.29% | YES |

## Preregistered decisions

- **answer_aware_cascade_beats_both_primary: YES**
- **answer_aware_cascade_beats_both_replication: YES**
- **estimated_label_noise_below_10_percent: NO**
- **primary_holds_after_removing_jointly_flagged_paraphrases: YES**
- **replication_holds_after_removing_jointly_flagged_paraphrases: YES**

## Models and licences

- Qwen/Qwen3-8B-FP8: Apache-2.0.
- microsoft/Phi-4-mini-instruct: MIT.
- cross-encoder/nli-deberta-v3-large: Apache-2.0 (scores reused unchanged from the prior package).
