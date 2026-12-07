# W2: is query similarity a usable decision variable on sibling interpretations?

Written and committed 2026-11-13 before the analysis ran. Descriptive analysis of existing scores; no new model calls.
Code: `analyze_w2.py`. Addresses review weakness W2: the paper's thesis (a similarity threshold cannot be made safe on
near-identical questions with different answers) has no direct test.

## Data

Fresh run 2 test pairs (`i2_rewrite_cascade/data/{asqa,ambig}`): paraphrase pairs (should reuse) and wrong-meaning facet
pairs (must not reuse), under clean, K and KT incoming-query styles. Test split only (calibration excluded), so the
"best threshold" below is an oracle picked on test and therefore an upper bound on what any threshold can achieve.

Cosine scores: MiniLM, bge-small (`i2_baselines/scores_cosine.npz`), bge-large, Qwen3-Embedding-0.6B
(`i2_robustness/scores_embed.npz`). For contrast: NLI mutual entailment (`i2_rewrite_cascade/scores_nli.npz`) and the
Qwen3-8B judge P(yes) (`scores_judge.npz`), same pairs.

## Statistics (per dataset, style, scorer)

1. **Oracle floor**: the minimum wrong-meaning acceptance over all thresholds whose test paraphrase reuse is >= 70%.
   Also at >= 50% and >= 90% reuse. A scorer is "usable" at a reuse level if its floor is <= 5% (the usual vCache-style
   error bound); this label is fixed now.
2. **Separation**: ROC AUC between paraphrase and wrong-meaning scores; and the overlap coefficient of the two score
   distributions (shared area of the two normalised histograms, 50 equal-width bins on [min, max]).
3. **Within-question view**: for each ambiguous question with >= 1 paraphrase and >= 1 wrong-meaning pair in the test
   split, the share of questions where the *maximum* wrong-meaning score exceeds the *minimum* paraphrase score
   (i.e. no per-question threshold separates them either). This tests whether per-entry thresholds (vCache's idea)
   could escape the problem in principle.
4. Bootstrap 95% CI over ambiguous questions (2,000 resamples, seed 0) for the oracle floor at 70%.

## Figure

Per embedder (4 panels) on ASQA clean and KT: overlaid histograms of paraphrase vs wrong-meaning cosine, with the
70%-reuse oracle threshold marked. NLI panel for contrast. Saved as `fig_separability.pdf/png`.

## Reading rule (fixed now)

The thesis is supported for an embedder if its oracle floor at 70% reuse is > 5% in every dataset x style cell.
It is supported for the embedding family if that holds for all four embedders. It is *not* a claim about NLI or the
judge, which are reported for contrast only. No threshold in this file is changed after seeing the numbers.
