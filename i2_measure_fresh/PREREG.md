# Preregistration: fresh-data semantic-cache headline measurement

Written 2026-11-10 and committed before loading or analyzing cosine-score values for this measurement.

## Question

Does the original headline result replicate on the same fresh ASQA and AmbigQA release used by the method experiments: does a plain cosine semantic cache wrongly reuse answers on natural facet changes at least twice as often as on Cliffs and Slopes constructed N1 aspect changes?

## Data and pairs

- **Fresh ASQA:** the fixed `i2_rewrite_cascade/data/asqa` release, sourced from ASQA train rows 1200–2399 after the deterministic filtering, sort, and seed-1 shuffle in `i2_rewrite_cascade/prep_rw.py` (400 ambiguous questions for calibration, 800 for test).
- **Fresh AmbigQA:** the fixed `i2_rewrite_cascade/data/ambig` release, sourced from AmbigQA train after ASQA overlap removal and the deterministic seed-3 selection in `prep_rw.py` (100 ambiguous questions for calibration, 200 for test).
- **Natural wrong-meaning pairs:** every `facet_pairs.json` record in the test split. These are ordered pairs of distinct facets under one ambiguous question with non-overlapping normalized answer sets. The correct cache decision is MISS. Only the stored and incoming clean question strings from `entries.json` are used; no keyword, typo, or rewrite condition is used.
- **Own-dataset calibration paraphrases:** every generated paraphrase in `paraphrases.json` whose source entry is in that dataset's calibration split. The correct cache decision is HIT.
- **Cliffs and Slopes:** `data/benchmark.jsonl` from Hugging Face dataset `tedbelford/cliffs-and-slopes-semantic-cache`. Keep only English CC BY 4.0 domains `academic_nlp`, `tech_docs`, and `medical`. Invariant-axis records are true paraphrases; axis `N1` records are constructed aspect changes whose correct decision is MISS. Exclude `university_admin` and non-English records.

The embeddings are `sentence-transformers/all-MiniLM-L6-v2` and `BAAI/bge-small-en-v1.5`. Similarity is cosine between normalized embeddings. Existing clean-condition arrays in `i2_baselines/scores_cosine.npz` will be reused only if all expected keys exist, each array length equals the exact `box_rw.py` item order (all facet pairs in file order, followed by paraphrases in entry/file order), and the score-producing code is confirmed to construct that same order. Cliffs scores may be reused from the original measurement only if pair definitions, order, model, and score semantics can be verified; otherwise they will be computed on CPU.

## Threshold rules

Results are reported under both rules, with a hit defined as cosine greater than or equal to the threshold.

1. **Original Cliffs-calibrated rule:** for each embedder, set the threshold to `numpy.quantile(Cliffs invariant scores, 0.30)`, exactly as in the original measurement, so approximately 70% of Cliffs true paraphrases are reused. Apply that one threshold unchanged to fresh ASQA test facets, fresh AmbigQA test facets, and Cliffs N1 pairs.
2. **Paper protocol, own-calibration rule:** separately for each fresh dataset and embedder, sort that dataset's calibration-paraphrase scores descending and choose element `ceil(0.70 * n) - 1`, the most conservative observed threshold that reuses at least 70% of calibration paraphrases. Apply it unchanged to that dataset's test facets and to Cliffs N1. Because ASQA and AmbigQA can select different thresholds, each receives its own Cliffs comparator.

No test facet score influences a threshold.

## Outcomes, uncertainty, and sweep

For each fresh dataset, the wrong-reuse rate is the share of test facet pairs at or above threshold. For Cliffs N1 it is the share of N1 pairs at or above the same threshold. Report the ratio `fresh wrong reuse / Cliffs N1 wrong reuse`; if the Cliffs rate is zero, report the ratio as infinite when the fresh rate is positive and undefined when both are zero.

Confidence intervals for fresh wrong-reuse rates use 2,000 cluster-bootstrap replicates over ambiguous-question `aid` values, sampling the same number of question clusters with replacement, concatenating all ordered facet pairs in sampled clusters, using `random.Random(0)`, and taking sorted replicates 50 and 1949 as the 95% interval. Cliffs N1 rates and ratios use no bootstrap interval because Cliffs records are not grouped by the natural ambiguous-question units specified for resampling.

The threshold sweep reports, for both embedders:

- fixed cosine thresholds 0.80, 0.85, 0.90, and 0.95; and
- Cliffs-invariant recall targets 50%, 70%, and 90%, using `numpy.quantile(scores, 1 - target)` as in the original measurement.

Each sweep row reports threshold, Cliffs paraphrase reuse, fresh ASQA test-facet wrong reuse, fresh AmbigQA test-facet wrong reuse, Cliffs N1 wrong reuse, and both fresh/Cliffs ratios. The sweep is descriptive and does not alter the decision.

## Decision rule

A threshold rule **replicates** only if both `ASQA/Cliffs N1 >= 2` and `AmbigQA/Cliffs N1 >= 2` for both embedders. Report a verdict separately for the original Cliffs-calibrated rule and the paper-protocol own-calibration rule. The paper-protocol rule passes only if all four dataset-by-embedder ratios meet the bar using each dataset's own Cliffs comparator. Otherwise report **does not replicate**, without changing thresholds, pairs, or the decision bar.
