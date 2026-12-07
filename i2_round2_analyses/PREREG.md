# Preregistered round-2 analyses

This directory contains two CPU-only analyses of already-computed scores. No model inference or score regeneration is permitted. Run 1 is `i2_cascade_fresh`; run 2 is `i2_rewrite_cascade`, using only the unsuffixed `clean`, `K`, and `KT` arrays. Item order, calibration/test split, ambiguity-cluster identifier (`aid`), and cascade calibration follow the corresponding fresh-run scripts exactly.

## Shared definitions

- Datasets: ASQA and AmbigQA. Styles: `clean`, `K`, and `KT`. Runs are analyzed separately.
- Items are reconstructed in the source scripts' order: one row per `facet_pairs.json` stored entry, followed by one row per paraphrase in `paraphrases.json`.
- A wrong reuse is acceptance on a held-out facet-pair row. Paraphrase reuse is acceptance on a held-out paraphrase row.
- Single checkers are MiniLM cosine, BGE-small cosine, BGE-large cosine, Qwen-0.6B cosine, NLI, and the Qwen judge. The cascade combines NLI and the Qwen judge at the 20% calibration judge-call budget.
- NLI and judge arrays are run-specific. The supplied cosine arrays have run-2 lengths and order. A post-preregistration input-integrity check found that run 1 and run 2 contain different item sets and lengths (ASQA: 13,487 versus 13,650; AmbigQA: 9,227 versus 9,209), and no run-1 cosine archive exists under the cleanroom. Therefore cosine methods are reported for run 2 only; run-1 cosine cells are explicitly marked unavailable rather than applying misaligned scores. This availability amendment was committed before analysis computation.
- The ordinary calibration-selected single-checker threshold is the score at rank `ceil(0.70 n)` after sorting calibration paraphrase scores descending, exactly as in the source scripts. Acceptance is score greater than or equal to the threshold.
- Cascade calibration uses the source 41-point percentile grids from 0 through 100 for NLI lower/upper boundaries and judge threshold. It minimizes calibration facet wrong reuse subject to calibration paraphrase reuse at least 70% and calibration middle-band share at most 20%, with the same tie-break tuple: wrong reuse, judge-call share, then negative paraphrase reuse.
- Cluster bootstrap samples `aid` clusters with replacement and preserves every included row of each selected cluster. Seed is 0.

## Analysis 1: matched held-out utility

For each method and each run × dataset × style cell, measure wrong reuse at exactly 50%, 60%, 70%, and 80% held-out test paraphrase reuse. These are explicitly oracle-utility diagnostics because the operating threshold is selected using test paraphrases.

For each single checker, sort held-out test paraphrase scores and choose the target quantile. When a tied boundary score prevents an exact empirical rate, assign a deterministic fractional acceptance weight to all rows at the boundary score so that paraphrase reuse equals the target exactly; apply the same boundary weight to held-out facet rows with that score. Thus reported wrong reuse is the tie-randomized expectation at exactly matched utility, without using facet labels to choose the threshold or tie weight.

For the cascade, first fit the NLI lower and upper boundaries on calibration data at the 20% budget. Hold those boundaries fixed, then sweep only the judge threshold on held-out test paraphrases. NLI-high rows always reuse and NLI-low rows never reuse. Choose the judge boundary and, where necessary, a fractional boundary weight using only held-out paraphrases in the NLI middle band so total test paraphrase reuse exactly matches the target. Mark a target infeasible if fixed NLI decisions put it outside the attainable range. Apply the resulting rule to held-out facet rows.

The risk-coverage AUC-like summary is the arithmetic mean of matched wrong reuse at test paraphrase reuse targets 50%, 51%, ..., 90%. If any target is infeasible, report the feasible target range and compute no 50–90% summary for that cascade cell.

Separately report every method's ordinary calibration-selected threshold (or the cascade's three parameters), held-out paraphrase reuse, and a 95% percentile cluster-bootstrap interval. Use 2,000 replicates and the source scripts' bootstrap convention for these main-table intervals. This bootstrap evaluates fixed calibration-selected parameters on resampled held-out paraphrase clusters; it does not recalibrate.

## Analysis 2: full-pipeline bootstrap

For all 12 run × dataset × style cells, compare the 20%-budget cascade with the calibration-selected best single semantic checker among NLI and judge, matching the earlier full-pipeline analysis.

Use 1,000 replicates with seed 0. In each replicate:

1. Resample calibration `aid` clusters with replacement, retaining both facet and paraphrase rows.
2. Refit NLI and judge 70%-utility thresholds on that calibration replicate, and select the checker with lower calibration facet wrong reuse; ties select NLI as in the earlier code.
3. Refit all three cascade parameters on that same calibration replicate using the unchanged percentile-grid algorithm.
4. Independently resample held-out facet `aid` clusters and compute cascade wrong reuse minus selected-single wrong reuse.

Report the point estimate from the original sample, bootstrap median difference, percentile 95% interval, valid/infeasible replicate counts, single-checker selection counts, and the fraction of valid replicates in which the cascade difference is below zero. Differences are percentage-point changes when rendered. An interval excluding zero is the only inferential decision rule; zero is included unless both interval bounds lie strictly on the same side.

## Outputs

- `results.json`: complete machine-readable results and protocol metadata.
- `RESULT.md`: plain-text Markdown tables, explicit oracle labeling, feasibility notes, and concise findings.
- `appendix_round2.tex`: a `table*` of matched-utility wrong reuse at 70% test reuse for every method and cell, plus a `table*` of all 12 full-pipeline intervals. Styles use `\K` and `\KT` macros.
