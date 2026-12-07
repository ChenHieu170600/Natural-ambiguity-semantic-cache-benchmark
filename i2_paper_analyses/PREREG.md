# Pre-registration: reviewer-requested CPU analyses

Written before running any analysis in this directory. All source score files are read-only. No model inference is permitted except CPU sentence embeddings required to construct the multi-entry cache retrieval experiment.

## Inputs and invariants

- Fresh run 2: `../i2_rewrite_cascade/`. Use `data/{asqa,ambig}/{entries,facet_pairs,paraphrases}.json`, raw score keys `{dataset}_{clean,K,KT}` in `scores_nli.npz` and `scores_judge.npz`, and ignore all `_rw` keys.
- Fresh run 1: `../i2_cascade_fresh/`, with the same item construction and raw score-key convention.
- Run-2 cosine scores: MiniLM and bge-small from `../i2_baselines/scores_cosine.npz`; bge-large and Qwen3-Embedding-0.6B from `../i2_robustness/scores_embed.npz`.
- The item order, calibration/test split, 70% target, 20% cascade budget, 41-point percentile grid, cascade objective/tie-break, and 2,000-replicate seed-0 cluster bootstrap are copied from `../i2_rewrite_cascade/analyze_rw.py`.
- All reported rates use raw, unrounded decisions. Display rounding occurs only after estimation.

## A1: clean-fixed versus style-retuned thresholds

For run 2 and each dataset, compare K and KT test performance for six single checkers (MiniLM cosine, bge-small cosine, bge-large cosine, Qwen embedding cosine, NLI, Qwen judge) and the 20% NLI-to-Qwen cascade.

- **Clean-fixed:** calibrate each single threshold, or all three cascade thresholds, on clean calibration pairs and apply it unchanged to the K or KT score array.
- **Style-retuned:** calibrate on the corresponding K or KT calibration pairs and apply to that style's test pairs, matching the paper.
- Single thresholds are the descending calibration-paraphrase score at `ceil(0.70*n)-1`.
- Report test wrong reuse and test paraphrase reuse with separate 95% cluster-bootstrap intervals. Clusters are ambiguous-question IDs (`aid`). Each replicate samples test `aid`s with replacement and includes all relevant facet or paraphrase observations from each sampled cluster. The same seed-0 sequence is used for paired methods.
- Report thresholds and, for cascades, actual test judge-call share.

## A2: paired uncertainty against a calibration-selected single checker

For each fresh run, dataset, and clean/K/KT style, compare the raw 20%-budget cascade with the better of NLI and Qwen judge. The single checker is selected only by calibration wrong reuse after each checker has independently been thresholded to 70% calibration paraphrase reuse. Ties resolve in fixed order NLI, then judge. Report `cascade wrong reuse - selected-single wrong reuse` and its paired 95% test-cluster bootstrap interval. Negative values favor the cascade. The test set never selects the comparator.

For the primary ASQA-KT cell in each run, also run a full-pipeline cluster bootstrap. In each of 2,000 seed-0 replicates, independently sample calibration `aid` clusters and test `aid` clusters with replacement; re-fit both single thresholds, re-select the better single checker on that bootstrap calibration sample, re-fit the cascade on that same bootstrap calibration sample, and evaluate their paired difference on the bootstrap test sample. Infeasible cascade replicates, if any, are counted and excluded from the percentile interval rather than assigned an invented result.

## A3: operating-point audit for the paper's main table

Report actual test paraphrase reuse and actual test LLM-judge-call share for every applicable run-2 method/dataset/style cell in Table 1 of `../paper_cache/main.tex`, using committed result files or deterministic reconstruction from committed score arrays. A single LLM judge has call share 1; methods without an LLM judge have share 0; a cascade's share is its test uncertain-band fraction. Cells shown as `--` or `n/a` remain not applicable. Include clean, K, KT, and KR where the table contains a result, including Qwen- and Phi-based cascades.

## A4: multi-entry cache simulation

Use run-2 test data only. For each dataset, build one global cache containing every clean test entry; entries from other ambiguous-question groups are distractors. Requests are each unique test facet entry and every test paraphrase, under K and KT transformations copied exactly from `../i2_baselines/run_baselines.py`. A facet entry is counted once even if it occurs in several ordered `facet_pairs` rows.

Compute normalized CPU embeddings for all cached entries and requests with `sentence-transformers/all-MiniLM-L6-v2` and `BAAI/bge-large-en-v1.5`, using at most six CPU threads. For each request and model, rank all cache entries by cosine similarity. Evaluate top-1 and top-5 candidate sets in two cache states:

1. **Exact present:** all test entries are eligible.
2. **Exact absent:** remove the facet request's own `eid`; paraphrase requests retain their source entry because otherwise there is no correct cache hit.

Report retrieval composition for facet requests: top-1 own entry, wrong-meaning sibling (same `aid`, different `eid`), and distractor (different `aid`) shares. In the exact-absent state, own-entry share is structurally zero.

Serving policies use run-2 style-retuned thresholds:

- **Cosine policy:** inspect candidates in rank order and reuse the first candidate whose retrieval cosine reaches that retrieval model's existing calibrated threshold; otherwise make a fresh call.
- **NLI, Qwen judge, and cascade policies:** inspect candidates in rank order but score only candidate/request pairs already present in the committed arrays. For facets this means an ordered `facet_pairs` pair; for paraphrases it means the matching source `eid`. Uncovered candidates are skipped, not assumed safe or unsafe. If no covered candidate passes, make a fresh call. No new NLI or judge inference is run.

A reused candidate is correct only when its `eid` equals the facet request's own `eid` or the paraphrase's source `eid`; every other reused candidate is counted as a wrong answer. For each dataset, style, retrieval model, top-k, cache state, and policy, report conditional wrong-answer and fresh-call rates for facet and paraphrase requests, score coverage, and expected wrong answers and fresh calls per 1,000 requests at facet/near-miss prevalence 5%, 20%, and 50%: `1000*(p*facet_rate + (1-p)*paraphrase_rate)`.

## Interpretation constraints

- Fixed-clean thresholds may lower errors by rejecting far more paraphrases; safety and utility are always reported together.
- The full-pipeline interval is the threshold-selection-uncertainty result; the fixed-fit paired interval conditions on the observed calibration fit.
- The cache simulation is a retrieval-and-routing simulation, not an end-to-end answer-generation experiment. Its NLI/judge/cascade estimates conservatively turn unscored retrievals into fresh calls and therefore quantify safety and call load only for the existing-score coverage rule.
- No hypothesis or procedure above changes after results are inspected.
