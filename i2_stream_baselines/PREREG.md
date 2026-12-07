# Preregistration: repeated-request stream baselines

Date fixed: 2026-11-10, before constructing streams, tuning policies, or calculating stream outcomes.

## Question and fixed inputs

This CPU-only experiment asks whether vCache and Krites become usable, and whether either approaches the raw-query 20% cascade, when incoming keys repeat as their designs require. It uses only the existing ASQA and AmbigQA items and the existing score arrays in `i2_rewrite_cascade` and `i2_baselines`. For each dataset and style in `{clean, K, KT}`, item order is exactly facet pairs followed by paraphrases as constructed by `box_rw.py`; `_rw` scores are excluded. A facet request is wrong meaning and a paraphrase request is same meaning. Each request retains its designated stored entry, so all policies face the same candidate answer.

The compared policies are the cascade, vCache with MiniLM or BGE-small cosine, and Krites with MiniLM or BGE-small cosine. The vCache implementation is reused conceptually and numerically from our independent `i2_baselines/run_baselines.py` implementation. No official vCache source is copied or imported because its licence is CC BY-NC-ND.

## Stream construction

Calibration and test streams are built separately and are never mixed. A stream contains only items whose stored entry belongs to that split. Every eligible incoming item appears once. We then sample another `19 * number_of_items` requests with replacement, giving exactly 20 requests per unique item on average and ensuring first-occurrence coverage.

Popularity follows a Zipf distribution with fixed exponent `alpha = 1.0`: rank `r` has weight `1/r`. For each of seeds 0--4, a seeded permutation assigns item identities to ranks independently of file order and label, multinomial sampling determines the 19x extra occurrences, and a second seeded shuffle determines arrival order. The same realized stream is shared by every policy in that dataset/split/seed. A first occurrence is the first request for an exact incoming item in that stream. This is the first-user-safety subset even if vCache has already learned from other incoming items attached to the same stored entry.

## Policy behavior

- **Cascade:** NLI decides outside an unsure band; the stored judge score is consulted only inside it. Candidate thresholds are the 41 percentiles from 0 through 100 used by `analyze_rw.py`. Mean calibration-stream judge use must be at most 20%. The decision for repeated copies of an item is unchanged, but request popularity affects calibration and request-level metrics.
- **vCache:** Feedback is maintained per stored entry. Fewer than six explored observations forces exploration. Thereafter the independent implementation fits the published two-parameter unregularized logistic model, rejects unusable/non-positive fits, applies the same delta-method threshold variance, 50-epsilon confidence calculation, perfect-separation variance table, rounded cosine, and randomized exploration rule as `i2_baselines/run_baselines.py`. Exploration reveals the existing same/wrong label and does not serve the cached answer; exploitation serves it. The fixed delta grid is `{0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50}`. Policy randomness is derived from the five stream seeds.
- **Krites:** A request whose cosine clears the static threshold is served immediately. Otherwise the request misses and its stored judge score is checked asynchronously. Judge approval promotes that exact incoming key, so only later copies can hit. Candidate cosine and judge thresholds are the same fixed 41-percentile grids, with an added threshold above the observed maximum to permit an empty static or promotion arm. No request benefits from its own verifier result.

## Calibration and feasibility

All settings are selected on the five calibration streams and then frozen for all five test streams. The operating target is mean all-request paraphrase reuse of at least 70%.

Among feasible settings, choose minimum mean all-request wrong reuse. Ties choose lower expensive-check rate (cascade judge calls, vCache explorations, or Krites background judge calls), then higher paraphrase reuse, then the lexicographically more conservative thresholds; vCache's final tie is smaller delta. If no setting reaches 70%, choose the setting with maximum paraphrase reuse, then minimum wrong reuse and cost, report its achieved reuse, and mark the cell infeasible. Test results never change a grid, threshold, stream parameter, or implementation.

vCache is considered feasible separately in each dataset/style/embedder cell if its selected calibration setting reaches 70%. The summary will state how many cells are feasible; it will not turn partial feasibility into a blanket success.

## Metrics and uncertainty

For every policy, dataset, and style, report on test streams:

1. all-request wrong reuse and paraphrase reuse;
2. first-occurrence wrong reuse and paraphrase reuse;
3. achieved calibration reuse and policy-specific call/exploration rates.

Point estimates average the five seed-specific rates, giving each stream equal weight. Confidence intervals use 2,000 paired cluster bootstrap replicates over test `aid`, `random.Random(0)`, and sorted replicates 50 and 1949, matching `analyze_rw.py`. Each replicate samples the same `aid` clusters for every policy and every seed, computes each seed's request-level rate over requests in those clusters, then averages seeds. First-occurrence intervals apply the same procedure to first occurrences only.

The primary comparison is all-request wrong reuse. For each baseline cell, bootstrap `baseline minus cascade` on the paired streams. The cascade is better only if this 95% interval excludes zero above zero; the baseline is better only if it excludes zero below zero; otherwise the result is inconclusive. First-occurrence paired intervals are reported as a safety check but do not replace the primary rule.

## Execution constraints

The run uses at most five CPU threads. It loads only precomputed cosine, NLI, and judge scores; it invokes no GPU, model endpoint, gated model, cloud resource, or token-authenticated service. Raw numerical outputs and the complete analysis script are retained with the report.