# Preregistration: E1 repeated-query stream (claim C5)

Date fixed: 2026-11-11, before any E1 code was written or run. Source: `paper_cache/PAPER_PLAN.md`, section E1.
CPU only. No new model scores are computed; every score is read from existing files.

## Claim under test (C5)

With repeated queries (the setting vCache and Krites were built for), the cascade still has the lowest wrong reuse at
matched paraphrase reuse.

## Data (read-only)

- Items, splits and `aid` clusters: `cleanroom_v1/i2_rewrite_cascade/data/{asqa,ambig}/` loaded with
  `i2_baselines/run_baselines.py::load_dataset` (same item order as all score arrays). An item is one distinct incoming
  query paired with its designated stored entry: a wrong-meaning facet pair (`facet_pairs.json`) or a true paraphrase
  (`paraphrases.json`). ASQA: 13,650 items (4,767 calibration, 8,883 test). AmbigQA: 9,209 items (2,773 / 6,436).
- Noise conditions `clean`, `K`, `KT`; raw (not rewritten) score keys `{ds}_{style}` only.
- Scores: NLI `i2_rewrite_cascade/scores_nli.npz`, judge `i2_rewrite_cascade/scores_judge.npz` (continuous P(yes)),
  cosine `i2_baselines/scores_cosine.npz` (MiniLM `minilm`, BGE-small `bge_small`).
- Stored answers for a stream = all entries of that split; every incoming request is checked only against its
  designated stored entry (pair-controlled, as in `i2_baselines`).

## Stream construction

Separately for each dataset, each split (calibration, test) and each seed s in {0,1,2,3,4}:
- N = number of distinct items in that split. Stream length L = 10 N.
- `rng = numpy.random.default_rng([s, split_id, dataset_id])` (split_id 0 = calibration, 1 = test; dataset_id 0 = asqa,
  1 = ambig). Ranks: `rng.permutation(N)` assigns rank r = 1..N to the items. Zipf(1.0) weights p_r ∝ 1/r.
- Every item occurs once; the remaining 9 N occurrences are drawn i.i.d. from the Zipf(1.0) distribution
  (`rng.multinomial(9N, p)`). The multiset is then shuffled with `rng.permutation`, giving the request order.
- The same stream (counts and order) is used for every noise condition and method, so comparisons are paired.

## Metrics

- **Wrong reuse** (primary): over the test streams of all 5 seeds pooled, served occurrences of test wrong-meaning
  (facet) items divided by all occurrences of those items. Served = answered from the cache.
- **Paraphrase reuse**: same ratio over test paraphrase items.
- **Judge calls per query**: judge invocations divided by test stream length (pooled). Cascade: one call per request
  in the NLI uncertain zone (no memoisation; a memoised count, judge calls on distinct keys, is reported as
  secondary). Krites: background judge calls (one per distinct key that misses the static threshold, see below).
  vCache: 0 judge calls; its exploration rate (requests sent to the backend) is reported.
- **Uncertainty**: the bootstrap from `analyze_rw.py`/`run_baselines.py::boots` exactly: 2,000 resamples of `aid`
  clusters over test facet items, `random.Random(0)`, interval = sorted replicates 50 and 1949. A replicate's wrong
  reuse is (sum of served facet occurrences over resampled items, 5 seeds pooled) / (sum of their occurrences).
  A paired comparison bootstraps `W_baseline - W_cascade` on identical resamples.

## Calibration (shared rule, applied to the calibration streams)

Every method is calibrated on the calibration-split streams, 5 seeds pooled, with occurrence weights, using the rule
already used in `analyze_rw.py`/`run_baselines.py`: among settings with calibration paraphrase reuse >= 0.70, take the
minimum calibration wrong reuse; ties go to lower check cost, then higher paraphrase reuse, then the more conservative
thresholds. A method with no setting reaching 0.70 is **infeasible**: it is reported with its numbers but excluded from
the "lowest" comparisons. The 0.70 target and all grids are fixed here and will not be changed after results are seen.

- **Cosine (MiniLM, bge-small), NLI, judge** (static single threshold): the `single_threshold` rule on occurrence-
  weighted calibration paraphrase scores (ceil(0.70 n)-th highest of the expanded occurrence list).
- **Cascade** (two-way NLI, judge only in the NLI uncertain zone `lo <= n < hi`, reuse if `n >= hi` or
  (uncertain and `j >= tj`)): the `calibrate` grid search of `analyze_rw.py` unchanged (41-point percentile grids
  `np.linspace(0,100,41)` on NLI and judge, here percentiles of the occurrence-expanded calibration scores), judge
  budget 20% of calibration requests, occurrence-weighted reuse. Secondary (not in the rule): the cascade with its
  earlier pair-level parameters (`run_baselines.calibrate_cascade`), applied to the stream.
- **vCache** (MiniLM and bge-small cosine, one variant each), δ = 0.05 fixed by the plan; no other δ is searched.
  Feasible iff its pooled calibration-stream paraphrase reuse >= 0.70. Implementation: the independent implementation
  `run_baselines.py::vcache_tau` (per-stored-entry logistic model, 6-observation cold start, delta-method variance,
  published variance lookup for perfect separation, 50-point epsilon UCB, exploit iff `rng.random() > tau`,
  `rng = random.Random(seed)`), with one change required by the plan: **gold-correctness feedback after every request**.
  An explored request adds its (rounded cosine, correctness) observation as before; a served request also adds its
  gold correctness (paraphrase = 1, facet = 0). Observations are stored as weighted unique (score, label) rows; the
  logistic fit, Hessian and sample count are mathematically identical to the expanded list (checked numerically
  against `vcache_tau` before the run). Each stream starts with empty observations.
- **Krites** (MiniLM and bge-small): a request is served if cosine >= static threshold, or if its key was promoted
  earlier. A key is (designated stored entry, incoming text). On a static miss with cosine >= 0.0 (grey zone down to
  0.0, as in `i2_baselines`) for a key not yet judged, one background judge call is made; if judge P(yes) >= verifier
  threshold, the key is promoted immediately after that request. Promotion never serves the triggering request; it
  serves only later requests with the identical key. A rejected key is not judged again. Calibration: joint grid of
  41-point percentile grids (occurrence-expanded calibration cosine x calibration judge), shared rule, ties by lower
  background judge calls per request, then higher paraphrase reuse, then higher thresholds.

## Decision rule (from PAPER_PLAN.md, applied exactly)

Cells: 2 datasets x 3 noise conditions (clean, K, KT) = 6. Methods compared: cosine x2, vCache x2, Krites x2, NLI,
judge, cascade (primary, stream-calibrated, 20% budget).

- **A**: in >= 5 of 6 cells the cascade's test wrong reuse is <= that of every other feasible method.
- **B**: in each KT cell (asqa-KT, ambig-KT), let *best* be the feasible vCache/Krites variant with the lowest test
  wrong reuse; the paired 95% bootstrap interval of `W_best - W_cascade` lies entirely above 0.
- **C5 holds iff A and B both hold.** If the cascade itself is infeasible in a cell, the cascade does not win that cell.
  Otherwise the paper reports the stream result as the fair comparison and states where vCache/Krites win.
  No re-analysis, alternative weighting or threshold change is used to rescue a failed rule.

## Outputs

`run_stream.py` (code), `results.json` (every number), `RESULT.md` (table: dataset x noise x method -> wrong reuse
[95% CI], paraphrase reuse, judge calls per query; verdict). Any deviation from this file is listed in RESULT.md.
