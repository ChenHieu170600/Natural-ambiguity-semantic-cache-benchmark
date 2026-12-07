# Preregistration: published semantic-cache safety baselines

Date fixed: 2026-11-09, before computing any new score.

## Question and fixed data

We will compare published baseline policies with the raw-query cascade already measured in `i2_rewrite_cascade/results.json` on exactly the existing ASQA and AmbigQA pair order and split. We will use only score keys `{ds}_{style}` for `style in {clean,K,KT}` and ignore `_rw`. `box_rw.py` defines item construction and its `kw`, `typo`, and `NOISE` transformations; this experiment will copy those functions without alteration. A facet pair is a wrong-meaning pair and a generated paraphrase is a true-paraphrase pair.

The primary outcome is test wrong reuse: among test facet pairs, the proportion for which a policy serves the paired stored answer. The operating constraint is calibration paraphrase reuse of at least 0.70. Secondary outcomes are test paraphrase reuse, policy/check CPU time, embedding calls, NLI calls, BM25 retrievals, background judge calls, and, for vCache, exploration rate.

## Shared calibration and uncertainty

For deterministic scores, candidate thresholds are the distinct calibration values (or an explicitly documented quantile grid where a joint Cartesian search would otherwise be excessive). Among settings with calibration paraphrase reuse >=0.70, choose the setting with minimum calibration wrong reuse; ties use lower check cost, then higher paraphrase reuse, then the lexicographically more conservative thresholds. If no setting reaches 0.70, report infeasible and the maximum attainable reuse without relaxing a gate after seeing test results.

For stochastic vCache, evaluate the fixed delta grid `{0.001,0.002,0.005,0.01,0.02,0.03,0.05,0.10,0.15,0.20,0.30,0.50}` on calibration streams with seeds 0--4. Select by mean calibration wrong reuse, then mean check cost, then higher mean paraphrase reuse, then smaller delta, among settings whose mean calibration paraphrase reuse is >=0.70. Apply the selected delta unchanged to test streams with seeds 0--4. If none is feasible, report infeasible and the least-conservative grid endpoint rather than extending the grid.

Confidence intervals use the existing `analyze_rw.py` procedure exactly: 2,000 cluster bootstrap samples over `aid`, `random.Random(0)`, and sorted replicates 50 and 1949. Stochastic-policy point estimates first average the five seed-specific pair decisions; each bootstrap replicate resamples `aid` clusters and averages across those same seeds. A paired comparison bootstraps `baseline wrong reuse - cascade wrong reuse` on identical clusters. The cascade is better only if this paired 95% interval excludes zero above zero. Otherwise the result is a tie/inconclusive, or the baseline is better if the interval excludes zero below zero.

## Embeddings and static cosine policy

Compute normalized CPU embeddings with `sentence-transformers/all-MiniLM-L6-v2` and `BAAI/bge-small-en-v1.5`, using at most six Torch threads. The official vCache package defaults to proprietary `text-embedding-3-small`; this is not CPU-runnable and requires an API credential, so it is excluded by rule. The paper also evaluates `Alibaba-NLP/gte-large-en-v1.5` and `intfloat/e5-large-v2`; GTE-large-en-v1.5 will be attempted only if it is ungated and practical on this CPU. Any failed or impractical attempt is logged and not replaced after results are inspected.

Static cosine uses paired stored/incoming similarity and a calibration threshold under the shared rule. Report it because it is the on-path policy that Krites augments.

## vCache

Prior check: [the paper](https://arxiv.org/abs/2502.03771) specifies an online, per-cached-entry logistic correctness model and randomized exploration under a user error bound. [The official repository](https://github.com/vcache-project/vCache) at inspected revision `50694eebf0c870231030f73707cb6543d47f0411` uses CC BY-NC-ND 3.0, which is non-permissive and prohibits adaptations. We therefore will not copy or import its implementation. We will independently implement the published equations and document all numerical choices.

Each dataset/style/embedding run is an ordered stream. All paired stored questions are installed first. Incoming facet and paraphrase records are shuffled with each fixed seed. Each incoming record is evaluated only against its designated stored entry so the experiment stays on the same fresh pairs as the cascade rather than changing the candidate through a global nearest-neighbor retrieval. The entry keeps its own observed `(rounded cosine, correctness)` feedback. Fewer than six observations forces exploration, matching the paper/repository cold-start rule. Thereafter fit an unregularized two-parameter logistic model; reject failed fits and non-positive slopes; use the delta method for threshold variance, a normal upper confidence bound over 50 epsilon values from `1e-6` to `1-1e-6`, and randomized exploitation from the resulting exploration probability. Perfect separation uses the published implementation's documented fixed variance lookup by sample count, capped at its largest tabulated count. Only explored requests reveal the ground-truth label, an optimistic feedback oracle for vCache. Explored incorrect requests do not change the designated candidate in this pair-controlled evaluation; this is a deliberate adaptation required to preserve the cascade's fixed candidate pairs and will be called out as limiting direct equivalence to the repository's global mutable cache.

## Krites-style simulation

Follow [Krites](https://arxiv.org/abs/2602.13165): the current request is served only when cosine clears the calibrated static threshold. A static miss enters a grey zone extending down to cosine 0.0, and the existing Qwen3-8B `P(yes)` score supplies the asynchronous verifier decision. A calibration threshold for verifier approval is chosen by the shared rule for promotions. An approved promotion can affect only a later request with the same incoming cache key; it never converts the triggering request into a hit. The present benchmark contains fresh, non-repeated incoming keys, so the preregistered prediction is that Krites has identical current-request wrong reuse and paraphrase reuse to static cosine while incurring background judge calls. We will report this rather than crediting synchronous judge decisions to an asynchronous policy.

## GroundedCache-style check

Follow the four gates in [GroundedCache](https://arxiv.org/abs/2605.27494): (G1) paired query cosine, (G2) Jaccard overlap of fresh top-k evidence chunk identities, (G3) version equality, and (G4) support of the cached answer by fresh evidence. ASQA evidence comes only from the public ASQA parquet `knowledge/wikipages` fields. AmbigQA is omitted unless a clearly licensed evidence corpus is already present; no corpus will be selected after seeing outcomes.

Use BM25Okapi over normalized ASQA knowledge passages, retrieving top 5 for both stored and incoming questions. Passage identity is normalized text hash; all corpus versions are fixed, so G3 always passes. G4 uses `cross-encoder/nli-deberta-v3-large` on CPU. Its premise is the concatenated top-5 incoming evidence truncated by the tokenizer; its hypothesis is `The answer to "<incoming question>" is <cached answer>.` For multiple cached answers, use the maximum entailment probability. Jointly calibrate G1 cosine, G2 evidence Jaccard, and G4 entailment using calibration data under the shared rule. GroundedCache uses MiniLM because that is the retriever reported by the paper. Report retrieval and NLI costs separately. This is a faithful policy-level adaptation, not a reproduction of the paper's HotpotQA system.

## Comparators and reporting

Copy raw cascade (`budget=0.2`), NLI-only, and judge-only results and decisions from the existing scores and calibration code. Report each baseline, dataset, and style side by side, with wrong reuse and bootstrap CI, paraphrase reuse, and cost. Preserve infeasible/missing cells. Test data will not influence thresholds, implementation changes, or model substitutions.