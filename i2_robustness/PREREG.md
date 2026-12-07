# Preregistration: robustness package (S7, S1, S3)

Date fixed: 2026-11-10, before any score produced for this package.

## Shared data, order, metric, and uncertainty

The package uses the existing `i2_rewrite_cascade/data/{asqa,ambig}/{entries.json,facet_pairs.json,paraphrases.json}` files. It reproduces `box_rw.py` item order exactly: facet pairs in file order, followed by paraphrases in entry and paraphrase order. It copies `kw()` without alteration and reads only the raw score keys `{ds}_{v}` for `v in {clean,K,KT}` from existing archives; `_rw` keys are excluded.

A facet pair is a wrong-meaning pair and a generated paraphrase is a same-meaning pair. The primary metric is held-out wrong reuse at an operating point selected only on the calibration split to achieve at least 70% calibration paraphrase reuse; lower is better. A single score threshold is the descending calibration-paraphrase value at rank `ceil(0.70*n)`. Test paraphrase reuse is descriptive.

Intervals use 2,000 `aid`-cluster bootstrap replicates, `random.Random(0)`, and sorted replicates 50 and 1949. Paired intervals resample identical clusters and report the difference named in each test. Thresholds, models, prompts, grids, seeds, fallbacks, and decision rules below will not change after scores are observed.

## S7a: stronger plain-cache embedders

Models:

- `Qwen/Qwen3-Embedding-0.6B`, Apache-2.0, normalized final embeddings, no task instruction because both sides are questions and semantic-cache similarity is symmetric.
- `BAAI/bge-large-en-v1.5`, MIT, normalized embeddings, no query instruction as recommended for symmetric similarity.

For each model, dataset, and `clean/K/KT` condition, cosine similarity is scored on every paired stored/incoming question. Each cell gets its own calibration threshold under the shared rule and reports test wrong reuse and test paraphrase reuse.

The clean threshold for each model/dataset is also applied unchanged to Cliffs N1 and invariant-paraphrase pairs from `tedbelford/cliffs-and-slopes-semantic-cache`, restricted to English CC BY domains `academic_nlp`, `tech_docs`, and `medical`. The gap is `fresh clean wrong reuse / Cliffs N1 wrong reuse`; division by zero yields infinity when the numerator is positive and is otherwise undefined.

**Decision:** for each stronger embedder, report whether both ASQA and AmbigQA gaps are below 2.0. The overall S7a result is YES only if both embedders bring both gaps below 2.0; otherwise NO. This directly tests whether stronger embedding removes the headline gap rather than selecting the more favorable model after results.

## S7b: independent LLM judge

The second judge is `microsoft/Phi-4-mini-instruct` (3.8B, MIT), an ungated model from a different family than the existing Qwen judge and small enough for one 24 GB L4 under vLLM. It receives the exact existing prompt:

> A cache stored a correct answer to Question A. Would that same answer also be a correct and complete answer to Question B? Reply with only yes or no.\n\nQuestion A: {a}\nQuestion B: {b}

Use the model chat template, temperature 0, maximum 4 generated tokens, and first-token top-20 log probabilities. `P(yes)` is computed exactly as in `box_rw.py`: sum probability mass for stripped `yes`/`Yes` and `no`/`No`, renormalize between those sets, and fall back to the binary starts-with-yes output if neither appears. Record binary outputs for audit, but calibrate on `P(yes)`.

For each dataset and `clean/K/KT`, compare Phi judge alone, NLI alone (`cross-encoder/nli-deberta-v3-large`, existing scores), and an NLI→Phi cascade. Cascade calibration is copied unchanged from `analyze_rw.py`: NLI first; Phi only when `lo <= NLI < hi`; 20% maximum calibration judge-call budget; `lo`, `hi`, and Phi threshold searched over the fixed 41-point percentile grid; among feasible settings with at least 70% calibration paraphrase reuse minimize calibration wrong reuse, then judge calls, then maximize paraphrase reuse.

**Decision:** in each cell, compute paired 95% CIs for `(NLI wrong - cascade wrong)` and `(Phi wrong - cascade wrong)`. The cascade is lower than both single checkers only if both CI lower bounds are strictly above zero. S7b is YES only if this holds in all six dataset/condition cells; otherwise report the cells that fail. No noninferiority margin is introduced.

## S1: real misspellings

The only misspelling source is the English Wikipedia machine-readable common-misspellings list at `https://en.wikipedia.org/w/index.php?title=Wikipedia:Lists_of_common_misspellings/For_machines&action=raw`, licensed CC BY-SA 4.0 under Wikipedia's text terms. The job downloads and saves the exact raw snapshot, URL, retrieval time, SHA-256, and parsed mapping. It accepts only one-token alphabetic `misspelling->correction` rows where both sides are ASCII letters, lowercases them, discards ambiguous/multiword corrections, and keeps all distinct listed misspellings per correction in source order. Thus every inserted spelling is verbatim from the licensed list; no synthetic edit is allowed.

New condition `KR` applies `kw()` first. For each item, seed `random.Random(int(md5(key).hexdigest(),16))`, collect tokens whose lowercase form exactly matches a listed correction and has at least one misspelling different from it, choose one eligible token uniformly, then choose one of its listed misspellings uniformly and preserve initial capitalization. If no token is eligible, leave the `kw()` output unchanged. Apply at most one replacement per pair. Save the changed mask and report the share of all, calibration-paraphrase, held-out-paraphrase, calibration-facet, and held-out-facet pairs receiving a listed misspelling.

Score KR with DeBERTa NLI, existing Qwen3-8B-FP8 judge, and Phi. Report each single checker and both 20%-budget NLI→judge cascades, each calibrated from KR calibration data under the shared single/cascade rules.

**Decision:** for each dataset, compare KR NLI wrong reuse to that dataset's existing NLI-only wrong reuse range across `K` and `KT`: `below` if KR is lower than both, `above` if higher than both, otherwise `inside` (endpoints included). Also report paired CIs for KR minus K and KR minus KT using the same held-out facet pairs. This categorical rule uses point estimates; intervals show uncertainty.

## S3: GroundedCache with NLI support

Run ASQA only. Reuse the existing BM25 top-5 ASQA evidence retrieval if a complete compatible retrieval cache is present; otherwise deterministically rebuild it from `din0s/asqa` train parquet `knowledge.content` with `rank_bm25.BM25Okapi`, lowercase `\\w+` tokens, deduplication by SHA-1 normalized passage text, and stable first-occurrence corpus order. Retrieval is memoized for every stored and incoming query across `clean/K/KT` and saved with corpus/file provenance.

The GroundedCache-style gates are: G1 MiniLM paired-query cosine from existing `i2_baselines/scores_cosine.npz`; G2 Jaccard overlap of stored and incoming top-5 passage IDs; G3 fixed corpus version equality (always true); G4 NLI support of a cached answer by fresh evidence. G4 uses `cross-encoder/nli-deberta-v3-large` on GPU. Premise: top-5 incoming passages joined in rank order and tokenizer-truncated to 512 tokens. For each cached answer, hypothesis: `The answer to "{incoming question}" is {answer}.` G4 is the maximum entailment probability over cached answers. Empty answer lists receive 0. Score each unique `(incoming query, cached answer set)` once and reuse it where identical.

Jointly calibrate G1, G2, and G4 thresholds on each condition's calibration data. Candidate thresholds are unique values on the fixed 41-point percentile grid for each score. Among combinations reaching at least 70% calibration paraphrase reuse, minimize calibration wrong reuse, then maximize paraphrase reuse, then prefer larger `(G1,G2,G4)` lexicographically. If no combination is feasible, report infeasible without relaxing a gate.

Comparator: the existing raw-query 20%-budget NLI→Qwen cascade, reconstructed from existing scores with the unchanged cascade calibration. **Decision:** GroundedCache-NLI beats the cascade in a cell only if the paired CI for `(GroundedCache wrong - cascade wrong)` has upper bound below zero. S3 is YES only if GroundedCache-NLI beats the cascade in all ASQA `clean/K/KT` cells; infeasible counts as NO.

## Outputs and stopping rules

GPU stages write separate compressed NPZ archives and JSON provenance/timing files; an analysis stage run only after outputs return writes `results.json` and `RESULT.md`. Any missing model, source, expected key, item-order check, non-finite score, or length mismatch is a hard failure. There are no substitutions, threshold changes, manual labels, HF tokens, or gated models. Tiny CPU smoke tests may use `hf-internal-testing/tiny-random-*` models and at most about 20 items, and their files must be clearly marked test-only and excluded from paper analysis.
