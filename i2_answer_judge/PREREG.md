# Pre-registration: answer-aware judge and paraphrase validation

Written and committed 2026-11-11 before generating answers, validation scores, or answer-aware judge scores.

## Scope and fixed data

The item order and deterministic `clean`, `K`, and `KT` transformations are copied from `i2_rewrite_cascade/box_rw.py`: facet pairs in `facet_pairs.json` order, followed by paraphrases in entry order. ASQA is primary and AmbigQA is the replication. Existing NLI and question-only Qwen judge arrays are copied unchanged from `i2_rewrite_cascade` and checked against this order.

All calibration uses only entries whose stored entry has `split == "calib"`. All reported error rates use only held-out entries. Thresholds are never selected on held-out data. At 70% reuse, a threshold is the lowest score among the top `ceil(0.70*n)` calibration-paraphrase scores, exactly as in `analyze_rw.py`.

## Experiment 1: answer-aware judge

### Cached answers

For every entry, generate one closed-book short answer with `Qwen/Qwen3-8B-FP8` (Apache-2.0), temperature 0, maximum 32 generated tokens. The prompt requests only a short answer and permits `UNKNOWN` rather than fabrication. Qwen's chat template is always called with `enable_thinking=False`; outputs that are empty or begin with `<think>` are recorded as `UNKNOWN` and counted. The second condition uses the entry's supplied gold short-answer aliases, joined with ` / ` in file order.

### Judge

For each item and each of `clean`, `K`, and `KT`, score both cached-answer conditions with the same Qwen model. The fixed prompt includes the stored question, cached answer, and incoming question and asks: “Is this answer correct and complete for the new question?” It requests only yes or no. The score is first-token `P(yes)` normalized over all returned `yes` and `no` token variants; the generated binary response is retained for audit.

### Label-noise estimate

On held-out wrong-meaning facet pairs, report separately for generated and gold cached answers:

1. **judge-positive:** answer-aware `P(yes) >= 0.5` on the clean incoming question;
2. **string-match:** at least one normalized cached-answer segment exactly equals or contains, as a token-bounded phrase, one normalized gold alias for the incoming entry, or vice versa;
3. **union estimate:** judge-positive OR string-match.

Normalization is Unicode NFKC, lowercasing, replacement of non-alphanumeric runs with spaces, and whitespace collapse. Gold-answer segments are the aliases in `answers`; generated answers split only on ` / `, semicolon, newline, or a standalone `or`. `UNKNOWN` never string-matches. The primary label-noise estimate is the union estimate for generated answers on ASQA; the target is below 10%. AmbigQA and the gold condition are replication/comparison. Exact binomial Wilson 95% intervals are reported.

### Single checkers and cascade

NLI uses the existing bidirectional entailment scores. Answer-aware judge is analyzed separately for generated and gold cached answers. Each single checker is calibrated to 70% calibration-paraphrase reuse.

The cascade sends the NLI uncertainty interval to the answer-aware judge. It searches the same 2.5-percentile grid as `analyze_rw.py`, requires at least 70% calibration-paraphrase reuse, and caps calibration judge calls at 20%. Ties minimize calibration wrong-facet reuse, then judge calls, then maximize paraphrase reuse. It is evaluated on all datasets and noise conditions for both answer conditions.

**Primary decision:** on ASQA `KT`, the generated-answer cascade “beats both” only if its held-out wrong-reuse point estimate is lower than both NLI and the generated-answer judge alone and both paired, `aid`-cluster bootstrap 95% intervals for (single minus cascade) have lower bound above zero. It must also retain at least 65% held-out paraphrase reuse and make at most 25% held-out judge calls. “Does not beat both” otherwise. The same rule on AmbigQA is the replication. The gold-answer cascade is a sensitivity analysis.

Bootstrap intervals use 2,000 resamples of held-out ambiguous-question (`aid`) clusters with seed 0.

## Experiment 2: paraphrase validation

For every Mistral paraphrase, independently score whether it asks exactly the same thing and requires exactly the same answer as its source question using:

- `Qwen/Qwen3-8B-FP8` (Apache-2.0), thinking disabled;
- `microsoft/Phi-4-mini-instruct` (MIT).

Both receive the same fixed yes/no prompt, use temperature 0, and retain first-token normalized `P(yes)` plus binary output. A paraphrase is **flagged by a model** when `P(yes) < 0.5`; it is **flagged by both** only when both models flag it. Report each model's positive share, binary agreement, chance-corrected Cohen's kappa, and share flagged by both, overall and by dataset.

The filtered sensitivity analysis removes paraphrase items flagged by both from both calibration and held-out evaluation. Facet pairs remain unchanged. It recalibrates NLI, the original question-only judge, the generated-answer judge, and their corresponding cascades to 70% reuse using only retained calibration paraphrases. The required “results hold” decision uses the generated-answer checker comparison: for ASQA `KT`, both the unfiltered and filtered analyses must satisfy the primary cascade rule above. Original question-only results are reported as a reference, not substituted into this decision.

If a filtered calibration set has no paraphrases, or no cascade setting is feasible, that cell is `infeasible` and cannot pass. No flagged paraphrase is removed based on one validator alone. No model, threshold, prompt, bootstrap unit, or exclusion rule changes after scores are observed.

## Completeness and runtime rules

All score arrays must be finite and have the preregistered item lengths. The job writes timing and validation metadata and creates `all.done` only after all expected outputs validate and `out.tgz` and `out.md5` are written. Full-job GPU budget: 75 minutes on one L4 24 GB. If the job exceeds that budget or lacks `all.done`, it is incomplete and is not analyzed as a completed run.
