# FacetCache retry v2: pre-registration (one retry only)

**Written and committed before any v2 generation. 2026-11-06.**

This is the **only** retry. Whatever the outcome, it is reported as is, and there will be no v3 of this mechanism.

## What failed in v1, and what changes

| v1 problem | v2 change |
|---|---|
| The generator wrote paraphrases and called them siblings | **Stricter prompt.** Each sibling must change exactly one answer-critical detail, named in a `changed` field, and rewordings are forbidden |
| Fake siblings blocked true paraphrases | **Write-time filter.** For each sibling, the same model is asked whether the stored answer would also answer it. Siblings judged "yes" are dropped. This costs LLM calls at **write time only**; read time stays LLM-free |
| v1 was evaluated on the questions we then learned from | **Fresh questions.** v2 uses a different 300 ASQA dev questions (positions 300–599 in the same seed-0 shuffle), with new paraphrases, so the retry is not tuned on v1's test set |
| The rule did not say what to do if the 70% target is unreachable | **Explicit.** If FacetCache-v2 cannot reach 70% paraphrase acceptance on the calibration split, the verdict is **NO-GO** |

Everything else is unchanged from v1 (`../PILOT_DESIGN.md`):
- models: Mistral-7B-AWQ paraphraser, `Qwen/Qwen3-8B-FP8` generator, filter and judge, thinking off;
- embedders: MiniLM primary, bge-small secondary;
- 100 calibration / 200 test questions, split by ambiguous question;
- the read-time rule;
- metrics;
- a bootstrap over ambiguous questions with 2,000 resamples.

## Decision rule (primary: MiniLM, 70% paraphrase-acceptance target, test split)

| Verdict | Condition |
|---|---|
| **NO-GO** | FacetCache-v2 cannot reach 70% acceptance on calibration, **or** its relative unsafe-hit reduction vs cosine is < 20% |
| **GO** | Relative reduction ≥ 40% with a CI lower bound > 0, **and** sibling recall ≥ 50% |
| **UNCLEAR** | Anything else |

Reported as secondary (not part of the decision):
- bge-small;
- an ablation using strict siblings **without** the filter;
- the per-query LLM judge (unsafe rate and calls);
- the write-time cost: 1 generation call plus one filter call per sibling, per stored entry.

## Budget

About 20–30 min on the L4, **under $2** The box is stopped at the end.
