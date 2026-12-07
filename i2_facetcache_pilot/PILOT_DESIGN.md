# FacetCache pilot design: does write-time disambiguation stop wrong-facet cache hits?

**Status: Approved 2026-11-06 and FROZEN as the pre-registration. Frozen before any generation.**

## 1. Question

When a semantic cache stores an answer, an LLM can write down, once, the **sibling interpretations** that this answer does *not* cover. At read time, the cache checks incoming questions against those siblings.

Does that reject wrong-facet questions much more often than a plain cosine cache, while still accepting true paraphrases at the same rate?

This pilot tests only the matching mechanism. It does not cover fact storage, partial repair, streams or homogenization.

## 2. Data

| Item | Source | Size |
|---|---|---|
| Ambiguous questions | ASQA dev (Apache-2.0), 300 sampled with seed 0 | 300 |
| Split | 100 for calibration, 200 for test; the split is by ambiguous question | — |
| Stored cache entries | Every disambiguated facet question qᵢ, stored with its gold answer | about 1,000 |
| Wrong-facet queries (correct decision: MISS) | Each other facet qⱼ of the same ambiguous question, where the gold answers do not overlap | about 1,300 ordered pairs |
| Paraphrase queries (correct decision: HIT) | 2 paraphrases of each qᵢ, written by a **different** model from the sibling generator | about 2,000 |

## 3. Models

| Role | Model | Why |
|---|---|---|
| Sibling generator, used at write time | Qwen3-8B, thinking off | Open, Apache-2.0, fits the L4 |
| Paraphraser | Mistral-7B-Instruct-v0.2 (AWQ copy already used on this box) | Different family from the generator, so paraphrases do not share its style |
| Pairwise LLM-judge baseline | Qwen3-8B | A strong baseline that judges every incoming pair |
| Embedders | all-MiniLM-L6-v2 (primary), bge-small-en-v1.5 (secondary) | Same as in the go/no-go test |

**No leakage.** The sibling generator sees only the stored question qᵢ. It never sees the ambiguous question or any other ASQA facet.

Prompt, in outline: given qᵢ, list up to 5 closely related questions that a user might ask with almost the same words but that need a different answer, plus one line stating exactly what qᵢ asks.

## 4. Cache decision rules

For an incoming query x, stored key qᵢ, and generated siblings s₁…sₖ:

| Method | Serve the cached answer if… | Cost at read time |
|---|---|---|
| Cosine (GPTCache-style) | cos(x, qᵢ) ≥ t | 1 embedding |
| **FacetCache (ours)** | cos(x, qᵢ) ≥ t **and** cos(x, qᵢ) > maxₖ cos(x, sₖ) | 1 embedding plus k dot products; **no LLM call** |
| FacetCache + positives (ablation) | Same, but the "what qᵢ asks" line is added as an extra positive key | Same |
| Positives only (doc2query-style ablation) | Generated paraphrase keys, with no siblings | Same |
| LLM judge | cos ≥ t and the judge says "same answer needed" | 1 LLM call per candidate hit |

The threshold t is set on the calibration split so that each method accepts **70% of paraphrases**, matching the go/no-go test. The 50% and 90% levels are reported too.

## 5. Metrics

1. **Unsafe-hit rate:** the share of wrong-facet pairs that are served. This is primary.
2. **Paraphrase acceptance:** the share of paraphrases served. It is fixed by calibration, then reported on the test split.
3. **Sibling recall:** the share of gold sibling facets qⱼ for which some generated sibling is closer to qⱼ than qᵢ is. This is a direct check that the generator anticipates real facets.
4. **Cost:**
   - LLM calls per stored entry and per query;
   - GPU seconds;
   - read-time latency, measured on CPU.

## 6. Decision rule (fixed before generation)

The primary comparison is FacetCache vs cosine, using MiniLM, at 70% paraphrase acceptance, on the test split. Confidence intervals come from a bootstrap over ambiguous questions with 2,000 resamples.

| Verdict | Condition |
|---|---|
| **GO** | Relative unsafe-hit reduction ≥ 40% with a CI lower bound > 0, **and** sibling recall ≥ 50% |
| **NO-GO** | Relative reduction < 20% |
| **UNCLEAR** | Anything between. It is reported as is and not rescued |

The following are reported as **secondary results**, not as part of the decision:
- the LLM judge's unsafe-hit rate and cost;
- bge-small;
- the two ablations.

## 7. Cost and running (rough; replaced by measured numbers)

| Item | Estimate |
|---|---|
| GPU | 1× NVIDIA L4 |
| Runtime | About 1–2 h, including model downloads and vLLM start. Generation itself is well under 1 h |
| Cost | **About $2–5** of GPU time |
| After the run | Results are copied back, then the **box is stopped** |

Safety:
- No ports are opened and nothing is published.

## 8. Known limitations

- The paraphrases are LLM-written. Using a different model family from the generator reduces bias but does not remove it.
- 300 questions from one dataset.
- The test covers only embedding-based matching; a cross-encoder variant could come later.
- Gold answers decide whether a facet pair is "wrong". No answers are generated.
