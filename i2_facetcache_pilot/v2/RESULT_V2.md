# FacetCache v2 (the one pre-registered retry): **UNCLEAR, a modest real effect far below the LLM judge**

**Run:** 2026-11-06. Rule: `PREREG_V2.md` (commit 99ba2c8, written before generation). Fresh ASQA questions with no overlap with v1.

| | |
|---|---|
| Box time | About 20 min on the L4 (generation 08:40–08:49 UTC), plus one restart to re-fetch the outputs |
| Cost | Under $1 |
| Box state | Stopped |

This was the only retry. Under the pre-registration there is no v3.

## Write-time filter

- Qwen3-8B generated 4,905 siblings for 988 stored questions.
- The filter judged **42%** of them answerable by the stored answer, i.e. not real siblings, and dropped them.
- This confirms the v1 failure: about 2.9 siblings remain per entry, and 165 entries are left with none.

## Main numbers (test split, 195 ambiguous questions, 1,464 facet pairs, 1,260 paraphrases)

| Embedder | Target | Cosine: unsafe / paraphrases served | **FacetCache-v2**: unsafe / paraphrases served | Unfiltered siblings | LLM judge: unsafe / paraphrases served |
|---|---|---|---|---|---|
| MiniLM | 70% | 39.3% / 69% | **29.4% / 68%** | cannot reach 70% | **5.7% / 68%** |
| MiniLM | 50% | 26.2% / 47% | 18.3% / 47% | 20.8% / 49% | 3.5% / 47% |
| bge-small | 70% | 24.0% / 65% | 19.5% / 63% | cannot reach 70% | 4.7% / 65% |

### Primary result (MiniLM, 70% target)

| Measure | Value | Pre-registered bar |
|---|---|---|
| Relative reduction | **25%** (CI 17–33%) | GO needs ≥ 40%; NO-GO is < 20% |
| Sibling recall | **34%** | GO needs ≥ 50% |
| **Verdict** | **UNCLEAR** | — |

The secondary result with bge-small is a 19% reduction (CI 12–27%).

## Reading

- The filter **fixed the blocking problem**. FacetCache-v2 now reaches the 70% target and gives a real, statistically clear reduction.
- The effect is **modest**: 39% → 29% unsafe hits.
- The generator still anticipates only about a third of the real facets.
- A per-query LLM judge reaches about 5.7% at the same paraphrase acceptance, about **5× lower** unsafe hits than FacetCache-v2.

## Cost comparison

| Method | LLM calls |
|---|---|
| FacetCache-v2 | About 6 per stored entry, at write time |
| Judge | 1 per candidate hit, at read time |

FacetCache-v2 is cheaper only when each entry is reused many times. Even then it is much less safe.

## Implication for the paper

Write-time disambiguation, as a standalone method, does **not** give "near-judge safety at cosine cost". At best it is a cheap partial filter. It cannot lead an ACL main-track method paper.

What still stands from I2:
- **Measurement:** natural ASQA facet pairs are served wrongly at 25–53% by plain caches, 3–6× more than constructed benchmarks show.
- **Baseline:** a per-pair LLM judge already removes most of that error (prior work).
