# FacetCache pilot result: **the mechanism fails as built**

**Run:** 2026-11-06. Design: `PILOT_DESIGN.md`, frozen at commit 3b5cd08 before any generation. Numbers: `results.json`.

| | |
|---|---|
| Box time | About 20 min on the L4: generation 07:40–07:52 UTC, plus about 3 min to re-fetch the judge file |
| Cost | Under $1 |
| Box state | Stopped |

## Deviations from the design (none affects the decision rule)

| Deviation | Detail |
|---|---|
| Model file | Qwen3-8B was run as `Qwen/Qwen3-8B-FP8`, the official FP8 release of the same model. The bf16 weights would not safely fit the box's 15 GB of host RAM |
| Pair count | The design estimated about 1,300 facet pairs; the actual count is 2,348 ordered pairs, 1,580 of them in the test split. Same construction rule |
| Paraphrase labels | Leading labels such as "Question 1:" were stripped from paraphrases before embedding. This is text cleanup only |
| Unreachable target | The design did not say what to do when a method cannot reach the target paraphrase acceptance at any threshold. The analysis code labels that case UNCLEAR |

## Main numbers (test split: 195 ambiguous questions)

| Embedder | Target paraphrase acceptance | Cosine: unsafe / paraphrases served | FacetCache: unsafe / paraphrases served | LLM judge: unsafe / paraphrases served |
|---|---|---|---|---|
| MiniLM | 50% | 27.1% / 41% | 20.9% / 39% | **3.5% / 41%** |
| MiniLM | 70% | 38.4% / 58% | **cannot reach 70%** (max 64%); 48.0% at that point | **5.6% / 60%** |
| bge-small | 50% | 13.5% / 41% | 12.8% / 44% | 3.2% / 42% |
| bge-small | 70% | 22.2% / 60% | 42.8% / 67% | **5.6% / 60%** |

Other measures:
- **Sibling recall:** 51% (MiniLM) and 53% (bge). Just over the 50% bar.
- **Primary relative reduction (MiniLM, 70% target):** −25% (CI −51% to −5%). FacetCache is *worse* at the closest threshold it can reach.
- **Coded decision:** UNCLEAR, because FacetCache cannot reach 70% paraphrase acceptance. **In substance the pre-registered claim fails:**
  - At 70% it is unreachable, and at the closest reachable point it is worse than cosine.
  - At 50% the reduction is 23% (MiniLM) and 5% (bge), below the 40% GO bar. The bge figure is also below the 20% NO-GO line.

## Why it failed

The generator often wrote **paraphrases of the stored question** and called them siblings. Example: for "When was men's soccer introduced at the Olympics?" it listed "When did men's soccer make its Olympic debut?".

Those fake siblings sit right next to real paraphrases, so the cache rejects good reuse. Even with no threshold, FacetCache serves only about 64% of paraphrases. The generator also catches only about half of the real facets.

## What did work

A **per-pair LLM judge** (Qwen3-8B, one yes/no call per candidate hit, about 0.2 s of GPU time per call in batch) cut unsafe hits from 38% to **5.6%** at the same paraphrase acceptance with MiniLM. That is an 85% reduction. The judge is the Krites / Cliffs "LLM verifier" approach, which is prior work.

## Implication

The claim "near-judge safety at cosine cost through write-time disambiguation" is **not supported** by this implementation. Two directions could be tried; both are untested:

1. Better sibling generation: a stricter prompt that forbids paraphrases, plus a filter that removes siblings that entail the stored question.
2. A small trained classifier that matches the judge's accuracy at much lower cost. This is closer to known work, e.g. Cliffs' cross-encoder at 18% false hits vs 7% for an LLM verifier.

Neither is pre-registered, and this result is not rescued.
