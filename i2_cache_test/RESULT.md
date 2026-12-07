# I2 go/no-go result: **GO**

**Run:** 2026-11-06, CPU only, existing datasets. Rule: `PREREG.md` (commit 8ce1a3f, written before the run). Raw numbers: `results.json`.

## Data

| Pair set | Pairs | Correct cache decision |
|---|---|---|
| ASQA natural facet pairs: same ambiguous question, different answers | 4,031 | MISS |
| Cliffs and Slopes true paraphrases (English, CC BY 4.0 domains) | 15,030 | HIT |
| Cliffs and Slopes constructed "aspect change" (N1) | 2,509 | MISS |

## Primary result (pre-registered)

The threshold is set so the cache serves 70% of true paraphrases. With `all-MiniLM-L6-v2` that threshold is 0.878.

| | Unsafe hits on ASQA natural facet pairs | Unsafe hits on Cliffs constructed aspect pairs |
|---|---|---|
| **all-MiniLM-L6-v2 (primary)** | **52.9%** | 9.0% |
| bge-small-en-v1.5 (secondary; threshold 0.924) | 25.3% | 10.1% |

The primary rate (52.9%) is above the pre-registered 20% GO bar, so the verdict is **GO**. The secondary model (25.3%) is also above 20%.

## Fixed thresholds (all-MiniLM-L6-v2)

| Threshold | Paraphrases served | ASQA facet pairs wrongly served | Cliffs aspect pairs wrongly served |
|---|---|---|---|
| 0.80 | 88% | 78% | 31% |
| 0.85 | 78% | 63% | 15% |
| 0.90 | 61% | 43% | 5% |
| 0.95 | 27% | 17% | 0.6% |

## What it means

1. **The problem is real on natural data.** A semantic cache tuned to be useful would hand one facet's answer to another facet's question in roughly a quarter to half of natural ASQA facet pairs. The two questions have different correct answers, so the user receives the wrong facts.
2. **Natural facet shifts are about 3–6× harder than the constructed ones** in the existing cache benchmark (Cliffs and Slopes N1). At the matched threshold, ASQA gives 52.9% vs 9.0% with MiniLM, and 25.3% vs 10.1% with bge. Natural facets often differ by one word ("international" vs "all-time"). This is the first finding the paper could build on.
3. **No threshold fixes it.** Even at 0.95 the cache still serves 17% of facet pairs wrongly, while serving only 27% of paraphrases.

## Limitations

- The thresholds come from paraphrases in other domains.
- Only plain cosine caches were tested. Evidence-validated caches such as GroundedCache, and fact-level caches, were not.
- Fact loss is inferred from gold answers that do not overlap. No answers were generated.
- Two embedding models.
- ASQA facets come from one dataset, built from Natural Questions ambiguity.
