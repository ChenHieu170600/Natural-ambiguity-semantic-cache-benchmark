# I2 go/no-go: do semantic caches serve one facet's answer to a different facet's question?

**Written before running anything. 2026-11-06.** CPU only. Existing datasets only; no text is generated.

## Data

| Source | Licence | Use |
|---|---|---|
| ASQA dev (`din0s/asqa`, 948 ambiguous questions, 2–6 facets each) | Apache-2.0 | **Natural facet pairs.** Two disambiguated questions under the same ambiguous question whose short-answer sets do not overlap. Serving one to the other gives the wrong facts, so the correct cache decision is MISS |
| Cliffs and Slopes (`tedbelford/cliffs-and-slopes-semantic-cache`), English CC BY 4.0 domains only (academic_nlp, tech_docs, medical). The `university_admin` (CC BY-NC-SA) and Vietnamese records are excluded | CC BY 4.0 | **True paraphrase pairs** (invariant axes P1–P3, label HIT), used to set realistic thresholds. Its N1 "aspect change" pairs (label MISS) are included for comparison |

## Embedding models (common in semantic caches)

- `sentence-transformers/all-MiniLM-L6-v2`
- `BAAI/bge-small-en-v1.5`

## Measurements

- **Unsafe-hit rate** on ASQA facet pairs: the share of pairs with cosine ≥ t.
- **Fixed thresholds:** t ∈ {0.80, 0.85, 0.90, 0.95}, the range used in caching practice.
- **Matched thresholds:** the t at which the cache serves 50%, 70% and 90% of true paraphrase pairs (Cliffs P-group). This shows the unsafe-hit rate on facet pairs when the cache is still useful.
- The same measurements on Cliffs N1 aspect-change pairs, for comparison.

## Decision rule (fixed now)

The primary measurement is the matched threshold at 70% paraphrase recall, with `all-MiniLM-L6-v2`, the more common cache embedder. The secondary is the same with bge-small.

| Verdict | Condition |
|---|---|
| **GO** | ASQA facet unsafe-hit rate ≥ 20%. A practical cache would often serve the wrong facet's facts |
| **NO-GO** | ≤ 5%. Thresholds already separate facets from paraphrases |
| **UNCLEAR** | Between 5% and 20%. Reported as such, not rescued |

## Known limitations

- The paraphrase pairs come from other domains (papers, tech docs, medicine), not from ASQA. Similarity levels may differ by domain, which is why fixed thresholds are reported too.
- Only cosine-threshold caches are tested. Evidence-validated caches such as GroundedCache are not tested at this stage.
- Fact loss is inferred from non-overlapping gold short answers, not from generated answers.
- Cliffs and Slopes (under review, IEEE Access) already reports cache failures on aspect changes in constructed pairs. This test asks whether the same happens on **natural** facet pairs.
