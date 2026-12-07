# Pre-registration: combine-answers pilot (ASQA)

Written and committed 2026-11-09, before the box starts and before any output for this pilot exists. Code: `box_combine.py`.

## Question

When a user's question is ambiguous and the cache holds answers for several of its readings, can a cache that
**checks relevance and coverage, then combines the cached answers** match a fresh RAG answer on ASQA quality at
much lower cost, and clearly beat naive combining (GenerativeCache-style)?

## Data

- ASQA dev (Apache-2.0), questions with ≥ 2 facets, same sort and seed-0 shuffle as earlier pilots, **rows 600-899** (rows 0-599 were used before). Incoming query = the real ambiguous question.
- Corpus for all retrieval: every annotator knowledge passage in ASQA train + dev, deduplicated; BM25 top-5. (These passages were chosen by annotators, so RAG is strong; this is the same for every arm.)
- **Cache:** for each facet (disambiguated) question, Qwen3-8B writes a short RAG answer; this stands in for answers from earlier users. Per ambiguous question, a coin flip (seed 7) makes the cache **full** (all facets cached) or **partial** (one random facet missing). The whole cache (all 300 questions) is searched, so wrong neighbours are possible.

## Arms (same model Qwen3-8B-FP8, temperature 0; prompts fixed in the code)

| Arm | What it does |
|---|---|
| Fresh RAG | BM25 top-5 for the ambiguous question; long answer covering interpretations |
| Reuse nearest | Serve the top-1 cached answer by MiniLM cosine (plain cache) |
| Safe yes/no | Top-1 if NLI mutual entailment ≥ 0.5, else fresh RAG |
| Naive compose | Compose from top-5 cosine neighbours, no checks (GenerativeCache-style) |
| **Ours** | Top-10 neighbours → keep those with NLI P(cached question ⇒ user question) ≥ 0.5 → coverage judge (P(yes) ≥ 0.5: "do these pairs answer every likely interpretation?") → compose from kept; otherwise fresh RAG |
| Oracle compose | Compose from exactly this question's cached facets (diagnostic upper bound) |

Naive, ours and oracle use the **same compose prompt**, so differences come from what is selected and when the cache falls back.

## Metrics

- **Primary: STR-EM** (ASQA): per question, share of gold facets whose short answer appears in the answer; mean over questions.
- Secondary: Disambig-F1 (`deepset/roberta-large-squad2`, CC BY 4.0), ROUGE-L against gold long answers, DR = sqrt(Disambig-F1 × ROUGE-L).
- Cost: prompt + generated tokens per question at serving time (cache-filling cost is not counted: it was paid by earlier users). Share of questions that fall back to fresh RAG. Retrieval cost is not counted.
- Bootstrap over questions, 2,000 resamples, seed 0; paired for ours − naive.
- Diagnostics: coverage-judge decisions against truth (full condition and all facets kept), results by full/partial.

## Decision rule (all 300 questions)

Let F = fresh RAG STR-EM, O = ours, N = naive compose, c = ours tokens / fresh tokens.

| Verdict | Rule |
|---|---|
| **PASS** | O ≥ 0.9 F, **and** O − N ≥ 5 points with paired CI lower bound > 0, **and** c ≤ 0.5 |
| **FAIL** | O < 0.8 F, **or** O − N < 2 points, **or** c > 0.8 |
| **PARTIAL** | Otherwise |

Thresholds (0.5 NLI, 0.5 coverage) are fixed now and will not be tuned. The GPU machine (1× NVIDIA L4), stopped after results are fetched and checked. Expected cost under $1.
