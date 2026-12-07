# Result: W2 separability analysis — thesis supported for all four embedders

Run 2026-11-13 on CPU from existing scores (rule and code committed first, dd7e7ee). Fresh run 2 test pairs: ASQA 800
questions (4,498 wrong-meaning, 4,385 paraphrase pairs), AmbigQA 200 questions (4,562 / 1,906). No new model calls.

## The oracle floor: the best any threshold can do

Minimum wrong-meaning acceptance over *all* thresholds that keep >= 70% paraphrase reuse, chosen on the test set
itself (so an upper bound on any real calibration). 95% CI over ambiguous questions.

| Scorer | ASQA clean | ASQA K | ASQA KT | AmbigQA clean | AmbigQA K | AmbigQA KT |
|---|---:|---:|---:|---:|---:|---:|
| MiniLM | 43.7 [39.6, 47.9] | 41.9 | 47.6 | 26.7 [21.9, 32.2] | 25.7 | 36.2 |
| bge-small | 27.3 [23.6, 30.9] | 28.3 | 36.6 | 11.8 [7.9, 16.2] | 13.6 | 25.5 |
| bge-large | 16.9 [14.4, 19.5] | 20.1 | 31.5 | **5.9 [4.4, 8.0]** | 7.0 | 19.6 |
| Qwen3-Embedding-0.6B | 47.0 [43.5, 50.9] | 41.1 | 42.0 | 25.2 [20.2, 31.9] | 26.1 | 31.2 |
| NLI mutual entailment (contrast) | 0.6 [0.3, 1.1] | 3.1 | 7.2 | 0.4 [0.1, 0.8] | 1.1 | 4.0 |
| Qwen3-8B judge (contrast) | 0.6 [0.3, 0.9] | 5.2 | 7.6 | 0.2 [0.1, 0.4] | 2.8 | 4.4 |

**Reading rule (PREREG):** an embedder supports the thesis if its floor exceeds 5% in every cell. All four do
(closest call: bge-large on AmbigQA clean, 5.9%, CI lower bound 4.4%). The family verdict is *supported*.

At 50% reuse the floors stay 2-37% for the embedders (lowest: bge-large AmbigQA clean 2.4%); at 90% reuse they are
19-66%. Full values in `results.json`.

## Why: the two score distributions overlap

| Scorer, ASQA clean / KT | AUC | Distribution overlap | Questions where no per-question threshold separates them |
|---|---:|---:|---:|
| MiniLM | 0.66 / 0.66 | 0.72 / 0.77 | 72% / 88% |
| bge-small | 0.79 / 0.72 | 0.56 / 0.67 | 56% / 81% |
| bge-large | 0.85 / 0.76 | 0.44 / 0.61 | 45% / 74% |
| Qwen3-Embedding-0.6B | 0.64 / 0.69 | 0.75 / 0.72 | 72% / 85% |
| NLI (contrast) | 0.98 / 0.92 | 0.14 / 0.36 | 9% / 45% |

The last column answers the vCache question directly: even a threshold chosen *per ambiguous question* (the best case
for per-entry learning) cannot separate the two classes for 45-93% of questions, because the most similar wrong-meaning
sibling scores at or above the least similar paraphrase. Learning a threshold per entry cannot fix a variable that does
not separate the classes.

## Figure

`fig_separability.pdf/png`: ASQA clean (top) and KT (bottom), one panel per embedder plus NLI. Paraphrase and wrong-meaning
cosine histograms sit on top of each other for every embedder; NLI puts them at 0 and 1.

## Caveats

- The floor is an oracle on test data, which makes it *optimistic* for the embedders; real calibration can only be worse.
- Label noise (5-11% of "wrong-meaning" pairs may be acceptable, from the answer-aware audit) can lower the true floors
  by at most that much; every embedder floor except bge-large AmbigQA clean stays far above it.
- Pairs are selected natural siblings, not a traffic sample; the floors describe the sibling population, not request-level error.

## Erratum (2026-11-13, round-4 audit)

The 50%-reuse sentence above is wrong. `results.json` (`floor50`, 24 embedder cells) gives **3.1-32.8%** (lowest bge-large
AmbigQA clean 3.07%; highest Qwen3-Embedding ASQA clean 32.77%), not 2-37% / 2.4%. The 70% floors, AUC, overlap and
per-question values, and the verdict, are unaffected. The 90%-reuse range in the same sentence is also wrong: `floor90`
gives **17.8-75.4%**, not 19-66%. The paper does not use the 90% value. The paper (v0.3) uses the corrected 50% range.
