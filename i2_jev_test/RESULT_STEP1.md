# Step 1 result: **STOP and rethink**. A plain NLI model beats every decision model

**Run:** 2026-11-08, CPU only, no cost. Rule: `PREREG_STEP1.md` (commit bc2e5e1, written before the run). Numbers: `results_step1_partial.json`. The Qwen3-1.7B arm is still running; it is descriptive only and not part of the gate.

## Development test split (195 ambiguous questions, 1,464 facet pairs, 1,260 paraphrases)

| Checker | Unsafe at 50% acceptance | **Unsafe at 70%** | Unsafe at 90% | ECE | CPU median per check |
|---|---|---|---|---|---|
| Cosine, MiniLM (reference, from v2) | 26.2% | 39.3% | 59.0% | — | ~0 |
| Qwen3-8B generative judge (reference, from v2) | 3.5% | 5.7% | 8.7% | — | GPU generation |
| Laya (decision model) | 2.1% | **4.3%** | 12.4% | 0.093 | 251 ms |
| Qwen3-0.6B Jev-style readout | 3.0% | 8.5% (64% acceptance) | 33.7% | 0.452 | 331 ms |
| Cross-encoder reranker, bge-reranker-v2-m3 | 4.5% | 9.4% | 24.6% | 0.356 | 114 ms |
| **NLI mutual entailment, DeBERTa-v3-large** | **0.4%** | **0.8%** | **5.1%** | **0.088** | 542 ms (two passes) |

5% error-target check (θ set on calibration):
- NLI: **5.05% unsafe at 90% paraphrase acceptance**;
- Laya: 5.7% unsafe at 77% acceptance.

## Gate

- best_cheap = min(xenc 9.4%, NLI 0.8%) = **0.8%**.
- GO needed best_cheap ≥ 6.1%, i.e. Laya at least 30% better than every cheap verifier.
- **The condition fails: NLI is about 5× better than Laya.** The verdict is **STOP and rethink**.

## Reading

- Asking whether the two questions **entail each other** (mutual entailment) almost completely separates true paraphrases from facet shifts on this data. It is better than Laya, better than the 8B generative judge, and well calibrated.
- The NLI model is a standard 2021-era model, used out of the box.
- The decision-model method is therefore **not a contribution** on this data.

## Caveats, which also point to the next question

1. **The paraphrases are written by Mistral** to preserve meaning exactly, so they tend to entail each other cleanly. Real user rewordings are looser: they add or drop words, or are vaguer. Mutual entailment may reject many of them and lose cache savings. This is untested.
2. One dataset (ASQA development split). The result needs AmbigQA and a looser paraphrase source before it can be trusted.
3. CPU latency for NLI is 542 ms for two passes. On GPU this would be a few ms. That is not a blocker.
