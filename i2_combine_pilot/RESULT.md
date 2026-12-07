# Result: combine-answers pilot (ASQA dev rows 600-899)

Pre-registration: `PREREG.md` (commit e4f24cc). The GPU machine (1× NVIDIA L4) ran 04:59-05:22 UTC on 2026-11-10, about $0.35, stopped.
Archive md5 matched after transfer.

**Deviation (implementation only, before any metric was computed):** the eval stage crashed because transformers v5 removed the
`question-answering` pipeline. Commit 0a5bdd0 replaced it with the same model (`deepset/roberta-large-squad2`) and direct
extractive span decoding (max span 30 tokens, 512-token context). Only Disambig-F1 depends on it; the primary metric (STR-EM) does not.

## Verdict: FAIL

| Arm | STR-EM (CI) | Disambig-F1 | ROUGE-L | DR | Tokens vs fresh | Falls back to fresh RAG |
|---|---|---|---|---|---|---|
| Fresh RAG | 22.2% (18.8-25.8) | 21.4 | 28.0 | 24.5 | 1.00 | 100% |
| Reuse nearest (plain cache) | 14.8% (12.3-17.4) | 19.9 | 6.9 | 11.7 | 0 | 0% |
| Safe yes/no (NLI gate) | 21.3% | 21.0 | 25.0 | 22.9 | 0.85 | 86% |
| Naive compose (GenerativeCache-style) | **24.4%** (21.1-27.8) | 26.4 | 31.1 | 28.6 | 0.66 | 0% |
| **Ours** (relevance + coverage check) | 22.3% (18.9-25.8) | 23.0 | 28.2 | 25.4 | **1.21** | 83% |
| Oracle compose | 25.9% (22.5-29.4) | 27.1 | 30.4 | 28.7 | 0.54 | 0% |

Rule: O ≥ 0.9F (22.3 ≥ 20.0: yes); O − N ≥ 5 points (−2.15, CI −4.7 to +0.4: **no**); cost ≤ 0.5 (1.21: **no**). → FAIL.

## Why

1. **The coverage check was far too conservative.** It approved composing for 17% of questions while 40% were truly covered; it sent 91 truly covered questions to fresh RAG and approved 22 that were not covered. So "ours" is mostly fresh RAG plus the cost of the check (1.21× tokens).
2. **Every arm scores low (STR-EM 15-26%).** The 8B model with BM25 over annotator passages often fails to find or state the facet answers (e.g. it answered Woodrow Wilson for the first president to fly; it wrote 2020 for The Expanse season 1). The ceiling is set by answer quality in the cache, not by combining.
3. **Naive composing was the best practical arm:** above fresh RAG (24.4% vs 22.2%, CIs overlap) at 66% of the tokens. Even the oracle (perfect selection) is only 25.9%.
4. Selection quality was not the bottleneck: naive top-5 and the oracle differ by 1.5 points.

## What this means

The pre-registered method fails. The descriptive signal is that composing cached answers is at least as good as fresh RAG on ASQA here and cheaper, but that is GenerativeCache's idea, not ours, and the gap is small and inside the noise. The low absolute scores mean this setup cannot show a strong quality claim.
