# Jev-style reuse check: pre-registration

**Written and committed before any checker is run on these pairs. 2026-11-06.**

## Question

Can a fast, calibrated **decision model** close most of the safety gap between a plain cosine cache and a full generative LLM judge?

The decision model is Jev, or an open Jev-style model. For each candidate reuse it returns P(the stored answer also correctly and completely answers the new question). The cache reuses the answer if P ≥ θ, and otherwise retrieves and generates fresh.

## Data (unchanged, already frozen)

FacetCache v2 data, `../i2_facetcache_pilot/v2/data`:
- 300 fresh ASQA dev questions: 100 for calibration, 200 for test;
- 2,374 wrong-facet pairs, where serving is unsafe;
- 1,950 Mistral-written paraphrases, where serving is correct.

None of the checkers below has seen these pairs.

## Checkers

| Arm | Model | Where | Licence |
|---|---|---|---|
| **Jev** | `typesafe/jev-1.13` through the OpenRouter Decisions API, one `noul` question per pair | API, about $1 | Proprietary; OpenRouter/TypeSafe terms |
| Laya | `convaiinnovations/laya` (ModernBERT-large, 421M), `noul` question | Local CPU | Open weights, licence to be checked before use |
| LLM-as-Jev readout | Qwen3-0.6B and Qwen3-1.7B, thinking off. P(yes) is read from the next-token probabilities of "yes" vs "no" in a single forward pass, with no generation | Local CPU | Apache-2.0 |

**Same question for every arm.**
- State: `{"stored_question": A, "new_question": B}`.
- Instruction: "A cache stored a correct answer to stored_question. Would that same answer also be a correct and complete answer to new_question?"
- Criteria:
  - true = "The same answer is correct and complete for the new question";
  - false = "The new question needs a different or additional answer".

## Decision rule for each checker

Serve if P ≥ θ. θ is calibrated **on the calibration split** so that 70% of paraphrases are served. The 50% and 90% levels are reported as well.

## Comparison numbers (already measured in v2, same test split)

| Method | Unsafe at about 70% paraphrase acceptance (MiniLM where relevant) |
|---|---|
| Cosine | 39.3% |
| FacetCache v2 | 29.4% |
| Qwen3-8B generative judge | 5.7% |

## Primary outcome and decision (test split, 70% target)

The primary checker is the **best open checker** (Laya or the Qwen readout), chosen **on the calibration split** by lowest unsafe rate at 70%. That choice is fixed before the test split is read. Jev is reported alongside but does not decide the verdict, so the claim does not depend on a closed model.

| Verdict | Condition |
|---|---|
| **GO** | Primary open checker unsafe rate ≤ 10%, with a bootstrap 95% CI upper bound ≤ 13% (resampling ambiguous questions, 2,000 times), **and** median CPU latency ≤ 150 ms per check |
| **NO-GO** | Unsafe rate ≥ 20% |
| **UNCLEAR** | Anything else |

## Secondary measures (reported, not decisive)

1. **Calibration:** ECE (10 bins) on test pairs.
2. **Risk control:** choose θ on calibration for a target unsafe rate ≤ 5%. Report the achieved test unsafe rate and the paraphrase acceptance at that θ.
3. **Latency:**
   - local arms: CPU median, 16 cores, batch 1;
   - Jev: API median, including the network hop;
   - cost per 1,000 checks.
4. **Jev vs the best open checker:** difference in unsafe rate at 70%.

## Not done (scope)

- No GPU arms; OpenJev-4B and Qwen3-4B are left for later.
- No fine-tuning.
- No prompt tuning: one prompt, fixed above.
