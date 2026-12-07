# Step 1 pre-registration: do cheap verifiers already match the decision model?

**Written and committed before the new arms are run. 2026-11-08.** Part of `EXPERIMENT_DESIGN_v0.1.md`.

## Data and protocol

The data and protocol are unchanged from `PREREG.md` (commit c007476):
- the FacetCache-v2 development pairs, with the same calibration and test split;
- θ calibrated on calibration paraphrases to 70% acceptance;
- unsafe rate measured on test facet pairs.

## New arms

| Arm | Model | Score used as P(reuse OK) |
|---|---|---|
| `xenc` | `BAAI/bge-reranker-v2-m3` cross-encoder | Sigmoid relevance score for the pair (stored_question, new_question) |
| `nli` | `cross-encoder/nli-deberta-v3-large` | min(P(entailment, stored→new), P(entailment, new→stored)), i.e. mutual entailment |
| `qwen17` | Qwen3-1.7B Jev-style readout | Rerun of the arm that stopped partway; prompt unchanged |

For these cheap verifiers the input is the two questions only, with no instruction text. That is how such verifiers are normally used.

## Already measured (development test split, 70% target)

| Arm | Unsafe rate |
|---|---|
| Laya | 4.3% |
| Qwen3-0.6B | 8.5% |

## Gate

Let **best_cheap** be the lower test unsafe rate of `xenc` and `nli` at the 70% target.

| Verdict | Condition | What happens next |
|---|---|---|
| **GO** (method claim survives step 1) | Laya unsafe ≤ 0.7 × best_cheap, i.e. best_cheap ≥ 6.1% | Continue |
| **STOP and rethink** | best_cheap < 6.1%: a cheap verifier is within 30% of Laya | Rethink before going further |

Also reported, for information only:
- each arm at the 50% and 90% targets;
- the 5% risk-control result;
- ECE;
- CPU latency.

The Qwen3-1.7B result is descriptive and does not enter the gate.
