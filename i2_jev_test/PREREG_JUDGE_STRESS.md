# Pre-registration: LLM judge on messy queries

Written and committed 2026-11-08, before the box is started or any judge output on messy queries exists.

## Question

Does the generative LLM judge stay safe on messy, user-style queries, where NLI degrades from 0.8% to 8.6% wrong reuse?

## Fixed setup

- Same pairs and splits as the stress test (`PREREG_STRESS.md`): FacetCache-v2 ASQA pairs, calibration/test split by ambiguous question.
- Same noise transforms, copied verbatim from `run_checkers.py`: K (keywords) and KT (keywords + two typos), plus clean.
- Judge: `Qwen/Qwen3-8B-FP8` on vLLM, prompt identical to the v2 pilot judge (`box_generate_v2.py` JUDGE), thinking off,
  temperature 0, max 4 tokens. We also read P(yes) from the first generated token's top-20 log-probs
  ("yes"/"Yes" vs "no"/"No"), so the judge can be calibrated to 70% paraphrase reuse like every other arm.
  If neither token is in the top 20, P(yes) = 1 if the generated text starts with "yes", else 0.
- Analysis: the same `theta` / `rate` / bootstrap code as `analyze_stress.py` (recalibrated on stressed calibration paraphrases, 70% target).

## Sanity check (must pass, else the run is invalid and reported as such)

On clean pairs, the binary yes/no decisions agree with the earlier judge run (`i2_facetcache_pilot/v2/out/judge_compact.json`) on ≥ 97% of shared pairs.

## Decision rule (primary: KT, recalibrated, test split)

| Verdict | Rule |
|---|---|
| **JUDGE ROBUST** | Judge wrong reuse ≤ 4.3% (half of NLI's 8.6%) **and** its CI upper bound < 8.6% |
| **JUDGE ALSO BREAKS** | Judge wrong reuse ≥ 6.2% (the lower CI bound of NLI on KT) |
| **IN BETWEEN** | Otherwise |

Meaning: ROBUST → there is a clear target (judge-level safety on messy queries) for a new cheap method.
ALSO BREAKS → messy queries defeat every existing checker, and a method that handles them would beat all of them.

Also reported, descriptive only: judge binary operating point (wrong reuse, paraphrase reuse) for clean, K and KT; K results; GPU time.

GPU: 1× NVIDIA L4. Stopped right after outputs are fetched and checked. Expected cost under $1.
