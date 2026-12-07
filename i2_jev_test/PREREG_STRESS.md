# Stress test pre-registration: does NLI survive looser, user-style rewordings?

**Written and committed before any stressed input is scored. 2026-11-08.**

## Why

In step 1, NLI mutual entailment served 0.8% wrong answers at 70% paraphrase acceptance. But the paraphrases were careful Mistral rewrites. Real users type looser queries: keyword-style, lower-case, missing small words, with typos.

## Stressed inputs: deterministic, CPU only, no generation

The **same transform** is applied to the incoming question in **both** pair types (paraphrases and wrong-meaning pairs). Otherwise a checker could learn "messy = paraphrase". The stored question is never changed.

| Variant | Transform of the incoming question |
|---|---|
| **K** (keyword-style) | Lower-case; remove punctuation; drop a fixed list of function words (`the, a, an, of, in, at, on, is, was, were, are, be, been, did, does, do, to, for, by, with, from, that, this, what, which, who, whom, when, where, how`). Content words such as "international", "first", "women" are kept |
| **KT** (keyword + typos), **primary** | K, then 2 character edits (adjacent swap, drop or double) in randomly chosen words of ≥ 5 letters. Seeded per item from md5(incoming id) |

Wh-words are dropped in K on purpose: keyword search queries rarely include them.

The answer-critical qualifiers that separate facets (e.g. "international" vs "all-time") are content words, so K keeps them. KT may corrupt them with a typo, as real users do.

## Arms

All arms have **unchanged** prompts and scoring:

| Arm | Description |
|---|---|
| `nli` | DeBERTa-v3-large NLI mutual entailment |
| `laya` | Laya |
| `xenc` | Cross-encoder reranker |
| `cos` | Cosine similarity, all-MiniLM-L6-v2, as a reference |

## Analysis (same data and splits as step 1)

| Mode | What is measured |
|---|---|
| **Carry-over** | θ calibrated on the *original* calibration paraphrases (70%), applied to the stressed test pairs. Report paraphrase acceptance (lost savings) and unsafe rate |
| **Recalibrated** (primary) | θ calibrated on the *stressed* calibration paraphrases (70%), applied to the stressed test pairs. Report unsafe rate with a bootstrap 95% CI over ambiguous questions |

## Verdict (variant KT, recalibrated, NLI)

| Verdict | Condition |
|---|---|
| **NLI HOLDS** | Unsafe ≤ 3% with CI upper ≤ 5%, **and** no other arm is lower |
| **NLI BREAKS** | Unsafe ≥ 10%, **or** another arm has ≤ 0.7 × NLI's unsafe rate |
| **PARTIAL** | Anything else |

Variant K and the carry-over mode are reported as secondary results.

## Limitations stated now

- These transforms are synthetic and cover only part of real user looseness. Vague or under-specified rewordings that *drop* a needed qualifier are not covered; dropping the qualifier would change the correct label, so such rewordings cannot be generated safely without labelling.
- A typo can occasionally destroy an answer-critical qualifier. Such pairs stay in, labelled as before.
