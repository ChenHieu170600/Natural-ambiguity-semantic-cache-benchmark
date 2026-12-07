# Natural-ambiguity semantic-cache benchmark

Code, data and results for the paper *When Similar Questions Need Different Answers: A Natural-Ambiguity Audit of
Semantic-Cache Reuse Decisions* (anonymous submission).

The benchmark tests whether a semantic cache wrongly reuses an answer for a question that looks like a stored one but
needs a different answer. Pairs come from human-written readings of ambiguous questions in ASQA and AmbigQA.

## What is included

| Folder | Paper section | Contents |
|---|---|---|
| `i2_rewrite_cascade/data/` | §3, Tables 1--3 | Replication 2 pairs: entries, wrong-meaning pairs, paraphrases |
| `i2_cascade_fresh/data/` | §7, Table 5 | Replication 1 pairs |
| `i2_robustness/` | §5 (KW+DICT), Table 1 | Misspelling noise, extra embedders, GroundedCache-inspired check |
| `i2_answer_judge/` | §5, Appendix E | Judge that sees the stored answer; label-noise audit |
| `w2_separability/` | §4, Table 2, Figure 2 | Best-case threshold and per-question separability analysis |
| `i2_baselines/`, `i2_stream_baselines/`, `i2_vcache_audit/`, `e1_stream/` | §6, Table 4 | vCache, Krites and GroundedCache versions; repeated-request streams |
| `i2_cache_test/`, `i2_jev_test/` | §4--5, development set | Development measurements and checker stress tests |
| `i2_cliffs_test/`, `i2_measure_fresh/` | §5, Appendix F | Comparison with the Cliffs and Slopes benchmark |
| `i2_paper_analyses/`, `i2_round2_analyses/` | Appendices B, D, F | Paired intervals, matched-utility analysis, retrieval simulation |
| `i2_facetcache_pilot/`, `i2_combine_pilot/` | Appendix C | Pre-registrations and results of negative pilots (documents only) |

Each folder has a `PREREG*.md` (decision rule written before the run), a `RESULT*.md` and a `results*.json`.
`PREREGISTRATION_LOG.md` lists the original commit hash and time of each pre-registration.

## What is not included

- **Model scores.** Cosine, NLI and judge scores are not shipped. Re-create them with the scoring scripts
  (`box_*.py` need one GPU with vLLM; the others run on CPU). Analysis scripts expect the score files next to them.
- **Cliffs and Slopes data.** Download it from its
  [Hugging Face page](https://huggingface.co/datasets/tedbelford/cliffs-and-slopes-semantic-cache); we used only the
  CC BY 4.0 domains and excluded `university_admin`.
- **Original ASQA and AmbigQA files.** The `entries.json` files contain the questions and gold answers we used.

## Data format

- `entries.json`: one cache entry per reading: `eid`, `aid` (ambiguous-question id), `split` (`calib` or `test`),
  `q` (question), `answers` (gold answers).
- `facet_pairs.json`: wrong-meaning pairs: `stored` and `incoming` entry ids with no gold answer in common.
- `paraphrases.json`: for each `eid`, up to two Mistral-7B-Instruct-v0.2 rewrites that should keep the meaning.

## Running

Run commands from inside the experiment folder or the release root, as each script expects. Paths are relative.

```bash
pip install -r requirements.txt
python w2_separability/analyze_w2.py   # needs the cosine/NLI/judge score files
```

Package versions were not recorded during the original runs; `requirements.txt` lists names only.

## Licences

- Code: Apache License 2.0 (`LICENSE`).
- Data: CC BY-SA 4.0 (`DATA_LICENSE.md`), because it is derived from AmbigQA/Natural Questions (CC BY-SA 3.0) and the
  Wikipedia list of common misspellings (CC BY-SA 4.0).
