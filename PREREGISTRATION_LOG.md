# Pre-registration log

Each experiment's decision rule was committed to the original (private) repository before its scores were computed. This release is a fresh copy without that history, so the original commit hashes and their UTC commit times are listed here; they match the pre-registration table in Appendix H of the paper. Pre-registration files are reproduced with operational details removed (machine identifiers, cloud account details, and internal approval notes); decision rules, thresholds and endpoints are unchanged.

| Experiment | Commit | Committed (UTC) | Verdict | Folder |
|---|---|---|---|---|
| Dev measurement | `8ce1a3f` | 2026-11-06 05:23 | GO (52.9% wrong) | `i2_cache_test` |
| FacetCache v1 | `3b5cd08` | 2026-11-06 07:36 | UNCLEAR (claim fails in substance) | `i2_facetcache_pilot` |
| FacetCache v2 | `99ba2c8` | 2026-11-06 08:38 | unclear (25% cut) | `i2_facetcache_pilot/v2` |
| Calibrated decision model | `c007476` | 2026-11-06 09:14 | unclear (latency) | `i2_jev_test` |
| Cheap-verifier gate | `bc2e5e1` | 2026-11-08 07:16 | STOP: NLI beats Laya | `i2_jev_test` |
| Synthetic-query stress | `2942257` | 2026-11-08 08:16 | PARTIAL | `i2_jev_test` |
| Judge under stress | `4237754` | 2026-11-08 11:16 | judge also breaks | `i2_jev_test` |
| Cascade simulation (development data) | `fd48e55` | 2026-11-08 11:43 | promising | `i2_jev_test` |
| Cascade, replication 1 | `40bdf9a` | 2026-11-08 11:47 | PARTIAL / FAIL | `i2_cascade_fresh` |
| Rewrite + cascade, replication 2 | `d473ef8` | 2026-11-08 15:54 | PARTIAL / PARTIAL | `i2_rewrite_cascade` |
| Cliffs and Slopes checkers | `b5bf001` | 2026-11-08 10:09 | NLI confirmed | `i2_cliffs_test` |
| Replication measurement | `7c5d209` | 2026-11-10 07:17 | does not replicate | `i2_measure_fresh` |
| Published baselines | `cdb411e` | 2026-11-08 17:47 | cascade better or inconclusive | `i2_baselines` |
| Repeated-request streams | `22ef7a4` | 2026-11-10 07:17 | cascade better 20/24 | `i2_stream_baselines` |
| vCache audit | `ab234f1` | 2026-11-10 08:42 | faithful; toy passes | `i2_vcache_audit` |
| Robustness (S7, S1, S3) | `7221035` | 2026-11-10 08:37 | S7a no, S7b no, S1 in range, S3 no | `i2_robustness` |
| Compose pilot | `e4f24cc` | 2026-11-09 16:16 | FAIL | `i2_combine_pilot` |
| Reviewer-requested paper analyses | `8d174b3` | 2026-11-11 02:26 | completed | `i2_paper_analyses` |
| Answer-aware judge + label audit | `bd06f93` | 2026-11-11 02:25 | cascade beats both; noise bar not met | `i2_answer_judge` |
| Repeated-request stream, fixed delta (E1) | `5c7bf09` | 2026-11-11 06:53 | see RESULT.md | `e1_stream` |
| Similarity separability analysis (W2) | `dd7e7ee` | 2026-11-13 03:16 | see RESULT.md | `w2_separability` |
| Round-2 reviewer analyses | `087662a` | 2026-11-11 06:06 | see RESULT.md | `i2_round2_analyses` |
