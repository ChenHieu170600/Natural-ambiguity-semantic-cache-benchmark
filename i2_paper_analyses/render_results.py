#!/usr/bin/env python3
"""Render results.json as the plain-table report requested in PREREG.md."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def pct(value, digits=2):
    return f"{100 * value:.{digits}f}%"


def rate_ci(record, key, ci_key):
    low, high = record[ci_key]
    return f"{pct(record[key])} [{pct(low)}, {pct(high)}]"


def main():
    result = json.load((HERE / "results.json").open(encoding="utf-8"))
    lines = [
        "# Reviewer-requested paper analyses",
        "",
        f"Protocol: `{HERE / 'PREREG.md'}`. Machine-readable results: `{HERE / 'results.json'}`.",
        "",
        "All rates below are held-out test rates. Wrong reuse means a wrong cached answer was served; lower is better. Paraphrase reuse measures cache utility; higher is better.",
        "",
        "## 1. Clean-fixed versus style-retuned cut-offs",
        "",
        "Both wrong reuse and paraphrase reuse include 95% ambiguous-question-cluster bootstrap intervals. The cascade uses the 20% calibration judge-call budget; its displayed calls are the actual test share.",
        "",
        "| Dataset | Style | Checker | Clean-fixed wrong | Clean-fixed para | Retuned wrong | Retuned para | Fixed / retuned test judge calls |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    a1 = result["analysis_1_fixed_vs_retuned"]
    order = ("cosine_minilm", "cosine_bge_small", "cosine_bge_large", "cosine_qwen06", "nli", "judge_qwen")
    for ds in ("asqa", "ambig"):
        for style in ("K", "KT"):
            cell = a1[ds][style]
            for method in order:
                fixed = cell["singles"][method]["clean_fixed"]
                tuned = cell["singles"][method]["style_retuned"]
                calls = "100% / 100%" if method == "judge_qwen" else "0% / 0%"
                lines.append(f"| {ds} | {style} | {method} | {rate_ci(fixed, 'wrong', 'wrong_ci95')} | {rate_ci(fixed, 'para_reuse', 'para_reuse_ci95')} | {rate_ci(tuned, 'wrong', 'wrong_ci95')} | {rate_ci(tuned, 'para_reuse', 'para_reuse_ci95')} | {calls} |")
            fixed = cell["cascade"]["clean_fixed"]
            tuned = cell["cascade"]["style_retuned"]
            lines.append(f"| {ds} | {style} | cascade | {rate_ci(fixed, 'wrong', 'wrong_ci95')} | {rate_ci(fixed, 'para_reuse', 'para_reuse_ci95')} | {rate_ci(tuned, 'wrong', 'wrong_ci95')} | {rate_ci(tuned, 'para_reuse', 'para_reuse_ci95')} | {pct(fixed['judge_calls'])} / {pct(tuned['judge_calls'])} |")
    lines.extend([
        "",
        "**Finding.** Carrying clean thresholds into messy traffic nearly eliminates wrong reuse, but it also collapses test paraphrase reuse. Under KT, clean-fixed paraphrase reuse is 0.82--2.08% for cosine, 19.85--21.12% for NLI, 1.78--2.08% for the judge, and 6.55--12.75% for the cascade. The low fixed-threshold error therefore comes from refusing most useful hits, not from retaining the paper's 70% operating point. Clean-calibrated cascade call share also drifts above its fitted budget on ASQA (30.86% KT, 31.50% K).",
        "",
        "## 2. Paired cascade comparison with calibration-only comparator selection",
        "",
        "Differences are cascade minus the selected single checker in percentage points. Negative values favor the cascade. The selected single is chosen from NLI and Qwen judge using calibration wrong reuse only.",
        "",
        "| Run | Dataset | Style | Calibration-selected single | Single wrong | Cascade wrong | Difference [paired 95% CI] | Cascade calls |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ])
    a2 = result["analysis_2_paired"]
    for run in ("run1", "run2"):
        for ds in ("asqa", "ambig"):
            for style in ("clean", "K", "KT"):
                row = a2[run][ds][style]
                lines.append(f"| {run} | {ds} | {style} | {row['selected_single']} | {pct(row['single_test_wrong'])} | {pct(row['cascade_test_wrong'])} | {100 * row['cascade_minus_single']:.2f} [{100 * row['paired_ci95'][0]:.2f}, {100 * row['paired_ci95'][1]:.2f}] | {pct(row['cascade_judge_calls'])} |")
    lines.extend([
        "",
        "Full-pipeline bootstrap for the primary ASQA-KT cells, with calibration and comparator selection repeated in every replicate:",
        "",
        "| Run | Difference 95% CI (points) | Valid / infeasible | Comparator selections (NLI / judge) |",
        "|---|---:|---:|---:|",
    ])
    for run in ("run1", "run2"):
        full = a2[run]["asqa"]["KT"]["full_pipeline_bootstrap"]
        counts = full["selected_single_counts"]
        lines.append(f"| {run} | [{100 * full['difference_ci95'][0]:.2f}, {100 * full['difference_ci95'][1]:.2f}] | {full['valid_replicates']} / {full['infeasible_replicates']} | {counts.get('nli', 0)} / {counts.get('judge', 0)} |")
    lines.extend([
        "",
        "**Finding.** The cascade advantage is statistically resolved in all eight messy dataset × run cells after selecting the comparator on calibration. It is unresolved in every clean cell. Re-running calibration widens the primary KT intervals, but both remain below zero: run 1 is −4.10 to −1.01 points and run 2 is −4.67 to −1.34 points. Comparator identity is unstable: bootstrap calibration chooses the judge in 39.9% of run-1 and 21.4% of run-2 primary replicates.",
        "",
        "## 3. Actual utility and judge-call share for Table 1",
        "",
        "Dashes and non-applicable cells in the paper are omitted. Judge-call share counts only the LLM judge, not embeddings, retrieval, NLI, or answer-backend calls.",
        "",
        "| Dataset | Style | Method | Test paraphrase reuse | Test LLM-judge-call share |",
        "|---|---|---|---:|---:|",
    ])
    for row in result["analysis_3_main_table_audit"]:
        lines.append(f"| {row['dataset']} | {row['style']} | {row['method']} | {pct(row['para_reuse'])} | {pct(row['judge_call_share'])} |")
    lines.extend([
        "",
        "**Finding.** Calibration to at least 70% does not guarantee 70% held-out reuse. Several verifier cells fall below 70%; the lowest Qwen-cascade utility is 66.65% (AmbigQA K). Qwen-cascade test judge shares across clean/K/KT are 12.52--22.09% in run 2. Phi-cascade shares and KR shares are reported above rather than inferred from the nominal 20% calibration cap.",
        "",
        "## 4. Multi-entry cache simulation",
        "",
        "### Retrieval composition for facet requests",
        "",
        "| Retriever | Dataset | Style | Cache state | Own entry top-1 | Wrong sibling top-1 | Distractor top-1 | Facet requests |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ])
    a4 = result["analysis_4_cache_simulation"]
    for model in ("minilm", "bge_large"):
        for ds in ("asqa", "ambig"):
            for style in ("K", "KT"):
                for state in ("exact_present", "exact_absent"):
                    cell = a4["cells"][model][ds][style]["states"][state]["facet_top1_composition"]
                    lines.append(f"| {model} | {ds} | {style} | {state} | {pct(cell['own'])} | {pct(cell['sibling'])} | {pct(cell['distractor'])} | {cell['n']} |")
    lines.extend([
        "",
        "With the own entry present, K retrieves it first for 98.62--99.36% of facet requests; KT lowers this to 87.11--89.65%. With the own entry absent, a wrong-meaning sibling is nearest for 96.18--99.25% under K and 88.30--96.17% under KT. The remainder is a cross-group distractor.",
        "",
        "### Serving outcomes at requested prevalence mixes",
        "",
        "Each prevalence cell is `wrong answers / fresh calls` per 1,000 total requests. Coverage is the share of facet/paraphrase requests with at least one candidate for which the policy has an available score. The cosine policy has complete coverage. Existing-score policies skip uncovered candidates.",
        "",
        "| Retriever | Data | Style | State | k | Policy | Score coverage facet / para | 5% near-miss W/F | 20% near-miss W/F | 50% near-miss W/F |",
        "|---|---|---|---|---:|---|---:|---:|---:|---:|",
    ])
    for model in ("minilm", "bge_large"):
        for ds in ("asqa", "ambig"):
            for style in ("K", "KT"):
                for state in ("exact_present", "exact_absent"):
                    policies = a4["cells"][model][ds][style]["states"][state]["policies"]
                    for top in ("top1", "top5"):
                        for policy in ("cosine", "nli", "judge", "cascade"):
                            row = policies[top][policy]
                            by = row["by_request_type"]
                            coverage = f"{pct(by['facet']['requests_with_scored_candidate'])} / {pct(by['para']['requests_with_scored_candidate'])}"
                            values = []
                            for prevalence in ("0.05", "0.2", "0.5"):
                                mix = row["prevalence_mix_per_1000"][prevalence]
                                values.append(f"{mix['wrong_answers']:.1f} / {mix['fresh_calls']:.1f}")
                            lines.append(f"| {model} | {ds} | {style} | {state} | {top[3:]} | {policy} | {coverage} | {values[0]} | {values[1]} | {values[2]} |")
    validation_max = max(
        cell["max_abs_difference"]
        for datasets in a4["validation"].values()
        for styles in datasets.values()
        for cell in styles.values()
    )
    lines.extend([
        "",
        "**Key simulation findings.** At 20% near-miss prevalence with exact entries present, cosine top-1 produces 13.7--99.2 wrong answers and 193.8--281.0 fresh calls per 1,000, depending on dataset, style, and retriever. The restricted cascade top-1 produces 0.2--3.1 wrong answers but 462.5--512.3 fresh calls because the own facet candidate has no designated-pair checker score. Cascade top-5 lowers fresh calls to 423.8--460.9 but raises wrong answers to 6.4--17.6 by reaching scored siblings. Removing the own facet entry raises cosine top-1 wrong answers to 68.0--205.1 per 1,000 at the same prevalence. These restricted-checker numbers should not be read as a deployable full-retrieval estimate.",
        "",
        f"CPU embedding validation reproduced committed designated-pair cosine scores with correlation 1.0 and maximum absolute difference {validation_max:.8f}. MiniLM took {a4['timing_seconds']['minilm']:.1f}s; bge-large took {a4['timing_seconds']['bge_large']:.1f}s, with at most six CPU threads.",
        "",
        "### Simulation simplifications",
        "",
    ])
    lines.extend(f"- {item}" for item in a4["simplifications"])
    lines.extend([
        "- The prevalence calculation treats facet requests as near misses and paraphrases as safe repeats, then linearly mixes their empirical conditional rates.",
        "- Top-5 checks candidates sequentially and can therefore accept a lower-ranked wrong candidate after rejecting a higher-ranked candidate.",
        "",
        "## What weakens or qualifies the paper's claims",
        "",
        "- The clean-fixed alternative is not a like-for-like safety win: under KT it retains at most 21.12% of paraphrases for the evaluated single verifiers and at most 12.75% for the cascade.",
        "- The paper's statement that the cascade is lowest in all cells survives calibration-only comparator selection for the observed point estimates, and all messy paired intervals exclude zero. The clean-cell advantages remain unresolved.",
        "- Threshold-selection uncertainty does not erase the primary ASQA-KT gain, but comparator identity changes often across bootstrap calibration samples. Claims about which single checker is best should be conditional on calibration uncertainty.",
        "- Realistic multi-entry retrieval changes the task substantially. Exact entries usually protect K traffic but fail to rank first for roughly 10--13% of KT facet requests. If the exact entry is absent, a sibling dominates retrieval. The existing pairwise NLI/judge scores do not cover exact or cross-group candidates, so the score-only cascade simulation necessarily has high fresh-call rates and cannot establish end-to-end multi-entry performance.",
        "",
    ])
    (HERE / "RESULT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
