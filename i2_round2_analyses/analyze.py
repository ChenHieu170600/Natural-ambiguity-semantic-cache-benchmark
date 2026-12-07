#!/usr/bin/env python3
"""CPU-only round-2 analyses preregistered in PREREG.md."""
from __future__ import annotations

import collections
import json
import math
import os
import random
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = {"run1": ROOT / "i2_cascade_fresh", "run2": ROOT / "i2_rewrite_cascade"}
DATASETS = ("asqa", "ambig")
STYLES = ("clean", "K", "KT")
COSINE_METHODS = ("cosine_minilm", "cosine_bge_small", "cosine_bge_large", "cosine_qwen06")
METHODS = COSINE_METHODS + ("nli", "judge", "cascade")
TARGETS = (0.50, 0.60, 0.70, 0.80)
CURVE_TARGETS = tuple(np.arange(0.50, 0.901, 0.01).round(2))
QGRID = np.linspace(0, 100, 41)
BUDGET = 0.20
MAIN_BOOTSTRAPS = 2000
PIPELINE_BOOTSTRAPS = 1000
SEED = 0


def read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def load_meta(run_dir: Path, dataset: str):
    base = run_dir / "data" / dataset
    entries = {row["eid"]: row for row in read_json(base / "entries.json")}
    items = [("facet", row["stored"]) for row in read_json(base / "facet_pairs.json")]
    for row in read_json(base / "paraphrases.json"):
        items.extend(("para", row["eid"]) for _ in row["paras"])
    para = np.asarray([kind == "para" for kind, _ in items], dtype=bool)
    calibration = np.asarray([entries[eid]["split"] == "calib" for _, eid in items], dtype=bool)
    aid = np.asarray([str(entries[eid]["aid"]) for _, eid in items], dtype=object)
    return {"para": para, "cal": calibration, "aid": aid, "n": len(items)}


def grouped_indices(meta, calibration: bool, kind: str | None = None):
    mask = meta["cal"] if calibration else ~meta["cal"]
    if kind == "facet":
        mask &= ~meta["para"]
    elif kind == "para":
        mask &= meta["para"]
    groups = collections.defaultdict(list)
    for index in np.where(mask)[0]:
        groups[str(meta["aid"][index])].append(int(index))
    return {key: np.asarray(values, dtype=np.int64) for key, values in groups.items()}


def fixed_cluster_bootstrap_indices(meta, kind: str, replicates: int = MAIN_BOOTSTRAPS):
    groups = grouped_indices(meta, False, kind)
    keys = sorted(groups)
    rng = random.Random(SEED)
    return [np.concatenate([groups[rng.choice(keys)] for _ in keys]) for _ in range(replicates)]


def source_ci(values):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    if len(ordered) >= 1950:
        lo, hi = 50, 1949
    else:
        lo = int(math.floor(0.025 * (len(ordered) - 1)))
        hi = int(math.ceil(0.975 * (len(ordered) - 1)))
    return [round(ordered[lo], 8), round(ordered[hi], 8)]


def single_threshold(scores, para, calibration_indices):
    indices = np.asarray(calibration_indices, dtype=np.int64)
    values = sorted(np.asarray(scores)[indices][para[indices]], reverse=True)
    if not values:
        raise RuntimeError("empty calibration paraphrase sample")
    return float(values[math.ceil(0.70 * len(values)) - 1])


def contingency(scores_n, scores_j, qn, qj, mask):
    n = np.asarray(scores_n)[mask]
    j = np.asarray(scores_j)[mask]
    n_passed = np.searchsorted(qn, n, side="right")
    j_passed = np.searchsorted(qj, j, side="right")
    width = len(qj) + 1
    hist = np.bincount(n_passed * width + j_passed, minlength=(len(qn) + 1) * width)
    hist = hist.reshape(len(qn) + 1, width)
    suffix = hist[::-1, ::-1].cumsum(axis=0).cumsum(axis=1)[::-1, ::-1]
    high = suffix[1:, 0]
    joint = suffix[1:, 1:]
    return high, joint


def calibrate_cascade(scores_n, scores_j, para):
    scores_n = np.asarray(scores_n, dtype=float)
    scores_j = np.asarray(scores_j, dtype=float)
    para = np.asarray(para, dtype=bool)
    qn = np.percentile(scores_n, QGRID)
    qj = np.percentile(scores_j, QGRID)
    all_high, _ = contingency(scores_n, scores_j, qn, qj, np.ones(len(para), dtype=bool))
    facet_high, facet_joint = contingency(scores_n, scores_j, qn, qj, ~para)
    para_high, para_joint = contingency(scores_n, scores_j, qn, qj, para)

    best = None
    n_all = len(para)
    n_facet = int((~para).sum())
    n_para = int(para.sum())
    for lo_index, lo in enumerate(qn):
        for hi_index, hi in enumerate(qn):
            if hi < lo:
                continue
            middle_count = int(all_high[lo_index] - all_high[hi_index])
            calls = middle_count / n_all
            if calls > BUDGET + 1e-9:
                continue
            facet_counts = (facet_high[hi_index] + facet_joint[lo_index] - facet_joint[hi_index]).astype(float)
            para_counts = (para_high[hi_index] + para_joint[lo_index] - para_joint[hi_index]).astype(float)
            feasible = np.where(para_counts / n_para >= 0.70)[0]
            for judge_index in feasible:
                key = (facet_counts[judge_index] / n_facet, calls, -para_counts[judge_index] / n_para)
                if best is None or key < best[0]:
                    best = (key, (float(lo), float(hi), float(qj[judge_index])))
    return None if best is None else best[1]


def apply_cascade(scores_n, scores_j, parameters):
    lo, hi, judge_threshold = parameters
    middle = (scores_n >= lo) & (scores_n < hi)
    reuse = (scores_n >= hi) | (middle & (scores_j >= judge_threshold))
    return reuse, middle


def exact_single_rule(scores, para_indices, target):
    scores = np.asarray(scores, dtype=float)
    values = scores[np.asarray(para_indices, dtype=np.int64)]
    desired = float(target * len(values))
    boundary = float(np.sort(values)[::-1][max(0, math.ceil(desired) - 1)])
    above = int(np.sum(values > boundary))
    tied = int(np.sum(values == boundary))
    probability = (desired - above) / tied
    weights = (scores > boundary).astype(float) + probability * (scores == boundary)
    return weights, {"threshold": boundary, "boundary_probability": float(probability)}


def exact_cascade_rule(scores_n, scores_j, para_indices, parameters, target):
    lo, hi, _ = parameters
    scores_n = np.asarray(scores_n, dtype=float)
    scores_j = np.asarray(scores_j, dtype=float)
    indices = np.asarray(para_indices, dtype=np.int64)
    high = scores_n >= hi
    middle = (scores_n >= lo) & (scores_n < hi)
    n_para = len(indices)
    high_count = int(np.sum(high[indices]))
    middle_count = int(np.sum(middle[indices]))
    desired_middle = target * n_para - high_count
    if desired_middle < -1e-10 or desired_middle > middle_count + 1e-10:
        return None, {
            "status": "infeasible",
            "attainable_para_reuse": [high_count / n_para, (high_count + middle_count) / n_para],
        }
    desired_middle = min(max(desired_middle, 0.0), float(middle_count))
    weights = high.astype(float)
    if desired_middle <= 1e-12:
        return weights, {"status": "ok", "judge_threshold": None, "boundary_probability": 0.0}
    if desired_middle >= middle_count - 1e-12:
        weights[middle] = 1.0
        return weights, {"status": "ok", "judge_threshold": None, "boundary_probability": 1.0}
    middle_values = scores_j[indices][middle[indices]]
    boundary = float(np.sort(middle_values)[::-1][math.ceil(desired_middle) - 1])
    above = int(np.sum(middle_values > boundary))
    tied = int(np.sum(middle_values == boundary))
    probability = (desired_middle - above) / tied
    weights[middle & (scores_j > boundary)] = 1.0
    weights[middle & (scores_j == boundary)] = probability
    return weights, {"status": "ok", "judge_threshold": boundary, "boundary_probability": float(probability)}


def score_archives():
    return {
        "cosine_small": np.load(ROOT / "i2_baselines" / "scores_cosine.npz", allow_pickle=False),
        "cosine_large": np.load(ROOT / "i2_robustness" / "scores_embed.npz", allow_pickle=False),
        "run1_nli": np.load(RUNS["run1"] / "scores_nli.npz", allow_pickle=False),
        "run1_judge": np.load(RUNS["run1"] / "scores_judge.npz", allow_pickle=False),
        "run2_nli": np.load(RUNS["run2"] / "scores_nli.npz", allow_pickle=False),
        "run2_judge": np.load(RUNS["run2"] / "scores_judge.npz", allow_pickle=False),
    }


def scores_for(archives, run, dataset, style):
    key = f"{dataset}_{style}"
    output = {
        "nli": archives[f"{run}_nli"][key].astype(float),
        "judge": archives[f"{run}_judge"][key].astype(float),
    }
    if run == "run2":
        output.update({
            "cosine_minilm": archives["cosine_small"][f"minilm_{key}"].astype(float),
            "cosine_bge_small": archives["cosine_small"][f"bge_small_{key}"].astype(float),
            "cosine_bge_large": archives["cosine_large"][f"bge_large_{key}"].astype(float),
            "cosine_qwen06": archives["cosine_large"][f"qwen06_{key}"].astype(float),
        })
    return output


def choose_best_single(scores_n, scores_j, para, calibration_indices):
    calibration_indices = np.asarray(calibration_indices, dtype=np.int64)
    records = []
    for order, (name, scores) in enumerate((("nli", scores_n), ("judge", scores_j))):
        threshold = single_threshold(scores, para, calibration_indices)
        decisions = scores >= threshold
        facets = calibration_indices[~para[calibration_indices]]
        wrong = float(np.mean(decisions[facets]))
        records.append((wrong, order, name, decisions, threshold))
    selected = min(records, key=lambda row: (row[0], row[1]))
    return {
        "name": selected[2],
        "decisions": selected[3],
        "threshold": float(selected[4]),
        "calibration_wrong": {row[2]: float(row[0]) for row in records},
    }


def full_pipeline_bootstrap(scores_n, scores_j, meta, point):
    calibration_groups = grouped_indices(meta, True)
    test_groups = grouped_indices(meta, False, "facet")
    calibration_keys = sorted(calibration_groups)
    test_keys = sorted(test_groups)
    rng = random.Random(SEED)
    differences = []
    selected = collections.Counter()
    infeasible = 0
    for _ in range(PIPELINE_BOOTSTRAPS):
        calibration_indices = np.concatenate(
            [calibration_groups[rng.choice(calibration_keys)] for _ in calibration_keys])
        test_indices = np.concatenate([test_groups[rng.choice(test_keys)] for _ in test_keys])
        comparator = choose_best_single(scores_n, scores_j, meta["para"], calibration_indices)
        selected[comparator["name"]] += 1
        local_para = meta["para"][calibration_indices]
        parameters = calibrate_cascade(scores_n[calibration_indices], scores_j[calibration_indices], local_para)
        if parameters is None:
            infeasible += 1
            continue
        cascade, _ = apply_cascade(scores_n, scores_j, parameters)
        difference = float(np.mean(cascade[test_indices].astype(float) - comparator["decisions"][test_indices].astype(float)))
        differences.append(difference)
    return {
        "point_difference": round(point, 8),
        "median_difference": round(float(np.median(differences)), 8) if differences else None,
        "difference_ci95": source_ci(differences),
        "cascade_win_fraction": round(float(np.mean(np.asarray(differences) < 0)), 8) if differences else None,
        "valid_replicates": len(differences),
        "infeasible_replicates": infeasible,
        "selected_single_counts": dict(selected),
        "interval_excludes_zero": bool(differences and (source_ci(differences)[1] < 0 or source_ci(differences)[0] > 0)),
    }


def fmt_pct(value, digits=2):
    return "--" if value is None else f"{100 * value:.{digits}f}%"


def fmt_points(value, digits=2):
    return "--" if value is None else f"{100 * value:.{digits}f}"


def render_markdown(result):
    lines = [
        "# Round-2 reviewer analyses",
        "",
        "Protocol: `PREREG.md`. All calculations use existing scores only. Wrong reuse is acceptance on a held-out wrong-meaning facet pair; lower is better.",
        "",
        "Run-1 cosine cells are unavailable: the supplied cosine arrays match run 2, while run 1 has different item sets and lengths. They are not misapplied across runs.",
        "",
        "## Calibration-selected operating points",
        "",
        "Thresholds are selected from calibration data at at least 70% calibration paraphrase reuse. Intervals are 95% held-out paraphrase cluster-bootstrap intervals with fixed thresholds.",
        "",
        "| Run | Dataset | Style | Method | Threshold(s) | Test para reuse [95% CI] | Test wrong reuse |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for run in RUNS:
        for dataset in DATASETS:
            for style in STYLES:
                cell = result["analysis_1"][run][dataset][style]
                for method in METHODS:
                    record = cell["methods"].get(method)
                    if record is None:
                        continue
                    threshold = record["calibration_selected"]["thresholds"]
                    if isinstance(threshold, list):
                        threshold_text = "/".join(f"{value:.4f}" for value in threshold)
                    else:
                        threshold_text = f"{threshold:.6f}"
                    reuse = record["calibration_selected"]["test_para_reuse"]
                    ci = record["calibration_selected"]["test_para_reuse_ci95"]
                    wrong = record["calibration_selected"]["test_wrong_reuse"]
                    lines.append(
                        f"| {run} | {dataset} | {style} | {method} | {threshold_text} | "
                        f"{fmt_pct(reuse)} [{fmt_pct(ci[0])}, {fmt_pct(ci[1])}] | {fmt_pct(wrong)} |")
    lines.extend([
        "",
        "## Oracle matched held-out utility",
        "",
        "**Oracle diagnostic:** each threshold below is chosen using held-out test paraphrases only. Boundary ties are fractionally randomized to attain the stated utility exactly. These values are descriptive risk-at-equal-utility comparisons, not deployable test estimates.",
        "",
        "| Run | Dataset | Style | Method | Wrong @50% | @60% | @70% | @80% | Mean wrong, 50–90% | Feasible reuse range |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for run in RUNS:
        for dataset in DATASETS:
            for style in STYLES:
                cell = result["analysis_1"][run][dataset][style]
                for method in METHODS:
                    record = cell["methods"].get(method)
                    if record is None:
                        continue
                    matched = record["oracle_matched"]
                    vals = [matched["targets"][f"{target:.2f}"]["wrong_reuse"] for target in TARGETS]
                    feasible = matched["feasible_para_reuse"]
                    lines.append(
                        f"| {run} | {dataset} | {style} | {method} | "
                        + " | ".join(fmt_pct(value) for value in vals)
                        + f" | {fmt_pct(matched['mean_wrong_50_90'])} | {fmt_pct(feasible[0])}–{fmt_pct(feasible[1])} |")
    lines.extend([
        "",
        "A missing cascade value means that the fixed calibration-fitted NLI band makes that exact test utility unattainable by changing only the judge threshold. The 50–90% mean is omitted unless every one-point target in that range is feasible.",
        "",
        "## Full-pipeline bootstrap",
        "",
        "Differences are cascade minus the calibration-selected best of NLI and judge. Negative values favor the cascade. Calibration, comparator selection, and test clusters are resampled in every replicate (1,000 replicates, seed 0).",
        "",
        "| Run | Dataset | Style | Selected single | Point diff (pp) | Bootstrap median (pp) | 95% interval (pp) | Cascade wins | NLI / judge selections | Valid / infeasible |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for run in RUNS:
        for dataset in DATASETS:
            for style in STYLES:
                record = result["analysis_2"][run][dataset][style]
                boot = record["bootstrap"]
                ci = boot["difference_ci95"]
                counts = boot["selected_single_counts"]
                lines.append(
                    f"| {run} | {dataset} | {style} | {record['selected_single']} | "
                    f"{fmt_points(boot['point_difference'])} | {fmt_points(boot['median_difference'])} | "
                    f"[{fmt_points(ci[0])}, {fmt_points(ci[1])}] | {fmt_pct(boot['cascade_win_fraction'], 1)} | "
                    f"{counts.get('nli', 0)} / {counts.get('judge', 0)} | "
                    f"{boot['valid_replicates']} / {boot['infeasible_replicates']} |")

    resolved = []
    unresolved = []
    for run in RUNS:
        for dataset in DATASETS:
            for style in STYLES:
                boot = result["analysis_2"][run][dataset][style]["bootstrap"]
                label = f"{run} {dataset} {style}"
                (resolved if boot["difference_ci95"][1] < 0 else unresolved).append(label)
    lines.extend([
        "",
        "## Findings",
        "",
        f"- Full-pipeline intervals favor the cascade in {len(resolved)} of 12 cells: " + ", ".join(resolved) + ".",
        f"- The cascade advantage is unresolved in {len(unresolved)} cells: " + (", ".join(unresolved) if unresolved else "none") + ".",
        "- Exact utility matching removes coverage as an explanation for differences among feasible cells. Cascade curve summaries remain unavailable where its calibration-fixed NLI band cannot span the full 50–90% test-utility range.",
        "- Run-1 cosine comparisons cannot be completed from the supplied score archives; generating them would violate the no-new-inference constraint.",
        "",
    ])
    return "\n".join(lines)


def tex_method(method):
    return {
        "cosine_minilm": "MiniLM cosine",
        "cosine_bge_small": "BGE-small cosine",
        "cosine_bge_large": "BGE-large cosine",
        "cosine_qwen06": "Qwen-0.6B cosine",
        "nli": "NLI",
        "judge": "Qwen judge",
        "cascade": "Cascade",
    }[method]


def tex_style(style):
    return {"clean": "Clean", "K": "\\K", "KT": "\\KT"}[style]


def render_tex(result):
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Oracle matched-utility diagnostic. Wrong reuse (\\%) at exactly 70\\% held-out test paraphrase reuse. Thresholds use test paraphrases only; lower is better. Dashes denote unavailable run-1 cosine scores or an unattainable utility under the calibration-fixed cascade NLI band.}",
        "\\label{tab:round2-matched}",
        "\\small",
        "\\begin{tabular}{lllrrr}",
        "\\toprule",
        "Run & Dataset & Method & Clean & \\K & \\KT \\\\",
        "\\midrule",
    ]
    for run in RUNS:
        for dataset in DATASETS:
            for method in METHODS:
                values = []
                for style in STYLES:
                    record = result["analysis_1"][run][dataset][style]["methods"].get(method)
                    value = None if record is None else record["oracle_matched"]["targets"]["0.70"]["wrong_reuse"]
                    values.append("--" if value is None else f"{100 * value:.2f}")
                lines.append(f"{run} & {dataset} & {tex_method(method)} & " + " & ".join(values) + " \\\\")
            lines.append("\\addlinespace")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Full-pipeline cluster bootstrap of cascade minus the calibration-selected best single checker (NLI or judge), in wrong-reuse percentage points. Negative differences favor the cascade. Each replicate recalibrates all methods (1,000 replicates; seed 0).}",
        "\\label{tab:round2-bootstrap}",
        "\\small",
        "\\begin{tabular}{lllrrrr}",
        "\\toprule",
        "Run & Dataset & Style & Point & Median & 95\\% interval & Cascade wins (\\%) \\\\",
        "\\midrule",
    ])
    for run in RUNS:
        for dataset in DATASETS:
            for style in STYLES:
                boot = result["analysis_2"][run][dataset][style]["bootstrap"]
                ci = boot["difference_ci95"]
                lines.append(
                    f"{run} & {dataset} & {tex_style(style)} & {100 * boot['point_difference']:.2f} & "
                    f"{100 * boot['median_difference']:.2f} & [{100 * ci[0]:.2f}, {100 * ci[1]:.2f}] & "
                    f"{100 * boot['cascade_win_fraction']:.1f} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    archives = score_archives()
    result = {
        "protocol": "PREREG.md",
        "seed": SEED,
        "main_table_bootstraps": MAIN_BOOTSTRAPS,
        "full_pipeline_bootstraps": PIPELINE_BOOTSTRAPS,
        "availability": {
            "run1_cosine": "unavailable: supplied arrays have run-2 lengths/order",
            "run2_cosine": "available",
        },
        "analysis_1": {},
        "analysis_2": {},
    }

    for run, run_dir in RUNS.items():
        result["analysis_1"][run] = {}
        result["analysis_2"][run] = {}
        for dataset in DATASETS:
            meta = load_meta(run_dir, dataset)
            para_test_indices = np.where(~meta["cal"] & meta["para"])[0]
            facet_test_indices = np.where(~meta["cal"] & ~meta["para"])[0]
            calibration_indices = np.where(meta["cal"])[0]
            para_bootstraps = fixed_cluster_bootstrap_indices(meta, "para")
            result["analysis_1"][run][dataset] = {}
            result["analysis_2"][run][dataset] = {}
            for style in STYLES:
                cell_scores = scores_for(archives, run, dataset, style)
                for name, values in cell_scores.items():
                    if len(values) != meta["n"]:
                        raise RuntimeError(f"score length mismatch: {run} {dataset} {style} {name}")
                cascade_parameters = calibrate_cascade(
                    cell_scores["nli"][calibration_indices],
                    cell_scores["judge"][calibration_indices],
                    meta["para"][calibration_indices],
                )
                if cascade_parameters is None:
                    raise RuntimeError(f"infeasible original cascade calibration: {run} {dataset} {style}")

                methods = {}
                for method in METHODS:
                    if method in COSINE_METHODS and run == "run1":
                        continue
                    if method == "cascade":
                        decisions, middle = apply_cascade(cell_scores["nli"], cell_scores["judge"], cascade_parameters)
                        threshold_record = [round(value, 8) for value in cascade_parameters]
                        feasible_range = [
                            float(np.mean(cell_scores["nli"][para_test_indices] >= cascade_parameters[1])),
                            float(np.mean(cell_scores["nli"][para_test_indices] >= cascade_parameters[0])),
                        ]
                    else:
                        threshold = single_threshold(cell_scores[method], meta["para"], calibration_indices)
                        decisions = cell_scores[method] >= threshold
                        middle = None
                        threshold_record = round(threshold, 8)
                        feasible_range = [0.0, 1.0]
                    para_reuse = float(np.mean(decisions[para_test_indices]))
                    wrong = float(np.mean(decisions[facet_test_indices]))
                    para_ci = source_ci(np.mean(decisions[indices]) for indices in para_bootstraps)
                    selected = {
                        "thresholds": threshold_record,
                        "test_para_reuse": round(para_reuse, 8),
                        "test_para_reuse_ci95": para_ci,
                        "test_wrong_reuse": round(wrong, 8),
                    }
                    if middle is not None:
                        selected["test_judge_call_share"] = round(float(np.mean(middle[~meta["cal"]])), 8)

                    target_records = {}
                    curve_values = []
                    curve_records = {}
                    for target in CURVE_TARGETS:
                        if method == "cascade":
                            weights, detail = exact_cascade_rule(
                                cell_scores["nli"], cell_scores["judge"], para_test_indices,
                                cascade_parameters, float(target))
                        else:
                            weights, detail = exact_single_rule(cell_scores[method], para_test_indices, float(target))
                        record = dict(detail)
                        if weights is None:
                            record["wrong_reuse"] = None
                            record["achieved_para_reuse"] = None
                        else:
                            record["wrong_reuse"] = round(float(np.mean(weights[facet_test_indices])), 8)
                            record["achieved_para_reuse"] = round(float(np.mean(weights[para_test_indices])), 8)
                            curve_values.append(record["wrong_reuse"])
                        curve_records[f"{target:.2f}"] = record
                    for target in TARGETS:
                        target_records[f"{target:.2f}"] = curve_records[f"{target:.2f}"]
                    methods[method] = {
                        "calibration_selected": selected,
                        "oracle_matched": {
                            "label": "oracle diagnostic; threshold chosen on held-out test paraphrases",
                            "targets": target_records,
                            "curve_50_90": curve_records,
                            "mean_wrong_50_90": round(float(np.mean(curve_values)), 8) if len(curve_values) == len(CURVE_TARGETS) else None,
                            "feasible_para_reuse": [round(value, 8) for value in feasible_range],
                        },
                    }

                result["analysis_1"][run][dataset][style] = {
                    "n_items": meta["n"],
                    "n_test_facet": len(facet_test_indices),
                    "n_test_para": len(para_test_indices),
                    "methods": methods,
                }

                comparator = choose_best_single(
                    cell_scores["nli"], cell_scores["judge"], meta["para"], calibration_indices)
                cascade_decisions, cascade_middle = apply_cascade(
                    cell_scores["nli"], cell_scores["judge"], cascade_parameters)
                point = float(np.mean(
                    cascade_decisions[facet_test_indices].astype(float)
                    - comparator["decisions"][facet_test_indices].astype(float)))
                paired = {
                    "selected_single": comparator["name"],
                    "selected_single_threshold": round(comparator["threshold"], 8),
                    "calibration_wrong_by_single": {
                        name: round(value, 8) for name, value in comparator["calibration_wrong"].items()
                    },
                    "selected_single_test_wrong": round(float(np.mean(comparator["decisions"][facet_test_indices])), 8),
                    "cascade_test_wrong": round(float(np.mean(cascade_decisions[facet_test_indices])), 8),
                    "cascade_thresholds": [round(value, 8) for value in cascade_parameters],
                    "cascade_test_judge_call_share": round(float(np.mean(cascade_middle[~meta["cal"]])), 8),
                }
                paired["bootstrap"] = full_pipeline_bootstrap(
                    cell_scores["nli"], cell_scores["judge"], meta, point)
                result["analysis_2"][run][dataset][style] = paired

    with (HERE / "results.json").open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    (HERE / "RESULT.md").write_text(render_markdown(result), encoding="utf-8")
    (HERE / "appendix_round2.tex").write_text(render_tex(result), encoding="utf-8")


if __name__ == "__main__":
    main()
