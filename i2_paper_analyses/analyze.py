#!/usr/bin/env python3
"""Reviewer-requested analyses fixed in PREREG.md; CPU-only and score-only."""
from __future__ import annotations

import collections
import json
import math
import random
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = {"run1": ROOT / "i2_cascade_fresh", "run2": ROOT / "i2_rewrite_cascade"}
DATASETS = ("asqa", "ambig")
STYLES = ("clean", "K", "KT")
MESSY = ("K", "KT")
QGRID = np.linspace(0, 100, 41)
BOOTSTRAPS = 2000
BUDGET = 0.20


def read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def load_meta(run_dir: Path, ds: str):
    base = run_dir / "data" / ds
    entries = {row["eid"]: row for row in read_json(base / "entries.json")}
    items = [("facet", row["stored"]) for row in read_json(base / "facet_pairs.json")]
    for row in read_json(base / "paraphrases.json"):
        items.extend(("para", row["eid"]) for _ in row["paras"])
    para = np.asarray([kind == "para" for kind, _ in items], dtype=bool)
    cal = np.asarray([entries[eid]["split"] == "calib" for _, eid in items], dtype=bool)
    aid = np.asarray([str(entries[eid]["aid"]) for _, eid in items], dtype=object)
    return {"entries": entries, "items": items, "para": para, "cal": cal, "aid": aid, "n": len(items)}


def group_indices(meta, calibration: bool, kind: str | None = None):
    mask = meta["cal"] if calibration else ~meta["cal"]
    if kind == "facet":
        mask = mask & ~meta["para"]
    elif kind == "para":
        mask = mask & meta["para"]
    groups = collections.defaultdict(list)
    for index in np.where(mask)[0]:
        groups[str(meta["aid"][index])].append(int(index))
    return {key: np.asarray(value, dtype=np.int64) for key, value in groups.items()}


def bootstrap_indices(meta, kind: str, seed: int = 0):
    groups = group_indices(meta, False, kind)
    keys = sorted(groups)
    rng = random.Random(seed)
    return [np.concatenate([groups[rng.choice(keys)] for _ in keys]) for _ in range(BOOTSTRAPS)]


def ci(values):
    ordered = sorted(float(value) for value in values)
    if len(ordered) < 1950:
        if not ordered:
            return None
        lo = int(math.floor(0.025 * (len(ordered) - 1)))
        hi = int(math.ceil(0.975 * (len(ordered) - 1)))
        return [round(ordered[lo], 6), round(ordered[hi], 6)]
    return [round(ordered[50], 6), round(ordered[1949], 6)]


def single_threshold(scores, para, calibration_mask):
    values = sorted(scores[calibration_mask & para], reverse=True)
    if not values:
        raise RuntimeError("empty calibration paraphrase set")
    return float(values[math.ceil(0.70 * len(values)) - 1])


def calibrate_cascade(nli, judge, para, calibration_mask):
    n = np.asarray(nli[calibration_mask], dtype=float)
    j = np.asarray(judge[calibration_mask], dtype=float)
    p = np.asarray(para[calibration_mask], dtype=bool)
    qn, qj = np.percentile(n, QGRID), np.percentile(j, QGRID)
    best = None
    for lo in qn:
        for hi in qn[qn >= lo]:
            middle = (n >= lo) & (n < hi)
            calls = float(np.mean(middle))
            if calls > BUDGET + 1e-9:
                continue
            high = n >= hi
            for tj in qj:
                reuse = high | (middle & (j >= tj))
                para_reuse = float(np.mean(reuse[p]))
                if para_reuse < 0.70:
                    continue
                key = (float(np.mean(reuse[~p])), calls, -para_reuse)
                if best is None or key < best[0]:
                    best = (key, (float(lo), float(hi), float(tj)))
    return None if best is None else best[1]


def apply_cascade(nli, judge, parameters):
    lo, hi, tj = parameters
    middle = (nli >= lo) & (nli < hi)
    return (nli >= hi) | (middle & (judge >= tj)), middle


def metric(decisions, indices):
    return float(np.mean(np.asarray(decisions)[indices]))


def summarize(decisions, meta, wrong_boots, para_boots, middle=None):
    test = ~meta["cal"]
    wrong_mask = test & ~meta["para"]
    para_mask = test & meta["para"]
    record = {
        "wrong": round(float(np.mean(decisions[wrong_mask])), 6),
        "wrong_ci95": ci(metric(decisions, indices) for indices in wrong_boots),
        "para_reuse": round(float(np.mean(decisions[para_mask])), 6),
        "para_reuse_ci95": ci(metric(decisions, indices) for indices in para_boots),
    }
    if middle is not None:
        record["judge_calls"] = round(float(np.mean(middle[test])), 6)
    return record


def score_sources_run2():
    cosine_small = np.load(ROOT / "i2_baselines" / "scores_cosine.npz", allow_pickle=False)
    cosine_large = np.load(ROOT / "i2_robustness" / "scores_embed.npz", allow_pickle=False)
    source = RUNS["run2"]
    nli = np.load(source / "scores_nli.npz", allow_pickle=False)
    judge = np.load(source / "scores_judge.npz", allow_pickle=False)
    return {
        "cosine_minilm": (cosine_small, "minilm"),
        "cosine_bge_small": (cosine_small, "bge_small"),
        "cosine_bge_large": (cosine_large, "bge_large"),
        "cosine_qwen06": (cosine_large, "qwen06"),
        "nli": (nli, None),
        "judge_qwen": (judge, None),
    }


def get_score(source, method, ds, style):
    archive, prefix = source
    key = f"{prefix}_{ds}_{style}" if prefix else f"{ds}_{style}"
    return archive[key].astype(float)


def analysis_fixed_vs_retuned():
    sources = score_sources_run2()
    output = {}
    for ds in DATASETS:
        meta = load_meta(RUNS["run2"], ds)
        wrong_boots = bootstrap_indices(meta, "facet")
        para_boots = bootstrap_indices(meta, "para")
        output[ds] = {}
        for style in MESSY:
            cell = {"singles": {}, "cascade": {}}
            for name, source in sources.items():
                clean_scores = get_score(source, name, ds, "clean")
                style_scores = get_score(source, name, ds, style)
                for calibration, calibration_scores in (("clean_fixed", clean_scores), ("style_retuned", style_scores)):
                    threshold = single_threshold(calibration_scores, meta["para"], meta["cal"])
                    reuse = style_scores >= threshold
                    cell["singles"].setdefault(name, {})[calibration] = dict(
                        summarize(reuse, meta, wrong_boots, para_boots), threshold=round(threshold, 8))
            nli_archive, _ = sources["nli"]
            judge_archive, _ = sources["judge_qwen"]
            nli_style = nli_archive[f"{ds}_{style}"].astype(float)
            judge_style = judge_archive[f"{ds}_{style}"].astype(float)
            for calibration in ("clean_fixed", "style_retuned"):
                fit_style = "clean" if calibration == "clean_fixed" else style
                parameters = calibrate_cascade(
                    nli_archive[f"{ds}_{fit_style}"].astype(float),
                    judge_archive[f"{ds}_{fit_style}"].astype(float), meta["para"], meta["cal"])
                if parameters is None:
                    cell["cascade"][calibration] = {"status": "infeasible"}
                else:
                    reuse, middle = apply_cascade(nli_style, judge_style, parameters)
                    cell["cascade"][calibration] = dict(
                        summarize(reuse, meta, wrong_boots, para_boots, middle),
                        thresholds=[round(value, 8) for value in parameters])
            output[ds][style] = cell
    return output


def choose_single(nli, judge, meta, calibration_indices=None):
    if calibration_indices is None:
        mask = meta["cal"]
        threshold_nli = single_threshold(nli, meta["para"], mask)
        threshold_judge = single_threshold(judge, meta["para"], mask)
        calib_indices = np.where(mask)[0]
        para_cal = meta["para"][calib_indices]
    else:
        calib_indices = np.asarray(calibration_indices, dtype=np.int64)
        para_cal = meta["para"][calib_indices]
        local_mask = np.ones(len(calib_indices), dtype=bool)
        threshold_nli = single_threshold(nli[calib_indices], para_cal, local_mask)
        threshold_judge = single_threshold(judge[calib_indices], para_cal, local_mask)
    records = []
    for order, (name, scores, threshold) in enumerate((("nli", nli, threshold_nli), ("judge", judge, threshold_judge))):
        reuse = scores >= threshold
        calibration_wrong = float(np.mean(reuse[calib_indices][~para_cal]))
        records.append((calibration_wrong, order, name, reuse, threshold))
    _, _, name, reuse, threshold = min(records, key=lambda row: (row[0], row[1]))
    return name, reuse, threshold, {row[2]: round(row[0], 8) for row in records}


def full_pipeline_bootstrap(nli, judge, meta):
    calibration_groups = group_indices(meta, True)
    test_groups = group_indices(meta, False, "facet")
    calibration_keys = sorted(calibration_groups)
    test_keys = sorted(test_groups)
    rng = random.Random(0)
    differences = []
    selected = collections.Counter()
    infeasible = 0
    for _ in range(BOOTSTRAPS):
        calibration_indices = np.concatenate(
            [calibration_groups[rng.choice(calibration_keys)] for _ in calibration_keys])
        test_indices = np.concatenate([test_groups[rng.choice(test_keys)] for _ in test_keys])
        name, single_reuse, _, _ = choose_single(nli, judge, meta, calibration_indices)
        selected[name] += 1
        local_para = meta["para"][calibration_indices]
        local_mask = np.ones(len(calibration_indices), dtype=bool)
        parameters = calibrate_cascade(
            nli[calibration_indices], judge[calibration_indices], local_para, local_mask)
        if parameters is None:
            infeasible += 1
            continue
        cascade_reuse, _ = apply_cascade(nli, judge, parameters)
        differences.append(float(np.mean(cascade_reuse[test_indices].astype(float) - single_reuse[test_indices].astype(float))))
    return {
        "difference_ci95": ci(differences),
        "valid_replicates": len(differences),
        "infeasible_replicates": infeasible,
        "selected_single_counts": dict(selected),
    }


def analysis_paired():
    output = {}
    for run_name, run_dir in RUNS.items():
        nli_archive = np.load(run_dir / "scores_nli.npz", allow_pickle=False)
        judge_archive = np.load(run_dir / "scores_judge.npz", allow_pickle=False)
        output[run_name] = {}
        for ds in DATASETS:
            meta = load_meta(run_dir, ds)
            boots = bootstrap_indices(meta, "facet")
            output[run_name][ds] = {}
            for style in STYLES:
                nli = nli_archive[f"{ds}_{style}"].astype(float)
                judge = judge_archive[f"{ds}_{style}"].astype(float)
                selected_name, selected_reuse, selected_threshold, calibration_wrong = choose_single(nli, judge, meta)
                parameters = calibrate_cascade(nli, judge, meta["para"], meta["cal"])
                cascade_reuse, middle = apply_cascade(nli, judge, parameters)
                test_facet = ~meta["cal"] & ~meta["para"]
                point = float(np.mean(cascade_reuse[test_facet].astype(float) - selected_reuse[test_facet].astype(float)))
                record = {
                    "selected_single": selected_name,
                    "single_threshold": round(selected_threshold, 8),
                    "calibration_wrong_by_single": calibration_wrong,
                    "single_test_wrong": round(float(np.mean(selected_reuse[test_facet])), 6),
                    "cascade_test_wrong": round(float(np.mean(cascade_reuse[test_facet])), 6),
                    "cascade_minus_single": round(point, 6),
                    "paired_ci95": ci(
                        np.mean(cascade_reuse[index].astype(float) - selected_reuse[index].astype(float))
                        for index in boots),
                    "cascade_judge_calls": round(float(np.mean(middle[~meta["cal"]])), 6),
                    "cascade_thresholds": [round(value, 8) for value in parameters],
                }
                if ds == "asqa" and style == "KT":
                    record["full_pipeline_bootstrap"] = full_pipeline_bootstrap(nli, judge, meta)
                output[run_name][ds][style] = record
    return output


def analysis_main_table(a1):
    robust = read_json(ROOT / "i2_robustness" / "results.json")
    rows = []
    methods = ("cosine_minilm", "cosine_bge_small", "cosine_qwen06", "cosine_bge_large")
    for ds in DATASETS:
        for style in STYLES:
            if style == "clean":
                # A1 intentionally contains only messy styles; reconstruct clean singles and cascade here.
                meta = load_meta(RUNS["run2"], ds)
                wrong_boots = bootstrap_indices(meta, "facet")
                para_boots = bootstrap_indices(meta, "para")
                sources = score_sources_run2()
                records = {}
                for method, source in sources.items():
                    scores = get_score(source, method, ds, style)
                    threshold = single_threshold(scores, meta["para"], meta["cal"])
                    records[method] = summarize(scores >= threshold, meta, wrong_boots, para_boots)
                nli = get_score(sources["nli"], "nli", ds, style)
                judge = get_score(sources["judge_qwen"], "judge_qwen", ds, style)
                parameters = calibrate_cascade(nli, judge, meta["para"], meta["cal"])
                reuse, middle = apply_cascade(nli, judge, parameters)
                records["cascade_qwen"] = summarize(reuse, meta, wrong_boots, para_boots, middle)
            else:
                records = {method: a1[ds][style]["singles"][method]["style_retuned"] for method in methods}
                records["nli"] = a1[ds][style]["singles"]["nli"]["style_retuned"]
                records["judge_qwen"] = a1[ds][style]["singles"]["judge_qwen"]["style_retuned"]
                records["cascade_qwen"] = a1[ds][style]["cascade"]["style_retuned"]
            for method in methods:
                rows.append({"dataset": ds, "style": style, "method": method,
                             "para_reuse": records[method]["para_reuse"], "judge_call_share": 0.0})
            grounded = robust["s3"]["cells"].get(style) if ds == "asqa" else None
            if grounded and "groundedcache_nli" in grounded:
                rows.append({"dataset": ds, "style": style, "method": "groundedcache_nli",
                             "para_reuse": grounded["groundedcache_nli"]["para_reuse"], "judge_call_share": 0.0})
            rows.extend([
                {"dataset": ds, "style": style, "method": "nli", "para_reuse": records["nli"]["para_reuse"], "judge_call_share": 0.0},
                {"dataset": ds, "style": style, "method": "judge_qwen", "para_reuse": records["judge_qwen"]["para_reuse"], "judge_call_share": 1.0},
                {"dataset": ds, "style": style, "method": "cascade_qwen", "para_reuse": records["cascade_qwen"]["para_reuse"], "judge_call_share": records["cascade_qwen"]["judge_calls"]},
            ])
            phi_cell = robust["s7b"]["cells"][ds][style]
            if "phi" in phi_cell:
                rows.extend([
                    {"dataset": ds, "style": style, "method": "judge_phi", "para_reuse": phi_cell["phi"]["para_reuse"], "judge_call_share": 1.0},
                    {"dataset": ds, "style": style, "method": "cascade_phi", "para_reuse": phi_cell["cascade"]["para_reuse"], "judge_call_share": phi_cell["cascade"]["judge_calls"]},
                ])
        kr = robust["s1"]["cells"][ds]
        rows.extend([
            {"dataset": ds, "style": "KR", "method": "nli", "para_reuse": kr["singles"]["nli"]["para_reuse"], "judge_call_share": 0.0},
            {"dataset": ds, "style": "KR", "method": "judge_qwen", "para_reuse": kr["singles"]["qwen"]["para_reuse"], "judge_call_share": 1.0},
            {"dataset": ds, "style": "KR", "method": "judge_phi", "para_reuse": kr["singles"]["phi"]["para_reuse"], "judge_call_share": 1.0},
            {"dataset": ds, "style": "KR", "method": "cascade_qwen", "para_reuse": kr["cascades"]["qwen"]["para_reuse"], "judge_call_share": kr["cascades"]["qwen"]["judge_calls"]},
            {"dataset": ds, "style": "KR", "method": "cascade_phi", "para_reuse": kr["cascades"]["phi"]["para_reuse"], "judge_call_share": kr["cascades"]["phi"]["judge_calls"]},
        ])
    return rows


def main():
    a1 = analysis_fixed_vs_retuned()
    a2 = analysis_paired()
    result = {
        "protocol": "PREREG.md",
        "analysis_1_fixed_vs_retuned": a1,
        "analysis_2_paired": a2,
        "analysis_3_main_table_audit": analysis_main_table(a1),
        "analysis_4_cache_simulation": {"status": "pending"},
    }
    with (HERE / "results.json").open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
