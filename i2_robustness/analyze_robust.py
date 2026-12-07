#!/usr/bin/env python3
"""Locked analysis for the outputs produced by box_robust.py; see PREREG.md."""
from __future__ import annotations

import collections
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DATASETS = ("asqa", "ambig")
STYLES = ("clean", "K", "KT")
EMBEDDERS = ("qwen06", "bge_large")
QGRID = np.linspace(0, 100, 41)


def read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def load_meta(ds: str):
    base = ROOT / "data" / ds
    entries = {row["eid"]: row for row in read_json(base / "entries.json")}
    items = []
    for pair in read_json(base / "facet_pairs.json"):
        items.append(("facet", pair["stored"]))
    for row in read_json(base / "paraphrases.json"):
        items.extend(("para", row["eid"]) for _ in row["paras"])
    para = np.asarray([kind == "para" for kind, _ in items])
    cal = np.asarray([entries[stored]["split"] == "calib" for _, stored in items])
    aid = np.asarray([entries[stored]["aid"] for _, stored in items], dtype=object)
    grouped = collections.defaultdict(list)
    for index in np.where(~cal & ~para)[0]:
        grouped[str(aid[index])].append(index)
    groups = sorted(grouped)
    rng = random.Random(0)
    boots = [np.concatenate([grouped[rng.choice(groups)] for _ in groups]) for _ in range(2000)]
    return {"para": para, "cal": cal, "aid": aid, "boots": boots, "n": len(items)}


def ci(values):
    ordered = sorted(float(value) for value in values)
    return [round(ordered[50], 4), round(ordered[1949], 4)]


def threshold(scores, meta):
    values = sorted(scores[meta["cal"] & meta["para"]], reverse=True)
    if not values:
        raise RuntimeError("empty calibration paraphrase set")
    return float(values[math.ceil(0.70 * len(values)) - 1])


def decisions_single(scores, meta):
    selected = threshold(scores, meta)
    return scores >= selected, selected


def summary(decisions, meta, middle=None):
    test = ~meta["cal"]
    record = {
        "wrong": round(float(np.mean(decisions[test & ~meta["para"]])), 4),
        "ci95": ci(np.mean(decisions[index]) for index in meta["boots"]),
        "para_reuse": round(float(np.mean(decisions[test & meta["para"]])), 4),
    }
    if middle is not None:
        record["judge_calls"] = round(float(np.mean(middle[test])), 4)
    return record


def paired_ci(first, second, meta):
    return ci(np.mean(first[index].astype(float) - second[index].astype(float)) for index in meta["boots"])


def calibrate_cascade(nli, judge, meta):
    mask = meta["cal"]
    n, j, para = nli[mask], judge[mask], meta["para"][mask]
    qn = np.unique(np.percentile(n, QGRID))
    qj = np.unique(np.percentile(j, QGRID))
    best = None
    for lo in qn:
        for hi in qn[qn >= lo]:
            middle = (n >= lo) & (n < hi)
            calls = float(np.mean(middle))
            if calls > 0.20 + 1e-9:
                continue
            for tj in qj:
                reuse = (n >= hi) | (middle & (j >= tj))
                para_reuse = float(np.mean(reuse[para]))
                if para_reuse < 0.70:
                    continue
                key = (float(np.mean(reuse[~para])), calls, -para_reuse)
                if best is None or key < best[0]:
                    best = (key, (float(lo), float(hi), float(tj)))
    return None if best is None else best[1]


def apply_cascade(nli, judge, parameters):
    lo, hi, tj = parameters
    middle = (nli >= lo) & (nli < hi)
    return (nli >= hi) | (middle & (judge >= tj)), middle


def calibrate_grounded(g1, g2, g4, meta):
    mask = meta["cal"]
    para = meta["para"][mask]
    grids = [np.unique(np.percentile(scores[mask], QGRID)) for scores in (g1, g2, g4)]
    best = None
    for t1 in grids[0]:
        pass1 = g1[mask] >= t1
        for t2 in grids[1]:
            pass12 = pass1 & (g2[mask] >= t2)
            for t4 in grids[2]:
                reuse = pass12 & (g4[mask] >= t4)
                para_reuse = float(np.mean(reuse[para]))
                if para_reuse < 0.70:
                    continue
                key = (float(np.mean(reuse[~para])), -para_reuse,
                       -float(t1), -float(t2), -float(t4))
                if best is None or key < best[0]:
                    best = (key, (float(t1), float(t2), float(t4)))
    if best is None:
        return None
    t1, t2, t4 = best[1]
    return best[1], (g1 >= t1) & (g2 >= t2) & (g4 >= t4)


def ratio(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def fmt_rate(record):
    low, high = record["ci95"]
    return f"{100 * record['wrong']:.2f}% [{100 * low:.2f}, {100 * high:.2f}]"


def analyze():
    embed = np.load(ROOT / "scores_embed.npz", allow_pickle=False)
    existing_nli = np.load(ROOT / "scores_nli_existing.npz", allow_pickle=False)
    existing_qwen = np.load(ROOT / "scores_judge_existing.npz", allow_pickle=False)
    existing_cosine = np.load(ROOT / "scores_cosine_existing.npz", allow_pickle=False)
    phi = np.load(ROOT / "scores_phi.npz", allow_pickle=False)
    qwen_kr = np.load(ROOT / "scores_qwen_kr.npz", allow_pickle=False)
    new_nli = np.load(ROOT / "scores_nli_new.npz", allow_pickle=False)
    overlap = np.load(ROOT / "scores_grounded_overlap.npz", allow_pickle=False)
    noise = np.load(ROOT / "noise_kr.npz", allow_pickle=False)
    meta = {ds: load_meta(ds) for ds in DATASETS}
    for ds in DATASETS:
        expected = meta[ds]["n"]
        required = [existing_nli[f"{ds}_clean"], existing_qwen[f"{ds}_clean"],
                    phi[f"{ds}_clean"], new_nli[f"{ds}_KR"], noise[f"{ds}_changed"]]
        if any(len(values) != expected for values in required):
            raise RuntimeError(f"item-order length mismatch for {ds}")

    result = {
        "protocol": "PREREG.md",
        "s7a": {"cells": {}, "gap_decisions": {}},
        "s7b": {"cells": {}},
        "s1": {"cells": {}, "changed_share": {}},
        "s3": {"cells": {}},
        "provenance": {
            "misspellings": read_json(ROOT / "misspellings_provenance.json"),
            "timings": {name: read_json(ROOT / f"timing_{name}.json")
                        for name in ("embeddings", "phi", "qwen_kr", "nli")},
        },
    }

    s7a_passes = []
    for model in EMBEDDERS:
        result["s7a"]["cells"][model] = {}
        result["s7a"]["gap_decisions"][model] = {}
        for ds in DATASETS:
            m = meta[ds]
            result["s7a"]["cells"][model][ds] = {}
            for style in STYLES:
                scores = embed[f"{model}_{ds}_{style}"].astype(float)
                reuse, selected = decisions_single(scores, m)
                result["s7a"]["cells"][model][ds][style] = dict(
                    summary(reuse, m), threshold=round(selected, 6))
            clean = result["s7a"]["cells"][model][ds]["clean"]
            clean_threshold = clean["threshold"]
            clean_scores = embed[f"{model}_{ds}_clean"].astype(float)
            clean_decisions = clean_scores >= clean_threshold
            test_facet = ~m["cal"] & ~m["para"]
            fresh_wrong_exact = float(np.mean(clean_decisions[test_facet]))
            cliffs_para = embed[f"{model}_cliffs_para"].astype(float)
            cliffs_n1 = embed[f"{model}_cliffs_n1"].astype(float)
            cliffs_para_reuse = float(np.mean(cliffs_para >= clean_threshold))
            cliffs_wrong = float(np.mean(cliffs_n1 >= clean_threshold))
            gap = ratio(fresh_wrong_exact, cliffs_wrong)
            below = gap is not None and gap < 2.0
            result["s7a"]["gap_decisions"][model][ds] = {
                "fresh_wrong": clean["wrong"],
                "cliffs_n1_wrong": round(cliffs_wrong, 6),
                "cliffs_paraphrase_reuse": round(cliffs_para_reuse, 6),
                "gap": gap,
                "below_2x": below,
            }
            s7a_passes.append(below)
    result["s7a"]["overall_below_2x"] = all(s7a_passes)

    s7b_passes = []
    for ds in DATASETS:
        m = meta[ds]
        result["s7b"]["cells"][ds] = {}
        for style in STYLES:
            nli = existing_nli[f"{ds}_{style}"].astype(float)
            judge = phi[f"{ds}_{style}"].astype(float)
            nli_reuse, nli_threshold = decisions_single(nli, m)
            judge_reuse, judge_threshold = decisions_single(judge, m)
            parameters = calibrate_cascade(nli, judge, m)
            if parameters is None:
                record = {"status": "infeasible", "lower_than_both": False}
            else:
                cascade, middle = apply_cascade(nli, judge, parameters)
                nli_diff = paired_ci(nli_reuse, cascade, m)
                judge_diff = paired_ci(judge_reuse, cascade, m)
                lower = nli_diff[0] > 0 and judge_diff[0] > 0
                record = {
                    "nli": dict(summary(nli_reuse, m), threshold=round(nli_threshold, 6)),
                    "phi": dict(summary(judge_reuse, m), threshold=round(judge_threshold, 6)),
                    "cascade": dict(summary(cascade, m, middle),
                                    thresholds=[round(value, 6) for value in parameters]),
                    "paired_nli_minus_cascade_ci95": nli_diff,
                    "paired_phi_minus_cascade_ci95": judge_diff,
                    "lower_than_both": lower,
                }
            result["s7b"]["cells"][ds][style] = record
            s7b_passes.append(record["lower_than_both"])
    result["s7b"]["overall_lower_than_both"] = all(s7b_passes)

    for ds in DATASETS:
        m = meta[ds]
        changed = noise[f"{ds}_changed"].astype(bool)
        masks = {
            "all": np.ones(m["n"], dtype=bool),
            "calibration_paraphrase": m["cal"] & m["para"],
            "test_paraphrase": ~m["cal"] & m["para"],
            "calibration_facet": m["cal"] & ~m["para"],
            "test_facet": ~m["cal"] & ~m["para"],
        }
        result["s1"]["changed_share"][ds] = {
            name: round(float(np.mean(changed[mask])), 6) for name, mask in masks.items()
        }
        nli = new_nli[f"{ds}_KR"].astype(float)
        qwen = qwen_kr[f"{ds}_KR"].astype(float)
        phi_kr = phi[f"{ds}_KR"].astype(float)
        scores_by_name = {"nli": nli, "qwen": qwen, "phi": phi_kr}
        decisions = {}
        cell = {"singles": {}, "cascades": {}}
        for name, scores in scores_by_name.items():
            reuse, selected = decisions_single(scores, m)
            decisions[name] = reuse
            cell["singles"][name] = dict(summary(reuse, m), threshold=round(selected, 6))
        for name, judge in (("qwen", qwen), ("phi", phi_kr)):
            parameters = calibrate_cascade(nli, judge, m)
            if parameters is None:
                cell["cascades"][name] = {"status": "infeasible"}
            else:
                reuse, middle = apply_cascade(nli, judge, parameters)
                cell["cascades"][name] = dict(summary(reuse, m, middle),
                                                thresholds=[round(value, 6) for value in parameters])
        kr_wrong = cell["singles"]["nli"]["wrong"]
        reference = {}
        reference_decisions = {}
        for style in ("K", "KT"):
            scores = existing_nli[f"{ds}_{style}"].astype(float)
            reuse, selected = decisions_single(scores, m)
            reference_decisions[style] = reuse
            reference[style] = dict(summary(reuse, m), threshold=round(selected, 6),
                                    paired_kr_minus_reference_ci95=paired_ci(decisions["nli"], reuse, m))
        low = min(reference["K"]["wrong"], reference["KT"]["wrong"])
        high = max(reference["K"]["wrong"], reference["KT"]["wrong"])
        category = "below" if kr_wrong < low else "above" if kr_wrong > high else "inside"
        cell["nli_reference"] = reference
        cell["nli_KR_vs_K_KT_range"] = category
        result["s1"]["cells"][ds] = cell

    s3_passes = []
    m = meta["asqa"]
    for style in STYLES:
        g1 = existing_cosine[f"minilm_asqa_{style}"].astype(float)
        g2 = overlap[f"asqa_{style}_overlap"].astype(float)
        g4 = new_nli[f"asqa_{style}_support"].astype(float)
        selected = calibrate_grounded(g1, g2, g4, m)
        nli = existing_nli[f"asqa_{style}"].astype(float)
        qwen = existing_qwen[f"asqa_{style}"].astype(float)
        cascade_parameters = calibrate_cascade(nli, qwen, m)
        cascade, middle = apply_cascade(nli, qwen, cascade_parameters)
        if selected is None:
            record = {"status": "infeasible", "beats_cascade": False}
        else:
            parameters, grounded = selected
            difference = paired_ci(grounded, cascade, m)
            beats = difference[1] < 0
            record = {
                "groundedcache_nli": dict(summary(grounded, m),
                                          thresholds=[round(value, 6) for value in parameters]),
                "cascade": dict(summary(cascade, m, middle),
                                thresholds=[round(value, 6) for value in cascade_parameters]),
                "paired_grounded_minus_cascade_ci95": difference,
                "beats_cascade": beats,
            }
        result["s3"]["cells"][style] = record
        s3_passes.append(record["beats_cascade"])
    result["s3"]["overall_beats_cascade"] = all(s3_passes)

    with (ROOT / "results.json").open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    write_markdown(result)


def write_markdown(result):
    lines = [
        "# Robustness experiments",
        "",
        "Wrong reuse is measured on held-out wrong-meaning pairs at an operating point calibrated to 70% paraphrase reuse. Lower is better. Intervals are the preregistered 95% `aid`-cluster bootstrap intervals.",
        "",
        "## S7a: stronger plain-cache embedders",
        "",
        "| Model | Dataset | Condition | Wrong reuse [95% CI] | Test paraphrase reuse | Threshold |",
        "|---|---|---|---:|---:|---:|",
    ]
    for model in EMBEDDERS:
        for ds in DATASETS:
            for style in STYLES:
                record = result["s7a"]["cells"][model][ds][style]
                lines.append(f"| {model} | {ds} | {style} | {fmt_rate(record)} | {100 * record['para_reuse']:.2f}% | {record['threshold']:.6f} |")
    lines.extend(["", "| Model | Dataset | Fresh/Cliffs N1 gap | Below 2× |", "|---|---|---:|---|"])
    for model in EMBEDDERS:
        for ds in DATASETS:
            record = result["s7a"]["gap_decisions"][model][ds]
            gap = "undefined" if record["gap"] is None else f"{record['gap']:.2f}×"
            lines.append(f"| {model} | {ds} | {gap} | {'YES' if record['below_2x'] else 'NO'} |")
    lines.extend(["", f"**S7a overall: {'YES' if result['s7a']['overall_below_2x'] else 'NO'}.**", "",
                  "## S7b: independent Phi judge", "",
                  "| Dataset | Condition | NLI wrong | Phi wrong | Cascade wrong | NLI−cascade CI | Phi−cascade CI | Lower than both |",
                  "|---|---|---:|---:|---:|---:|---:|---|"])
    for ds in DATASETS:
        for style in STYLES:
            record = result["s7b"]["cells"][ds][style]
            if record.get("status"):
                lines.append(f"| {ds} | {style} | — | — | infeasible | — | — | NO |")
            else:
                lines.append(f"| {ds} | {style} | {fmt_rate(record['nli'])} | {fmt_rate(record['phi'])} | {fmt_rate(record['cascade'])} | {record['paired_nli_minus_cascade_ci95']} | {record['paired_phi_minus_cascade_ci95']} | {'YES' if record['lower_than_both'] else 'NO'} |")
    lines.extend(["", f"**S7b overall: {'YES' if result['s7b']['overall_lower_than_both'] else 'NO'}.**", "",
                  "## S1: listed real misspellings", "",
                  "| Dataset | Changed pairs | NLI KR wrong | Relative to K–KT range | Qwen cascade wrong | Phi cascade wrong |",
                  "|---|---:|---:|---|---:|---:|"])
    for ds in DATASETS:
        cell = result["s1"]["cells"][ds]
        qwen = cell["cascades"]["qwen"]
        phi = cell["cascades"]["phi"]
        qwen_text = qwen.get("status", fmt_rate(qwen) if "wrong" in qwen else "missing")
        phi_text = phi.get("status", fmt_rate(phi) if "wrong" in phi else "missing")
        lines.append(f"| {ds} | {100 * result['s1']['changed_share'][ds]['all']:.2f}% | {fmt_rate(cell['singles']['nli'])} | {cell['nli_KR_vs_K_KT_range']} | {qwen_text} | {phi_text} |")
    lines.extend(["", "## S3: GroundedCache-NLI", "",
                  "| Condition | GroundedCache wrong | Cascade wrong | Grounded−cascade CI | Beats cascade |",
                  "|---|---:|---:|---:|---|"])
    for style in STYLES:
        record = result["s3"]["cells"][style]
        if record.get("status"):
            lines.append(f"| {style} | infeasible | — | — | NO |")
        else:
            lines.append(f"| {style} | {fmt_rate(record['groundedcache_nli'])} | {fmt_rate(record['cascade'])} | {record['paired_grounded_minus_cascade_ci95']} | {'YES' if record['beats_cascade'] else 'NO'} |")
    lines.extend(["", f"**S3 overall: {'YES' if result['s3']['overall_beats_cascade'] else 'NO'}.**", "",
                  "## Sources and licences", "",
                  "- [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B): Apache-2.0.",
                  "- [bge-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5): MIT.",
                  "- [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct): MIT.",
                  "- [Wikipedia machine-readable common misspellings](https://en.wikipedia.org/w/index.php?title=Wikipedia:Lists_of_common_misspellings/For_machines&action=raw): CC BY-SA 4.0; exact snapshot hash and attribution are in `misspellings_provenance.json`.",
                  "", "Model-card and source descriptions were rephrased for compliance with licensing restrictions.", ""])
    (ROOT / "RESULT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    analyze()
