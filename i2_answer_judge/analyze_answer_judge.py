#!/usr/bin/env python3
"""Locked CPU analysis for the experiments preregistered in PREREG.md."""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(".").resolve()
DATASETS = ("asqa", "ambig")
STYLES = ("clean", "K", "KT")
QGRID = np.linspace(0, 100, 41)


def read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path: Path, value):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def load_meta(ds: str, limit: int | None = None):
    base = ROOT / "data" / ds
    entries = {row["eid"]: row for row in read_json(base / "entries.json")}
    facets = []
    for source_index, row in enumerate(read_json(base / "facet_pairs.json")):
        facets.append({"kind": "facet", "stored": row["stored"], "incoming": row["incoming"],
                       "para_index": -1, "source_index": source_index})
    paras = []
    para_index = 0
    facet_count = len(facets)
    for row in read_json(base / "paraphrases.json"):
        for _ in row["paras"]:
            paras.append({"kind": "para", "stored": row["eid"], "incoming": row["eid"],
                          "para_index": para_index, "source_index": facet_count + para_index})
            para_index += 1
    if limit is not None:
        n_facet = limit // 2
        calibration_facets = [row for row in facets if entries[row["stored"]]["split"] == "calib"]
        held_out_facets = [row for row in facets if entries[row["stored"]]["split"] != "calib"]
        calibration_paras = [row for row in paras if entries[row["stored"]]["split"] == "calib"]
        held_out_paras = [row for row in paras if entries[row["stored"]]["split"] != "calib"]
        facets = calibration_facets[:n_facet // 2] + held_out_facets[:n_facet - n_facet // 2]
        n_para = limit - n_facet
        paras = calibration_paras[:n_para // 2] + held_out_paras[:n_para - n_para // 2]
    items = facets + paras
    selected_para_index = 0
    for item in items:
        if item["kind"] == "para":
            item["para_index"] = selected_para_index
            selected_para_index += 1
    para = np.asarray([item["kind"] == "para" for item in items])
    cal = np.asarray([entries[item["stored"]]["split"] == "calib" for item in items])
    aid = np.asarray([entries[item["stored"]]["aid"] for item in items], dtype=object)
    grouped = collections.defaultdict(list)
    for index in np.where(~cal & ~para)[0]:
        grouped[str(aid[index])].append(index)
    groups = sorted(grouped)
    if not groups:
        raise RuntimeError(f"no held-out facet groups for {ds}")
    rng = random.Random(0)
    boots = [np.concatenate([grouped[rng.choice(groups)] for _ in groups]) for _ in range(2000)]
    return {"entries": entries, "items": items, "para": para, "cal": cal, "aid": aid,
            "boots": boots, "n": len(items), "n_para": len(paras),
            "source_indices": np.asarray([item["source_index"] for item in items])}


def percentile_ci(values):
    ordered = sorted(float(value) for value in values)
    return [round(ordered[50], 4), round(ordered[1949], 4)]


def wilson(successes: int, total: int):
    if total == 0:
        return None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def threshold(scores, meta, retained):
    mask = meta["cal"] & meta["para"] & retained
    values = sorted(scores[mask], reverse=True)
    if not values:
        return None
    return float(values[math.ceil(0.70 * len(values)) - 1])


def single(scores, meta, retained):
    selected = threshold(scores, meta, retained)
    if selected is None:
        return None, None
    return scores >= selected, selected


def summary(decisions, meta, retained, middle=None):
    test = ~meta["cal"]
    test_para = test & meta["para"] & retained
    test_facet = test & ~meta["para"]
    record = {
        "wrong": round(float(np.mean(decisions[test_facet])), 4),
        "ci95": percentile_ci(np.mean(decisions[index]) for index in meta["boots"]),
        "para_reuse": round(float(np.mean(decisions[test_para])), 4) if np.any(test_para) else None,
        "n_test_paraphrases": int(np.sum(test_para)),
    }
    if middle is not None:
        included = test_facet | test_para
        record["judge_calls"] = round(float(np.mean(middle[included])), 4)
    return record


def paired_ci(single_decisions, cascade_decisions, meta):
    return percentile_ci(np.mean(single_decisions[index].astype(float)
                                 - cascade_decisions[index].astype(float)) for index in meta["boots"])


def calibrate_cascade(nli, judge, meta, retained):
    mask = meta["cal"] & retained
    n, j, para = nli[mask], judge[mask], meta["para"][mask]
    if not np.any(para):
        return None
    qn = np.unique(np.percentile(n, QGRID))
    qj = np.unique(np.percentile(j, QGRID))
    best = None
    for lo in qn:
        for hi in qn[qn >= lo]:
            middle = (n >= lo) & (n < hi)
            calls = float(np.mean(middle))
            if calls > 0.20 + 1e-9:
                continue
            for judge_threshold in qj:
                reuse = (n >= hi) | (middle & (j >= judge_threshold))
                para_reuse = float(np.mean(reuse[para]))
                if para_reuse < 0.70:
                    continue
                key = (float(np.mean(reuse[~para])), calls, -para_reuse)
                if best is None or key < best[0]:
                    best = (key, (float(lo), float(hi), float(judge_threshold)))
    return None if best is None else best[1]


def apply_cascade(nli, judge, parameters):
    lo, hi, judge_threshold = parameters
    middle = (nli >= lo) & (nli < hi)
    return (nli >= hi) | (middle & (judge >= judge_threshold)), middle


def checker_comparison(nli, judges, meta, retained):
    result = {"singles": {}, "cascades": {}}
    decisions = {}
    nli_reuse, nli_threshold = single(nli, meta, retained)
    if nli_reuse is None:
        return {"status": "infeasible"}
    decisions["nli"] = nli_reuse
    result["singles"]["nli"] = dict(summary(nli_reuse, meta, retained),
                                           threshold=round(nli_threshold, 6))
    for name, scores in judges.items():
        reuse, selected = single(scores, meta, retained)
        if reuse is None:
            result["singles"][name] = {"status": "infeasible"}
            result["cascades"][name] = {"status": "infeasible"}
            continue
        decisions[name] = reuse
        result["singles"][name] = dict(summary(reuse, meta, retained), threshold=round(selected, 6))
        parameters = calibrate_cascade(nli, scores, meta, retained)
        if parameters is None:
            result["cascades"][name] = {"status": "infeasible", "beats_both": False}
            continue
        cascade, middle = apply_cascade(nli, scores, parameters)
        nli_diff = paired_ci(nli_reuse, cascade, meta)
        judge_diff = paired_ci(reuse, cascade, meta)
        cell = dict(summary(cascade, meta, retained, middle),
                    thresholds=[round(value, 6) for value in parameters],
                    paired_nli_minus_cascade_ci95=nli_diff,
                    paired_judge_minus_cascade_ci95=judge_diff)
        cell["beats_both"] = bool(
            cell["wrong"] < result["singles"]["nli"]["wrong"]
            and cell["wrong"] < result["singles"][name]["wrong"]
            and nli_diff[0] > 0 and judge_diff[0] > 0
            and cell["para_reuse"] is not None and cell["para_reuse"] >= 0.65
            and cell["judge_calls"] <= 0.25
        )
        result["cascades"][name] = cell
    return result


def normalize(text: str):
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return " ".join(re.sub(r"[^\w]+", " ", text).split())


def generated_segments(text: str):
    if normalize(text) == "unknown":
        return []
    return [normalize(value) for value in re.split(r"\s+/\s+|[;\n]|\bor\b", text, flags=re.I)
            if normalize(value)]


def token_bounded_contains(first: str, second: str):
    return first == second or f" {first} " in f" {second} " or f" {second} " in f" {first} "


def string_match(answer: str, aliases, generated: bool):
    del generated  # Both conditions are serialized with the same explicit alias separators.
    segments = generated_segments(answer)
    targets = [normalize(value) for value in aliases if normalize(value)]
    return any(token_bounded_contains(segment, target) for segment in segments for target in targets)


def rate_record(values):
    successes = int(np.sum(values))
    total = len(values)
    return {"n": total, "count": successes, "rate": round(successes / total, 4) if total else None,
            "wilson95": wilson(successes, total)}


def label_noise(ds, meta, answer_scores, generated_answers):
    mask = ~meta["cal"] & ~meta["para"]
    indices = np.where(mask)[0]
    result = {}
    for condition in ("generated", "gold"):
        judge = answer_scores[f"{ds}_clean_{condition}"][indices] >= 0.5
        matches = []
        for index in indices:
            item = meta["items"][index]
            incoming_aliases = meta["entries"][item["incoming"]]["answers"]
            if condition == "generated":
                answer = generated_answers[item["stored"]]
                matches.append(string_match(answer, incoming_aliases, generated=True))
            else:
                answer = " / ".join(str(value) for value in meta["entries"][item["stored"]]["answers"])
                matches.append(string_match(answer, incoming_aliases, generated=False))
        matches = np.asarray(matches, dtype=bool)
        result[condition] = {
            "judge_positive": rate_record(judge),
            "string_match": rate_record(matches),
            "union": rate_record(judge | matches),
        }
    return result


def cohen_kappa(first, second):
    if not len(first):
        return None
    observed = float(np.mean(first == second))
    p1, p2 = float(np.mean(first)), float(np.mean(second))
    expected = p1 * p2 + (1 - p1) * (1 - p2)
    if math.isclose(expected, 1.0):
        return 1.0 if math.isclose(observed, 1.0) else None
    return round((observed - expected) / (1 - expected), 4)


def agreement_record(qwen, phi):
    q_positive, p_positive = qwen >= 0.5, phi >= 0.5
    return {
        "n": len(qwen),
        "qwen_positive": round(float(np.mean(q_positive)), 4),
        "phi_positive": round(float(np.mean(p_positive)), 4),
        "binary_agreement": round(float(np.mean(q_positive == p_positive)), 4),
        "cohen_kappa": cohen_kappa(q_positive, p_positive),
        "flagged_by_both": round(float(np.mean(~q_positive & ~p_positive)), 4),
        "flagged_by_both_count": int(np.sum(~q_positive & ~p_positive)),
    }


def fmt_rate(record):
    low, high = record["ci95"]
    return f"{100 * record['wrong']:.2f}% [{100 * low:.2f}, {100 * high:.2f}]"


def analyze(limit: int | None = None, smoke: bool = False):
    nli_scores = np.load(ROOT / "scores_nli_existing.npz", allow_pickle=False)
    question_scores = np.load(ROOT / "scores_judge_existing.npz", allow_pickle=False)
    answer_scores = np.load(ROOT / "scores_answer_judge.npz", allow_pickle=False)
    qwen_para = np.load(ROOT / "scores_para_qwen.npz", allow_pickle=False)
    phi_para = np.load(ROOT / "scores_para_phi.npz", allow_pickle=False)
    generated_file = read_json(ROOT / "generated_answers.json")
    generated = {ds: {row["eid"]: row["answer"] for row in generated_file["datasets"][ds]}
                 for ds in DATASETS}
    meta = {ds: load_meta(ds, limit) for ds in DATASETS}

    result = {
        "protocol": "PREREG.md",
        "smoke": smoke,
        "limit": limit,
        "paraphrase_validation": {"datasets": {}},
        "label_noise": {},
        "checker_comparison": {},
        "decisions": {},
        "timings": {name: read_json(ROOT / f"timing_{name}.json") for name in ("qwen", "phi")},
    }
    all_qwen, all_phi = [], []
    flagged = {}
    for ds in DATASETS:
        m = meta[ds]
        qwen = qwen_para[f"{ds}_score"].astype(float)
        phi = phi_para[f"{ds}_score"].astype(float)
        if len(qwen) != m["n_para"] or len(phi) != m["n_para"]:
            raise RuntimeError(f"paraphrase validator length mismatch for {ds}")
        all_qwen.append(qwen)
        all_phi.append(phi)
        flagged[ds] = (qwen < 0.5) & (phi < 0.5)
        result["paraphrase_validation"]["datasets"][ds] = agreement_record(qwen, phi)
        result["label_noise"][ds] = label_noise(ds, m, answer_scores, generated[ds])
    result["paraphrase_validation"]["overall"] = agreement_record(np.concatenate(all_qwen),
                                                                    np.concatenate(all_phi))

    for ds in DATASETS:
        m = meta[ds]
        result["checker_comparison"][ds] = {}
        retained_filtered = np.ones(m["n"], dtype=bool)
        for index, item in enumerate(m["items"]):
            if item["para_index"] >= 0 and flagged[ds][item["para_index"]]:
                retained_filtered[index] = False
        for style in STYLES:
            source_indices = m["source_indices"]
            nli = nli_scores[f"{ds}_{style}"].astype(float)[source_indices]
            judges = {
                "question_only": question_scores[f"{ds}_{style}"].astype(float)[source_indices],
                "answer_generated": answer_scores[f"{ds}_{style}_generated"].astype(float),
                "answer_gold": answer_scores[f"{ds}_{style}_gold"].astype(float),
            }
            if any(len(values) != m["n"] for values in [nli, *judges.values()]):
                raise RuntimeError(f"checker length mismatch for {ds}/{style}")
            result["checker_comparison"][ds][style] = {
                "unfiltered": checker_comparison(nli, judges, m, np.ones(m["n"], dtype=bool)),
                "filtered": checker_comparison(nli, judges, m, retained_filtered),
            }

    primary_unfiltered = result["checker_comparison"]["asqa"]["KT"]["unfiltered"]["cascades"]["answer_generated"]["beats_both"]
    primary_filtered = result["checker_comparison"]["asqa"]["KT"]["filtered"]["cascades"]["answer_generated"]["beats_both"]
    replication_unfiltered = result["checker_comparison"]["ambig"]["KT"]["unfiltered"]["cascades"]["answer_generated"]["beats_both"]
    replication_filtered = result["checker_comparison"]["ambig"]["KT"]["filtered"]["cascades"]["answer_generated"]["beats_both"]
    noise = result["label_noise"]["asqa"]["generated"]["union"]["rate"]
    result["decisions"] = {
        "answer_aware_cascade_beats_both_primary": primary_unfiltered,
        "answer_aware_cascade_beats_both_replication": replication_unfiltered,
        "estimated_label_noise_below_10_percent": bool(noise is not None and noise < 0.10),
        "primary_holds_after_removing_jointly_flagged_paraphrases": bool(primary_unfiltered and primary_filtered),
        "replication_holds_after_removing_jointly_flagged_paraphrases": bool(replication_unfiltered and replication_filtered),
    }
    write_json(ROOT / "results.json", result)
    write_markdown(result)


def write_markdown(result):
    lines = [
        "# Answer-aware judge and paraphrase validation", "",
        "Wrong reuse is measured on held-out wrong-meaning facet pairs. Checker thresholds and cascades are calibrated to 70% calibration-paraphrase reuse. Lower wrong reuse is better.", "",
        "## Paraphrase validation", "",
        "| Dataset | n | Qwen same | Phi same | Agreement | Cohen’s κ | Flagged by both |", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in (*DATASETS, "overall"):
        record = (result["paraphrase_validation"]["overall"] if ds == "overall"
                  else result["paraphrase_validation"]["datasets"][ds])
        lines.append(f"| {ds} | {record['n']} | {100*record['qwen_positive']:.2f}% | {100*record['phi_positive']:.2f}% | {100*record['binary_agreement']:.2f}% | {record['cohen_kappa']} | {record['flagged_by_both_count']} ({100*record['flagged_by_both']:.2f}%) |")
    lines.extend(["", "## Wrong-pair label noise", "",
                  "The preregistered primary estimate is the union of a clean answer-aware judge positive and a normalized answer string match.", "",
                  "| Dataset | Cached answer | Judge-positive | String match | Union estimate [Wilson 95% CI] |", "|---|---|---:|---:|---:|"])
    for ds in DATASETS:
        for condition in ("generated", "gold"):
            record = result["label_noise"][ds][condition]
            union = record["union"]
            lines.append(f"| {ds} | {condition} | {100*record['judge_positive']['rate']:.2f}% | {100*record['string_match']['rate']:.2f}% | {100*union['rate']:.2f}% [{100*union['wilson95'][0]:.2f}, {100*union['wilson95'][1]:.2f}] |")
    lines.extend(["", "## Checker comparison", "",
                  "`answer_generated` is the preregistered answer-aware judge; `answer_gold` is its gold-answer sensitivity analysis; `question_only` is the prior judge reference.", "",
                  "| Dataset | Noise | Filter | Judge | NLI wrong | Judge wrong | Cascade wrong | Para reuse | Calls | Beats both |", "|---|---|---|---|---:|---:|---:|---:|---:|---|"])
    for ds in DATASETS:
        for style in STYLES:
            for filter_name in ("unfiltered", "filtered"):
                cell = result["checker_comparison"][ds][style][filter_name]
                for judge_name in ("question_only", "answer_generated", "answer_gold"):
                    cascade = cell["cascades"][judge_name]
                    if cascade.get("status"):
                        lines.append(f"| {ds} | {style} | {filter_name} | {judge_name} | {fmt_rate(cell['singles']['nli'])} | {fmt_rate(cell['singles'][judge_name])} | infeasible | — | — | NO |")
                    else:
                        lines.append(f"| {ds} | {style} | {filter_name} | {judge_name} | {fmt_rate(cell['singles']['nli'])} | {fmt_rate(cell['singles'][judge_name])} | {fmt_rate(cascade)} | {100*cascade['para_reuse']:.2f}% | {100*cascade['judge_calls']:.2f}% | {'YES' if cascade['beats_both'] else 'NO'} |")
    lines.extend(["", "## Preregistered decisions", ""])
    for name, value in result["decisions"].items():
        lines.append(f"- **{name}: {'YES' if value else 'NO'}**")
    lines.extend(["", "## Models and licences", "",
                  "- Qwen/Qwen3-8B-FP8: Apache-2.0.",
                  "- microsoft/Phi-4-mini-instruct: MIT.",
                  "- cross-encoder/nli-deberta-v3-large: Apache-2.0 (scores reused unchanged from the prior package).", ""])
    (ROOT / "RESULT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", nargs="?", default=".")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    ROOT = Path(args.directory).resolve()
    analyze(args.limit if args.limit is not None else (20 if args.smoke else None), args.smoke)
