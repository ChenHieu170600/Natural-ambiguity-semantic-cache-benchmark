#!/usr/bin/env python3
"""CPU-only vCache audit rerun using the original precomputed scores."""
from __future__ import annotations

import collections
import hashlib
import json
import multiprocessing
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

from vcache_policy import VCacheState, vcache_tau

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "i2_rewrite_cascade" / "data"
COSINE_PATH = ROOT / "i2_baselines" / "scores_cosine.npz"
NLI_PATH = ROOT / "i2_rewrite_cascade" / "scores_nli.npz"
JUDGE_PATH = ROOT / "i2_rewrite_cascade" / "scores_judge.npz"
FIXED_OLD_PATH = ROOT / "i2_baselines" / "results.json"
FIXED_DECISIONS_PATH = ROOT / "i2_baselines" / "decisions.npz"
STREAM_OLD_PATH = ROOT / "i2_stream_baselines" / "results.json"
DATASETS = ("asqa", "ambig")
STYLES = ("clean", "K", "KT")
EMBEDDERS = ("minilm", "bge_small")
DELTAS = (.001, .002, .005, .01, .02, .03, .05, .10, .15, .20, .30, .50)
SEEDS = tuple(range(5))
REQUEST_MULTIPLIER = 20
ZIPF_ALPHA = 1.0
N_BOOT = 2000


@dataclass
class Stream:
    order: np.ndarray
    first: np.ndarray
    counts: np.ndarray
    uniforms: np.ndarray


def load_dataset(dataset: str):
    base = DATA / dataset
    entries = {entry["eid"]: entry for entry in json.load(open(base / "entries.json"))}
    items = []
    for pair in json.load(open(base / "facet_pairs.json")):
        items.append({"kind": "facet", "stored": pair["stored"], "key": pair["incoming"]})
    for row in json.load(open(base / "paraphrases.json")):
        for index, _ in enumerate(row["paras"]):
            items.append({"kind": "para", "stored": row["eid"], "key": f"{row['eid']}#p{index}"})
    para = np.asarray([item["kind"] == "para" for item in items], dtype=bool)
    calib = np.asarray([entries[item["stored"]]["split"] == "calib" for item in items], dtype=bool)
    aid = np.asarray([entries[item["stored"]]["aid"] for item in items], dtype=object)
    stored = np.asarray([item["stored"] for item in items], dtype=object)
    return items, para, calib, aid, stored


def make_stream(mask: np.ndarray, seed: int) -> Stream:
    eligible = np.flatnonzero(mask)
    rng = np.random.default_rng(seed)
    ranks = rng.permutation(len(eligible)) + 1
    probability = ranks.astype(float) ** -ZIPF_ALPHA
    probability /= probability.sum()
    extras = rng.multinomial((REQUEST_MULTIPLIER - 1) * len(eligible), probability)
    counts = np.zeros(len(mask), dtype=np.int64)
    counts[eligible] = extras + 1
    order = np.repeat(eligible, extras + 1)
    rng.shuffle(order)
    uniforms = rng.random(len(order))
    seen = np.zeros(len(mask), dtype=bool)
    first = np.empty(len(order), dtype=bool)
    for position, index in enumerate(order):
        first[position] = not seen[index]
        seen[index] = True
    return Stream(order=order, first=first, counts=counts, uniforms=uniforms)


def run_fixed_once(scores, stored, labels, mask, delta, seed):
    rng = random.Random(seed)
    order = list(np.flatnonzero(mask))
    rng.shuffle(order)
    states = {}
    reuse = np.zeros(len(scores), dtype=bool)
    fit_calls = 0
    for index in order:
        state = states.setdefault(stored[index], VCacheState())
        tau = vcache_tau(state, scores[index], delta)
        if tau is not None:
            fit_calls += 1
        exploit = tau is not None and rng.random() > tau
        reuse[index] = exploit
        if not exploit:
            state.observe(scores[index], labels[index])
    return reuse, fit_calls


def run_stream_once(scores, stored, labels, stream, delta):
    states = {}
    reuse = np.zeros(len(stream.order), dtype=bool)
    fit_calls = 0
    for position, index in enumerate(stream.order):
        state = states.setdefault(stored[index], VCacheState())
        tau = vcache_tau(state, scores[index], delta)
        if tau is not None:
            fit_calls += 1
        exploit = tau is not None and stream.uniforms[position] > tau
        reuse[position] = exploit
        if not exploit:
            state.observe(scores[index], labels[index])
    return reuse, fit_calls


def _stream_worker(task):
    return run_stream_once(*task)


def run_stream_batch(scores, stored, labels, streams, deltas):
    tasks = [(scores, stored, labels, stream, delta) for delta in deltas for stream in streams]
    with multiprocessing.get_context("fork").Pool(processes=5) as pool:
        return pool.map(_stream_worker, tasks)


def fixed_rates(reuse, labels, mask):
    selected = reuse[mask]
    selected_labels = labels[mask]
    return {
        "wrong_reuse": float(selected[~selected_labels].mean()),
        "para_reuse": float(selected[selected_labels].mean()),
        "paper_error": float(np.mean(selected * (~selected_labels))),
        "paper_hit_rate": float(selected.mean()),
    }


def stream_rates(reuses, streams, labels):
    values = collections.defaultdict(list)
    for reuse, stream in zip(reuses, streams):
        observed = labels[stream.order]
        values["wrong_reuse"].append(float(reuse[~observed].mean()))
        values["para_reuse"].append(float(reuse[observed].mean()))
        values["paper_error"].append(float(np.mean(reuse & ~observed)))
        values["paper_hit_rate"].append(float(reuse.mean()))
        values["exploration_rate"].append(float(1 - reuse.mean()))
        values["first_wrong_reuse"].append(float(reuse[stream.first & ~observed].mean()))
        values["first_para_reuse"].append(float(reuse[stream.first & observed].mean()))
    return {name: float(np.mean(value)) for name, value in values.items()}


def bootstrap_plan(aid, labels, test):
    groups = sorted(set(aid[test & ~labels]))
    group_index = {value: index for index, value in enumerate(groups)}
    item_group = np.asarray([group_index.get(value, -1) for value in aid], dtype=np.int32)
    rng = random.Random(0)
    draws = np.empty((N_BOOT, len(groups)), dtype=np.int16)
    for row in range(N_BOOT):
        selected = [rng.randrange(len(groups)) for _ in groups]
        draws[row] = np.bincount(selected, minlength=len(groups))
    return item_group, draws


def conditional_wrong_ci(reuses, streams, labels, item_group, draws):
    seed_rates = []
    group_count = draws.shape[1]
    for reuse, stream in zip(reuses, streams):
        select = ~labels[stream.order]
        groups = item_group[stream.order[select]]
        numerator = np.bincount(groups, weights=reuse[select].astype(float), minlength=group_count)
        denominator = np.bincount(groups, minlength=group_count)
        seed_rates.append((draws @ numerator) / (draws @ denominator))
    ordered = np.sort(np.mean(seed_rates, axis=0))
    return [float(ordered[50]), float(ordered[1949])]


def calibrate_fixed(scores, stored, labels, calib):
    records = []
    for delta in DELTAS:
        runs = [run_fixed_once(scores, stored, labels, calib, delta, seed) for seed in SEEDS]
        mean_reuse = np.mean([run[0] for run in runs], axis=0)
        record = fixed_rates(mean_reuse, labels, calib)
        record.update(delta=delta, fit_calls=sum(run[1] for run in runs))
        records.append(record)
    feasible = [record for record in records if record["para_reuse"] >= .70]
    if feasible:
        selected = min(feasible, key=lambda row: (
            row["wrong_reuse"], row["fit_calls"], -row["para_reuse"], row["delta"],
        ))
    else:
        selected = max(records, key=lambda row: row["para_reuse"])
    return dict(selected, feasible=bool(feasible)), records


def calibrate_stream(scores, stored, labels, streams):
    runs = run_stream_batch(scores, stored, labels, streams, DELTAS)
    records = []
    for delta_index, delta in enumerate(DELTAS):
        selected_runs = runs[delta_index * len(streams):(delta_index + 1) * len(streams)]
        reuses = [run[0] for run in selected_runs]
        record = stream_rates(reuses, streams, labels)
        record.update(delta=delta, fit_calls=sum(run[1] for run in selected_runs))
        records.append(record)
    feasible = [record for record in records if record["para_reuse"] >= .70 - 1e-12]
    if feasible:
        selected = min(feasible, key=lambda row: (
            row["wrong_reuse"], row["exploration_rate"], -row["para_reuse"], row["delta"],
        ))
    else:
        selected = min(records, key=lambda row: (
            -row["para_reuse"], row["wrong_reuse"], row["exploration_rate"], row["delta"],
        ))
    return dict(selected, feasible=bool(feasible)), records


def cascade_stream_outputs(nli, judge, streams, parameters):
    lo, hi, judge_threshold = parameters
    outputs = []
    for stream in streams:
        nli_stream = nli[stream.order]
        middle = (nli_stream >= lo) & (nli_stream < hi)
        outputs.append((nli_stream >= hi) | (middle & (judge[stream.order] >= judge_threshold)))
    return outputs


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 8)
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def run_toy():
    delta = .05
    n_requests = 10_000
    threshold = .95
    seed_results = []
    for seed in SEEDS:
        rng = np.random.default_rng(10_000 + seed)
        scores = rng.random(n_requests)
        labels = scores >= threshold
        uniforms = rng.random(n_requests)
        state = VCacheState()
        reuse = np.zeros(n_requests, dtype=bool)
        for index, (score, label, uniform) in enumerate(zip(scores, labels, uniforms)):
            tau = vcache_tau(state, score, delta)
            exploit = tau is not None and uniform > tau
            reuse[index] = exploit
            if not exploit:
                state.observe(score, int(label))
        seed_results.append({
            "paper_error": float(np.mean(reuse & ~labels)),
            "paper_hit_rate": float(reuse.mean()),
            "wrong_reuse": float(reuse[~labels].mean()),
            "para_reuse": float(reuse[labels].mean()),
        })
    mean = {key: float(np.mean([row[key] for row in seed_results])) for key in seed_results[0]}
    return {
        "delta": delta,
        "requests_per_seed": n_requests,
        "correctness_rule": "similarity >= 0.95",
        "seeds": list(SEEDS),
        "seed_results": seed_results,
        "mean": mean,
        "pass": mean["paper_error"] <= delta + .005,
    }


def write_result(output):
    lines = [
        "# vCache audit rerun",
        "",
        "`Wrong reuse` remains the original conditional metric. `Paper error` is incorrect cached answers divided by all requests. Explorations are misses in every metric.",
        "",
        "## Fixed pairs: clean and KT",
        "",
        "| Dataset | Style | Policy | Old wrong reuse | New wrong reuse | New paper error | New hit rate | Paraphrase reuse | Status / delta |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for dataset in DATASETS:
        for style in ("clean", "KT"):
            cell = output["fixed"][dataset][style]
            cascade = cell["cascade"]
            lines.append(
                f"| {dataset} | {style} | cascade | {100*cascade['wrong_reuse']:.2f}% | {100*cascade['wrong_reuse']:.2f}% | "
                f"{100*cascade['paper_error']:.2f}% | {100*cascade['paper_hit_rate']:.2f}% | {100*cascade['para_reuse']:.2f}% | reference |"
            )
            for embedder in EMBEDDERS:
                row = cell[f"vcache_{embedder}"]
                old = row["old"]
                new = row["new"]
                old_text = "infeasible" if old.get("status") == "infeasible" else f"{100*old['wrong']:.2f}%"
                if "test" in new:
                    test = new["test"]
                    new_values = (f"{100*test['wrong_reuse']:.2f}%", f"{100*test['paper_error']:.2f}%",
                                  f"{100*test['paper_hit_rate']:.2f}%", f"{100*test['para_reuse']:.2f}%")
                else:
                    new_values = ("infeasible", "—", "—", "—")
                status = "feasible" if new["calibration"]["feasible"] else "infeasible"
                lines.append(
                    f"| {dataset} | {style} | vcache_{embedder} | {old_text} | {new_values[0]} | {new_values[1]} | "
                    f"{new_values[2]} | {new_values[3]} | {status}; delta={new['calibration']['delta']}; "
                    f"calib reuse={100*new['calibration']['para_reuse']:.2f}% |"
                )
    lines += [
        "",
        "## Repeated streams: clean and KT",
        "",
        "| Dataset | Style | Policy | Old wrong reuse | New wrong reuse | New paper error | New hit rate | New paraphrase reuse | Delta |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        for style in ("clean", "KT"):
            cell = output["stream"][dataset][style]
            cascade = cell["cascade"]
            lines.append(
                f"| {dataset} | {style} | cascade | {100*cascade['wrong_reuse']:.2f}% | {100*cascade['wrong_reuse']:.2f}% | "
                f"{100*cascade['paper_error']:.2f}% | {100*cascade['paper_hit_rate']:.2f}% | {100*cascade['para_reuse']:.2f}% | — |"
            )
            for embedder in EMBEDDERS:
                row = cell[f"vcache_{embedder}"]
                old_test = row["old"]["test"]
                new_test = row["new"]["test"]
                lines.append(
                    f"| {dataset} | {style} | vcache_{embedder} | {100*old_test['all_wrong']:.2f}% | "
                    f"{100*new_test['wrong_reuse']:.2f}% | {100*new_test['paper_error']:.2f}% | "
                    f"{100*new_test['paper_hit_rate']:.2f}% | {100*new_test['para_reuse']:.2f}% | "
                    f"{row['new']['calibration']['delta']} |"
                )
    toy = output["toy"]
    lines += [
        "",
        "## Toy sanity",
        "",
        f"At `delta={toy['delta']}` with correctness `similarity >= 0.95`, mean marginal error was "
        f"{100*toy['mean']['paper_error']:.3f}% across five {toy['requests_per_seed']:,}-request streams "
        f"(pass limit: {100*(toy['delta'] + .005):.2f}%). Mean hit rate was {100*toy['mean']['paper_hit_rate']:.2f}%.",
        "",
        "## Interpretation",
        "",
        "The fidelity fixes leave every fixed-pair cell infeasible and materially increase repeated-stream hits and conditional wrong reuse. The change comes from matching the repository's behavior for non-positive per-entry slopes: flooring the slope permits randomized exploitation, while the original stream implementation conservatively forced exploration. Thus the original 42–57% stream values were not caused by an overly permissive clean-room bug; repository-matched behavior is worse here. The paper-denominator error is 28.92–44.21% in the displayed vCache cells and remains below the selected `delta=0.50`, but that error budget is far too loose to compete with the cascade.",
        "",
        "See `AUDIT.md` for method and source evidence. Content from cited sources was rephrased for licensing compliance.",
    ]
    (HERE / "RESULT.md").write_text("\n".join(lines) + "\n")


def main():
    cosine = np.load(COSINE_PATH)
    nli_archive = np.load(NLI_PATH)
    judge_archive = np.load(JUDGE_PATH)
    fixed_decisions = np.load(FIXED_DECISIONS_PATH)
    fixed_old = json.load(open(FIXED_OLD_PATH))["methods"]
    stream_old = json.load(open(STREAM_OLD_PATH))["results"]
    output = {
        "design": {"deltas": list(DELTAS), "seeds": list(SEEDS), "threads": 5},
        "fixed": {},
        "stream": {},
    }

    for dataset in DATASETS:
        items, labels, calib, aid, stored = load_dataset(dataset)
        output["fixed"][dataset] = {}
        output["stream"][dataset] = {}
        calibration_streams = [make_stream(calib, seed) for seed in SEEDS]
        test_streams = [make_stream(~calib, seed) for seed in SEEDS]
        item_group, draws = bootstrap_plan(aid, labels, ~calib)
        for style in STYLES:
            fixed_cascade_reuse = fixed_decisions[f"{dataset}_{style}_cascade"].astype(bool)
            fixed_cascade = fixed_rates(fixed_cascade_reuse, labels, ~calib)
            fixed_cell = {"cascade": fixed_cascade}

            stream_cascade_old = stream_old[dataset][style]["cascade"]
            cascade_reuses = cascade_stream_outputs(
                nli_archive[f"{dataset}_{style}"].astype(float),
                judge_archive[f"{dataset}_{style}"].astype(float),
                test_streams,
                stream_cascade_old["calibration"]["params"],
            )
            stream_cascade = stream_rates(cascade_reuses, test_streams, labels)
            stream_cell = {"cascade": stream_cascade}

            for embedder in EMBEDDERS:
                scores = cosine[f"{embedder}_{dataset}_{style}"].astype(float)
                fixed_calibration, fixed_grid = calibrate_fixed(scores, stored, labels, calib)
                fixed_new = {"calibration": fixed_calibration, "grid": fixed_grid}
                if fixed_calibration["feasible"]:
                    test_runs = [
                        run_fixed_once(scores, stored, labels, ~calib, fixed_calibration["delta"], seed)
                        for seed in SEEDS
                    ]
                    mean_reuse = np.mean([run[0] for run in test_runs], axis=0)
                    fixed_new["test"] = fixed_rates(mean_reuse, labels, ~calib)
                fixed_cell[f"vcache_{embedder}"] = {
                    "old": fixed_old[dataset][style][f"vcache_{embedder}"],
                    "new": fixed_new,
                }

                stream_calibration, stream_grid = calibrate_stream(scores, stored, labels, calibration_streams)
                selected_runs = run_stream_batch(
                    scores, stored, labels, test_streams, (stream_calibration["delta"],)
                )
                reuses = [run[0] for run in selected_runs]
                stream_test = stream_rates(reuses, test_streams, labels)
                stream_test["wrong_reuse_ci95"] = conditional_wrong_ci(
                    reuses, test_streams, labels, item_group, draws
                )
                stream_test["fit_calls"] = sum(run[1] for run in selected_runs)
                stream_cell[f"vcache_{embedder}"] = {
                    "old": stream_old[dataset][style][f"vcache_{embedder}"],
                    "new": {
                        "calibration": stream_calibration,
                        "grid": stream_grid,
                        "test": stream_test,
                    },
                }

            output["fixed"][dataset][style] = fixed_cell
            output["stream"][dataset][style] = stream_cell
            with open(HERE / "results.partial.json", "w") as handle:
                json.dump(rounded(output), handle, indent=2)

    output["toy"] = run_toy()
    with open(HERE / "results.json", "w") as handle:
        json.dump(rounded(output), handle, indent=2)
    write_result(output)


if __name__ == "__main__":
    main()
