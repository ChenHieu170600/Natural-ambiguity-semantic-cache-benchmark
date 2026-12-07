#!/usr/bin/env python3
"""CPU-only repeated-request comparison fixed in PREREG.md."""
from __future__ import annotations

import collections
import hashlib
import json
import math
import multiprocessing
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

# Bound native libraries before NumPy/SciPy initialize.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.special import expit, ndtri

HERE = Path(__file__).resolve().parent
CASCADE_DIR = HERE.parent / "i2_rewrite_cascade"
BASELINE_DIR = HERE.parent / "i2_baselines"
DATASETS = ("asqa", "ambig")
STYLES = ("clean", "K", "KT")
EMBEDDERS = ("minilm", "bge_small")
SEEDS = tuple(range(5))
ZIPF_ALPHA = 1.0
REQUEST_MULTIPLIER = 20
QGRID = np.linspace(0, 100, 41)
DELTAS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)
N_BOOT = 2000

STOP = set("the a an of in at on is was were are be been did does do to for by with from that this what which who whom when where how".split())


def kw(text: str) -> str:
    words = re.sub(r"[^\w\s]", " ", re.sub(r"['\u2019]", "", text.lower())).split()
    return " ".join(word for word in words if word not in STOP)


def typo(text: str, key: str) -> str:
    rng = random.Random(int(hashlib.md5(key.encode()).hexdigest(), 16))
    words = text.split()
    indices = [i for i, word in enumerate(words) if len(word) >= 5]
    for _ in range(2):
        if not indices:
            break
        i = rng.choice(indices)
        word = words[i]
        j = rng.randrange(len(word) - 1)
        op = rng.randrange(3)
        words[i] = (word[:j] + word[j + 1] + word[j] + word[j + 2:] if op == 0 else
                    word[:j] + word[j + 1:] if op == 1 else
                    word[:j] + word[j] + word[j:])
    return " ".join(words)


NOISE = {
    "clean": lambda text, key: text,
    "K": lambda text, key: kw(text),
    "KT": lambda text, key: typo(kw(text), key),
}


@dataclass
class Stream:
    order: np.ndarray
    first: np.ndarray
    counts: np.ndarray
    uniforms: np.ndarray


def load_dataset(ds: str):
    base = CASCADE_DIR / "data" / ds
    with open(base / "entries.json") as handle:
        entries = {entry["eid"]: entry for entry in json.load(handle)}
    items = []
    with open(base / "facet_pairs.json") as handle:
        for pair in json.load(handle):
            items.append({"kind": "facet", "stored": pair["stored"], "key": pair["incoming"]})
    with open(base / "paraphrases.json") as handle:
        for row in json.load(handle):
            for index, _ in enumerate(row["paras"]):
                items.append({"kind": "para", "stored": row["eid"], "key": f"{row['eid']}#p{index}"})
    para = np.asarray([item["kind"] == "para" for item in items], dtype=bool)
    calib = np.asarray([entries[item["stored"]]["split"] == "calib" for item in items], dtype=bool)
    aid = np.asarray([entries[item["stored"]]["aid"] for item in items], dtype=object)
    stored = np.asarray([item["stored"] for item in items], dtype=object)
    keys = np.asarray([item["key"] for item in items], dtype=object)
    return items, para, calib, aid, stored, keys


def make_stream(mask: np.ndarray, seed: int) -> Stream:
    eligible = np.flatnonzero(mask)
    n = len(eligible)
    rng = np.random.default_rng(seed)
    rank_assignment = rng.permutation(n) + 1
    probability = np.power(rank_assignment.astype(float), -ZIPF_ALPHA)
    probability /= probability.sum()
    extras = rng.multinomial((REQUEST_MULTIPLIER - 1) * n, probability)
    counts = np.zeros(len(mask), dtype=np.int64)
    counts[eligible] = extras + 1
    order = np.repeat(eligible, extras + 1)
    rng.shuffle(order)
    uniforms = rng.random(len(order))
    seen = np.zeros(len(mask), dtype=bool)
    first = np.empty(len(order), dtype=bool)
    for pos, index in enumerate(order):
        first[pos] = not seen[index]
        seen[index] = True
    assert len(order) == REQUEST_MULTIPLIER * n
    assert np.all(counts[eligible] >= 1)
    assert int(first.sum()) == n
    return Stream(order=order, first=first, counts=counts, uniforms=uniforms)


def metric_weights(streams: list[Stream], para: np.ndarray, mask: np.ndarray):
    weights = {}
    for name, subset in (("para", para & mask), ("wrong", ~para & mask), ("all", mask)):
        value = np.zeros(len(mask), dtype=float)
        after = np.zeros(len(mask), dtype=float)
        first = np.zeros(len(mask), dtype=float)
        for stream in streams:
            denominator = int(stream.counts[subset].sum())
            value[subset] += stream.counts[subset] / denominator / len(streams)
            after[subset] += np.maximum(stream.counts[subset] - 1, 0) / denominator / len(streams)
            first[subset] += 1.0 / denominator / len(streams)
        weights[name] = value
        weights[f"{name}_after_first"] = after
        weights[f"{name}_one"] = first
    return weights


def threshold_grid(values: np.ndarray, include_empty: bool = False):
    grid = list(np.unique(np.percentile(values, QGRID)).astype(float))
    if include_empty:
        grid.append(float(np.nextafter(np.max(values), np.inf)))
    return tuple(sorted(set(grid)))


def calibrate_cascade(nli: np.ndarray, judge: np.ndarray, mask: np.ndarray, weights):
    n = nli[mask]
    j = judge[mask]
    wp = weights["para"][mask]
    ww = weights["wrong"][mask]
    wa = weights["all"][mask]
    n_grid = threshold_grid(n)
    j_grid = threshold_grid(j)
    judge_pass = np.asarray([j >= threshold for threshold in j_grid])
    best = None
    fallback = None
    for lo in n_grid:
        for hi in (value for value in n_grid if value >= lo):
            middle = (n >= lo) & (n < hi)
            calls = float(middle @ wa)
            if calls > 0.20 + 1e-12:
                continue
            direct = n >= hi
            reuse = direct[None, :] | (middle[None, :] & judge_pass)
            prs = reuse @ wp
            wrongs = reuse @ ww
            for k, tj in enumerate(j_grid):
                record = {
                    "params": (float(lo), float(hi), float(tj)),
                    "calib_para_reuse": float(prs[k]),
                    "calib_wrong": float(wrongs[k]),
                    "calib_judge_calls": calls,
                }
                conservative = (-lo, -hi, -tj)
                feasible_key = (record["calib_wrong"], calls, -record["calib_para_reuse"], conservative)
                fallback_key = (-record["calib_para_reuse"], record["calib_wrong"], calls, conservative)
                if record["calib_para_reuse"] >= 0.70 - 1e-12 and (best is None or feasible_key < best[0]):
                    best = (feasible_key, record)
                if fallback is None or fallback_key < fallback[0]:
                    fallback = (fallback_key, record)
    selected = best[1] if best else fallback[1]
    selected["feasible"] = best is not None
    return selected


def calibrate_krites(cosine: np.ndarray, judge: np.ndarray, mask: np.ndarray, weights):
    score = cosine[mask]
    verifier = judge[mask]
    wp = weights["para"][mask]
    ww = weights["wrong"][mask]
    wa = weights["all"][mask]
    wp_after = weights["para_after_first"][mask]
    ww_after = weights["wrong_after_first"][mask]
    wa_one = weights["all_one"][mask]
    static_grid = threshold_grid(score, include_empty=True)
    judge_grid = threshold_grid(verifier, include_empty=True)
    approvals = np.asarray([verifier >= threshold for threshold in judge_grid])
    best = None
    fallback = None
    for static_threshold in static_grid:
        static = score >= static_threshold
        misses = ~static
        promoted = approvals & misses[None, :]
        prs = float(static @ wp) + promoted @ wp_after
        wrongs = float(static @ ww) + promoted @ ww_after
        calls = promoted @ wa_one + ((~approvals) & misses[None, :]) @ wa
        for k, judge_threshold in enumerate(judge_grid):
            record = {
                "params": (float(static_threshold), float(judge_threshold)),
                "calib_para_reuse": float(prs[k]),
                "calib_wrong": float(wrongs[k]),
                "calib_background_judge_calls": float(calls[k]),
            }
            conservative = (-static_threshold, -judge_threshold)
            feasible_key = (record["calib_wrong"], record["calib_background_judge_calls"],
                            -record["calib_para_reuse"], conservative)
            fallback_key = (-record["calib_para_reuse"], record["calib_wrong"],
                            record["calib_background_judge_calls"], conservative)
            if record["calib_para_reuse"] >= 0.70 - 1e-12 and (best is None or feasible_key < best[0]):
                best = (feasible_key, record)
            if fallback is None or fallback_key < fallback[0]:
                fallback = (fallback_key, record)
    selected = best[1] if best else fallback[1]
    selected["feasible"] = best is not None
    return selected


VARIANCE_MAP = {
    6: .035445, 7: .028285, 8: .026436, 9: .021349, 10: .019371, 11: .012615,
    12: .011433, 13: .010228, 14: .009963, 15: .009253, 16: .011674, 17: .013015,
    18: .010897, 19: .011841, 20: .013081, 21: .010585, 22: .014255, 23: .012058,
    24: .013002, 25: .011715, 26: .008390, 27: .008839, 28: .010628, 29: .009899,
    30: .008033, 31: .004570, 32: .007335, 33: .008932, 34: .007290, 35: .007445,
    36: .007610, 37: .011423, 38: .011233, 39: .006783, 40: .005233, 41: .008720,
    42: .010005, 43: .011990, 44: .009770, 45: .018910, 46: .015130, 47: .021090,
    48: .015310,
}
EPSILON_Z = ndtri(1 - np.linspace(1e-6, 1 - 1e-6, 50))
EPSILON_KEEP = 1 - np.linspace(1e-6, 1 - 1e-6, 50)


class VCacheState:
    __slots__ = ("counts", "n", "beta", "dirty", "fit", "tau_cache")

    def __init__(self):
        self.counts = collections.defaultdict(int)
        self.n = 0
        self.beta = np.asarray([0.0, 1.0])
        self.dirty = True
        self.fit = None
        self.tau_cache = {}

    def observe(self, score: float, label: int):
        self.counts[(score, label)] += 1
        self.n += 1
        self.dirty = True
        self.tau_cache.clear()


def fit_vcache(state: VCacheState):
    if not state.dirty:
        return state.fit
    state.dirty = False
    if state.n < 6:
        state.fit = None
        return None
    labels_present = {label for (_, label), count in state.counts.items() if count}
    if len(labels_present) < 2:
        state.fit = None
        return None
    rows = [(score, label, count) for (score, label), count in state.counts.items()]
    x = np.asarray([row[0] for row in rows], dtype=float)
    y = np.asarray([row[1] for row in rows], dtype=float)
    count = np.asarray([row[2] for row in rows], dtype=float)
    beta = state.beta.copy()
    for _ in range(40):
        z = np.clip(beta[0] + beta[1] * x, -40, 40)
        probability = expit(z)
        residual = count * (y - probability)
        weight = count * probability * (1 - probability)
        g0 = float(residual.sum())
        g1 = float(residual @ x)
        h00 = float(weight.sum())
        h01 = float(weight @ x)
        h11 = float(weight @ (x * x))
        determinant = h00 * h11 - h01 * h01
        if determinant <= 1e-14 or not math.isfinite(determinant):
            break
        step0 = (h11 * g0 - h01 * g1) / determinant
        step1 = (-h01 * g0 + h00 * g1) / determinant
        scale = max(1.0, abs(step0) / 10.0, abs(step1) / 50.0)
        step0 /= scale
        step1 /= scale
        beta += (step0, step1)
        if max(abs(step0), abs(step1)) < 1e-8:
            break
    intercept, gamma = map(float, beta)
    state.beta = beta
    if not math.isfinite(intercept + gamma) or gamma <= 1e-6:
        state.fit = None
        return None
    threshold = float(np.clip(-intercept / gamma, 0, 1))
    positives = x[y == 1]
    negatives = x[y == 0]
    perfect = float(np.min(positives)) > float(np.max(negatives))
    if perfect:
        variance = VARIANCE_MAP.get(state.n, VARIANCE_MAP[48])
    else:
        z = np.clip(intercept + gamma * x, -40, 40)
        probability = expit(z)
        weight = count * probability * (1 - probability)
        h00 = float(weight.sum())
        h01 = float(weight @ x)
        h11 = float(weight @ (x * x))
        determinant = h00 * h11 - h01 * h01
        if determinant <= 1e-14:
            state.fit = None
            return None
        cov00, cov01, cov11 = h11 / determinant, -h01 / determinant, h00 / determinant
        grad0, grad1 = -1 / gamma, intercept / (gamma * gamma)
        variance = max(0.0, grad0 * grad0 * cov00 + 2 * grad0 * grad1 * cov01 + grad1 * grad1 * cov11)
    state.fit = (threshold, gamma, variance)
    return state.fit


def vcache_tau(state: VCacheState, score: float, delta: float):
    cache_key = (score, delta)
    if not state.dirty and cache_key in state.tau_cache:
        return state.tau_cache[cache_key]
    fit = fit_vcache(state)
    if fit is None:
        return None
    threshold, gamma, variance = fit
    shifted = np.clip(threshold + EPSILON_Z * math.sqrt(variance), 0, 1)
    likelihood = expit(gamma * (score - shifted))
    alpha = EPSILON_KEEP * likelihood
    tau = round(float(np.min(1 - delta / (1 - alpha))), 5)
    state.tau_cache[cache_key] = tau
    return tau


def run_vcache(cosine: np.ndarray, para: np.ndarray, stored: np.ndarray,
               stream: Stream, delta: float):
    states = {}
    reuse = np.zeros(len(stream.order), dtype=bool)
    fit_calls = 0
    for pos, index in enumerate(stream.order):
        key = stored[index]
        state = states.get(key)
        if state is None:
            state = states[key] = VCacheState()
        score = round(float(cosine[index]), 3)
        tau = vcache_tau(state, score, delta)
        if tau is not None:
            fit_calls += 1
        exploit = tau is not None and stream.uniforms[pos] > tau
        reuse[pos] = exploit
        if not exploit:
            state.observe(score, int(para[index]))
    return reuse, fit_calls


def stream_rates(reuses: list[np.ndarray], streams: list[Stream], para: np.ndarray):
    values = {"all_wrong": [], "all_reuse": [], "first_wrong": [], "first_reuse": []}
    for reuse, stream in zip(reuses, streams):
        labels = para[stream.order]
        values["all_wrong"].append(float(reuse[~labels].mean()))
        values["all_reuse"].append(float(reuse[labels].mean()))
        values["first_wrong"].append(float(reuse[stream.first & ~labels].mean()))
        values["first_reuse"].append(float(reuse[stream.first & labels].mean()))
    return {name: float(np.mean(rates)) for name, rates in values.items()}


def _vcache_worker(task):
    cosine, para, stored, stream, delta = task
    reuse, calls = run_vcache(cosine, para, stored, stream, delta)
    return reuse, calls


def run_vcache_batch(cosine: np.ndarray, para: np.ndarray, stored: np.ndarray,
                     streams: list[Stream], deltas):
    tasks = [(cosine, para, stored, stream, delta) for delta in deltas for stream in streams]
    # Five single-threaded workers are the experiment's fixed CPU ceiling.
    with multiprocessing.get_context("fork").Pool(processes=5) as pool:
        return pool.map(_vcache_worker, tasks)


def calibrate_vcache(cosine: np.ndarray, para: np.ndarray, stored: np.ndarray,
                     streams: list[Stream]):
    started = time.perf_counter()
    runs = run_vcache_batch(cosine, para, stored, streams, DELTAS)
    records = []
    for delta_index, delta in enumerate(DELTAS):
        selected_runs = runs[delta_index * len(streams):(delta_index + 1) * len(streams)]
        reuses = [run[0] for run in selected_runs]
        fit_calls = sum(run[1] for run in selected_runs)
        rates = stream_rates(reuses, streams, para)
        records.append({
            "delta": delta,
            "calib_para_reuse": rates["all_reuse"],
            "calib_wrong": rates["all_wrong"],
            "calib_exploration_rate": float(np.mean([1 - reuse.mean() for reuse in reuses])),
            "fit_calls": fit_calls,
            "seconds": (time.perf_counter() - started) / len(DELTAS),
        })
    feasible = [record for record in records if record["calib_para_reuse"] >= 0.70 - 1e-12]
    if feasible:
        selected = min(feasible, key=lambda row: (row["calib_wrong"], row["calib_exploration_rate"],
                                                   -row["calib_para_reuse"], row["delta"]))
    else:
        selected = min(records, key=lambda row: (-row["calib_para_reuse"], row["calib_wrong"],
                                                  row["calib_exploration_rate"], row["delta"]))
    selected = dict(selected)
    selected["feasible"] = bool(feasible)
    selected["grid"] = records
    return selected


def cascade_outputs(nli, judge, streams, params):
    lo, hi, tj = params
    outputs = []
    for stream in streams:
        n = nli[stream.order]
        j = judge[stream.order]
        middle = (n >= lo) & (n < hi)
        outputs.append((n >= hi) | (middle & (j >= tj)))
    return outputs


def krites_outputs(cosine, judge, streams, params):
    static_threshold, judge_threshold = params
    outputs = []
    for stream in streams:
        static = cosine[stream.order] >= static_threshold
        approved = judge[stream.order] >= judge_threshold
        outputs.append(static | (~stream.first & approved))
    return outputs


def bootstrap_plan(aid: np.ndarray, para: np.ndarray, test: np.ndarray):
    groups = sorted(set(aid[test & ~para]))
    group_index = {value: index for index, value in enumerate(groups)}
    item_group = np.asarray([group_index.get(value, -1) for value in aid], dtype=np.int32)
    rng = random.Random(0)
    draws = np.empty((N_BOOT, len(groups)), dtype=np.int16)
    for row in range(N_BOOT):
        selected = [rng.randrange(len(groups)) for _ in groups]
        draws[row] = np.bincount(selected, minlength=len(groups))
    return groups, item_group, draws


def summarize_test(reuses, streams, para, item_group, draws):
    point = stream_rates(reuses, streams, para)
    boot = {}
    group_count = draws.shape[1]
    for metric, first_only in (("all_wrong", False), ("first_wrong", True)):
        seed_rates = []
        for reuse, stream in zip(reuses, streams):
            labels = para[stream.order]
            select = ~labels
            if first_only:
                select &= stream.first
            groups = item_group[stream.order[select]]
            numerator = np.bincount(groups, weights=reuse[select].astype(float), minlength=group_count)
            denominator = np.bincount(groups, minlength=group_count)
            seed_rates.append((draws @ numerator) / (draws @ denominator))
        boot[metric] = np.mean(seed_rates, axis=0)
    result = dict(point)
    result["all_wrong_ci95"] = percentile_ci(boot["all_wrong"])
    result["first_wrong_ci95"] = percentile_ci(boot["first_wrong"])
    return result, boot


def percentile_ci(values):
    ordered = np.sort(np.asarray(values, dtype=float))
    return [float(ordered[50]), float(ordered[1949])]


def rounded_record(record):
    out = {}
    for key, value in record.items():
        if key == "grid":
            continue
        if isinstance(value, float):
            out[key] = round(value, 8)
        elif isinstance(value, tuple):
            out[key] = [round(float(item), 8) for item in value]
        else:
            out[key] = value
    return out


def pct(value):
    return f"{100 * value:.2f}%"


def ci_text(point, interval):
    return f"{pct(point)} [{pct(interval[0])}, {pct(interval[1])}]"


def write_result(output):
    rows = []
    for ds in DATASETS:
        for style in STYLES:
            for method in ("cascade", "vcache_minilm", "vcache_bge_small", "krites_minilm", "krites_bge_small"):
                row = output["results"][ds][style][method]
                metrics = row["test"]
                calibration = row["calibration"]
                status = "feasible" if calibration["feasible"] else "infeasible"
                if method == "cascade":
                    call_rate = calibration["calib_judge_calls"]
                    call_label = "judge"
                elif method.startswith("vcache_"):
                    call_rate = calibration["calib_exploration_rate"]
                    call_label = "explore"
                else:
                    call_rate = calibration["calib_background_judge_calls"]
                    call_label = "background judge"
                rows.append(
                    f"| {ds} | {style} | {method} | {ci_text(metrics['all_wrong'], metrics['all_wrong_ci95'])} | "
                    f"{pct(metrics['all_reuse'])} | {ci_text(metrics['first_wrong'], metrics['first_wrong_ci95'])} | "
                    f"{pct(metrics['first_reuse'])} | {pct(calibration['calib_para_reuse'])} ({status}) | "
                    f"{pct(call_rate)} {call_label} | {row.get('verdict_vs_cascade', 'reference')} |"
                )
    feasible = []
    verdict_counts = collections.Counter()
    first_verdict_counts = collections.Counter()
    for ds in DATASETS:
        for style in STYLES:
            for method, row in output["results"][ds][style].items():
                if method.startswith("vcache_"):
                    feasible.append(row["calibration"]["feasible"])
                if method != "cascade":
                    verdict_counts[row["verdict_vs_cascade"]] += 1
                    first_verdict_counts[row["first_verdict_vs_cascade"]] += 1
    text = f"""# Repeated-request stream comparison

Each split uses five 20x Zipf(1.0) streams. Wrong reuse is the share of wrong-meaning requests served a cached answer; lower is better. Reuse is paraphrase reuse. Intervals are paired-design 95% `aid`-cluster bootstrap intervals. Calibration reuse shows whether the fixed 70% operating target was reached.

| Dataset | Style | Policy | All-request wrong reuse [95% CI] | All reuse | First-occurrence wrong reuse [95% CI] | First reuse | Calibration reuse | Calibration expensive-call rate | Versus cascade (all) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(rows)}

## Verdicts

- **Primary all-request comparison:** the cascade is safer in {verdict_counts['cascade_better']} of 24 baseline cells, a baseline is safer in {verdict_counts['baseline_better']}, and {verdict_counts['inconclusive']} are inconclusive under the preregistered paired-CI rule.
- **First-user diagnostic:** without matching first-user reuse, the cascade has lower first-occurrence wrong reuse in {first_verdict_counts['cascade_better']} of 24 cells, a baseline has lower wrong reuse in {first_verdict_counts['baseline_better']}, and {first_verdict_counts['inconclusive']} are inconclusive. Krites obtains its low first-occurrence wrong reuse by serving almost none of those requests; promotions cannot help an exact key's first occurrence.
- **vCache feasibility:** {sum(feasible)} of {len(feasible)} dataset/style/embedder cells reached 70% calibration reuse. This is the preregistered cell-wise answer to whether repetition makes vCache feasible.

## Caveats

- Requests reuse fixed stored/incoming candidate pairs. The test does not model global nearest-neighbor candidate changes or adding generated answers to a mutable cache.
- Popularity rank and arrival order vary over five seeds, but the only registered popularity shape is Zipf exponent 1.0 and every item is forced to appear once.
- Judge work is simulated from existing pair scores. No new model inference or latency measurement is claimed.
- vCache receives optimistic oracle feedback only when it explores. Its implementation is independent and uses the equations and numerical choices already documented in `i2_baselines`; official CC BY-NC-ND code was neither copied nor imported.
"""
    (HERE / "RESULT.md").write_text(text)


def main():
    cosine_archive = np.load(BASELINE_DIR / "scores_cosine.npz")
    nli_archive = np.load(CASCADE_DIR / "scores_nli.npz")
    judge_archive = np.load(CASCADE_DIR / "scores_judge.npz")
    partial_path = HERE / "results.partial.json"
    if partial_path.exists():
        with open(partial_path) as handle:
            output = json.load(handle)
    else:
        output = {
            "design": {"zipf_alpha": ZIPF_ALPHA, "request_multiplier": REQUEST_MULTIPLIER,
                       "seeds": list(SEEDS), "bootstrap_replicates": N_BOOT},
            "results": {},
            "validation": {},
        }
    for ds in DATASETS:
        items, para, calib, aid, stored, keys = load_dataset(ds)
        calibration_streams = [make_stream(calib, seed) for seed in SEEDS]
        test_streams = [make_stream(~calib, seed) for seed in SEEDS]
        calibration_weights = metric_weights(calibration_streams, para, calib)
        _, item_group, draws = bootstrap_plan(aid, para, ~calib)
        output["results"].setdefault(ds, {})
        validation = output["validation"].setdefault(ds, {})
        validation.update({
            "items": len(items),
            "calibration_items": int(calib.sum()),
            "test_items": int((~calib).sum()),
            "calibration_requests_per_seed": len(calibration_streams[0].order),
            "test_requests_per_seed": len(test_streams[0].order),
            "unique_keys": len(set(keys)),
        })
        for style in STYLES:
            if style in output["results"][ds]:
                continue
            started = time.perf_counter()
            nli = nli_archive[f"{ds}_{style}"].astype(float)
            judge = judge_archive[f"{ds}_{style}"].astype(float)
            assert len(nli) == len(judge) == len(items)
            cascade_cal = calibrate_cascade(nli, judge, calib, calibration_weights)
            cascade_reuse = cascade_outputs(nli, judge, test_streams, cascade_cal["params"])
            cascade_test, cascade_boot = summarize_test(cascade_reuse, test_streams, para, item_group, draws)
            methods = {
                "cascade": {"calibration": rounded_record(cascade_cal), "test": cascade_test}
            }
            for embedder in EMBEDDERS:
                score = cosine_archive[f"{embedder}_{ds}_{style}"].astype(float)
                assert len(score) == len(items)
                vcache_cal = calibrate_vcache(score, para, stored, calibration_streams)
                test_started = time.perf_counter()
                selected_runs = run_vcache_batch(score, para, stored, test_streams, (vcache_cal["delta"],))
                vcache_reuse = [run[0] for run in selected_runs]
                test_fit_calls = sum(run[1] for run in selected_runs)
                vcache_test, vcache_boot = summarize_test(vcache_reuse, test_streams, para, item_group, draws)
                vcache_test["fit_calls"] = test_fit_calls
                vcache_test["seconds"] = time.perf_counter() - test_started
                methods[f"vcache_{embedder}"] = {
                    "calibration": rounded_record(vcache_cal), "test": vcache_test
                }

                krites_cal = calibrate_krites(score, judge, calib, calibration_weights)
                krites_reuse = krites_outputs(score, judge, test_streams, krites_cal["params"])
                krites_test, krites_boot = summarize_test(krites_reuse, test_streams, para, item_group, draws)
                methods[f"krites_{embedder}"] = {
                    "calibration": rounded_record(krites_cal), "test": krites_test
                }
                for name, boot in ((f"vcache_{embedder}", vcache_boot), (f"krites_{embedder}", krites_boot)):
                    all_interval = percentile_ci(boot["all_wrong"] - cascade_boot["all_wrong"])
                    first_interval = percentile_ci(boot["first_wrong"] - cascade_boot["first_wrong"])
                    methods[name]["paired_wrong_minus_cascade_ci95"] = all_interval
                    methods[name]["first_paired_wrong_minus_cascade_ci95"] = first_interval
                    methods[name]["verdict_vs_cascade"] = ("cascade_better" if all_interval[0] > 0 else
                                                            "baseline_better" if all_interval[1] < 0 else "inconclusive")
                    methods[name]["first_verdict_vs_cascade"] = ("cascade_better" if first_interval[0] > 0 else
                                                                  "baseline_better" if first_interval[1] < 0 else "inconclusive")
            methods["cascade"]["test"] = {key: (round(value, 8) if isinstance(value, float) else
                                                        [round(item, 8) for item in value])
                                             for key, value in methods["cascade"]["test"].items()}
            for name, row in methods.items():
                row["test"] = {key: (round(value, 8) if isinstance(value, float) else
                                      [round(item, 8) for item in value] if isinstance(value, list) else value)
                               for key, value in row["test"].items()}
                if name == "cascade":
                    row["verdict_vs_cascade"] = "reference"
                    row["first_verdict_vs_cascade"] = "reference"
            output["results"][ds][style] = methods
            output["validation"][ds][style] = {"seconds": round(time.perf_counter() - started, 3)}
            with open(HERE / "progress.log", "a") as handle:
                handle.write(f"{ds} {style} complete in {output['validation'][ds][style]['seconds']} s\n")
            with open(HERE / "results.partial.json", "w") as handle:
                json.dump(output, handle, indent=2)
    with open(HERE / "results.json", "w") as handle:
        json.dump(output, handle, indent=2)
    write_result(output)


if __name__ == "__main__":
    main()
