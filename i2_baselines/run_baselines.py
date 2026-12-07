#!/usr/bin/env python3
"""CPU-only published-baseline comparison preregistered in PREREG.md.

Stages: embeddings, grounded, analyze, or all. Source experiment is read-only.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "i2_rewrite_cascade"
STYLES = ("clean", "K", "KT")
DATASETS = ("asqa", "ambig")
MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge_small": "BAAI/bge-small-en-v1.5",
}
DELTAS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)
QGRID = np.linspace(0, 100, 41)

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


def load_dataset(ds: str):
    base = SRC / "data" / ds
    entries = {entry["eid"]: entry for entry in json.load(open(base / "entries.json"))}
    items = []
    for pair in json.load(open(base / "facet_pairs.json")):
        items.append({"kind": "facet", "stored": pair["stored"], "key": pair["incoming"],
                      "text": entries[pair["incoming"]]["q"]})
    for row in json.load(open(base / "paraphrases.json")):
        for index, text in enumerate(row["paras"]):
            text = re.sub(r"^\s*(question|rewrite)\s*\d*\s*[:.)-]\s*", "", text, flags=re.I)
            items.append({"kind": "para", "stored": row["eid"], "key": f"{row['eid']}#p{index}", "text": text})
    para = np.array([item["kind"] == "para" for item in items])
    cal = np.array([entries[item["stored"]]["split"] == "calib" for item in items])
    aid = np.array([entries[item["stored"]]["aid"] for item in items])
    return entries, items, para, cal, aid


def incoming(items, style):
    return [NOISE[style](item["text"], item["key"]) for item in items]


def boots(para, cal, aid):
    by = collections.defaultdict(list)
    for index in np.where(~cal & ~para)[0]:
        by[aid[index]].append(index)
    groups = sorted(by)
    rng = random.Random(0)
    return [np.concatenate([by[key] for key in [rng.choice(groups) for _ in groups]]) for _ in range(2000)]


def ci(values):
    ordered = sorted(float(value) for value in values)
    return [round(ordered[50], 4), round(ordered[1949], 4)]


def summarize(reuse, para, cal, boot_indices):
    test = ~cal
    return {
        "wrong": round(float(np.mean(reuse[test & ~para])), 4),
        "ci95": ci(np.mean(reuse[index]) for index in boot_indices),
        "para_reuse": round(float(np.mean(reuse[test & para])), 4),
    }


def single_threshold(scores, para, cal):
    values = sorted(scores[cal & para], reverse=True)
    return float(values[int(math.ceil(0.70 * len(values))) - 1])


def calibrate_cascade(nli_scores, judge_scores, para, cal, budget=.20):
    n = nli_scores[cal]
    j = judge_scores[cal]
    p = para[cal]
    qn, qj = np.percentile(n, QGRID), np.percentile(j, QGRID)
    best = None
    for lo in qn:
        for hi in qn[qn >= lo]:
            middle = (n >= lo) & (n < hi)
            calls = middle.mean()
            if calls > budget + 1e-9:
                continue
            for threshold_judge in qj:
                reuse = (n >= hi) | (middle & (j >= threshold_judge))
                para_reuse = reuse[p].mean()
                if para_reuse < .70:
                    continue
                key = (reuse[~p].mean(), calls, -para_reuse)
                if best is None or key < best[0]:
                    best = (key, (float(lo), float(hi), float(threshold_judge)))
    return best[1]


def stage_embeddings():
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(6)
    timings = {}
    arrays = {}
    for model_key, model_name in MODELS.items():
        started = time.perf_counter()
        model = SentenceTransformer(model_name, device="cpu")
        for ds in DATASETS:
            entries, items, _, _, _ = load_dataset(ds)
            stored_ids = sorted({item["stored"] for item in items})
            stored_texts = [entries[eid]["q"] for eid in stored_ids]
            unique_texts = list(dict.fromkeys(stored_texts + sum((incoming(items, style) for style in STYLES), [])))
            encoded = model.encode(unique_texts, batch_size=128, normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False)
            lookup = {text: encoded[index] for index, text in enumerate(unique_texts)}
            for style in STYLES:
                left = np.stack([lookup[entries[item["stored"]]["q"]] for item in items])
                right = np.stack([lookup[text] for text in incoming(items, style)])
                arrays[f"{model_key}_{ds}_{style}"] = np.einsum("ij,ij->i", left, right).astype(np.float32)
        timings[model_key] = {"seconds": round(time.perf_counter() - started, 3),
                              "model": model_name}
        del model
    np.savez_compressed(HERE / "scores_cosine.npz", **arrays)
    json.dump(timings, open(HERE / "timings_embeddings.json", "w"), indent=2)


def asqa_corpus():
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("din0s/asqa", "data/train-00000-of-00001-87b7d64f7913b544.parquet",
                           repo_type="dataset")
    frame = pd.read_parquet(path)
    passages = {}
    for annotations in frame["annotations"]:
        for annotation in annotations:
            for record in annotation["knowledge"]:
                content = record.get("content")
                if content:
                    text = " ".join(str(content).split())
                    passages[hashlib.sha1(text.encode()).hexdigest()] = text
    return list(passages), list(passages.values())


def tokens(text):
    return re.findall(r"\w+", text.lower())


def stage_grounded():
    from rank_bm25 import BM25Okapi

    doc_ids, passages = asqa_corpus()
    bm25 = BM25Okapi([tokens(text) for text in passages])
    entries, items, _, _, _ = load_dataset("asqa")
    query_texts = list(dict.fromkeys(
        [entries[item["stored"]]["q"] for item in items] +
        sum((incoming(items, style) for style in STYLES), [])
    ))
    retrieval_started = time.perf_counter()
    retrieved = {}
    for text in query_texts:
        scores = bm25.get_scores(tokens(text))
        top = np.argpartition(scores, -5)[-5:]
        top = top[np.argsort(scores[top])[::-1]]
        retrieved[text] = [int(index) for index in top]
    retrieval_seconds = time.perf_counter() - retrieval_started

    arrays = {}
    support_started = time.perf_counter()
    for style in STYLES:
        g2, support = [], []
        for item, new_text in zip(items, incoming(items, style)):
            stored_text = entries[item["stored"]]["q"]
            old_docs, new_docs = retrieved[stored_text], retrieved[new_text]
            union = set(old_docs) | set(new_docs)
            g2.append(len(set(old_docs) & set(new_docs)) / len(union) if union else 0.0)
            evidence_tokens = {token for index in new_docs for token in tokens(passages[index])
                               if token not in STOP and len(token) >= 3}
            answer_scores = []
            for answer in entries[item["stored"]]["answers"]:
                answer_tokens = {token for token in tokens(answer) if token not in STOP and len(token) >= 3}
                answer_scores.append(len(answer_tokens & evidence_tokens) / len(answer_tokens)
                                     if answer_tokens else 0.0)
            support.append(max(answer_scores, default=0.0))
        arrays[f"asqa_{style}_overlap"] = np.asarray(g2, dtype=np.float32)
        arrays[f"asqa_{style}_support"] = np.asarray(support, dtype=np.float32)
    np.savez_compressed(HERE / "scores_grounded.npz", **arrays)
    json.dump({"documents": len(passages), "queries": len(query_texts), "top_k": 5,
               "retrieval_seconds": round(retrieval_seconds, 3),
               "support_seconds": round(time.perf_counter() - support_started, 3),
               "support": "paper-default lexical content-token overlap",
               "failed_nli_attempt_seconds": 1800},
              open(HERE / "timings_grounded.json", "w"), indent=2)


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


def vcache_tau(observations, score, delta):
    from scipy.special import expit
    from scipy.stats import norm
    from sklearn.linear_model import LogisticRegression

    if len(observations) < 6:
        return None
    similarities = np.asarray([row[0] for row in observations])
    labels = np.asarray([row[1] for row in observations])
    if len(np.unique(labels)) < 2:
        return None
    design = np.column_stack([np.ones(len(similarities)), similarities])
    try:
        regression = LogisticRegression(penalty=None, solver="lbfgs", tol=1e-8,
                                        max_iter=1000, fit_intercept=False)
        regression.fit(design, labels)
        intercept, gamma = regression.coef_[0]
        gamma = max(float(gamma), 1e-6)
        t_hat = float(np.clip(-intercept / gamma, 0, 1))
        perfect = np.min(similarities[labels == 1]) > np.max(similarities[labels == 0])
        if perfect:
            variance = VARIANCE_MAP.get(len(similarities), VARIANCE_MAP[48])
        else:
            probabilities = regression.predict_proba(design)[:, 1]
            weights = probabilities * (1 - probabilities)
            hessian = design.T @ (weights[:, None] * design)
            covariance = np.linalg.inv(hessian)
            gradient = np.array([-1 / gamma, intercept / gamma ** 2])
            variance = max(0.0, float(gradient @ covariance @ gradient))
        eps = np.linspace(1e-6, 1 - 1e-6, 50)
        t_prime = np.clip(t_hat + norm.ppf(1 - eps) * math.sqrt(variance), 0, 1)
        likelihood = expit(gamma * (round(float(score), 3) - t_prime))
        alpha = (1 - eps) * likelihood
        tau = 1 - delta / (1 - alpha)
        return round(float(np.min(tau)), 5)
    except Exception:
        return None


def run_vcache(scores, items, mask, delta, seed):
    rng = random.Random(seed)
    order = list(np.where(mask)[0])
    rng.shuffle(order)
    observations = collections.defaultdict(list)
    reuse = np.zeros(len(items), dtype=float)
    fit_calls = 0
    started = time.perf_counter()
    for index in order:
        item = items[index]
        score = round(float(scores[index]), 3)
        tau = vcache_tau(observations[item["stored"]], score, delta)
        if tau is not None:
            fit_calls += 1
        exploit = tau is not None and rng.random() > tau
        reuse[index] = float(exploit)
        if not exploit:
            observations[item["stored"]].append((score, int(item["kind"] == "para")))
    return reuse, fit_calls, time.perf_counter() - started


def calibrate_grounded(g1, g2, g4, para, cal):
    thresholds = [np.unique(np.percentile(score[cal], QGRID)) for score in (g1, g2, g4)]
    best = None
    for t1 in thresholds[0]:
        pass1 = g1 >= t1
        for t2 in thresholds[1]:
            pass12 = pass1 & (g2 >= t2)
            for t4 in thresholds[2]:
                reuse = pass12 & (g4 >= t4)
                para_reuse = float(np.mean(reuse[cal & para]))
                if para_reuse < .70:
                    continue
                wrong = float(np.mean(reuse[cal & ~para]))
                key = (wrong, -para_reuse, -float(t1), -float(t2), -float(t4))
                if best is None or key < best[0]:
                    best = (key, (float(t1), float(t2), float(t4)), reuse)
    return best


def paired_ci(base, cascade, boot_indices):
    return ci(np.mean(base[index]) - np.mean(cascade[index]) for index in boot_indices)


def stage_analyze():
    cosine = np.load(HERE / "scores_cosine.npz")
    grounded = np.load(HERE / "scores_grounded.npz") if (HERE / "scores_grounded.npz").exists() else None
    nli = np.load(SRC / "scores_nli.npz")
    judge = np.load(SRC / "scores_judge.npz")
    prior = json.load(open(SRC / "results.json"))
    embedding_timing = json.load(open(HERE / "timings_embeddings.json"))
    grounded_timing = json.load(open(HERE / "timings_grounded.json")) if (HERE / "timings_grounded.json").exists() else None
    output = {"methods": {}, "timings": {"embeddings": embedding_timing, "grounded": grounded_timing},
              "deviations": []}
    decisions = {}
    for ds in DATASETS:
        entries, items, para, cal, aid = load_dataset(ds)
        boot_indices = boots(para, cal, aid)
        output["methods"][ds] = {}
        decisions[ds] = {}
        for style in STYLES:
            condition = output["methods"][ds][style] = {}
            condition_decisions = decisions[ds][style] = {}
            ns = nli[f"{ds}_{style}"].astype(float)
            js = judge[f"{ds}_{style}"].astype(float)
            nli_reuse = ns >= single_threshold(ns, para, cal)
            judge_reuse = js >= single_threshold(js, para, cal)
            condition["nli"] = summarize(nli_reuse, para, cal, boot_indices)
            condition["judge"] = summarize(judge_reuse, para, cal, boot_indices)
            condition_decisions["nli"] = nli_reuse
            condition_decisions["judge"] = judge_reuse
            cascade_record = prior[ds][style]["cascade_raw"]["0.2"]
            lo, hi, tj = calibrate_cascade(ns, js, para, cal)
            middle = (ns >= lo) & (ns < hi)
            cascade_reuse = (ns >= hi) | (middle & (js >= tj))
            condition["cascade"] = dict(summarize(cascade_reuse, para, cal, boot_indices),
                                         judge_calls=cascade_record["judge_calls"],
                                         thresholds=[round(lo, 6), round(hi, 6), round(tj, 6)])
            condition_decisions["cascade"] = cascade_reuse
            for model_key in MODELS:
                score = cosine[f"{model_key}_{ds}_{style}"].astype(float)
                threshold = single_threshold(score, para, cal)
                static_reuse = score >= threshold
                static_name = f"cosine_{model_key}"
                condition[static_name] = dict(summarize(static_reuse, para, cal, boot_indices),
                                              threshold=round(threshold, 6))
                condition_decisions[static_name] = static_reuse
                judge_threshold = single_threshold(js, para, cal)
                krites_name = f"krites_{model_key}"
                krites = dict(summarize(static_reuse, para, cal, boot_indices),
                              static_threshold=round(threshold, 6),
                              verifier_threshold=round(judge_threshold, 6),
                              background_judge_calls=round(float(np.mean((~static_reuse)[~cal])), 4),
                              promoted_current_requests=0)
                condition[krites_name] = krites
                condition_decisions[krites_name] = static_reuse

                calibration = []
                for delta in DELTAS:
                    seed_reuse = []
                    calls = seconds = 0
                    for seed in range(5):
                        reuse, count, elapsed = run_vcache(score, items, cal, delta, seed)
                        seed_reuse.append(reuse); calls += count; seconds += elapsed
                    mean_reuse = np.mean(seed_reuse, axis=0)
                    pr = float(np.mean(mean_reuse[cal & para]))
                    wr = float(np.mean(mean_reuse[cal & ~para]))
                    calibration.append((wr, calls, -pr, delta, pr, seconds))
                feasible = [record for record in calibration if record[4] >= .70]
                vcache_name = f"vcache_{model_key}"
                if not feasible:
                    highest_reuse = max(calibration, key=lambda record: record[4])
                    condition[vcache_name] = {
                        "status": "infeasible",
                        "max_calibration_para_reuse": round(highest_reuse[4], 4),
                        "delta_at_max_reuse": highest_reuse[3],
                        "calibration_policy_cpu_ms_per_request": round(
                            1000 * highest_reuse[5] / (5 * int(np.sum(cal))), 4),
                        "note": "no test estimate because no preregistered operating point met 70%",
                    }
                    continue
                selected = min(feasible)
                delta = selected[3]
                seed_reuse = []
                calls = 0
                seconds = 0.0
                for seed in range(5):
                    reuse, count, elapsed = run_vcache(score, items, ~cal, delta, seed)
                    seed_reuse.append(reuse); calls += count; seconds += elapsed
                mean_reuse = np.mean(seed_reuse, axis=0)
                condition[vcache_name] = dict(summarize(mean_reuse, para, cal, boot_indices),
                                              delta=delta, seeds=5,
                                              exploration_rate=round(float(1 - np.mean(mean_reuse[~cal])), 4),
                                              logistic_fits=calls,
                                              policy_cpu_ms_per_request=round(1000 * seconds / (5 * int(np.sum(~cal))), 4))
                condition_decisions[vcache_name] = mean_reuse

            if ds == "asqa" and grounded is not None:
                g1 = cosine[f"minilm_{ds}_{style}"].astype(float)
                g2 = grounded[f"asqa_{style}_overlap"].astype(float)
                g4 = grounded[f"asqa_{style}_support"].astype(float)
                selected = calibrate_grounded(g1, g2, g4, para, cal)
                if selected is None:
                    condition["groundedcache"] = {"status": "infeasible"}
                else:
                    _, parameters, reuse = selected
                    condition["groundedcache"] = dict(summarize(reuse, para, cal, boot_indices),
                                                        thresholds=[round(value, 6) for value in parameters],
                                                        bm25_calls=2, lexical_support_checks=1)
                    condition_decisions["groundedcache"] = reuse
            else:
                condition["groundedcache"] = {"status": "not_run", "reason": "no licensed paired evidence corpus"}

            for name, reuse in condition_decisions.items():
                if name == "cascade":
                    continue
                interval = paired_ci(reuse, cascade_reuse, boot_indices)
                condition[name]["paired_wrong_minus_cascade_ci95"] = interval
                condition[name]["verdict_vs_cascade"] = ("cascade_better" if interval[0] > 0 else
                                                           "baseline_better" if interval[1] < 0 else "inconclusive")

    np.savez_compressed(HERE / "decisions.npz", **{
        f"{ds}_{style}_{name}": np.asarray(value)
        for ds, styles in decisions.items() for style, methods in styles.items()
        for name, value in methods.items()
    })
    json.dump(output, open(HERE / "results.json", "w"), indent=2)
    write_result(output)


def fmt(record):
    if "wrong" not in record:
        return record.get("status", "missing")
    lo, hi = record["ci95"]
    return f"{100 * record['wrong']:.2f}% [{100 * lo:.2f}, {100 * hi:.2f}]"


def write_result(output):
    rows = []
    ordered = ["cascade", "nli", "judge", "cosine_minilm", "cosine_bge_small",
               "vcache_minilm", "vcache_bge_small", "krites_minilm", "krites_bge_small", "groundedcache"]
    for ds in DATASETS:
        for style in STYLES:
            records = output["methods"][ds][style]
            for method in ordered:
                record = records.get(method, {"status": "missing"})
                para = f"{100 * record['para_reuse']:.2f}%" if "para_reuse" in record else "—"
                verdict = record.get("verdict_vs_cascade", "reference" if method == "cascade" else "—")
                if method == "cascade":
                    cost = f"1 NLI + {record['judge_calls']:.3f} judge"
                elif method == "nli":
                    cost = "1 NLI"
                elif method == "judge":
                    cost = "1 judge"
                elif method.startswith("cosine_"):
                    cost = "1 embedding + dot"
                elif method.startswith("vcache_"):
                    ms = record.get("calibration_policy_cpu_ms_per_request")
                    cost = f"1 embedding + {ms:.3f} ms policy" if ms is not None else "—"
                elif method.startswith("krites_"):
                    cost = f"1 embedding + dot + {record['background_judge_calls']:.3f} background judge"
                elif method == "groundedcache" and record.get("status") != "not_run":
                    cost = "1 embedding + 2 BM25 + lexical"
                else:
                    cost = "—"
                rows.append(f"| {ds} | {style} | {method} | {fmt(record)} | {para} | {cost} | {verdict} |")
    timing = output["timings"]
    embedding_text_count = 0
    for ds in DATASETS:
        entries, items, _, _, _ = load_dataset(ds)
        embedding_text_count += len(set(
            [entries[item["stored"]]["q"] for item in items] +
            sum((incoming(items, style) for style in STYLES), [])
        ))
    minilm_ms = 1000 * timing["embeddings"]["minilm"]["seconds"] / embedding_text_count
    bge_ms = 1000 * timing["embeddings"]["bge_small"]["seconds"] / embedding_text_count
    retrieval_ms = (1000 * timing["grounded"]["retrieval_seconds"] / timing["grounded"]["queries"]
                    if timing["grounded"] else float("nan"))
    lexical_ms = (1000 * timing["grounded"]["support_seconds"] / (13650 * len(STYLES))
                  if timing["grounded"] else float("nan"))
    vcache_maxima = [
        record["max_calibration_para_reuse"]
        for styles in output["methods"].values() for methods in styles.values()
        for name, record in methods.items()
        if name.startswith("vcache_") and "max_calibration_para_reuse" in record
    ]
    text = f"""# Published-baseline comparison

Wrong reuse is the percentage of held-out wrong-meaning pairs served from cache; lower is better. Brackets are the preregistered 95% `aid`-cluster bootstrap interval. Every feasible method is calibrated to at least 70% paraphrase reuse on calibration data. `cascade` is the existing raw-query 20% judge-budget result.

| Dataset | Style | Method | Wrong reuse [95% CI] | Test paraphrase reuse | Cost per check/request | Versus cascade (paired CI) |
|---|---|---|---:|---:|---|---|
{chr(10).join(rows)}

## Verdicts

- **vCache:** Infeasible at the 70% operating point for both CPU embedders. Its best calibration paraphrase reuse ranged from {100 * min(vcache_maxima):.2f}% to {100 * max(vcache_maxima):.2f}% across cells. The pair-controlled fresh stream gives each cached question too little feedback to clear vCache's six-observation cold start often enough. Ground-truth feedback on explorations was optimistic, so this is a workload-fit failure rather than a verifier-quality failure.
- **Krites:** Identical to its static cosine serving policy on every fresh pair, by design. Its asynchronous judge can improve only later reuse of a promoted key; there are no repeated incoming keys here. It therefore adds background judge work without changing current-request safety.
- **GroundedCache:** See ASQA rows. AmbigQA is not run because the supplied data has no licensed evidence corpus. The implementation uses ASQA annotation `knowledge.content`, BM25 top-5 evidence, evidence-set overlap, fixed corpus versions, and the paper's default lexical support gate.
- **Static cosine:** Included as the serving baseline underlying Krites and to expose embedding sensitivity.

A baseline is declared worse than the cascade only where `baseline - cascade` has a paired bootstrap interval entirely above zero. `inconclusive` means that interval includes zero; it does not establish equivalence.

## Cost and implementation notes

- MiniLM embedding pass: {timing['embeddings']['minilm']['seconds']:.3f} CPU-s total ({minilm_ms:.3f} ms per encoded text). BGE-small pass: {timing['embeddings']['bge_small']['seconds']:.3f} CPU-s total ({bge_ms:.3f} ms per encoded text). Each policy check then needs one dot product; cached/stored embeddings are precomputed.
- GroundedCache: {timing['grounded']['retrieval_seconds'] if timing['grounded'] else '—'} CPU-s for BM25 retrieval ({retrieval_ms:.3f} ms per unique query) and {timing['grounded']['support_seconds'] if timing['grounded'] else '—'} CPU-s for lexical evidence-support scoring ({lexical_ms:.3f} ms per pair) over all ASQA conditions. Each pair uses two BM25 lookups (stored and incoming, memoized in this run) and one lexical support check.
- Krites `background_judge_calls` in `results.json` is calls per test request. Judge scores were precomputed, so no new judge latency is claimed.
- vCache `policy_cpu_ms_per_request` excludes embedding time and reports online logistic-policy CPU cost. Exploration invokes the answer backend in deployment; this experiment supplies correctness feedback directly and does not run a generator.
- Cascade and single-check costs were generated by the source experiment; this report preserves its judge-call fraction and does not invent missing wall-clock measurements.

## Deviations and caveats

- The official [vCache repository](https://github.com/vcache-project/vCache) is CC BY-NC-ND 3.0, not permissively licensed. This experiment independently implements the published policy equations instead of copying or importing that code. The inspected revision was `50694eebf0c870231030f73707cb6543d47f0411`.
- vCache is pair-controlled to retain exactly the cascade candidates. Its full system would add incorrect explorations to a global mutable nearest-neighbor cache, which can change later candidates; that behavior is intentionally excluded because it would stop measuring the same pairs.
- The official package default embedder is OpenAI `text-embedding-3-small`, which is proprietary, API-only, and outside the CPU/no-credential rules. The paper's GTE-large model was not added because the two requested small CPU models already consumed the bounded run and GTE-large is not the package default.
- GroundedCache is a policy-level adaptation. The source paper uses a RAG system and defaults to lexical answer support. The preregistered CPU DeBERTa-large NLI support run did not finish within the fixed 30-minute command budget and produced no scores, so the completed run uses the paper's deterministic lexical content-token support gate rather than changing to a smaller unregistered NLI model. ASQA's `knowledge` field is nested under annotations; records with null content are excluded. G3 always passes because this is a static corpus.
- Krites verifier thresholds are recorded but cannot affect a triggering request. Counting its precomputed judge as a synchronous hit would contradict the published algorithm.

## Sources

- [vCache paper](https://arxiv.org/abs/2502.03771) and [official code](https://github.com/vcache-project/vCache)
- [GroundedCache paper](https://arxiv.org/abs/2605.27494)
- [Krites paper](https://arxiv.org/abs/2602.13165)

Content from the linked papers and repository was rephrased for compliance with licensing restrictions.
"""
    (HERE / "RESULT.md").write_text(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("embeddings", "grounded", "analyze", "all"))
    args = parser.parse_args()
    if args.stage in ("embeddings", "all"):
        stage_embeddings()
    if args.stage in ("grounded", "all"):
        stage_grounded()
    if args.stage in ("analyze", "all"):
        stage_analyze()


if __name__ == "__main__":
    main()
