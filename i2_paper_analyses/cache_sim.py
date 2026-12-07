#!/usr/bin/env python3
"""Multi-entry cache simulation fixed in PREREG.md; CPU embeddings only."""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "i2_rewrite_cascade"
DATASETS = ("asqa", "ambig")
STYLES = ("K", "KT")
MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge_large": "BAAI/bge-large-en-v1.5",
}
STOP = set("the a an of in at on is was were are be been did does do to for by with from that this what which who whom when where how".split())
PREVALENCE = (0.05, 0.20, 0.50)


def read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def kw(text: str) -> str:
    words = re.sub(r"[^\w\s]", " ", re.sub(r"['\u2019]", "", text.lower())).split()
    return " ".join(word for word in words if word not in STOP)


def typo(text: str, key: str) -> str:
    rng = random.Random(int(hashlib.md5(key.encode()).hexdigest(), 16))
    words = text.split()
    indices = [index for index, word in enumerate(words) if len(word) >= 5]
    for _ in range(2):
        if not indices:
            break
        index = rng.choice(indices)
        word = words[index]
        offset = rng.randrange(len(word) - 1)
        operation = rng.randrange(3)
        words[index] = (word[:offset] + word[offset + 1] + word[offset] + word[offset + 2:]
                        if operation == 0 else word[:offset] + word[offset + 1:]
                        if operation == 1 else word[:offset] + word[offset] + word[offset:])
    return " ".join(words)


NOISE = {"K": lambda text, key: kw(text), "KT": lambda text, key: typo(kw(text), key)}


def load_dataset(ds: str):
    base = SOURCE / "data" / ds
    entries = {row["eid"]: row for row in read_json(base / "entries.json")}
    facet_pairs = read_json(base / "facet_pairs.json")
    paraphrases = read_json(base / "paraphrases.json")
    cache = [entry for entry in entries.values() if entry["split"] == "test"]
    cache.sort(key=lambda entry: entry["eid"])
    requests = []
    seen = set()
    for pair in facet_pairs:
        incoming = pair["incoming"]
        if entries[incoming]["split"] != "test" or incoming in seen:
            continue
        seen.add(incoming)
        requests.append({"kind": "facet", "key": incoming, "intended": incoming,
                         "aid": str(entries[incoming]["aid"]), "text": entries[incoming]["q"]})
    for row in paraphrases:
        if entries[row["eid"]]["split"] != "test":
            continue
        for index, text in enumerate(row["paras"]):
            text = re.sub(r"^\s*(question|rewrite)\s*\d*\s*[:.)-]\s*", "", text, flags=re.I)
            requests.append({"kind": "para", "key": f"{row['eid']}#p{index}", "intended": row["eid"],
                             "aid": str(entries[row["eid"]]["aid"]), "text": text})

    score_lookup = {style: {} for style in STYLES}
    item_index = 0
    for pair in facet_pairs:
        for style in STYLES:
            score_lookup[style][("facet", pair["incoming"], pair["stored"])] = item_index
        item_index += 1
    for row in paraphrases:
        for index, _ in enumerate(row["paras"]):
            for style in STYLES:
                score_lookup[style][("para", f"{row['eid']}#p{index}", row["eid"])] = item_index
            item_index += 1
    return entries, cache, requests, score_lookup


def top_candidates(request_embeddings, cache_embeddings, count=6, chunk=256):
    all_indices, all_scores = [], []
    candidate_ids = np.arange(len(cache_embeddings), dtype=np.int64)
    for start in range(0, len(request_embeddings), chunk):
        scores = request_embeddings[start:start + chunk] @ cache_embeddings.T
        selected = np.argpartition(scores, -count, axis=1)[:, -count:]
        selected_scores = np.take_along_axis(scores, selected, axis=1)
        ordered_indices = np.empty_like(selected)
        ordered_scores = np.empty_like(selected_scores)
        for row in range(len(selected)):
            order = np.lexsort((candidate_ids[selected[row]], -selected_scores[row]))
            ordered_indices[row] = selected[row, order]
            ordered_scores[row] = selected_scores[row, order]
        all_indices.append(ordered_indices)
        all_scores.append(ordered_scores)
    return np.vstack(all_indices), np.vstack(all_scores)


def exact_absent_routes(indices, scores, requests, cache_position):
    out_indices = np.empty((len(requests), 5), dtype=np.int64)
    out_scores = np.empty((len(requests), 5), dtype=np.float32)
    for row, request in enumerate(requests):
        remove = cache_position[request["intended"]] if request["kind"] == "facet" else None
        keep = [column for column, candidate in enumerate(indices[row]) if int(candidate) != remove][:5]
        out_indices[row] = indices[row, keep]
        out_scores[row] = scores[row, keep]
    return out_indices, out_scores


def classify(candidate_eid, request, entries):
    if candidate_eid == request["intended"]:
        return "own"
    if str(entries[candidate_eid]["aid"]) == request["aid"]:
        return "sibling"
    return "distractor"


def retrieval_composition(indices, requests, cache, entries):
    counts = {"own": 0, "sibling": 0, "distractor": 0}
    total = 0
    for row, request in enumerate(requests):
        if request["kind"] != "facet":
            continue
        candidate = cache[int(indices[row, 0])]["eid"]
        counts[classify(candidate, request, entries)] += 1
        total += 1
    return {name: round(value / total, 6) for name, value in counts.items()} | {"n": total}


def policy_parameters(core, ds, style):
    cell = core["analysis_1_fixed_vs_retuned"][ds][style]
    return {
        "minilm": cell["singles"]["cosine_minilm"]["style_retuned"]["threshold"],
        "bge_large": cell["singles"]["cosine_bge_large"]["style_retuned"]["threshold"],
        "nli": cell["singles"]["nli"]["style_retuned"]["threshold"],
        "judge": cell["singles"]["judge_qwen"]["style_retuned"]["threshold"],
        "cascade": cell["cascade"]["style_retuned"]["thresholds"],
    }


def covered_score(request, candidate_eid, lookup, nli, judge):
    index = lookup.get((request["kind"], request["key"], candidate_eid))
    if index is None:
        return None
    return float(nli[index]), float(judge[index])


def serve_policy(policy, request, candidate_rows, candidate_scores, cache, lookup, nli, judge, parameters):
    covered = 0
    calls = 0
    for candidate_index, cosine in zip(candidate_rows, candidate_scores):
        candidate_eid = cache[int(candidate_index)]["eid"]
        if policy == "cosine":
            covered += 1
            passed = float(cosine) >= parameters["cosine"]
        else:
            score = covered_score(request, candidate_eid, lookup, nli, judge)
            if score is None:
                continue
            covered += 1
            nli_score, judge_score = score
            if policy == "nli":
                passed = nli_score >= parameters["nli"]
            elif policy == "judge":
                calls += 1
                passed = judge_score >= parameters["judge"]
            elif policy == "cascade":
                lo, hi, tj = parameters["cascade"]
                if nli_score >= hi:
                    passed = True
                elif nli_score < lo:
                    passed = False
                else:
                    calls += 1
                    passed = judge_score >= tj
            else:
                raise ValueError(policy)
        if passed:
            return candidate_eid, covered, calls
    return None, covered, calls


def evaluate_policy(policy, top_k, indices, similarities, requests, cache, entries, lookup, nli, judge, parameters):
    outcomes = []
    covered_slots = 0
    possible_slots = len(requests) * top_k
    for row, request in enumerate(requests):
        candidate, covered, calls = serve_policy(
            policy, request, indices[row, :top_k], similarities[row, :top_k], cache,
            lookup, nli, judge, parameters)
        covered_slots += covered
        outcomes.append({
            "kind": request["kind"],
            "fresh": candidate is None,
            "wrong": candidate is not None and candidate != request["intended"],
            "correct": candidate == request["intended"],
            "covered": covered > 0,
            "judge_calls": calls,
        })
    result = {"by_request_type": {}, "covered_candidate_slots": round(covered_slots / possible_slots, 6)}
    for kind in ("facet", "para"):
        rows = [row for row in outcomes if row["kind"] == kind]
        result["by_request_type"][kind] = {
            "n": len(rows),
            "wrong_rate": round(float(np.mean([row["wrong"] for row in rows])), 6),
            "fresh_rate": round(float(np.mean([row["fresh"] for row in rows])), 6),
            "correct_reuse_rate": round(float(np.mean([row["correct"] for row in rows])), 6),
            "requests_with_scored_candidate": round(float(np.mean([row["covered"] for row in rows])), 6),
            "judge_calls_per_request": round(float(np.mean([row["judge_calls"] for row in rows])), 6),
        }
    facet = result["by_request_type"]["facet"]
    para = result["by_request_type"]["para"]
    result["prevalence_mix_per_1000"] = {}
    for prevalence in PREVALENCE:
        result["prevalence_mix_per_1000"][str(prevalence)] = {
            "wrong_answers": round(1000 * (prevalence * facet["wrong_rate"] + (1 - prevalence) * para["wrong_rate"]), 2),
            "fresh_calls": round(1000 * (prevalence * facet["fresh_rate"] + (1 - prevalence) * para["fresh_rate"]), 2),
            "judge_calls": round(1000 * (prevalence * facet["judge_calls_per_request"] + (1 - prevalence) * para["judge_calls_per_request"]), 2),
        }
    return result


def validate_pair_scores(model_key, style, requests, request_embeddings, cache_embeddings, cache_position,
                         score_lookup, existing_scores):
    request_position = {(request["kind"], request["key"]): row for row, request in enumerate(requests)}
    calculated, expected = [], []
    for lookup_key, item_index in score_lookup.items():
        kind, request_key, candidate_eid = lookup_key
        row = request_position.get((kind, request_key))
        candidate = cache_position.get(candidate_eid)
        if row is None or candidate is None:
            continue
        calculated.append(float(request_embeddings[row] @ cache_embeddings[candidate]))
        expected.append(float(existing_scores[item_index]))
    calculated = np.asarray(calculated)
    expected = np.asarray(expected)
    difference = np.abs(calculated - expected)
    return {
        "n": len(expected),
        "max_abs_difference": round(float(np.max(difference)), 8),
        "mean_abs_difference": round(float(np.mean(difference)), 8),
        "correlation": round(float(np.corrcoef(calculated, expected)[0, 1]), 8),
        "note": f"CPU re-encoding versus committed {model_key} designated-pair cosine scores",
    }


def main():
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(min(6, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    core = read_json(HERE / "results.json")
    nli_archive = np.load(SOURCE / "scores_nli.npz", allow_pickle=False)
    judge_archive = np.load(SOURCE / "scores_judge.npz", allow_pickle=False)
    cosine_small = np.load(ROOT / "i2_baselines" / "scores_cosine.npz", allow_pickle=False)
    cosine_large = np.load(ROOT / "i2_robustness" / "scores_embed.npz", allow_pickle=False)
    existing_by_model = {"minilm": cosine_small, "bge_large": cosine_large}
    output = {
        "protocol": "PREREG.md A4",
        "models": MODELS,
        "max_cpu_threads": 6,
        "cells": {},
        "validation": {},
        "timing_seconds": {},
        "simplifications": [
            "The cache is static and contains every clean test entry in a dataset; no insertion, eviction, or answer generation is simulated.",
            "Facet requests are unique incoming entries, not pair-weighted ordered facet-pair rows.",
            "All non-own accepted candidates are counted wrong; cross-group answer coincidences are not credited.",
            "NLI, Qwen-judge, and cascade policies skip candidates without a committed designated-pair score and make a fresh call if no covered candidate passes.",
            "Top-5 checks candidates in retrieval order and reuses the first passing candidate.",
            "Exact-absent removes only a facet request's own entry; paraphrases retain their source entry.",
        ],
    }
    for model_key, model_name in MODELS.items():
        model_started = time.perf_counter()
        model = SentenceTransformer(model_name, device="cpu")
        if model_key == "bge_large":
            model.max_seq_length = min(getattr(model, "max_seq_length", 128), 128)
        output["cells"][model_key] = {}
        output["validation"][model_key] = {}
        for ds in DATASETS:
            entries, cache, requests, score_lookup = load_dataset(ds)
            cache_position = {entry["eid"]: index for index, entry in enumerate(cache)}
            cache_embeddings = model.encode(
                [entry["q"] for entry in cache], batch_size=128, normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
            output["cells"][model_key][ds] = {}
            output["validation"][model_key][ds] = {}
            for style in STYLES:
                request_texts = [NOISE[style](request["text"], request["key"]) for request in requests]
                request_embeddings = model.encode(
                    request_texts, batch_size=128, normalize_embeddings=True,
                    convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
                top_indices, top_scores = top_candidates(request_embeddings, cache_embeddings)
                absent_indices, absent_scores = exact_absent_routes(top_indices, top_scores, requests, cache_position)
                existing_key = f"{model_key}_{ds}_{style}"
                output["validation"][model_key][ds][style] = validate_pair_scores(
                    model_key, style, requests, request_embeddings, cache_embeddings, cache_position,
                    score_lookup[style], existing_by_model[model_key][existing_key].astype(float))
                parameters = policy_parameters(core, ds, style)
                parameters["cosine"] = parameters[model_key]
                nli = nli_archive[f"{ds}_{style}"].astype(float)
                judge = judge_archive[f"{ds}_{style}"].astype(float)
                style_cell = {
                    "n_cache_entries": len(cache),
                    "n_facet_requests": sum(request["kind"] == "facet" for request in requests),
                    "n_paraphrase_requests": sum(request["kind"] == "para" for request in requests),
                    "states": {},
                }
                for state, indices, similarities in (
                    ("exact_present", top_indices[:, :5], top_scores[:, :5]),
                    ("exact_absent", absent_indices, absent_scores),
                ):
                    state_cell = {
                        "facet_top1_composition": retrieval_composition(indices, requests, cache, entries),
                        "policies": {},
                    }
                    for top_k in (1, 5):
                        state_cell["policies"][f"top{top_k}"] = {}
                        for policy in ("cosine", "nli", "judge", "cascade"):
                            state_cell["policies"][f"top{top_k}"][policy] = evaluate_policy(
                                policy, top_k, indices, similarities, requests, cache, entries,
                                score_lookup[style], nli, judge, parameters)
                    style_cell["states"][state] = state_cell
                output["cells"][model_key][ds][style] = style_cell
        output["timing_seconds"][model_key] = round(time.perf_counter() - model_started, 3)
        del model
    core["analysis_4_cache_simulation"] = output
    with (HERE / "results.json").open("w", encoding="utf-8") as stream:
        json.dump(core, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
