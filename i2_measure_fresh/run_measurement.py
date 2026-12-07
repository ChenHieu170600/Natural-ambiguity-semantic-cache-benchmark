#!/usr/bin/env python3
"""Fresh-data semantic-cache headline measurement; see PREREG.md."""
from __future__ import annotations

import collections
import hashlib
import json
import math
import random
import re
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FRESH = ROOT / "i2_rewrite_cascade" / "data"
FRESH_SCORES = ROOT / "i2_baselines" / "scores_cosine.npz"
MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge_small": "BAAI/bge-small-en-v1.5",
}
DATASETS = ("asqa", "ambig")
EN_DOMAINS = {"academic_nlp", "tech_docs", "medical"}
FIXED_THRESHOLDS = (0.80, 0.85, 0.90, 0.95)
RECALL_TARGETS = (0.50, 0.70, 0.90)


def read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_fresh(ds: str):
    """Reproduce box_rw.py items(): facets in file order, then paraphrases in file order."""
    base = FRESH / ds
    entries = {row["eid"]: row for row in read_json(base / "entries.json")}
    items = []
    for pair in read_json(base / "facet_pairs.json"):
        items.append({
            "kind": "facet",
            "stored": pair["stored"],
            "key": pair["incoming"],
            "text": entries[pair["incoming"]]["q"],
            "split": pair["split"],
            "aid": entries[pair["stored"]]["aid"],
        })
    for row in read_json(base / "paraphrases.json"):
        for index, text in enumerate(row["paras"]):
            text = re.sub(r"^\s*(question|rewrite)\s*\d*\s*[:.)-]\s*", "", text, flags=re.I)
            items.append({
                "kind": "para",
                "stored": row["eid"],
                "key": f"{row['eid']}#p{index}",
                "text": text,
                "split": entries[row["eid"]]["split"],
                "aid": entries[row["eid"]]["aid"],
            })
    return entries, items


def calibration_threshold(scores: np.ndarray, target: float = 0.70) -> float:
    ordered = sorted((float(value) for value in scores), reverse=True)
    return ordered[math.ceil(target * len(ordered)) - 1]


def bootstrap_plan(aids: np.ndarray) -> list[np.ndarray]:
    grouped: dict[str, list[int]] = collections.defaultdict(list)
    for index, aid in enumerate(aids):
        grouped[str(aid)].append(index)
    groups = sorted(grouped)
    arrays = [np.asarray(grouped[aid], dtype=np.int64) for aid in groups]
    rng = random.Random(0)
    return [np.concatenate([arrays[rng.randrange(len(arrays))] for _ in arrays]) for _ in range(2000)]


def rate_ci(scores: np.ndarray, threshold: float, plan: list[np.ndarray]):
    decisions = scores >= threshold
    replicates = sorted(float(np.mean(decisions[index])) for index in plan)
    return {
        "wrong_reuse": float(np.mean(decisions)),
        "ci95": [replicates[50], replicates[1949]],
    }


def ratio(numerator: float, denominator: float):
    if denominator:
        return numerator / denominator
    return math.inf if numerator else None


def verify_fresh_score_order(model, model_key: str, fresh, archive) -> dict[str, float]:
    """Sample each structural boundary against direct encoding to detect an order mismatch."""
    deltas = {}
    for ds, (entries, items, _, _, _) in fresh.items():
        facet_count = sum(item["kind"] == "facet" for item in items)
        indices = sorted({0, facet_count - 1, facet_count, len(items) - 1})
        left = [entries[items[index]["stored"]]["q"] for index in indices]
        right = [items[index]["text"] for index in indices]
        left_vectors = model.encode(left, batch_size=4, normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=False)
        right_vectors = model.encode(right, batch_size=4, normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False)
        direct = np.einsum("ij,ij->i", left_vectors, right_vectors)
        cached = archive[f"{model_key}_{ds}_clean"][indices]
        maximum = float(np.max(np.abs(direct - cached)))
        if maximum > 2e-5:
            raise RuntimeError(f"cached item-order verification failed for {model_key}/{ds}: {maximum}")
        deltas[ds] = maximum
    return deltas


def markdown_rate(record) -> str:
    lo, hi = record["ci95"]
    return f"{100 * record['wrong_reuse']:.2f}% [{100 * lo:.2f}, {100 * hi:.2f}]"


def write_result(output):
    lines = [
        "# Fresh-data semantic-cache headline measurement",
        "",
        "The preregistered comparison **does not replicate under either threshold rule**. ASQA clears the 2× bar with both embedders, but AmbigQA clears it only with MiniLM; bge-small gives 1.17× under the original rule and 1.20× under own-dataset calibration.",
        "",
        "## Headline results",
        "",
        "Fresh-data cells are wrong reuse with 95% ambiguous-question cluster-bootstrap intervals. Cliffs N1 is the wrong-reuse comparator. Ratios are fresh/Cliffs.",
        "",
        "### Original rule: threshold from 70% Cliffs paraphrase reuse",
        "",
        "| Embedder | Threshold | ASQA fresh | AmbigQA | Cliffs N1 | ASQA/Cliffs | Ambig/Cliffs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model_key in MODELS:
        record = output["headline"]["cliffs_70"][model_key]
        lines.append(
            f"| {model_key} | {record['threshold']:.6f} | {markdown_rate(record['asqa'])} | "
            f"{markdown_rate(record['ambig'])} | {100 * record['cliffs_n1']:.2f}% | "
            f"{record['ratios']['asqa']:.2f}× | {record['ratios']['ambig']:.2f}× |"
        )
    lines.extend([
        "",
        f"**Verdict: {output['verdicts']['cliffs_70']}.**",
        "",
        "### Paper protocol: each dataset's own 70% calibration paraphrases",
        "",
        "Each dataset selects a different threshold, so the Cliffs N1 comparator is evaluated separately at that threshold.",
        "",
        "| Embedder | Dataset | Threshold | Fresh wrong reuse | Cliffs N1 | Ratio | Calibration paraphrase reuse |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for model_key in MODELS:
        for ds in DATASETS:
            record = output["headline"]["own_70"][model_key][ds]
            lines.append(
                f"| {model_key} | {ds} | {record['threshold']:.6f} | {markdown_rate(record['fresh'])} | "
                f"{100 * record['cliffs_n1']:.2f}% | {record['ratio']:.2f}× | "
                f"{100 * record['calibration_paraphrase_reuse']:.2f}% |"
            )
    lines.extend([
        "",
        f"**Verdict: {output['verdicts']['own_70']}.**",
        "",
        "## Threshold sweep",
        "",
        "| Embedder | Threshold rule | Threshold | Cliffs paraphrase reuse | ASQA wrong | Ambig wrong | Cliffs N1 wrong | ASQA/Cliffs | Ambig/Cliffs |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for model_key in MODELS:
        for record in output["sweep"][model_key]:
            lines.append(
                f"| {model_key} | {record['rule']} | {record['threshold']:.6f} | "
                f"{100 * record['cliffs_paraphrase_reuse']:.2f}% | {100 * record['asqa_wrong']:.2f}% | "
                f"{100 * record['ambig_wrong']:.2f}% | {100 * record['cliffs_n1_wrong']:.2f}% | "
                f"{record['asqa_ratio']:.2f}× | {record['ambig_ratio']:.2f}× |"
            )
    counts = output["counts"]
    lines.extend([
        "",
        "## Data and checks",
        "",
        f"- Fresh test facet pairs: ASQA {counts['asqa']['test_facets']:,} from {counts['asqa']['test_aids']:,} ambiguous questions; AmbigQA {counts['ambig']['test_facets']:,} from {counts['ambig']['test_aids']:,} ambiguous questions.",
        f"- Own calibration paraphrases: ASQA {counts['asqa']['calibration_paraphrases']:,}; AmbigQA {counts['ambig']['calibration_paraphrases']:,}.",
        f"- Cliffs English CC BY domains: {counts['cliffs_paraphrases']:,} invariant paraphrases and {counts['cliffs_n1']:,} N1 aspect changes.",
        "- Existing fresh cosine arrays passed key, length, structural-boundary order, and direct-score checks against the exact `box_rw.py` item construction. Cliffs cosine scores were recomputed on CPU because no complete reusable raw-score arrays existed.",
        "- Confidence intervals use 2,000 ambiguous-question cluster-bootstrap replicates with seed 0 and preregistered order statistics 50 and 1949.",
        "",
        "Raw machine-readable values and provenance are in `results.json`; full Cliffs arrays are in `scores_cliffs.npz`.",
        "",
    ])
    (HERE / "RESULT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(4)
    archive = np.load(FRESH_SCORES)
    expected_keys = {f"{model}_{ds}_{style}" for model in MODELS for ds in DATASETS
                     for style in ("clean", "K", "KT")}
    if set(archive.files) != expected_keys:
        raise RuntimeError(f"unexpected fresh score keys: {sorted(archive.files)}")

    fresh = {}
    for ds in DATASETS:
        entries, items = load_fresh(ds)
        para = np.asarray([item["kind"] == "para" for item in items])
        calibration = np.asarray([item["split"] == "calib" for item in items])
        for model_key in MODELS:
            if len(archive[f"{model_key}_{ds}_clean"]) != len(items):
                raise RuntimeError(f"fresh score length mismatch for {model_key}/{ds}")
        test_facet = ~para & ~calibration
        aids = np.asarray([item["aid"] for item in items], dtype=object)[test_facet]
        fresh[ds] = (entries, items, para, calibration, (test_facet, aids, bootstrap_plan(aids)))

    cliffs_path = Path(hf_hub_download(
        "tedbelford/cliffs-and-slopes-semantic-cache",
        "data/benchmark.jsonl",
        repo_type="dataset",
    ))
    with cliffs_path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    para_pairs = [(row["seed_question"], row["variation"]) for row in rows
                  if row["domain"] in EN_DOMAINS and row["axis_group"] == "invariant"]
    n1_pairs = [(row["seed_question"], row["variation"]) for row in rows
                if row["domain"] in EN_DOMAINS and row["axis"] == "N1"]

    cliffs_arrays = {}
    verification = {}
    for model_key, model_name in MODELS.items():
        model = SentenceTransformer(model_name, device="cpu")
        verification[model_key] = verify_fresh_score_order(model, model_key, fresh, archive)
        pairs = para_pairs + n1_pairs
        left = model.encode([pair[0] for pair in pairs], batch_size=128, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False)
        right = model.encode([pair[1] for pair in pairs], batch_size=128, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False)
        scores = np.einsum("ij,ij->i", left, right).astype(np.float32)
        cliffs_arrays[f"{model_key}_paraphrase"] = scores[:len(para_pairs)]
        cliffs_arrays[f"{model_key}_n1"] = scores[len(para_pairs):]
        del model, left, right, scores
    np.savez_compressed(HERE / "scores_cliffs.npz", **cliffs_arrays)

    output = {
        "protocol": "PREREG.md",
        "models": MODELS,
        "counts": {
            ds: {
                "all_items": len(fresh[ds][1]),
                "test_facets": int(np.sum(fresh[ds][4][0])),
                "test_aids": len(set(fresh[ds][4][1])),
                "calibration_paraphrases": int(np.sum(fresh[ds][2] & fresh[ds][3])),
            } for ds in DATASETS
        } | {"cliffs_paraphrases": len(para_pairs), "cliffs_n1": len(n1_pairs)},
        "provenance": {
            "fresh_scores": str(FRESH_SCORES),
            "fresh_scores_sha256": sha256(FRESH_SCORES),
            "fresh_score_order_verification_max_abs_delta": verification,
            "fresh_data_sha256": {
                ds: {name: sha256(FRESH / ds / name)
                     for name in ("entries.json", "facet_pairs.json", "paraphrases.json")}
                for ds in DATASETS
            },
            "cliffs_hf_revision": cliffs_path.parent.parent.name,
            "cliffs_benchmark_sha256": sha256(cliffs_path),
            "cliffs_scores": str(HERE / "scores_cliffs.npz"),
        },
        "headline": {"cliffs_70": {}, "own_70": {}},
        "sweep": {},
        "verdicts": {},
    }

    for model_key in MODELS:
        cliffs_para = cliffs_arrays[f"{model_key}_paraphrase"].astype(float)
        cliffs_n1 = cliffs_arrays[f"{model_key}_n1"].astype(float)
        threshold = float(np.quantile(cliffs_para, 0.30))
        record = {
            "threshold": threshold,
            "cliffs_paraphrase_reuse": float(np.mean(cliffs_para >= threshold)),
            "cliffs_n1": float(np.mean(cliffs_n1 >= threshold)),
            "ratios": {},
        }
        for ds in DATASETS:
            _, _, _, _, (test_mask, _, plan) = fresh[ds]
            test_scores = archive[f"{model_key}_{ds}_clean"][test_mask].astype(float)
            record[ds] = rate_ci(test_scores, threshold, plan)
            record["ratios"][ds] = ratio(record[ds]["wrong_reuse"], record["cliffs_n1"])
        output["headline"]["cliffs_70"][model_key] = record

        output["headline"]["own_70"][model_key] = {}
        for ds in DATASETS:
            _, _, para, calibration, (test_mask, _, plan) = fresh[ds]
            all_scores = archive[f"{model_key}_{ds}_clean"].astype(float)
            calibration_scores = all_scores[para & calibration]
            own_threshold = calibration_threshold(calibration_scores)
            fresh_record = rate_ci(all_scores[test_mask], own_threshold, plan)
            cliffs_rate = float(np.mean(cliffs_n1 >= own_threshold))
            output["headline"]["own_70"][model_key][ds] = {
                "threshold": own_threshold,
                "calibration_paraphrase_reuse": float(np.mean(calibration_scores >= own_threshold)),
                "fresh": fresh_record,
                "cliffs_n1": cliffs_rate,
                "ratio": ratio(fresh_record["wrong_reuse"], cliffs_rate),
            }

        sweep = []
        thresholds = [(f"fixed {fixed:.2f}", fixed) for fixed in FIXED_THRESHOLDS]
        thresholds += [(f"Cliffs recall {int(100 * target)}%", float(np.quantile(cliffs_para, 1 - target)))
                       for target in RECALL_TARGETS]
        for rule, value in thresholds:
            cliffs_rate = float(np.mean(cliffs_n1 >= value))
            row = {
                "rule": rule,
                "threshold": value,
                "cliffs_paraphrase_reuse": float(np.mean(cliffs_para >= value)),
                "cliffs_n1_wrong": cliffs_rate,
            }
            for ds in DATASETS:
                test_mask = fresh[ds][4][0]
                rate = float(np.mean(archive[f"{model_key}_{ds}_clean"][test_mask] >= value))
                row[f"{ds}_wrong"] = rate
                row[f"{ds}_ratio"] = ratio(rate, cliffs_rate)
            sweep.append(row)
        output["sweep"][model_key] = sweep

    cliffs_pass = all(
        output["headline"]["cliffs_70"][model]["ratios"][ds] >= 2
        for model in MODELS for ds in DATASETS
    )
    own_pass = all(
        output["headline"]["own_70"][model][ds]["ratio"] >= 2
        for model in MODELS for ds in DATASETS
    )
    output["verdicts"] = {
        "cliffs_70": "REPLICATES" if cliffs_pass else "DOES NOT REPLICATE",
        "own_70": "REPLICATES" if own_pass else "DOES NOT REPLICATE",
    }
    with (HERE / "results.json").open("w", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    write_result(output)


if __name__ == "__main__":
    main()
