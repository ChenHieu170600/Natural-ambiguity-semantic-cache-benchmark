#!/usr/bin/env python3
"""GPU-box stages for PREREG.md. Run from a package rooted at ~/robust."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import re
import time
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("ROBUST_DIR", Path.home() / "robust")).resolve()
DATASETS = ("asqa", "ambig")
STYLES = ("clean", "K", "KT")
EMBEDDERS = {
    "qwen06": "Qwen/Qwen3-Embedding-0.6B",
    "bge_large": "BAAI/bge-large-en-v1.5",
}
PHI = "microsoft/Phi-4-mini-instruct"
QWEN = "Qwen/Qwen3-8B-FP8"
NLI = "cross-encoder/nli-deberta-v3-large"
WIKI_URL = "https://en.wikipedia.org/w/index.php?title=Wikipedia:Lists_of_common_misspellings/For_machines&action=raw"
CLIFFS = "tedbelford/cliffs-and-slopes-semantic-cache"
CLIFFS_FILE = "data/benchmark.jsonl"
EN_DOMAINS = {"academic_nlp", "tech_docs", "medical"}
STOP = set("the a an of in at on is was were are be been did does do to for by with from that this what which who whom when where how".split())
JUDGE_PROMPT = ("A cache stored a correct answer to Question A. Would that same answer also be a correct and complete "
                "answer to Question B? Reply with only yes or no.\n\nQuestion A: {a}\nQuestion B: {b}")


def read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path: Path, value):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


NOISE = {
    "clean": lambda text, key: text,
    "K": lambda text, key: kw(text),
    "KT": lambda text, key: typo(kw(text), key),
}


def load_dataset(ds: str, limit: int | None = None):
    base = ROOT / "data" / ds
    entries = {row["eid"]: row for row in read_json(base / "entries.json")}
    items = []
    for pair in read_json(base / "facet_pairs.json"):
        items.append({"kind": "facet", "stored": pair["stored"], "key": pair["incoming"],
                      "text": entries[pair["incoming"]]["q"]})
    for row in read_json(base / "paraphrases.json"):
        for index, text in enumerate(row["paras"]):
            text = re.sub(r"^\s*(question|rewrite)\s*\d*\s*[:.)-]\s*", "", text, flags=re.I)
            items.append({"kind": "para", "stored": row["eid"], "key": f"{row['eid']}#p{index}", "text": text})
    if limit:
        facets = [item for item in items if item["kind"] == "facet"][:limit // 2]
        paras = [item for item in items if item["kind"] == "para"][:limit - len(facets)]
        items = facets + paras
    return entries, items


def incoming(items, style: str):
    if style == "KR":
        archive = np.load(ROOT / "noise_kr.npz")
        raise RuntimeError("KR requires incoming_kr(ds), not incoming(items, style)")
    return [NOISE[style](item["text"], item["key"]) for item in items]


def incoming_kr(ds: str, expected: int | None = None):
    archive = np.load(ROOT / "noise_kr.npz", allow_pickle=False)
    values = archive[f"{ds}_queries"].astype(str).tolist()
    if expected is not None and len(values) != expected:
        raise RuntimeError(f"KR length mismatch for {ds}: {len(values)} != {expected}")
    return values


def parse_misspellings(text: str):
    mapping = defaultdict(list)
    accepted = 0
    for line in text.splitlines():
        match = re.fullmatch(r"\s*([A-Za-z]+)->([A-Za-z]+)\s*", line)
        if not match:
            continue
        wrong, correct = (part.lower() for part in match.groups())
        if wrong != correct and wrong not in mapping[correct]:
            mapping[correct].append(wrong)
            accepted += 1
    return dict(mapping), accepted


def real_misspell(text: str, key: str, mapping):
    words = kw(text).split()
    eligible = [index for index, word in enumerate(words) if word.lower() in mapping]
    if not eligible:
        return " ".join(words), False
    rng = random.Random(int(hashlib.md5(key.encode()).hexdigest(), 16))
    index = rng.choice(eligible)
    replacement = rng.choice(mapping[words[index].lower()])
    if words[index][:1].isupper():
        replacement = replacement[:1].upper() + replacement[1:]
    words[index] = replacement
    return " ".join(words), True


def stage_prepare(limit: int | None):
    raw_path = ROOT / "misspellings_wikipedia.raw"
    if not raw_path.exists():
        request = urllib.request.Request(WIKI_URL, headers={"User-Agent": "semantic-cache-robustness/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            raw_path.write_bytes(response.read())
    raw = raw_path.read_text(encoding="utf-8")
    mapping, accepted = parse_misspellings(raw)
    if accepted < 100:
        raise RuntimeError(f"too few parsed misspellings: {accepted}")
    write_json(ROOT / "misspellings.json", mapping)
    arrays = {}
    counts = {}
    for ds in DATASETS:
        _, items = load_dataset(ds, limit)
        queries, changed = [], []
        for item in items:
            query, did_change = real_misspell(item["text"], item["key"], mapping)
            queries.append(query)
            changed.append(did_change)
        arrays[f"{ds}_queries"] = np.asarray(queries, dtype=str)
        arrays[f"{ds}_changed"] = np.asarray(changed, dtype=np.uint8)
        counts[ds] = {"items": len(items), "changed": int(sum(changed))}
    np.savez_compressed(ROOT / "noise_kr.npz", **arrays)
    write_json(ROOT / "misspellings_provenance.json", {
        "url": WIKI_URL,
        "license": "CC BY-SA 4.0",
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "raw_sha256": sha256(raw_path),
        "accepted_pairs": accepted,
        "corrections": len(mapping),
        "counts": counts,
        "smoke_limit": limit,
    })


def tokens(text: str):
    return re.findall(r"\w+", text.lower())


def asqa_corpus():
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download("din0s/asqa", "data/train-00000-of-00001-87b7d64f7913b544.parquet",
                                repo_type="dataset"))
    frame = pd.read_parquet(path)
    passages = {}
    for annotations in frame["annotations"]:
        for annotation in annotations:
            for record in annotation["knowledge"]:
                content = record.get("content")
                if content:
                    normalized = " ".join(str(content).split())
                    passages.setdefault(hashlib.sha1(normalized.encode()).hexdigest(), normalized)
    return path, list(passages), list(passages.values())


def stage_retrieval(limit: int | None):
    cache = ROOT / "grounded_retrieval.json.gz"
    if cache.exists() and limit is None:
        with gzip.open(cache, "rt", encoding="utf-8") as stream:
            value = json.load(stream)
        if value.get("schema") == 1 and value.get("top_k") == 5 and value.get("smoke_limit") is None:
            overlap_path = ROOT / "scores_grounded_overlap.npz"
            existing_path = ROOT / "scores_grounded_existing.npz"
            if not overlap_path.exists() or not existing_path.exists():
                raise RuntimeError("retrieval cache exists without overlap or reference scores")
            overlap = np.load(overlap_path, allow_pickle=False)
            existing = np.load(existing_path, allow_pickle=False)
            expected_items = len(load_dataset("asqa")[1])
            if len(value.get("queries", [])) != len(value.get("top", [])):
                raise RuntimeError("retrieval query/top length mismatch")
            if len(value.get("doc_ids", [])) != len(value.get("passages", [])):
                raise RuntimeError("retrieval document length mismatch")
            for style in STYLES:
                key = f"asqa_{style}_overlap"
                if (key not in overlap or key not in existing or len(overlap[key]) != expected_items
                        or not np.allclose(overlap[key], existing[key], atol=1e-7)):
                    raise RuntimeError(f"cached BM25 retrieval disagrees with existing {key}")
            return

    from rank_bm25 import BM25Okapi
    parquet, doc_ids, passages = asqa_corpus()
    bm25 = BM25Okapi([tokens(text) for text in passages])
    entries, items = load_dataset("asqa", limit)
    all_queries = [entries[item["stored"]]["q"] for item in items]
    all_queries += sum((incoming(items, style) for style in STYLES), [])
    queries = list(dict.fromkeys(all_queries))
    top_by_query = []
    for query in queries:
        scores = bm25.get_scores(tokens(query))
        top = np.argpartition(scores, -5)[-5:]
        top = top[np.argsort(scores[top])[::-1]]
        top_by_query.append([int(index) for index in top])
    record = {
        "schema": 1,
        "top_k": 5,
        "queries": queries,
        "top": top_by_query,
        "doc_ids": doc_ids,
        "passages": passages,
        "parquet_sha256": sha256(parquet),
        "smoke_limit": limit,
    }
    with gzip.open(cache, "wt", encoding="utf-8") as stream:
        json.dump(record, stream, separators=(",", ":"))

    lookup = dict(zip(queries, top_by_query))
    arrays = {}
    for style in STYLES:
        overlaps = []
        for item, query in zip(items, incoming(items, style)):
            old = set(lookup[entries[item["stored"]]["q"]])
            new = set(lookup[query])
            overlaps.append(len(old & new) / len(old | new) if old | new else 0.0)
        arrays[f"asqa_{style}_overlap"] = np.asarray(overlaps, dtype=np.float32)
    np.savez_compressed(ROOT / "scores_grounded_overlap.npz", **arrays)
    existing_path = ROOT / "scores_grounded_existing.npz"
    if limit is None and existing_path.exists():
        existing = np.load(existing_path)
        for style in STYLES:
            key = f"asqa_{style}_overlap"
            if key not in existing or not np.allclose(arrays[key], existing[key], atol=1e-7):
                raise RuntimeError(f"rebuilt BM25 retrieval disagrees with existing {key}")


def load_cliffs(limit: int | None):
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(CLIFFS, CLIFFS_FILE, repo_type="dataset"))
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    para = [(row["seed_question"], row["variation"]) for row in rows
            if row["domain"] in EN_DOMAINS and row["axis_group"] == "invariant"]
    n1 = [(row["seed_question"], row["variation"]) for row in rows
          if row["domain"] in EN_DOMAINS and row["axis"] == "N1"]
    if limit:
        para, n1 = para[:limit], n1[:limit]
    return path, para, n1


def stage_embeddings(limit: int | None, device: str, smoke: bool):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(min(5, os.cpu_count() or 1))
    models = ({"qwen06": "sentence-transformers/paraphrase-MiniLM-L3-v2",
               "bge_large": "sentence-transformers/paraphrase-MiniLM-L3-v2"}
              if smoke else EMBEDDERS)
    cliffs_path, cliffs_para, cliffs_n1 = load_cliffs(limit)
    arrays = {}
    timing = {}
    for model_key, model_name in models.items():
        started = time.perf_counter()
        model = SentenceTransformer(model_name, device=device)
        model.max_seq_length = min(getattr(model, "max_seq_length", 128), 128)
        for ds in DATASETS:
            entries, items = load_dataset(ds, limit)
            stored = [entries[item["stored"]]["q"] for item in items]
            for style in STYLES:
                new = incoming(items, style)
                left = model.encode(stored, batch_size=128, normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=False)
                right = model.encode(new, batch_size=128, normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False)
                arrays[f"{model_key}_{ds}_{style}"] = np.einsum("ij,ij->i", left, right).astype(np.float32)
        for label, pairs in (("cliffs_para", cliffs_para), ("cliffs_n1", cliffs_n1)):
            left = model.encode([pair[0] for pair in pairs], batch_size=128, normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False)
            right = model.encode([pair[1] for pair in pairs], batch_size=128, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)
            arrays[f"{model_key}_{label}"] = np.einsum("ij,ij->i", left, right).astype(np.float32)
        timing[model_key] = {"model": model_name, "seconds": round(time.perf_counter() - started, 3)}
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    np.savez_compressed(ROOT / "scores_embed.npz", **arrays)
    write_json(ROOT / "timing_embeddings.json", {
        "models": timing,
        "cliffs_revision": cliffs_path.parent.parent.name,
        "cliffs_sha256": sha256(cliffs_path),
        "smoke_limit": limit,
    })


def yes_probability(logprobs, text: str):
    binary = int(text.strip().lower().startswith("yes"))
    yes = [value.logprob for value in logprobs.values()
           if (value.decoded_token or "").strip() in ("yes", "Yes")]
    no = [value.logprob for value in logprobs.values()
          if (value.decoded_token or "").strip() in ("no", "No")]
    if not yes and not no:
        return float(binary), binary
    ly = math.log(sum(math.exp(value) for value in yes)) if yes else -50.0
    ln = math.log(sum(math.exp(value) for value in no)) if no else -50.0
    return 1 / (1 + math.exp(ln - ly)), binary


def make_vllm_judge(model_name: str):
    from vllm import LLM, SamplingParams

    llm = LLM(model_name, max_model_len=1024, gpu_memory_utilization=0.88, seed=0)
    tokenizer = llm.get_tokenizer()
    sampling = SamplingParams(temperature=0.0, max_tokens=4, logprobs=20)

    def score(prompts):
        # enable_thinking=False matches the earlier Qwen3 judge runs (box_rw.py); without it Qwen3 opens with
        # "<think>", so the first-token yes/no read-out was 0 for every pair. Templates without the flag ignore it.
        rendered = [tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    for prompt in prompts]
        outputs = llm.generate(rendered, sampling)
        probabilities, binaries = [], []
        for output in outputs:
            generated = output.outputs[0]
            first = generated.logprobs[0] if generated.logprobs else {}
            probability, binary = yes_probability(first, generated.text)
            probabilities.append(probability)
            binaries.append(binary)
        return np.asarray(probabilities, np.float32), np.asarray(binaries, np.int8)

    return score


def make_tiny_judge(model_name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    yes_id = tokenizer.encode(" yes", add_special_tokens=False)[-1]
    no_id = tokenizer.encode(" no", add_special_tokens=False)[-1]

    def score(prompts):
        probabilities = []
        with torch.no_grad():
            for start in range(0, len(prompts), 8):
                encoded = tokenizer(prompts[start:start + 8], padding=True, truncation=True,
                                    max_length=256, return_tensors="pt")
                logits = model(**encoded).logits
                positions = encoded["attention_mask"].sum(1) - 1
                rows = torch.arange(len(positions))
                pair = logits[rows, positions][:, [yes_id, no_id]].float().softmax(-1)[:, 0]
                probabilities.extend(pair.tolist())
        values = np.asarray(probabilities, np.float32)
        return values, (values >= 0.5).astype(np.int8)

    return score


def stage_judge(kind: str, limit: int | None, smoke: bool):
    if kind == "phi":
        model_name = "hf-internal-testing/tiny-random-LlamaForCausalLM" if smoke else PHI
        styles = (*STYLES, "KR")
        output = ROOT / "scores_phi.npz"
    else:
        model_name = "hf-internal-testing/tiny-random-LlamaForCausalLM" if smoke else QWEN
        styles = ("KR",)
        output = ROOT / "scores_qwen_kr.npz"
    arrays = {}
    started = time.perf_counter()
    score = make_tiny_judge(model_name) if smoke else make_vllm_judge(model_name)
    for ds in DATASETS:
        entries, items = load_dataset(ds, limit)
        stored = [entries[item["stored"]]["q"] for item in items]
        for style in styles:
            new = incoming_kr(ds, len(items)) if style == "KR" else incoming(items, style)
            prompts = [JUDGE_PROMPT.format(a=question, b=query) for question, query in zip(stored, new)]
            scores, binary = score(prompts)
            arrays[f"{ds}_{style}"] = scores
            arrays[f"{ds}_{style}_bin"] = binary
    np.savez_compressed(output, **arrays)
    write_json(ROOT / f"timing_{kind}.json", {
        "model": model_name,
        "seconds": round(time.perf_counter() - started, 3),
        "smoke_limit": limit,
    })


def entailment_index(model, smoke: bool):
    labels = {str(value).lower(): int(key) for key, value in model.config.id2label.items()}
    if "entailment" in labels:
        return labels["entailment"]
    if smoke and model.config.num_labels:
        return min(2, model.config.num_labels - 1)
    raise RuntimeError(f"entailment label absent: {model.config.id2label}")


def stage_nli(limit: int | None, device: str, smoke: bool):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(min(5, os.cpu_count() or 1))
    model_name = "hf-internal-testing/tiny-random-DebertaV2ForSequenceClassification" if smoke else NLI
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
    ent = entailment_index(model, smoke)

    @torch.no_grad()
    def probabilities(left, right, batch_size=128, max_length=256):
        values = []
        for start in range(0, len(left), batch_size):
            encoded = tokenizer(left[start:start + batch_size], right[start:start + batch_size],
                                padding=True, truncation=True, max_length=max_length,
                                return_tensors="pt").to(device)
            values.append(torch.softmax(model(**encoded).logits.float(), -1)[:, ent].cpu().numpy())
        return np.concatenate(values) if values else np.empty(0, dtype=np.float32)

    arrays = {}
    started = time.perf_counter()
    for ds in DATASETS:
        entries, items = load_dataset(ds, limit)
        stored = [entries[item["stored"]]["q"] for item in items]
        new = incoming_kr(ds, len(items))
        arrays[f"{ds}_KR"] = np.minimum(probabilities(stored, new), probabilities(new, stored)).astype(np.float32)

    with gzip.open(ROOT / "grounded_retrieval.json.gz", "rt", encoding="utf-8") as stream:
        retrieval = json.load(stream)
    lookup = dict(zip(retrieval["queries"], retrieval["top"]))
    passages = retrieval["passages"]
    entries, items = load_dataset("asqa", limit)
    for style in STYLES:
        requests = {}
        item_request = []
        for item, query in zip(items, incoming(items, style)):
            answers = tuple(str(answer) for answer in entries[item["stored"]].get("answers", []))
            key = (query, answers)
            if key not in requests:
                requests[key] = len(requests)
            item_request.append(requests[key])
        unique = [None] * len(requests)
        for key, index in requests.items():
            unique[index] = key
        left, right, owners = [], [], []
        for owner, (query, answers) in enumerate(unique):
            evidence = "\n\n".join(passages[index] for index in lookup[query])
            for answer in answers:
                left.append(evidence)
                right.append(f'The answer to "{query}" is {answer}.')
                owners.append(owner)
        scored = probabilities(left, right, batch_size=32, max_length=512)
        support = np.zeros(len(unique), dtype=np.float32)
        for owner, score in zip(owners, scored):
            support[owner] = max(support[owner], score)
        arrays[f"asqa_{style}_support"] = support[np.asarray(item_request)]
    np.savez_compressed(ROOT / "scores_nli_new.npz", **arrays)
    write_json(ROOT / "timing_nli.json", {
        "model": model_name,
        "seconds": round(time.perf_counter() - started, 3),
        "smoke_limit": limit,
    })


def validate_outputs(smoke: bool):
    expected = {
        "noise_kr.npz", "scores_grounded_overlap.npz", "scores_embed.npz", "scores_phi.npz",
        "scores_qwen_kr.npz", "scores_nli_new.npz", "misspellings.json",
        "misspellings_provenance.json", "grounded_retrieval.json.gz",
    }
    missing = sorted(name for name in expected if not (ROOT / name).exists())
    if missing:
        raise RuntimeError(f"missing outputs: {missing}")
    for name in sorted(expected):
        if name.endswith(".npz"):
            archive = np.load(ROOT / name, allow_pickle=False)
            for key in archive.files:
                if archive[key].dtype.kind in "fc" and not np.isfinite(archive[key]).all():
                    raise RuntimeError(f"non-finite values in {name}:{key}")
    write_json(ROOT / "validation.json", {"ok": True, "smoke": smoke})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "retrieval", "embeddings", "phi", "qwen_kr", "nli", "validate"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    smoke = args.smoke or os.environ.get("ROBUST_SMOKE") == "1"
    limit = args.limit or (20 if smoke else None)
    device = args.device or ("cpu" if smoke else "cuda")
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        stage_prepare(limit)
    elif args.stage == "retrieval":
        stage_retrieval(limit)
    elif args.stage == "embeddings":
        stage_embeddings(limit, device, smoke)
    elif args.stage in ("phi", "qwen_kr"):
        stage_judge(args.stage, limit, smoke)
    elif args.stage == "nli":
        stage_nli(limit, device, smoke)
    else:
        validate_outputs(smoke)


if __name__ == "__main__":
    main()
