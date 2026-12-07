#!/usr/bin/env python3
"""GPU-box stages for the answer-aware judge experiments in PREREG.md."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("AJUDGE_DIR", Path.home() / "ajudge")).resolve()
DATASETS = ("asqa", "ambig")
STYLES = ("clean", "K", "KT")
QWEN = "Qwen/Qwen3-8B-FP8"
PHI = "microsoft/Phi-4-mini-instruct"
TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"
STOP = set("the a an of in at on is was were are be been did does do to for by with from that this what which who whom when where how".split())
ANSWER_PROMPT = (
    "Answer the question from your own knowledge. Give only the short answer, with no explanation. "
    "If you do not know, output UNKNOWN.\n\nQuestion: {question}"
)
ANSWER_JUDGE_PROMPT = (
    "Evaluate a cached answer for a new question. Is this answer correct and complete for the new question? "
    "Reply with only yes or no.\n\nStored question: {stored}\nCached answer: {answer}\nNew question: {new}"
)
PARAPHRASE_PROMPT = (
    "Do Question B and Question A ask exactly the same thing and require exactly the same answer? "
    "Reply with only yes or no.\n\nQuestion A: {source}\nQuestion B: {paraphrase}"
)


def read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path: Path, value):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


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


def clean_paraphrase(text: str) -> str:
    return re.sub(r"^\s*(question|rewrite)\s*\d*\s*[:.)-]\s*", "", text, flags=re.I).strip()


def select_smoke(rows, count: int, entries):
    calibration = [row for row in rows if entries[row["stored"]]["split"] == "calib"]
    held_out = [row for row in rows if entries[row["stored"]]["split"] != "calib"]
    return calibration[:count // 2] + held_out[:count - count // 2]


def load_dataset(ds: str, limit: int | None = None):
    base = ROOT / "data" / ds
    entries = {row["eid"]: row for row in read_json(base / "entries.json")}
    facets = [{"kind": "facet", "stored": row["stored"], "incoming": row["incoming"],
               "key": row["incoming"], "text": entries[row["incoming"]]["q"]}
              for row in read_json(base / "facet_pairs.json")]
    paras = []
    for row in read_json(base / "paraphrases.json"):
        for index, text in enumerate(row["paras"]):
            paras.append({"kind": "para", "stored": row["eid"], "incoming": row["eid"],
                          "key": f"{row['eid']}#p{index}", "text": clean_paraphrase(text)})
    if limit is not None:
        n_facet = limit // 2
        facets = select_smoke(facets, n_facet, entries)
        paras = select_smoke(paras, limit - n_facet, entries)
    return entries, facets + paras


def selected_entries(ds: str, items, smoke: bool):
    entries = {row["eid"]: row for row in read_json(ROOT / "data" / ds / "entries.json")}
    if not smoke:
        return list(entries.values())
    selected = {item["stored"] for item in items} | {item["incoming"] for item in items}
    return [row for row in entries.values() if row["eid"] in selected]


def paraphrase_pairs(ds: str, limit: int | None = None):
    entries = {row["eid"]: row for row in read_json(ROOT / "data" / ds / "entries.json")}
    pairs = []
    for row in read_json(ROOT / "data" / ds / "paraphrases.json"):
        for index, text in enumerate(row["paras"]):
            pairs.append({"stored": row["eid"], "index": index, "source": entries[row["eid"]]["q"],
                          "paraphrase": clean_paraphrase(text)})
    if limit is not None:
        pairs = select_smoke(pairs, max(1, limit // 2), entries)
    return [(row["stored"], row["index"], row["source"], row["paraphrase"]) for row in pairs]


def yes_probability(logprobs, text: str):
    binary = int(text.strip().lower().startswith("yes"))
    yes = [value.logprob for value in logprobs.values()
           if (value.decoded_token or "").strip().lower() == "yes"]
    no = [value.logprob for value in logprobs.values()
          if (value.decoded_token or "").strip().lower() == "no"]
    if not yes and not no:
        return float(binary), binary, True
    log_yes = math.log(sum(math.exp(value) for value in yes)) if yes else -50.0
    log_no = math.log(sum(math.exp(value) for value in no)) if no else -50.0
    return 1 / (1 + math.exp(log_no - log_yes)), binary, False


def make_vllm(model_name: str, thinking: bool):
    from vllm import LLM, SamplingParams

    llm = LLM(model_name, max_model_len=2048, gpu_memory_utilization=0.90, seed=0)
    tokenizer = llm.get_tokenizer()

    def render(prompt: str):
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if thinking:
            kwargs["enable_thinking"] = False
        return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], **kwargs)

    def answer(prompts):
        outputs = llm.generate([render(prompt) for prompt in prompts],
                               SamplingParams(temperature=0.0, max_tokens=32))
        values, invalid = [], 0
        for output in outputs:
            text = output.outputs[0].text.strip().strip('"')
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            value = lines[0] if lines else "UNKNOWN"
            if not value or value.lower().startswith("<think>"):
                value, invalid = "UNKNOWN", invalid + 1
            values.append(value)
        return values, invalid

    def score(prompts):
        outputs = llm.generate([render(prompt) for prompt in prompts],
                               SamplingParams(temperature=0.0, max_tokens=2, logprobs=20))
        probabilities, binaries, fallbacks = [], [], 0
        for output in outputs:
            generated = output.outputs[0]
            first = generated.logprobs[0] if generated.logprobs else {}
            probability, binary, fallback = yes_probability(first, generated.text)
            probabilities.append(probability)
            binaries.append(binary)
            fallbacks += int(fallback)
        return (np.asarray(probabilities, np.float32), np.asarray(binaries, np.int8), fallbacks)

    return answer, score


def make_tiny():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    tokenizer = AutoTokenizer.from_pretrained(TINY)
    model = AutoModelForCausalLM.from_pretrained(TINY).eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    yes_id = tokenizer.encode(" yes", add_special_tokens=False)[-1]
    no_id = tokenizer.encode(" no", add_special_tokens=False)[-1]

    def answer(prompts):
        encoded = tokenizer(prompts, padding=True, truncation=True, max_length=192, return_tensors="pt")
        with torch.no_grad():
            output = model.generate(**encoded, do_sample=False, max_new_tokens=8,
                                    pad_token_id=tokenizer.pad_token_id)
        values = tokenizer.batch_decode(output[:, encoded["input_ids"].shape[1]:], skip_special_tokens=True)
        values = [value.strip().splitlines()[0] if value.strip() else "UNKNOWN" for value in values]
        return values, sum(value == "UNKNOWN" for value in values)

    def score(prompts):
        probabilities = []
        with torch.no_grad():
            for start in range(0, len(prompts), 8):
                encoded = tokenizer(prompts[start:start + 8], padding=True, truncation=True,
                                    max_length=256, return_tensors="pt")
                logits = model(**encoded).logits[:, -1, [yes_id, no_id]].float()
                probabilities.extend(logits.softmax(-1)[:, 0].tolist())
        values = np.asarray(probabilities, np.float32)
        return values, (values >= 0.5).astype(np.int8), 0

    return answer, score


def stage_qwen(limit: int | None, smoke: bool):
    started = time.perf_counter()
    answer_fn, score_fn = make_tiny() if smoke else make_vllm(QWEN, thinking=True)
    answer_rows = {}
    invalid_answers = 0
    for ds in DATASETS:
        _, items = load_dataset(ds, limit)
        rows = selected_entries(ds, items, smoke)
        values, invalid = answer_fn([ANSWER_PROMPT.format(question=row["q"]) for row in rows])
        invalid_answers += invalid
        answer_rows[ds] = [{"eid": row["eid"], "answer": value} for row, value in zip(rows, values)]
    write_json(ROOT / "generated_answers.json", {
        "model": TINY if smoke else QWEN,
        "enable_thinking": False,
        "max_tokens": 32,
        "smoke_limit": limit,
        "datasets": answer_rows,
    })

    judge_arrays = {}
    score_fallbacks = 0
    for ds in DATASETS:
        entries, items = load_dataset(ds, limit)
        generated = {row["eid"]: row["answer"] for row in answer_rows[ds]}
        for style in STYLES:
            incoming = [NOISE[style](item["text"], item["key"]) for item in items]
            for condition in ("generated", "gold"):
                # One AmbigQA gold entry is a 6,738-character annotation, which overflowed the context.
                # Cap the answer text at 600 characters (affects only that entry; all others are shorter).
                answers = ([generated[item["stored"]] for item in items] if condition == "generated"
                           else [" / ".join(str(value) for value in entries[item["stored"]]["answers"])[:600]
                                 for item in items])
                prompts = [ANSWER_JUDGE_PROMPT.format(stored=entries[item["stored"]]["q"], answer=answer,
                                                       new=new)
                           for item, answer, new in zip(items, answers, incoming)]
                scores, binaries, fallbacks = score_fn(prompts)
                key = f"{ds}_{style}_{condition}"
                judge_arrays[key] = scores
                judge_arrays[f"{key}_bin"] = binaries
                score_fallbacks += fallbacks
    np.savez_compressed(ROOT / "scores_answer_judge.npz", **judge_arrays)

    para_arrays = {}
    for ds in DATASETS:
        pairs = paraphrase_pairs(ds, limit)
        prompts = [PARAPHRASE_PROMPT.format(source=source, paraphrase=para)
                   for _, _, source, para in pairs]
        scores, binaries, fallbacks = score_fn(prompts)
        para_arrays[f"{ds}_score"] = scores
        para_arrays[f"{ds}_bin"] = binaries
        score_fallbacks += fallbacks
    np.savez_compressed(ROOT / "scores_para_qwen.npz", **para_arrays)
    write_json(ROOT / "timing_qwen.json", {
        "model": TINY if smoke else QWEN,
        "seconds": round(time.perf_counter() - started, 3),
        "invalid_answers": invalid_answers,
        "binary_fallbacks": score_fallbacks,
        "smoke_limit": limit,
    })


def stage_phi(limit: int | None, smoke: bool):
    started = time.perf_counter()
    _, score_fn = make_tiny() if smoke else make_vllm(PHI, thinking=False)
    arrays, fallbacks = {}, 0
    for ds in DATASETS:
        pairs = paraphrase_pairs(ds, limit)
        prompts = [PARAPHRASE_PROMPT.format(source=source, paraphrase=para)
                   for _, _, source, para in pairs]
        scores, binaries, missing = score_fn(prompts)
        arrays[f"{ds}_score"] = scores
        arrays[f"{ds}_bin"] = binaries
        fallbacks += missing
    np.savez_compressed(ROOT / "scores_para_phi.npz", **arrays)
    write_json(ROOT / "timing_phi.json", {
        "model": TINY if smoke else PHI,
        "seconds": round(time.perf_counter() - started, 3),
        "binary_fallbacks": fallbacks,
        "smoke_limit": limit,
    })


def stage_validate(limit: int | None, smoke: bool):
    required = ("generated_answers.json", "scores_answer_judge.npz", "scores_para_qwen.npz",
                "scores_para_phi.npz", "timing_qwen.json", "timing_phi.json",
                "scores_nli_existing.npz", "scores_judge_existing.npz")
    missing = [name for name in required if not (ROOT / name).exists()]
    if missing:
        raise RuntimeError(f"missing outputs or inputs: {missing}")
    answer_scores = np.load(ROOT / "scores_answer_judge.npz", allow_pickle=False)
    qwen = np.load(ROOT / "scores_para_qwen.npz", allow_pickle=False)
    phi = np.load(ROOT / "scores_para_phi.npz", allow_pickle=False)
    existing_nli = np.load(ROOT / "scores_nli_existing.npz", allow_pickle=False)
    existing_judge = np.load(ROOT / "scores_judge_existing.npz", allow_pickle=False)
    answers = read_json(ROOT / "generated_answers.json")["datasets"]
    counts = {}
    for ds in DATASETS:
        entries, items = load_dataset(ds, limit)
        pairs = paraphrase_pairs(ds, limit)
        expected_answers = len(selected_entries(ds, items, smoke))
        if len(answers[ds]) != expected_answers or len({row["eid"] for row in answers[ds]}) != expected_answers:
            raise RuntimeError(f"generated-answer coverage mismatch for {ds}")
        for style in STYLES:
            reference_key = f"{ds}_{style}"
            if not smoke and (len(existing_nli[reference_key]) != len(items)
                              or len(existing_judge[reference_key]) != len(items)):
                raise RuntimeError(f"existing-score length mismatch for {reference_key}")
            for condition in ("generated", "gold"):
                key = f"{ds}_{style}_{condition}"
                if len(answer_scores[key]) != len(items) or len(answer_scores[f"{key}_bin"]) != len(items):
                    raise RuntimeError(f"answer-judge length mismatch for {key}")
        for archive, label in ((qwen, "qwen"), (phi, "phi")):
            if len(archive[f"{ds}_score"]) != len(pairs) or len(archive[f"{ds}_bin"]) != len(pairs):
                raise RuntimeError(f"paraphrase-score length mismatch for {ds}/{label}")
        counts[ds] = {"items": len(items), "paraphrases": len(pairs), "answers": expected_answers}
    for path in (ROOT / "scores_answer_judge.npz", ROOT / "scores_para_qwen.npz", ROOT / "scores_para_phi.npz"):
        archive = np.load(path, allow_pickle=False)
        for key in archive.files:
            values = archive[key]
            if values.dtype.kind == "f" and (not np.isfinite(values).all()
                                               or np.any(values < 0) or np.any(values > 1)):
                raise RuntimeError(f"invalid probabilities in {path.name}:{key}")
    write_json(ROOT / "validation.json", {"ok": True, "smoke": smoke, "limit": limit, "counts": counts})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("qwen", "phi", "validate"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    smoke = args.smoke or os.environ.get("AJUDGE_SMOKE") == "1"
    limit = args.limit if args.limit is not None else (20 if smoke else None)
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.stage == "qwen":
        stage_qwen(limit, smoke)
    elif args.stage == "phi":
        stage_phi(limit, smoke)
    else:
        stage_validate(limit, smoke)


if __name__ == "__main__":
    main()
