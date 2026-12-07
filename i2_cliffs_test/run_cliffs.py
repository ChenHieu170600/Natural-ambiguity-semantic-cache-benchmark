"""Score reuse checkers on Cliffs and Slopes (English CC BY domains). Usage: run_cliffs.py ARM
ARM in {cos, cosbge, xenc, nli, laya}. Checker code, prompt and criteria copied unchanged from i2_jev_test/run_checkers.py.
Rules: PREREG.md (committed before scoring). Writes out/<ARM>.json = list of [seed_id, split, axis, label, p]."""
import json, os, sys, random
from huggingface_hub import hf_hub_download

D = "./i2_cliffs_test"; OUT = f"{D}/out"; os.makedirs(OUT, exist_ok=True)
arm = sys.argv[1]
rows = [json.loads(l) for l in open(hf_hub_download("tedbelford/cliffs-and-slopes-semantic-cache", "data/benchmark.jsonl", repo_type="dataset"))]
EN = ["academic_nlp", "tech_docs", "medical"]
rng = random.Random(20261108); split = {}
for d in EN:
    seeds = sorted({r["seed_id"] for r in rows if r["domain"] == d}); rng.shuffle(seeds); seeds = seeds[:200]
    for i, s in enumerate(seeds): split[s] = "cal" if i < 67 else "test"
items = [(r["seed_id"], split[r["seed_id"]], r["axis"], r["expected_label"], r["seed_question"], r["variation"])
         for r in rows if r["seed_id"] in split]
json.dump({"n_items": len(items), "n_cal_seeds": sum(v == "cal" for v in split.values()), "n_test_seeds": sum(v == "test" for v in split.values())},
          open(f"{OUT}/manifest.json", "w"))
print(arm, "items", len(items), flush=True)

INSTR = ("A cache stored a correct answer to stored_question. Would that same answer also be a correct and "
         "complete answer to new_question?")
CRIT = {"true": "The same answer is correct and complete for the new question",
        "false": "The new question needs a different or additional answer"}

import torch
torch.set_num_threads(5)
if arm == "laya":
    from laya import Router
    router = Router()
    q = {"reuse_ok": {"type": "noul", "instructions": INSTR, "criteria": CRIT}}
    def fn(batch): return [float(router.predict({"stored_question": it[4], "new_question": it[5]}, q)["answers"]["reuse_ok"]["noul"]) for it in batch]
elif arm == "xenc":
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cpu")
    def fn(batch): return [float(x) for x in ce.predict([(it[4], it[5]) for it in batch], activation_fn=torch.nn.Sigmoid(), batch_size=32)]
elif arm == "nli":
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder("cross-encoder/nli-deberta-v3-large", device="cpu")
    lab = {v.lower(): int(k) for k, v in ce.model.config.id2label.items()}; ent = lab["entailment"]
    def fn(batch):
        pa = torch.softmax(torch.tensor(ce.predict([(it[4], it[5]) for it in batch], batch_size=32)), -1)[:, ent]
        pb = torch.softmax(torch.tensor(ce.predict([(it[5], it[4]) for it in batch], batch_size=32)), -1)[:, ent]
        return torch.minimum(pa, pb).tolist()
elif arm in ("cos", "cosbge"):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer({"cos": "sentence-transformers/all-MiniLM-L6-v2", "cosbge": "BAAI/bge-small-en-v1.5"}[arm], device="cpu")
    def fn(batch):
        a = m.encode([it[4] for it in batch], normalize_embeddings=True); b = m.encode([it[5] for it in batch], normalize_embeddings=True)
        return [float(x) for x in (a * b).sum(1)]
else:
    raise SystemExit("unknown arm")

B = 1 if arm == "laya" else 32; ps = []
for i in range(0, len(items), B):
    ps += fn(items[i:i + B])
    if i % 2000 == 0: print(arm, i, flush=True)
json.dump([[it[0], it[1], it[2], it[3], p] for it, p in zip(items, ps)], open(f"{OUT}/{arm}.json", "w"))
print(arm, "done", len(ps), flush=True)
