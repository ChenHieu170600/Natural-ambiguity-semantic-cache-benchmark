"""Pre-registered sanity check: box GPU NLI scores vs local CPU CrossEncoder on 300 random ASQA clean items (max abs diff <= 0.01)."""
import json, re, random
import numpy as np, torch
from sentence_transformers import CrossEncoder

torch.set_num_threads(16)
D = "./i2_cascade_fresh"
E = {e["eid"]: e for e in json.load(open(f"{D}/data/asqa/entries.json"))}
it = [("facet", p["stored"], E[p["incoming"]]["q"]) for p in json.load(open(f"{D}/data/asqa/facet_pairs.json"))]
for r in json.load(open(f"{D}/data/asqa/paraphrases.json")):
    for t in r["paras"]:
        it.append(("para", r["eid"], re.sub(r"^\s*(question|rewrite)\s*\d*\s*[:.)-]\s*", "", t, flags=re.I)))
box = np.load(f"{D}/scores_nli.npz")["asqa_clean"]
assert len(box) == len(it)
idx = random.Random(0).sample(range(len(it)), 300)
ce = CrossEncoder("cross-encoder/nli-deberta-v3-large", device="cpu")
ent = {v.lower(): int(k) for k, v in ce.model.config.id2label.items()}["entailment"]
a = [(E[it[i][1]]["q"], it[i][2]) for i in idx]
b = [(y, x) for x, y in a]
pa = torch.softmax(torch.tensor(ce.predict(a, batch_size=32)), -1)[:, ent]
pb = torch.softmax(torch.tensor(ce.predict(b, batch_size=32)), -1)[:, ent]
d = np.abs(torch.minimum(pa, pb).numpy() - box[idx])
res = {"n": 300, "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()), "pass": bool(d.max() <= 0.01)}
json.dump(res, open(f"{D}/sanity_nli.json", "w"), indent=1)
print(res)
