"""Fresh data for the cascade test. Deterministic; run identically locally and on the box. Usage: python prep_fresh.py OUT_DIR
asqa:  1,200 ambiguous questions from ASQA TRAIN (never used before), seed 1; first 400 calibration, 800 test.
ambig: AmbigQA dev (light), first multipleQAs annotation per question; questions whose ambiguous text appears anywhere
       in ASQA (train or dev) are removed (ASQA is built from AmbigQA); seed 2; first third calibration.
Schema as the FacetCache-v2 data: entries [{eid, aid, split, q, answers}], facet_pairs [{stored, incoming, split}]."""
import json, sys, random, itertools, hashlib, os
import pandas as pd
from huggingface_hub import hf_hub_download

out = sys.argv[1]
norm = lambda s: " ".join(str(s).lower().split())
asqa_tr = pd.read_parquet(hf_hub_download("din0s/asqa", "data/train-00000-of-00001-87b7d64f7913b544.parquet", repo_type="dataset"))
asqa_dv = pd.read_parquet(hf_hub_download("din0s/asqa", "data/dev-00000-of-00001-58a9a40c6e69f07b.parquet", repo_type="dataset"))
asqa_texts = {norm(x) for x in list(asqa_tr["ambiguous_question"]) + list(asqa_dv["ambiguous_question"])}

def facets_from(pairs):
    fs, seen = [], set()
    for q, ans in pairs:
        q = str(q).strip()
        if not q or q in seen: continue
        seen.add(q); fs.append({"q": q, "answers": sorted({norm(a) for a in ans})})
    return fs

def build(rows, seed, n, n_cal, prefix):
    rows = [r for r in rows if len(r["facets"]) >= 2]
    rows.sort(key=lambda x: str(x["aid"])); random.Random(seed).shuffle(rows)
    pick = rows[:n] if n else rows
    n_cal = n_cal if n_cal else len(pick) // 3
    entries, pairs = [], []
    for k, r in enumerate(pick):
        split = "calib" if k < n_cal else "test"
        for j, f in enumerate(r["facets"]):
            entries.append({"eid": f"{prefix}{k}_{j}", "aid": f"{prefix}{r['aid']}", "split": split, "q": f["q"], "answers": f["answers"]})
        for a, b in itertools.permutations(range(len(r["facets"])), 2):
            if not (set(r["facets"][a]["answers"]) & set(r["facets"][b]["answers"])):
                pairs.append({"stored": f"{prefix}{k}_{a}", "incoming": f"{prefix}{k}_{b}", "split": split})
    return entries, pairs, len(pick)

asqa_rows = [{"aid": r["sample_id"], "facets": facets_from((q["question"], q["short_answers"]) for q in r["qa_pairs"])}
             for _, r in asqa_tr.iterrows()]
amb = pd.read_parquet(hf_hub_download("sewon/ambig_qa", "light/validation-00000-of-00001.parquet", repo_type="dataset"))
amb_rows = []
for _, r in amb.iterrows():
    if norm(r["question"]) in asqa_texts: continue
    a = r["annotations"]; idx = [i for i, t in enumerate(a["type"]) if t == "multipleQAs"]
    if not idx: continue
    qp = a["qaPairs"][idx[0]]
    amb_rows.append({"aid": r["id"], "facets": facets_from(zip(qp["question"], [list(x) for x in qp["answer"]]))})

for name, (rows, seed, n, n_cal, pre) in {"asqa": (asqa_rows, 1, 1200, 400, "a"), "ambig": (amb_rows, 2, 0, 0, "m")}.items():
    os.makedirs(f"{out}/{name}", exist_ok=True)
    e, p, nq = build(rows, seed, n, n_cal, pre)
    json.dump(e, open(f"{out}/{name}/entries.json", "w"), indent=0); json.dump(p, open(f"{out}/{name}/facet_pairs.json", "w"), indent=0)
    h = hashlib.md5(open(f"{out}/{name}/entries.json", "rb").read() + open(f"{out}/{name}/facet_pairs.json", "rb").read()).hexdigest()
    print(name, "questions", nq, "entries", len(e), "facet_pairs", len(p),
          "calib/test pairs", sum(x["split"] == "calib" for x in p), sum(x["split"] == "test" for x in p), "md5", h)
