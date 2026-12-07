"""I2 go/no-go: unsafe semantic-cache hits on natural facet pairs (ASQA) vs paraphrase recall (Cliffs and Slopes).
Decision rule: cleanroom_v1/i2_cache_test/PREREG.md (committed before this run)."""
import json, itertools
import numpy as np, pandas as pd
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer

D = "./i2_cache_test"
asqa = pd.read_parquet(hf_hub_download("din0s/asqa", "data/dev-00000-of-00001-58a9a40c6e69f07b.parquet", repo_type="dataset"))
norm = lambda s: " ".join(str(s).lower().split())
facet = []
for _, r in asqa.iterrows():
    qs = [(q["question"], {norm(a) for a in q["short_answers"]}) for q in r["qa_pairs"]]
    for (q1, a1), (q2, a2) in itertools.combinations(qs, 2):
        if q1.strip() != q2.strip() and not (a1 & a2):
            facet.append((q1, q2))
rows = [json.loads(l) for l in open(hf_hub_download("tedbelford/cliffs-and-slopes-semantic-cache", "data/benchmark.jsonl", repo_type="dataset"))]
EN = {"academic_nlp", "tech_docs", "medical"}
para = [(r["seed_question"], r["variation"]) for r in rows if r["domain"] in EN and r["axis_group"] == "invariant"]
aspect = [(r["seed_question"], r["variation"]) for r in rows if r["domain"] in EN and r["axis"] == "N1"]
print("pairs: ASQA facet", len(facet), "| Cliffs paraphrase", len(para), "| Cliffs aspect N1", len(aspect))

def sims(model, pairs):
    a = model.encode([p[0] for p in pairs], batch_size=256, normalize_embeddings=True, show_progress_bar=False)
    b = model.encode([p[1] for p in pairs], batch_size=256, normalize_embeddings=True, show_progress_bar=False)
    return (a * b).sum(1)

out = {"n": {"asqa_facet": len(facet), "cliffs_paraphrase": len(para), "cliffs_aspect": len(aspect)}, "models": {}}
for name in ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]:
    m = SentenceTransformer(name, device="cpu")
    sf, sp, sa = sims(m, facet), sims(m, para), sims(m, aspect)
    res = {"median": {"asqa_facet": float(np.median(sf)), "cliffs_paraphrase": float(np.median(sp)), "cliffs_aspect": float(np.median(sa))},
           "fixed": {}, "matched": {}}
    for t in [0.80, 0.85, 0.90, 0.95]:
        res["fixed"][str(t)] = {"paraphrase_served": float(np.mean(sp >= t)), "asqa_facet_unsafe": float(np.mean(sf >= t)),
                                "cliffs_aspect_unsafe": float(np.mean(sa >= t))}
    for rec in [0.5, 0.7, 0.9]:
        t = float(np.quantile(sp, 1 - rec))  # threshold that serves `rec` of paraphrases
        res["matched"][str(rec)] = {"threshold": round(t, 3), "asqa_facet_unsafe": float(np.mean(sf >= t)),
                                    "cliffs_aspect_unsafe": float(np.mean(sa >= t))}
    out["models"][name] = res
p = out["models"]["sentence-transformers/all-MiniLM-L6-v2"]["matched"]["0.7"]["asqa_facet_unsafe"]
out["primary_unsafe_rate"] = p
out["decision"] = "GO" if p >= 0.20 else ("NO-GO" if p <= 0.05 else "UNCLEAR")
json.dump(out, open(f"{D}/results.json", "w"), indent=1)
print(json.dumps(out, indent=1))
