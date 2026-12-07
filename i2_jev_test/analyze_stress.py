"""Stress-test analysis. Rule: PREREG_STRESS.md. Carry-over (theta from ORIGINAL calibration paraphrases) and
recalibrated (theta from STRESSED calibration paraphrases) at 70% target; bootstrap over ambiguous questions."""
import json, os, random, collections
import numpy as np

ROOT = "."
V2 = f"{ROOT}/i2_facetcache_pilot/v2"; OUT = f"{ROOT}/i2_jev_test/out"
E = {e["eid"]: e for e in json.load(open(f"{V2}/data/entries.json"))}
ARMS = ["nli", "laya", "xenc", "cos"]

def load(name):
    f = f"{OUT}/{name}.json"
    if not os.path.exists(f): return None
    return [dict(kind=k, split=E[st]["split"], aid=E[st]["aid"], p=float(p)) for k, st, inc, p in json.load(open(f)) if p is not None]

def theta(rows, tg=0.7):
    ps = sorted([r["p"] for r in rows if r["kind"] == "para" and r["split"] == "calib"], reverse=True)
    return ps[int(np.ceil(tg * len(ps))) - 1]

def rate(rows, kind, th): return float(np.mean([r["p"] >= th for r in rows if r["kind"] == kind and r["split"] == "test"]))

def ci(rows, th):
    by = collections.defaultdict(list)
    for r in rows:
        if r["kind"] == "facet" and r["split"] == "test": by[r["aid"]].append(r["p"] >= th)
    a = sorted(by); g = random.Random(0)
    b = sorted(np.mean([x for k in [g.choice(a) for _ in a] for x in by[k]]) for _ in range(2000))
    return [round(float(b[50]), 4), round(float(b[1949]), 4)]

out = {}
for v in ["KT", "K"]:
    out[v] = {}
    for a in ARMS:
        orig = load(a); st = load(f"{a}_{v}")
        if st is None: continue
        d = {}
        if orig is not None:
            t0 = theta(orig)
            d["carry_over"] = {"theta": round(t0, 4), "test_para_accept": round(rate(st, "para", t0), 4), "test_unsafe": round(rate(st, "facet", t0), 4)}
        t1 = theta(st)
        d["recalibrated"] = {"theta": round(t1, 4), "test_para_accept": round(rate(st, "para", t1), 4),
                             "test_unsafe": round(rate(st, "facet", t1), 4), "ci95": ci(st, t1)}
        out[v][a] = d
kt = out.get("KT", {})
if "nli" in kt:
    n = kt["nli"]["recalibrated"]; others = [kt[a]["recalibrated"]["test_unsafe"] for a in kt if a != "nli"]
    best_other = min(others) if others else 1.0
    if n["test_unsafe"] <= 0.03 and n["ci95"][1] <= 0.05 and best_other >= n["test_unsafe"]: dec = "NLI HOLDS"
    elif n["test_unsafe"] >= 0.10 or best_other <= 0.7 * n["test_unsafe"]: dec = "NLI BREAKS"
    else: dec = "PARTIAL"
    out["decision"] = dec
json.dump(out, open(f"{ROOT}/i2_jev_test/results_stress.json", "w"), indent=1)
print(json.dumps(out, indent=1))
