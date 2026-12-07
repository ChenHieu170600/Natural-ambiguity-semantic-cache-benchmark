"""Cascade simulation, rules in PREREG_CASCADE_SIM.md. Writes results_cascade_sim.json."""
import json, collections, random
import numpy as np

ROOT = "."
OUT = f"{ROOT}/i2_jev_test/out"
E = {e["eid"]: e for e in json.load(open(f"{ROOT}/i2_facetcache_pilot/v2/data/entries.json"))}
COND = {"clean": ("nli.json", "judge_clean.json"), "K": ("nli_K.json", "judge_K.json"), "KT": ("nli_KT.json", "judge_KT.json")}
BUDGETS = [0.10, 0.20, 0.30, 0.50, 1.00]
Q = np.linspace(0, 100, 41)

def load(cond):
    fn, fj = COND[cond]
    N = {(r[1], r[2]): r for r in json.load(open(f"{OUT}/{fn}"))}
    J = {(r[1], r[2]): r[3] for r in json.load(open(f"{OUT}/{fj}"))}
    keys = [k for k in N if k in J and N[k][3] is not None]
    return dict(n=np.array([N[k][3] for k in keys]), j=np.array([J[k] for k in keys]),
                para=np.array([N[k][0] == "para" for k in keys]), cal=np.array([E[k[0]]["split"] == "calib" for k in keys]),
                aid=np.array([E[k[0]]["aid"] for k in keys]))

def decide(d, lo, hi, tj):
    mid = (d["n"] >= lo) & (d["n"] < hi)
    return (d["n"] >= hi) | (mid & (d["j"] >= tj)), mid

def calibrate(d, B):
    c = d["cal"]; n, j = d["n"][c], d["j"][c]; para = d["para"][c]
    qn, qj = np.percentile(n, Q), np.percentile(j, Q); best = None
    for lo in qn:
        for hi in qn[qn >= lo]:
            mid = (n >= lo) & (n < hi); calls = mid.mean()
            if calls > B + 1e-9: continue
            for tj in qj:
                reuse = (n >= hi) | (mid & (j >= tj))
                pr = reuse[para].mean()
                if pr < 0.70: continue
                key = (reuse[~para].mean(), calls, -pr)
                if best is None or key < best[0]: best = (key, (float(lo), float(hi), float(tj)))
    return best[1] if best else None

def test_metrics(d, params):
    reuse, mid = decide(d, *params); t = ~d["cal"]
    f = t & ~d["para"]; by = collections.defaultdict(list)
    for a, r in zip(d["aid"][f], reuse[f]): by[a].append(r)
    a = sorted(by); g = random.Random(0)
    b = sorted(np.mean([x for k in [g.choice(a) for _ in a] for x in by[k]]) for _ in range(2000))
    return {"wrong": round(float(reuse[f].mean()), 4), "ci95": [round(float(b[50]), 4), round(float(b[1949]), 4)],
            "para_reuse": round(float(reuse[t & d["para"]].mean()), 4), "judge_calls": round(float(mid[t].mean()), 4),
            "params_lo_hi_tj": [round(x, 4) for x in params]}

res = {}
for cond in COND:
    d = load(cond); res[cond] = {}
    for B in BUDGETS:
        p = calibrate(d, B)
        res[cond][str(B)] = test_metrics(d, p) if p else "no feasible setting"
m = res["KT"]["0.2"]
if isinstance(m, str): dec = "NOT WORTH IT (no feasible setting)"
elif m["wrong"] <= 0.05 and m["para_reuse"] >= 0.65 and m["judge_calls"] <= 0.25: dec = "PROMISING"
elif m["wrong"] >= 0.075: dec = "NOT WORTH IT"
else: dec = "MARGINAL"
res["decision"] = dec
json.dump(res, open(f"{ROOT}/i2_jev_test/results_cascade_sim.json", "w"), indent=1)
print(json.dumps(res, indent=1))
