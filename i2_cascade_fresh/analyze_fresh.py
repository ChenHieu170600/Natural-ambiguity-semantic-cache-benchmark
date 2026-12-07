"""Analysis fixed by PREREG.md. Cascade calibration copied from i2_jev_test/sim_cascade.py (unchanged).
Needs data/{ds}/entries.json, facet_pairs.json, paraphrases.json and scores_nli.npz, scores_judge.npz. Writes results.json."""
import json, re, collections, random
import numpy as np

D = "./i2_cascade_fresh"
BUDGETS = [0.10, 0.20, 0.30, 0.50, 1.00]; Q = np.linspace(0, 100, 41)
SN, SJ = np.load(f"{D}/scores_nli.npz"), np.load(f"{D}/scores_judge.npz")

def meta(ds):
    E = {e["eid"]: e for e in json.load(open(f"{D}/data/{ds}/entries.json"))}
    it = [("facet", p["stored"]) for p in json.load(open(f"{D}/data/{ds}/facet_pairs.json"))]
    for r in json.load(open(f"{D}/data/{ds}/paraphrases.json")):
        it += [("para", r["eid"])] * len(r["paras"])
    return dict(para=np.array([k == "para" for k, _ in it]), cal=np.array([E[s]["split"] == "calib" for _, s in it]),
                aid=np.array([E[s]["aid"] for _, s in it]))

def boot(reuse, d):
    f = ~d["cal"] & ~d["para"]; by = collections.defaultdict(list)
    for a, r in zip(d["aid"][f], reuse[f]): by[a].append(r)
    a = sorted(by); g = random.Random(0)
    b = sorted(np.mean([x for k in [g.choice(a) for _ in a] for x in by[k]]) for _ in range(2000))
    return [round(float(b[50]), 4), round(float(b[1949]), 4)]

def single(d, s):
    ps = sorted(s[d["cal"] & d["para"]], reverse=True); th = ps[int(np.ceil(0.7 * len(ps))) - 1]; reuse = s >= th; t = ~d["cal"]
    return {"wrong": round(float(reuse[t & ~d["para"]].mean()), 4), "ci95": boot(reuse, d),
            "para_reuse": round(float(reuse[t & d["para"]].mean()), 4), "reuse": reuse}

def calibrate(d, B):
    c = d["cal"]; n, j = d["n"][c], d["j"][c]; para = d["para"][c]
    qn, qj = np.percentile(n, Q), np.percentile(j, Q); best = None
    for lo in qn:
        for hi in qn[qn >= lo]:
            mid = (n >= lo) & (n < hi); calls = mid.mean()
            if calls > B + 1e-9: continue
            for tj in qj:
                reuse = (n >= hi) | (mid & (j >= tj)); pr = reuse[para].mean()
                if pr < 0.70: continue
                key = (reuse[~para].mean(), calls, -pr)
                if best is None or key < best[0]: best = (key, (float(lo), float(hi), float(tj)))
    return best[1] if best else None

def cascade(d, p):
    lo, hi, tj = p; mid = (d["n"] >= lo) & (d["n"] < hi); reuse = (d["n"] >= hi) | (mid & (d["j"] >= tj)); t = ~d["cal"]
    return {"wrong": round(float(reuse[t & ~d["para"]].mean()), 4), "ci95": boot(reuse, d),
            "para_reuse": round(float(reuse[t & d["para"]].mean()), 4), "judge_calls": round(float(mid[t].mean()), 4),
            "params_lo_hi_tj": [round(x, 4) for x in p]}

def verdict(c, nli, jud):
    if isinstance(c, str): return "FAIL (no feasible setting)"
    best = min(nli["wrong"], jud["wrong"])
    if c["wrong"] <= 0.6 * best and c["ci95"][1] < best and c["para_reuse"] >= 0.65 and c["judge_calls"] <= 0.25: return "PASS"
    if c["wrong"] >= 0.85 * best: return "FAIL"
    return "PARTIAL"

res = {}
for ds in ["asqa", "ambig"]:
    m = meta(ds); res[ds] = {"n_items": int(len(m["para"])), "n_test_facet": int((~m["cal"] & ~m["para"]).sum()),
                             "n_test_para": int((~m["cal"] & m["para"]).sum())}
    for v in ["clean", "K", "KT"]:
        d = dict(m, n=SN[f"{ds}_{v}"].astype(float), j=SJ[f"{ds}_{v}"].astype(float))
        assert len(d["n"]) == len(m["para"]) == len(d["j"])
        nli = single(d, d["n"]); jud = single(d, d["j"]); nli.pop("reuse"); jud.pop("reuse")
        b = SJ[f"{ds}_{v}_bin"].astype(bool); t = ~m["cal"]
        r = {"nli_alone": nli, "judge_alone": jud,
             "judge_binary": {"wrong": round(float(b[t & ~m["para"]].mean()), 4), "para_reuse": round(float(b[t & m["para"]].mean()), 4)},
             "cascade": {}}
        for B in BUDGETS:
            p = calibrate(d, B); r["cascade"][str(B)] = cascade(d, p) if p else "no feasible setting"
        r["verdict_budget_0.2"] = verdict(r["cascade"]["0.2"], nli, jud)
        res[ds][v] = r
res["primary_verdict"] = res["asqa"]["KT"]["verdict_budget_0.2"]
res["replication_verdict_ambig"] = res["ambig"]["KT"]["verdict_budget_0.2"]
json.dump(res, open(f"{D}/results.json", "w"), indent=1)
print(json.dumps(res, indent=1))
