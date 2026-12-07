"""Analysis fixed by PREREG.md. Cascade calibration copied unchanged from i2_cascade_fresh/analyze_fresh.py.
Usage: analyze_rw.py DIR (DIR holds data/, scores_nli.npz, scores_judge.npz, rewrites.json). Writes DIR/results.json."""
import json, sys, collections, random
import numpy as np

D = sys.argv[1]
BUDGETS = [0.10, 0.20, 0.30, 0.50, 1.00]; Q = np.linspace(0, 100, 41)
SN, SJ = np.load(f"{D}/scores_nli.npz"), np.load(f"{D}/scores_judge.npz")

def meta(ds):
    E = {e["eid"]: e for e in json.load(open(f"{D}/data/{ds}/entries.json"))}
    it = [("facet", p["stored"]) for p in json.load(open(f"{D}/data/{ds}/facet_pairs.json"))]
    for r in json.load(open(f"{D}/data/{ds}/paraphrases.json")):
        it += [("para", r["eid"])] * len(r["paras"])
    d = dict(para=np.array([k == "para" for k, _ in it]), cal=np.array([E[s]["split"] == "calib" for _, s in it]),
             aid=np.array([E[s]["aid"] for _, s in it]))
    f = ~d["cal"] & ~d["para"]; by = collections.defaultdict(list)
    for i in np.where(f)[0]: by[d["aid"][i]].append(i)
    a = sorted(by); g = random.Random(0)
    d["boots"] = [np.concatenate([by[k] for k in [g.choice(a) for _ in a]]) for _ in range(2000)]
    return d

def ci(vals): s = sorted(vals); return [round(float(s[50]), 4), round(float(s[1949]), 4)]

def summary(d, reuse, mid=None):
    t = ~d["cal"]
    r = {"wrong": round(float(reuse[t & ~d["para"]].mean()), 4), "ci95": ci([reuse[ix].mean() for ix in d["boots"]]),
         "para_reuse": round(float(reuse[t & d["para"]].mean()), 4)}
    if mid is not None: r["judge_calls"] = round(float(mid[t].mean()), 4)
    return r

def single(d, s):
    ps = sorted(s[d["cal"] & d["para"]], reverse=True); th = ps[int(np.ceil(0.7 * len(ps))) - 1]
    return s >= th

def calibrate(d, n, j, B):
    c = d["cal"]; n, j = n[c], j[c]; para = d["para"][c]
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

def cascade(n, j, p):
    lo, hi, tj = p; mid = (n >= lo) & (n < hi); return (n >= hi) | (mid & (j >= tj)), mid

def verdict(c, best_single):
    if c is None: return "FAIL (no feasible setting)"
    if c["wrong"] <= 0.6 * best_single and c["ci95"][1] < best_single and c["para_reuse"] >= 0.65 and c["judge_calls"] <= 0.25: return "PASS"
    if c["wrong"] >= 0.85 * best_single: return "FAIL"
    return "PARTIAL"

res = {}
for ds in ["asqa", "ambig"]:
    m = meta(ds); res[ds] = {"n_items": int(len(m["para"])), "n_test_facet": int((~m["cal"] & ~m["para"]).sum()),
                             "n_test_para": int((~m["cal"] & m["para"]).sum())}
    for v in ["clean", "K", "KT"]:
        r, reuses = {}, {}
        for src in ["raw", "rw"]:
            sfx = "" if src == "raw" else "_rw"
            n = SN[f"{ds}_{v}{sfx}"].astype(float); j = SJ[f"{ds}_{v}{sfx}"].astype(float)
            assert len(n) == len(j) == len(m["para"])
            u = single(m, n); r[f"nli_{src}"] = summary(m, u)
            u = single(m, j); r[f"judge_{src}"] = summary(m, u)
            r[f"cascade_{src}"] = {}
            for B in BUDGETS:
                p = calibrate(m, n, j, B)
                if p is None: r[f"cascade_{src}"][str(B)] = None; continue
                u, mid = cascade(n, j, p); r[f"cascade_{src}"][str(B)] = dict(summary(m, u, mid), params_lo_hi_tj=[round(x, 4) for x in p])
                if B == 0.2: reuses[src] = u
        if len(reuses) == 2:
            r["paired_diff_cascade_raw_minus_rw"] = ci([reuses["raw"][ix].mean() - reuses["rw"][ix].mean() for ix in m["boots"]])
        best = min(r["nli_raw"]["wrong"], r["judge_raw"]["wrong"])
        r["best_single_raw"] = best
        r["verdict_rw_cascade_0.2"] = verdict(r["cascade_rw"]["0.2"], best)
        res[ds][v] = r
res["primary_verdict"] = res["asqa"]["KT"]["verdict_rw_cascade_0.2"]
pd_ = res["asqa"]["KT"].get("paired_diff_cascade_raw_minus_rw")
res["rewrite_helps_primary"] = bool(pd_ and pd_[0] > 0)
res["replication_verdict_ambig"] = res["ambig"]["KT"]["verdict_rw_cascade_0.2"]
json.dump(res, open(f"{D}/results.json", "w"), indent=1)
print(json.dumps({k: res[k] for k in ["primary_verdict", "rewrite_helps_primary", "replication_verdict_ambig"]}))
