"""Analysis for the Jev-style reuse check. Rule: PREREG.md (commit c007476).
theta per arm is calibrated on calibration paraphrases (target acceptance), applied unchanged to test."""
import json, os, random, collections
import numpy as np

ROOT = "."
V2 = f"{ROOT}/i2_facetcache_pilot/v2"; OUT = f"{ROOT}/i2_jev_test/out"
E = {e["eid"]: e for e in json.load(open(f"{V2}/data/entries.json"))}
ARMS = [a for a in ["laya", "qwen06", "qwen17", "xenc", "nli", "jev"] if os.path.exists(f"{OUT}/{a}.json")]
OPEN = [a for a in ARMS if a != "jev"]

def load(a):
    rows = []
    for kind, st, inc, p in json.load(open(f"{OUT}/{a}.json")):
        rows.append(dict(kind=kind, split=E[st]["split"], aid=E[st]["aid"], p=(np.nan if p is None else float(p))))
    return rows

def theta_for(rows, target):
    ps = np.array(sorted([r["p"] for r in rows if r["kind"] == "para" and r["split"] == "calib" and not np.isnan(r["p"])], reverse=True))
    return float(ps[int(np.ceil(target * len(ps))) - 1])  # serve if p >= theta -> acceptance >= target

def rate(rows, kind, split, th):
    v = [r["p"] >= th for r in rows if r["kind"] == kind and r["split"] == split and not np.isnan(r["p"])]
    return float(np.mean(v))

def ece(rows, split="test", bins=10):
    pr = np.array([r["p"] for r in rows if r["split"] == split and not np.isnan(r["p"])])
    y = np.array([r["kind"] == "para" for r in rows if r["split"] == split and not np.isnan(r["p"])], float)
    idx = np.minimum((pr * bins).astype(int), bins - 1)
    return float(sum(abs(pr[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))

def risk_theta(rows, target_unsafe=0.05):
    for th in np.linspace(0, 1, 1001):
        if rate(rows, "facet", "calib", th) <= target_unsafe: return float(th)
    return 1.0

out = {"arms": {}}
R = {a: load(a) for a in ARMS}
for a, rows in R.items():
    d = {"missing": int(sum(np.isnan(r["p"]) for r in rows)), "by_target": {}}
    for tg in [0.5, 0.7, 0.9]:
        th = theta_for(rows, tg)
        d["by_target"][str(tg)] = {"theta": round(th, 4), "calib_unsafe": round(rate(rows, "facet", "calib", th), 4),
                                   "test_unsafe": round(rate(rows, "facet", "test", th), 4),
                                   "test_para_accept": round(rate(rows, "para", "test", th), 4)}
    rt = risk_theta(rows)
    d["risk_control_5pct"] = {"theta": round(rt, 3), "test_unsafe": round(rate(rows, "facet", "test", rt), 4),
                              "test_para_accept": round(rate(rows, "para", "test", rt), 4)}
    d["ece_test"] = round(ece(rows), 4)
    lat = f"{OUT}/{a}_latency.json"
    if os.path.exists(lat): d["latency"] = json.load(open(lat))
    out["arms"][a] = d
# primary open checker chosen on CALIBRATION unsafe at 70%
prim = min(OPEN, key=lambda a: out["arms"][a]["by_target"]["0.7"]["calib_unsafe"])
rows = R[prim]; th = theta_for(rows, 0.7)
by = collections.defaultdict(list)
for r in rows:
    if r["kind"] == "facet" and r["split"] == "test" and not np.isnan(r["p"]): by[r["aid"]].append(r["p"] >= th)
aids = sorted(by); rng = random.Random(0)
boot = sorted(np.mean([x for a in [rng.choice(aids) for _ in aids] for x in by[a]]) for _ in range(2000))
u = out["arms"][prim]["by_target"]["0.7"]["test_unsafe"]; med = out["arms"][prim].get("latency", {}).get("median_s", 9)
out["primary"] = {"checker": prim, "test_unsafe": u, "ci95": [round(float(boot[50]), 4), round(float(boot[1949]), 4)], "median_latency_s": med}
if u <= 0.10 and boot[1949] <= 0.13 and med <= 0.150: out["decision"] = "GO"
elif u >= 0.20: out["decision"] = "NO-GO"
else: out["decision"] = "UNCLEAR"
out["reference_v2"] = {"cosine_minilm": 0.393, "facetcache_v2": 0.294, "qwen3_8b_generative_judge": 0.057}
json.dump(out, open(f"{ROOT}/i2_jev_test/results.json", "w"), indent=1)
print(json.dumps(out, indent=1))
