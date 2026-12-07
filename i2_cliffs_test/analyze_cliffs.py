"""Analysis fixed by PREREG.md. Writes results.json and prints a summary."""
import json, os
import numpy as np

D = "./i2_cliffs_test"
ARMS = ["cos", "cosbge", "xenc", "nli", "laya"]
ASQA = {"cos": 0.393, "cosbge": 0.240, "xenc": 0.094, "nli": 0.008, "laya": 0.043}  # clean ASQA dev test split, 70% para reuse
GROUP = {"P1": "inv", "P2": "inv", "P3": "inv", "N1": "slope", "N2": "slope", "N3": "cliff", "N4": "cliff", "N5": "cliff", "N6": "cliff"}
data = {a: json.load(open(f"{D}/out/{a}.json")) for a in ARMS if os.path.exists(f"{D}/out/{a}.json")}
ref = next(iter(data.values()))
seed = np.array([r[0] for r in ref]); split = np.array([r[1] for r in ref]); axis = np.array([r[2] for r in ref])
hit = np.array([r[3] == "HIT" for r in ref]); cal, test = split == "cal", split == "test"
tseeds = np.unique(seed[test]); idx_by_seed = {s: np.where(test & (seed == s))[0] for s in tseeds}

def cut_for_reuse(p, frac): return np.quantile(p[cal & hit], 1 - frac)
def cut_for_err(p, target):
    for t in np.sort(np.unique(p[cal])):
        if np.mean(p[cal & ~hit] >= t) <= target: return t
    return np.inf
def wrong(p, t, ix): ix = ix[~hit[ix]]; return float(np.mean(p[ix] >= t))

rng = np.random.default_rng(0)
boots = [np.concatenate([idx_by_seed[s] for s in rng.choice(tseeds, len(tseeds))]) for _ in range(2000)]
tix = np.where(test)[0]
res = {"n_test_pairs": int(test.sum()), "n_test_seeds": len(tseeds), "arms": {}}
P, T = {}, {}
for a, rows in data.items():
    p = np.array([r[4] for r in rows], float); P[a] = p; t = cut_for_reuse(p, 0.70); T[a] = t
    b = [wrong(p, t, ix) for ix in boots]
    te = cut_for_err(p, 0.05)
    res["arms"][a] = {
        "wrong_at70": wrong(p, t, tix), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
        "hit_reuse_test": float(np.mean(p[test & hit] >= t)),
        "wrong_at50": wrong(p, cut_for_reuse(p, 0.5), tix), "wrong_at90": wrong(p, cut_for_reuse(p, 0.9), tix),
        "by_group": {g: float(np.mean(p[test & np.isin(axis, [k for k, v in GROUP.items() if v == g])] >= t)) for g in ["slope", "cliff"]},
        "by_axis_reuse": {x: float(np.mean(p[test & (axis == x)] >= t)) for x in sorted(GROUP)},
        "err_target5": {"wrong": wrong(p, te, tix), "hit_reuse": float(np.mean(p[test & hit] >= te))},
        "asqa_over_cliffs": ASQA[a] / max(wrong(p, t, tix), 1e-9)}
if "nli" in P and "laya" in P:
    d = [wrong(P["nli"], T["nli"], ix) - wrong(P["laya"], T["laya"], ix) for ix in boots]
    lo, hi = np.percentile(d, [2.5, 97.5]); n, l = res["arms"]["nli"]["wrong_at70"], res["arms"]["laya"]["wrong_at70"]
    verdict = "METHOD ALIVE" if (l <= 0.7 * n and lo > 0) else "NLI CONFIRMED" if (n < l and hi < 0) else "TIE"
    res["nli_minus_laya"] = {"diff": n - l, "ci95": [float(lo), float(hi)], "verdict": verdict}
if len(data) == len(ARMS):
    from scipy.stats import spearmanr
    order = sorted(ARMS, key=lambda a: res["arms"][a]["wrong_at70"])
    res["ranking"] = {"cliffs_order": order, "asqa_order": sorted(ARMS, key=ASQA.get),
                      "spearman": float(spearmanr([ASQA[a] for a in ARMS], [res["arms"][a]["wrong_at70"] for a in ARMS])[0])}
json.dump(res, open(f"{D}/results.json", "w"), indent=1)
print(json.dumps(res, indent=1))
