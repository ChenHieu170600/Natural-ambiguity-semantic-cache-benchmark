"""W2 separability analysis (rules: PREREG.md). CPU only, existing scores. Writes results.json, RESULT.md, fig_separability.*"""
import json, random, sys, os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "i2_baselines"))
import run_baselines as rb  # load_dataset(ds) -> entries, items, para, cal, aid

DS = ("asqa", "ambig"); ST = ("clean", "K", "KT")
cos1 = np.load(ROOT / "i2_baselines" / "scores_cosine.npz"); cos2 = np.load(ROOT / "i2_robustness" / "scores_embed.npz")
nli = np.load(ROOT / "i2_rewrite_cascade" / "scores_nli.npz"); judge = np.load(ROOT / "i2_rewrite_cascade" / "scores_judge.npz")
SCORERS = {"MiniLM": lambda d, s: cos1[f"minilm_{d}_{s}"], "bge-small": lambda d, s: cos1[f"bge_small_{d}_{s}"],
           "bge-large": lambda d, s: cos2[f"bge_large_{d}_{s}"], "Qwen3-Emb-0.6B": lambda d, s: cos2[f"qwen06_{d}_{s}"],
           "NLI (contrast)": lambda d, s: nli[f"{d}_{s}"], "Judge (contrast)": lambda d, s: judge[f"{d}_{s}"]}
EMB = ["MiniLM", "bge-small", "bge-large", "Qwen3-Emb-0.6B"]

def floor(score, para, reuse_min):
    """min wrong acceptance over thresholds t with paraphrase reuse (score>=t) >= reuse_min; oracle on the given set."""
    ps = np.sort(score[para])[::-1]; k = int(np.ceil(reuse_min * len(ps))) - 1
    if k < 0: return float("nan")
    t = ps[k]  # highest threshold that still reuses >= reuse_min of paraphrases
    return float((score[~para] >= t).mean()), float(t)

def auc(score, para):
    pos, neg = score[para], score[~para]
    allv = np.concatenate([pos, neg]); ranks = allv.argsort().argsort().astype(float) + 1
    # average ranks for ties
    order = np.argsort(allv); sv = allv[order]; r = np.empty(len(allv)); i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]: j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    rp = r[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

def overlap(score, para, bins=50):
    lo, hi = float(score.min()), float(score.max()); edges = np.linspace(lo, hi, bins + 1)
    hp, _ = np.histogram(score[para], edges); hn, _ = np.histogram(score[~para], edges)
    return float(np.minimum(hp / hp.sum(), hn / hn.sum()).sum())

def within_q(score, para, aid):
    bad = tot = 0
    for a in np.unique(aid):
        m = aid == a
        if para[m].any() and (~para[m]).any():
            tot += 1; bad += int(score[m & ~para].max() >= score[m & para].min())
    return bad / tot if tot else float("nan"), tot

res = {}; rng = random.Random(0)
for d in DS:
    entries, items, para, cal, aid = rb.load_dataset(d); test = ~cal
    para_t, aid_t = para[test], aid[test]
    groups = sorted(set(aid_t)); gidx = {g: np.where(aid_t == g)[0] for g in groups}
    boots = [np.concatenate([gidx[g] for g in [rng.choice(groups) for _ in groups]]) for _ in range(2000)]
    for s in ST:
        for name, fn in SCORERS.items():
            sc = np.asarray(fn(d, s), dtype=float)[test]
            f70, t70 = floor(sc, para_t, 0.70); f50, _ = floor(sc, para_t, 0.50); f90, _ = floor(sc, para_t, 0.90)
            bs = sorted(floor(sc[b], para_t[b], 0.70)[0] for b in boots)
            wq, nq = within_q(sc, para_t, aid_t)
            res[f"{d}|{s}|{name}"] = {"floor70": f70, "floor70_ci": [bs[50], bs[1949]], "thr70": t70, "floor50": f50, "floor90": f90,
                                      "auc": auc(sc, para_t), "overlap": overlap(sc, para_t), "within_q_inseparable": wq, "n_q": nq,
                                      "n_para": int(para_t.sum()), "n_wrong": int((~para_t).sum()), "usable_at_70": bool(f70 <= 0.05)}
            print(d, s, name, f"floor70={100*f70:.1f}% [{100*bs[50]:.1f},{100*bs[1949]:.1f}] auc={res[f'{d}|{s}|{name}']['auc']:.3f} "
                  f"overlap={res[f'{d}|{s}|{name}']['overlap']:.2f} withinQ={100*wq:.0f}%", flush=True)

thesis_emb = {e: all(res[f"{d}|{s}|{e}"]["floor70"] > 0.05 for d in DS for s in ST) for e in EMB}
res["_verdict"] = {"per_embedder_supported": thesis_emb, "family_supported": all(thesis_emb.values())}
json.dump(res, open(HERE / "results.json", "w"), indent=1)

# figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 5, figsize=(16, 5.6), sharey=False)
for col, name in enumerate(EMB + ["NLI (contrast)"]):
    for row, s in enumerate(("clean", "KT")):
        ax = axes[row, col]; entries, items, para, cal, aid = rb.load_dataset("asqa"); test = ~cal
        sc = np.asarray(SCORERS[name]("asqa", s), dtype=float)[test]; p = para[test]
        lo, hi = sc.min(), sc.max(); edges = np.linspace(lo, hi, 50)
        ax.hist(sc[p], edges, density=True, alpha=0.55, label="paraphrase (reuse)", color="#2b7bba")
        ax.hist(sc[~p], edges, density=True, alpha=0.55, label="wrong meaning (do not reuse)", color="#d1495b")
        r = res[f"asqa|{s}|{name}"]; ax.axvline(r["thr70"], color="k", ls="--", lw=1)
        ax.set_title(f"{name}, ASQA {s}\nfloor@70% reuse = {100*r['floor70']:.1f}%, AUC {r['auc']:.2f}", fontsize=9)
        ax.set_yticks([]); 
        if row == 1: ax.set_xlabel("score")
axes[0, 0].legend(fontsize=8, loc="upper left")
fig.suptitle("Can a threshold on the score separate paraphrases from sibling interpretations? Dashed line: highest threshold keeping 70% paraphrase reuse", fontsize=10)
fig.tight_layout(); fig.savefig(HERE / "fig_separability.pdf"); fig.savefig(HERE / "fig_separability.png", dpi=130)
print(json.dumps(res["_verdict"]))
