#!/usr/bin/env python3
"""E1 repeated-query stream, fixed by PREREG.md (committed before this file was run).

Usage: run_stream.py validate | run_stream.py run [--workers N]
Reads existing scores only; writes results.json and RESULT.md next to this file.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "i2_baselines"))
import run_baselines as rb  # noqa: E402  (load_dataset, incoming, boots, ci, VARIANCE_MAP, vcache_tau)

DATASETS = ("asqa", "ambig")
STYLES = ("clean", "K", "KT")
EMBS = ("minilm", "bge_small")
SEEDS = (0, 1, 2, 3, 4)
QGRID = np.linspace(0, 100, 41)
TARGET = 0.70
BUDGET = 0.20
DELTA = 0.05
REPEAT = 10

_DATA = {}


def data(ds):
    if ds not in _DATA:
        entries, items, para, cal, aid = rb.load_dataset(ds)
        nli = np.load(ROOT / "i2_rewrite_cascade" / "scores_nli.npz")
        judge = np.load(ROOT / "i2_rewrite_cascade" / "scores_judge.npz")
        cos = np.load(ROOT / "i2_baselines" / "scores_cosine.npz")
        scores = {}
        for st in STYLES:
            scores[("nli", st)] = nli[f"{ds}_{st}"].astype(float)
            scores[("judge", st)] = judge[f"{ds}_{st}"].astype(float)
            for e in EMBS:
                scores[(e, st)] = cos[f"{e}_{ds}_{st}"].astype(float)
            assert all(len(v) == len(items) for v in scores.values())
        keys = {st: [(it["stored"], t) for it, t in zip(items, rb.incoming(items, st))] for st in STYLES}
        _DATA[ds] = dict(items=items, para=para, cal=cal, aid=aid, scores=scores, keys=keys,
                         label=para.astype(int), stored=[it["stored"] for it in items])
    return _DATA[ds]


# ---------------------------------------------------------------- streams
def stream(ds, split, seed):
    """Return (counts over all items, order of item indices) for one split stream."""
    d = data(ds)
    mask = d["cal"] if split == 0 else ~d["cal"]
    idx = np.where(mask)[0]
    n = len(idx)
    rng = np.random.default_rng([seed, split, DATASETS.index(ds)])
    rank = rng.permutation(n) + 1  # rank of each item in idx
    p = 1.0 / rank
    p /= p.sum()
    extra = rng.multinomial((REPEAT - 1) * n, p)
    c = 1 + extra
    order = rng.permutation(np.repeat(idx, c))
    counts = np.zeros(len(d["items"]), dtype=np.int64)
    counts[idx] = c
    assert len(order) == REPEAT * n
    return counts, order


_STREAMS = {}


def get_stream(ds, split, seed):
    k = (ds, split, seed)
    if k not in _STREAMS:
        _STREAMS[k] = stream(ds, split, seed)
    return _STREAMS[k]


def pooled(ds, split):
    return sum(get_stream(ds, split, s)[0] for s in SEEDS)


# ---------------------------------------------------------------- vCache (weighted unique rows)
def vcache_tau_w(sims, labels, counts, score, delta):
    """Same maths as run_baselines.vcache_tau on the expanded observation list."""
    from scipy.special import expit
    from scipy.stats import norm
    from sklearn.linear_model import LogisticRegression

    n = int(counts.sum())
    if n < 6:
        return None
    if len(np.unique(labels)) < 2:
        return None
    design = np.column_stack([np.ones(len(sims)), sims])
    try:
        reg = LogisticRegression(penalty=None, solver="lbfgs", tol=1e-8, max_iter=1000, fit_intercept=False)
        reg.fit(design, labels, sample_weight=counts.astype(float))
        intercept, gamma = reg.coef_[0]
        gamma = max(float(gamma), 1e-6)
        t_hat = float(np.clip(-intercept / gamma, 0, 1))
        perfect = np.min(sims[labels == 1]) > np.max(sims[labels == 0])
        if perfect:
            variance = rb.VARIANCE_MAP.get(n, rb.VARIANCE_MAP[48])
        else:
            pr = reg.predict_proba(design)[:, 1]
            w = counts * pr * (1 - pr)
            hess = design.T @ (w[:, None] * design)
            cov = np.linalg.inv(hess)
            grad = np.array([-1 / gamma, intercept / gamma ** 2])
            variance = max(0.0, float(grad @ cov @ grad))
        eps = np.linspace(1e-6, 1 - 1e-6, 50)
        t_prime = np.clip(t_hat + norm.ppf(1 - eps) * math.sqrt(variance), 0, 1)
        lik = expit(gamma * (round(float(score), 3) - t_prime))
        alpha = (1 - eps) * lik
        tau = 1 - delta / (1 - alpha)
        return round(float(np.min(tau)), 5)
    except Exception:
        return None


def vcache_job(args):
    ds, st, emb, split, seed = args
    d = data(ds)
    score = d["scores"][(emb, st)]
    _, order = get_stream(ds, split, seed)
    rng = random.Random(seed)
    obs = collections.defaultdict(dict)  # stored -> {(score, label): count}
    served = np.zeros(len(d["items"]), dtype=np.int64)
    explores = 0
    t0 = time.perf_counter()
    for i in order:
        s = round(float(score[i]), 3)
        lab = int(d["label"][i])
        o = obs[d["stored"][i]]
        if o:
            ks = list(o)
            tau = vcache_tau_w(np.array([k[0] for k in ks]), np.array([k[1] for k in ks]),
                               np.array([o[k] for k in ks], dtype=np.int64), s, DELTA)
        else:
            tau = None
        exploit = tau is not None and rng.random() > tau
        if exploit:
            served[i] += 1
        else:
            explores += 1
        o[(s, lab)] = o.get((s, lab), 0) + 1  # explore label, or gold feedback after a served answer
    return args, served, explores, time.perf_counter() - t0


def validate():
    rng = np.random.default_rng(123)
    worst = 0.0
    n_cmp = 0
    for trial in range(300):
        k = int(rng.integers(1, 6))
        sims = np.round(rng.uniform(0.2, 1.0, k), 3)
        labs = rng.integers(0, 2, k)
        cnt = rng.integers(1, 30, k)
        score = float(np.round(rng.uniform(0.2, 1.0), 3))
        expanded = [(float(s), int(l)) for s, l, c in zip(sims, labs, cnt) for _ in range(c)]
        # unique rows must be unique (score,label)
        a = rb.vcache_tau(expanded, score, DELTA)
        agg = collections.Counter(expanded)
        ks = list(agg)
        b = vcache_tau_w(np.array([x[0] for x in ks]), np.array([x[1] for x in ks]),
                         np.array([agg[x] for x in ks]), score, DELTA)
        if (a is None) != (b is None):
            print("MISMATCH None", a, b)
            worst = float("inf")
            continue
        if a is not None:
            worst = max(worst, abs(a - b))
            n_cmp += 1
    print(json.dumps({"compared": n_cmp, "max_abs_tau_diff": worst}))
    return worst


# ---------------------------------------------------------------- calibration helpers
def wquant_grid(values, weights):
    return np.percentile(np.repeat(values, weights), QGRID)


def single_threshold_w(s, w, para_mask):
    vals = np.sort(np.repeat(s[para_mask], w[para_mask]))[::-1]
    return float(vals[int(math.ceil(TARGET * len(vals))) - 1])


def wmean(x, w):
    return float((x * w).sum() / w.sum())


def calibrate_cascade_w(n, j, para, w):
    """analyze_rw.calibrate with occurrence weights (n, j, para, w restricted to calibration items)."""
    qn, qj = wquant_grid(n, w), wquant_grid(j, w)
    wp, wn = w[para], w[~para]
    best = None
    for lo in qn:
        for hi in qn[qn >= lo]:
            mid = (n >= lo) & (n < hi)
            calls = wmean(mid, w)
            if calls > BUDGET + 1e-9:
                continue
            for tj in qj:
                reuse = (n >= hi) | (mid & (j >= tj))
                pr = wmean(reuse[para], wp)
                if pr < TARGET:
                    continue
                key = (wmean(reuse[~para], wn), calls, -pr)
                if best is None or key < best[0]:
                    best = (key, (float(lo), float(hi), float(tj)))
    return None if best is None else best[1]


def krites_tables(ds, st, split):
    """Group structure per seed: list of (first item, member items) per key, for the split."""
    d = data(ds)
    out = []
    for seed in SEEDS:
        counts, order = get_stream(ds, split, seed)
        first = {}
        for i in order:
            k = d["keys"][st][i]
            if k not in first:
                first[k] = int(i)
        firstflag = np.zeros(len(counts), dtype=np.int64)
        firstflag[list(first.values())] = 1
        out.append((counts, firstflag, first))
    return out


def krites_eval(ds, st, emb, tables, ts, tv):
    """Pooled served counts and judge calls. Key members share cosine (same stored, same text);
    the verifier verdict is the triggering (first) item's judge score."""
    d = data(ds)
    cos = d["scores"][(emb, st)]
    jud = d["scores"][("judge", st)]
    served = np.zeros(len(cos), dtype=np.int64)
    calls = 0
    for counts, firstflag, first in tables:
        hit = cos >= ts
        served += counts * hit
        for k, f in first.items():
            if hit[f] or cos[f] < 0.0:
                continue
            calls += 1
            if jud[f] >= tv:
                members = KEYMEMBERS[(ds, st)][k]
                for m in members:
                    served[m] += counts[m] - (1 if m == f else 0)
    return served, calls


KEYMEMBERS = {}


def keymembers(ds, st):
    if (ds, st) not in KEYMEMBERS:
        g = collections.defaultdict(list)
        for i, k in enumerate(data(ds)["keys"][st]):
            g[k].append(i)
        KEYMEMBERS[(ds, st)] = g
    return KEYMEMBERS[(ds, st)]


def krites_eval_fast(ds, st, emb, tables, ts, tv):
    """Vectorised krites_eval for singleton-only groups, falling back to the loop when duplicates exist."""
    d = data(ds)
    cos = d["scores"][(emb, st)]
    jud = d["scores"][("judge", st)]
    km = keymembers(ds, st)
    if any(len(v) > 1 for v in km.values()):
        return krites_eval(ds, st, emb, tables, ts, tv)
    served = np.zeros(len(cos), dtype=np.int64)
    calls = 0
    hit = cos >= ts
    grey = ~hit & (cos >= 0.0)
    promo = grey & (jud >= tv)
    for counts, firstflag, _ in tables:
        present = counts > 0
        served += counts * hit + (counts - 1) * (promo & present)
        calls += int((grey & present).sum())
    return served, calls


# ---------------------------------------------------------------- bootstrap
class Boot:
    def __init__(self, ds):
        d = data(ds)
        self.idx = rb.boots(d["para"], d["cal"], d["aid"])
        self.test = ~d["cal"]
        self.para = d["para"]
        self.C = pooled(ds, 1)

    def wrong(self, S):
        m = self.test & ~self.para
        return float(S[m].sum() / self.C[m].sum())

    def para_reuse(self, S):
        m = self.test & self.para
        return float(S[m].sum() / self.C[m].sum())

    def reps(self, S):
        return [S[ix].sum() / self.C[ix].sum() for ix in self.idx]

    def summary(self, S):
        return {"wrong": round(self.wrong(S), 4), "ci95": rb.ci(self.reps(S)),
                "para_reuse": round(self.para_reuse(S), 4)}

    def paired(self, Sa, Sb):
        return rb.ci([Sa[ix].sum() / self.C[ix].sum() - Sb[ix].sum() / self.C[ix].sum() for ix in self.idx])


# ---------------------------------------------------------------- main analysis
def run(workers):
    t_start = time.perf_counter()
    jobs = [(ds, st, e, split, seed) for ds in DATASETS for st in STYLES for e in EMBS
            for split in (0, 1) for seed in SEEDS]
    jobs.sort(key=lambda j: (j[0] != "asqa", j[3] == 0))  # big ones first
    vc = {}
    with Pool(workers) as pool:
        for k, (args, served, explores, secs) in enumerate(pool.imap_unordered(vcache_job, jobs)):
            vc[args] = (served, explores, secs)
            print(f"[vcache {k + 1}/{len(jobs)}] {args} explores={explores} {secs:.0f}s", flush=True)
    out = {"design": {"repeat": REPEAT, "zipf_s": 1.0, "seeds": list(SEEDS), "target": TARGET,
                      "budget": BUDGET, "vcache_delta": DELTA}, "cells": {}}
    for ds in DATASETS:
        d = data(ds)
        B = Boot(ds)
        cal, para, test = d["cal"], d["para"], ~d["cal"]
        Wc = pooled(ds, 0)
        Lc, Lt = int(Wc.sum()), int(B.C.sum())
        out["cells"][ds] = {"n_test_facet": int((test & ~para).sum()), "n_test_para": int((test & para).sum()),
                            "test_stream_len_per_seed": Lt // len(SEEDS),
                            "calib_stream_len_per_seed": Lc // len(SEEDS)}
        for st in STYLES:
            cell = out["cells"][ds][st] = {}
            S = {}
            cpar = cal & para

            def calib_stats(dec):
                return (wmean(dec[cal & ~para], Wc[cal & ~para]), wmean(dec[cpar], Wc[cpar]))

            # static single-threshold methods
            for name, key in [("nli", ("nli", st)), ("judge", ("judge", st)),
                              ("cosine_minilm", ("minilm", st)), ("cosine_bge_small", ("bge_small", st))]:
                s = d["scores"][key]
                th = single_threshold_w(s, Wc, cpar)
                dec = (s >= th).astype(np.int64)
                cw, cp = calib_stats(dec)
                S[name] = dec * B.C
                cell[name] = dict(B.summary(S[name]), threshold=round(th, 6), calib_wrong=round(cw, 4),
                                  calib_para_reuse=round(cp, 4), feasible=cp >= TARGET,
                                  judge_calls_per_query=1.0 if name == "judge" else 0.0)
            # cascade (primary: stream-calibrated)
            n, j = d["scores"][("nli", st)], d["scores"][("judge", st)]
            p = calibrate_cascade_w(n[cal], j[cal], para[cal], Wc[cal])
            if p is None:
                cell["cascade"] = {"status": "infeasible", "feasible": False}
            else:
                lo, hi, tj = p
                mid = (n >= lo) & (n < hi)
                dec = ((n >= hi) | (mid & (j >= tj))).astype(np.int64)
                cw, cp = calib_stats(dec)
                S["cascade"] = dec * B.C
                cell["cascade"] = dict(B.summary(S["cascade"]), params_lo_hi_tj=[round(x, 6) for x in p],
                                       calib_wrong=round(cw, 4), calib_para_reuse=round(cp, 4), feasible=True,
                                       judge_calls_per_query=round(float((mid * B.C)[test].sum() / Lt), 4),
                                       judge_calls_per_query_memoised=round(
                                           float(len(SEEDS) * mid[test].sum() / Lt), 4))
            # cascade with earlier pair-level parameters (secondary)
            lo, hi, tj = rb.calibrate_cascade(n, j, para, cal)
            mid = (n >= lo) & (n < hi)
            dec = ((n >= hi) | (mid & (j >= tj))).astype(np.int64)
            cw, cp = calib_stats(dec)
            S2 = dec * B.C
            cell["cascade_pairparams_secondary"] = dict(
                B.summary(S2), params_lo_hi_tj=[round(x, 6) for x in (lo, hi, tj)], calib_para_reuse=round(cp, 4),
                judge_calls_per_query=round(float((mid * B.C)[test].sum() / Lt), 4), in_rule=False)
            # Krites
            tab_c, tab_t = krites_tables(ds, st, 0), krites_tables(ds, st, 1)
            for e in EMBS:
                cs = d["scores"][(e, st)]
                gs, gj = wquant_grid(cs[cal], Wc[cal]), wquant_grid(j[cal], Wc[cal])
                best = None
                for ts in gs:
                    for tv in gj:
                        sv, calls = krites_eval_fast(ds, st, e, tab_c, ts, tv)
                        cp_ = float(sv[cpar].sum() / Wc[cpar].sum())
                        if cp_ < TARGET:
                            continue
                        cw_ = float(sv[cal & ~para].sum() / Wc[cal & ~para].sum())
                        k = (cw_, calls / Lc, -cp_, -float(ts), -float(tv))
                        if best is None or k < best[0]:
                            best = (k, float(ts), float(tv))
                name = f"krites_{e}"
                if best is None:
                    cell[name] = {"status": "infeasible", "feasible": False}
                    continue
                (cw_, cr, ncp, _, _), ts, tv = best
                sv, calls = krites_eval_fast(ds, st, e, tab_t, ts, tv)
                S[name] = sv
                cell[name] = dict(B.summary(sv), static_threshold=round(ts, 6), verifier_threshold=round(tv, 6),
                                  calib_wrong=round(cw_, 4), calib_para_reuse=round(-ncp, 4), feasible=True,
                                  judge_calls_per_query=round(calls / Lt, 4),
                                  promoted_share_of_served=round(float(
                                      1 - (B.C * (cs >= ts))[test].sum() / max(1, sv[test].sum())), 4))
            # vCache
            for e in EMBS:
                Sc = sum(vc[(ds, st, e, 0, s)][0] for s in SEEDS)
                St = sum(vc[(ds, st, e, 1, s)][0] for s in SEEDS)
                cw = float(Sc[cal & ~para].sum() / Wc[cal & ~para].sum())
                cp = float(Sc[cpar].sum() / Wc[cpar].sum())
                ex_t = sum(vc[(ds, st, e, 1, s)][1] for s in SEEDS)
                secs = sum(vc[(ds, st, e, sp, s)][2] for s in SEEDS for sp in (0, 1))
                name = f"vcache_{e}"
                S[name] = St
                cell[name] = dict(B.summary(St), delta=DELTA, calib_wrong=round(cw, 4), calib_para_reuse=round(cp, 4),
                                  feasible=cp >= TARGET, judge_calls_per_query=0.0,
                                  test_exploration_rate=round(ex_t / Lt, 4),
                                  policy_cpu_ms_per_request=round(1000 * secs / (Lc + Lt), 3))
            # paired comparisons against the cascade
            if "cascade" in S:
                for name in S:
                    if name != "cascade":
                        cell[name]["paired_wrong_minus_cascade_ci95"] = B.paired(S[name], S["cascade"])
            # rule pieces
            feas = {m: r for m, r in cell.items() if isinstance(r, dict) and r.get("feasible") and "wrong" in r}
            others = {m: r["wrong"] for m, r in feas.items() if m != "cascade"}
            casc_ok = "cascade" in feas
            cell["rule"] = {
                "cascade_lowest": bool(casc_ok and all(S["cascade"][test & ~para].sum() / B.C[test & ~para].sum()
                                                       <= S[m][test & ~para].sum() / B.C[test & ~para].sum()
                                                       for m in others)),
                "lowest_method": min(feas, key=lambda m: S[m][test & ~para].sum()) if feas else None,
            }
            vk = {m: S[m][test & ~para].sum() / B.C[test & ~para].sum() for m in feas
                  if m.startswith(("vcache_", "krites_"))}
            if vk:
                bm = min(vk, key=vk.get)
                cell["rule"]["best_vcache_krites"] = bm
                cell["rule"]["paired_best_minus_cascade_ci95"] = (cell[bm].get("paired_wrong_minus_cascade_ci95")
                                                                 if casc_ok else None)
            else:
                cell["rule"]["best_vcache_krites"] = None
            print(f"[cell] {ds} {st} " + json.dumps({m: (r.get("wrong"), r.get("para_reuse"), r.get("feasible"))
                                                    for m, r in cell.items() if m != "rule"}), flush=True)
    # verdict
    cells = [(ds, st) for ds in DATASETS for st in STYLES]
    a_count = sum(out["cells"][ds][st]["rule"]["cascade_lowest"] for ds, st in cells)
    b = {}
    for ds in DATASETS:
        r = out["cells"][ds]["KT"]["rule"]
        iv = r.get("paired_best_minus_cascade_ci95")
        b[ds] = bool(iv is not None and iv[0] > 0)
    out["verdict"] = {"A_cells_cascade_lowest": a_count, "A_holds": a_count >= 5, "B_KT_ci_excludes_0": b,
                      "B_holds": all(b.values()), "C5_holds": a_count >= 5 and all(b.values())}
    out["runtime_seconds"] = round(time.perf_counter() - t_start, 1)
    json.dump(out, open(HERE / "results.json", "w"), indent=1, default=lambda x: bool(x) if isinstance(x, np.bool_) else float(x))
    print(json.dumps(out["verdict"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("validate", "run"))
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    if a.stage == "validate":
        validate()
    else:
        run(a.workers)


if __name__ == "__main__":
    main()
