"""Run Jev-style reuse checkers on the frozen FacetCache-v2 pairs. Usage: run_checkers.py ARM
ARM in {laya, qwen06, qwen17, xenc, nli, jev}. Writes out/<ARM>.json = list of [kind, stored, incoming, p_yes] and
out/<ARM>_latency.json (median of 50 batch-1 calls). The prompt and criteria are fixed by PREREG.md.
jev reads the OpenRouter key from env OPENROUTER_API_KEY or ~/.config/openrouter/key (never printed)."""
import json, os, re, sys, time, statistics, random

ROOT = "."
V2 = f"{ROOT}/i2_facetcache_pilot/v2"; OUT = f"{ROOT}/i2_jev_test/out"; os.makedirs(OUT, exist_ok=True)
arm = sys.argv[1]
E = {e["eid"]: e for e in json.load(open(f"{V2}/data/entries.json"))}
items = [("facet", p["stored"], p["incoming"], E[p["incoming"]]["q"]) for p in json.load(open(f"{V2}/data/facet_pairs.json"))]
for r in json.load(open(f"{V2}/out/paraphrases.json")):
    for k, t in enumerate(r["paras"]):
        t = re.sub(r"^\s*(question|rewrite)\s*\d*\s*[:.)-]\s*", "", t, flags=re.I)
        items.append(("para", r["eid"], f"{r['eid']}#p{k}", t))

import hashlib
NOISE = os.environ.get("NOISE", "")
STOP = set("the a an of in at on is was were are be been did does do to for by with from that this what which who whom when where how".split())
def kw(t):
    w = re.sub(r"[^\w\s]", " ", re.sub(r"['\u2019]", "", t.lower())).split()
    return " ".join(x for x in w if x not in STOP)
def typo(t, key):
    r = random.Random(int(hashlib.md5(key.encode()).hexdigest(), 16)); w = t.split()
    idx = [i for i, x in enumerate(w) if len(x) >= 5]
    for _ in range(2):
        if not idx: break
        i = r.choice(idx); x = w[i]; j = r.randrange(len(x) - 1); op = r.randrange(3)
        w[i] = x[:j] + x[j+1] + x[j] + x[j+2:] if op == 0 else (x[:j] + x[j+1:] if op == 1 else x[:j] + x[j] + x[j:])
    return " ".join(w)
def stress(t, key):
    if NOISE == "K": return kw(t)
    if NOISE == "KT": return typo(kw(t), key)
    return t
items = [(k, st, inc, stress(t, inc)) for k, st, inc, t in items]

INSTR = ("A cache stored a correct answer to stored_question. Would that same answer also be a correct and "
         "complete answer to new_question?")
CRIT = {"true": "The same answer is correct and complete for the new question",
        "false": "The new question needs a different or additional answer"}
state = lambda it: {"stored_question": E[it[1]]["q"], "new_question": it[3]}

def timed(fn, sample):
    ts = []
    for it in sample:
        t0 = time.perf_counter(); fn([it]); ts.append(time.perf_counter() - t0)
    return {"median_s": statistics.median(ts), "p90_s": sorted(ts)[int(0.9 * len(ts))], "n": len(ts)}

if arm == "laya":
    from laya import Router
    router = Router()
    q = {"reuse_ok": {"type": "noul", "instructions": INSTR, "criteria": CRIT}}
    def fn(batch): return [float(router.predict(state(it), q)["answers"]["reuse_ok"]["noul"]) for it in batch]
elif arm in ("qwen06", "qwen17"):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(16)
    name = {"qwen06": "Qwen/Qwen3-0.6B", "qwen17": "Qwen/Qwen3-1.7B"}[arm]
    tok = AutoTokenizer.from_pretrained(name); model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ["yes", "Yes"]]
    no = [tok.encode(w, add_special_tokens=False)[0] for w in ["no", "No"]]
    def prompt(it):
        s = state(it)
        c = (f"{INSTR}\nYes means: {CRIT['true']}.\nNo means: {CRIT['false']}.\n\n"
             f"stored_question: {s['stored_question']}\nnew_question: {s['new_question']}\n\nReply with only yes or no.")
        return tok.apply_chat_template([{"role": "user", "content": c}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    @torch.no_grad()
    def fn(batch):
        enc = tok([prompt(it) for it in batch], return_tensors="pt", padding=True)
        lg = model(**enc).logits[:, -1, :].float()
        py = torch.logsumexp(lg[:, yes], 1); pn = torch.logsumexp(lg[:, no], 1)
        return torch.sigmoid(py - pn).tolist()
elif arm == "xenc":
    import torch
    from sentence_transformers import CrossEncoder
    torch.set_num_threads(16)
    ce = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cpu")
    def fn(batch): return [float(x) for x in ce.predict([(E[it[1]]["q"], it[3]) for it in batch], activation_fn=torch.nn.Sigmoid(), batch_size=32)]
elif arm == "nli":
    import torch
    from sentence_transformers import CrossEncoder
    torch.set_num_threads(16)
    ce = CrossEncoder("cross-encoder/nli-deberta-v3-large", device="cpu")
    lab = {v.lower(): int(k) for k, v in ce.model.config.id2label.items()}; ent = lab["entailment"]
    def fn(batch):
        a = [(E[it[1]]["q"], it[3]) for it in batch]; b = [(it[3], E[it[1]]["q"]) for it in batch]
        pa = torch.softmax(torch.tensor(ce.predict(a, batch_size=32)), -1)[:, ent]
        pb = torch.softmax(torch.tensor(ce.predict(b, batch_size=32)), -1)[:, ent]
        return torch.minimum(pa, pb).tolist()
elif arm == "cos":
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(16)
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    def fn(batch):
        a = m.encode([E[it[1]]["q"] for it in batch], normalize_embeddings=True); b = m.encode([it[3] for it in batch], normalize_embeddings=True)
        return [float(x) for x in (a * b).sum(1)]
elif arm == "jev":
    import requests
    key = os.environ.get("OPENROUTER_API_KEY") or open(os.path.expanduser("~/.config/openrouter/key")).read().strip()
    H = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    def one(it):
        body = {"model": "typesafe/jev-1.13", "state": state(it),
                "questions": {"reuse_ok": {"type": "noul", "instructions": INSTR, "criteria": CRIT}}}
        for attempt in range(4):
            r = requests.post("https://openrouter.ai/api/alpha/decisions", headers=H, json=body, timeout=60)
            if r.status_code == 200:
                a = r.json()["answers"]["reuse_ok"]
                return float(a["noul"] if isinstance(a, dict) else a)
            time.sleep(2 * (attempt + 1))
        return None
    def fn(batch): return [one(it) for it in batch]
else:
    raise SystemExit("unknown arm")

rng = random.Random(0)
lat = timed(fn, rng.sample(items, 50))
SUF = f"_{NOISE}" if NOISE else ""
json.dump(lat, open(f"{OUT}/{arm}{SUF}_latency.json", "w"))
print(arm, "latency", lat, flush=True)
res, B = [], (16 if arm.startswith("qwen") else 32 if arm in ("xenc", "nli", "cos") else 1)
if arm == "jev":
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex: ps = list(ex.map(one, items))
else:
    ps = []
    for i in range(0, len(items), B):
        ps += fn(items[i:i + B])
        if i % 800 == 0: print(arm, i, flush=True)
res = [[it[0], it[1], it[2], p] for it, p in zip(items, ps)]
json.dump(res, open(f"{OUT}/{arm}{SUF}.json", "w"))
print(arm, "done", len(res), "missing", sum(r[3] is None for r in res))
