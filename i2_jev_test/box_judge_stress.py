"""LLM judge on clean / K / KT pairs. Rules: PREREG_JUDGE_STRESS.md. Runs on the box from ~/fc_pilot_v2 (data/entries.json,
data/facet_pairs.json, paraphrases.json). Writes ~/fc_pilot_v2/judge_stress/judge_{clean,K,KT}.json = [kind, stored, incoming, p_yes, yes_bin]."""
import json, os, re, random, hashlib, math, time
from vllm import LLM, SamplingParams

D = os.path.expanduser("~/fc_pilot_v2"); O = f"{D}/judge_stress"; os.makedirs(O, exist_ok=True)
E = {e["eid"]: e for e in json.load(open(f"{D}/data/entries.json"))}
base = [("facet", p["stored"], p["incoming"], E[p["incoming"]]["q"]) for p in json.load(open(f"{D}/data/facet_pairs.json"))]
for r in json.load(open(f"{D}/paraphrases.json")):
    for k, t in enumerate(r["paras"]):
        t = re.sub(r"^\s*(question|rewrite)\s*\d*\s*[:.)-]\s*", "", t, flags=re.I)
        base.append(("para", r["eid"], f"{r['eid']}#p{k}", t))

# --- copied verbatim from run_checkers.py ---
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
# --- end copy ---
NOISE = {"clean": lambda t, k: t, "K": lambda t, k: kw(t), "KT": lambda t, k: typo(kw(t), k)}

JUDGE = ("A cache stored a correct answer to Question A. Would that same answer also be a correct and complete "
         "answer to Question B? Reply with only yes or no.\n\nQuestion A: {a}\nQuestion B: {b}")
llm = LLM("Qwen/Qwen3-8B-FP8", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
tok = llm.get_tokenizer()
chat = lambda c: tok.apply_chat_template([{"role": "user", "content": c}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
SP = SamplingParams(temperature=0.0, max_tokens=4, logprobs=20)
for v, f in NOISE.items():
    items = [(k, st, inc, f(t, inc)) for k, st, inc, t in base]
    t0 = time.time(); outs = llm.generate([chat(JUDGE.format(a=E[i[1]]["q"], b=i[3])) for i in items], SP)
    res, fb = [], 0
    for it, o in zip(items, outs):
        txt = o.outputs[0].text; yb = int(txt.strip().lower().startswith("yes"))
        lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
        y = [x.logprob for x in lp.values() if (x.decoded_token or "").strip() in ("yes", "Yes")]
        n = [x.logprob for x in lp.values() if (x.decoded_token or "").strip() in ("no", "No")]
        if y or n:
            ly = math.log(sum(math.exp(a) for a in y)) if y else -50.0; ln = math.log(sum(math.exp(a) for a in n)) if n else -50.0
            p = 1 / (1 + math.exp(ln - ly))
        else:
            p = float(yb); fb += 1
        res.append([it[0], it[1], it[2], p, yb])
    json.dump(res, open(f"{O}/judge_{v}.json", "w"))
    print(v, "done", len(res), "fallback", fb, "secs", round(time.time() - t0), flush=True)
