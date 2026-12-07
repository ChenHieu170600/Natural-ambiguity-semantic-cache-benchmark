"""Box stages for the fresh cascade test (rules: PREREG.md). Usage: box_fresh.py STAGE, STAGE in {para, judge, nli}. Works in ~/cascade_fresh.
para : Mistral-7B-AWQ paraphrases, prompt and sampling identical to FacetCache v2 -> {ds}/paraphrases.json
judge: Qwen3-8B-FP8 judge, prompt identical to v2 / judge stress test, P(yes) from top-20 first-token log-probs -> scores_judge.npz
nli  : cross-encoder/nli-deberta-v3-large, min of both entailment directions, fp32 on GPU -> scores_nli.npz
Item order (per dataset): facet pairs in file order, then paraphrases in entry order; conditions clean, K, KT."""
import json, os, re, sys, random, hashlib, math
import numpy as np

D = os.path.expanduser("~/cascade_fresh"); stage = sys.argv[1]; DS = ["asqa", "ambig"]

def lines(t):
    out = []
    for l in t.splitlines():
        l = re.sub(r"^\s*(\d+[\.\)]|[-*•])\s*", "", l).strip().strip('"')
        if l.endswith("?") and len(l.split()) >= 3: out.append(l)
    return out

# --- copied verbatim from i2_jev_test/run_checkers.py ---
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

def items(ds):
    E = {e["eid"]: e for e in json.load(open(f"{D}/data/{ds}/entries.json"))}
    it = [("facet", p["stored"], p["incoming"], E[p["incoming"]]["q"]) for p in json.load(open(f"{D}/data/{ds}/facet_pairs.json"))]
    for r in json.load(open(f"{D}/data/{ds}/paraphrases.json")):
        for k, t in enumerate(r["paras"]):
            t = re.sub(r"^\s*(question|rewrite)\s*\d*\s*[:.)-]\s*", "", t, flags=re.I)
            it.append(("para", r["eid"], f"{r['eid']}#p{k}", t))
    return E, it

if stage == "para":
    from vllm import LLM, SamplingParams
    llm = LLM("TheBloke/Mistral-7B-Instruct-v0.2-AWQ", quantization="awq", max_model_len=2048, gpu_memory_utilization=0.85, seed=0)
    tok = llm.get_tokenizer()
    for ds in DS:
        E = json.load(open(f"{D}/data/{ds}/entries.json"))
        P = [tok.apply_chat_template([{"role": "user", "content":
             "Rewrite the question below in 2 different ways. Each rewrite must keep exactly the same meaning "
             "and need exactly the same answer. Do not add or remove any detail. Output only the 2 questions, "
             f"one per line.\n\nQuestion: {e['q']}"}], tokenize=False, add_generation_prompt=True) for e in E]
        outs = llm.generate(P, SamplingParams(temperature=0.7, top_p=0.95, max_tokens=160, seed=0))
        res = [{"eid": e["eid"], "paras": [p for p in lines(o.outputs[0].text) if p.strip() != e["q"]][:2]} for e, o in zip(E, outs)]
        json.dump(res, open(f"{D}/data/{ds}/paraphrases.json", "w"))
        print(ds, "para done", sum(len(r["paras"]) for r in res), flush=True)

elif stage == "judge":
    from vllm import LLM, SamplingParams
    JUDGE = ("A cache stored a correct answer to Question A. Would that same answer also be a correct and complete "
             "answer to Question B? Reply with only yes or no.\n\nQuestion A: {a}\nQuestion B: {b}")
    llm = LLM("Qwen/Qwen3-8B-FP8", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    tok = llm.get_tokenizer()
    chat = lambda c: tok.apply_chat_template([{"role": "user", "content": c}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    SP = SamplingParams(temperature=0.0, max_tokens=4, logprobs=20); arr = {}
    for ds in DS:
        E, it = items(ds)
        for v, f in NOISE.items():
            outs = llm.generate([chat(JUDGE.format(a=E[i[1]]["q"], b=f(i[3], i[2]))) for i in it], SP)
            ps, bs = [], []
            for o in outs:
                txt = o.outputs[0].text; yb = int(txt.strip().lower().startswith("yes"))
                lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
                y = [x.logprob for x in lp.values() if (x.decoded_token or "").strip() in ("yes", "Yes")]
                n = [x.logprob for x in lp.values() if (x.decoded_token or "").strip() in ("no", "No")]
                if y or n:
                    ly = math.log(sum(math.exp(a) for a in y)) if y else -50.0; ln = math.log(sum(math.exp(a) for a in n)) if n else -50.0
                    p = 1 / (1 + math.exp(ln - ly))
                else:
                    p = float(yb)
                ps.append(p); bs.append(yb)
            arr[f"{ds}_{v}"] = np.array(ps, np.float32); arr[f"{ds}_{v}_bin"] = np.array(bs, np.int8)
            print(ds, v, "judge done", len(ps), flush=True)
    np.savez_compressed(f"{D}/scores_judge.npz", **arr)

elif stage == "nli":
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    name = "cross-encoder/nli-deberta-v3-large"
    tok = AutoTokenizer.from_pretrained(name); m = AutoModelForSequenceClassification.from_pretrained(name).cuda().eval()
    ent = {v.lower(): int(k) for k, v in m.config.id2label.items()}["entailment"]; arr = {}
    @torch.no_grad()
    def pe(a, b):
        out = []
        for i in range(0, len(a), 128):
            enc = tok(a[i:i+128], b[i:i+128], padding=True, truncation=True, return_tensors="pt").to("cuda")
            out.append(torch.softmax(m(**enc).logits.float(), -1)[:, ent].cpu())
        return torch.cat(out)
    for ds in DS:
        E, it = items(ds)
        for v, f in NOISE.items():
            s = [E[i[1]]["q"] for i in it]; n = [f(i[3], i[2]) for i in it]
            arr[f"{ds}_{v}"] = torch.minimum(pe(s, n), pe(n, s)).numpy().astype(np.float32)
            print(ds, v, "nli done", len(it), flush=True)
    np.savez_compressed(f"{D}/scores_nli.npz", **arr)
