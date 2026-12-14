"""W6 T2 -- EAGLE-2/3 sampling-mode tree verification (SafeAILab/EAGLE @cb7e0841fe, Apache-2.0, but sources are
still fetched at the pinned commit and sha256-checked, not copied here).

Pin: SafeAILab/EAGLE cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b
  eagle/model/utils.py     68dadf1977dd76624f87d0dc5ce9f840783ccaeb7554861f1206daa664367fe9
  eagle/model/ea_model.py  f834fc37d350b9109ad91ac27a29eb2be59153dc0aac48ab753c6e43aa91d506
  eagle/model/cnets.py     b0e2512db4529c9689ffd768e9a2812059a5715d786686a131a751c56fbf3292

Executed verbatim (exec of exact line ranges):
  utils.py    L38-54   prepare_logits_processor (HF TemperatureLogitsWarper / TopPLogitsWarper / TopKLogitsWarper)
  utils.py    L232-473 initialize_tree, reset_tree_mode, reset_past_key_values, generate_candidates, tree_decoding,
                       evaluate_posterior (L337-415, the rule under test), update_inference_inputs
  ea_model.py L198-303 EaModel.eagenerate (the decode loop), as a method of our shim class
  cnets.py    L546-552 Model.init_tree, Model.reset; L666-827 Model.reset_kv, Model.topK_genrate (EAGLE-3 dynamic
              top-k tree builder; cnets1.py's EAGLE-2 copy differs only in head(...) vs lm_head(norm(...)) and d2t)
Mocks / shims (ours), nothing else:
  - initialize_past_key_values: one float64 tensor (1,1,max_length,1) holding token ids + a current_length tensor;
    update_inference_inputs' verbatim KV copy then moves accepted token ids exactly as it moves K/V rows.
  - target model __call__: reads the committed prefix from that tensor, the tree ancestry from
    base_model.model.tree_mask (as attention would), returns logits = log p(context) and hidden = context id,
    appends the inputs to the tensor and advances current_length (as KVCache.cat does).
  - draft layer: __call__ maps (hidden = context id, token) -> id of context + token, returns a past whose
    shape[2] counts processed tokens (stable_kv bookkeeping); lm_head(norm(h)) = log q(context); norm = identity;
    logsoftmax = torch.nn.LogSoftmax; config.vocab_size == draft_vocab_size; tokenizer.eos_token_id = -7 (never).
Synthetic laws: V = 6, Dirichlet(2) rows keyed by crc32 of (salt, generated tokens), separate draft/target salts;
the target law after the prompt is a point mass on token 0, so the first generated token (EAGLE's root, sampled in
initialize_tree) is fixed and the tree verification decides everything after it.
Statistic (fixed before any law was seen): joint law of generated tokens 2 and 3 (the first two tokens after the
root), 36 cells, vs the exact target law p_w(y1 | 0) p_w(y2 | 0, y1), p_w = softmax(processors(log p)); also the
y1 marginal. z per cell = (count - N p) / sqrt(N p (1 - p)); TV of the empirical law.
Cases (temperature > 0, so evaluate_posterior's sampling branch L375-415 runs):
  A  top_k = 3 children per expanded node, depth = 2 (3 draft levels), total_token = 10, temperature 1
  B  top_k = 2, depth = 3 (4 draft levels), total_token = 9, temperature 0.8, top_p 0.85, top_k(target) 5
  P  planted: case A with L409 `if adjustflag and accept_length != candidates.shape[1]:` -> `if False and ...`,
     i.e. after rejected siblings the next token is drawn from the fresh target row instead of the residual
     (rejected siblings not removed): the classic failure of sequential sibling rejection.
Seed 20261117 (torch and Python random) re-set at the start of each case; torch.set_num_threads(1).

usage: python3.12 check.py smoke | run [N=200000] [cases=ABP]
"""
import hashlib, math, random, subprocess, sys, textwrap, time, types, typing, zlib
import numpy as np
import torch
from transformers.generation.logits_process import (LogitsProcessorList, RepetitionPenaltyLogitsProcessor,
                                                    TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper)

COMMIT = "cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b"
PIN = {"eagle/model/utils.py": "68dadf1977dd76624f87d0dc5ce9f840783ccaeb7554861f1206daa664367fe9",
       "eagle/model/ea_model.py": "f834fc37d350b9109ad91ac27a29eb2be59153dc0aac48ab753c6e43aa91d506",
       "eagle/model/cnets.py": "b0e2512db4529c9689ffd768e9a2812059a5715d786686a131a751c56fbf3292"}
def fetch(path):
    raw = subprocess.run(["curl", "-fsSL", "--max-time", "60",
                          f"https://raw.githubusercontent.com/SafeAILab/EAGLE/{COMMIT}/{path}"],
                         check=True, capture_output=True).stdout
    assert hashlib.sha256(raw).hexdigest() == PIN[path], f"pinned hash mismatch: {path}"
    return raw.decode().split("\n")
utl, eam, cnt = (fetch(p) for p in PIN)
def lines(src, a, b): return "\n".join(src[a - 1:b])
UTIL = lines(utl, 38, 54) + "\n\n" + lines(utl, 232, 473) + "\n"
PLANT_OLD = "        if adjustflag and accept_length != candidates.shape[1]:"
PLANT_NEW = "        if False and accept_length != candidates.shape[1]:"
assert utl[408] == PLANT_OLD and UTIL.count(PLANT_OLD) == 1
assert eam[197].strip() == "@torch.no_grad()" and eam[302].strip() == "return input_ids, new_token, idx"
assert cnt[669].strip().startswith("def topK_genrate") and cnt[826].strip().startswith("return draft_tokens")

V, L0, SEED, MAXLEN = 6, 2, 20261117, 256
def law(ctx, salt):
    if salt == "target" and ctx == ():
        r = np.zeros(V); r[0] = 1.0; return r
    rs = np.random.RandomState(zlib.crc32(repr((salt, ctx)).encode()) & 0x7FFFFFFF)
    return rs.dirichlet([2.0] * V)
def logl(r):
    with np.errstate(divide="ignore"): return np.log(r)
CTX, CID = [], {}
def cid(ctx):
    if ctx not in CID: CID[ctx] = len(CTX); CTX.append(ctx)
    return CID[ctx]

def mock_init_pkv(base_model, max_length=MAXLEN):
    d = torch.zeros(1, 1, MAXLEN, 1, dtype=torch.float64); cl = torch.zeros(1, dtype=torch.long)
    return (d, cl), [d], cl

def build(planted):
    ns = {"torch": torch, "random": random, "time": time, "copy": __import__("copy"), "List": typing.List, "Tuple": typing.Tuple,
          "LogitsProcessorList": LogitsProcessorList, "RepetitionPenaltyLogitsProcessor": RepetitionPenaltyLogitsProcessor,
          "TemperatureLogitsWarper": TemperatureLogitsWarper, "TopKLogitsWarper": TopKLogitsWarper,
          "TopPLogitsWarper": TopPLogitsWarper}
    code = UTIL.replace(PLANT_OLD, PLANT_NEW) if planted else UTIL
    exec(compile(code, "utils_L38-54_L232-473" + ("_PLANTED" if planted else ""), "exec"), ns)
    ns["initialize_past_key_values"] = mock_init_pkv
    exec(compile("class EaCore:\n" + textwrap.indent(textwrap.dedent(lines(eam, 198, 303)), "    ") + "\n",
                 "ea_model_L198-303", "exec"), ns)
    body = textwrap.dedent(lines(cnt, 546, 552) + "\n\n" + lines(cnt, 666, 827))
    exec(compile("class DraftCore:\n" + textwrap.indent(body, "    ") + "\n", "cnets_L546-552_L666-827", "exec"), ns)

    class LMHead:
        weight = torch.zeros(1)
        def __call__(self, h):
            ids = h[..., 0]
            rows = np.array([logl(law(CTX[int(i)], "draft")) for i in ids.reshape(-1).tolist()])
            return torch.tensor(rows).reshape(*ids.shape, V)
    class Draft(ns["DraftCore"]):
        def __init__(self, k, depth, total_token):
            self.top_k, self.depth, self.total_tokens = k, depth, total_token - 1   # as EaModel.__init__ L168
            self.config = types.SimpleNamespace(vocab_size=V, draft_vocab_size=V)
            self.d2t = torch.zeros(V, dtype=torch.long)
            self.embed_tokens = types.SimpleNamespace(weight=torch.zeros(1))
            self.lm_head, self.norm, self.logsoftmax = LMHead(), (lambda h: h), torch.nn.LogSoftmax(dim=-1)
            self.init_tree()
        def __call__(self, hidden_states, input_ids, past_key_values=None, position_ids=None, use_cache=True):
            h, t = hidden_states[0, :, 0].tolist(), input_ids[0].tolist()
            assert len(h) == len(t), (len(h), len(t))
            out = torch.tensor([[[float(cid(CTX[int(a)] + (b,)))] for a, b in zip(h, t)]], dtype=torch.float64)
            old = 0 if past_key_values is None else past_key_values[0][0].shape[2]
            return out, ((torch.empty(1, 1, old + len(t), 0),),)
    class Ea(ns["EaCore"]):
        def __init__(self, draft):
            self.ea_layer, self.use_eagle3 = draft, True
            self.base_model = types.SimpleNamespace(model=types.SimpleNamespace(tree_mask=None), lm_head=None)
            self.tokenizer = types.SimpleNamespace(eos_token_id=-7)
        def __call__(self, input_ids, past_key_values=None, output_orig=False, position_ids=None):
            d, cl = past_key_values
            L = int(cl[0]); prefix = [int(x) for x in d[0, 0, :L, 0].tolist()]; new = input_ids[0].tolist(); n = len(new)
            tm = self.base_model.model.tree_mask
            lg, hd = np.empty((n, V)), np.empty((n, 1))
            for k in range(n):
                seq = prefix + (new[:k + 1] if tm is None else [new[m] for m in range(n) if tm[0, 0, k, m] > 0])
                ctx = tuple(seq[L0:]); lg[k] = logl(law(ctx, "target")); hd[k, 0] = cid(ctx)
            d[0, 0, L:L + n, 0] = torch.tensor(new, dtype=torch.float64); cl.add_(n)
            hid = torch.tensor(hd)[None]
            return {"hidden_states": [hid]}, torch.tensor(lg)[None], hid
    return ns, Draft, Ea

CASES = {"A": dict(k=3, depth=2, total=10, temp=1.0, top_p=0.0, top_k=0, planted=False),
         "B": dict(k=2, depth=3, total=9, temp=0.8, top_p=0.85, top_k=5, planted=False),
         "P": dict(k=3, depth=2, total=10, temp=1.0, top_p=0.0, top_k=0, planted=True)}

def target_law(ns, c):
    lp = ns["prepare_logits_processor"](temperature=c["temp"], top_p=c["top_p"], top_k=c["top_k"])
    w = lambda ctx: torch.softmax(lp(None, torch.tensor(logl(law(ctx, "target")))[None])[0], dim=-1).numpy()
    p1 = w((0,))
    return p1, np.array([p1[a] * w((0, a))[b] for a in range(V) for b in range(V)])

def trial(Draft, Ea, c):
    e = Ea(Draft(c["k"], c["depth"], c["total"]))
    out = e.eagenerate(torch.zeros(1, L0, dtype=torch.long), temperature=c["temp"], top_p=c["top_p"],
                       top_k=c["top_k"], max_new_tokens=2)
    toks = out[0, L0:].tolist()
    assert len(toks) >= 3 and toks[0] == 0, toks
    return toks[1], toks[2]

def zstats(counts, ref, N):
    return [(counts[v] - N * ref[v]) / math.sqrt(max(N * ref[v] * (1 - ref[v]), 1e-12)) for v in range(len(ref))]

def run(N, cases):
    for name in cases:
        c = CASES[name]; ns, Draft, Ea = build(c["planted"])
        torch.manual_seed(SEED); random.seed(SEED)
        c1, c2 = np.zeros(V), np.zeros(V * V); t0 = time.time()
        for _ in range(N):
            a, b = trial(Draft, Ea, c); c1[a] += 1; c2[a * V + b] += 1
        t1, t2 = target_law(ns, c)
        z1, z2 = zstats(c1, t1, N), zstats(c2, t2, N)
        print(f"case {name} {c} N={N} wall {time.time() - t0:.0f}s", flush=True)
        print(f"  y1 freq {np.round(c1 / N, 5).tolist()} target {np.round(t1, 5).tolist()} "
              f"TV {0.5 * np.abs(c1 / N - t1).sum():.5f} max|z| {max(map(abs, z1)):.2f}")
        print(f"  (y1,y2) TV {0.5 * np.abs(c2 / N - t2).sum():.5f} max|z| vs target {max(map(abs, z2)):.2f} "
              f"(cell {int(np.argmax(np.abs(z2)))}; target support {int((t2 > 0).sum())} cells, "
              f"off-support count {int(c2[t2 == 0].sum())})", flush=True)

def smoke(n=60):
    for name, c in CASES.items():
        ns, Draft, Ea = build(c["planted"])
        torch.manual_seed(SEED); random.seed(SEED)
        t0 = time.process_time()
        for _ in range(n): trial(Draft, Ea, c)
        dt = (time.process_time() - t0) / n
        print(f"smoke case {name}: {n} trials ok, {1e3 * dt:.1f} ms CPU/trial -> N=200000 ~ {200000 * dt / 60:.0f} min")

if __name__ == "__main__":
    torch.set_num_threads(1)
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    print("pinned", COMMIT[:10], {k: v[:12] for k, v in PIN.items()}, flush=True)
    if mode == "smoke": smoke(); print("smoke ok (code path and timing only; no law printed)")
    else: run(int(sys.argv[2]) if len(sys.argv) > 2 else 200000, sys.argv[3] if len(sys.argv) > 3 else "ABP")
