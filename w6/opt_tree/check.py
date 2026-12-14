"""W6 T5 -- OPT-Tree (Jikai0Wang/OPT-Tree @8102cb247990811298e3fe40b8dc21509b811fe6), classic and opt_eagle paths.
Sources fetched at the pin and sha256-checked, never copied into the repo:
  opt_classic/utils.py     f05949f480fd10458b1d8571bfaac9db4765e6d32bec54d0c16c8fd295d44514
  opt_classic/model.py     c87c6eb21d035216f07663b411d6318836f7a8e90e5ceef1811dac255a00550e
  opt_classic/tree.py      886129f536ef6f407d360070004bfcbfbd60191202422aec1197fe52a534251e (== opt_eagle/tree.py)
  opt_classic/kv_cache.py  a6ab71a65fab2819ada881b2e9380e2857d12955485dc5204bef90a9b888a53d
  opt_eagle/utils.py       3375c77123703a7c9766d7f42f4d02a4102ec7d1de381daf6983224974f777d0
  opt_eagle/ea_model.py    b7cedabf45d4fc05bb172ed18f6b174975184f147d02ab404ca2a067a6796b43
  opt_eagle/cnets.py       80224c7cbf60bf3a4dd236fb1c2cba232e093379d7d5a9b632e11a53c857398a

Executed verbatim:
  classic: utils.py L17-48 (timer, prepare_logits_processor), L75-159 (tree_decoding, verify L93-159 incl. the
    selection L102-129); model.py L19-318 (SPModel: forward, process_tree_mask, draft = tree builder, spgenerate =
    the generation loop); tree.py L3-94 (Tree); kv_cache.py L4-157 (KVCache, initialize_past_key_values).
  eagle: opt_eagle/utils.py L17-48, L73-170 (tree_decoding, verify L91-170); ea_model.py L19-256 (EaModel.forward,
    eagenerate); cnets.py L671-680 + L682-776 (reset_kv, process_tree_mask, topK_genrate = EAGLE tree builder) as
    methods of a mock head class; tree.py and kv_cache.py as above.
  HF warpers come from the installed transformers (TemperatureLogitsWarper etc.; repo pins 4.41.0).
Mocks (ours): the networks only.
  * base model: base_model.model(input_ids, tree_attention_mask, past_key_values, ...) appends the input tokens to
    the authors' KVCache (verbatim cat) and returns hidden = log p(ctx) per row; base_model.lm_head = identity.
    ctx = cached prefix + the input tokens visible in tree_attention_mask (1 = visible; causal if None).
  * classic draft model: draft_model.model(input_ids, past_key_values, tree_attention_mask, return_kv, is_draft)
    keeps a tuple KV of token ids; visible = additive mask == 0 (process_tree_mask); returns log q(ctx);
    lm_head = identity.
  * EAGLE head: __call__(hidden_states, input_ids, tree_attention_mask, past_key_values, position_ids, use_cache)
    same tuple-KV logic on the (shifted) token ids, returns log q(visible tokens); diff_device = False.
  * config/attributes for initialize_past_key_values (1 layer, 1 head, max_position_embeddings 64); tokenizer
    eos_token_id = 99 (never produced); print = no-op in the exec'd modules.
  Laws: Dirichlet(2) rows over V = 6 keyed by crc32(salt, ctx), separate target/draft salts.

Cases (fixed before any law was seen; T = 1 is the paper's Table 3 sampling setting):
  A  classic, nodes = 4, threshold = 0.5, max_depth = 5, T = 1: top-4 siblings, mixed-depth tree, deepest-correct
     selection (L116).
  B  classic, nodes = 6 (every token a sibling), threshold = 0.1, max_depth = 5, T = 0.7 (TemperatureLogitsWarper on
     the 3-D tree logits, L97).
  C  opt_eagle path (verify + topK_genrate + eagenerate), nodes = 5, threshold = 0.2, max_depth = 5, T = 1.
  P  planted defect on case A: utils.py L110 `correct = torch.where(correct[parent] == 0, 0, correct)` ->
     `correct = correct` (correctness no longer propagated from ancestors, so the deepest node that matches its
     own parent's target sample is selected even under a mismatched ancestor: selection among unverified paths).
Statistic (fixed in advance): joint law of generated tokens 2 and 3 (token 1 is the plain init sample, L94-98 of
model.py; tokens 2-3 are the first two tree-verified tokens), 36 cells, vs the exact target law
softmax(log p / T) chained, summed over token 1. Also token 4 marginal.

usage: python3.12 check.py smoke | run [N=200000] [cases=ABCP]
"""
import hashlib, itertools, math, subprocess, sys, time, types, zlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.generation.logits_process import (LogitsProcessorList, RepetitionPenaltyLogitsProcessor,
                                                    TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper)

COMMIT = "8102cb247990811298e3fe40b8dc21509b811fe6"
PIN = {"opt_classic/utils.py": "f05949f480fd10458b1d8571bfaac9db4765e6d32bec54d0c16c8fd295d44514",
       "opt_classic/model.py": "c87c6eb21d035216f07663b411d6318836f7a8e90e5ceef1811dac255a00550e",
       "opt_classic/tree.py": "886129f536ef6f407d360070004bfcbfbd60191202422aec1197fe52a534251e",
       "opt_classic/kv_cache.py": "a6ab71a65fab2819ada881b2e9380e2857d12955485dc5204bef90a9b888a53d",
       "opt_eagle/utils.py": "3375c77123703a7c9766d7f42f4d02a4102ec7d1de381daf6983224974f777d0",
       "opt_eagle/ea_model.py": "b7cedabf45d4fc05bb172ed18f6b174975184f147d02ab404ca2a067a6796b43",
       "opt_eagle/cnets.py": "80224c7cbf60bf3a4dd236fb1c2cba232e093379d7d5a9b632e11a53c857398a"}
def fetch(path):
    raw = subprocess.run(["curl", "-fsSL", "--max-time", "60",
                          f"https://raw.githubusercontent.com/Jikai0Wang/OPT-Tree/{COMMIT}/{path}"],
                         check=True, capture_output=True).stdout
    assert hashlib.sha256(raw).hexdigest() == PIN[path], f"pinned hash mismatch: {path}"
    return raw.decode().split("\n")
SRC = {k: fetch(k) for k in PIN}
PLANT_IDX = 109                                     # 0-based index of opt_classic/utils.py L110
assert SRC["opt_classic/utils.py"][PLANT_IDX].strip() == "correct = torch.where(correct[parent] == 0, 0, correct)"

V, L0, MAXL, SEED = 6, 2, 64, 20261117
def law(ctx, salt):
    rs = np.random.RandomState(zlib.crc32(repr((salt, ctx)).encode()) & 0x7FFFFFFF)
    return rs.dirichlet([2.0] * V)
def loglaw(ctx, salt): return torch.tensor(np.log(law(ctx, salt)), dtype=torch.float32)
L = lambda src, a, b: "\n".join(src[a - 1:b]) + "\n"    # 1-based inclusive line range

def base_ns():
    ns = {"torch": torch, "nn": nn, "F": F, "time": time, "copy": __import__("copy"), "print": lambda *a, **k: None,
          "LogitsProcessorList": LogitsProcessorList, "RepetitionPenaltyLogitsProcessor": RepetitionPenaltyLogitsProcessor,
          "TemperatureLogitsWarper": TemperatureLogitsWarper, "TopKLogitsWarper": TopKLogitsWarper,
          "TopPLogitsWarper": TopPLogitsWarper}
    exec(compile(L(SRC["opt_classic/tree.py"], 3, 94), "tree_L3-94", "exec"), ns)
    exec(compile(L(SRC["opt_classic/kv_cache.py"], 4, 157), "kv_cache_L4-157", "exec"), ns)
    return ns

class Identity(nn.Module):
    def forward(self, x): return x
class TokKV:                                        # tuple-of-tensors KV for the drafts: token ids at dim 2
    @staticmethod
    def cat(kv, ids):
        t = ids.to(torch.float32)[:, None, :, None]
        k = t if kv is None else torch.cat((kv[0][0], t), 2)
        return ((k, k.clone()),)
def visible_ctx(all_tok, rows_mask, n, additive):
    out = []
    for i in range(n):
        m = rows_mask[i]
        vis = (m == 0) if additive else (m == 1)
        out.append(tuple(int(x) for x in all_tok[torch.nonzero(vis).flatten()].tolist()))
    return out

class MockBaseInner:                                # base_model.model
    def __init__(self, owner): self.owner = owner
    def __call__(self, input_ids=None, attention_mask=None, tree_attention_mask=None, past_key_values=None, position_ids=None):
        n = input_ids.shape[1]; kv = past_key_values[0][0]
        prev = int(kv.current_length.item())
        allk = kv.cat(input_ids.to(torch.float32)[:, None, :, None])            # verbatim KVCache.cat
        past_key_values[0][1].cat(input_ids.to(torch.float32)[:, None, :, None])
        toks = allk[0, 0, :, 0].long()
        if tree_attention_mask is None:
            ctxs = [tuple(toks[:prev + i + 1].tolist()) for i in range(n)]
        else:
            tm = tree_attention_mask
            ctxs = [tuple(toks[:prev].tolist()) + tuple(input_ids[0][torch.nonzero(tm[i] == 1).flatten()].tolist())
                    for i in range(n)]
        hid = torch.stack([loglaw(c[L0:], "target") for c in ctxs])[None]
        return (hid,)
class MockBase:
    def __init__(self):
        self.model = MockBaseInner(self); self.lm_head = Identity(); self.dtype = torch.float32
        dev = types.SimpleNamespace(weight=types.SimpleNamespace(device=torch.device("cpu")))
        self.model.layers = [types.SimpleNamespace(self_attn=types.SimpleNamespace(q_proj=dev))]
        self.config = types.SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, max_position_embeddings=MAXL,
                                            hidden_size=1, num_attention_heads=1)

class MockDraftInner:                               # classic draft_model.model
    embed_tokens = types.SimpleNamespace(weight=types.SimpleNamespace(device=torch.device("cpu")))
    def __call__(self, input_ids=None, past_key_values=None, position_ids=None, tree_attention_mask=None,
                 return_kv=True, is_draft=True):
        prev = 0 if past_key_values is None else past_key_values[0][0].shape[2]
        kv = TokKV.cat(past_key_values, input_ids); toks = kv[0][0][0, 0, :, 0].long(); n = input_ids.shape[1]
        if tree_attention_mask is None: ctxs = [tuple(toks[:prev + i + 1].tolist()) for i in range(n)]
        else: ctxs = visible_ctx(toks, tree_attention_mask[0, 0], n, additive=True)
        return torch.stack([loglaw(c[L0:], "draft") for c in ctxs])[None], kv
class MockDraft:
    def __init__(self): self.model = MockDraftInner(); self.lm_head = Identity()

class EaHeadBase:                                   # mock EAGLE head network (the __call__); methods exec'd below
    diff_device = False
    def __call__(self, hidden_states, input_ids, tree_attention_mask=None, past_key_values=None, position_ids=None,
                 use_cache=True, **kw):
        prev = 0 if past_key_values is None else past_key_values[0][0].shape[2]
        kv = TokKV.cat(past_key_values, input_ids); toks = kv[0][0][0, 0, :, 0].long(); n = input_ids.shape[1]
        assert hidden_states.shape[1] == n
        if tree_attention_mask is None: ctxs = [tuple(toks[:prev + i + 1].tolist()) for i in range(n)]
        else: ctxs = visible_ctx(toks, tree_attention_mask[0, 0], n, additive=True)
        return torch.stack([loglaw(c[L0 - 1:], "draft") for c in ctxs])[None], kv   # ids are shifted by one (L687)

def make(c, nodes, thr, depth, T, planted=False):
    ns = base_ns(); ns["initialize_past_key_values"] = ns["initialize_past_key_values"]
    if c in "ABP":
        u = list(SRC["opt_classic/utils.py"])
        if planted: u[PLANT_IDX] = u[PLANT_IDX].replace("correct = torch.where(correct[parent] == 0, 0, correct)", "correct = correct")
        exec(compile(L(u, 17, 48) + L(u, 75, 159), "classic_utils_L17-48_L75-159" + ("_PLANTED_L110" if planted else ""), "exec"), ns)
        exec(compile(L(SRC["opt_classic/model.py"], 19, 318), "classic_model_L19-318", "exec"), ns)
        m = ns["SPModel"].__new__(ns["SPModel"]); nn.Module.__init__(m)
        m.base_model, m.draft_model, m.draft_stable_kv = MockBase(), MockDraft(), None
        m.tokenizer = types.SimpleNamespace(eos_token_id=99)
        gen = lambda ids: m.spgenerate(ids, temperature=T, max_new_tokens=3, max_length=MAXL - 16, nodes=nodes,
                                       threshold=thr, max_depth=depth)
    else:
        u = SRC["opt_eagle/utils.py"]
        exec(compile(L(u, 17, 48) + L(u, 73, 170), "eagle_utils_L17-48_L73-170", "exec"), ns)
        cn = SRC["opt_eagle/cnets.py"]
        ns["EaHeadBase"] = EaHeadBase
        exec(compile("class EaHead(EaHeadBase):\n" + L(cn, 671, 680) + L(cn, 682, 776), "cnets_L671-680_L682-776", "exec"), ns)
        exec(compile(L(SRC["opt_eagle/ea_model.py"], 19, 256), "ea_model_L19-256", "exec"), ns)
        m = ns["EaModel"].__new__(ns["EaModel"]); nn.Module.__init__(m)
        m.base_model = MockBase(); m.ea_layer = ns["EaHead"](); m.tokenizer = types.SimpleNamespace(eos_token_id=99)
        gen = lambda ids: m.eagenerate(ids, temperature=T, max_new_tokens=3, max_length=MAXL - 16, nodes=nodes,
                                       threshold=thr, max_depth=depth)
    inner = ns["verify"]
    def counted(*a, **k):                           # instrumentation only (smoke diagnostics): tree size/depth/accept
        out = inner(*a, **k); draft, pos = a[2], a[3]
        DIAG["calls"] += 1; DIAG["nodes"] += draft.size(1); DIAG["depth"] += int(pos.max() - pos.min()); DIAG["acc"] += out[2]
        return out
    ns["verify"] = counted
    def trial():
        if hasattr(m, "past_key_values"): del m.past_key_values     # fresh KV per trial (first-prompt state)
        out = gen(torch.zeros(1, L0, dtype=torch.long) + 1)
        return out[0, L0:].tolist()
    return trial

DIAG = {}
CASES = {"A": ("A", 4, 0.5, 5, 1.0, False), "B": ("B", 6, 0.1, 5, 0.7, False),
         "C": ("C", 5, 0.2, 5, 1.0, False), "P": ("P", 4, 0.5, 5, 1.0, True)}
def tlaw(ctx, T):
    lg = np.log(law(ctx, "target")) / T; p = np.exp(lg - lg.max()); return p / p.sum()
def target(T):
    T23, T4 = np.zeros(V * V), np.zeros(V)
    for a, b, cc in itertools.product(range(V), repeat=3):
        w = tlaw((), T)[a] * tlaw((a,), T)[b] * tlaw((a, b), T)[cc]
        T23[b * V + cc] += w; T4 += w * tlaw((a, b, cc), T)
    assert abs(T23.sum() - 1) < 1e-9
    return T23, T4
def zst(cnt, ref, n): return [(cnt[i] - n * r) / math.sqrt(n * r * (1 - r)) for i, r in enumerate(ref)]

def run(N, cases, report=True):
    for c in cases:
        DIAG.update(calls=0, nodes=0, depth=0, acc=0); torch.manual_seed(SEED); _, nodes, thr, depth, T, pl = CASES[c]; trial = make(c, nodes, thr, depth, T, pl)
        C23, C4 = np.zeros(V * V), np.zeros(V); t0 = time.process_time(); short = 0; glen = 0
        for _ in range(N):
            g = trial(); glen += len(g)
            if len(g) < 4: short += 1; continue
            C23[g[1] * V + g[2]] += 1; C4[g[3]] += 1
        dt = time.process_time() - t0
        if not report:
            print(f"smoke case {c}: N={N} cpu {dt:.2f}s ({1e3 * dt / N:.2f} ms/trial) short={short} mean committed {glen / N:.2f} "
                  f"per verify: tree nodes {DIAG['nodes'] / DIAG['calls']:.2f} depth {DIAG['depth'] / DIAG['calls']:.2f} "
                  f"accept_length {DIAG['acc'] / DIAG['calls']:.2f}", flush=True); continue
        T23, T4 = target(T); n = N - short; z23, z4 = zst(C23, T23, n), zst(C4, T4, n)
        print(f"case {c} nodes={nodes} thr={thr} depth={depth} T={T} planted={pl} N={n} short={short} cpu {dt:.0f}s\n"
              f"  tokens(2,3): TV {0.5 * np.abs(C23 / n - T23).sum():.5f} max|z| {max(map(abs, z23)):.2f} "
              f"top cells emp {np.round(np.sort(C23 / n)[::-1][:4], 4).tolist()} tgt {np.round(np.sort(T23)[::-1][:4], 4).tolist()}\n"
              f"  token 4: emp {np.round(C4 / n, 4).tolist()} tgt {np.round(T4, 4).tolist()} "
              f"TV {0.5 * np.abs(C4 / n - T4).sum():.5f} max|z| {max(map(abs, z4)):.2f}", flush=True)

if __name__ == "__main__":
    torch.set_num_threads(1)
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if mode == "smoke": run(200, "ABCP", report=False)
    else: run(int(sys.argv[2]) if len(sys.argv) > 2 else 200000, sys.argv[3] if len(sys.argv) > 3 else "ABCP")
