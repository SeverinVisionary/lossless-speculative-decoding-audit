"""W6 T7 -- Hierarchical Speculative Decoding (ZhouYuxuanYX/Hierarchical-Speculative-Decoding @8f8e88bb77; sources are
fetched at the pinned commit and sha256-checked, not copied here).

Pin: 8f8e88bb77a155e022b29df7ad6586b6515866a7
  transformers/generation/utils.py  855a46248fe7b6f59e381e91d0c936f5591c9f02f58226ca5e9e304c8ff668c0
  tree-hsd/sampled_tree.py          407562079afba44ad5180825cffbf0658d1633ab1e757af0156d7c41d06d5955
  EAGLE-3H/eagle/model/utils.py     99552e535ccb9d3cc0af08c8acb56068cd00f80faf92628b992f7f4bcc0d56c9
  EAGLE-3H/eagle/model/ea_model.py  aed31de2bd0876899f51885d46f551ab2175c94f4e9f580fc7b540beb5a8693d
  EAGLE-3H/eagle/model/cnets.py     b0e2512db4529c9689ffd768e9a2812059a5715d786686a131a751c56fbf3292

Three code paths, one family of cases each.
G  gsm8k path (the one the README's 2026-11-06/10 fixes 8df1d29 and 2e5a4ff touch): transformers/generation/utils.py
   L5248-5792 `_speculative_sampling`, run verbatim with backward=True, clever=True as
   eval_speculative_decoding_llm.py --backward --speculative --clever [--multidraft K --parallel] calls it.
   Shim (ours): the caller's drafting and forwards -- K i.i.d. drafts of length gamma sampled from q with
   torch.multinomial (as the assistant's generate(multigen=K, parallel=True) does: K copies of the prompt sampled
   independently), candidate_logits = log q, new_logits = log p along each draft (temperature 1: the processors are
   the identity), is_done_candidate all False, stop = never. If a call returns one token, a second call from the
   extended context supplies the second token.
S  sampled-tree path: tree-hsd/sampled_tree.py L1-413 (whole file; triton absent so hsd_fused is not defined) with
   topK_genrate bound to the draft layer and evaluate_posterior = make_evaluate_posterior(hsd), exactly as
   tree_bench.py L118-123 configures EAGLE-3H; driven through EAGLE-3H's own decode loop (below).
E  EAGLE-3H/eagle/model/utils.py evaluate_posterior with hsd=True (L420-629) on EAGLE-3's top-k tree.
   For S and E, executed verbatim: EAGLE-3H utils.py L38-55 (prepare_logits_processor) and L233-686 (initialize_tree
   ... evaluate_posterior, update_inference_inputs); ea_model.py L193-366 (eagenerate, hsd flag); cnets.py
   L546-552, L666-827 (init_tree, reset, reset_kv, topK_genrate). Mocks as in w6/T2_eagle/check.py: a token-id
   KV tensor via a mocked initialize_past_key_values, a target __call__ reading prefix + tree_mask ancestry and
   returning log p and a context id as hidden state, a draft layer whose __call__ maps (context id, token) to the
   extended context id and whose lm_head(norm(h)) is log q(context); eos never.
Laws: Dirichlet(2) rows keyed by crc32 of (salt, generated tokens). S/E: V = 6 and the target after the prompt is a
point mass on token 0 (EAGLE's root, sampled in initialize_tree, is then fixed). G: V = 5, no point mass.
Statistic (fixed before any law was seen): joint law of two tokens -- G: the first two generated tokens;
S/E: generated tokens 2 and 3 (the two after the root) -- vs the exact target law, plus the first-token marginal;
z per cell, TV.
Cases:
  G1 single draft, gamma 3                     G2 K = 3 i.i.d. drafts, gamma 2, parallel=True
  S1 sampled tree k = 3, depth 2, spines 0     S2 k = 2, depth 2, spines 1, extra 1   (temperature 1)
  E1 top-k tree k = 3, depth 3, total_token 16, temperature 1 (eval_temperature_1.sh)
  E2 top-k tree k = 2, depth 3, total_token 9, temperature 0.7 (TemperatureLogitsWarper only; see NOTES on top-p)
Planted variants (failure class = the authors' own pre-fix behaviour):
  G1F, G2F  fast=True (keyword of the pinned function): uncapped full-draft test, i.e. the code before 8df1d29.
  S1P  S1 with sampled_tree.py L284 `rho_t = torch.exp(cs - torch.cummax(cs, 0).values)` ->
       `rho_t = torch.exp(cs).clamp(max=1.0)` (running-max cap removed, the same failure class as fast mode).
  E1P  E1 with utils.py L469 `p_new[:, 0] = p_primes[:, current_step_match].clone()` -> `pass`: a later path is
       verified against the fresh target row instead of the residual, so rejected siblings are not removed (the
       textbook failure of sequential sibling verification; one-line edit).
  E1C  (extra, reported but not the power check) E1 with 2e5a4ff reverted in this file: L491
       `q_previous[:, 0] = 1` -> `= log_q_previous[:, current_step_match]` and L501 `p_previous[:, 0] = 1` ->
       `= log_p_previous[:, current_step_match]`. Fixed before any law was seen: by paired-seed comparison of
       evaluate_posterior on 74 captured E1 trees x 20 seeds, the reverted code changes the output in 2 of 1480
       calls, so this variant has little power on top-k trees of this size (see NOTES).
Seed 20261117 (torch and Python random) re-set at the start of each case; torch.set_num_threads(1).

usage: python3.12 check.py smoke | run [N=200000] [cases=G1,G2,S1,S2,E1,E2,G1F,G2F,S1P,E1P,E1C]
"""
import functools, hashlib, math, random, subprocess, sys, textwrap, time, types, typing, zlib
import numpy as np
import torch
from transformers.generation.logits_process import (LogitsProcessorList, RepetitionPenaltyLogitsProcessor,
                                                    TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper)

COMMIT = "8f8e88bb77a155e022b29df7ad6586b6515866a7"
PIN = {"transformers/generation/utils.py": "855a46248fe7b6f59e381e91d0c936f5591c9f02f58226ca5e9e304c8ff668c0",
       "tree-hsd/sampled_tree.py": "407562079afba44ad5180825cffbf0658d1633ab1e757af0156d7c41d06d5955",
       "EAGLE-3H/eagle/model/utils.py": "99552e535ccb9d3cc0af08c8acb56068cd00f80faf92628b992f7f4bcc0d56c9",
       "EAGLE-3H/eagle/model/ea_model.py": "aed31de2bd0876899f51885d46f551ab2175c94f4e9f580fc7b540beb5a8693d",
       "EAGLE-3H/eagle/model/cnets.py": "b0e2512db4529c9689ffd768e9a2812059a5715d786686a131a751c56fbf3292"}
def fetch(path):
    raw = subprocess.run(["curl", "-fsSL", "--max-time", "120",
                          f"https://raw.githubusercontent.com/ZhouYuxuanYX/Hierarchical-Speculative-Decoding/{COMMIT}/{path}"],
                         check=True, capture_output=True).stdout
    assert hashlib.sha256(raw).hexdigest() == PIN[path], f"pinned hash mismatch: {path}"
    return raw.decode().split("\n")
hfu, stl, utl, eam, cnt = (fetch(p) for p in PIN)
def lines(src, a, b): return "\n".join(src[a - 1:b])
assert hfu[5247].startswith("def _speculative_sampling(") and hfu[5791].strip().startswith("return valid_tokens, n_matches, None")
assert eam[192].strip() == "@torch.no_grad()" and eam[365].strip() == "return input_ids, new_token, idx, return_info"
assert cnt[669].strip().startswith("def topK_genrate") and cnt[826].strip().startswith("return draft_tokens")
assert utl[419].strip() == "else:" and utl[628].strip() == "return ind, n_matches-1, p_prime.squeeze()"
E_OLD = {469: "                p_new[:, 0] = p_primes[:, current_step_match].clone()",
         491: "                q_previous[:, 0] = 1", 501: "                p_previous[:, 0] = 1"}
E_NEW = {"sib": {469: "                pass"},
         "carry": {491: "                q_previous[:, 0] = log_q_previous[:, current_step_match]",
                   501: "                p_previous[:, 0] = log_p_previous[:, current_step_match]"}}
S_OLD = "        rho_t = torch.exp(cs - torch.cummax(cs, 0).values)  # rho_m = min(rho_{m-1} p/q, 1), rho_0 = 1"
S_NEW = "        rho_t = torch.exp(cs).clamp(max=1.0)"
assert all(utl[k - 1] == v for k, v in E_OLD.items()) and stl[283] == S_OLD

SEED, L0, MAXLEN = 20261117, 2, 256
def law(ctx, salt, V, point_mass):
    if point_mass and salt == "target" and ctx == ():
        r = np.zeros(V); r[0] = 1.0; return r
    rs = np.random.RandomState(zlib.crc32(repr((salt, ctx)).encode()) & 0x7FFFFFFF)
    return rs.dirichlet([2.0] * V)
def logl(r):
    with np.errstate(divide="ignore"): return np.log(r)

# ---------------------------------------------------------------- G: gsm8k _speculative_sampling
def build_g():
    ns = {"torch": torch, "F": torch.nn.functional}
    exec(compile(lines(hfu, 5248, 5792) + "\n", "hf_utils_L5248-5792", "exec"), ns)
    return ns["_speculative_sampling"]

def g_round(ss, ctx, K, gam, fast, V):
    ids, ql, pl = [], [], []
    for _ in range(K):
        seq, qs = [], []
        for i in range(gam):
            qd = law(ctx + tuple(seq), "draft", V, False); qs.append(logl(qd))
            seq.append(int(torch.multinomial(torch.tensor(qd), 1)))
        ids.append([0] * L0 + seq); ql.append(qs)
        pl.append([logl(law(ctx + tuple(seq[:i]), "target", V, False)) for i in range(gam + 1)])
    valid, n, ind = ss(torch.tensor(ids), torch.tensor(np.array(ql), dtype=torch.float32), gam,
                       torch.tensor(np.array(pl), dtype=torch.float32), torch.zeros(K, dtype=torch.bool),
                       backward=True, return_probs=False, clever=True, multidraft=K, parallel=K > 1, fast=fast,
                       stop=lambda ids, scores=None: False)
    return [int(x) for x in valid[0].tolist()]

def g_trial(ss, c):
    toks = g_round(ss, (), c["K"], c["gamma"], c["fast"], c["V"])
    if len(toks) < 2: toks += g_round(ss, tuple(toks), c["K"], c["gamma"], c["fast"], c["V"])[:1]
    return toks[0], toks[1]

# ---------------------------------------------------------------- S/E: EAGLE-3H decode loop
CTX, CID = [], {}
def cid(ctx):
    if ctx not in CID: CID[ctx] = len(CTX); CTX.append(ctx)
    return CID[ctx]
def mock_init_pkv(base_model, max_length=MAXLEN):
    d = torch.zeros(1, 1, MAXLEN, 1, dtype=torch.float64); cl = torch.zeros(1, dtype=torch.long)
    return (d, cl), [d], cl

def build_eagle(V, planted_e=False, planted_s=False):
    ns = {"torch": torch, "random": random, "time": time, "copy": __import__("copy"),
          "List": typing.List, "Tuple": typing.Tuple, "LogitsProcessorList": LogitsProcessorList,
          "RepetitionPenaltyLogitsProcessor": RepetitionPenaltyLogitsProcessor,
          "TemperatureLogitsWarper": TemperatureLogitsWarper, "TopKLogitsWarper": TopKLogitsWarper,
          "TopPLogitsWarper": TopPLogitsWarper}
    u = list(utl)
    if planted_e:
        for k, v in E_NEW[planted_e].items(): u[k - 1] = v
    exec(compile(lines(u, 38, 55) + "\n\n" + lines(u, 233, 686) + "\n",
                 "eagle3h_utils_L38-55_L233-686" + ("_PLANTED" if planted_e else ""), "exec"), ns)
    ns["initialize_past_key_values"] = mock_init_pkv
    exec(compile("class EaCore:\n" + textwrap.indent(textwrap.dedent(lines(eam, 193, 366)), "    ") + "\n",
                 "eagle3h_ea_model_L193-366", "exec"), ns)
    body = textwrap.dedent(lines(cnt, 546, 552) + "\n\n" + lines(cnt, 666, 827))
    exec(compile("class DraftCore:\n" + textwrap.indent(body, "    ") + "\n", "cnets_L546-552_L666-827", "exec"), ns)
    st = {"__name__": "sampled_tree"}
    s = list(stl)
    if planted_s: s[283] = S_NEW
    exec(compile("\n".join(s), "sampled_tree_L1-413" + ("_PLANTED" if planted_s else ""), "exec"), st)

    class LMHead:
        weight = torch.zeros(1)
        def __call__(self, h):
            ids = h[..., 0]
            rows = np.array([logl(law(CTX[int(i)], "draft", V, True)) for i in ids.reshape(-1).tolist()])
            return torch.tensor(rows).reshape(*ids.shape, V)
    class Draft(ns["DraftCore"]):
        def __init__(self, k, depth, total_token):
            self.top_k, self.depth, self.total_tokens = k, depth, total_token - 1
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
                ctx = tuple(seq[L0:]); lg[k] = logl(law(ctx, "target", V, True)); hd[k, 0] = cid(ctx)
            d[0, 0, L:L + n, 0] = torch.tensor(new, dtype=torch.float64); cl.add_(n)
            hid = torch.tensor(hd)[None]
            return {"hidden_states": [hid]}, torch.tensor(lg)[None], hid
    return ns, st, Draft, Ea

def eagle_trial(env, c):
    ns, st, Draft, Ea = env
    layer = Draft(c["k"], c["depth"], c["total"])
    if c["fam"] == "S":                               # tree_bench.py configure(): builder + verifier swapped in
        layer.topK_genrate = types.MethodType(functools.partial(st["topK_genrate"], spines=c["spines"],
                                                                extra=c["extra"]), layer)
    e = Ea(layer)
    out = e.eagenerate(torch.zeros(1, L0, dtype=torch.long), temperature=c["temp"], max_new_tokens=2,
                       hsd=(c["fam"] == "E"))
    toks = out[0, L0:].tolist()
    assert len(toks) >= 3 and toks[0] == 0, toks
    return toks[1], toks[2]

CASES = {
    "G1": dict(fam="G", V=5, K=1, gamma=3, fast=False), "G2": dict(fam="G", V=5, K=3, gamma=2, fast=False),
    "S1": dict(fam="S", V=6, k=3, depth=2, total=22, spines=0, extra=0, temp=1.0),
    "S2": dict(fam="S", V=6, k=2, depth=2, total=11, spines=1, extra=1, temp=1.0),
    "E1": dict(fam="E", V=6, k=3, depth=3, total=16, temp=1.0), "E2": dict(fam="E", V=6, k=2, depth=3, total=9, temp=0.7),
    "G1F": dict(fam="G", V=5, K=1, gamma=3, fast=True), "G2F": dict(fam="G", V=5, K=3, gamma=2, fast=True),
    "S1P": dict(fam="S", V=6, k=3, depth=2, total=22, spines=0, extra=0, temp=1.0, planted_s=True),
    "E1P": dict(fam="E", V=6, k=3, depth=3, total=16, temp=1.0, planted_e="sib"),
    "E1C": dict(fam="E", V=6, k=3, depth=3, total=16, temp=1.0, planted_e="carry")}

def setup(c):
    if c["fam"] == "G": ss = build_g(); return (lambda: g_trial(ss, c)), None
    env = build_eagle(c["V"], c.get("planted_e", False), c.get("planted_s", False))
    if c["fam"] == "S": env[0]["evaluate_posterior"] = env[1]["make_evaluate_posterior"](env[1]["hsd"])
    return (lambda: eagle_trial(env, c)), env

def target_law(c, env):
    V = c["V"]
    if c["fam"] == "G":
        w = lambda ctx: law(ctx, "target", V, False); root = ()
    else:
        lp = env[0]["prepare_logits_processor"](temperature=c["temp"], top_p=0.0, top_k=0.0)   # eagenerate defaults
        w = lambda ctx: torch.softmax(lp(None, torch.tensor(logl(law(ctx, "target", V, True)))[None])[0], -1).numpy()
        root = (0,)
    p1 = w(root)
    return p1, np.array([p1[a] * w(root + (a,))[b] for a in range(V) for b in range(V)])

def zstats(counts, ref, N):
    return [(counts[v] - N * ref[v]) / math.sqrt(max(N * ref[v] * (1 - ref[v]), 1e-12)) for v in range(len(ref))]

def run(N, names):
    for name in names:
        c = CASES[name]; V = c["V"]; f, env = setup(c)
        torch.manual_seed(SEED); random.seed(SEED)
        c1, c2 = np.zeros(V), np.zeros(V * V); t0 = time.time()
        for _ in range(N):
            a, b = f(); c1[a] += 1; c2[a * V + b] += 1
        t1, t2 = target_law(c, env); z1, z2 = zstats(c1, t1, N), zstats(c2, t2, N)
        print(f"case {name} {c} N={N} wall {time.time() - t0:.0f}s", flush=True)
        print(f"  first freq {np.round(c1 / N, 5).tolist()} target {np.round(t1, 5).tolist()} "
              f"TV {0.5 * np.abs(c1 / N - t1).sum():.5f} max|z| {max(map(abs, z1)):.2f}")
        print(f"  pair TV {0.5 * np.abs(c2 / N - t2).sum():.5f} max|z| vs target {max(map(abs, z2)):.2f} "
              f"(cell {int(np.argmax(np.abs(z2)))}; off-support count {int(c2[t2 == 0].sum())})", flush=True)

def smoke(n=60):
    for name, c in CASES.items():
        f, _ = setup(c); torch.manual_seed(SEED); random.seed(SEED)
        t0 = time.process_time()
        for _ in range(n): f()
        dt = (time.process_time() - t0) / n
        print(f"smoke case {name}: {n} trials ok, {1e3 * dt:.1f} ms CPU/trial -> N=200000 ~ {200000 * dt / 60:.0f} min")

if __name__ == "__main__":
    torch.set_num_threads(1)
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    print("pinned", COMMIT[:10], {k: v[:12] for k, v in PIN.items()}, flush=True)
    if mode == "smoke": smoke(); print("smoke ok (code path and timing only; no law printed)")
    else: run(int(sys.argv[2]) if len(sys.argv) > 2 else 200000,
              (sys.argv[3] if len(sys.argv) > 3 else "G1,G2,S1,S2,E1,E2,G1F,G2F,S1P,E1P,E1C").split(","))
