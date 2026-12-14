"""W6 T3 -- Sequoia (Infini-AI-Lab/Sequoia @0ff3ff71475ca148f2dfb7545e0de5caf5c67b39).
Sources fetched at the pin and sha256-checked, never copied into the repo:
  Tree/SpecTree.py  ff7318d88785bed478e8f21b1415ebcd25399df3c66aa499343fca2854342174
  Tree/Tree.py      f7eb3c446b262e81a8562dc873511c3096079aa15e0e3ddedd1a357f5ab765a1
  utils.py          5d7091d83f2947f7425461e80e442f0cc70fe6c0f8981b129f869acfe5abd80f
  (read, not executed: tests/testbed.py b8beb47cf3cf66583e87b48282a048a8ad3f03301d54467bfddec5238e40292f)

Executed verbatim: SpecTree.py L7-489 (SpecTree: __init__, collective_grow_static, accept_step L137-157, verify,
construct_grow_map, prepare_for_next_iter; SpecTreeTest incl. accept_step L398-418), Tree.py L3-39 (Tree),
utils.py L5-18 (get_residual, sampling_without_replacement), L65-77 (get_sampling_logits), L87-107 (ChildrenAccept,
_make_causal_mask).
Re-typed glue (ours): the per-prompt driver of testbed.py simulation_fast L53-57, L68-87 (buffers in fp16, one
SpecTree per prompt, loop construct_grow_map(); verify() until enough tokens). Shims for the two CUDA-graph
wrappers (utils.py L109-136, L138-177): CPU stand-ins with the same run() semantics -- copy the inputs into fp16
static buffers, call the verbatim get_residual / sampling_without_replacement, return .clone().
Mocks (ours): draft and target engines. A mock engine keeps the token written at each storage id (KV stand-in),
and for each input row returns logits T * log law(ctx), ctx = the visible tokens (attn_mask row == 0) in storage
order, after the prompt; it asserts |visible| == position_id + 1 (validates the tree mask / KV glue).
gather_kv_incremental(indices, offset) moves stored tokens like the real KV gather. Laws: Dirichlet(2) rows keyed by
crc32(salt, ctx), V = 8 with tokens 0 and 2 (EOS in the code, L208) given zero mass, so 6 live tokens; separate
draft and target salts. dtype fp16 throughout, as shipped (Tree default dtype, engines fp16 in testbed.py L250).

Cases (fixed before any law was seen):
  A  tree root->{1,2,3}, 1->{4,5}, 2->{6}; T = 0.6, top_p = 1.0 (README command). As shipped: SpecTree's uniforms
     self.r (L60) and draft noise self.rand (L84) are drawn once per prompt in __init__ and reused by every later
     verify round (prepare_for_next_iter L261-281 does not redraw them).
  B  tree root->{1,2,3,4}, 1->{5,6}, 5->{7}; T = 0.6, top_p = 0.9 (testbed default): sibling rejection + residual
     under top-p on the target only (draft q has no top-p, L149 and utils L16).
  C  control: case A config, but the driver redraws spectree.r and spectree.rand (same shape/dtype) before every
     construct_grow_map -- isolates the per-round accept logic from the cross-round uniform reuse.
  D  SpecTreeTest (L288-481, the L398-418 path): one verify of a width-4 star, T = 0.6, top_p = 0.9; first token.
  P  planted defect on the case C driver: delete L156 `draft_logits[token] = torch.finfo(self.dtype).min`
     (sibling not removed from q after its rejection, so q is not renormalised over the remaining siblings).
Statistic (fixed in advance): joint law of generated tokens 1 and 2 (36 live cells) vs the exact target law
(what the baseline sampler samples: the verbatim get_sampling_logits nucleus on the same fp16 logits, fp16
softmax, renormalised in float64 -- so fp16 nucleus-boundary decisions match the code's own); also token 3
marginal. Case D: law of the first token only.

usage: python3.12 check.py smoke | run [N=200000] [cases=ABCDP]
"""
import dataclasses, hashlib, itertools, math, subprocess, sys, time, types, zlib
import numpy as np
import torch
from torch.nn.functional import softmax

COMMIT = "0ff3ff71475ca148f2dfb7545e0de5caf5c67b39"
PIN = {"Tree/SpecTree.py": "ff7318d88785bed478e8f21b1415ebcd25399df3c66aa499343fca2854342174",
       "Tree/Tree.py": "f7eb3c446b262e81a8562dc873511c3096079aa15e0e3ddedd1a357f5ab765a1",
       "utils.py": "5d7091d83f2947f7425461e80e442f0cc70fe6c0f8981b129f869acfe5abd80f"}
def fetch(path):
    raw = subprocess.run(["curl", "-fsSL", "--max-time", "60",
                          f"https://raw.githubusercontent.com/Infini-AI-Lab/Sequoia/{COMMIT}/{path}"],
                         check=True, capture_output=True).stdout
    assert hashlib.sha256(raw).hexdigest() == PIN[path], f"pinned hash mismatch: {path}"
    return raw.decode().split("\n")
SPT, TRE, UTL = fetch("Tree/SpecTree.py"), fetch("Tree/Tree.py"), fetch("utils.py")
PLANT_LINE = 155                                   # 0-based index of SpecTree.py L156
assert SPT[PLANT_LINE].strip() == "draft_logits[token] = torch.finfo(self.dtype).min"

def build(planted):
    src = list(SPT)
    if planted: src[PLANT_LINE] = src[PLANT_LINE].replace("draft_logits[token] = torch.finfo(self.dtype).min", "pass")
    ns = {"torch": torch, "softmax": softmax, "dataclasses": dataclasses, "time": time,
          "GraphInferenceEngine": object, "GraphInferenceEngineTG": object}
    exec(compile("\n".join(UTL[4:18]) + "\n\n" + "\n".join(UTL[64:77]) + "\n\n" + "\n".join(UTL[86:107]) + "\n",
                 "utils_L5-18_L65-77_L87-107", "exec"), ns)
    exec(compile("\n".join(TRE[2:39]) + "\n", "Tree_L3-39", "exec"), ns)
    exec(compile("\n".join(src[6:489]) + "\n", "SpecTree_L7-489" + ("_PLANTED_L156" if planted else ""), "exec"), ns)
    def residual_graph(p, q, dim=None):            # CPU stand-in for cuda_graph_for_residual().run (L130-134)
        sp = torch.empty(p.shape, dtype=torch.float16); sq = torch.empty(q.shape, dtype=torch.float16)
        sp.copy_(p); sq.copy_(q); return ns["get_residual"](sp, sq).clone()
    def sampler(num_samples, temperature):         # CPU stand-in for cuda_graph_for_sampling_without_replacement().run
        def run(draft_logits, rand_vector):
            sl = torch.empty(draft_logits.shape, dtype=torch.float16); sr = torch.empty(rand_vector.shape, dtype=torch.float16)
            sl.copy_(draft_logits); sr.copy_(rand_vector)
            return ns["sampling_without_replacement"](sl, sr, num_samples, temperature).clone()
        return run
    ns["_residual_graph"], ns["_sampler"] = residual_graph, sampler
    return ns

V, LIVE, L0, M, SEED = 8, [1, 3, 4, 5, 6, 7], 2, 32, 20261117
def law(ctx, salt):
    rs = np.random.RandomState(zlib.crc32(repr((salt, ctx)).encode()) & 0x7FFFFFFF)
    v = np.zeros(V); v[LIVE] = rs.dirichlet([2.0] * len(LIVE)); return v
def logits16(ctx, salt, T):                        # what the mock engine returns (fp16)
    with np.errstate(divide="ignore"):
        return torch.tensor(T * np.log(law(ctx, salt)), dtype=torch.float16)

class KV:
    def __init__(self, eng): self.eng = eng
    def gather_kv_incremental(self, indices, offset):
        idx = torch.as_tensor(list(indices), dtype=torch.long)
        if len(idx): self.eng.store[offset:offset + len(idx)] = self.eng.store[idx].clone()
class MockEngine:
    dtype = torch.float16
    def __init__(self, salt, T):
        self.salt, self.T, self.store = salt, T, torch.zeros(M, dtype=torch.long)
        self.engine = types.SimpleNamespace(max_length=M, kv_cache=KV(self))
    def inference(self, input_ids, storage_ids, position_ids, attn_mask):
        self.store[storage_ids] = input_ids[0]
        rows = attn_mask[0, 0]; out = torch.empty(1, rows.shape[0], V, dtype=torch.float16)
        for i in range(rows.shape[0]):
            vis = torch.nonzero(rows[i, :M] == 0).flatten()
            assert len(vis) == int(position_ids[0, i]) + 1, "tree mask / KV glue mismatch"
            out[0, i] = logits16(tuple(self.store[vis].tolist()[L0:]), self.salt, self.T)
        return out
    graph_inference = inference
    def gather_kv(self, accept_list):            # SpecTreeTest path: keep accepted rows in order
        self.engine.kv_cache.gather_kv_incremental(accept_list, 0)

def grow_map(children):                            # children: {node: [kids]} in BFS numbering, root 0
    size = 1 + sum(len(v) for v in children.values()); par = {k: p for p, ks in children.items() for k in ks}
    depth = [0] * size; mask = torch.zeros(size, size)
    for n in range(size):
        a = n
        while True:
            mask[n, a] = 1
            if a == 0: break
            a = par[a]
        depth[n] = int(mask[n].sum()) - 1
    levels = [[0]]
    while True:
        nxt = [k for n in levels[-1] for k in children.get(n, [])]
        if not nxt: break
        levels.append(nxt)
    roots, branches = [], []
    for lv in levels[:-1]:
        r = [n for n in lv if children.get(n)]; roots.append(r); branches.append([len(children[n]) for n in r])
    roots.append(levels[-1])                       # draft_step = len(roots); last entry only sets the count
    return {"roots": roots, "branches": branches, "Successors": [children.get(n, []) for n in range(size)],
            "mask": mask, "size": size, "depth": torch.tensor(depth)}

TREE_A = {0: [1, 2, 3], 1: [4, 5], 2: [6]}
TREE_B = {0: [1, 2, 3, 4], 1: [5, 6], 5: [7]}
CASES = {"A": dict(tree=TREE_A, T=0.6, P=1.0, fresh=False, planted=False),
         "B": dict(tree=TREE_B, T=0.6, P=0.9, fresh=False, planted=False),
         "C": dict(tree=TREE_A, T=0.6, P=1.0, fresh=True, planted=False),
         "D": dict(width=4, T=0.6, P=0.9),
         "P": dict(tree=TREE_A, T=0.6, P=1.0, fresh=True, planted=True)}

def make(c):
    cfg = CASES[c]; ns = build(cfg.get("planted", False)); T, P = cfg["T"], cfg["P"]
    if c == "D":
        def trial():
            dtype = torch.float16
            attn = torch.full((M, M), torch.finfo(dtype).min, dtype=dtype)
            st = ns["SpecTreeTest"](draft_model_engine=MockEngine("draft", T), target_model_engine=MockEngine("target", T),
                                    prefix=torch.tensor([1] * L0), temperature=T, top_p=P, max_length=M,
                                    max_width=cfg["width"], attn_mask=attn, sequence=None, new_tokens_buffer=None,
                                    parents_buffer=None, position_ids=torch.zeros(M).long())
            vt = st.verify()[0]; return vt[L0:].tolist(), 1
        return trial
    gm = grow_map(cfg["tree"]); steps = len(gm["roots"])
    callables, gather = {}, {}
    for i in range(steps - 1):                     # testbed.py L271-285
        callables[i] = ns["_sampler"](max(gm["branches"][i]), T)
        mx = max(gm["branches"][i])
        gather[i] = torch.cat([torch.arange(b, dtype=torch.long) + j * mx for j, b in enumerate(gm["branches"][i])])
    def trial():
        dtype = torch.float16                       # testbed.py L52-57, L65-87
        attn = torch.full((M, M), torch.finfo(dtype).min, dtype=dtype)
        dr, tg = MockEngine("draft", T), MockEngine("target", T)
        st = ns["SpecTree"](prefix=torch.tensor([1] * L0), device="cpu", temperature=T, top_p=P, draft_kv_len=0,
                            target_kv_len=0, draft_model_engine=dr, target_model_engine=tg, max_length=M,
                            max_target_seq=M, vocab_size=V, grow_map=gm, attn_mask=attn,
                            sequence=torch.arange(M).long().unsqueeze(-1), new_tokens_buffer=torch.zeros(M).long(),
                            parents_buffer=torch.zeros(M).long(), position_ids=torch.zeros(M).long(),
                            residual_graph=ns["_residual_graph"], sampling_callables=callables,
                            sample_gather_indices=gather)
        n, terminate, rounds = L0, False, 0
        while n < L0 + 3 and not terminate:
            if cfg["fresh"]:                       # control only (ours): fresh randomness every round
                st.r = torch.rand(st.r.shape, dtype=st.r.dtype); st.rand = torch.empty(st.rand.shape, dtype=st.rand.dtype).uniform_()
            st.construct_grow_map()
            vt, _, _, terminate = st.verify(); rounds += 1; n = vt.shape[0]
        return vt[L0:].tolist(), rounds
    return trial

NS0 = None
def eff_target(ctx, T, P):
    """Exact law the code targets = what the baseline (testbed.py L128-131) samples: the verbatim get_sampling_logits
    nucleus on the fp16 logits, then fp16 softmax(. / T), renormalised in float64 (multinomial normalises)."""
    global NS0
    if NS0 is None: NS0 = build(False)
    lg = NS0["get_sampling_logits"](logits=logits16(ctx, "target", T).clone(), top_p=P, T=T, replicate=False)
    pr = softmax(lg / T, dim=-1).double().numpy(); return pr / pr.sum()
def target(c):
    cfg = CASES[c]; T, P = cfg["T"], cfg["P"]
    T12, T3 = np.zeros(V * V), np.zeros(V)
    for a in LIVE:
        pa = eff_target((), T, P)[a]
        for b in LIVE:
            w = pa * eff_target((a,), T, P)[b]
            if w == 0: continue
            T12[a * V + b] += w; T3 += w * eff_target((a, b), T, P)
    assert abs(T12.sum() - 1) < 1e-9
    return T12, T3, eff_target((), T, P)
def zst(cnt, ref, n):
    return [((cnt[i] - n * r) / math.sqrt(n * r * (1 - r))) if 0 < r < 1 else (float("inf") if cnt[i] != n * r else 0.0)
            for i, r in enumerate(ref)]

def run(N, cases, report=True):
    for c in cases:
        torch.manual_seed(SEED); trial = make(c)
        C12, C3, C1 = np.zeros(V * V), np.zeros(V), np.zeros(V); t0 = time.process_time(); short = rsum = 0
        for _ in range(N):
            g, r = trial(); rsum += r; C1[g[0]] += 1
            if c == "D": continue
            if len(g) < 3: short += 1; continue
            C12[g[0] * V + g[1]] += 1; C3[g[2]] += 1
        dt = time.process_time() - t0
        if not report:
            print(f"smoke case {c}: N={N} cpu {dt:.2f}s ({1e3 * dt / N:.2f} ms/trial) short={short} mean rounds {rsum / N:.2f}", flush=True); continue
        T12, T3, T1 = target(c)
        if c == "D":
            z = zst(C1, T1, N)
            print(f"case D N={N} cpu {dt:.0f}s first token: emp {np.round(C1 / N, 4).tolist()} tgt {np.round(T1, 4).tolist()} "
                  f"TV {0.5 * np.abs(C1 / N - T1).sum():.5f} max|z| {max(map(abs, z)):.2f}", flush=True); continue
        n = N - short; z12, z3 = zst(C12, T12, n), zst(C3, T3, n)
        print(f"case {c} N={n} short={short} mean rounds {rsum / N:.3f} cpu {dt:.0f}s\n"
              f"  tokens(1,2): TV {0.5 * np.abs(C12 / n - T12).sum():.5f} max|z| {max(map(abs, z12)):.2f} "
              f"top cells emp {np.round(np.sort(C12 / n)[::-1][:4], 4).tolist()} tgt {np.round(np.sort(T12)[::-1][:4], 4).tolist()}\n"
              f"  token 1: emp {np.round(C1 / N, 4).tolist()} tgt {np.round(T1, 4).tolist()}\n"
              f"  token 3: emp {np.round(C3 / n, 4).tolist()} tgt {np.round(T3, 4).tolist()} "
              f"TV {0.5 * np.abs(C3 / n - T3).sum():.5f} max|z| {max(map(abs, z3)):.2f}", flush=True)

if __name__ == "__main__":
    torch.set_num_threads(1)
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if mode == "smoke": run(200, "ABCDP", report=False)
    else: run(int(sys.argv[2]) if len(sys.argv) > 2 else 200000, sys.argv[3] if len(sys.argv) > 3 else "ABCDP")
