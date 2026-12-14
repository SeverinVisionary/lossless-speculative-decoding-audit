"""W6 / T10 -- multi-draft reference implementation (repo jsrowan/MultiDraftSpeculativeDecoding
@a9d042912b42e5b2b0ea48d650f1b2e8f05af68a). Sources are fetched at the pinned commit and sha256-checked, never copied.

Pinned files (sha256) and what is executed VERBATIM:
  SpeculativeDecoding/utils.py      5fa221ee2a04b9f0e29e3c192aab18c372001e81d7a821611c4c716a315e6dea  all lines (L1-46)
  SpeculativeDecoding/strategy.py   56270b8b339fef1205fae278a6cb7fbc0375c6ceaa894f1acb889224d2128c52  L2-795
  SpeculativeDecoding/generator.py  a6839a5a7c3de7498b2cd258b4ae60ce291591abc2f46d743650aedbb4aef507  L2-223
  (L1 of strategy.py / generator.py, `from transformers import DynamicCache`, is the only line not executed; the
   name is bound to the mock below. test.py / test_divergence.py / qwen2_std.json read only, for the configurations.)
Driven entry points: SpeculativeGenerator.__call__ (generator.py L68-135) with SpecInferStrategy (strategy.py
L118-258, incl. the L188-214 verify loop read earlier) and SpecTrStrategy (L260-428, K-SEQ with the rho grid of
L265-276); InvariantGenerator.__call__ (L144-223) with InvariantMultiDraftStrategy (L528-661) and
StrongMultiDraftStrategy (L663-795). These are exactly the pairings of test.py L71-90.

Mocks (ours): only the two HF causal LMs and their DynamicCache.
  * MockDynamicCache: the legacy DynamicCache surface the code uses (key_cache / value_cache lists, len, [i] ->
    (k_i, v_i)). One layer.
  * MockLM(input_ids, use_cache, past_key_values, ...): the cache key tensor [B, 1, T, 1] holds the token ids
    themselves, so every slice / repeat / row-select the strategies apply to the cache is applied to the context the
    mock sees. Logits at each new position = log of a synthetic law of the tokens after the prompt (V = 6,
    Dirichlet(2) rows keyed by crc32((salt, ctx)), salts "draft" / "target"); the cache grows by concatenation.
  * eos_token_id = -1 (never emitted); tokenizer.vocab_size = V.

Cases (fixed before any law was seen; V = 6, prompt = 2 dummy tokens, max_draft_len L = 2, max_new_tokens = 2):
  <S>1  K = 2 drafts, temperature [1, 1, 1],          top_k = 6 (no truncation)
  <S>2  K = 3 drafts, temperature [0.7, 0.7, 0.7, 0.7], top_k = 4 (truncation: zero-mass tokens in p and q)
  <S>3  K = 2, temperature [1.0, 0.5, 0.5] (the test_divergence.py L94 setting; drafts colder than target), top_k = 6
        -- for S in {SI, IM, SM} only (the strategies test_divergence.py runs; K-SEQ assumes i.i.d. drafts)
  with S = SI (SpecInfer), TR (SpecTr), IM (InvariantMultiDraft), SM (StrongMultiDraft).
  SIP  PLANTED SI1: strategy.py L219 `target_dist = target_dist - draft_probs[k, depth, :]` ->
       `target_dist = target_dist - 0 * draft_probs[k, depth, :]` (no residual update between sibling drafts:
       independent sibling tests). Failure class: sibling residual not updated.
  TRP  PLANTED TR1: strategy.py L372 `h = target_dist[x] / (rho * draft_probs[k, depth, x])` ->
       `h = target_dist[x] / (1.0 * draft_probs[k, depth, x])` (acceptance ignores the K-SEQ division factor while
       the residual L386 still uses it). Failure class: acceptance/residual mismatch.
  IMR  REPAIR (ours, not the authors' code) IM1 with L636 `last_token = gumbel_sample(logits[alive_group_id, depth]).unsqueeze(0)`
       -> `last_token = (target_ids[alive_group_id] if depth < self.max_draft_len else gumbel_sample(logits[alive_group_id, depth])).unsqueeze(0)`
       i.e. on rejection emit the coupled target sample instead of a fresh one. A control for the IM cases, which
       are a measured test of a suspected defect (see NOTES.md).
Target law: softmax(top-k-filtered target logits / T_target) (LogitsProcessor, utils.py L36-46), composed over two
tokens. Statistic (fixed in advance): primary = law of the FIRST generated token; secondary = joint law of the first
TWO generated tokens (36 cells). Per case: empirical law, TV, max|z| vs target. No exact port is written.

usage: python3.12 check.py smoke | run [N=200000] [cases=comma list, default all]
"""
import hashlib, math, random, subprocess, sys, time, types, zlib
import numpy as np
import torch

COMMIT = "a9d042912b42e5b2b0ea48d650f1b2e8f05af68a"
PIN = {"SpeculativeDecoding/utils.py": "5fa221ee2a04b9f0e29e3c192aab18c372001e81d7a821611c4c716a315e6dea",
       "SpeculativeDecoding/strategy.py": "56270b8b339fef1205fae278a6cb7fbc0375c6ceaa894f1acb889224d2128c52",
       "SpeculativeDecoding/generator.py": "a6839a5a7c3de7498b2cd258b4ae60ce291591abc2f46d743650aedbb4aef507"}
SEED, V, L0, LD, NEW = 20261117, 6, 2, 2, 2
torch.set_num_threads(1)

def fetch(path):
    raw = subprocess.run(["curl", "-fsSL", "--max-time", "60",
                          f"https://raw.githubusercontent.com/jsrowan/MultiDraftSpeculativeDecoding/{COMMIT}/{path}"],
                         check=True, capture_output=True).stdout
    assert hashlib.sha256(raw).hexdigest() == PIN[path], f"pinned hash mismatch: {path}"
    return raw.decode().split("\n")
UT, ST, GE = (fetch(p) for p in PIN)
assert ST[0] == GE[0] == "from transformers import DynamicCache"

class MockDynamicCache:
    def __init__(self): self.key_cache, self.value_cache = [], []
    def __len__(self): return len(self.key_cache)
    def __getitem__(self, i): return (self.key_cache[i], self.value_cache[i])

utils_mod = types.ModuleType("utils"); sys.modules["utils"] = utils_mod   # target of `from utils import ...`
exec(compile("\n".join(UT) + "\n", "utils.py_L1-46", "exec"), utils_mod.__dict__)
def load_strategy(lines, tag):
    ns = {"DynamicCache": MockDynamicCache, "__name__": "strategy_" + tag}
    exec(compile("\n".join(lines[1:795]) + "\n", f"strategy.py_L2-795_{tag}", "exec"), ns)
    return ns
def edit(lines, lineno, old, new):
    lines = list(lines); assert lines[lineno - 1] == old, (lineno, lines[lineno - 1]); lines[lineno - 1] = new
    return lines
STR = load_strategy(ST, "verbatim")
STR_SIP = load_strategy(edit(ST, 219, "                target_dist = target_dist - draft_probs[k, depth, :]",
                             "                target_dist = target_dist - 0 * draft_probs[k, depth, :]"), "SIP")
STR_TRP = load_strategy(edit(ST, 372, "                h = target_dist[x] / (rho * draft_probs[k, depth, x])",
                             "                h = target_dist[x] / (1.0 * draft_probs[k, depth, x])"), "TRP")
STR_IMR = load_strategy(edit(ST, 636, "        last_token = gumbel_sample(logits[alive_group_id, depth]).unsqueeze(0)",
                             "        last_token = (target_ids[alive_group_id] if depth < self.max_draft_len else "
                             "gumbel_sample(logits[alive_group_id, depth])).unsqueeze(0)"), "IMR")
GEN = {"DynamicCache": MockDynamicCache, "__name__": "generator"}
exec(compile("\n".join(GE[1:223]) + "\n", "generator.py_L2-223", "exec"), GEN)

_LAW = {}
def law(salt, ctx):
    k = (salt, ctx)
    if k not in _LAW:
        rs = np.random.RandomState(zlib.crc32(repr(k).encode()) & 0x7FFFFFFF)
        _LAW[k] = np.log(rs.dirichlet([2.0] * V))
    return _LAW[k]

class MockLM:
    device = torch.device("cpu")
    def __init__(self, salt): self.salt = salt
    def __call__(self, input_ids, use_cache=True, past_key_values=None, return_dict=True,
                 output_attentions=False, output_hidden_states=False):
        cache = past_key_values
        B, n = input_ids.shape
        prev = cache.key_cache[0] if len(cache) else torch.zeros(B, 1, 0, 1)
        assert prev.shape[0] == B, (prev.shape, B)
        full = torch.cat((prev[:, 0, :, 0].long(), input_ids), dim=1).tolist(); T0 = prev.shape[2]
        out = np.empty((B, n, V))
        for b in range(B):
            for t in range(T0, T0 + n): out[b, t - T0] = law(self.salt, tuple(full[b][L0:t + 1]))
        k = torch.cat((prev, input_ids.to(torch.float32)[:, None, :, None]), dim=2)
        if len(cache): cache.key_cache[0], cache.value_cache[0] = k, k.clone()
        else: cache.key_cache.append(k); cache.value_cache.append(k.clone())
        return types.SimpleNamespace(logits=torch.tensor(out, dtype=torch.float32), past_key_values=cache)

TOK = types.SimpleNamespace(vocab_size=V)
CFG = {1: (2, [1.0, 1.0, 1.0], 6), 2: (3, [0.7, 0.7, 0.7, 0.7], 4), 3: (2, [1.0, 0.5, 0.5], 6)}
KIND = {"SI": ("SpecInferStrategy", "SpeculativeGenerator"), "TR": ("SpecTrStrategy", "SpeculativeGenerator"),
        "IM": ("InvariantMultiDraftStrategy", "InvariantGenerator"), "SM": ("StrongMultiDraftStrategy", "InvariantGenerator")}
CASES = {f"{s}{c}": (STR, s, c) for s in KIND for c in (1, 2, 3) if not (s == "TR" and c == 3)}
CASES.update({"SIP": (STR_SIP, "SI", 1), "TRP": (STR_TRP, "TR", 1), "IMR": (STR_IMR, "IM", 1)})

def make(case):
    ns, s, c = CASES[case]; K, temps, topk = CFG[c]
    strat = ns[KIND[s][0]](MockLM("target"), MockLM("draft"), TOK, LD, K)   # (target, drafter, tokenizer, L, K)
    return GEN[KIND[s][1]](strat), temps, topk
def trial(gen, temps, topk):
    out = gen(input_ids=torch.zeros(1, L0, dtype=torch.long), eos_token_id=-1, temperature=temps, top_k=topk,
              max_new_tokens=NEW)
    return out.sequences[0, L0:L0 + 2].tolist(), out
def tgt(ctx, T, topk):
    lg = law("target", ctx); keep = np.argsort(lg)[-topk:]
    z = np.full(V, -np.inf); z[keep] = lg[keep] / T; e = np.exp(z - z[keep].max()); return e / e.sum()
def zstats(c, ref, N):
    return [(c[v] - N * ref[v]) / math.sqrt(max(N * ref[v] * (1 - ref[v]), 1e-12)) for v in range(len(ref))]

def run(N, cases):
    for case in cases:
        gen, temps, topk = make(case); T = temps[0]
        random.seed(SEED); torch.manual_seed(SEED)
        c1, c2 = np.zeros(V), np.zeros(V * V); t0 = time.time()
        for _ in range(N):
            (a, b), _ = trial(gen, temps, topk); c1[a] += 1; c2[a * V + b] += 1
        t1 = tgt((), T, topk); t2 = np.array([t1[a] * tgt((a,), T, topk)[b] for a in range(V) for b in range(V)])
        z1, z2 = zstats(c1, t1, N), zstats(c2, t2, N)
        print(f"case {case} N={N} K={CFG[CASES[case][2]][0]} temps={temps} top_k={topk}: first-token freq "
              f"{np.round(c1 / N, 5).tolist()} target {np.round(t1, 5).tolist()} TV {0.5 * np.abs(c1 / N - t1).sum():.5f} "
              f"max|z| {max(map(abs, z1)):.2f} | two-token TV {0.5 * np.abs(c2 / N - t2).sum():.5f} max|z| "
              f"{max(map(abs, z2)):.2f} | {time.time() - t0:.0f}s", flush=True)

def smoke(n=40):
    print("pinned", {k.split('/')[-1]: v[:12] for k, v in PIN.items()})
    tot = 0.0
    for case in CASES:
        gen, temps, topk = make(case); random.seed(SEED); torch.manual_seed(SEED)
        acc, rhos, real_v = [], [], gen.strategy.verify_draft          # smoke-only pass-through recorders
        def rec_v(*a, **k):
            o = real_v(*a, **k); acc.append(o.accept_count); return o
        gen.strategy.verify_draft = rec_v
        ns = CASES[case][0]; real_r = ns["_get_division_factor"]
        def rec_r(*a, **k):
            o = real_r(*a, **k); rhos.append(float(o[0])); return o
        ns["_get_division_factor"] = rec_r
        t0 = time.process_time(); inv = 0
        for _ in range(n):
            r, out = trial(gen, temps, topk); assert len(r) == 2; inv += out.num_invocations
        dt = (time.process_time() - t0) / n; tot += dt
        ns["_get_division_factor"] = real_r
        print(f"smoke {case}: {n} trials ok, invocations/trial {inv / n:.2f}, verify calls ending in a rejection "
              f"{sum(a <= LD for a in acc)}/{len(acc)}" + (f", rho>1 in {sum(x > 1 for x in rhos)}/{len(rhos)} depth steps" if rhos else "")
              + f", {dt * 1e3:.1f} ms CPU/trial -> N=200000 ~ {dt * 2e5 / 3600:.2f} h")
    print(f"smoke total projected N=200000 all cases: {tot * 2e5 / 3600:.2f} h single thread (no law printed)")

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if mode == "smoke": smoke()
    else: run(int(sys.argv[2]) if len(sys.argv) > 2 else 200000,
              sys.argv[3].split(",") if len(sys.argv) > 3 else list(CASES))
