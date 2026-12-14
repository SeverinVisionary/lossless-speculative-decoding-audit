"""W7 (S8) small real-model checks for rows 22b (PEARL) and 23 (SpecTr-GBV), statistic of Amendment A5 in PLAN.md.

Third-party sources (no licence files) are fetched at the pinned commit with curl and sha256-asserted here; they are
never copied into the repo.
  PEARL     smart-lty/ParallelSpeculativeDecoding @ fe7ddefc566d593d45ebe721341004565aeda195
            src/engine.py  f74f715a6de1a99a1d0c2fd094284aa61f35ea572150132e4c52bdb12c497435  exec L163-252
                           (`parallel_speculative_decoding`, as in pearl/pearl_check.py)
            src/kvcache.py 74e3e233a014dff55b03c58a591c3d3f07af7414c30ef553e600bdfe13f20ba1  exec L5-76 (`KVCacheModel`)
            src/util.py    603665fbb3fde169df4617051b926a4ed8c91d0c8fb3e20a654894ed2b8931c3  exec L69-127
                           (`top_k_top_p_filter`, `norm_logits`, `sample`, `max_fn`)
  SpecTr-GBV junemily/SpecTr-GBV @ 89021709f8ee00f0f94b8074fe6b188d9bdeb818 (as in spectr_gbv/gbv_check.py)
            src/engine.py  3aaa7e3afedc33f9d3fc4f408c38113fb8f3c7264bb7431d633b74828ca979c0  exec L68-253
            src/kvcache.py 90039fcec4607a806ded2cac4981d271fd800641f34f1f42bb9fcb2b5c4513e0  exec L6-79
            src/util.py    6c30ee3073dc1a8c307f597076625b04c22a0638f5e24f99d39cd128c66101dc  exec L74-113

Methods (temp 1.0, top_k 0, no top-p: PEARL top_p = 0.0 and GBV top_p = 1.0 both mean "off" in their own util.py):
  pearl    PEARL loop verbatim, gamma = 4 (the repo's default). args.max_tokens = 16 + gamma, because the loop can end
           with up to gamma - 1 unverified draft tokens (Amendment A2); only the first 16 are measured.
  gbv_k2   SpecTr-GBV K = 2, gamma = 6 (the repo's default depth).
  gbv_k1   GBV (K = 1 path), gamma = 3.
  control  standard speculative sampling (Leviathan et al.), ours, gamma = 4, on SpecTr-GBV's verbatim KVCacheModel.
Mocks and shims (ours), the complete list:
  M1 `LogitsF64`: wraps each HF model and returns logits cast to float64 (plus past_key_values). Reason: with fp32
     logits PEARL's `prob = model._prob_history[...].to(torch.float32)` (L187) would be a no-op alias and L188-189
     would write token ids into the draft's live probability history; the shipped bf16 run gets a copy. float64
     restores copy semantics; it only raises precision. Applied to every method so all share numerics.
  M2 PEARL `accelerator` (two-process plumbing): is_main_process = True, wait_for_everyone no-op, gather(prob)
     returns [draft row; target row]. The target row is what process 2 computes at L192-193: PEARL's verbatim
     KVCacheModel on the real target model, `generate(input_ids, 1)`, then `_prob_history[:, P-gamma-1:P, :V]
     .to(float32)`. Process 2's own `model.rollback` (L250, run on its model) is reproduced by cropping the target
     cache (verbatim `rollback`) to the longest common prefix of its cached ids and the new input; this equals L250's
     argument in every branch (the rejected draft token has zero residual mass, so the new token differs from it).
     The global torch RNG state is saved and restored around the target call (process 2 has its own RNG).
     `smoke` asserts the target row equals a cache-free full forward.
  M3 PEARL hook: the draft KVCacheModel is a subclass whose `generate` records input_ids for M2, then calls the
     verbatim method.
  M4 PEARL `self.seed`: one per trajectory, ((20261117 + shard) * 10**5 + i) * 10**4, so seed + prefix_len never
     collides across trajectories (the code reseeds torch with seed + prefix_len before every acceptance test).
     The global torch RNG is seeded once per shard with 20261117 + shard (seed_everything in both repos).
Models: draft HuggingFaceTB/SmolLM2-135M, target HuggingFaceTB/SmolLM2-360M (shared tokenizer), fp32, CPU; fallback
  Qwen/Qwen2.5-0.5B -> Qwen/Qwen2.5-1.5B only if the first pair fails to load. Resolved revisions go in the JSON.
Statistic (Amendment A5): after each trajectory, one target forward over prompt + 16 generated tokens gives the exact
  p_t (softmax in float64 over the code's vocabulary slice). Vocabulary ordered by descending p_t (ties by token id);
  u_t = F_t(x_t^-) + U p_t(x_t), U ~ Uniform(0,1) from a numpy RNG separate from torch. Cells: 10 u-bins x position
  groups {1, 2, 3-4, 5-8, 9-16}; z per cell vs Binomial(n_group, 1/10); statistic max|z| over the 50 cells.
  Reported, not gated: generated tokens per verification round, the method's native accepted count, and the
  per-prompt first-token law on 8 cells (target top-7 + other).

usage: python3.12 real_check.py smoke | probe T | run METHOD SECONDS SHARD | merge
"""
import glob, hashlib, json, math, os, subprocess, sys, textwrap, time, types
import numpy as np
import torch
import torch.nn.functional as Fnn

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("W7_RESULTS", os.path.join(HERE, "results"))
T_GEN, BASE_SEED = 16, 20261117
GROUPS = [0, 1, 2, 2, 3, 3, 3, 3] + [4] * 8           # position t = 1..16 -> group {1, 2, 3-4, 5-8, 9-16}
GROUP_NAMES = ["1", "2", "3-4", "5-8", "9-16"]
METHODS = {"pearl": dict(gamma=4), "gbv_k2": dict(K=2, gamma=6), "gbv_k1": dict(K=1, gamma=3),
           "control": dict(gamma=4)}
PAIRS = [("HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-360M"), ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B")]
PROMPTS = [
    "The old lighthouse keeper looked out at the storm and",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Photosynthesis is the process by which green plants",
    "Here is a simple recipe for tomato soup. First,",
    "The capital of Australia is not Sydney, it is",
    "Dear hiring manager, I am writing to apply for the",
    "In 1969, the Apollo 11 mission landed on the Moon, and",
    "Q: What is 17 times 23?\nA: Let's compute step by step.",
    "The stock market fell sharply on Monday after investors",
    "My favourite thing about autumn in the mountains is",
    "SELECT name, email FROM users WHERE created_at >",
    "Once upon a time, in a small village by the sea, there lived",
    "The three laws of thermodynamics can be summarised as follows:",
    "To install the package, open a terminal and run",
    "She opened the letter slowly, afraid of what it might say.",
    "A prime number is a natural number greater than one that",
]

# ---------------------------------------------------------------- pinned third-party code
PEARL = ("smart-lty/ParallelSpeculativeDecoding", "fe7ddefc566d593d45ebe721341004565aeda195",
         {"src/engine.py": "f74f715a6de1a99a1d0c2fd094284aa61f35ea572150132e4c52bdb12c497435",
          "src/kvcache.py": "74e3e233a014dff55b03c58a591c3d3f07af7414c30ef553e600bdfe13f20ba1",
          "src/util.py": "603665fbb3fde169df4617051b926a4ed8c91d0c8fb3e20a654894ed2b8931c3"})
GBV = ("junemily/SpecTr-GBV", "89021709f8ee00f0f94b8074fe6b188d9bdeb818",
       {"src/engine.py": "3aaa7e3afedc33f9d3fc4f408c38113fb8f3c7264bb7431d633b74828ca979c0",
        "src/kvcache.py": "90039fcec4607a806ded2cac4981d271fd800641f34f1f42bb9fcb2b5c4513e0",
        "src/util.py": "6c30ee3073dc1a8c307f597076625b04c22a0638f5e24f99d39cd128c66101dc"})
def fetch(src, path):
    repo, commit, pin = src
    raw = subprocess.run(["curl", "-fsSL", "--max-time", "60", f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"],
                         check=True, capture_output=True).stdout
    assert hashlib.sha256(raw).hexdigest() == pin[path], f"pinned hash mismatch: {repo} {path}"
    return raw.decode().split("\n")

def load_pearl():
    eng, kvc, utl = (fetch(PEARL, f"src/{f}.py") for f in ("engine", "kvcache", "util"))
    ns = {"torch": torch, "F": Fnn}
    exec(compile("\n".join(utl[68:127]) + "\n", "pearl_util_L69-127", "exec"), ns)
    exec(compile("\n".join(kvc[4:76]) + "\n", "pearl_kvcache_L5-76", "exec"), ns)
    base = ns["KVCacheModel"]
    class DraftKV(base):                                   # M3
        def generate(self, input, gamma):
            HOOK["input_ids"] = input
            return base.generate(self, input, gamma)
    ns["KVCacheModel"] = DraftKV; ns["BaseKV"] = base
    body = textwrap.dedent("\n".join(eng[162:252]))
    exec(compile("class Engine:\n" + textwrap.indent(body, "    ") + "\n", "pearl_engine_L163-252", "exec"), ns)
    return ns
HOOK = {}

def load_gbv():
    eng, kvc, utl = (fetch(GBV, f"src/{f}.py") for f in ("engine", "kvcache", "util"))
    ns = {"torch": torch, "F": Fnn, "time": time}
    exec(compile("\n".join(utl[73:113]) + "\n", "gbv_util_L74-113", "exec"), ns)
    exec(compile("\n".join(kvc[5:79]) + "\n", "gbv_kvcache_L6-79", "exec"), ns)
    body = textwrap.dedent("\n".join(eng[67:253]))
    exec(compile("class Engine:\n" + textwrap.indent(body, "    ") + "\n", "gbv_engine_L68-253", "exec"), ns)
    return ns

# ---------------------------------------------------------------- models
class LogitsF64:                                           # M1
    device = torch.device("cpu")
    def __init__(self, m): self.m = m
    def __call__(self, *a, **kw):
        out = self.m(*a, **kw)
        return types.SimpleNamespace(logits=out.logits.double(), past_key_values=out.past_key_values)

def tiny_models():
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = dict(num_hidden_layers=2, hidden_size=32, intermediate_size=64, num_attention_heads=4,
               num_key_value_heads=4, vocab_size=64, max_position_embeddings=128)
    torch.manual_seed(1); dm = LlamaForCausalLM(LlamaConfig(**cfg)).eval()
    torch.manual_seed(2); tm = LlamaForCausalLM(LlamaConfig(**cfg)).eval()
    with torch.no_grad():                                  # sharpen the random laws so rejections are common
        dm.lm_head.weight.mul_(20); tm.lm_head.weight.mul_(20)
    g = torch.Generator().manual_seed(3)
    prompts = [torch.randint(0, 64, (1, 8 + k % 5), generator=g) for k in range(16)]
    return dict(draft=dm, target=tm, V=64, prompts=prompts, pair=["tiny-llama-random-1", "tiny-llama-random-2"],
                revisions=[None, None])

def real_models():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    for d, t in PAIRS:
        try:
            tok, tok_t = AutoTokenizer.from_pretrained(d), AutoTokenizer.from_pretrained(t)
            assert tok.get_vocab() == tok_t.get_vocab(), "tokenizers differ"
            dm = AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.float32).eval()
            tm = AutoModelForCausalLM.from_pretrained(t, torch_dtype=torch.float32).eval()
            V = tm.get_output_embeddings().weight.shape[0]
            assert dm.get_output_embeddings().weight.shape[0] == V, "output vocab differs"
            prompts = [tok(p, return_tensors="pt").input_ids for p in PROMPTS]
            assert min(p.shape[1] for p in prompts) >= METHODS["pearl"]["gamma"] + 2, "prompt too short for PEARL"
            print(f"models {d} -> {t}  V={V}  prompt lengths {[p.shape[1] for p in prompts]}", flush=True)
            return dict(draft=dm, target=tm, V=V, prompts=prompts, pair=[d, t],
                        revisions=[getattr(dm.config, "_commit_hash", None), getattr(tm.config, "_commit_hash", None)])
        except Exception as ex:                            # fallback only if this pair cannot load
            print(f"pair {d} -> {t} failed to load: {ex!r}", flush=True)
    raise SystemExit("no model pair loaded")

# ---------------------------------------------------------------- one trajectory per method
class PearlAcc:                                            # M2
    is_main_process = True
    def __init__(self, ns, target, V, gamma, check):
        self.tkv = ns["BaseKV"](target, 1.0, 0, 0.0); self.tkv.vocab_size = V
        self.raw, self.V, self.gamma, self.check, self.ids, self.rounds, self.crops = target.m, V, gamma, check, None, 0, 0
    def wait_for_everyone(self): pass
    def gather(self, prob):
        inp = HOOK["input_ids"]; P = inp.shape[1]; g = self.gamma
        if self.ids is not None:                           # process 2's rollback, reproduced (see M2)
            clen = self.tkv._past_key_values.get_seq_length(); k = min(clen, P)
            neq = (self.ids[0, :k] != inp[0, :k]).nonzero()
            lcp = int(neq[0, 0]) if len(neq) else k
            assert lcp < P
            if lcp < clen: self.tkv.rollback(lcp); self.crops += 1
        st = torch.get_rng_state()
        self.tkv.generate(inp, 1)
        torch.set_rng_state(st)
        row = self.tkv._prob_history[:, P - g - 1:P, :self.V].to(torch.float32)   # = L193
        if self.check:
            full = torch.softmax(self.raw(inp).logits.double()[:, P - g - 1:P, :self.V], -1).float()
            assert torch.allclose(row, full, atol=1e-5), float((row - full).abs().max())
        self.ids = inp.clone(); self.rounds += 1
        return torch.cat((prob, row), dim=0)

def traj_pearl(ctx, prompt, seed, check=False):
    ns, g = ctx["pearl_ns"], METHODS["pearl"]["gamma"]
    e = ns["Engine"]()
    e.draft_model, e.target_model, e.vocab_size, e.seed = ctx["dw"], ctx["tw"], ctx["V"], seed
    e.args = types.SimpleNamespace(temp=1.0, top_k=0, top_p=0.0, gamma=g, max_tokens=T_GEN + g)
    e.draft_forward_times = e.target_forward_times = 0; e.num_acc_tokens = []
    e.accelerator = acc = PearlAcc(ns, ctx["tw"], ctx["V"], g, check)
    out = e.parallel_speculative_decoding(prompt)
    P0 = prompt.shape[1]; assert out.shape[1] >= P0 + T_GEN + 1
    return out[0, P0:P0 + T_GEN], dict(rounds=acc.rounds, gen=out.shape[1] - P0,
                                       native_sum=sum(e.num_acc_tokens), native_n=len(e.num_acc_tokens),
                                       crops=acc.crops)

def traj_gbv(ctx, prompt, K, gamma):
    e = ctx["gbv_ns"]["Engine"]()
    e.draft_model, e.target_model, e.vocab_size = ctx["dw"], ctx["tw"], ctx["V"]
    e.args = types.SimpleNamespace(temp=1.0, top_k=0, top_p=1.0, gamma=gamma, max_tokens=T_GEN)
    out, m = e.speculative_decoding(prompt, K)
    P0 = prompt.shape[1]; assert out.shape[1] == P0 + T_GEN
    return out[0, P0:], dict(rounds=m["target_steps"], gen=m["generated_tokens"],
                             native_sum=m["accepted_tokens"], native_n=m["target_steps"])

def traj_control(ctx, prompt, gamma):                      # ours: Leviathan et al., persistent caches
    KV, smp, V = ctx["gbv_ns"]["KVCacheModel"], ctx["gbv_ns"]["sample"], ctx["V"]
    dc, tc = KV(ctx["dw"], V, 1.0, 0, 1.0), KV(ctx["tw"], V, 1.0, 0, 1.0)
    prefix, P0, rounds, acc = prompt.clone(), prompt.shape[1], 0, 0
    while prefix.shape[1] < P0 + T_GEN:
        L = prefix.shape[1]
        x = dc.generate(prefix, gamma); tc.generate(x, 1); rounds += 1
        n = gamma
        for i in range(gamma):
            tok = x[0, L + i]; q, p = dc.prob_history[0, L + i - 1], tc.prob_history[0, L + i - 1]
            if torch.rand(1).item() >= min(1.0, float(p[tok] / q[tok])): n = i; break
        acc += n
        if n < gamma:
            r = (p - q).clamp_min(0)
            prefix = torch.cat((x[:, :L + n], smp((r / r.sum())[None])), 1)
            dc.rollback(L + n); tc.rollback(L + n)
        else:
            prefix = torch.cat((x, smp(tc.prob_history[0, L + gamma - 1][None])), 1)
    return prefix[0, P0:P0 + T_GEN], dict(rounds=rounds, gen=prefix.shape[1] - P0, native_sum=acc, native_n=rounds)

def one(ctx, method, prompt, i, shard, check=False):
    c = METHODS[method]
    if method == "pearl":
        seed = ((BASE_SEED + shard) * 10**5 + i) * 10**4; assert i < 10**5     # M4
        return traj_pearl(ctx, prompt, seed, check)
    if method == "control": return traj_control(ctx, prompt, c["gamma"])
    return traj_gbv(ctx, prompt, c["K"], c["gamma"])

# ---------------------------------------------------------------- statistic
@torch.no_grad()
def pit(target, V, prompt, gen, rng):
    P0 = prompt.shape[1]
    full = torch.cat((prompt, gen[None].long()), 1)
    p = torch.softmax(target(full).logits[0, P0 - 1:P0 - 1 + T_GEN, :V].double(), -1)    # p_t, t = 1..16
    x = gen.long(); px = p[torch.arange(T_GEN), x]
    idx = torch.arange(V)[None]
    above = (p > px[:, None]) | ((p == px[:, None]) & (idx < x[:, None]))
    u = (p * above).sum(1).numpy() + rng.random(T_GEN) * px.numpy()
    assert np.all((u >= 0) & (u <= 1 + 1e-9))
    return np.minimum((u * 10).astype(int), 9)

@torch.no_grad()
def first_token_law(target, V, prompts):
    out = []
    for pr in prompts:
        p = torch.softmax(target(pr).logits[0, -1, :V].double(), -1)
        top = torch.argsort(p, descending=True)[:7]
        out.append(dict(ids=top.tolist(), probs=p[top].tolist() + [1 - float(p[top].sum())]))
    return out

def zcells(counts):
    c = np.asarray(counts, float); n = c.sum(1, keepdims=True)
    return (c - n / 10) / np.sqrt(np.maximum(n * 0.09, 1e-12))

# ---------------------------------------------------------------- modes
def setup(smoke):
    ctx = tiny_models() if smoke else real_models()
    ctx["dw"], ctx["tw"] = LogitsF64(ctx["draft"]), LogitsF64(ctx["target"])
    ctx["pearl_ns"], ctx["gbv_ns"] = load_pearl(), load_gbv()
    return ctx

def run(method, seconds, shard, ctx=None):
    ctx = ctx or setup(False)
    torch.manual_seed(BASE_SEED + shard); rng = np.random.default_rng([BASE_SEED + shard, 7])
    os.makedirs(RES, exist_ok=True); path = os.path.join(RES, f"{method}_s{shard}.json")
    rec = dict(method=method, shard=shard, seed=BASE_SEED + shard, config=METHODS[method], pair=ctx["pair"],
               revisions=ctx["revisions"], V=ctx["V"], pins={"pearl": PEARL[1], "gbv": GBV[1]},
               versions=dict(torch=torch.__version__, transformers=__import__("transformers").__version__),
               threads=torch.get_num_threads(), first_target=first_token_law(ctx["target"], ctx["V"], ctx["prompts"]),
               n_traj=0, counts=[[0] * 10 for _ in range(5)], first_counts=[[0] * 8 for _ in range(16)],
               rounds=0, gen=0, native_sum=0, native_n=0, elapsed=0.0, complete=False)
    def save():
        tmp = path + ".tmp"
        with open(tmp, "w") as f: json.dump(rec, f)
        os.replace(tmp, path)
    t0 = last = time.time(); i = 0
    while time.time() - t0 < seconds:
        k = i % 16; prompt = ctx["prompts"][k]
        gen, st = one(ctx, method, prompt, i, shard)
        for t, b in enumerate(pit(ctx["target"], ctx["V"], prompt, gen, rng)): rec["counts"][GROUPS[t]][int(b)] += 1
        ids = rec["first_target"][k]["ids"]; x0 = int(gen[0])
        rec["first_counts"][k][ids.index(x0) if x0 in ids else 7] += 1
        for key in ("rounds", "gen", "native_sum", "native_n"): rec[key] += int(st[key])
        i += 1; rec["n_traj"] = i
        if time.time() - last > 120: rec["elapsed"] = time.time() - t0; save(); last = time.time()
    rec["elapsed"] = time.time() - t0; rec["complete"] = True; save()
    print(f"{method} shard {shard}: {i} trajectories in {rec['elapsed']:.0f} s -> {path}", flush=True)

def merge():
    files = sorted(glob.glob(os.path.join(RES, "*_s*.json")))
    by = {}
    for f in files: by.setdefault(json.load(open(f))["method"], []).append(json.load(open(f)))
    res = {}
    for m in [k for k in METHODS if k in by]:
        rs = by[m]
        assert len({json.dumps([r["pair"], r["revisions"], r["pins"], r["config"]]) for r in rs}) == 1, f"{m}: mixed setups"
        c = np.sum([r["counts"] for r in rs], 0); z = zcells(c); n = int(sum(r["n_traj"] for r in rs))
        res[m] = float(np.abs(z).max())
        print(f"\n== {m} {rs[0]['config']} pair {rs[0]['pair']}  shards {[r['shard'] for r in rs]}"
              f" complete {[r['complete'] for r in rs]}  trajectories {n}")
        print(f"   max|z| over 50 cells = {res[m]:.2f}")
        print("   group  n       " + " ".join(f"b{b:<5d}" for b in range(10)) + "  max|z|")
        for g in range(5):
            print(f"   {GROUP_NAMES[g]:<6} {int(c[g].sum()):<7d} " + " ".join(f"{int(v):<6d}" for v in c[g])
                  + f"  {np.abs(z[g]).max():.2f}")
        R = sum(r["rounds"] for r in rs)
        native = {"pearl": "accepted run length per rejection (num_acc_tokens)", "control": "accepted draft tokens/round",
                  "gbv_k2": "accepted_tokens/target_steps", "gbv_k1": "accepted_tokens/target_steps"}[m]
        print(f"   generated tokens per verification round {sum(r['gen'] for r in rs) / max(R, 1):.3f};"
              f" {native} {sum(r['native_sum'] for r in rs) / max(sum(r['native_n'] for r in rs), 1):.3f}")
        fc = np.sum([r["first_counts"] for r in rs], 0); ft = rs[0]["first_target"]; tvs = []; zmax = 0.0
        for k in range(16):
            N = fc[k].sum(); pr = np.array(ft[k]["probs"])
            if N == 0: continue
            tvs.append(0.5 * np.abs(fc[k] / N - pr).sum())
            zmax = max(zmax, float(np.max(np.abs(fc[k] - N * pr) / np.sqrt(np.maximum(N * pr * (1 - pr), 1e-12)))))
        print(f"   per-prompt first-token TV (8 cells, N/prompt ~{n // 16}) {np.round(tvs, 4).tolist()}  max|z| {zmax:.2f}")
    if "control" in res:
        for m in res:
            if m != "control":
                lab = "bias visible on a real small model" if res[m] >= 5 and res["control"] <= 3.5 else "not resolvable at this N"
                print(f"A5 label {m}: {lab} (method {res[m]:.2f}, control {res['control']:.2f})")

def smoke():
    torch.set_num_threads(1)
    ctx = setup(True); print("pins ok", PEARL[1][:10], GBV[1][:10], flush=True)
    rng = np.random.default_rng(0)
    for m in METHODS:
        t0 = time.time(); tot = dict(rounds=0, gen=0, native_n=0, crops=0)
        for i in range(12):
            pr = ctx["prompts"][i % 16]
            gen, st = one(ctx, m, pr, i, 0, check=True)
            assert gen.shape == (T_GEN,)
            pit(ctx["target"], ctx["V"], pr, gen, rng)    # exercised, not printed
            for k in tot: tot[k] += st.get(k, 0)
        print(f"smoke {m:8s} {METHODS[m]}: 12 trajectories {time.time() - t0:.2f} s, rounds {tot['rounds']},"
              f" generated {tot['gen']}, native_n {tot['native_n']}"
              + (f", target-cache crops (process-2 rollbacks) {tot['crops']}" if m == "pearl" else ""), flush=True)
    print("smoke ok (code path and timing only; no statistic printed)")

def probe(T):
    ctx = setup(False); torch.manual_seed(BASE_SEED)
    for m in METHODS:
        t0, i = time.time(), 0
        while time.time() - t0 < T:
            pr = ctx["prompts"][i % 16]; gen, _ = one(ctx, m, pr, i, 99)
            with torch.no_grad(): ctx["target"](torch.cat((pr, gen[None].long()), 1))   # include the PIT forward
            i += 1
        dt = time.time() - t0
        print(f"probe {m:8s}: {i} trajectories in {dt:.0f} s = {i / dt:.3f}/s  (threads {torch.get_num_threads()})", flush=True)

if __name__ == "__main__":
    th = int(os.environ.get("W7_THREADS", "0"))
    if th: torch.set_num_threads(th)
    mode = sys.argv[1]
    if mode == "smoke": smoke()
    elif mode == "probe": probe(float(sys.argv[2]))
    elif mode == "run": run(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]))
    elif mode == "merge": merge()
    else: raise SystemExit(__doc__)
