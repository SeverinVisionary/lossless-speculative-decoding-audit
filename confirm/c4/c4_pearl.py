"""C4 (row 22b, PEARL): reused acceptance uniform at the pre-verify -> post-verify boundary, on the authors' engine run
across two real processes (AI-prepared). Preregistered in ../../CONFIRM_PLAN.md (C4); Common rules bind.

Pin: smart-lty/ParallelSpeculativeDecoding @ fe7ddefc566d593d45ebe721341004565aeda195 (no licence file: fetched at
the pin by the wrapper and sha256-checked here, never copied into the repo). The package src/ is imported whole:
src/engine.py (Decoding, parallel_speculative_decoding L163-252, speculative_decoding L116-160), src/kvcache.py
(KVCacheModel, real cache and rollback), src/util.py (seed_everything, norm_logits, sample, max_fn), and the real
accelerate Accelerator. PEARL runs as two OS processes (rank 0 draft, rank 1 target) under
`ACCELERATE_USE_CPU=true accelerate launch --multi_gpu --num_processes 2` (torchrun, gloo, DistributedType.MULTI_CPU);
the gather at L200 is the real collective. Why not `accelerate launch --cpu --num_processes 2`: with --cpu, accelerate
(launch.py launch_command) always takes simple_launcher, which starts one process (or needs mpirun), and
Accelerator() then fails with "Default process group has not been initialized".

Shims (ours), the complete list; the authors' files are not edited:
  S1 model loading: Decoding.load_model (engine.py L42-47) hard-codes device_map="cuda:0" / "balanced_low_0" and
     bfloat16, so it is not called. Rank 0 loads only the draft, rank 1 only the target (as L44-47 do), fp32 CPU,
     each wrapped by LogitsF64 (W7 M1): logits returned as float64, so L187 `.to(torch.float32)` copies and L188-189
     do not write token ids into the draft's live _prob_history (the shipped bf16 run also gets a copy).
  S2 device: engine.py L194 `prob = prob.to("cuda:1")` (rank 1, inside the decoding loop) needs a CUDA device. A
     wrapper on torch.Tensor.to maps exactly the literal "cuda:1" to "cpu"; every other call passes through.
  S3 logging: torch.manual_seed and torch.rand are wrapped (values unchanged). Each manual_seed records its seed; each
     torch.rand called from parallel_speculative_decoding or speculative_decoding records the value U, the last
     seed set since the previous test (None if none), and, read from the caller's frame locals with the same tensor
     expressions the code compares against, the tested position, token, p (target), q (draft) and the decision
     acc = not (U > p/q). After each trajectory every accepted test is checked against the emitted token.
  S4 self.seed: one per trajectory, (20261124 * 10**6 + i) * 10**4, so seed + prefix_len never collides across
     trajectories (W7 M4). seed_everything(args.seed) runs once per process group, as Decoding.__init__ does.
  S5 Decoding is abstract: a subclass with empty load_data / preprocess / postprocess / eval. The benchmark scripts
     (benchmark/eval_*.py, which call load_model and torch.cuda.synchronize at L87/L90) are not used.
Arms: pearl = parallel_speculative_decoding, gamma 4, two processes; control = the authors' speculative_decoding
  (standard SD, fresh unseeded uniforms; engine.py L25 requires one process for eval_mode "sd"), gamma 4, same
  models, prompts, wrappers and statistic. temp 1.0, top_k 0, top_p 0.0 (off), max_tokens 16 + gamma (W7 settings).
Models: HuggingFaceTB/SmolLM2-135M -> HuggingFaceTB/SmolLM2-360M; W7's 16 prompts; trajectory i uses prompt i % 16.
Statistic (prespecified, CONFIRM_PLAN C4): pairs (t, t+1) of consecutive acceptance tests in one trajectory where
  test t accepted its token with p_t < q_t (r_t = p_t/q_t < 1) and test t+1 decides position pos_t + 1; for pearl,
  additionally mode(t) = pre and mode(t+1) = post (the boundary). Given acceptance, U_t is uniform on [0, r_t]
  under an exact rule, so the grid uses V_t = U_t / r_t (the literal U_t is not uniform even for the control).
  PRIMARY (amendment C4-a): conditional O-E z of acc_{t+1} against min(1, r_{t+1}); the 5 x 5 (V_t, U_{t+1}) grid
  max |z| is reported only (it is large by construction when U_{t+1} = U_t).
  Also: reused-uniform count (seed_{t+1} == seed_t, and U_{t+1} == U_t); conditional O-E z of acc_{t+1} against
  min(1, r_{t+1}); the directed below-diagonal z (cells with U-bin < V-bin, expected 10/25) as secondary.
  Labels: CONFIRMED if pearl primary >= 4 and control primary <= 3; NOT CONFIRMED if pearl < 4 and control <= 3;
  VOID if control > 3.
usage: c4_pearl.py run ARM PKG_DIR START N OUT.jsonl [threads]     (pearl: under accelerate launch; control: plain)
       c4_pearl.py smoke-tiny ARM PKG_DIR N OUT.jsonl               (random 2-layer models, plumbing only)
       c4_pearl.py analyze OUT1.jsonl[.gz] [...]
"""
import gzip, hashlib, json, math, os, sys, time, types

COMMIT = "fe7ddefc566d593d45ebe721341004565aeda195"
PIN = {"src/engine.py": "f74f715a6de1a99a1d0c2fd094284aa61f35ea572150132e4c52bdb12c497435",
       "src/kvcache.py": "74e3e233a014dff55b03c58a591c3d3f07af7414c30ef553e600bdfe13f20ba1",
       "src/kvcache4RC.py": "9d14d0db249f5fe9c5f3b255bf255e62fe310525e49494be8747c814691b150b",
       "src/util.py": "603665fbb3fde169df4617051b926a4ed8c91d0c8fb3e20a654894ed2b8931c3",
       "src/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"}
GAMMA, T_GEN, BASE = 4, 16, 20261124
PAIR = ("HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-360M")
PROMPTS = [                                                # = w7/real_check.py PROMPTS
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


# ---------------------------------------------------------------- analysis (no torch needed)
def read(paths):
    for p in paths:
        for l in (gzip.open(p, "rt") if p.endswith(".gz") else open(p)):
            yield json.loads(l)


def pairs_of(rec):
    T = rec["tests"]
    for a, b in zip(T, T[1:]):
        if not a["acc"] or not (a["p"] < a["q"]) or b["pos"] != a["pos"] + 1:
            continue
        if rec["arm"] == "pearl" and not (a["mode"] == "pre" and b["mode"] == "post"):
            continue
        yield a, b


def analyze(paths):
    out = {}
    for rec in read(paths):
        d = out.setdefault(rec["arm"], dict(traj=0, tests=0, pairs=0, same_seed=0, same_u=0, grid=[[0] * 5 for _ in range(5)],
                                            o=0.0, e=0.0, v=0.0, check_fail=0, all_pairs_same_seed=0))
        d["traj"] += 1; d["tests"] += len(rec["tests"]); d["check_fail"] += rec["check_fail"]
        T = rec["tests"]
        d["all_pairs_same_seed"] += sum(1 for a, b in zip(T, T[1:]) if a["seed"] is not None and a["seed"] == b["seed"])
        for a, b in pairs_of(rec):
            r = a["p"] / a["q"]; V = min(a["u"] / r, 1 - 1e-12); W = b["u"]
            d["pairs"] += 1; d["grid"][min(4, int(V * 5))][min(4, int(W * 5))] += 1
            d["same_seed"] += int(a["seed"] is not None and a["seed"] == b["seed"]); d["same_u"] += int(a["u"] == b["u"])
            e = min(1.0, b["p"] / b["q"]); d["o"] += int(b["acc"]); d["e"] += e; d["v"] += e * (1 - e)
    res = {}
    for arm, d in out.items():
        n = d["pairs"]; ex = n / 25; sd = math.sqrt(max(n * (1 / 25) * (24 / 25), 1e-12))
        z = [[(c - ex) / sd for c in row] for row in d["grid"]]
        mz = max(abs(x) for row in z for x in row) if n else float("nan")
        below = sum(d["grid"][i][j] for i in range(5) for j in range(5) if j < i)
        zb = (below - n * 0.4) / math.sqrt(max(n * 0.4 * 0.6, 1e-12))
        zoe = (d["o"] - d["e"]) / math.sqrt(max(d["v"], 1e-12))
        res[arm] = dict(trajectories=d["traj"], tests=d["tests"], pairs=n, reused_seed=d["same_seed"],
                        identical_u=d["same_u"], reused_seed_any_consecutive=d["all_pairs_same_seed"],
                        primary_max_abs_cell_z=mz, cell_z=z, counts=d["grid"], below_diag_z=zb,
                        cond_acc_observed=d["o"] / max(n, 1), cond_acc_exact=d["e"] / max(n, 1), cond_oe_z=zoe,
                        emitted_token_check_failures=d["check_fail"])
        print(f"{arm:8s} traj {d['traj']} pairs {n} reused-seed {d['same_seed']} identical-U {d['same_u']} | "
              f"PRIMARY max|cell z| {mz:.2f} | below-diag z {zb:+.2f} | acc(t+1) {d['o'] / max(n, 1):.4f} vs exact "
              f"{d['e'] / max(n, 1):.4f}, O-E z {zoe:+.2f} | check failures {d['check_fail']}", flush=True)
    if "pearl" in res and "control" in res:
        # Amendment C4-a: primary = conditional O-E z of acc(t+1) vs min(1, r_{t+1}) (the output-law effect of the
        # reuse); the 5x5 grid is large by construction once U_{t+1} = U_t and is reported only.
        c, p = abs(res["control"]["cond_oe_z"]), abs(res["pearl"]["cond_oe_z"])
        lab = "VOID" if not c <= 3 else ("CONFIRMED" if p >= 4 else "NOT CONFIRMED")
        print(f"LABEL {lab} (primary |O-E z|: pearl {p:.2f}, control {c:.2f}; grid max|z| reported only: pearl "
              f"{res['pearl']['primary_max_abs_cell_z']:.2f}, control {res['control']['primary_max_abs_cell_z']:.2f})")
        res["label"] = lab
    return res


if __name__ == "__main__" and sys.argv[1] == "analyze":
    json.dump(analyze(sys.argv[2:]), open(sys.argv[2].removesuffix(".gz") + ".analysis.json", "w"), indent=1)
    sys.exit(0)

# ---------------------------------------------------------------- engine, shims
import torch
MODE, ARM, PKG = sys.argv[1], sys.argv[2], sys.argv[3]
assert MODE in ("run", "smoke-tiny") and ARM in ("pearl", "control")
for f, h in PIN.items():
    assert hashlib.sha256(open(os.path.join(PKG, f), "rb").read()).hexdigest() == h, f"pinned hash mismatch: {f}"
sys.path.insert(0, PKG)
import src.engine as eng                                   # the authors' package, imported whole
from src.util import seed_everything
ENG_FILE = eng.__file__

_to = torch.Tensor.to                                      # S2
def _to_shim(self, *a, **k):
    if a and isinstance(a[0], str) and a[0] == "cuda:1":
        a = ("cpu",) + a[1:]
    return _to(self, *a, **k)
torch.Tensor.to = _to_shim

LOG = {"seed": None, "tests": []}                          # S3
_ms, _rand = torch.manual_seed, torch.rand
def _ms_shim(seed):
    LOG["seed"] = int(seed)
    return _ms(seed)
def _rand_shim(*a, **k):
    r = _rand(*a, **k)
    fr = sys._getframe(1)
    if fr.f_code.co_filename == ENG_FILE and fr.f_code.co_name in ("parallel_speculative_decoding", "speculative_decoding"):
        L = fr.f_locals; u = float(r)
        if fr.f_code.co_name == "speculative_decoding":     # L139-141; j is bound after the rand call, so recompute it
            P, i, x = L["prefix_len"], L["i"], L["x"]; j = x[:, P + i]
            p = L["target_model_cache"]._prob_history.to(L["draft_device"])[:, P + i - 1, j]
            q = L["approx_model_cache"]._prob_history[:, P + i - 1, j]
            mode, pos, tok = "sd", P + i, int(j)
        elif L["cur_mode"]:                                 # L204-209
            P, tok = L["prefix_len"], L["first_token"]
            p, q = L["target_prob"][:, -1, tok], L["draft_prob"][:, -1, tok]
            mode, pos, tok = "pre", P, int(tok)
        else:                                               # L228-233
            P, i, tok = L["prefix_len"], L["i"], L["token"]
            p, q = L["target_prob"][:, i, tok], L["draft_prob"][:, i, tok]
            mode, pos, tok = "post", P - GAMMA + 1 + i, int(tok)
        acc = not bool(r > p / q)
        LOG["tests"].append(dict(mode=mode, pos=int(pos), seed=LOG["seed"], u=u, tok=tok, p=float(p), q=float(q), acc=acc))
        LOG["seed"] = None
    return r
torch.manual_seed, torch.rand = _ms_shim, _rand_shim


class LogitsF64:                                           # S1 (= W7 M1)
    device = torch.device("cpu")
    def __init__(self, m): self.m = m
    def __call__(self, *a, **kw):
        out = self.m(*a, **kw)
        return types.SimpleNamespace(logits=out.logits.double(), past_key_values=out.past_key_values)


class Harness(eng.Decoding):                               # S5
    def load_data(self): pass
    def preprocess(self, input_text): pass
    def postprocess(self, input_text, output_text): pass
    def eval(self): pass


def load(arm, rank, tiny):
    if tiny:
        from transformers import LlamaConfig, LlamaForCausalLM
        cfg = dict(num_hidden_layers=2, hidden_size=32, intermediate_size=64, num_attention_heads=4,
                   num_key_value_heads=4, vocab_size=64, max_position_embeddings=128)
        mk = lambda s: (torch.random.manual_seed(s), LlamaForCausalLM(LlamaConfig(**cfg)).eval())[1]
        dm, tm = mk(1), mk(2)
        with torch.no_grad():
            dm.lm_head.weight.mul_(20); tm.lm_head.weight.mul_(20)
        g = torch.Generator().manual_seed(3)
        return dm, tm, 64, [torch.randint(0, 64, (1, 8 + k % 5), generator=g) for k in range(16)], [None, None]
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(PAIR[0])
    need_d = arm == "control" or rank == 0; need_t = arm == "control" or rank == 1
    dm = AutoModelForCausalLM.from_pretrained(PAIR[0], torch_dtype=torch.float32).eval() if need_d else None
    tm = AutoModelForCausalLM.from_pretrained(PAIR[1], torch_dtype=torch.float32).eval() if need_t else None
    V = 49152
    for m in (dm, tm):
        if m is not None: assert m.get_output_embeddings().weight.shape[0] == V
    revs = [getattr(m.config, "_commit_hash", None) if m is not None else None for m in (dm, tm)]
    return dm, tm, V, [tok(p, return_tensors="pt").input_ids for p in PROMPTS], revs


def main():
    tiny = MODE == "smoke-tiny"
    if tiny:
        START, N, OUT = 0, int(sys.argv[4]), sys.argv[5]; th = 1
    else:
        START, N, OUT = int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]; th = int(sys.argv[7]) if len(sys.argv) > 7 else 1
    torch.set_num_threads(th)
    args = types.SimpleNamespace(seed=BASE + START, eval_mode="para_sd" if ARM == "pearl" else "sd", temp=1.0, top_k=0,
                                 top_p=0.0, gamma=GAMMA, max_tokens=T_GEN + GAMMA, vocab_size=None)
    h = Harness(args)                                      # real Accelerator(), seed_everything, L25 assertion
    rank = h.accelerator.process_index
    dm, tm, V, prompts, revs = load(ARM, rank, tiny)
    if dm is not None: h.draft_model = LogitsF64(dm)
    if tm is not None: h.target_model = LogitsF64(tm)
    h.vocab_size = V
    main_proc = h.accelerator.is_main_process
    f = open(OUT, "a") if main_proc else None
    if main_proc:
        print(f"C4 {ARM}: processes {h.accelerator.num_processes} ({h.accelerator.distributed_type}), threads {th}, "
              f"models {'tiny' if tiny else PAIR} revisions {revs}, V {V}, N {N} from {START}", flush=True)
    t0 = time.time()
    for i in range(START, START + N):
        prompt = prompts[i % 16]; P0 = prompt.shape[1]
        h.seed = (BASE * 10 ** 6 + i) * 10 ** 4             # S4
        h.num_acc_tokens = []; LOG["tests"] = []; LOG["seed"] = None
        out = h.parallel_speculative_decoding(prompt) if ARM == "pearl" else h.speculative_decoding(prompt)
        if main_proc:
            ids = out[0].tolist(); fails = sum(1 for t in LOG["tests"] if t["acc"] and t["pos"] < len(ids) and ids[t["pos"]] != t["tok"])
            f.write(json.dumps(dict(i=i, arm=ARM, prompt=i % 16, seed=h.seed, P0=P0, gen=ids[P0:], tests=LOG["tests"],
                                    num_acc_tokens=h.num_acc_tokens, check_fail=fails, commit=COMMIT)) + "\n")
            if (i + 1 - START) % max(1, N // 20) == 0 or i + 1 - START == N:
                f.flush(); print(f"[{time.strftime('%H:%M:%S')}] {i + 1 - START}/{N} ({time.time() - t0:.0f}s)", flush=True)
    if main_proc:
        f.close(); print(f"DONE {N} in {time.time() - t0:.0f}s", flush=True)
    h.accelerator.wait_for_everyone()


main()
