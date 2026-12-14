"""Row 22b -- PEARL (arXiv 2408.11850, ICLR 2025; repo smart-lty/ParallelSpeculativeDecoding @fe7ddefc56, no
licence file, so sources are fetched at the pinned commit and sha256-checked, not copied here).

Executed verbatim: src/engine.py L163-252 (`parallel_speculative_decoding`, the pre-verify / post-verify loop)
and src/util.py L117-127 (`sample`, `max_fn`). Mocked (ours): the two-process plumbing only --
`accelerator` (is_main_process=True, wait_for_everyone no-op, gather returns the draft row stacked with the
target row the second process would have sent) and `KVCacheModel` (generate() samples draft tokens with the same
`sample` helper on the global RNG; `_prob_history[:, j]` = model distribution of token j+1; rollback no-op).
Synthetic models: position-wise fixed draft q and target p, history-independent, so the target law of the new
tokens is a product. One trial = one value of args.seed (the code seeds `torch.manual_seed(seed + position)`
before each acceptance uniform, so the randomness of the method is over seeds).

Mechanism under test: pre-verify at prefix length L seeds with seed+L (L206); if it accepts, the next round is
post-verify at prefix length L+gamma, whose first test (token L+1) seeds with seed+(L+gamma)-gamma+0 = seed+L
(L231): the same uniform decides two consecutive tokens.

usage: python3 pearl_check.py smoke | run [N=200000]
"""
import hashlib, itertools, math, subprocess, sys, textwrap, types
from fractions import Fraction as F
import torch

COMMIT = "fe7ddefc566d593d45ebe721341004565aeda195"
PIN = {"src/engine.py": "f74f715a6de1a99a1d0c2fd094284aa61f35ea572150132e4c52bdb12c497435",
       "src/util.py": "603665fbb3fde169df4617051b926a4ed8c91d0c8fb3e20a654894ed2b8931c3"}
def fetch(path):
    raw = subprocess.run(["curl", "-fsSL", "--max-time", "60",
                          f"https://raw.githubusercontent.com/smart-lty/ParallelSpeculativeDecoding/{COMMIT}/{path}"],
                         check=True, capture_output=True).stdout
    assert hashlib.sha256(raw).hexdigest() == PIN[path], f"pinned hash mismatch: {path}"
    return raw.decode().split("\n")
eng, utl = fetch("src/engine.py"), fetch("src/util.py")
ns = {"torch": torch}
exec(compile("\n".join(utl[116:127]) + "\n", "util_L117-127", "exec"), ns)
sample = ns["sample"]

GAMMA, V, L0, GEN = 2, 4, 4, 6          # V >= 2*gamma (the code packs draft ids into a probability row); prefix of 4 dummies
class MockKV:
    def __init__(self, model, temp, top_k, top_p): self.m = model; self._prob_history = None
    def generate(self, input_ids, gamma):
        x = input_ids.clone()
        for _ in range(gamma):
            x = torch.cat((x, sample(self.m.dist(x.shape[1])[None])), dim=1)
        self._prob_history = torch.stack([self.m.dist(j + 1) for j in range(x.shape[1])])[None]
        return x
    def rollback(self, n): pass
class Model:
    device = "cpu"
    def __init__(self, table): self.table = table
    def dist(self, pos): return self.table[min(pos - L0, len(self.table) - 1)]
ns["KVCacheModel"] = MockKV
body = textwrap.dedent("\n".join(eng[162:252]))
exec(compile("class Engine:\n" + textwrap.indent(body, "    ") + "\n", "engine_L163-252", "exec"), ns)

def make(qtab, ptab, seed, max_tokens):
    e = ns["Engine"]()
    e.draft_model, e.target_model = Model(qtab), Model(ptab)
    e.vocab_size, e.seed = V, seed
    e.args = types.SimpleNamespace(temp=1.0, top_k=0, top_p=0.0, gamma=GAMMA, max_tokens=max_tokens)
    e.draft_forward_times = e.target_forward_times = 0; e.num_acc_tokens = []
    tgt = e.target_model
    class Acc:
        is_main_process = True
        def wait_for_everyone(self): pass
        def gather(self, prob):                     # row 1 = what the target process computes at L193
            n = prob.shape[1]; plen = Acc.plen
            row = torch.stack([tgt.dist(j + 1) for j in range(plen - GAMMA - 1, plen)])[None].to(torch.float32)
            return torch.cat((prob, row), dim=0)
    e.accelerator = Acc(); e._Acc = Acc
    return e

def T(v): return torch.tensor([float(x) for x in v] + [0.0] * (V - len(v)))
def run_trial(qtab, ptab, seed, K):
    e = make(qtab, ptab, seed, GEN)     # A2: generate GEN > K tokens so the loop reaches post-verify
    torch.manual_seed(seed)                         # seed_everything(args.seed) in Decoding.__init__
    return drive(e, torch.zeros(1, L0, dtype=torch.long), K)

def drive(e, prefix, K):
    # run the authors' method, tracking prefix length for the gather mock via a tensor subclass hook
    Acc = e._Acc
    real_generate = MockKV.generate
    def gen(self, input_ids, gamma):
        Acc.plen = input_ids.shape[1]; return real_generate(self, input_ids, gamma)
    MockKV.generate = gen
    try: out = e.parallel_speculative_decoding(prefix)
    finally: MockKV.generate = real_generate
    return tuple(out[0, L0:L0 + K].tolist())

def exact(q, p, A):
    """Exact law of the first two new tokens under the code's rule (positions L, L+1), tables q[0..], p[0..]."""
    def a(pos, x): return min(F(1), p[pos][x] / q[pos][x])
    def res(pos):
        r = [max(p[pos][x] - q[pos][x], F(0)) for x in range(A)]; s = sum(r); return [v / s for v in r] if s else [F(0)] * A
    out = {}
    def add(k, w):
        if w: out[k] = out.get(k, F(0)) + w
    for x0, x1 in itertools.product(range(A), repeat=2):
        w = q[0][x0] * q[1][x1]
        if not w: continue
        a0, a1 = a(0, x0), a(1, x1)
        both = min(a0, a1)                           # same uniform: accept both iff r <= min(a0, a1)
        add((x0, x1), w * both)
        for y in range(A): add((x0, y), w * (a0 - both) * res(1)[y])
        # x0 rejected: residual at L, then a fresh pre-verify at L+1 (standard, exact): token ~ p[1]
        for y0 in range(A):
            for y1 in range(A): add((y0, y1), w * (1 - a0) * res(0)[y0] * p[1][y1])
    return out

half = [F(1, 2), F(1, 2)]
CASES = [("1 same target shift at both positions: q=(.5,.5), p=(.25,.75)", [half, half, half, half],
          [[F(1, 4), F(3, 4)]] * 4),
         ("2 opposite shifts: q=(.5,.5), p_L=(.25,.75), p_{L+1}=(.75,.25)", [half, half, half, half],
          [[F(1, 4), F(3, 4)], [F(3, 4), F(1, 4)], [F(1, 4), F(3, 4)], [F(3, 4), F(1, 4)]]),
         ("control: q = p", [[F(1, 4), F(3, 4)]] * 4, [[F(1, 4), F(3, 4)]] * 4)]

if __name__ == "__main__":
    mode = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
    torch.set_num_threads(1)
    print("pinned", {k: v[:12] for k, v in PIN.items()})
    if mode == "smoke":
        for name, q, p in CASES:
            for s in range(20): run_trial([T(v) for v in q], [T(v) for v in p], 1000 + s, 2)
        print("smoke ok (code path only; no law printed)"); sys.exit(0)
    for name, q, p in CASES:
        ex = exact(q, p, 2); assert sum(ex.values()) == 1
        tgt = {(a_, b): p[0][a_] * p[1][b] for a_ in range(2) for b in range(2)}
        qt, pt = [T(v) for v in q], [T(v) for v in p]; cnt = {}
        for s in range(N):
            k = run_trial(qt, pt, 20261117 + s, 2); cnt[k] = cnt.get(k, 0) + 1
        emp = {k: v / N for k, v in cnt.items()}
        def z(ref): return max(abs(emp.get(k, 0.0) - float(ref[k])) / math.sqrt(float(ref[k]) * (1 - float(ref[k])) / N) for k in tgt)
        tv_ex = sum(abs(ex.get(k, F(0)) - tgt[k]) for k in tgt) / 2
        tv_emp = sum(abs(emp.get(k, 0.0) - float(tgt[k])) for k in tgt) / 2
        print(f"\n{name}  N={N} seeds")
        print("  target     ", {k: str(v) for k, v in tgt.items()})
        print("  exact rule ", {k: str(ex.get(k, F(0))) for k in tgt}, " TV(rule,target) =", tv_ex)
        print("  code       ", {k: round(emp.get(k, 0.0), 4) for k in tgt}, f" TV(code,target) = {tv_emp:.4f}")
        print(f"  max|z| vs target = {z(tgt):.2f}   max|z| vs exact rule = {z({k: ex.get(k, F(0)) for k in tgt}):.2f}", flush=True)
