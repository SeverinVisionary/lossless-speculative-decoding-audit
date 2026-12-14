"""W6 T8 -- JetSpec / JetSpec++ sampler paths (hao-ai-lab/JetSpec @1d3b21ef366448046c806be50827eb9c1f0a42d0, MIT;
fetched at the pin and sha256-checked, not copied here).

Pins (sha256):
  jetspec/engines/jetspec_plus_plus/verify/verify.py      5eac0c1cfada694d37fe569e4fe26a2740ca335a65b6326e0aa8418eab88dede
  jetspec/engines/jetspec_plus_plus/models/sampling.py    417953a887d308f4770f62b0b876d35a8eecbea7f9f5194a87b7698494eccae3
  jetspec/engines/jetspec_plus_plus/models/sampler.py     d0c3da2747610fab9a253f8ed9be50d19578ee05c9b7f342334bbe824f1c7344
  jetspec/engines/jetspec_plus_plus/verify/forward.py     49b87fbd464d62355c70afb7d402254246f8145dbce4812d3b6aa435a1a4ef90
  bench/jetspec_plus_plus/baselines/fanout_tree.py        bf688e90533eca31de1c1ab5c4836468a608db0043c4c33fab8c7ba6973f35e8
Executed verbatim:
  verify.py L5-181 (`verify`: greedy argmax-match path, ratio path, residual / fallback recovery);
  sampling.py L4-28 (`apply_sampler_x_rescaling`); forward.py L66-75 (`_point_mass_logits_q`);
  sampler.py L26-62 (`Sampler`; only its is_tree / sampler_x branch L41-51 runs, flashinfer shimmed to None);
  fanout_tree.py L115-117 (miss-slot initialisation of the SSD-style async drafter: uniform_() logits, argmax tokens,
  cache_hits = 0), exec'd dedented with a shim `self` (hf_config.torch_dtype = float32, device = cpu).
Mocked (ours): the target and draft models. logits_p[0, i] = log p(ctx + draft[:i]) for i = 0..K (temperature applied
by verify itself); logits_q[0, i] = log q(ctx + draft[:i]) for i < K. The "drafter" per case is described below.
Synthetic laws: Dirichlet(2) rows keyed by crc32 of (salt, V, generated-token tuple); salts "target", "draft".
Call shapes follow forward.py: L1115-1130 (JetSpec host verify, non-reference: cache_hits = ones, jit_speculate =
True, logits_q through _point_mass_logits_q) and L895-907 (non-JetSpec async Speculator path).

One round: speculations = [last committed token, x_1..x_K]; committed = x_1..x_n + recovery. Rounds repeat until two
new tokens exist. Statistic (fixed before any law was seen): joint law of the first two generated tokens (V^2 cells)
and the first-token marginal, vs the exact target (step law softmax(log p / T)).

Cases:
  A  JetSpec host verify at T>0 (forward.py L1115-1130): greedy draft (argmax q, the only draft _verify_jetspec allows,
     L976), target T = 0.8, draft temperature 0, q made one-hot by _point_mass_logits_q, cache_hits = ones,
     jit_speculate = True. V = 5, K = 3.
  B  async hit rows (L895-907): draft tokens sampled from q at T = 1 (what the verify docstring requires of a hit),
     temps 1, cache_hits = 1, jit_speculate = False (--backup fast). V = 4, K = 2.
  C  async MISS rows with --backup fast (jit_speculate = False): draft tokens from fanout_tree.py L115-116 (argmax of
     uniform_() logits), cache_hits = 0, T = 1. This is the greedy-match fallback (verify.py L62, L127) the earlier
     read left unresolved. V = 4, K = 2. Exact port `port_C` (ours): accept while x_i == argmax p, recovery ~ p.
  D  async hit rows with sampler_x = 0.6, async_fan_out = 1: drafts sampled by the authors' Sampler(is_tree=True)
     (rescaled q), verify rescales q the same way. T = 1. V = 5, K = 2.
Planted defect (case A settings): verify.py L160 `rec_ratio = torch.where(mask_adjust, rec_ratio_adjusted,
rec_from_p)` replaced by `rec_ratio = rec_from_p` (recovery from p instead of the residual -- the failure class the
fallback itself belongs to).

usage: python3.12 check.py smoke | port | run [N=200000] [cases=ABCDP]
"""
import hashlib, itertools, math, subprocess, sys, textwrap, time, types, zlib
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
COMMIT = "1d3b21ef366448046c806be50827eb9c1f0a42d0"
PIN = {"jetspec/engines/jetspec_plus_plus/verify/verify.py": "5eac0c1cfada694d37fe569e4fe26a2740ca335a65b6326e0aa8418eab88dede",
       "jetspec/engines/jetspec_plus_plus/models/sampling.py": "417953a887d308f4770f62b0b876d35a8eecbea7f9f5194a87b7698494eccae3",
       "jetspec/engines/jetspec_plus_plus/models/sampler.py": "d0c3da2747610fab9a253f8ed9be50d19578ee05c9b7f342334bbe824f1c7344",
       "jetspec/engines/jetspec_plus_plus/verify/forward.py": "49b87fbd464d62355c70afb7d402254246f8145dbce4812d3b6aa435a1a4ef90",
       "bench/jetspec_plus_plus/baselines/fanout_tree.py": "bf688e90533eca31de1c1ab5c4836468a608db0043c4c33fab8c7ba6973f35e8"}
SEED = 20261117


def fetch(path):
    raw = subprocess.run(["curl", "-fsSL", "--max-time", "60",
                          f"https://raw.githubusercontent.com/hao-ai-lab/JetSpec/{COMMIT}/{path}"],
                         check=True, capture_output=True).stdout
    assert hashlib.sha256(raw).hexdigest() == PIN[path], f"pinned hash mismatch: {path}"
    return raw.decode().split("\n")


VER = fetch("jetspec/engines/jetspec_plus_plus/verify/verify.py")
SMP = fetch("jetspec/engines/jetspec_plus_plus/models/sampling.py")
SAM = fetch("jetspec/engines/jetspec_plus_plus/models/sampler.py")
FWD = fetch("jetspec/engines/jetspec_plus_plus/verify/forward.py")
FAN = fetch("bench/jetspec_plus_plus/baselines/fanout_tree.py")
PLANT = 160 - 1
assert VER[PLANT].strip() == "rec_ratio = torch.where(mask_adjust, rec_ratio_adjusted, rec_from_p)", VER[PLANT]
assert FWD[65].startswith("def _point_mass_logits_q") and SAM[25].startswith("class Sampler")
assert VER[4].startswith("def verify(") and SMP[3].startswith("def apply_sampler_x_rescaling")

base = {"torch": torch, "nn": nn, "flashinfer": None}
exec(compile("\n".join(SMP[3:28]) + "\n", "sampling_L4-28", "exec"), base)
exec(compile("\n".join(FWD[65:75]) + "\n", "forward_L66-75", "exec"), base)
exec(compile("\n".join(SAM[25:62]) + "\n", "sampler_L26-62", "exec"), base)
VERIFY = {}
for planted in (False, True):
    ns = dict(base)
    lines = list(VER[4:181])
    if planted:
        l = lines[PLANT - 4]
        lines[PLANT - 4] = l[:len(l) - len(l.lstrip())] + "rec_ratio = rec_from_p"
    exec(compile("\n".join(lines) + "\n", "verify_L5-181" + ("_planted" if planted else ""), "exec"), ns)
    VERIFY[planted] = ns["verify"]
MISS_INIT = compile(textwrap.dedent("\n".join(FAN[114:117])) + "\n", "fanout_tree_L115-117", "exec")
SHIM_SELF = types.SimpleNamespace(hf_config=types.SimpleNamespace(torch_dtype=torch.float32), device="cpu")

_LAW = {}
def law(salt, V, ctx):
    key = (salt, V, ctx)
    r = _LAW.get(key)
    if r is None:
        rs = np.random.RandomState(zlib.crc32(repr(key).encode()) & 0x7FFFFFFF)
        r = _LAW[key] = rs.dirichlet([2.0] * V)
    return r
p = lambda V, c: law("target", V, c)
q = lambda V, c: law("draft", V, c)

#        V  K  T_target T_draft cache_hit jit  draft      sampler_x fan_out
CASES = {"A": (5, 3, 0.8, 0.0, 1, True, "greedy", None, None),
         "B": (4, 2, 1.0, 1.0, 1, False, "sample", None, None),
         "C": (4, 2, 1.0, 1.0, 0, False, "miss", None, None),
         "D": (5, 2, 1.0, 1.0, 1, False, "sampler", 0.6, 1)}
CASES["P"] = CASES["A"]
SAMPLER = {}


def draft(c, V, K, Td, ctx, sx, F):
    kind = CASES[c][6]
    if kind == "miss":
        loc = {"torch": torch, "self": SHIM_SELF, "B": 1, "K": K, "V": V}
        exec(MISS_INIT, loc)
        return loc["out_tokens"][0].tolist()
    x = []
    for i in range(K):
        lq = torch.tensor(np.log(q(V, ctx + tuple(x))), dtype=torch.float32)
        if kind == "greedy":
            x.append(int(lq.argmax()))
        elif kind == "sample":
            x.append(int(torch.multinomial(torch.softmax(lq / Td, -1), 1)))
        else:
            s = SAMPLER.get((sx, F)) or SAMPLER.setdefault((sx, F), base["Sampler"](sampler_x=sx, async_fan_out=F))
            x.append(int(s(lq[None], torch.tensor([Td]), is_tree=True)[0]))
    return x


def one_round(c, ctx, last):
    V, K, Tt, Td, hit, jit, kind, sx, F = CASES[c]
    x = draft(c, V, K, Td, ctx, sx, F)
    lp = torch.tensor(np.stack([np.log(p(V, ctx + tuple(x[:i]))) for i in range(K + 1)]), dtype=torch.float32)[None]
    lq = torch.tensor(np.stack([np.log(q(V, ctx + tuple(x[:i]))) for i in range(K)]), dtype=torch.float32)[None]
    spec = torch.tensor([[last] + x], dtype=torch.long)
    tt, td = torch.tensor([Tt]), torch.tensor([Td])
    if c in "AP":       # forward.py L1115-1130 (JetSpec non-reference host verify)
        lq = base["_point_mass_logits_q"](lq, spec, tt, td)
    sfx, rec = VERIFY[c == "P"](logits_p=lp, logits_q=lq, speculations=spec, temperatures_target=tt,
                                temperatures_draft=td, cache_hits=torch.tensor([hit], dtype=torch.int64),
                                sampler_x=sx, async_fan_out=F, jit_speculate=jit)
    assert sfx[0][0] == last and sfx[0][1:] == x[:len(sfx[0]) - 1]
    return sfx[0][1:] + [rec[0]]


def trial(c):
    ctx, last, rounds = (), 0, 0
    while len(ctx) < 2:
        new = one_round(c, ctx, last)
        rounds += 1
        ctx += tuple(new); last = new[-1]
    return ctx[0], ctx[1], rounds


def step(V, ctx, T):
    lp = np.log(p(V, ctx)) / T
    e = np.exp(lp - lp.max()); return e / e.sum()


def target2(V, T):
    return np.array([step(V, (), T)[a] * step(V, (a,), T)[b] for a in range(V) for b in range(V)])


def port_C_round(V, K, ctx):
    """Exact law of one miss round of verify() (ours): x ~ uniform^K, accept while x_i == argmax p(ctx + x[:i]),
    recovery ~ p(ctx + x[:n]) (temps 1, non-ratio row -> fallbackDist). Returns {committed tuple[:2]: prob}."""
    res = {}
    for x in itertools.product(range(V), repeat=K):
        n = 0
        while n < K and x[n] == int(np.argmax(p(V, ctx + x[:n]))):
            n += 1
        r = p(V, ctx + x[:n])
        for v in range(V):
            k = (x[:n] + (v,))[:2]
            res[k] = res.get(k, 0.0) + r[v] / V ** K
    return res


def port_C(V, K):
    out = np.zeros(V * V)
    for k, w in port_C_round(V, K, ()).items():
        if len(k) == 2: out[k[0] * V + k[1]] += w
        else:
            for k2, w2 in port_C_round(V, K, k).items(): out[k[0] * V + k2[0]] += w * w2
    return out


def zstats(cnt, ref, N):
    return [(cnt[v] - N * ref[v]) / math.sqrt(max(N * ref[v] * (1 - ref[v]), 1e-12)) for v in range(len(ref))]


def run(N, cases):
    torch.manual_seed(SEED)
    for c in cases:
        V, K, Tt = CASES[c][:3]
        cnt = np.zeros(V * V); t0 = time.process_time()
        for _ in range(N):
            a, b, _ = trial(c)
            cnt[a * V + b] += 1
        tgt = target2(V, Tt); t1 = tgt.reshape(V, V).sum(1); c1 = cnt.reshape(V, V).sum(1)
        line = (f"case {c}{' (planted L160)' if c == 'P' else ''} N={N}: first-token freq {np.round(c1 / N, 5).tolist()} "
                f"target {np.round(t1, 5).tolist()} TV {0.5 * np.abs(c1 / N - t1).sum():.5f} "
                f"max|z| {max(map(abs, zstats(c1, t1, N))):.2f} | two-token TV {0.5 * np.abs(cnt / N - tgt).sum():.5f} "
                f"max|z| vs target {max(map(abs, zstats(cnt, tgt, N))):.2f}")
        if c == "C":
            pc = port_C(V, K)
            line += (f" | port two-token TV vs target {0.5 * np.abs(pc - tgt).sum():.5f} "
                     f"max|z| vs port {max(map(abs, zstats(cnt, pc, N))):.2f}")
        print(line + f" cpu {time.process_time() - t0:.1f}s", flush=True)


def smoke():
    torch.manual_seed(SEED)
    for c in "ABCDP":
        n, rounds = 300, 0
        t0 = time.process_time()
        for _ in range(n):
            rounds += trial(c)[2]
        dt = (time.process_time() - t0) / n
        print(f"smoke case {c}: {n} trials ok, rounds/trial {rounds / n:.2f}, cpu {dt * 1e3:.2f} ms/trial -> "
              f"N=200000: {dt * 2e5 / 60:.1f} min", flush=True)
    t0 = time.process_time(); port_C(4, 2)
    print(f"smoke port_C ok ({time.process_time() - t0:.2f}s)")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if mode == "smoke":
        smoke()
    elif mode == "port":
        pc, tg = port_C(4, 2), target2(4, 1.0)
        print("port_C two-token TV vs target", round(0.5 * np.abs(pc - tg).sum(), 6), "sum", round(pc.sum(), 9))
    else:
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 200000, sys.argv[3] if len(sys.argv) > 3 else "ABCDP")
