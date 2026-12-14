"""Row 23 -- SpecTr-GBV (arXiv 2604.25925v1, EMNLP 2026; repo junemily/SpecTr-GBV @89021709f8, no licence file, so
sources are fetched at the pinned commit and sha256-checked, not copied here).

Executed verbatim: src/engine.py L68-253 (`Decoding.speculative_decoding`), src/kvcache.py L6-79 (`KVCacheModel`)
and src/util.py L74-113 (`top_k_top_p_filter`, `norm_logits`, `sample`).
Mocked (ours): the Hugging Face model and its DynamicCache only. The mock model returns log-probabilities of a
synthetic context-dependent law (V = 3, Dirichlet(2) rows keyed by crc32 of the generated tokens, separate draft
and target salts); temp = 1, top_k = 0, top_p = 1, so KVCacheModel's softmax returns those laws. The mock cache
stores the token ids and implements get_seq_length / crop / batch_select_indices / batch_repeat_interleave.

Cases (Amendment A4 in PLAN.md):
  A  K = 2, gamma = 2  (SpecTr-GBV)            primary statistic: law of the first generated token
  B  K = 1, gamma = 3  (GBV, the K = 1 path)   same statistic
  C  control: standard speculative sampling (Leviathan et al.) written by us on the SAME mocked KVCacheModel and
     models, K = 1, gamma = 2. Validates the mocks and the statistic.
Exact port: `port_iter` enumerates one iteration of engine.py L109-223 (all draft blocks, all acceptance
branches, the root residual) in float64; it predicts what the code should output if the harness is faithful.
Second statistic: law of the first two tokens vs the target joint and vs the port (`port_two_tokens`, composing
iterations).

usage: python3 gbv_check.py port | smoke | run [N=200000] [cases=ABC]
"""
import hashlib, itertools, math, subprocess, sys, textwrap, types, zlib
import numpy as np
import torch

COMMIT = "89021709f8ee00f0f94b8074fe6b188d9bdeb818"
PIN = {"src/engine.py": "3aaa7e3afedc33f9d3fc4f408c38113fb8f3c7264bb7431d633b74828ca979c0",
       "src/kvcache.py": "90039fcec4607a806ded2cac4981d271fd800641f34f1f42bb9fcb2b5c4513e0",
       "src/util.py": "6c30ee3073dc1a8c307f597076625b04c22a0638f5e24f99d39cd128c66101dc"}
def fetch(path):
    raw = subprocess.run(["curl", "-fsSL", "--max-time", "60",
                          f"https://raw.githubusercontent.com/junemily/SpecTr-GBV/{COMMIT}/{path}"],
                         check=True, capture_output=True).stdout
    assert hashlib.sha256(raw).hexdigest() == PIN[path], f"pinned hash mismatch: {path}"
    return raw.decode().split("\n")
eng, kvc, utl = fetch("src/engine.py"), fetch("src/kvcache.py"), fetch("src/util.py")
ns = {"torch": torch, "F": torch.nn.functional, "time": __import__("time")}
exec(compile("\n".join(utl[73:113]) + "\n", "util_L74-113", "exec"), ns)
exec(compile("\n".join(kvc[5:79]) + "\n", "kvcache_L6-79", "exec"), ns)
body = textwrap.dedent("\n".join(eng[67:253]))
exec(compile("class Engine:\n" + textwrap.indent(body, "    ") + "\n", "engine_L68-253", "exec"), ns)

V, L0, SEED = 3, 2, 20261117
def law(ctx, salt):                       # ctx = tuple of generated tokens after the prompt
    rs = np.random.RandomState((zlib.crc32(repr((salt, ctx)).encode()) & 0x7FFFFFFF))
    return rs.dirichlet([2.0] * V)
q = lambda ctx: law(ctx, "draft")
p = lambda ctx: law(ctx, "target")

class MockCache:
    def __init__(self, ids): self.ids = ids
    def get_seq_length(self): return self.ids.shape[1]
    def crop(self, n): self.ids = self.ids[:, :n]
    def batch_select_indices(self, idx): self.ids = self.ids[idx]
    def batch_repeat_interleave(self, b): self.ids = self.ids.repeat_interleave(b, dim=0)
class MockModel:
    device = torch.device("cpu")
    def __init__(self, f): self.f = f
    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        if past_key_values is None:
            full, start, cache = input_ids, 0, MockCache(input_ids)
        else:
            cache = past_key_values; start = cache.get_seq_length()
            full = torch.cat((cache.ids, input_ids), dim=1); cache.ids = full
        out = np.empty((full.shape[0], full.shape[1] - start, V))
        for b in range(full.shape[0]):
            row = full[b].tolist()
            for t in range(start, full.shape[1]):
                out[b, t - start] = np.log(self.f(tuple(row[L0:t + 1])) + 1e-300)
        return types.SimpleNamespace(logits=torch.tensor(out), past_key_values=cache)

def make(K, gamma, max_tokens):
    e = ns["Engine"]()
    e.draft_model, e.target_model, e.vocab_size = MockModel(q), MockModel(p), V
    e.args = types.SimpleNamespace(temp=1.0, top_k=0, top_p=1.0, gamma=gamma, max_tokens=max_tokens)
    return e

def control_sd(gamma, max_tokens):         # ours: Leviathan et al. speculative sampling on the same mocks
    KV = ns["KVCacheModel"]; prefix = torch.zeros(1, L0, dtype=torch.long)
    while prefix.shape[1] < L0 + max_tokens:
        dc, tc = KV(MockModel(q), V, 1.0, 0, 1.0), KV(MockModel(p), V, 1.0, 0, 1.0)
        x = dc.generate(prefix, gamma); tc.generate(x, 1)
        L = prefix.shape[1]; out = None
        for i in range(gamma):
            tok = x[0, L + i]; ps, pt = dc.prob_history[0, L + i - 1], tc.prob_history[0, L + i - 1]
            if torch.rand(1) < min(1.0, float(pt[tok] / ps[tok])): continue
            r = (pt - ps).clamp_min(0); out = torch.cat((x[:, :L + i], ns["sample"](r / r.sum()).view(1, 1)), 1); break
        if out is None: out = torch.cat((x, ns["sample"](tc.prob_history[0, -1]).view(1, 1)), 1)
        prefix = out
    return prefix[0, L0:L0 + max_tokens].tolist()

def port_iter(K, gamma, ctx=()):
    """Exact law of one iteration's output (engine.py L109-223, our float64 mirror), from context ctx.
    Returns {output tuple truncated to 2 tokens: prob}. Iterations depend only on the context (seen_prefixes and
    ms/mb_final are reset each iteration; cache contents are functions of the context), so laws compose."""
    eps, res = 1e-20, {}
    Q = lambda c: q(ctx + c); P = lambda c: p(ctx + c)
    blocks = list(itertools.product(range(V), repeat=gamma))
    def bprob(b): return math.prod(Q(b[:i])[b[i]] for i in range(gamma))
    def add(k, w): k = k[:2]; res[k] = res.get(k, 0.0) + w
    for combo in itertools.product(blocks, repeat=K):
        w0 = math.prod(bprob(b) for b in combo)
        states = [(w0, -1, (), frozenset(), False, 0, 1.0, 1.0)]   # w, n-prefix_len, accepted, seen, break, sel, msf, mbf
        for j in range(K):
            xj = combo[j]
            ps = [Q(xj[:i]) for i in range(gamma)]; pb = [P(xj[:i]) for i in range(gamma + 1)]
            new = []
            for st in states:
                w, nr, acc, seen, done, sel, msf, mbf = st
                if done: new.append(st); continue
                ms = mb = 1.0
                for k in range(nr + 1): ms *= ps[k][xj[k]]; mb *= pb[k][xj[k]]
                br = [(w, nr, acc, seen, sel, msf, mbf, ms, mb)]
                for i in range(nr + 1, gamma - 1):
                    nb = []
                    for (w2, nr2, acc2, seen2, sel2, msf2, mbf2, ms2, mb2) in br:
                        ms2 *= ps[i][xj[i]]; mb2 *= pb[i][xj[i]]
                        mr = np.minimum(ms2 * ps[i + 1] / (mb2 * pb[i + 1] + eps), 1.0)
                        raw = min(ms2 / (mb2 + eps), 1.0)
                        num = np.sum(mb2 * pb[i + 1] * (1 - mr) ** K) - mb2 * (1 - raw) ** K
                        den = 1 - (1 - ms2) ** K - np.sum(mb2 * pb[i + 1] * (1 - (1 - mr) ** K))
                        a = min(max(num / (den + eps), 0.0), 1.0); key = xj[:i + 1]
                        if key in seen2: nb.append((w2, nr2, acc2, seen2, sel2, msf2, mbf2, ms2, mb2)); continue
                        if a > 0: nb.append((w2 * a, i, key, seen2, j, ms2, mb2, ms2, mb2))
                        if a < 1: nb.append((w2 * (1 - a), nr2, acc2, seen2 | {key}, sel2, msf2, mbf2, ms2, mb2))
                    br = nb
                for (w2, nr2, acc2, seen2, sel2, msf2, mbf2, ms2, mb2) in br:
                    ms2 *= ps[gamma - 1][xj[gamma - 1]]; mb2 *= pb[gamma - 1][xj[gamma - 1]]
                    r = min(ms2 / (mb2 + eps), 1.0)
                    a = min(max(mb2 * (1 - (1 - r) ** K) / (1 - (1 - ms2) ** K + eps), 0.0), 1.0)
                    if a > 0: new.append((w2 * a, gamma - 1, xj, seen2, True, j, ms2, mb2))
                    if a < 1: new.append((w2 * (1 - a), nr2, acc2, seen2, False, sel2, msf2, mbf2))
            states = new
        for (w, nr, acc, seen, done, sel, msf, mbf) in states:
            if nr < gamma - 1:                     # L201-214: residual at position n from the selected branch
                pt, pd = P(acc), Q(acc)
                r = mbf * pt * (1 - np.minimum(msf * pd / (mbf * pt + eps), 1.0) ** K)
                r = r / max(r.sum(), eps)
            else: r = P(acc)                       # L217-223: bonus token from the target
            for v in range(V): add(acc + (v,), w * r[v])
    return res

def port_first_token(K, gamma):
    r = np.zeros(V)
    for k, w in port_iter(K, gamma).items(): r[k[0]] += w
    return r

def port_two_tokens(K, gamma):
    r = np.zeros(V * V)
    for k, w in port_iter(K, gamma).items():
        if len(k) == 2: r[k[0] * V + k[1]] += w
        else:
            for k2, w2 in port_iter(K, gamma, k).items(): r[k[0] * V + k2[0]] += w * w2
    return r

CASES = {"A": (2, 2), "B": (1, 3)}
def zstats(counts, ref, N):
    return [(counts[v] - N * ref[v]) / math.sqrt(max(N * ref[v] * (1 - ref[v]), 1e-12)) for v in range(len(ref))]

def run(N, cases):
    torch.manual_seed(SEED)
    tgt1 = p(()); tgt2 = np.array([p(())[a] * p((a,))[b] for a in range(V) for b in range(V)])
    for c in cases:
        c1, c2 = np.zeros(V), np.zeros(V * V)
        for _ in range(N):
            if c == "C": toks = control_sd(2, 2)
            else:
                K, g = CASES[c]; e = make(K, g, 2)
                out, _ = e.speculative_decoding(torch.zeros(1, L0, dtype=torch.long), K)
                toks = out[0, L0:L0 + 2].tolist()
            c1[toks[0]] += 1; c2[toks[0] * V + toks[1]] += 1
        z_t = zstats(c1, tgt1, N); tv = 0.5 * np.abs(c1 / N - tgt1).sum()
        line = f"case {c} N={N}: first-token freq {np.round(c1 / N, 5).tolist()} target {np.round(tgt1, 5).tolist()} TV {tv:.5f} max|z| vs target {max(map(abs, z_t)):.2f}"
        if c in CASES:
            pt = port_first_token(*CASES[c]); z_p = zstats(c1, pt, N)
            line += f" | port {np.round(pt, 5).tolist()} port TV {0.5 * np.abs(pt - tgt1).sum():.5f} max|z| vs port {max(map(abs, z_p)):.2f}"
        z2 = zstats(c2, tgt2, N)
        line += f" | two-token TV {0.5 * np.abs(c2 / N - tgt2).sum():.5f} max|z| vs target {max(map(abs, z2)):.2f}"
        if c in CASES:
            p2 = port_two_tokens(*CASES[c])
            line += f" port2 TV {0.5 * np.abs(p2 - tgt2).sum():.5f} max|z| vs port2 {max(map(abs, zstats(c2, p2, N))):.2f}"
        print(line, flush=True)

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "port"
    if mode == "port":
        t = p(())
        for c, (K, g) in CASES.items():
            pt = port_first_token(K, g); p2 = port_two_tokens(K, g)
            t2 = np.array([p(())[a] * p((a,))[b] for a in range(V) for b in range(V)])
            print(c, "port first-token", np.round(pt, 6).tolist(), "target", np.round(t, 6).tolist(), "TV", round(0.5 * np.abs(pt - t).sum(), 6),
                  "| two-token TV", round(0.5 * np.abs(p2 - t2).sum(), 6), "sum", round(p2.sum(), 9))
    elif mode == "smoke": run(2000, "ABC")
    else: run(int(sys.argv[2]) if len(sys.argv) > 2 else 200000, sys.argv[3] if len(sys.argv) > 3 else "ABC")
