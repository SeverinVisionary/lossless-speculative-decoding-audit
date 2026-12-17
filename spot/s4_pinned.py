"""SPOT row 34, S4: executes the pinned SPOT-dLLM@d2822a78 functions (fetched, sha256-checked) instead of a retyped
rule. Executed verbatim: spot/sampling.py CoupledNoise + perturbed_scores (whole file), spot/decode.py commit_view
L188-199 and select_commit L309-320. Mocked (ours): the target, an explicit joint J over {0,1}^L as in
toy_coupled_noise.py; the draft-free loop (one select_commit per round with the block's noise rows, as generate
L846 passes noise_blk). One CoupledNoise table per sample (seed = sample index), unmasking="single", T = 1.
Compares the output law with J and with the exact law of the retyped code rule C from toy_coupled_noise.py.
usage: python3 -I s4_pinned.py SRC_DIR [N=200000]"""
import hashlib, sys, os, types, collections, dataclasses, math, textwrap
import torch
src, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200000
PIN = {"sampling.py": "bb4688bd57bd2921", "decode.py": "cdb3075db9717a5f"}
txt = {}
for f, h in PIN.items():
    b = open(os.path.join(src, f), "rb").read(); assert hashlib.sha256(b).hexdigest().startswith(h), f; txt[f] = b.decode()
ns = {"DecodeConfig": object}  # annotation only
exec(compile(txt["sampling.py"], "sampling.py", "exec"), ns)
dl = txt["decode.py"].splitlines()
exec(compile("\n".join(dl[187:199]) + "\n" + "\n".join(dl[308:320]) + "\n", "decode_L188-199_L309-320", "exec"), ns)
Cfg = types.SimpleNamespace(temperature=1.0, unmasking="single", threshold=0.9)
MASK = 2
def run(J, L, seed):
    x = torch.full((L,), MASK); cn = ns["CoupledNoise"](seed, 0, L, 2, "cpu")  # seed = sample index
    while (x == MASK).any():
        probs = torch.zeros(L, 2)
        for s in range(L):
            num = den = 0.0
            for y, w in J.items():
                if all(int(x[i]) == MASK or int(x[i]) == y[i] for i in range(L)):
                    den += w; num += w * (y[s] == 0)
            probs[s, 0] = num / den; probs[s, 1] = 1 - num / den
        sel, tok, _ = ns["select_commit"](probs, x, Cfg, MASK, noise=cn.block(0, L))
        x[sel] = tok
    return tuple(int(v) for v in x)
cases = [("case 1, L=2, correlated", {(0, 0): .5, (0, 1): .1, (1, 0): .1, (1, 1): .3}, 2, 0.14),
         ("case 2, L=2, independent 0.7/0.3", {(a, b): (.7 if a == 0 else .3) * (.7 if b == 0 else .3)
                                                for a in (0, 1) for b in (0, 1)}, 2, 0.0)]
for name, J, L, tv_toy in cases:
    c = collections.Counter(run(J, L, sd) for sd in range(N))
    tv = 0.5 * sum(abs(c[y] / N - w) for y, w in J.items())
    se = math.sqrt(sum(w * (1 - w) for w in J.values()) / N)
    print(f"{name}: N={N} TV(pinned code, J)={tv:.4f} (sampling sd ~{se:.4f}); retyped toy TV(C, A)={tv_toy:.3f}; "
          f"law {dict((k, round(v / N, 4)) for k, v in sorted(c.items()))}", flush=True)
