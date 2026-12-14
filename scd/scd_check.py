"""Row 9 -- Speculative Coupled Decoding / MC-SJD (arXiv 2510.24211; repo junhyukso/SCD @7322379df9, no licence
file, so the source is fetched at the pinned commit and checked by sha256 rather than copied here).

Executed verbatim: lumina1/scheduler/jacobi_iteration_lumina_mgpt_SCDMC.py
  L134-322  class SpeculativeSampler (__call__ has the SJD `break` commented out, L318)
  L418-459  prefix_matching_next_tokens
Re-typed glue (L461-513, L714-786): next window = [last committed token] + unmatched tokens, with
draft_prob = [unused] + unmatched scores.

Two rounds, window of 3 (root + positions 1, 2). Position 1's draft is always rejected in round 1 (its
recorded q is a point mass on a token of target probability 0), so position 2 lies after the first rejection:
its draft X ~ Q is tested against P anyway; if it passes, X is kept and the recorded proposal stays Q, otherwise
it is redrawn from (P-Q)+ and the recorded proposal is P. Round 2 tests position 2 against P'(.|x1) with the
recorded vector and commits. Measured: law of (x1, x2) against p1(x1) P'(x2|x1).

usage: python3 scd_check.py smoke | run [N=200000]
"""
import hashlib, math, os, subprocess, sys, textwrap, urllib.request
from fractions import Fraction as F
import torch

SHA_COMMIT = "7322379df906785094bd35aa2006791ba9acc8b0"
SHA_FILE = "898e00b45813a54d5c8a686c5563738f02c005a68a75b22797f36d39ee33d513"
URL = f"https://raw.githubusercontent.com/junhyukso/SCD/{SHA_COMMIT}/lumina1/scheduler/jacobi_iteration_lumina_mgpt_SCDMC.py"
raw = subprocess.run(["curl", "-fsSL", "--max-time", "60", URL], check=True, capture_output=True).stdout
assert hashlib.sha256(raw).hexdigest() == SHA_FILE, "pinned source hash mismatch"
L = raw.decode().split("\n")
ns = {"torch": torch, "F": torch.nn.functional, "nn": torch.nn}
exec(compile("\n".join(L[133:322]) + "\n\n" + "\n".join(L[417:459]) + "\n", "SCDMC_L134-322_L418-459", "exec"), ns)
Sampler, match = ns["SpeculativeSampler"], ns["prefix_matching_next_tokens"]

V = 3
def T(v): return torch.tensor([float(x) for x in v])
def res(p, q):
    r = [max(a - b, F(0)) for a, b in zip(p, q)]; s = sum(r); return [x / s for x in r] if s else None

def exact(p1, Q, P, Pn, paper_rule=False):
    """Exact law of (x1, x2) under the code's rule; paper_rule=True records P on both branches."""
    out = {}
    for x1 in range(V):
        if p1[x1] == 0: continue
        for X in range(V):
            if Q[X] == 0: continue
            a = min(F(1), P[X] / Q[X])
            branches = [(Q[X] * a, X, P if paper_rule else Q)]
            r = res(P, Q)
            if a < 1:
                for y in range(V):
                    if r[y] > 0: branches.append((Q[X] * (1 - a) * r[y], y, P))
            for w, tok, rec in branches:
                pn = Pn[x1]; a2 = min(F(1), pn[tok] / rec[tok])
                out[(x1, tok)] = out.get((x1, tok), F(0)) + p1[x1] * w * a2
                if a2 < 1:
                    r2 = res(pn, rec)
                    for y in range(V):
                        if r2[y] > 0: out[(x1, y)] = out.get((x1, y), F(0)) + p1[x1] * w * (1 - a2) * r2[y]
    return out

def simulate(p1, Q, P, Pn, N, paper_rule=False):
    s = Sampler(generator=None, reject_sampling_relative_ids=-torch.ones(1, dtype=torch.long),
                reject_sampling_draft_token_logits=torch.zeros((1, V), dtype=torch.long),
                sampling_last_draft_token=torch.zeros((1,), dtype=torch.long))
    tp1, tQ, tP = T(p1), T(Q), T(P); tPn = [T(v) for v in Pn]; uni = torch.full((V,), 1.0 / V)
    onehot_c = torch.tensor([0.0, 0.0, 1.0]); cnt = {}
    aci = torch.zeros(1, 1, dtype=torch.long)
    for _ in range(N):
        X = torch.multinomial(tQ, 1).item()
        ids = torch.tensor([[0, 2, X]])                                   # root, pos-1 draft = c, pos-2 draft X
        dq = torch.stack([uni, onehot_c, tQ])[None]
        adv = torch.stack([tp1, tP, uni])[None]
        nxt = torch.multinomial(adv[0], 1).T                              # sampling_logits2tokens: fresh draws
        m, mt, ut, ms, us = match(model_input_ids=ids, next_tokens=nxt, next_token_scores=adv,
                                  input_token_scores=dq, prefix_token_sampler=s, all_collected_input_ids=aci)
        assert m == 1
        x1 = mt[0, 0].item()
        if paper_rule: us = us.clone(); us[0, 0] = tP
        ids2 = torch.cat([mt[:, -1:], ut], dim=1)                         # [x1, pos-2 token, pos-3 token]
        dq2 = torch.cat([uni[None, None], us], dim=1)
        adv2 = torch.stack([tPn[x1], uni, uni])[None]
        nxt2 = torch.multinomial(adv2[0], 1).T
        m2, mt2, *_ = match(model_input_ids=ids2, next_tokens=nxt2, next_token_scores=adv2,
                            input_token_scores=dq2, prefix_token_sampler=s, all_collected_input_ids=aci)
        k = (x1, mt2[0, 0].item()); cnt[k] = cnt.get(k, 0) + 1
    return {k: v / N for k, v in cnt.items()}

p1 = [F(1, 2), F(1, 2), F(0)]
CASES = [("1 stable target: Q=(.5,.5) P=P'=(.9,.1)", p1, [F(1,2), F(1,2), F(0)], [F(9,10), F(1,10), F(0)],
          [[F(9,10), F(1,10), F(0)]] * 3, False),
         ("2 prefix-dependent target: Q=(.3,.7) P=(.6,.4) P'(.|a)=(.9,.1) P'(.|b)=(.2,.8)", p1,
          [F(3,10), F(7,10), F(0)], [F(6,10), F(4,10), F(0)],
          [[F(9,10), F(1,10), F(0)], [F(2,10), F(8,10), F(0)], [F(1,2), F(1,2), F(0)]], False),
         ("control A: Q = P (case 2 targets)", p1, [F(6,10), F(4,10), F(0)], [F(6,10), F(4,10), F(0)],
          [[F(9,10), F(1,10), F(0)], [F(2,10), F(8,10), F(0)], [F(1,2), F(1,2), F(0)]], False),
         ("control B: case 2 with the recorded vector overwritten by P (paper Alg. 2 line 10)", p1,
          [F(3,10), F(7,10), F(0)], [F(6,10), F(4,10), F(0)],
          [[F(9,10), F(1,10), F(0)], [F(2,10), F(8,10), F(0)], [F(1,2), F(1,2), F(0)]], True)]

if __name__ == "__main__":
    mode = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
    torch.manual_seed(20261117); torch.set_num_threads(1)
    print("pinned source sha256", SHA_FILE)
    if mode == "smoke":
        for c in CASES: simulate(*c[1:5], 50, paper_rule=c[5])
        print("smoke ok (code path only; no law printed)"); sys.exit(0)
    for name, p1_, Q, P, Pn, pr in CASES:
        ex = exact(p1_, Q, P, Pn, pr); assert sum(ex.values()) == 1
        emp = simulate(p1_, Q, P, Pn, N, pr)
        cells = [(a, b) for a in range(2) for b in range(V)]
        tgt = {(a, b): p1_[a] * Pn[a][b] for a, b in cells}
        tv_ex = sum(abs(ex.get(k, F(0)) - tgt[k]) for k in cells) / 2
        tv_emp = sum(abs(emp.get(k, 0.0) - float(tgt[k])) for k in cells) / 2
        def z(ref): return max(abs(emp.get(k, 0.0) - float(ref.get(k, F(0)))) / math.sqrt(float(ref[k]) * (1 - float(ref[k])) / N)
                               for k in cells if 0 < ref.get(k, F(0)) < 1)
        print(f"\n{name}  N={N}")
        print("  target     ", {k: str(v) for k, v in tgt.items() if v})
        print("  exact rule ", {k: str(ex.get(k, F(0))) for k in cells if tgt[k]}, " TV(rule,target) =", tv_ex)
        print("  code       ", {k: round(emp.get(k, 0.0), 4) for k in cells if tgt[k]}, f" TV(code,target) = {tv_emp:.4f}")
        print(f"  max|z| vs target = {z(tgt):.2f}   max|z| vs exact rule = {z(ex):.2f}", flush=True)
