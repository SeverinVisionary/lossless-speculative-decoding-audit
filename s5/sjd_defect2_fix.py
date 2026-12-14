"""S5 for row 2 (SJD-PAC defect 2, stale recorded proposal of recycled drafts): fix-cost proxy on the authors' code.

Reuses ../sjdpac2/sjd_two_round.py (authors' sampler and tree setup @4fbc099 executed verbatim, same synthetic model,
same 14-node window, W = 2, depth 2, distinct round-0 siblings = case B, which isolates defect 2).

Variants (same seed, same N):
  shipped  the authors' sampler output used as is (case B of row 2)
  fixed    the same sampler call, after which every next-round draft is REDRAWN from the vector the code records
           for its column (`res_p`, returned as scores). Column 1 has two siblings, which are drawn without replacement
           because that is what the sampler's sibling bookkeeping assumes. The committed token (column 0) is untouched.
           Each draft is then distributed exactly as its recorded proposal, so the q-condition holds. This is the
           plain-SJD repair (redraw from the stored vector) and costs the information in the recycled tokens.
Reported: mean rounds to commit 4 tokens and accepted tokens per round, plus the bucketed law check of the fixed
variant against the exact reference (it should be clean; that is the check that the fix is exact).
usage: python3 sjd_defect2_fix.py [N=50000]
"""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sjdpac2"))
_argv = sys.argv; sys.argv = ["x"]
import sjd_two_round as m
sys.argv = _argv

class Fixed:
    def __init__(self, s): self.s = s
    def __call__(self, draft_tokens, draft_prob, advanced_prob):
        acc_len, acc_row, tok, sc = self.s(draft_tokens=draft_tokens, draft_prob=draft_prob, advanced_prob=advanced_prob)
        tok = tok.clone(); res = sc[0]
        for c in range(1, tok.shape[1]):
            w = res[c].clamp_min(0) + 1e-12
            if c == 1: tok[:, 1] = torch.multinomial(w, tok.shape[0], replacement=False)
            else: tok[0, c] = torch.multinomial(w, 1)[0]
        return acc_len, acc_row, tok, sc

def run(name, fix, N, seed=0):
    _, ri, fti = m.gen_tree(m.NODES, 2, 2)
    s = m.Sampler(); m.setup(s, 2, 2, "cpu"); call = Fixed(s) if fix else s
    m.STATS["calls"] = m.STATS["shim"] = 0
    E1 = np.zeros((m.NB, m.NB)); E2 = np.zeros((m.NB, m.NB)); rs = []
    for _ in range(N):
        x, r = m.trial(2, m.NODES, seed, "distinct", call, ri, fti); rs.append(r)
        E1[x[0] % m.NB, x[1] % m.NB] += 1; E2[x[2] % m.NB, x[3] % m.NB] += 1
    rs = np.array(rs, float); S1, S2 = m.reference(seed)
    zs = [np.abs((E / N - S) / np.sqrt(S * (1 - S) / N)).max() for E, S in ((E1, S1), (E2, S2))]
    print(f"{name}: N={N} mean rounds to commit 4 tokens {rs.mean():.4f} (se {rs.std() / np.sqrt(N):.4f}); "
          f"tokens/round {4 / rs.mean():.4f}; shim-rate {m.STATS['shim'] / max(m.STATS['calls'], 1):.1e}; "
          f"law max|z| S1 {zs[0]:.2f} S2 {zs[1]:.2f}", flush=True)
    return rs.mean()

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 50000
    torch.manual_seed(20261117); torch.set_num_threads(1)
    a = run("shipped (case B)", False, N); b = run("fixed (redraw from recorded vector)", True, N)
    print(f"gain of shipped rule over fix: {(4 / a) - (4 / b):+.4f} tokens/round ({(b / a - 1) * 100:+.2f} % throughput in rounds)")
