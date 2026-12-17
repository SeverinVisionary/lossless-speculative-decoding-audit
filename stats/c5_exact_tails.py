"""C5 (row 24): exact Poisson-binomial tails and variances of the rank cells, from the stored event laws.
Reuses c5_gls.event_law / rank_order (no model). usage: python3 -I c5_exact_tails.py C5_DIR TRAJ_JSONL"""
import sys, json, math
sys.path.insert(0, sys.argv[1]); import numpy as np, c5_gls as G
def pb_pmf(ps):
    f = np.zeros(len(ps) + 1); f[0] = 1.0
    for p in ps: f[1:] = f[1:] * (1 - p) + f[:-1] * p; f[0] *= (1 - p)
    return f
items = {"shipped": [], "fix": [], "ar": []}
for line in open(sys.argv[2]):
    r = json.loads(line)
    if r["arm"] in ("shipped", "fix"):
        for ev in r["events"]:
            S, p, pi, pr = G.event_law(np, ev); items[r["arm"]].append((S, p, pi, ev["emitted"]))
    else:
        st = r["ar_law"][r["ar_j"]]; law = G.softmax64(np, st["logit"]); items["ar"].append((st["ids"], law, law, st["x"]))
for arm, its in items.items():
    for rk in range(4):
        ps, O = [], 0
        for ids, rank_law, law, x in its:
            j = G.rank_order(ids, rank_law)[rk]; ps.append(float(law[j])); O += int(ids[j] == x)
        ps = np.array(ps); E, V = ps.sum(), (ps * (1 - ps)).sum(); f = pb_pmf(ps)
        lo, hi = f[:O + 1].sum(), f[O:].sum()
        print(f"{arm:8s} rank{rk+1}: n={len(ps)} O={O} E={E:.1f} V={V:.1f} z={(O-E)/math.sqrt(V):+.2f} "
              f"P(X<=O)={lo:.2e} P(X>=O)={hi:.2e}", flush=True)
