"""C5 (row 24): trajectory-level tests of the rank-1 and rank-2 cells (replaces the per-event exact tails and the
Freedman bound, which assumed independent events or a fixed variance bound). Trajectory i gives
D_i = sum over its all-rejected events e of (1[emitted = rank-k token] - p_e) and V_i = sum p_e (1 - p_e). Under the
exact law D_i is a sum of martingale increments, so E D_i = 0 and Var D_i = E V_i, and trajectories are independent
given their prompts. Reported per arm and cell:
  score z  = sum D_i / sqrt(sum V_i)   (null variance; the plan's statistic, now justified over trajectories)
  t-test   = one-sample t on the D_i (empirical variance; no use of the null variance)
  variance = sum (D_i^2 - V_i) / sqrt(sum (D_i^2 - V_i)^2)   (the identity E D_i^2 = E V_i)
usage: python3 -I c5_traj_test.py C5_DIR TRAJ_JSONL"""
import sys, json, math
sys.path.insert(0, sys.argv[1]); import numpy as np, c5_gls as G
from scipy import stats
for arm in ("shipped", "fix"):
    for rk in (0, 1):
        Ds, Vs, ns = [], [], []
        for line in open(sys.argv[2]):
            r = json.loads(line)
            if r["arm"] != arm or not r["events"]:
                continue
            d = v = 0.0
            for ev in r["events"]:
                S, p, pi, pr = G.event_law(np, ev); j = G.rank_order(S, p)[rk]; q = float(pi[j])
                d += int(S[j] == ev["emitted"]) - q; v += q * (1 - q)
            Ds.append(d); Vs.append(v); ns.append(len(r["events"]))
        D, V = np.array(Ds), np.array(Vs); T = D ** 2 - V
        t = stats.ttest_1samp(D, 0.0)
        print(f"{arm:8s} rank{rk+1}: trajectories={len(D)} events={sum(ns)} (max {max(ns)} per trajectory) "
              f"sumD={D.sum():+.1f} sumV={V.sum():.1f} score_z={D.sum()/math.sqrt(V.sum()):+.2f} "
              f"t={t.statistic:+.2f} p_t={t.pvalue:.1e} sumD2={(D**2).sum():.1f} var_z={T.sum()/math.sqrt((T**2).sum()):+.2f}")
