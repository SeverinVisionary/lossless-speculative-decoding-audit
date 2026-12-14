"""S5 fix cost, small-vocabulary proxy (PLAN.md S5). For each measured failure: on random instances, the bias of
the published rule (TV of the committed law vs the target) and the accepted tokens it gains over the exact rule
that fixes it. Exact enumeration in floats; every exact rule is self-checked to TV < 1e-9.

Instances: V in {4,5,6}, 200 per V, seed 20261117. Target conditionals p ~ Dirichlet(1); draft q = 1/2 p +
1/2 Dirichlet(1) (draft correlated with target). Proxy only: no real model, no wall-clock.

  PathSpec   K=2 chains, depth 2, i.i.d. drafts from q.  published: test each chain alone, commit longest
             accepted prefix (first on ties).  fix: SpecInfer-style gated rule -- chain 1 first token vs p; if
             rejected, chain 2 first token vs (p-q)+ with q unchanged (i.i.d. siblings); continue down the chosen
             chain with the plain test; residual on rejection.  Measured: first-token TV; accepted drafts/round.
  SCD        one position after the first rejection, two rounds (scd/scd_check.py model).  published: kept
             token records Q, redrawn token records P.  fix (paper Alg. 2): record P.  Measured: TV of
             (x1, x2); probability the recycled position is accepted in round 2.
  PEARL      gamma=2 window after a pre-verify accept.  published: one uniform for tokens L and L+1.  fix:
             fresh uniform.  Measured: TV of (x_L, x_L+1); accepted drafts in the window.
SJD-PAC defects are covered elsewhere: defect 1 by external/t4_effect.py; defect 2 not here.
usage: python3 fix_cost.py
"""
import itertools, statistics as st, sys
import numpy as np

def norm(v):
    s = v.sum(); return v / s if s > 1e-15 else None
def res(p, q): return norm(np.maximum(p - q, 0.0))
def acc(p, q, x): return 1.0 if q[x] <= 0 else min(1.0, p[x] / q[x])
def tv(a, b): return 0.5 * np.abs(a - b).sum()

def pathspec(V, rs):
    p0 = rs.dirichlet(np.ones(V)); P1 = [rs.dirichlet(np.ones(V)) for _ in range(V)]
    q0 = .5 * p0 + .5 * rs.dirichlet(np.ones(V)); q1 = .5 * rs.dirichlet(np.ones(V)) + .5 * np.mean(P1, 0)
    def chain(x):                     # [(len, first_token, prob)]
        out, alive = [], 1.0
        a0 = acc(p0, q0, x[0])
        r = res(p0, q0)
        if a0 < 1:
            for v in range(V): out.append((1, v, (1 - a0) * r[v]))
        a1 = acc(P1[x[0]], q1, x[1]); r1 = res(P1[x[0]], q1)
        if a1 < 1:
            for v in range(V): out.append((2, x[0], a0 * (1 - a1) * r1[v]))
        out.append((3, x[0], a0 * a1))
        return out
    chains = list(itertools.product(range(V), repeat=2)); w = {c: q0[c[0]] * q1[c[1]] for c in chains}
    pl = {c: chain(c) for c in chains}
    lawP, lenP = np.zeros(V), 0.0
    for c1 in chains:
        for c2 in chains:
            ww = w[c1] * w[c2]
            for o1 in pl[c1]:
                for o2 in pl[c2]:
                    pr = ww * o1[2] * o2[2]
                    if pr == 0: continue
                    o = o1 if o1[0] >= o2[0] else o2
                    lawP[o[1]] += pr; lenP += pr * (o[0] - 1)
    lawG, lenG = np.zeros(V), 0.0
    for c1 in chains:
        for c2 in chains:
            ww = w[c1] * w[c2]
            a1 = acc(p0, q0, c1[0]); r1 = res(p0, q0)
            branches = [(a1, c1, p0)]
            if r1 is not None:
                a2 = acc(r1, q0, c2[0]); r2 = res(r1, q0)
                branches.append(((1 - a1) * a2, c2, None))
                if r2 is not None:
                    for v in range(V): lawG[v] += ww * (1 - a1) * (1 - a2) * r2[v]
            for b, c, _ in branches:
                lawG[c[0]] += ww * b
                lenG += ww * b * (1 + acc(P1[c[0]], q1, c[1]))
    assert tv(lawG, p0) < 1e-9 and abs(lawP.sum() - 1) < 1e-9
    return tv(lawP, p0), lenP, lenG

def scd(V, rs):
    p1 = rs.dirichlet(np.ones(V)); P = rs.dirichlet(np.ones(V)); Q = .5 * P + .5 * rs.dirichlet(np.ones(V))
    Pn = [rs.dirichlet(np.ones(V)) for _ in range(V)]
    def run(paper):
        law = np.zeros((V, V)); accp = 0.0
        for x1 in range(V):
            for X in range(V):
                a = acc(P, Q, X); r = res(P, Q)
                br = [(Q[X] * a, X, P if paper else Q)]
                if r is not None:
                    br += [(Q[X] * (1 - a) * r[y], y, P) for y in range(V)]
                for b, tok, rec in br:
                    a2 = acc(Pn[x1], rec, tok); w = p1[x1] * b
                    law[x1, tok] += w * a2; accp += w * a2
                    r2 = res(Pn[x1], rec)
                    if r2 is not None: law[x1] += w * (1 - a2) * r2
        return law, accp
    tgt = np.array([p1[a] * Pn[a] for a in range(V)])
    lp, ap = run(False); le, ae = run(True)
    assert tv(le, tgt) < 1e-9
    return tv(lp, tgt), ap, ae

def pearl(V, rs):
    p0, p1 = rs.dirichlet(np.ones(V)), rs.dirichlet(np.ones(V))
    q0, q1 = .5 * p0 + .5 * rs.dirichlet(np.ones(V)), .5 * p1 + .5 * rs.dirichlet(np.ones(V))
    def run(shared):
        law = np.zeros((V, V)); n = 0.0
        r0, r1 = res(p0, q0), res(p1, q1)
        for x0 in range(V):
            for x1 in range(V):
                w = q0[x0] * q1[x1]; a0, a1 = acc(p0, q0, x0), acc(p1, q1, x1)
                both = min(a0, a1) if shared else a0 * a1
                law[x0, x1] += w * both; n += w * (a0 + both)
                if r1 is not None: law[x0] += w * (a0 - both) * r1
                if r0 is not None: law += w * (1 - a0) * np.outer(r0, p1)
        return law, n
    tgt = np.outer(p0, p1); lp, np_ = run(True); le, ne = run(False)
    assert tv(le, tgt) < 1e-9
    return tv(lp, tgt), np_, ne

def summ(name, rows):
    t = [r[0] for r in rows]; d = [r[1] - r[2] for r in rows]; rel = [(r[1] - r[2]) / r[2] * 100 for r in rows if r[2] > 0]
    q = lambda xs, f: float(np.quantile(xs, f))
    print(f"  {name}: TV median {st.median(t):.4f} p90 {q(t,.9):.4f} max {max(t):.4f} | accepted gain of the published rule "
          f"median {st.median(d):+.4f} p90 {q(d,.9):+.4f} tokens ({st.median(rel):+.1f}% median, {q(rel,.9):+.1f}% p90)")

if __name__ == "__main__":
    rs = np.random.RandomState(20261117)
    for V in (4, 5, 6):
        print(f"V={V}, 200 instances")
        for name, f in (("PathSpec K=2 D=2", pathspec), ("SCD recycled position", scd), ("PEARL gamma=2 window", pearl)):
            summ(name, [f(V, rs) for _ in range(200)])
        sys.stdout.flush()
