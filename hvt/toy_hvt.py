"""Exact output law of HVT (arXiv 2508.03726v1, Sec. 3.1-3.2) on small toys.

Stdlib only, exact Fractions. One output beam (W = 1), one decoding step.
Arms (stated-rule readings):
  T1  top-k tree, depth 1 (most literal: Stage 1 "top-k tokens at each level"):
      draft nodes = the k most likely tokens under q (deterministic), visited in
      decreasing q; each accepted w.p. min(1, p/q) (Eq. 4); first accepted is
      output (|A| = W stop); if none, sample R ∝ max(0, p - q) (Stage 4).
  S1  sampled tree, depth 1: k i.i.d. draws from q ("beam sampling"), merged
      into tree nodes (duplicates collapse), then as T1.
  C2  single sampled chain, depth 2, Eq. 3/4 cumulative ratio
      min(1, p(x1:k)/q(x1:k)) at each node (tested only if parent accepted);
      rejection at depth j -> residual max(0, p_j - q_j) at that position;
      after a depth-1 rejection token 2 is drawn from p (next step).
Controls (known exact):
  SD   standard speculative sampling (Leviathan et al.), one draft.
  R1   k i.i.d. drafts with recursive residual p' <- norm(max(0, p' - q)).
  C2t  depth-2 chain with per-token ratio min(1, p_j/q_j) (standard SD).
"""
from fractions import Fraction as F
from itertools import product
import random

ZERO_RES = [0]  # count of zero-mass residual fallbacks


def norm(v):
    s = sum(v)
    return [x / s for x in v]


def residual(p, q):
    r = [max(F(0), a - b) for a, b in zip(p, q)]
    if sum(r) == 0:
        ZERO_RES[0] += 1
        return list(p)
    return norm(r)


def tv(a, b):
    return sum(abs(x - y) for x, y in zip(a, b)) / 2


def seq_accept(nodes, p, q):
    """nodes: distinct tokens in visit order. Returns output law."""
    V = len(p)
    out = [F(0)] * V
    reach = F(1)
    for x in nodes:
        a = min(F(1), p[x] / q[x])
        out[x] += reach * a
        reach *= 1 - a
    r = residual(p, q)
    return [o + reach * ri for o, ri in zip(out, r)]


def order_by_q(tokens, q):
    return sorted(tokens, key=lambda x: (-q[x], x))


def arm_T1(p, q, k):
    return seq_accept(order_by_q(range(len(p)), q)[:k], p, q)


def arm_S1(p, q, k):
    V = len(p)
    out = [F(0)] * V
    for drafts in product(range(V), repeat=k):
        w = F(1)
        for d in drafts:
            w *= q[d]
        if w == 0:
            continue
        law = seq_accept(order_by_q(set(drafts), q), p, q)
        out = [o + w * l for o, l in zip(out, law)]
    return out


def arm_R1(p, q, k):
    V = len(p)
    out = [F(0)] * V

    def rec(pp, depth, w):
        nonlocal out
        if w == 0:
            return
        if depth == k:
            out = [o + w * x for o, x in zip(out, pp)]
            return
        for d in range(V):
            if q[d] == 0:
                continue
            a = min(F(1), pp[d] / q[d])
            out[d] += w * q[d] * a
            if a < 1:
                r = [max(F(0), x - y) for x, y in zip(pp, q)]
                rec(norm(r), depth + 1, w * q[d] * (1 - a))
    rec(list(p), 0, F(1))
    return out


def arm_SD(p, q):
    return arm_R1(p, q, 1)


def arm_C2(p1, q1, p2, q2, cumulative=True):
    V = len(p1)
    out = {(i, j): F(0) for i in range(V) for j in range(V)}
    r1 = residual(p1, q1)
    for x1 in range(V):
        for x2 in range(V):
            w = q1[x1] * q2[x1][x2]
            if w == 0:
                continue
            a1 = min(F(1), p1[x1] / q1[x1])
            if cumulative:
                a2 = min(F(1), p1[x1] * p2[x1][x2] / (q1[x1] * q2[x1][x2]))
            else:
                a2 = min(F(1), p2[x1][x2] / q2[x1][x2])
            out[(x1, x2)] += w * a1 * a2
            r2 = residual(p2[x1], q2[x1])
            for y in range(V):
                out[(x1, y)] += w * a1 * (1 - a2) * r2[y]
            for y1 in range(V):
                for y2 in range(V):
                    out[(y1, y2)] += w * (1 - a1) * r1[y1] * p2[y1][y2]
    return out


def joint_p(p1, p2):
    V = len(p1)
    return {(i, j): p1[i] * p2[i][j] for i in range(V) for j in range(V)}


def tvd(a, b):
    return sum(abs(a[k] - b[k]) for k in a) / 2


def rdist(rng, V):
    return norm([F(rng.randint(1, 9)) for _ in range(V)])


def fmt(v):
    return "(" + ", ".join(str(x) for x in v) + ")"


def main():
    print("== Relayed toy: V=2, p=(1/5,4/5), q=(4/5,1/5) ==")
    p = [F(1, 5), F(4, 5)]
    q = [F(4, 5), F(1, 5)]
    for k in (1, 2):
        t = arm_T1(p, q, k)
        print(f"T1 k={k}: out={fmt(t)}  P(a)={t[0]} vs p(a)={p[0]}  TV={tv(t, p)}")
    for k in (1, 2):
        s = arm_S1(p, q, k)
        print(f"S1 k={k}: out={fmt(s)}  TV={tv(s, p)}")
    print(f"SD     : out={fmt(arm_SD(p, q))}  TV={tv(arm_SD(p, q), p)}")
    print(f"R1 k=2 : out={fmt(arm_R1(p, q, 2))}  TV={tv(arm_R1(p, q, 2), p)}")

    rng = random.Random(20261121)
    N = 200
    worst = {}
    nonzero = {}
    for name in ("T1", "S1", "C2", "SD", "R1", "C2t"):
        worst[name] = (F(-1), None)
        nonzero[name] = 0
    for i in range(N):
        V = rng.randint(2, 4)
        k = rng.randint(1, V)
        p = rdist(rng, V)
        q = rdist(rng, V)
        res = {
            "T1": tv(arm_T1(p, q, k), p),
            "S1": tv(arm_S1(p, q, k), p),
            "SD": tv(arm_SD(p, q), p),
            "R1": tv(arm_R1(p, q, k), p),
        }
        V2 = rng.randint(2, 3)
        p1 = rdist(rng, V2)
        q1 = rdist(rng, V2)
        p2 = [rdist(rng, V2) for _ in range(V2)]
        q2 = [rdist(rng, V2) for _ in range(V2)]
        P = joint_p(p1, p2)
        res["C2"] = tvd(arm_C2(p1, q1, p2, q2, True), P)
        res["C2t"] = tvd(arm_C2(p1, q1, p2, q2, False), P)
        cfg = {"T1": (V, k, p, q), "S1": (V, k, p, q), "SD": (V, 1, p, q),
               "R1": (V, k, p, q), "C2": (V2, p1, q1, p2, q2),
               "C2t": (V2, p1, q1, p2, q2)}
        for name, t in res.items():
            if t > 0:
                nonzero[name] += 1
            if t > worst[name][0]:
                worst[name] = (t, cfg[name])
    print(f"\n== {N} seeded random cases (seed 20261121; V 2-4, k 1..V; C2 V 2-3) ==")
    for name in ("T1", "S1", "C2", "SD", "R1", "C2t"):
        t, c = worst[name]
        print(f"{name:4s}: cases TV>0 = {nonzero[name]}/{N}; worst TV = {t} ~ {float(t):.4f}")
        if name in ("T1", "S1", "SD", "R1"):
            V, k, p, q = c
            print(f"      worst at V={V} k={k} p={fmt(p)} q={fmt(q)}")
        else:
            V2, p1, q1, p2, q2 = c
            print(f"      worst at V={V2} p1={fmt(p1)} q1={fmt(q1)}")
            print(f"        p2={[fmt(r) for r in p2]} q2={[fmt(r) for r in q2]}")
    print(f"\nzero-mass residual fallbacks (used p): {ZERO_RES[0]}")


if __name__ == "__main__":
    main()
