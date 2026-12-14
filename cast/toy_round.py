"""Sweep row 1 (CAST, arXiv 2610.00321v2) S3 exact toy: law of the first 3 emitted tokens (AI-prepared).

Setting: vocabulary V, block of L = 2 future positions, target conditionals p(y1), p(y2 | y1), p(y3 | y1, y2) (history
dependent, arbitrary), one-pass drafter marginals q_1, q_2 (NOT path-conditioned, as DFlash). One CAST round emits the
accepted path (<= L tokens) plus one token from the target; the remaining positions up to 3 are completed by plain
autoregressive target sampling (exact), so any bias of the round shows in the 3-token joint law. Exact fractions.

Arms (all on the same tree, except the control):
  target : p(y1) p(y2|y1) p(y3|y1,y2).
  stated : Thm 3 (App. B.1): at each visited node, mu = p_v; draw c from the available-renormalised proposal q~ over
           the retained siblings; accept w.p. min(1, mu(c)/q~(c)); on rejection mu <- norm((mu - q~)_+) over the full
           vocabulary; after all siblings, commit a draw from mu.
  code   : cast_trees @8b646e99. Tree = build_tree (tree.py L29-49): best-first over top-K per position with budget N,
           children of a depth-d node all come from top-K of q_{d+1} (distinct tokens). walk_tree (decode.py L105-119):
           p = target at the node; proposal = drafter marginal of the children's depth (L111-113, draft_temp 1);
           spec_sample_node (decode.py L29-82) re-typed literally: rc/om bookkeeping, CDF draw over available
           children in index order (L53-59), accept a = min(1, rc/qt) (L60-63), residual over avail (L64-70),
           final residual with off-candidate mass scaled from p (L73-82), fallbacks L37-38, L66-68.
  foil   : the failure mode TreeSpark §3.3 names: siblings tried in fixed rank order (no sampled order), each with
           q~ as if sampled; shows the toy can see a bias.
  control: SpecInfer with K i.i.d. drafts (with replacement) from q_d at each node, residual (mu - q_d)_+ : exact.
"""
from fractions import Fraction as Fr
import math
import random
import heapq

ONE, ZERO = Fr(1), Fr(0)


def tv(a, b):
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)) / 2


def norm(v):
    s = sum(v)
    return [x / s for x in v] if s else None


# ---------- tree builder, tree.py L20-49 (ordering uses float log q, as the code) ----------
def block_topk(q, k):
    order = sorted(range(len(q)), key=lambda t: -float(q[t]))  # argsort(-lp, stable)
    return order[:k]


def build_tree(qs, budget, k):
    L = len(qs)
    top_idx = [block_topk(q, k) for q in qs]
    top_lp = [[math.log(float(qs[d][t])) for t in top_idx[d]] for d in range(L)]
    heap, nodes, cnt = [], [], 0
    for r in range(k):
        heapq.heappush(heap, (-top_lp[0][r], 1, -1, r, cnt)); cnt += 1
    while heap and len(nodes) < budget:
        neg, d, parent, r, _ = heapq.heappop(heap)
        me = len(nodes)
        nodes.append((top_idx[d - 1][r], d, parent))
        if d < L:
            for r2 in range(k):
                heapq.heappush(heap, (neg - top_lp[d][r2], d + 1, me, r2, cnt)); cnt += 1
    return nodes


# ---------- node samplers: return {(token, child_slot or None): prob} ----------
def node_code(p, toks, q):
    """spec_sample_node, decode.py L29-82, exact law (coins integrated out)."""
    n = len(toks)
    out = {}

    def add(key, w):
        if w: out[key] = out.get(key, 0) + w

    if n == 0:
        for t, x in enumerate(p): add((t, None), x)
        return out
    pc = [p[t] for t in toks]; qc = [q[t] for t in toks]
    pcs = sum(pc)

    def final(rc, om, w):                     # L73-82
        cur = [x * (om / (1 - pcs) if (1 - pcs) > 0 else 0) for x in p]
        for i, t in enumerate(toks): cur[t] = rc[i]
        cur = [max(x, ZERO) for x in cur]
        s = sum(cur)
        src = p if s <= 0 else [x / s for x in cur]
        for t, x in enumerate(src): add((t, None), w * x)

    def rec(step, rc, om, avail, w):
        if step == n:
            return final(rc, om, w)
        idxs = [i for i in range(n) if avail[i]]
        zq = sum(qc[i] for i in idxs)
        if zq <= 0:
            return final(rc, om, w)
        for chosen in idxs:                   # L53-59: P(chosen) = qc/zq
            pr = qc[chosen] / zq
            if not pr: continue
            qt = qc[chosen] / zq
            a = min(ONE, rc[chosen] / qt) if qt > 0 else ZERO
            add((toks[chosen], chosen), w * pr * a)          # L62-63
            if a == 1: continue
            rc2 = list(rc)
            for i in idxs: rc2[i] = max(ZERO, rc2[i] - qc[i] / zq)   # L64-65
            z = om + sum(rc2)
            if z <= 0:                                        # L66-68
                for t, x in enumerate(p): add((t, None), w * pr * (1 - a) * x)
                continue
            av2 = list(avail); av2[chosen] = False
            rec(step + 1, [x / z for x in rc2], om / z, av2, w * pr * (1 - a))

    rec(0, list(pc), max(ZERO, 1 - pcs), [True] * n, ONE)
    return out


def node_stated(p, toks, q):
    """Thm 3 over the full vocabulary."""
    out = {}

    def add(key, w):
        if w: out[key] = out.get(key, 0) + w

    def rec(mu, avail, w):
        if not avail:
            for t, x in enumerate(mu): add((t, None), w * x)
            return
        zq = sum(q[toks[i]] for i in avail)
        qt = [ZERO] * len(p)
        for i in avail: qt[toks[i]] = q[toks[i]] / zq
        res = norm([max(ZERO, m - x) for m, x in zip(mu, qt)])
        for i in avail:
            c = toks[i]
            a = min(ONE, mu[c] / qt[c])
            add((c, i), w * qt[c] * a)
            if a < 1:
                rec(res, [j for j in avail if j != i], w * qt[c] * (1 - a))

    rec(list(p), list(range(len(toks))), ONE)
    return out


def node_foil(p, toks, q):
    """Fixed rank order, q~ treated as if the sibling had been sampled."""
    out = {}
    mu, avail, w = list(p), list(range(len(toks))), ONE
    while avail:
        zq = sum(q[toks[i]] for i in avail)
        qt = [ZERO] * len(p)
        for i in avail: qt[toks[i]] = q[toks[i]] / zq
        i = avail[0]; c = toks[i]
        a = min(ONE, mu[c] / qt[c])
        if a: out[(c, i)] = out.get((c, i), 0) + w * a
        w *= (1 - a)
        if not w: return out
        mu = norm([max(ZERO, m - x) for m, x in zip(mu, qt)])
        avail = avail[1:]
    for t, x in enumerate(mu):
        if x: out[(t, None)] = out.get((t, None), 0) + w * x
    return out


# ---------- walk over the deterministic tree (walk_tree, decode.py L105-119) ----------
def round_law(nodes, P, qs, sampler):
    children = {i: [] for i in range(-1, len(nodes))}
    for i, (tok, d, par) in enumerate(nodes): children[par].append(i)
    out = {}

    def rec(cur, prefix, w):
        p = P(prefix)
        kids = children[cur]
        if not kids:                                     # L109-110
            for t, x in enumerate(p):
                if x: out[prefix + (t,)] = out.get(prefix + (t,), 0) + w * x
            return
        depth = nodes[kids[0]][1]                       # L111
        toks = [nodes[c][0] for c in kids]
        for (t, j), x in sampler(p, toks, qs[depth - 1]).items():
            if j is None:
                out[prefix + (t,)] = out.get(prefix + (t,), 0) + w * x
            else:
                rec(kids[j], prefix + (t,), w * x)

    rec(-1, (), ONE)
    return out


def control_law(P, qs, K):
    """SpecInfer, K i.i.d. drafts per node from q_d, residual (mu - q_d)_+, depth L."""
    out = {}
    L = len(qs)

    def node(mu, q, k, w, prefix, depth):
        if k == 0:
            for t, x in enumerate(mu):
                if x: out[prefix + (t,)] = out.get(prefix + (t,), 0) + w * x
            return
        res = norm([max(ZERO, m - x) for m, x in zip(mu, q)])
        for c, qc in enumerate(q):
            if not qc: continue
            a = min(ONE, mu[c] / qc)
            if a: visit(prefix + (c,), w * qc * a, depth + 1)
            if a < 1: node(res, q, k - 1, w * qc * (1 - a), prefix, depth)
        if res is None: return

    def visit(prefix, w, depth):
        p = P(prefix)
        if depth == L:
            for t, x in enumerate(p):
                if x: out[prefix + (t,)] = out.get(prefix + (t,), 0) + w * x
            return
        node(list(p), qs[depth], K, w, prefix, depth)

    visit((), ONE, 0)
    return out


def complete(law, P, n=3):
    out = {}

    def rec(s, w):
        if len(s) == n:
            out[s] = out.get(s, 0) + w; return
        for t, x in enumerate(P(s)):
            if x: rec(s + (t,), w * x)

    for s, w in law.items(): rec(s, w)
    return out


def rand_law(rng, n):
    w = [rng.randint(1, 9) for _ in range(n)]
    return [Fr(x, sum(w)) for x in w]


def make_case(rng, V):
    tab = {}

    def P(prefix):
        if prefix not in tab: tab[prefix] = rand_law(rng, V)
        return tab[prefix]
    qs = [rand_law(rng, V), rand_law(rng, V)]
    return P, qs


def run_case(P, qs, budget, K):
    nodes = build_tree(qs, budget, K)
    T = complete({(): ONE}, P)
    res = {}
    for name, s in (("stated", node_stated), ("code", node_code), ("foil", node_foil)):
        law = round_law(nodes, P, qs, s)
        assert sum(law.values()) == 1, name
        res[name] = tv(complete(law, P), T)
    res["control"] = tv(complete(control_law(P, qs, K), P), T)
    return res, nodes


if __name__ == "__main__":
    rng = random.Random(1)
    V = 4
    P, qs = make_case(rng, V)
    print("fixed case: q_1 =", [str(x) for x in qs[0]], " q_2 =", [str(x) for x in qs[1]])
    for K, budget in ((2, 2), (2, 4), (3, 3), (3, 6), (3, 12)):
        r, nodes = run_case(P, qs, budget, K)
        print(f"  K={K} N={budget:2d} tree={[(t, d, p) for t, d, p in nodes]}")
        print("     TV to target: " + "  ".join(f"{k} {float(v):.6f}" + (" (exact 0)" if v == 0 else "")
                                             for k, v in r.items()))
    worst = {}
    nz = {k: 0 for k in ("stated", "code", "foil", "control")}
    for _ in range(200):
        V = rng.choice((3, 4))
        P, qs = make_case(rng, V)
        K = rng.choice((2, 3)); budget = rng.randint(1, K + K * K)
        r, _ = run_case(P, qs, budget, K)
        for k, v in r.items():
            worst[k] = max(worst.get(k, 0), v); nz[k] += v != 0
    print("200 random cases (V in {3,4}, K in {2,3}, N in 1..K+K^2): max TV " +
          "  ".join(f"{k} {float(v):.6f} (nonzero in {nz[k]})" for k, v in worst.items()))
