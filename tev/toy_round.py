"""Sweep row 6 (TEV, arXiv 2610.11750v1) S3 exact toy: law of the first 3 emitted tokens (AI-prepared).

Setting: vocabulary V, drafter horizon L = 2, one-pass drafter marginals q_1, q_2 (DFlash, not path-conditioned),
arbitrary history-dependent target p(. | prefix). One round emits the accepted path plus a bonus token; positions up to
3 are completed by exact target AR sampling. Exact fractions; the tree builder orders by the code's float log-probs.

Arms (same realised tree for target / stated / code / foil):
  target : p(y1) p(y2|y1) p(y3|y1,y2).
  stated : Alg. 1 (App. B): P(r) = 1, rho(v) = 1 - sum_children p_v(x_u), w(v) = P(v) rho(v); draw V ~ w over all
           nodes, then Y ~ p_V at a leaf, else p_res_V (Eq. 7).
  code   : TEV/ddtree/ddtree.py @67af1563. Tree: build_ddtree_tree L146-191 (DDTree best-first over top-k of each
           position's marginal, sibling = next rank of the same position, so sibling tokens are distinct; deterministic
           given the drafter logits). Verification: tev_prepare L322-341 (edge prob = softmax(parent row / T) at the
           child token; one uniform per walk step), tev_finalize L389-418 (pathwise walk: child i w.p. p_i / total,
           exit w.p. rho / total, total = sum p_i + max(0, 1 - sum p_i)), tev_sample_bonus L449-455 (Gumbel-max on
           the exit row with the exit node's child tokens masked = a draw from p_res; leaf: from p_V). T = 1.
  foil   : the code path with the bonus mask removed (bonus ~ p_V even at an internal exit). Shows the toy's power.
  control: SpecInfer with K i.i.d. drafts per node from q_d, residual (p - q_d)_+ : exact.
"""
from fractions import Fraction as Fr
import heapq
import math
import random

ONE, ZERO = Fr(1), Fr(0)


def tv(a, b):
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)) / 2


def norm(v):
    s = sum(v)
    return [x / s for x in v] if s else None


def build_ddtree_tree(qs, budget):                              # L146-191
    V = len(qs[0])
    topk = min(budget, V)
    depth_limit = len(qs)
    order = [sorted(range(V), key=lambda t: -float(q[t]))[:topk] for q in qs]
    lp = [[math.log(float(qs[d][t])) for t in order[d]] for d in range(depth_limit)]
    first = lp[0][0]
    heap = [(-first, (0,), 0, 1, 0, first)]
    tokens, depths, parents, child_maps = [], [], [-1], [dict()]
    while heap and len(tokens) < budget:
        _, ranks, parent_index, depth, rank, logw = heapq.heappop(heap)
        token_id = order[depth - 1][rank]
        cur = len(tokens) + 1
        tokens.append(token_id); depths.append(depth); parents.append(parent_index)
        child_maps.append(dict())
        child_maps[parent_index][token_id] = cur
        if rank + 1 < topk:
            sl = logw - lp[depth - 1][rank] + lp[depth - 1][rank + 1]
            heapq.heappush(heap, (-sl, ranks[:-1] + (rank + 1,), parent_index, depth, rank + 1, sl))
        if depth < depth_limit:
            cl = logw + lp[depth][0]
            heapq.heappush(heap, (-cl, ranks + (0,), cur, depth + 1, 0, cl))
    return tokens, depths, parents, child_maps


def prefixes(tokens, parents):
    pre = {0: ()}
    for i in range(1, len(parents)):
        pre[i] = pre[parents[i]] + (tokens[i - 1],)
    return pre


def stated_law(tree, P):
    tokens, depths, parents, child_maps = tree
    pre = prefixes(tokens, parents)
    Pv = {0: ONE}
    out = {}
    for v in range(len(parents)):                               # parents precede children (pop order)
        p = P(pre[v])
        kids = child_maps[v]
        rho = 1 - sum(p[t] for t in kids)
        for t, u in kids.items(): Pv[u] = Pv[v] * p[t]
        w = Pv[v] * rho
        if not w: continue
        res = p if not kids else [x / rho if t not in kids else ZERO for t, x in enumerate(p)]
        for t, x in enumerate(res):
            if x: out[pre[v] + (t,)] = out.get(pre[v] + (t,), 0) + w * x
    return out


def code_law(tree, P, mask=True):
    tokens, depths, parents, child_maps = tree
    out = {}

    def walk(cur, prefix, w):
        p = P(prefix)
        cm = child_maps[cur]
        if cm:
            nodes = list(cm.values())
            eps = [p[tokens[c - 1]] for c in nodes]
            tot_child = sum(eps)
            rho = max(ZERO, 1 - tot_child)
            total = tot_child + rho
            for c, e in zip(nodes, eps):
                if e: walk(c, prefix + (tokens[c - 1],), w * e / total)
            w = w * rho / total
            if not w: return
        # bonus: Gumbel-max on the exit row, exit node's children masked (L450-455)
        covered = set(cm) if (cm and mask) else set()
        res = norm([ZERO if t in covered else x for t, x in enumerate(p)])
        for t, x in enumerate(res):
            if x: out[prefix + (t,)] = out.get(prefix + (t,), 0) + w * x

    walk(0, (), ONE)
    return out


def control_law(P, qs, K):
    out = {}
    L = len(qs)

    def add(s, w):
        if w: out[s] = out.get(s, 0) + w

    def node(mu, q, k, w, prefix, depth):
        if k == 0:
            for t, x in enumerate(mu): add(prefix + (t,), w * x)
            return
        res = norm([max(ZERO, m - x) for m, x in zip(mu, q)])
        for c, qc in enumerate(q):
            a = min(ONE, mu[c] / qc)
            if a: visit(prefix + (c,), w * qc * a, depth + 1)
            if a < 1: node(res, q, k - 1, w * qc * (1 - a), prefix, depth)

    def visit(prefix, w, depth):
        p = P(prefix)
        if depth == L:
            for t, x in enumerate(p): add(prefix + (t,), w * x)
            return
        node(list(p), qs[depth], K, w, prefix, depth)

    visit((), ONE, 0)
    return out


def complete(law, P, n=3):
    assert sum(law.values()) == 1
    out = {}

    def rec(s, w):
        if len(s) >= n:
            out[s[:n]] = out.get(s[:n], 0) + w; return
        for t, x in enumerate(P(s)):
            if x: rec(s + (t,), w * x)

    for s, w in law.items(): rec(s, w)
    return out


def rand_law(rng, n, zero_ok=False):
    w = [rng.randint(0 if zero_ok else 1, 9) for _ in range(n)]
    if not sum(w): w[0] = 1
    return [Fr(x, sum(w)) for x in w]


def make_case(rng, V):
    tab = {}

    def P(prefix):
        if prefix not in tab: tab[prefix] = rand_law(rng, V, zero_ok=True)
        return tab[prefix]
    return P, [rand_law(rng, V), rand_law(rng, V)]


def run_case(P, qs, budget, K=2):
    tree = build_ddtree_tree(qs, budget)
    T = complete({(): ONE}, P)
    r = {"stated": tv(complete(stated_law(tree, P), P), T),
         "code": tv(complete(code_law(tree, P), P), T),
         "foil": tv(complete(code_law(tree, P, mask=False), P), T),
         "control": tv(complete(control_law(P, qs, K), P), T)}
    return r, tree


if __name__ == "__main__":
    rng = random.Random(6)
    P, qs = make_case(rng, 4)
    print("fixed case: q_1 =", [str(x) for x in qs[0]], " q_2 =", [str(x) for x in qs[1]])
    for budget in (1, 2, 3, 5, 8):
        r, tree = run_case(P, qs, budget)
        print(f"  budget={budget}: tokens={tree[0]} parents={tree[2][1:]}  TV to target " +
              "  ".join(f"{k} {float(v):.6f}" + (" (exact 0)" if v == 0 else "") for k, v in r.items()))
    worst, nz = {}, {}
    for _ in range(200):
        V = rng.choice((3, 4, 5))
        P, qs = make_case(rng, V)
        r, _ = run_case(P, qs, rng.randint(1, 10), rng.choice((1, 2, 3)))
        for k, v in r.items():
            worst[k] = max(worst.get(k, 0), v); nz[k] = nz.get(k, 0) + (v != 0)
    print("200 random cases (V in {3,4,5}, budget 1..10, target zeros allowed): max TV " +
          "  ".join(f"{k} {float(v):.6f} (nonzero in {nz[k]})" for k, v in worst.items()))
