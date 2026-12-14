"""Sweep row 5 (TreeSpark, arXiv 2609.22098v1) S3 exact toy: law of the first 3 emitted tokens (AI-prepared).

Setting: vocabulary V, block depth B = 2, a Markov drafter q(. | child depth, parent token) (stand-in for
softmax(U_d + B(x_p)), tree.py L81-82 / L138-142), sampling temperature T = 1 so q0 = qT (L142), arbitrary
history-dependent target p(. | prefix). One round emits the accepted path plus one target token; positions up to 3 are
completed by exact target AR sampling, so any round bias shows in the 3-token joint law. Exact fractions; heap
priorities use the code's own float formulas (log_phat with the shipped Platt constants, L51-58).

Arms:
  target : p(y1) p(y2|y1) p(y3|y1,y2).
  code   : treespark @3894bcca. expand() sampling branch (tree.py L112-204) re-typed: per-parent K draws without
           replacement from qT (L143), lazily batched parent prep (L180-187), admissible pre-draw slot bound from the
           best undrawn top-9 q0 (L156-161, L163-173), theta stop (L178-179), node cap (L176), sibling re-push
           (L203-204), child survival from the drawn token's q0 (L199). The draw values are integrated out exactly at
           the moment the code first reads them (toks[j], L192); a batched pre-draw that is never read does not
           change the law. Verification: _walk_recompute (L221-272): children in index (= draw) order, qm = qT
           conditional with earlier siblings zeroed, accept w.p. min(1, p_cur(x)/qx), residual
           norm((p_cur - qm/mass)_+), fallback L262-263, bonus from p_cur. Engine path (engine.py L249-254,
           L308-311) calls the same two functions.
  stated : Prop. 1 / Eq. 2 on a NON-adaptive full K-ary tree of depth B (no theta, no cap): same draws and walk.
  peek   : FOIL. The code path with one change that Prop. 1 forbids: a drawn sibling whose own q0 < 0.25 is discarded
           (not materialised). Shows the toy can see a value-dependent shape bias.
  foil   : the paper's own control (§3.3, Table 9): deterministic top-K children + naive rejection with the full q,
           residual (p - q)_+ (tree_speculative.walk_tree L100-113 fed q instead of the without-replacement q).
  control: tree_speculative.py at T > 0: K i.i.d. draws WITH replacement per node (L39-43), full K-ary tree,
           walk_tree L100-113 with residual (p - q)_+ : SpecInfer, exact.
"""
from fractions import Fraction as Fr
import heapq
import math
import random

ONE, ZERO = Fr(1), Fr(0)
PLATT_A, PLATT_B = 0.6684, -0.4587


def log_phat(logq, a=PLATT_A, b=PLATT_B):                      # tree.py L54-58
    logit_q = logq - math.log1p(-min(math.exp(logq), 1 - 1e-9))
    z = a * logit_q + b
    return -math.log1p(math.exp(-z)) if z > -30 else z


def tv(a, b):
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)) / 2


def norm(v):
    s = sum(v)
    return [x / s for x in v] if s else None


# ------------------------------------------------------------------ expand(), sampling branch
def expand_law(cond, anchor, B, K, node_cap, theta, V, peek=None):
    """Yield (tokens, parents, depths, prob) over all trees expand() can return."""
    trees = []

    def q_of(p_depth, ptok):          # prep uses U[p_depth] + bias(ptok): the child-depth conditional
        return cond[(p_depth + 1, ptok)]

    def top9(q):
        return sorted(range(V), key=lambda t: -float(q[t]))[:9]

    def run(st, w):
        # st: dict of mutable pieces; copied on every branch
        heap = st["heap"]
        while heap and len(st["tokens"]) < node_cap:
            neg, _, p_idx, p_depth = heapq.heappop(heap)
            if theta > 0.0 and math.exp(-neg) < theta:
                break
            if p_idx not in st["pdata"]:                        # L180-187
                pending = {p_idx: p_depth}
                for _nb, _t, qi, qd in heap:
                    if qi not in st["pdata"] and qi not in pending:
                        pending[qi] = qd
                for pi, pd in pending.items():
                    q = q_of(pd, st["node_tok"][pi])
                    st["pdata"][pi] = {"q": q, "toks": [], "t9": top9(q), "drawn": set()}
                push_slot(st, p_idx, p_depth)
                continue
            d = st["pdata"][p_idx]
            j = st["n_drawn"].get(p_idx, 0)
            if j >= K:
                continue
            if len(d["toks"]) <= j:                              # first read of draw j: integrate it out
                q = d["q"]; rem = [t for t in range(V) if t not in d["toks"]]
                mass = sum(q[t] for t in rem)
                for t in rem:
                    if not q[t]: continue
                    st2 = clone(st)
                    st2["pdata"][p_idx]["toks"].append(t)
                    heapq.heappush(st2["heap"], (neg, _, p_idx, p_depth))   # re-insert the popped slot
                    run(st2, w * q[t] / mass)
                return
            tok = d["toks"][j]
            if peek is not None and float(d["q"][tok]) < peek:   # FOIL ONLY: discard a draw by its own value
                d["drawn"].add(tok); st["n_drawn"][p_idx] = j + 1
                if j + 1 < K: push_slot(st, p_idx, p_depth)
                continue
            child_depth = p_depth + 1
            st["tokens"].append(tok); st["parents"].append(p_idx); st["depths"].append(child_depth)
            idx = len(st["tokens"]) - 1
            st["node_tok"][idx] = tok
            st["log_surv"][idx] = st["log_surv"][p_idx] + log_phat(math.log(max(float(d["q"][tok]), 1e-12)))
            d["drawn"].add(tok)
            st["n_drawn"][p_idx] = j + 1
            push_slot(st, idx, child_depth)
            if st["n_drawn"][p_idx] < K:
                push_slot(st, p_idx, p_depth)
        trees.append((tuple(st["tokens"]), tuple(st["parents"]), tuple(st["depths"]), w))

    def push_slot(st, parent_idx, parent_depth):                  # L163-173
        if parent_depth + 1 > B:
            return
        if parent_idx in st["pdata"]:
            d = st["pdata"][parent_idx]
            top = 0.0
            for t in d["t9"]:
                if t not in d["drawn"]:
                    top = float(d["q"][t]); break
            b = st["log_surv"][parent_idx] + (log_phat(math.log(max(top, 1e-12))) if top > 0 else -1e9)
        else:
            b = st["log_surv"][parent_idx]
        heapq.heappush(st["heap"], (-b, st["tick"][0], parent_idx, parent_depth))
        st["tick"][0] += 1

    def clone(st):
        return {"tokens": list(st["tokens"]), "parents": list(st["parents"]), "depths": list(st["depths"]),
                "node_tok": dict(st["node_tok"]), "log_surv": dict(st["log_surv"]),
                "pdata": {k: {"q": v["q"], "toks": list(v["toks"]), "t9": v["t9"], "drawn": set(v["drawn"])}
                          for k, v in st["pdata"].items()},
                "n_drawn": dict(st["n_drawn"]), "heap": list(st["heap"]), "tick": [st["tick"][0]]}

    st = {"tokens": [], "parents": [], "depths": [], "node_tok": {-1: anchor}, "log_surv": {-1: 0.0},
          "pdata": {}, "n_drawn": {}, "heap": [], "tick": [0]}
    push_slot(st, -1, 0)
    run(st, ONE)
    agg = {}
    for t, p, dd, w in trees:
        agg[(t, p, dd)] = agg.get((t, p, dd), 0) + w
    assert sum(agg.values()) == 1
    return agg


def full_tree_walk(P, cond, anchor, B, K, V, replacement):
    """Non-adaptive full K-ary tree of depth B, draws per parent w/o (stated: Eq. 2 + recursive rejection with the
    renormalised q) or with (control: SpecInfer, residual (p - q)_+) replacement. Subtrees of distinct nodes use
    independent draws, so the walk law is computed node by node (a visited child's subtree is drawn fresh)."""
    out = {}

    def add(s, w):
        if w: out[s] = out.get(s, 0) + w

    def visit(prefix, ptok, depth, w):
        p = list(P(prefix))
        if depth == B:
            for t, x in enumerate(p): add(prefix + (t,), w * x)
            return
        q = cond[(depth + 1, ptok)]
        for seq, ws in draws(q, K, V, replacement):
            p_cur, qm, wr = p, list(q), w * ws
            for x in seq:
                if replacement:
                    prop = q
                else:
                    mass = sum(qm); prop = [y / mass for y in qm]
                a = min(ONE, p_cur[x] / prop[x])
                if a: visit(prefix + (x,), x, depth + 1, wr * a)
                if a == 1: wr = ZERO; break
                r = [max(ZERO, u - v) for u, v in zip(p_cur, prop)]
                p_cur = norm(r); wr *= (1 - a)
                if not replacement: qm[x] = ZERO
            if wr:
                for t, x in enumerate(p_cur): add(prefix + (t,), wr * x)

    visit((), anchor, 0, ONE)
    assert sum(out.values()) == 1
    return out


def draws(q, K, V, replacement):
    res = []

    def rec(seq, w):
        if len(seq) == K:
            res.append((tuple(seq), w)); return
        rem = list(range(V)) if replacement else [t for t in range(V) if t not in seq]
        mass = sum(q[t] for t in rem)
        for t in rem:
            if q[t]: rec(seq + [t], w * q[t] / mass)

    rec([], ONE)
    return res


# ------------------------------------------------------------------ verification walks
def walk_recompute(tree, P, cond, anchor):                       # tree.py L221-272
    tokens, parents, depths = tree
    kids = {}
    for i, p in enumerate(parents): kids.setdefault(p, []).append(i)
    out = {}

    def add(s, w):
        if w: out[s] = out.get(s, 0) + w

    def visit(cur, prefix, w):
        p_cur = list(P(prefix))
        children = kids.get(cur, [])
        if not children:
            for t, x in enumerate(p_cur): add(prefix + (t,), w * x)
            return
        child_depth = 1 if cur == -1 else depths[cur] + 1
        parent_tok = anchor if cur == -1 else tokens[cur]
        qm = list(cond[(child_depth, parent_tok)])

        def step(i, p_cur, qm, w):
            if i == len(children):
                for t, x in enumerate(p_cur): add(prefix + (t,), w * x)
                return
            child = children[i]; x = tokens[child]
            mass = sum(qm)
            qx = qm[x] / mass if mass > 0 else ZERO
            a = min(ONE, p_cur[x] / qx) if qx > 0 else ZERO
            if a: visit(child, prefix + (x,), w * a)
            if a == 1: return
            proposal = [y / mass for y in qm]
            r = [max(ZERO, u - v) for u, v in zip(p_cur, proposal)]
            s = sum(r)
            p2 = proposal if s <= 0 else [y / s for y in r]
            qm2 = list(qm); qm2[x] = ZERO
            step(i + 1, p2, qm2, w * (1 - a))

        step(0, p_cur, qm, w)

    visit(-1, (), ONE)
    return out


def walk_naive(tree, P, cond, anchor):
    """tree_speculative.walk_tree L100-113 with stored q = the node's full conditional (no renormalisation)."""
    tokens, parents, depths = tree
    kids = {}
    for i, p in enumerate(parents): kids.setdefault(p, []).append(i)
    out = {}

    def add(s, w):
        if w: out[s] = out.get(s, 0) + w

    def visit(cur, prefix, w):
        p = list(P(prefix))
        children = kids.get(cur, [])
        if not children:
            for t, x in enumerate(p): add(prefix + (t,), w * x)
            return
        child_depth = 1 if cur == -1 else depths[cur] + 1
        q = cond[(child_depth, anchor if cur == -1 else tokens[cur])]

        def step(i, p_cur, w):
            if i == len(children):
                for t, x in enumerate(p_cur): add(prefix + (t,), w * x)
                return
            x = tokens[children[i]]
            a = min(ONE, p_cur[x] / q[x])
            if a: visit(children[i], prefix + (x,), w * a)
            if a < 1:
                step(i + 1, norm([max(ZERO, u - v) for u, v in zip(p_cur, q)]), w * (1 - a))

        step(0, p, w)

    visit(-1, (), ONE)
    return out


def topk_tree(cond, anchor, B, K, V):
    tokens, parents, depths = [], [], []
    frontier = [-1]
    for depth in range(1, B + 1):
        nf = []
        for parent in frontier:
            q = cond[(depth, anchor if parent == -1 else tokens[parent])]
            for t in sorted(range(V), key=lambda t: -q[t])[:K]:
                tokens.append(t); parents.append(parent); depths.append(depth); nf.append(len(tokens) - 1)
        frontier = nf
    return {(tuple(tokens), tuple(parents), tuple(depths)): ONE}


def mix(tree_law, walker, P, cond, anchor):
    out = {}
    for tree, w in tree_law.items():
        for s, x in walker(tree, P, cond, anchor).items():
            out[s] = out.get(s, 0) + w * x
    assert sum(out.values()) == 1
    return out


def complete(law, P, n=3):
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


def make_case(rng, V, B=2):
    tab = {}

    def P(prefix):
        if prefix not in tab: tab[prefix] = rand_law(rng, V, zero_ok=True)
        return tab[prefix]
    cond = {(d, t): rand_law(rng, V) for d in range(1, B + 1) for t in range(V)}
    return P, cond


def run_case(P, cond, V, K, cap, theta, anchor=0, B=2):
    T = complete({(): ONE}, P)
    r = {}
    r["code"] = tv(complete(mix(expand_law(cond, anchor, B, K, cap, theta, V), walk_recompute, P, cond, anchor), P), T)
    r["stated"] = tv(complete(full_tree_walk(P, cond, anchor, B, K, V, False), P), T)
    r["peek"] = tv(complete(mix(expand_law(cond, anchor, B, K, cap, theta, V, peek=0.25), walk_recompute, P, cond, anchor), P), T)
    r["foil"] = tv(complete(mix(topk_tree(cond, anchor, B, K, V), walk_naive, P, cond, anchor), P), T)
    r["control"] = tv(complete(full_tree_walk(P, cond, anchor, B, K, V, True), P), T)
    return r


if __name__ == "__main__":
    rng = random.Random(5)
    V = 4
    P, cond = make_case(rng, V)
    for K, cap, theta in ((2, 3, 0.0), (2, 6, 0.0), (3, 4, 0.0), (3, 4, 0.3), (2, 5, 0.15), (3, 8, 0.05)):
        n_trees = len(expand_law(cond, 0, 2, K, cap, theta, V))
        r = run_case(P, cond, V, K, cap, theta)
        print(f"K={K} cap={cap:2d} theta={theta:.2f} ({n_trees} distinct code trees): TV to target " +
              "  ".join(f"{k} {float(v):.6f}" + (" (exact 0)" if v == 0 else "") for k, v in r.items()))
    worst, nz = {}, {}
    for _ in range(200):
        V = rng.choice((3, 4))
        P, cond = make_case(rng, V)
        K = rng.choice((2, 3)); cap = rng.randint(1, 6); theta = rng.choice((0.0, 0.05, 0.15, 0.3, 0.5))
        r = run_case(P, cond, V, K, cap, theta)
        for k, v in r.items():
            worst[k] = max(worst.get(k, 0), v); nz[k] = nz.get(k, 0) + (v != 0)
    print("200 random cases (V in {3,4}, K in {2,3}, cap 1..6, theta in {0,.05,.15,.3,.5}, target zeros allowed): "
          "max TV " + "  ".join(f"{k} {float(v):.6f} (nonzero in {nz[k]})" for k, v in worst.items()))
