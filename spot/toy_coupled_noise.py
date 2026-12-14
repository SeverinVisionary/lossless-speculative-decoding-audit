"""SPOT (arXiv 2610.22543v2) S3 exact toy: one diffusion block, single unmasking, T = 1 (AI-prepared).

Target model: an explicit joint law J over {0,1}^L (L = 2 or 3); the conditional at masked slot s in state x is
p_s(v | x) = J(x_s = v | committed slots of x).  Exact fractions throughout.

Vocabulary 2 makes the shared Gumbel row exactly representable: with Gumbel rows (G0, G1), argmax(log p0 + G0,
log p1 + G1) = 0  iff  U < p0, where U = 1 - sigmoid(G0 - G1) ~ Uniform(0,1).  So one Gumbel row per absolute
position is one uniform U_s, and reusing the row for a new conditional p' is the monotone coupling 1{U_s < p'_s(0)}.
Laws under a fixed table are integrals over the unit cube, computed exactly on the grid of breakpoints.

Arms
  A   target, paper rule (S4.1, App. A.1): s*(x) = argmax_s max_v p_s(v|x) (noise-free, lowest index on ties);
      token ~ p_{s*}; fresh randomness.
  A_G paper rule with ONE shared table (Prop. 2): s* as in A, token 1{U_{s*} < p_{s*}(0)}.  State-equality
      speculation equals this draft-free orbit for every table (checked below with a coupled chain drafter).
  C   code path, spot/decode.py @d2822a78: select_commit L309-320 with unmasking="single" ranks slots by
      conf_s = p_s(t_s) of the SAMPLED token t_s = argmax(log p_s + G_s) (commit_view L188-199,
      sampling.perturbed_scores L39-50), argmax first index (L315); G is ONE table per sample
      (CoupledNoise L23-36, built once in generate L486-491, rows reused every round via noise_blk L536, L846).
  B   the code's own rule with FRESH noise each round (the law sampling.commit_law L65-103 calls "independent
      sampling semantics"; the low-confidence sampler of Fast-dLLM/SDAR).  Control for C's rule.
Speculation arm (match, any drafter) is checked to equal its own draft-free orbit cell by cell for A_G and C.
"""
from fractions import Fraction as Fr
from itertools import product
import random

ONE = Fr(1)
M = None  # mask


_MEMO = {}


def cond(J, L, x, s):
    """p_s(0 | x) under joint J (dict over tuples); memoised per joint."""
    key = (id(J), x, s)
    if key not in _MEMO:
        _MEMO[key] = _cond(J, L, x, s)
    return _MEMO[key]


def _cond(J, L, x, s):
    num = den = Fr(0)
    for y, w in J.items():
        if all(x[i] is M or x[i] == y[i] for i in range(L)):
            den += w
            if y[s] == 0:
                num += w
    return num / den


def masked(x):
    return [i for i, v in enumerate(x) if v is M]


def put(x, s, v):
    y = list(x); y[s] = v; return tuple(y)


def tv(a, b):
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)) / 2


# ---- rules: return slot to commit given state and the round's token draws t (dict slot->token) ----------------
def slot_paper(J, L, x, t):
    best, bs = None, None
    for s in masked(x):
        p0 = cond(J, L, x, s); c = max(p0, 1 - p0)
        if best is None or c > best:
            best, bs = c, s
    return bs


def slot_code(J, L, x, t):
    best, bs = None, None
    for s in masked(x):
        p0 = cond(J, L, x, s); c = p0 if t[s] == 0 else 1 - p0
        if best is None or c > best:  # strict: first index wins ties (torch.argmax)
            best, bs = c, s
    return bs


# ---- fresh-noise laws (A, B) ------------------------------------------------------------------------------------
def fresh_law(J, L, rule, x=None):
    x = tuple([M] * L) if x is None else x
    ms = masked(x)
    if not ms:
        return {x: ONE}
    out = {}
    for toks in product((0, 1), repeat=len(ms)):
        w = ONE
        for s, v in zip(ms, toks):
            p0 = cond(J, L, x, s); w *= p0 if v == 0 else 1 - p0
        if w == 0:
            continue
        t = dict(zip(ms, toks)); s = rule(J, L, x, t)
        for y, w2 in fresh_law(J, L, rule, put(x, s, t[s])).items():
            out[y] = out.get(y, 0) + w * w2
    return out


# ---- fixed-table orbit (A_G, C) and speculation -----------------------------------------------------------------
def draws(J, L, x, U):
    return {s: (0 if U[s] < cond(J, L, x, s) else 1) for s in masked(x)}


def phi(J, L, rule, x, U):
    t = draws(J, L, x, U); s = rule(J, L, x, t); return put(x, s, t[s])


def orbit(J, L, rule, U):
    x = tuple([M] * L)
    while masked(x):
        x = phi(J, L, rule, x, U)
    return x


def speculate(J, L, rule, U, depth):
    """Coupled chain drafter (stale conditionals of the round's root, same noise rows, drafter ranks by stale max-prob)
    + state-equality verifier (paper App. A.1; decode.py L997-1000)."""
    x = tuple([M] * L)
    while masked(x):
        stale = {s: cond(J, L, x, s) for s in masked(x)}
        chain, y = [], x
        for _ in range(depth):
            ms = masked(y)
            if not ms:
                break
            s = max(ms, key=lambda i: (max(stale[i], 1 - stale[i]), -i))
            y = put(y, s, 0 if U[s] < stale[s] else 1); chain.append(y)
        # verify: commit target successor, accept drafted state iff equal, continue
        while True:
            x = phi(J, L, rule, x, U)
            if not masked(x) or not chain or chain[0] != x:
                break
            chain.pop(0)
    return x


def fixed_law(J, L, rule, check_spec=True):
    cuts = []
    for s in range(L):
        bp = {Fr(0), ONE}
        for x in product((M, 0, 1), repeat=L):
            if x[s] is M:
                bp.add(cond(J, L, x, s))
        cuts.append(sorted(bp))
    out = {}
    for cell in product(*[range(len(c) - 1) for c in cuts]):
        w = ONE; U = []
        for s, k in enumerate(cell):
            lo, hi = cuts[s][k], cuts[s][k + 1]; w *= hi - lo; U.append((lo + hi) / 2)
        if w == 0:
            continue
        y = orbit(J, L, rule, U)
        if check_spec:
            for d in (1, 2, 3):
                assert speculate(J, L, rule, U, d) == y
        out[y] = out.get(y, 0) + w
    return out


def report(J, L, label, check_spec=True):
    _MEMO.clear()  # memo is keyed by id(J); ids are reused after a joint is freed
    A =fresh_law(J, L, slot_paper); B = fresh_law(J, L, slot_code)
    AG = fixed_law(J, L, slot_paper, check_spec); C = fixed_law(J, L, slot_code, check_spec)
    T = {y: w for y, w in J.items() if w}
    assert sum(A.values()) == sum(B.values()) == sum(AG.values()) == sum(C.values()) == 1
    return {"label": label, "TV(A,J)": tv(A, T), "TV(A_G,A)": tv(AG, A), "TV(C,A)": tv(C, A), "TV(C,B)": tv(C, B),
            "TV(B,A)": tv(B, A)}


def fmt(r):
    return (f"{r['label']}: TV(A,J)={r['TV(A,J)']}  TV(A_G,A)={r['TV(A_G,A)']}  "
            f"TV(code C, paper target A)={r['TV(C,A)']} ({float(r['TV(C,A)']):.4f})  "
            f"TV(code C, fresh-noise code rule B)={r['TV(C,B)']} ({float(r['TV(C,B)']):.4f})  "
            f"TV(B,A)={float(r['TV(B,A)']):.4f}")


if __name__ == "__main__":
    J1 = {(0, 0): Fr(1, 2), (0, 1): Fr(1, 10), (1, 0): Fr(1, 10), (1, 1): Fr(3, 10)}
    print(fmt(report(J1, 2, "case 1, L=2, correlated")))
    J2 = {(0, 0): Fr(49, 100), (0, 1): Fr(21, 100), (1, 0): Fr(21, 100), (1, 1): Fr(9, 100)}
    print(fmt(report(J2, 2, "case 2, L=2, independent 0.7/0.3")))
    J3 = {y: Fr(w, 36) for y, w in zip(product((0, 1), repeat=3), (9, 1, 2, 6, 3, 5, 4, 6))}
    print(fmt(report(J3, 3, "case 3, L=3")))
    rng = random.Random(7); worst = {}; n_ag = 0; N2, N3 = 200, 30
    for i in range(N2 + N3):
        L = 2 if i < N2 else 3
        w = [rng.randint(1, 9) for _ in range(2 ** L)]; tot = sum(w)
        J = {y: Fr(a, tot) for y, a in zip(product((0, 1), repeat=L), w)}
        r = report(J, L, "", check_spec=(i < 40))
        n_ag += r["TV(A_G,A)"] == 0 and r["TV(A,J)"] == 0
        for k in ("TV(C,A)", "TV(C,B)"):
            worst[(L, k)] = max(worst.get((L, k), 0), r[k])
    print(f"{N2} random joints at L=2 + {N3} at L=3 (seed 7): A and A_G exact (TV 0 vs J) in {n_ag}/{N2 + N3}; "
          f"speculation == own draft-free orbit in every cell checked (named cases + first 40); "
          f"max TV(code C, A) L=2 {float(worst[(2, 'TV(C,A)')]):.4f}, L=3 {float(worst[(3, 'TV(C,A)')]):.4f}; "
          f"max TV(code C, B) L=2 {float(worst[(2, 'TV(C,B)')]):.4f}, L=3 {float(worst[(3, 'TV(C,B)')]):.4f}")
