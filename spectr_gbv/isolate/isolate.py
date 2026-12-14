"""Row 23 SpecTr-GBV: isolate which lines of engine.py L68-253 (junemily/SpecTr-GBV @89021709f8) cause the bias.

Base: our exact float64 port of one iteration (same as `../gbv_check.py::port_iter`, rewritten here so that the target
law of an iteration can be swapped and single rules toggled). Same synthetic laws (V = 3, Dirichlet(2) rows keyed by
crc32, draft salt "draft", target salt "target"). Naming follows the code: Q = draft, P = target. (The paper writes
p = draft, q = target.)

Corrections (each toggled alone or in combination, each is the paper's stated rule):
  R  residual exponent, engine.py L204-211. Code: mb*pt*(1 - min(ms*pd/(mb*pt),1)**K)   (operator precedence: the
     power binds to min).  Paper Eq. (4) / Alg. 1 L19: P(x^tau,x) * (1 - min(Q(x^tau,x)/P(x^tau,x),1))**K.
  H  full-block membership test, engine.py L184-190. Code accepts x^L_k with prob h_Lk even if x^L_k was rejected
     for an earlier draft, and never records a rejected full block.  Paper Alg. 1 L12 ("eta < h_Lk and x^L_k not in
     H") and L15 (H <- H u {x^L_k}).
  M  distribution modification, absent from the code (L109-223: the next iteration verifies against the unmodified
     target).  Paper Alg. 2 + Alg. 3 L6: after output (t^tau, y), the next L - tau - 1 positions use
     q_new(x | .) ∝ P(t^tau,y,x^{i-1},x) (1 - min(Q(..)/P(..),1))**K (joints from the start of the iteration's block),
     other positions keep the current target; modifications compound across iterations.
Also checked (no deviation): h_ik of L147-160 equals Eq. (2) and h_Lk of L182-183 equals Eq. (3) (asserted below on
every evaluation via an independent paper-notation implementation); drafts are K i.i.d. rows (L112-114, Alg. 3 L2);
bonus token from the target at the selected draft (L218-220, Alg. 1 L13); sub-block skip on H (L165-166, Alg. 1 L5).

usage: python3 isolate.py            (table: first-token and two-token TV for cases A and B, all 8 subsets of {R,H,M},
                                       plus three-token TV for the shipped code and the full paper rule)
       python3 isolate.py crosscheck (also imports ../gbv_check.py, which fetches engine.py at the pin and sha256-checks
                                       it, and asserts our shipped-mode port equals its port_iter)
"""
import functools, itertools, math, sys, zlib
import numpy as np
np.seterr(divide="ignore", invalid="ignore")   # paper_h/paper_hL on zero-target rows of a modified target (not asserted)

V, SEED_EPS = 3, 1e-20
@functools.lru_cache(maxsize=None)
def law(ctx, salt):
    rs = np.random.RandomState((zlib.crc32(repr((salt, ctx)).encode()) & 0x7FFFFFFF))
    return rs.dirichlet([2.0] * V)
Q = lambda c: law(c, "draft")
P0 = lambda c: law(c, "target")

def paper_h(Pj, Qj, Pn, Qn, K):          # Eq. (2), paper notation: q -> target joint (Pj), p -> draft joint (Qj)
    qn, pn = Pj * Pn, Qj * Qn
    s = np.sum(qn * (1 - np.minimum(pn / qn, 1)) ** K)
    return (s - Pj * (1 - min(Qj / Pj, 1)) ** K) / (1 - (1 - Qj) ** K - Pj + s)
def paper_hL(Pj, Qj, K):                 # Eq. (3)
    return Pj * (1 - (1 - min(Qj / Pj, 1)) ** K) / (1 - (1 - Qj) ** K)

def port_iter(K, gamma, ctx, T, fixR=False, fixH=False):
    """Exact law {full output tuple: prob} of one iteration of engine.py L109-223 from context ctx with target T.
    fixR / fixH switch the residual / the full-block H test to the paper's rule."""
    eps, res = SEED_EPS, {}
    Qc = lambda c: Q(ctx + c); Pc = lambda c: T(ctx + c)
    blocks = list(itertools.product(range(V), repeat=gamma))
    def bprob(b): return math.prod(Qc(b[:i])[b[i]] for i in range(gamma))
    def add(k, w): res[k] = res.get(k, 0.0) + w
    for combo in itertools.product(blocks, repeat=K):
        w0 = math.prod(bprob(b) for b in combo)
        states = [(w0, -1, (), frozenset(), False, 0, 1.0, 1.0)]   # w, n-prefix_len, accepted, seen, done, sel, msf, mbf
        for j in range(K):
            xj = combo[j]
            ps = [Qc(xj[:i]) for i in range(gamma)]; pb = [Pc(xj[:i]) for i in range(gamma + 1)]
            new = []
            for st in states:
                w, nr, acc, seen, done, sel, msf, mbf = st
                if done: new.append(st); continue
                ms = mb = 1.0
                for k in range(nr + 1): ms *= ps[k][xj[k]]; mb *= pb[k][xj[k]]          # L132-135
                br = [(w, nr, acc, seen, sel, msf, mbf, ms, mb)]
                for i in range(nr + 1, gamma - 1):                                        # L137-175
                    nb = []
                    for (w2, nr2, acc2, seen2, sel2, msf2, mbf2, ms2, mb2) in br:
                        ms2 *= ps[i][xj[i]]; mb2 *= pb[i][xj[i]]
                        mr = np.minimum(ms2 * ps[i + 1] / (mb2 * pb[i + 1] + eps), 1.0)
                        raw = min(ms2 / (mb2 + eps), 1.0)
                        num = np.sum(mb2 * pb[i + 1] * (1 - mr) ** K) - mb2 * (1 - raw) ** K
                        den = 1 - (1 - ms2) ** K - np.sum(mb2 * pb[i + 1] * (1 - (1 - mr) ** K))
                        a = num / (den + eps)
                        if abs(den) > 1e-12:     # den ~ 0 is the 0/0 case (later acceptance certain; h irrelevant)
                            assert abs(a - paper_h(mb2, ms2, pb[i + 1], ps[i + 1], K)) < 1e-9
                        a = min(max(a, 0.0), 1.0); key = xj[:i + 1]
                        if key in seen2: nb.append((w2, nr2, acc2, seen2, sel2, msf2, mbf2, ms2, mb2)); continue
                        if a > 0: nb.append((w2 * a, i, key, seen2, j, ms2, mb2, ms2, mb2))
                        if a < 1: nb.append((w2 * (1 - a), nr2, acc2, seen2 | {key}, sel2, msf2, mbf2, ms2, mb2))
                    br = nb
                for (w2, nr2, acc2, seen2, sel2, msf2, mbf2, ms2, mb2) in br:            # L177-190
                    ms2 *= ps[gamma - 1][xj[gamma - 1]]; mb2 *= pb[gamma - 1][xj[gamma - 1]]
                    r = min(ms2 / (mb2 + eps), 1.0)
                    a = mb2 * (1 - (1 - r) ** K) / (1 - (1 - ms2) ** K + eps)
                    assert abs(a - paper_hL(mb2, ms2, K)) < 1e-9
                    a = min(max(a, 0.0), 1.0)
                    if fixH and xj in seen2: a = 0.0                                      # Alg. 1 L12
                    rej_seen = seen2 | {xj} if fixH else seen2                             # Alg. 1 L15
                    if a > 0: new.append((w2 * a, gamma - 1, xj, seen2, True, j, ms2, mb2))
                    if a < 1: new.append((w2 * (1 - a), nr2, acc2, rej_seen, False, sel2, msf2, mbf2))
            states = new
        for (w, nr, acc, seen, done, sel, msf, mbf) in states:
            if nr < gamma - 1:                                                            # L201-214
                pt, pd = Pc(acc), Qc(acc)
                m = np.minimum(msf * pd / (mbf * pt + eps), 1.0)
                r = mbf * pt * ((1 - m) ** K if fixR else (1 - m ** K))
                r = r / max(r.sum(), eps)
            else: r = Pc(acc)                                                             # L217-223
            for v in range(V): add(acc + (v,), w * r[v])
    return res

def modify(T, ctx, out, K, L):
    """Alg. 2: target for the next iteration(s) after output `out` of the iteration that started at ctx."""
    tau, base = len(out) - 1, ctx + out
    nmod = L - tau - 1
    def joint(f, rel):
        return math.prod(f(ctx + rel[:i])[rel[i]] for i in range(len(rel)))
    @functools.lru_cache(maxsize=None)
    def Tn(c):
        if c[:len(base)] != base or len(c) - len(base) >= nmod: return T(c)
        rel = c[len(ctx):]
        TJ, QJ = joint(T, rel) * T(c), joint(Q, rel) * Q(c)
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(TJ > 0, TJ * (1 - np.minimum(QJ / np.where(TJ > 0, TJ, 1.0), 1.0)) ** K, 0.0)
        # a context the modified chain reaches with probability 0 has no defined row; any law will do (its target
        # joint is 0 below it); keep the current one so ratios stay finite
        return w / w.sum() if w.sum() > 0 else T(c)
    return Tn

def first_n(n, K, g, ctx=(), T=P0, fixR=False, fixH=False, fixM=False):
    """Exact law of the first n generated tokens, composing iterations (with Alg. 2 between them if fixM)."""
    out = {}
    for o, w in port_iter(K, g, ctx, T, fixR, fixH).items():
        if len(o) >= n: out[o[:n]] = out.get(o[:n], 0.0) + w
        else:
            T2 = modify(T, ctx, o, K, g) if fixM else T
            for o2, w2 in first_n(n - len(o), K, g, ctx + o, T2, fixR, fixH, fixM).items():
                out[o + o2] = out.get(o + o2, 0.0) + w * w2
    return out

def target_n(n):
    return {s: math.prod(P0(s[:i])[s[i]] for i in range(n)) for s in itertools.product(range(V), repeat=n)}
def tv(a, b):
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b))

CASES = {"A": (2, 2), "B": (1, 3)}
def main():
    if len(sys.argv) > 1 and sys.argv[1] == "crosscheck":
        import ast, os                     # take law/q/p/port_iter out of ../gbv_check.py (pure numpy; skips torch)
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gbv_check.py")).read()
        keep = [n for n in ast.parse(src).body if (isinstance(n, ast.FunctionDef) and n.name in ("law", "port_iter"))
                or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in ("q", "p") or (isinstance(t, ast.Tuple) and getattr(t.elts[0], "id", "") == "V")
                                             for t in n.targets))]
        G = {"np": np, "zlib": zlib, "itertools": itertools, "math": math}
        exec(compile(ast.Module(body=keep, type_ignores=[]), "gbv_check_subset", "exec"), G)
        for c, (K, g) in CASES.items():
            mine, theirs = {}, G["port_iter"](K, g)
            for k, w in port_iter(K, g, (), P0).items(): mine[k[:2]] = mine.get(k[:2], 0.0) + w
            d = max(abs(mine.get(k, 0) - theirs.get(k, 0)) for k in set(mine) | set(theirs))
            print(f"crosscheck case {c}: max |our shipped port - gbv_check.port_iter| = {d:.3e}"); assert d < 1e-14
    t1, t2, t3 = target_n(1), target_n(2), target_n(3)
    print("| R | H | M | A first-token TV | A two-token TV | B first-token TV | B two-token TV |")
    print("|---|---|---|---|---|---|---|")
    for fR, fH, fM in itertools.product([False, True], repeat=3):
        row = []
        for c, (K, g) in CASES.items():
            l2 = first_n(2, K, g, fixR=fR, fixH=fH, fixM=fM)
            l1 = {}
            for k, w in l2.items(): l1[k[:1]] = l1.get(k[:1], 0.0) + w
            assert abs(sum(l2.values()) - 1) < 1e-12
            row += [tv(l1, t1), tv(l2, t2)]
        f = lambda b: "x" if b else "."
        print(f"| {f(fR)} | {f(fH)} | {f(fM)} | " + " | ".join(f"{x:.3e}" for x in row) + " |", flush=True)
    # Lemma A.1 (the base of the paper's proof): P(tau >= i, O^i = x^i) = P(x^i)[1 - (1 - min(Q(x^i)/P(x^i), 1))^K]
    # (independent of R and M; H matters). Also the closed form of the full-block term under Alg. 1's early break:
    # P(tau = L, O^L = b) = Q(b) h_b + Q(b) h_b sum_{c != b} Q(c)(1 - h_c)   (K = 2, with H).
    for c, (K, g) in CASES.items():
        for fH in (False, True):
            out = port_iter(K, g, (), P0, True, fH); gaps = []
            for i in range(1, g + 1):
                gap = 0.0
                for xi in itertools.product(range(V), repeat=i):
                    got = sum(w for o, w in out.items() if len(o) - 1 >= i and o[:i] == xi)
                    Pj = math.prod(P0(xi[:k])[xi[k]] for k in range(i)); Qj = math.prod(Q(xi[:k])[xi[k]] for k in range(i))
                    gap = max(gap, abs(got - Pj * (1 - (1 - min(Qj / Pj, 1)) ** K)))
                gaps.append(f"i={i}: {gap:.3e}")
            print(f"Lemma A.1 case {c} {'with H' if fH else 'code H'}: max gap " + ", ".join(gaps))
    K, g = CASES["A"]; out = port_iter(K, g, (), P0, True, True); bl = list(itertools.product(range(V), repeat=g))
    Qb = {b: math.prod(Q(b[:k])[b[k]] for k in range(g)) for b in bl}; Pb = {b: math.prod(P0(b[:k])[b[k]] for k in range(g)) for b in bl}
    hb = {b: paper_hL(Pb[b], Qb[b], K) for b in bl}
    cf = max(abs(sum(w for o, w in out.items() if len(o) == g + 1 and o[:g] == b)
                 - Qb[b] * hb[b] * (1 + sum(Qb[c] * (1 - hb[c]) for c in bl if c != b))) for b in bl)
    print(f"case A full-block closed form (early break, with H): max |port - closed form| = {cf:.3e}")
    for name, fl in [("shipped", (False, False, False)), ("paper rule R+H+M", (True, True, True))]:
        s = []
        for c in CASES:
            l3 = first_n(3, *CASES[c], (), P0, *fl)
            s.append(f"{c} three-token TV {tv(l3, t3):.3e} (mass {sum(l3.values()):.15f})")
        print(f"{name}: " + "; ".join(s), flush=True)

if __name__ == "__main__":
    main()
