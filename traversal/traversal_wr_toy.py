"""Row 16 -- Traversal Verification (arXiv 2505.12398v2, NeurIPS 2025), Algorithm 3 as written, depth-1 tree
with K=2 children. Def. 3.1 admits children drawn from M_s "with or without replacement"; Alg. 3 line 11 /
Eq. (2) always zeroes the rejected token in M_s and renormalises (the without-replacement update).
Exact Fractions. p, q are the paper's own running example (Table 1): M_b = (.3,.4,.3), M_s = (.6,.3,.1).

For depth 1 the algorithm is: accept X1 w.p. min(1, p/q); else Mb' = norm((p-q)+), Ms' = q with X1 removed,
p'(root) = 1; accept X2 w.p. min(1, Mb'(X2)/Ms'(X2)); else Mb'' = norm((Mb'-Ms')+); output Y ~ Mb''.
If X2 == X1 (possible only with replacement) Ms'(X2) = 0 and the ratio is undefined; both conventions shown.
"""
from fractions import Fraction as F
from itertools import product
def norm(v):
    s = sum(v); return [x / s for x in v] if s else None
def res(p, q): return norm([max(a - b, F(0)) for a, b in zip(p, q)])
def law(p, q, joint, dup):
    V = len(p); out = [F(0)] * V; undefined = F(0)
    for (x1, x2), w in joint.items():
        a1 = min(F(1), p[x1] / q[x1]); out[x1] += w * a1
        pb = res(p, q); qs = list(q); qs[x1] = F(0); qs = norm(qs)
        if qs[x2] == 0:
            a2 = {"accept_if_p>0": F(1) if pb[x2] > 0 else F(0), "reject": F(0)}[dup]
        else: a2 = min(F(1), pb[x2] / qs[x2])
        out[x2] += w * (1 - a1) * a2
        r2 = res(pb, qs)
        if r2 is None: undefined += w * (1 - a1) * (1 - a2); continue
        for t in range(V): out[t] += w * (1 - a1) * (1 - a2) * r2[t]
    return out, undefined
def tv(a, b): return sum(abs(x - y) for x, y in zip(a, b)) / 2
p = [F(3, 10), F(4, 10), F(3, 10)]; q = [F(6, 10), F(3, 10), F(1, 10)]
V = 3
iid = {(a, b): q[a] * q[b] for a, b in product(range(V), repeat=2)}
wor = {(a, b): q[a] * q[b] / (1 - q[a]) for a, b in product(range(V), repeat=2) if a != b}
for name, J, dups in (("with replacement, dup -> accept iff residual>0", iid, "accept_if_p>0"),
                      ("with replacement, dup -> reject", iid, "reject"),
                      ("control: without replacement", wor, "reject")):
    o, u = law(p, q, J, dups)
    print(f"{name}: law = {[str(x) for x in o]}  undefined-residual mass = {u}  TV to target (defined mass) = {tv(o, p)}")
# valid with-replacement rule for comparison (Alg. 2 without the 'without replacement' branch)
def law_rrs(p, q):
    out = [F(0)] * V
    for (x1, x2), w in iid.items():
        a1 = min(F(1), p[x1] / q[x1]); out[x1] += w * a1
        pb = res(p, q); a2 = min(F(1), pb[x2] / q[x2]); out[x2] += w * (1 - a1) * a2
        r2 = res(pb, q)
        for t in range(V): out[t] += w * (1 - a1) * (1 - a2) * r2[t]
    return out
print("reference: RRS with replacement (q not modified): TV =", tv(law_rrs(p, q), p))
