"""S3 exact toy for ForeSpark adaptive verification (arXiv 2611.13442v2 §4.4, Eq. 5; DSpark Eq. 1 selection).

Two requests, K = 2 draft positions, V = 3, global budget B = 2 over the 4 positions (top-B by post-draft survival,
deterministic tie-break by (request, position)). Survival as stated: S_{i,1} = p_{i,1}(context), S_{i,2} =
S_{i,1} * p_{i,2}(x_{i,1}); p_{i,j} sees only the predecessor token. The selected prefix of each request is then
verified by standard speculative sampling (Leviathan et al. 2023) with bonus/residual; positions after the
committed prefix are drawn from the target (the next step is exact SD and is modelled exactly).
Output: exact law (fractions) of request 0's first two committed tokens vs the target law.
Cases: 'paper' (rule as stated); 'control_all' (verify everything: chain SD, must be TV 0);
'planted' (S_{i,j} also depends on x_{i,j} itself: positive control, must be TV > 0).
"""
import itertools, random
from fractions import Fraction as Fr

V = 3
rnd = random.Random(20261117)


def law():
    w = [rnd.randint(1, 9) for _ in range(V)]
    return [Fr(x, sum(w)) for x in w]


def inst():
    P1 = law(); P2 = {a: law() for a in range(V)}
    reqs = []
    for _ in range(2):
        reqs.append(dict(q1=law(), q2={a: law() for a in range(V)}, s1=Fr(rnd.randint(1, 9), 10),
                         f={a: Fr(rnd.randint(1, 9), 10) for a in range(V)},
                         g={a: Fr(rnd.randint(1, 9), 10) for a in range(V)}))
    return P1, P2, reqs


def residual(p, q):
    r = [max(Fr(0), a - b) for a, b in zip(p, q)]
    z = sum(r)
    return [x / z for x in r] if z else p


def verify_law(L, x, P1, P2, q1, q2):
    """Law of the first two committed tokens of one request given its drafts x=(x1,x2) and verify length L."""
    out = {}
    def add(k, v):
        out[k] = out.get(k, Fr(0)) + v
    if L == 0:
        for a in range(V):
            for b in range(V):
                add((a, b), P1[a] * P2[a][b])
        return out
    a1 = min(Fr(1), P1[x[0]] / q1[x[0]])
    # reject position 1 -> residual token then fresh target
    for a, ra in enumerate(residual(P1, q1)):
        for b in range(V):
            add((a, b), (1 - a1) * ra * P2[a][b])
    if L == 1:  # accept x1, bonus from target at position 2
        for b in range(V):
            add((x[0], b), a1 * P2[x[0]][b])
        return out
    pa, qa = P2[x[0]], q2[x[0]]
    a2 = min(Fr(1), pa[x[1]] / qa[x[1]])
    add((x[0], x[1]), a1 * a2)
    for b, rb in enumerate(residual(pa, qa)):
        add((x[0], b), a1 * (1 - a2) * rb)
    return out


def run(case, P1, P2, reqs, B=2):
    tot = {}
    for xs in itertools.product(range(V), repeat=4):
        x = [(xs[0], xs[1]), (xs[2], xs[3])]
        pr = Fr(1)
        for i, r in enumerate(reqs):
            pr *= r["q1"][x[i][0]] * r["q2"][x[i][0]][x[i][1]]
        scores = []
        for i, r in enumerate(reqs):
            s1 = r["s1"] * (r["g"][x[i][0]] if case == "planted" else 1)
            s2 = s1 * r["f"][x[i][0]] * (r["g"][x[i][1]] if case == "planted" else 1)
            s2 = min(s1, s2)
            scores += [(s1, -i, -1, i), (s2, -i, -2, i)]
        if case == "control_all":
            L = [2, 2]
        else:
            top = sorted(scores, reverse=True)[:B]
            L = [sum(1 for t in top if t[3] == i) for i in range(2)]
        for k, v in verify_law(L[0], x[0], P1, P2, reqs[0]["q1"], reqs[0]["q2"]).items():
            tot[k] = tot.get(k, Fr(0)) + pr * v
    tgt = {(a, b): P1[a] * P2[a][b] for a in range(V) for b in range(V)}
    return sum(abs(tot.get(k, 0) - tgt[k]) for k in tgt) / 2


if __name__ == "__main__":
    worst = {"paper": Fr(0), "control_all": Fr(0), "planted": Fr(0)}
    for n in range(40):
        P1, P2, reqs = inst()
        for c in worst:
            worst[c] = max(worst[c], run(c, P1, P2, reqs))
    for c, v in worst.items():
        print(f"{c:12s} max TV over 40 instances = {v} ({float(v):.6f})")
