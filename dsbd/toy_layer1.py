"""Row 29 (DSBD) S3 exact toy: law of the first-layer output beams (AI-prepared).

One input beam, so p_beam = p and q_beam = q over V items (no warping). Fixed width W_L (the theorem's setting).
Arms, each an exact law over ordered W_L-tuples of item ids:
  theorem : W_L i.i.d. draws from p (Thm 3.1's claim).
  stated  : Alg. 1 with W_S i.i.d. drafts from q (what the proof assumes); ratio p'/q as in the App. A proof.
  code    : speculative_sampling.py verification with drafts drawn WITHOUT replacement (utils.sample, L211-219,
            replacement=False whenever the support has >= W_S entries); accept iff p'(x)/q(x) > r; reject ->
            p' = norm(max(p' - q, 0)) with the full q vector (L284-290); stop accepting at W_L.
            Termination refill (L417-424): t = W_L draws from p without replacement, t[:acc] = accepted,
            t[acc] = one draw from p'.
  ar_code : the repo's beam-sampling baseline, W_L draws from p without replacement (autoregressive_sampling.py
            L130-145 via utils.sample).
Exact fractions; TV between tuple laws and between first-beam marginals.
"""
from fractions import Fraction as Fr
from itertools import product
import random

ONE = Fr(1)


def norm_pos(v):
    w = [max(x, 0) for x in v]
    s = sum(w)
    return [x / s for x in w] if s > 0 else None


def wor_seqs(pr, k):
    """All ordered k-sequences of distinct items drawn without replacement proportional to pr, with probabilities."""
    out = {(): ONE}
    for _ in range(k):
        nxt = {}
        for seq, w in out.items():
            rem = sum(pr[i] for i in range(len(pr)) if i not in seq)
            for i in range(len(pr)):
                if i in seq or pr[i] == 0:
                    continue
                nxt[seq + (i,)] = nxt.get(seq + (i,), 0) + w * pr[i] / rem
        out = nxt
    return out


def iid_seqs(pr, k):
    out = {}
    for seq in product(range(len(pr)), repeat=k):
        w = ONE
        for i in seq:
            w *= pr[i]
        if w:
            out[seq] = w
    return out


def add(d, k, w):
    d[k] = d.get(k, 0) + w


def verify(p, q, drafts_law, WL, refill):
    """Exact law of output tuples. Branches over accept/reject coins and over refill draws."""
    out = {}
    for drafts, wd in drafts_law.items():
        # state: (index, accepted tuple, p_prime) with probability
        states = [(0, (), p, wd)]
        while states:
            j, acc, pp, w = states.pop()
            if len(acc) == WL:
                add(out, acc, w)
                continue
            if j == len(drafts):
                for tup, wr in refill(p, pp, acc, WL).items():
                    add(out, tup, w * wr)
                continue
            x = drafts[j]
            a = min(ONE, pp[x] / q[x]) if q[x] > 0 else ONE
            if a > 0:
                states.append((j + 1, acc + (x,), p, w * a))
            if a < 1:
                states.append((j + 1, acc, norm_pos([pp[i] - q[i] for i in range(len(p))]), w * (1 - a)))
    return out


def refill_stated(p, pp, acc, WL):
    res = {}
    for r1 in range(len(p)):
        if pp[r1] == 0:
            continue
        rest = WL - len(acc) - 1
        for tail, wt in iid_seqs(p, rest).items():
            add(res, acc + (r1,) + tail, pp[r1] * wt)
    return res


def refill_code(p, pp, acc, WL):
    res = {}
    for t, wt in wor_seqs(p, WL).items():
        for r1 in range(len(p)):
            if pp[r1] == 0:
                continue
            tup = acc + (r1,) + t[len(acc) + 1:]
            add(res, tup, wt * pp[r1])
    return res


def tv(a, b):
    ks = set(a) | set(b)
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in ks) / 2


def first(d):
    m = {}
    for k, w in d.items():
        add(m, k[0], w)
    return m


def case(p, q, WS, WL, label):
    th = iid_seqs(p, WL)
    st = verify(p, q, iid_seqs(q, WS), WL, refill_stated)
    co = verify(p, q, wor_seqs(q, WS), WL, refill_code)
    ar = wor_seqs(p, WL)
    for name, d in (("stated", st), ("code", co), ("ar_code", ar)):
        assert sum(d.values()) == 1, (name, sum(d.values()))
    print(f"{label}: p={[str(x) for x in p]} q={[str(x) for x in q]} W_S={WS} W_L={WL}")
    print(f"  TV(stated, theorem) = {tv(st, th)}   TV(code, theorem) = {tv(co, th)} ≈ {float(tv(co, th)):.4f}"
          f"   TV(code, ar_code) = {float(tv(co, ar)):.4f}   TV(ar_code, theorem) = {float(tv(ar, th)):.4f}")
    print(f"  first-beam marginal: code {[str(v) for _, v in sorted(first(co).items())]}"
          f"  vs p {[str(x) for x in p]}")
    return tv(st, th), tv(co, th)


if __name__ == "__main__":
    h = Fr(1, 2)
    st, co = case([Fr(3, 4), Fr(1, 4)], [h, h], 2, 2, "relayed width-2")
    # P(a,a) under each arm for the relayed case
    p, q = [Fr(3, 4), Fr(1, 4)], [h, h]
    co_d = verify(p, q, wor_seqs(q, 2), 2, refill_code)
    print(f"  P(a,a): code {co_d.get((0, 0), 0)}, theorem {p[0] ** 2}, ar_code {wor_seqs(p, 2).get((0, 0), 0)}")
    case([h, Fr(1, 3), Fr(1, 6)], [Fr(1, 3)] * 3, 3, 1, "relayed 3-item, W_L=1")
    rng = random.Random(29)
    worst_st, worst_co = Fr(0), Fr(0)
    for n in range(30):
        V = rng.choice([3, 4])
        def law():
            w = [rng.randint(1, 6) for _ in range(V)]
            return [Fr(x, sum(w)) for x in w]
        WS = rng.choice([2, 3])
        WL = rng.choice([1, 2])
        a, b = case(law(), law(), WS, WL, f"random {n}")
        worst_st, worst_co = max(worst_st, a), max(worst_co, b)
    print(f"\nmax TV over 30 random cases: stated {worst_st}; code {float(worst_co):.4f}")
    # W_L = 1 (a single output beam per layer): 200 random cases, code path vs p.
    rng = random.Random(7)
    m, ms, ex = Fr(0), Fr(0), None
    for n in range(200):
        V = rng.choice([3, 4])
        def law():
            w = [rng.randint(1, 6) for _ in range(V)]
            return [Fr(x, sum(w)) for x in w]
        p, q = law(), law()
        WS = rng.choice([2, 3])
        t = tv(verify(p, q, wor_seqs(q, WS), 1, refill_code), iid_seqs(p, 1))
        ms = max(ms, tv(verify(p, q, iid_seqs(q, WS), 1, refill_stated), iid_seqs(p, 1)))
        if t > m:
            m, ex = t, (p, q, WS)
    print(f"W_L=1, 200 random cases: max TV code {m} ≈ {float(m):.4f} at p={[str(x) for x in ex[0]]} "
          f"q={[str(x) for x in ex[1]]} W_S={ex[2]}; stated {ms}")
