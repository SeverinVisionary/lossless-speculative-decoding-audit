"""Row 30 (TPP-SD) S3 exact toy: law of the first emitted event (AI-prepared).

Setting: a history-independent marked process (each event's interval and type drawn afresh from fixed laws), so
draft and target laws are the same at every position. Interval laws are discrete stand-ins on a few values (the
mechanism is in the acceptance count and the type handling, not in the continuous residual sampler, which the code
implements correctly up to its 50-attempt cap). Exact fractions.
  target : interval ~ g_T, type ~ f_T, independent (the model's factorisation f(k | h(t_i)), §4.2).
  code   : code/sd_sampling_exp.py @f80610d6. gamma drafts (interval, type) from the draft laws (L195-212); the test
           uses intervals only (L305); n = (rejected == 1).nonzero(as_tuple=True)[0][0] on a [1, gamma] tensor
           (L322), i.e. a ROW index, so n = 0 on any rejection and n = gamma otherwise. n = gamma: emit the drafts with
           their draft types (L353). n = 0: emit one event, interval from the residual (L377-384, rejection_sampling,
           exact here), type from the target (L391-394).
  repaired: n = first rejection index (column index), with the type also tested (paper §4.3): standard SD on the
           joint (interval, type) symbol; first event law computed by enumeration.
"""
from fractions import Fraction as Fr
import random

ONE = Fr(1)


def tv(a, b):
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)) / 2


def residual(p, q):
    w = [max(x - y, 0) for x, y in zip(p, q)]; s = sum(w)
    return [x / s for x in w] if s else None


def code_first(gT, gD, fT, fD, gamma):
    a = [min(ONE, x / y) if y else ONE for x, y in zip(gT, gD)]
    A = sum(min(x, y) for x, y in zip(gT, gD))
    r = residual(gT, gD) or [0] * len(gT)
    out = {}
    for x in range(len(gT)):
        for k in range(len(fT)):
            w = gD[x] * a[x] * A ** (gamma - 1) * fD[k] + (1 - A ** gamma) * r[x] * fT[k]
            if w: out[(x, k)] = w
    return out


def repaired_first(gT, gD, fT, fD):
    P = [gT[x] * fT[k] for x in range(len(gT)) for k in range(len(fT))]
    Q = [gD[x] * fD[k] for x in range(len(gD)) for k in range(len(fD))]
    r = residual(P, Q) or [0] * len(P)
    A = sum(min(p, q) for p, q in zip(P, Q))
    out = {}
    for i in range(len(P)):
        w = min(P[i], Q[i]) + (1 - A) * r[i]
        if w: out[divmod(i, len(fT))] = w
    return out


def target(gT, fT):
    return {(x, k): gT[x] * fT[k] for x in range(len(gT)) for k in range(len(fT)) if gT[x] * fT[k]}


def marg(d, i):
    m = {}
    for key, w in d.items(): m[key[i]] = m.get(key[i], 0) + w
    return m


def show(gT, gD, fT, fD, label):
    T = target(gT, fT); R = repaired_first(gT, gD, fT, fD)
    print(f"{label}: g_T={[str(x) for x in gT]} g_D={[str(x) for x in gD]} f_T={[str(x) for x in fT]} "
          f"f_D={[str(x) for x in fD]}  TV(repaired, target) = {tv(R, T)}")
    for gamma in (1, 2, 5, 10):
        C = code_first(gT, gD, fT, fD, gamma)
        assert sum(C.values()) == 1
        print(f"  gamma={gamma:2d}: TV(code, target) joint {float(tv(C, T)):.4f}  interval "
              f"{float(tv(marg(C, 0), marg(T, 0))):.4f}  type {float(tv(marg(C, 1), marg(T, 1))):.4f}")


if __name__ == "__main__":
    show([Fr(1, 2), Fr(3, 10), Fr(1, 5)], [Fr(1, 5), Fr(3, 10), Fr(1, 2)], [Fr(3, 4), Fr(1, 4)], [Fr(1, 4), Fr(3, 4)],
         "case 1")
    show([Fr(1, 3)] * 3, [Fr(1, 3)] * 3, [Fr(3, 4), Fr(1, 4)], [Fr(1, 4), Fr(3, 4)], "case 2 (same intervals)")
    rng = random.Random(30); worst = {}
    for _ in range(200):
        def law(n):
            w = [rng.randint(1, 6) for _ in range(n)]; return [Fr(x, sum(w)) for x in w]
        gT, gD, fT, fD = law(3), law(3), law(2), law(2)
        assert tv(repaired_first(gT, gD, fT, fD), target(gT, fT)) == 0
        for gamma in (1, 10):
            C = code_first(gT, gD, fT, fD, gamma); T = target(gT, fT)
            worst[gamma] = max(worst.get(gamma, 0), tv(marg(C, 0), marg(T, 0)))
    print(f"200 random cases: repaired TV 0 in all; max interval-marginal TV(code) gamma=1 {float(worst[1]):.4f}, "
          f"gamma=10 {float(worst[10]):.4f}")
