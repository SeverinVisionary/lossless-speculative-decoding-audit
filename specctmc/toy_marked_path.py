"""SpecCTMC (arXiv 2611.08362v1) S3 exact toy: law of the complete marked path (AI-prepared).

One block of L = 3 masked positions, vocabulary {0, 1} (mask excluded, as llada_token_probabilities L146 does).
The target rows p_d(. | x) are an arbitrary table indexed by partial state x and masked position d (they need
not come from one joint; the paper does not need compatibility).  Event times are mark-independent (Lemma 2;
ctmc.py _sample_block_event_times L438-465 draws them before any mark), so the toy conditions on the event count N
(N = 3: all events; N = 2: the cutoff leaves one mask, filled by argmax, _terminal_cleanup L559-592).  The model is
not time-conditioned (LLaDA/Dream: llada_qrate L195-196 only rescales), so times drop out of the mark law.
Exact fractions.

Arms
  target  DirectCTMC, _generate_exact_single L713-757: per event, position uniform over masked
          (_sample_mark L485-500, rows sum to 1), token from p_d(. | x); then argmax completion.
  stated  Alg. 1 / Lemma 3 with JOINT kernels: D(d,v) = stale_d(v)/|A|, P(d,v) = p_d(v|x)/|A|, accept
          min(1, P/D), residual [P - D]+ over all (d, v).
  code    _generate_speculative_single L1072-1403 re-typed: depth min(k, events left) (L1080-1083); draft rows from
          the stale cache, mask zeroed, renormalised, invalid rows -> uniform, uniform mix unless the cache is exact
          (_draft_probabilities L896-926); mark by _sample_mark on the DRAFT STATE (L1098-1130); per-ROW values in
          the ratio (L1241-1251; the 1/|A| cancels); proposal 0 auto-accepted when the bootstrap cache is exact
          (L1140-1141, L1223-1227, L1259-1262); residual per row, position by row residual mass (_sample_residual
          L929-959); cache <- target rows of the last verified prestate (L1272, L1351).
  relaxed code with verification_mixture_lambda = 1/4 (relaxation.py L15-34; self-labelled
          "statewise_target_draft_joint_event_mixture", L93-101; not exposed by run.py).
  control DirectCTMC re-typed independently (= target by construction) is the target arm itself; the stated arm is
          the textbook control.
"""
from fractions import Fraction as Fr
from itertools import product
import random

ONE = Fr(1); L = 3; M = None


def tv(a, b):
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)) / 2


def masked(x):
    return [i for i, v in enumerate(x) if v is M]


def put(x, d, v):
    y = list(x); y[d] = v; return tuple(y)


def complete_all(P, x):
    ms = masked(x); y = list(x)
    for d in ms:
        r = P[(x, d)]; y[d] = 0 if r[0] >= r[1] else 1  # one target forward at the final state (L576-590)
    return tuple(y)


def target(P, n_events):
    def rec(x, path, k):
        if k == 0 or not masked(x):
            return {(path, complete_all(P, x)): ONE}
        out = {}; ms = masked(x)
        for d in ms:
            for v in (0, 1):
                w = Fr(1, len(ms)) * P[(x, d)][v]
                if w:
                    for key, w2 in rec(put(x, d, v), path + ((d, v),), k - 1).items():
                        out[key] = out.get(key, 0) + w * w2
        return out
    return rec(tuple([M] * L), (), n_events)


def spec(P, n_events, depth, bootstrap, mix, mode, lam=Fr(0)):
    uni = (Fr(1, 2), Fr(1, 2))

    def draft_row(cache, d, exact):
        if cache is None:
            return uni
        r = P.get((cache, d))
        if r is None:  # position already unmasked in the cache state: zero row -> uniform (L915-918)
            return uni
        if mix and not exact:
            return tuple((1 - mix) * a + mix * b for a, b in zip(r, uni))
        return r

    def rnd(x, cache, exact, left, path):
        if left == 0 or not masked(x):
            return {(path, complete_all(P, x)): ONE}
        k = min(depth, left)
        out = {}
        # enumerate the draft chain (positions uniform over draft-state masks, tokens from stale rows)
        chains = [((), x, ONE, [])]
        for i in range(k):
            nxt = []
            for marks, y, w, rows in chains:
                ms = masked(y)
                if not ms:
                    nxt.append((marks, y, w, rows)); continue
                ex = (i == 0 and exact)
                Dm = {d: draft_row(cache, d, ex) for d in ms}
                for d in ms:
                    for v in (0, 1):
                        q = Fr(1, len(ms)) * Dm[d][v]
                        if q:
                            nxt.append((marks + ((d, v),), put(y, d, v), w * q, rows + [Dm]))
            chains = nxt
        for marks, _, w, rows in chains:
            reach = ONE; xs = x
            for i, (d, v) in enumerate(marks):
                Dm = rows[i]; ms = masked(xs); A = len(ms)
                Prow = {e: P[(xs, e)] for e in ms}
                if i == 0 and exact:
                    a = ONE
                elif mode == "stated":
                    a = min(ONE, (Prow[d][v] / A) / (Dm[d][v] / A))
                else:
                    a = min(ONE, lam + (1 - lam) * Prow[d][v] / Dm[d][v])
                rej = reach * (1 - a)
                if rej:
                    if mode == "stated":
                        res = {(e, u): max(Prow[e][u] / A - Dm[e][u] / A, 0) for e in ms for u in (0, 1)}
                        z = sum(res.values()); law = {m: r / z for m, r in res.items() if r}
                    else:
                        rr = {e: [max(Prow[e][u] - Dm[e][u], 0) for u in (0, 1)] for e in ms}
                        mass = {e: sum(rr[e]) for e in ms}; z = sum(mass.values())
                        law = {(e, u): mass[e] / z * rr[e][u] / mass[e] for e in ms for u in (0, 1)
                               if mass[e] and rr[e][u]}
                    for (e, u), pr in law.items():
                        y = put(xs, e, u)
                        for key, w2 in rnd(y, xs, False, left - i - 1, path + marks[:i] + ((e, u),)).items():
                            out[key] = out.get(key, 0) + w * rej * pr * w2
                reach *= a
                last = xs
                xs = put(xs, d, v)
                if reach == 0:
                    break
            if reach:
                # all accepted: cache = target rows at the last verified prestate
                for key, w2 in rnd(xs, last, False, left - len(marks), path + marks).items():
                    out[key] = out.get(key, 0) + w * reach * w2
        return out

    x0 = tuple([M] * L)
    return rnd(x0, x0 if bootstrap == "target" else None, bootstrap == "target", n_events, ())


def rand_P(rng):
    P = {}
    for x in product((M, 0, 1), repeat=L):
        for d in masked(x):
            a = Fr(rng.randint(1, 9), 10); P[(x, d)] = (a, 1 - a)
    return P


if __name__ == "__main__":
    rng = random.Random(3)
    worst = {}
    configs = [(n, k, b, mix) for n in (3, 2) for k in (1, 2, 3) for b in ("uniform", "target")
               for mix in (Fr(0), Fr(1, 10))]
    for case in range(200):
        P = rand_P(rng)
        n, k, b, mix = configs[case % len(configs)]
        T = target(P, n)
        S = spec(P, n, k, b, mix, "stated"); C = spec(P, n, k, b, mix, "code")
        R = spec(P, n, k, b, mix, "code", Fr(1, 4))
        for name, D in (("stated", S), ("code", C), ("relaxed", R)):
            assert sum(D.values()) == 1, name
            worst[name] = max(worst.get(name, 0), tv(D, T))
            if case < len(configs):
                worst[(name, n, k, b, mix)] = tv(D, T)
    for n, k, b, mix in configs:
        print(f"N={n} depth={k} bootstrap={b:7s} uniform_mix={str(mix):4s}: TV stated {worst[('stated', n, k, b, mix)]}"
              f"  code {worst[('code', n, k, b, mix)]}  relaxed(lambda=1/4) {float(worst[('relaxed', n, k, b, mix)]):.4f}")
    print(f"200 random rate tables (configs cycled): max TV stated {worst['stated']}, code {worst['code']}, "
          f"relaxed {float(worst['relaxed']):.4f}")
