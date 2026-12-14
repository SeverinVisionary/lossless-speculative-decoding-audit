"""ASSD (arXiv 2504.20456v1, Alg. 1) S3 exact toy (AI-prepared).

Sequence length N = 3, no prompt, order sigma = identity (any sigma is a relabelling), vocabulary {0, 1} plus the
mask symbol MK, k = 3 (one round can speculate all remaining positions).  Exact fractions.

The AS-ARM is given as two arbitrary tables (they need not be compatible with one joint, as in a trained network):
  g_i(. | x_<i)  "density" conditional (perm_mask of create_gt_perm_mask), over {0, 1, MK};
  d_i(. | x_<n)  parallel-draft conditional of position i >= n given the decoded prefix (calc_parallel_perm_mask);
                 d_n = g_n (Lemma 1; the code asserts it at speculative_decoding.py L190).
Arms
  target  run_decoding_eval.regular_decoding L60-93: position by position, g_i with MK zeroed (L89-90) and sampled
          by torch.multinomial, i.e. renormalised over {0,1}.
  stated  Alg. 1 on the renormalised laws g', d' (ratio g'/d', residual (g'-d')+): standard SD on the chain.
  code    speculative_decoding.py @4af4e00f: drafts sampled by multinomial from d with MK zeroed (L135-136, so the
          draft law is d'); ratio uses the UNnormalised zeroed rows gt_probs/pred_probs (L176, L135, L192-194)
          plus r_atol; residual max(g0 - d0, 0) of the unnormalised rows (L205-212); last position n = N-1 emits the
          draft unverified (L144-154); first draft of a round is always accepted since d_n = g_n.
  control the code path with zero mask mass (then code == stated).
"""
from fractions import Fraction as Fr
from itertools import product
import random

ONE = Fr(1); N = 3; K = 3


def tv(a, b):
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)) / 2


def norm(r):
    s = r[0] + r[1]; return (r[0] / s, r[1] / s)


def target(g):
    out = {}
    for y in product((0, 1), repeat=N):
        w = ONE
        for i in range(N):
            w *= norm(g[(i, y[:i])])[y[i]]
        out[y] = w
    return out


def run(g, d, mode, r_atol=Fr(0)):
    """Exact law of the output.  mode 'stated' or 'code'."""
    def rows(i, prefix_n, prefix_i):
        gi = g[(i, prefix_i)]; di = g[(i, prefix_n)] if i == len(prefix_n) else d[(i, prefix_n)]
        if mode == "stated":
            return norm(gi), norm(di)
        return (gi[0], gi[1]), (di[0], di[1])  # MK zeroed, not renormalised

    def rec(x):
        n = len(x)
        if n == N:
            return {x: ONE}
        if n == N - 1:  # L144-154: emit the draft (law d' = g' at i = n)
            out = {}
            for v in (0, 1):
                for y, w in rec(x + (v,)).items():
                    out[y] = out.get(y, 0) + norm(g[(n, x)])[v] * w
            return out
        t = min(n + K, N)
        out = {}
        dlaw = [norm(g[(i, x)]) if i == n else norm(d[(i, x)]) for i in range(n, t)]  # sampled law = d'
        for draft in product((0, 1), repeat=t - n):
            pw = ONE
            for j, v in enumerate(draft):
                pw *= dlaw[j][v]
            if pw == 0:
                continue
            reach = ONE; acc = x
            for j, i in enumerate(range(n, t)):
                q, p = rows(i, x, acc)
                v = draft[j]
                a = min(ONE, q[v] / p[v] + r_atol)
                # reject branch
                rej = reach * (1 - a)
                if rej:
                    res = [max(q[u] - p[u], 0) for u in (0, 1)]; z = sum(res)
                    if z == 0:  # L206 assert (off under -O); torch.multinomial then fails on 0/0
                        out["CRASH"] = out.get("CRASH", 0) + pw * rej
                    for u in (0, 1):
                        if res[u]:
                            for y, w in rec(acc + (u,)).items():
                                out[y] = out.get(y, 0) + pw * rej * res[u] / z * w
                reach *= a; acc = acc + (v,)
                if reach == 0:
                    break
            if reach:
                for y, w in rec(acc).items():
                    out[y] = out.get(y, 0) + pw * reach * w
        return out
    return rec(())


def rand_model(rng, mk_max):
    def row():
        m = Fr(rng.randint(0, mk_max), 1000)
        a = Fr(rng.randint(1, 9), 10) * (1 - m); return (a, 1 - m - a, m)
    g = {(i, pre): row() for i in range(N) for pre in product((0, 1), repeat=i)}
    d = {(i, pre): row() for n in range(N) for pre in product((0, 1), repeat=n) for i in range(n + 1, N)}
    return g, d


if __name__ == "__main__":
    rng = random.Random(10)
    for label, mk in (("no mask mass (control)", 0), ("mask mass <= 0.01 (asserted bound, L134/L175)", 10),
                      ("mask mass <= 0.10 (asserts off under python -O)", 100)):
        worst = {"stated": 0, "code": 0, "ra": 0}
        for _ in range(200):
            g, d = rand_model(rng, mk); T = target(g)
            S = run(g, d, "stated"); C = run(g, d, "code"); R = run(g, d, "code", Fr(1, 100))
            assert sum(S.values()) == 1 and sum(C.values()) == 1 and sum(R.values()) == 1
            worst["stated"] = max(worst["stated"], tv(S, T)); worst["code"] = max(worst["code"], tv(C, T))
            worst["ra"] = max(worst["ra"], tv(R, T))
            worst["crash"] = max(worst.get("crash", 0), C.get("CRASH", 0))
            ok = 1 - C.get("CRASH", 0); Cn = {y: w / ok for y, w in C.items() if y != "CRASH"}
            worst["silent"] = max(worst.get("silent", 0), tv(Cn, T))
        print(f"{label}: 200 random models: max TV stated {worst['stated']}  code {float(worst['code']):.2e}  "
              f"[max P(zero-residual crash) {float(worst['crash']):.2e}; max TV given no crash {float(worst['silent']):.2e}]  "
              f"code with r_atol=0.01 (ablation script) {float(worst['ra']):.4f}")
    # one worked case
    g = {(0, ()): (Fr(1, 2), Fr(1, 2), Fr(0)), (1, (0,)): (Fr(9, 10) * Fr(99, 100), Fr(1, 10) * Fr(99, 100), Fr(1, 100)),
         (1, (1,)): (Fr(1, 10), Fr(9, 10), Fr(0)), (2, (0, 0)): (Fr(1, 2), Fr(1, 2), Fr(0)),
         (2, (0, 1)): (Fr(1, 2), Fr(1, 2), Fr(0)), (2, (1, 0)): (Fr(1, 2), Fr(1, 2), Fr(0)),
         (2, (1, 1)): (Fr(1, 2), Fr(1, 2), Fr(0))}
    d = {(i, pre): (Fr(1, 2), Fr(1, 2), Fr(0)) for n in range(N) for pre in product((0, 1), repeat=n)
         for i in range(n + 1, N)}
    T = target(g)
    print(f"worked case (g_1(.|0) carries mask mass 0.01, drafts uniform): TV stated {tv(run(g, d, 'stated'), T)}, "
          f"TV code {tv(run(g, d, 'code'), T)} = {float(tv(run(g, d, 'code'), T)):.2e}")
