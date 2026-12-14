"""SWEEP row 2 (SPEC-RL, arXiv 2509.23232v3) S3 exact toy: sequence law of one speculative rollout (AI-prepared).

Setting: responses of fixed length L over a small vocabulary (no EOS), autoregressive policies given as
conditional tables cond[prefix] -> list of probs. Exact fractions, enumeration.
  target  : the current policy pi_curr's sequence law.
  stated  : Alg. 1 with lenience l (Eq. 3): draft y ~ pi_prev; accept token i iff u_i <= min(1, l * q/p), u_i ~ U(0,1)
            i.i.d.; at the first rejection n the rejected token is dropped and y_n.. ~ pi_curr (Alg. 1 L9-10).
            No residual resample.
  code    : verl/utils/speculative_decoding.py @97da99ed: spec_cut L31-37 (accept iff dlogp >= 0 or log u <= dlogp,
            i.e. u <= q/p) / spec_cut_with_knobs L89-94 (delta - bias, bias = -|spec_bias| from ray_trainer.py L1350,
            i.e. l = e^|spec_bias|); cut at first reject L45-48; continuation from pi_curr at cut_idx
            (ray_trainer.py L1359-1401, splice L1448-1457). Same law as `stated` EXCEPT the uniforms: seed=1234 is
            passed at ray_trainer.py L1327/1335/1343/1352, so _rand_like_compat (L5-14) draws the same [B,R] matrix
            u at every step. With data.shuffle=False (train_grpo-spec-sampling.sh L176) each row slot sees the same
            u vector every epoch, so the per-step law of a row is the law CONDITIONAL on that fixed u.
  control : standard SD (Leviathan): same accept test with l = 1, but the token at the first rejection is drawn from
            the residual norm(max(q - p, 0)); then continue from pi_curr. Exact by the usual proof.
Two-epoch arm: epoch-1 output (stated rule, drafted from pi_0) is the draft for epoch 2 with p = pi_1's log-probs,
which is what the cache stores (ray_trainer.py L1680: log_probs = old_log_probs of the step that produced it).
"""
from fractions import Fraction as Fr
from itertools import product
import random

ONE = Fr(1)


def tv(a, b):
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)) / 2


def seq_law(pol, L, V, prefix=()):
    out = {}
    for s in product(range(V), repeat=L - len(prefix)):
        w = ONE; cur = prefix
        for t in s:
            w *= pol[cur][t]; cur = cur + (t,)
        if w: out[cur] = out.get(cur, 0) + w
    return out


def residual(q, p):
    w = [max(a - b, 0) for a, b in zip(q, p)]; s = sum(w)
    return [x / s for x in w] if s else None


def spec(draft_law, p, q, L, V, l=ONE, u=None, use_residual=False):
    """draft_law: dict seq->prob (the law the draft was really drawn from); p, q: policies used in the ratio /
    continuation. u: None = random uniforms (integrate), else fixed tuple of uniforms (one per position)."""
    out = {}
    for y, wy in draft_law.items():
        acc_w = wy  # prob of reaching position i with all previous accepted
        for i in range(L):
            pre = y[:i]
            ratio = l * q[pre][y[i]] / p[pre][y[i]]
            a = min(ONE, ratio) if u is None else (ONE if u[i] <= ratio else Fr(0))
            rej_w = acc_w * (1 - a)
            if rej_w:
                if use_residual:
                    r = residual(q[pre], p[pre])
                    for t in range(V):
                        if r[t]:
                            for s, ws in seq_law(q, L, V, pre + (t,)).items():
                                out[s] = out.get(s, 0) + rej_w * r[t] * ws
                else:
                    for s, ws in seq_law(q, L, V, pre).items():
                        out[s] = out.get(s, 0) + rej_w * ws
            acc_w *= a
            if not acc_w: break
        if acc_w: out[y] = out.get(y, 0) + acc_w
    return out


def rand_pol(rng, L, V):
    pol = {}
    for n in range(L):
        for pre in product(range(V), repeat=n):
            w = [rng.randint(1, 6) for _ in range(V)]; pol[pre] = [Fr(x, sum(w)) for x in w]
    return pol


def run_case(p, q, L, V, label, us):
    T = seq_law(q, L, V); D = seq_law(p, L, V)
    st = spec(D, p, q, L, V); ctl = spec(D, p, q, L, V, use_residual=True)
    assert sum(st.values()) == 1 and sum(ctl.values()) == 1
    fixed = [float(tv(spec(D, p, q, L, V, u=u), T)) for u in us]
    len_ = spec(D, p, q, L, V, l=Fr(165, 100))  # l ~ e^0.5 (relaxed, not claimed exact)
    print(f"{label}: TV(control)={tv(ctl, T)}  TV(stated,l=1)={float(tv(st, T)):.4f}  "
          f"TV(code fixed-u, l=1) over {len(us)} u-vectors: min {min(fixed):.4f} max {max(fixed):.4f}  "
          f"TV(stated,l=1.65)={float(tv(len_, T)):.4f}")
    return float(tv(st, T)), max(fixed)


if __name__ == "__main__":
    L, V = 2, 2
    us = [(Fr(a, 8), Fr(b, 8)) for a in range(1, 8, 2) for b in range(1, 8, 2)]
    # case 1: first-token law only differs (one position), shows the missing residual directly
    p = {(): [Fr(3, 4), Fr(1, 4)], (0,): [Fr(1, 2)] * 2, (1,): [Fr(1, 2)] * 2}
    q = {(): [Fr(1, 4), Fr(3, 4)], (0,): [Fr(1, 2)] * 2, (1,): [Fr(1, 2)] * 2}
    run_case(p, q, L, V, "case 1 (p0=(3/4,1/4), q0=(1/4,3/4))", us)
    # closed form for one position: out = min(p,q) + (1-A) q; here A = 1/2 -> out(0) = 1/4 + 1/8 = 3/8 vs 1/4
    # case 2: p == q -> every draft accepted (all arms exact, code too since ratio = 1 >= u)
    run_case(q, q, L, V, "case 2 (p = q)", us)
    # two-epoch compounding: pi0 -> pi1 -> pi2
    pi0 = p; pi1 = q; pi2 = {(): [Fr(1, 2)] * 2, (0,): [Fr(1, 5), Fr(4, 5)], (1,): [Fr(2, 3), Fr(1, 3)]}
    y1 = spec(seq_law(pi0, L, V), pi0, pi1, L, V)
    y2 = spec(y1, pi1, pi2, L, V)
    y1c = spec(seq_law(pi0, L, V), pi0, pi1, L, V, use_residual=True)
    y2c = spec(y1c, pi1, pi2, L, V, use_residual=True)
    print(f"two epochs: TV(stated epoch 2, pi2)={float(tv(y2, seq_law(pi2, L, V))):.4f}  "
          f"TV(control epoch 2)={tv(y2c, seq_law(pi2, L, V))}")
    rng = random.Random(2); worst_st = worst_fix = 0; worst2 = 0
    for _ in range(200):
        Lr, Vr = rng.choice([(2, 2), (2, 3), (3, 2)])
        pp, qq = rand_pol(rng, Lr, Vr), rand_pol(rng, Lr, Vr)
        T = seq_law(qq, Lr, Vr); D = seq_law(pp, Lr, Vr)
        assert tv(spec(D, pp, qq, Lr, Vr, use_residual=True), T) == 0
        worst_st = max(worst_st, float(tv(spec(D, pp, qq, Lr, Vr), T)))
        u = tuple(Fr(rng.randint(1, 99), 100) for _ in range(Lr))
        worst_fix = max(worst_fix, float(tv(spec(D, pp, qq, Lr, Vr, u=u), T)))
        rr = rand_pol(rng, Lr, Vr)
        e2 = spec(spec(D, pp, qq, Lr, Vr), qq, rr, Lr, Vr)
        worst2 = max(worst2, float(tv(e2, seq_law(rr, Lr, Vr))))
    print(f"200 random cases (L,V in (2,2),(2,3),(3,2)): control TV 0 in all; max TV stated l=1 {worst_st:.4f}; "
          f"max TV code fixed-u l=1 {worst_fix:.4f}; max TV stated after two epochs {worst2:.4f}")
