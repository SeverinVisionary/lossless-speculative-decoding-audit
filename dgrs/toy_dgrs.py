"""Row 9 (D-GRS, arXiv 2609.17691v1) S3 toy: 1-D / 3-D Gaussian exactness of the verification rule (AI-prepared).

Pinned code: marcellobullo/tree-specdiff@6b8e68fcc1cd9e048fb5d47960a549643a256542
  specdiff/verifiers/dgrs.py (sha256 968e561f...), specdiff/verifiers/rank1.py (90ce64b5...), specdiff/sampler.py.
Nothing from the repo is imported or run; the code path is re-typed below with line citations.

Setting (paper eq. 8 / rank-1 reduction): P = N(0, 1) proposal, Q = N(delta, 1) target in the projected coordinate.
Arms
  stated : Algorithm 3 / eq. 17, output density computed by numerical quadrature, with lambda_k, G_k obtained by
           quadrature of (q - lambda p)_+ (not from the closed forms the code uses).
  code   : Monte Carlo re-type of dgrs.py L134-185 (beta L145-146, accept u < beta L153, level/mass L161-176,
           residual inverse-CDF bisection L39-78), rank1.py L126-153 (tau, project, reconstruct).
  control: reflection maximal coupling (paper Alg. 2; known exact), and direct N(delta, 1) draws (noise floor).
  perp   : 3-D version with the orthogonal component of child 1 ("first", rank1.py L172-174, default dgrs.py L113)
           or the nearest projection (L172), checked by the chi^2_3 PIT of the whitened output.
  tree   : sampler.py L187-367 walk (draft K=2, L=2 tree, verify level by level, descend into the accepted child,
           stop on first rejection), linear target drift, delayed-drift proposal; law of Y_4 vs the exact Gaussian.
Statistic: PIT under the target; KS sqrt(N)*D, max |z| over 50 equiprobable bins, z of the mean.
"""
import math
import sys

import numpy as np
from scipy import stats
from scipy.special import erfc

SEED = 20261121
N = 1_000_000


def sf(x):  # ops.py L369-371
    return 0.5 * erfc(np.asarray(x, dtype=float) / math.sqrt(2.0))


def pit_stats(u):
    u = np.sort(np.asarray(u))
    n = u.size
    ks = stats.kstest(u, "uniform").statistic
    counts = np.histogram(u, bins=50, range=(0, 1))[0]
    p = 1 / 50
    z = (counts - n * p) / math.sqrt(n * p * (1 - p))
    zmean = (u.mean() - 0.5) / math.sqrt(1 / 12 / n)
    return math.sqrt(n) * ks, float(np.max(np.abs(z))), zmean


# ------------------------------------------------------------------ stated rule by quadrature
def stated_tv(delta, K):
    s = np.linspace(-14.0, 14.0 + delta, 1_400_001)
    ds = s[1] - s[0]
    p = stats.norm.pdf(s)
    q = stats.norm.pdf(s, loc=delta)
    rho = q / p
    lam, G = 0.0, 1.0
    out = np.zeros_like(s)
    Gs = []
    for _ in range(K):
        beta = np.minimum(1.0, np.maximum(rho - lam, 0.0) / G)
        out += G * p * beta
        lam = lam + G
        G = np.trapezoid(np.maximum(q - lam * p, 0.0), dx=ds)
        Gs.append(G)
    out += np.maximum(q - lam * p, 0.0)
    return 0.5 * np.trapezoid(np.abs(out - q), dx=ds), Gs


def code_masses(delta, K):  # dgrs.py L136-176 (scalar recursion, closed forms)
    level, mass, out = 0.0, 1.0, []
    for _ in range(K):
        level += mass
        tau = math.log(level) / delta
        mass = min(mass, max(float(sf(tau - 0.5 * delta) - level * sf(tau + 0.5 * delta)), 0.0))
        out.append(mass)
    return level, out


# ------------------------------------------------------------------ code path, vectorised over samples
def code_scalar(delta, S, U, ures):
    """S, U: (n, K) projections and uniforms; ures: (n,) residual uniform. delta: scalar or (n,) array > 0."""
    n, K = S.shape
    delta = np.broadcast_to(np.asarray(delta, float), (n,))
    half = 0.5 * delta
    level = np.zeros(n)
    mass = np.ones(n)
    out = np.full(n, np.nan)
    idx = np.full(n, -1)
    alive = np.ones(n, bool)
    for k in range(K):
        rho = np.exp(np.minimum(delta * (S[:, k] - half), 700.0))  # L145
        beta = np.where(mass <= 0.0, 0.0, np.minimum(1.0, np.maximum(rho - level, 0.0) / np.where(mass > 0, mass, 1)))
        acc = alive & (U[:, k] < beta)  # L153
        out[acc] = S[acc, k]
        idx[acc] = k
        alive &= ~acc
        level = level + mass  # L161
        tau = np.log(level) / delta  # L162, rank1.py L142
        mass = np.minimum(mass, np.maximum(sf(tau - half) - level * sf(tau + half), 0.0))  # L169-176
    r = alive
    if r.any():
        d, lv, ms, u = delta[r], level[r], mass[r], ures[r]
        thr = np.log(lv) / d + 0.5 * d  # L55
        tgt = u * ms  # L56

        def cdf(x):  # L58-61
            return (sf(thr - d) - sf(x - d)) - lv * (sf(thr) - sf(x))

        lo, hi = thr.copy(), thr + 1.0  # L66
        for _ in range(12):  # L67-68 doubling (cap 64)
            grow = (cdf(hi) < tgt) & (hi - thr < 64.0)
            hi = np.where(grow, thr + 2.0 * (hi - thr), hi)
        for _ in range(200):  # L70-77 (per-element early stop only stops refinement below 1e-13)
            mid = 0.5 * (lo + hi)
            below = cdf(mid) < tgt
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        res = 0.5 * (lo + hi)
        zero = ms <= 0.0  # L179-183
        res = np.where(zero, np.log(lv) / d + 0.5 * d, res)
        out[r] = res
    return out, idx


def rmc(delta, S, U):
    rho = np.exp(delta * (S - 0.5 * delta))
    return np.where(U <= np.minimum(1.0, rho), S, delta - S)


def main():
    rng = np.random.default_rng(SEED)
    print(f"seed {SEED}, N = {N:,} per arm")
    print("1-D scalar rule (target N(delta,1)):")
    print(f"{'delta':>5} {'K':>2} | {'TV stated (quad)':>16} {'max|G_code-G_quad|':>18} | "
          f"{'code: KS*sqrtN':>14} {'max|z|':>6} {'z_mean':>6} {'acc':>6} | {'RMC: KS*sqrtN':>13} {'max|z|':>6} | "
          f"{'direct: KS*sqrtN':>16} {'max|z|':>6}")
    rows = []
    for delta in (0.3, 1.0, 2.5):
        for K in (1, 2, 4, 8):
            tv, Gq = stated_tv(delta, K)
            _, Gc = code_masses(delta, K)
            gdiff = max(abs(a - b) for a, b in zip(Gq, Gc))
            S = rng.standard_normal((N, K))
            U = rng.random((N, K))
            y, idx = code_scalar(delta, S, U, rng.random(N))
            c = pit_stats(stats.norm.cdf(y - delta))
            acc = float(np.mean(idx >= 0))
            yr = rmc(delta, S[:, 0], U[:, 0])
            r = pit_stats(stats.norm.cdf(yr - delta))
            yd = rng.standard_normal(N) + delta
            d = pit_stats(stats.norm.cdf(yd - delta))
            print(f"{delta:5.1f} {K:2d} | {tv:16.2e} {gdiff:18.2e} | {c[0]:14.3f} {c[1]:6.2f} {c[2]:6.2f} "
                  f"{acc:6.4f} | {r[0]:13.3f} {r[1]:6.2f} | {d[0]:16.3f} {d[1]:6.2f}   "
                  f"(theory acc 1-G_K+1 = {1 - Gc[-1]:.4f})")
            rows.append((delta, K, tv, gdiff, c, acc, 1 - Gc[-1]))

    print("\n3-D, orthogonal component policy (K = 4, delta = 1.0, sigma = 0.7); PIT of chi^2_3 of whitened output,")
    print("plus |corr| between the projected and orthogonal parts of the output:")
    d3, sig, K = 1.0, 0.7, 4
    e = np.array([0.6, -0.48, 0.64]); e /= np.linalg.norm(e)
    mu_p = np.array([0.2, 0.1, -0.3]); mu_q = mu_p + sig * d3 * e
    for policy in ("first", "nearest_projection"):
        Z = rng.standard_normal((N, K, 3))
        children = mu_p + sig * Z
        zc = (children - mu_p) / sig  # rank1.py L146-148
        s_hat = zc @ e
        perp = zc - s_hat[..., None] * e
        s, idx = code_scalar(d3, s_hat, rng.random((N, K)), rng.random(N))
        acc = idx >= 0
        out = np.empty((N, 3))
        out[acc] = children[np.nonzero(acc)[0], idx[acc]]
        rj = ~acc
        if policy == "first":
            j = np.zeros(rj.sum(), int)
        else:
            j = np.argmin(np.abs(s_hat[rj] - s[rj, None]), axis=1)
        out[rj] = mu_p + sig * (s[rj, None] * e + perp[np.nonzero(rj)[0], j])  # rank1.py L151-153
        w = (out - mu_q) / sig
        c = pit_stats(stats.chi2.cdf((w ** 2).sum(1), 3))
        spar = w @ e
        wperp = w - spar[:, None] * e
        corr = max(abs(np.corrcoef(spar, wperp[:, i])[0, 1]) for i in range(3))
        corr2 = max(abs(np.corrcoef(spar ** 2, wperp[:, i] ** 2)[0, 1]) for i in range(3))
        cp = pit_stats(stats.norm.cdf(spar))
        print(f"  {policy:>18}: chi2 PIT KS*sqrtN {c[0]:.3f} max|z| {c[1]:.2f}; projected PIT KS*sqrtN {cp[0]:.3f}; "
              f"max|corr| {corr:.1e}, squares {corr2:.1e} (1/sqrtN = {1 / math.sqrt(N):.1e}); "
              f"rejected fraction {rj.mean():.4f}")

    print("\nTree walk (sampler.py L187-367), K = 2, L = 2, N_steps = 4, target m_q(y) = (1 - g) y, sigma = 0.5,")
    print("proposal mean y_u + g*b(y_ref) with b(y) = -y and y_ref the state before the round root (delayed drift):")
    g, sig, Nst, Kt, y0 = 0.6, 0.5, 4, 2, 1.5
    Mt = N
    y = np.full(Mt, y0)
    prev = np.full(Mt, y0 + 0.7)
    n = np.zeros(Mt, int)
    traj = np.zeros((Mt, Nst + 1)); traj[:, 0] = y0
    while (n < Nst).any():
        act = np.nonzero(n < Nst)[0]
        root = traj[act, n[act]]
        yref = np.where(n[act] > 0, traj[act, np.maximum(n[act] - 1, 0)], y0 + 0.7)
        look = np.minimum(2, Nst - n[act])
        drift = -g * yref
        # Phase 1 (L214-231): level-1 children of root, level-2 children of each level-1 child
        c1 = root[:, None] + drift[:, None] + sig * rng.standard_normal((act.size, Kt))
        c2 = c1[:, :, None] + drift[:, None, None] + sig * rng.standard_normal((act.size, Kt, Kt))
        # Phase 3 level 1 (L328-367): verify at root
        mp, mq = root + drift, (1 - g) * root
        diff = (mq - mp) / sig
        dl = np.abs(diff); sg = np.where(diff >= 0, 1.0, -1.0)
        s1, i1 = code_scalar(np.maximum(dl, 1e-300), sg[:, None] * (c1 - mp[:, None]) / sig, rng.random((act.size, Kt)),
                             rng.random(act.size))
        degen = dl <= 1e-10  # dgrs.py L124-127
        y1 = np.where(degen, c1[:, 0], mp + sig * sg * s1)
        i1 = np.where(degen, 0, i1)
        traj[act, n[act] + 1] = y1
        committed = np.ones(act.size, int)
        go = (i1 >= 0) & (look >= 2)
        if go.any():
            a = np.nonzero(go)[0]
            u = c1[a, i1[a]]
            kids = c2[a, i1[a]]
            mp2, mq2 = u + drift[a], (1 - g) * u
            diff2 = (mq2 - mp2) / sig
            dl2 = np.abs(diff2); sg2 = np.where(diff2 >= 0, 1.0, -1.0)
            s2, i2 = code_scalar(np.maximum(dl2, 1e-300), sg2[:, None] * (kids - mp2[:, None]) / sig,
                                 rng.random((a.size, Kt)), rng.random(a.size))
            y2 = np.where(dl2 <= 1e-10, kids[:, 0], mp2 + sig * sg2 * s2)
            traj[act[a], n[act[a]] + 2] = y2
            committed[a] = 2
        n[act] += committed
    yN = traj[:, Nst]
    mean = (1 - g) ** Nst * y0
    var = sig ** 2 * sum((1 - g) ** (2 * j) for j in range(Nst))
    c = pit_stats(stats.norm.cdf((yN - mean) / math.sqrt(var)))
    y2m = traj[:, 2]
    m2 = (1 - g) ** 2 * y0; v2 = sig ** 2 * (1 + (1 - g) ** 2)
    c2s = pit_stats(stats.norm.cdf((y2m - m2) / math.sqrt(v2)))
    print(f"  Y_4: KS*sqrtN {c[0]:.3f} max|z| {c[1]:.2f} z_mean {c[2]:.2f}; Y_2: KS*sqrtN {c2s[0]:.3f} max|z| {c2s[1]:.2f}")
    print("\nReference: KS*sqrtN under H0 has median ~0.83 and 99th percentile ~1.63; max|z| over 50 bins has 99th pct ~3.5.")


if __name__ == "__main__":
    sys.exit(main())
