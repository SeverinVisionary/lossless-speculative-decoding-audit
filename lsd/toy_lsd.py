"""Row 4 (LSD, arXiv 2606.02455v1) S3 toy: 1-D harmonic Langevin, ABOBA, out-of-order pipelined verification
(AI-prepared).

Pinned code: facebookresearch/LSD@c18a65509417e7208ed08b5f5fd06e736b7ee902
  src/lsd/integrators.py (sha256 2797b8b2...), src/lsd/verifiers.py (943caf46...), src/lsd/likelihoods.py (442c42f1...).
Nothing from the repo is imported or run (it needs ray + ase); the code path is re-typed below with line citations.

Model: one particle, m = 1, kT = 1. Target force F(q) = -k_t q; draft force F~(q) = -k_d q + c (deliberately poor, so
rejections are frequent). The target chain is the code's own ABOBA step with target forces (integrators.py L512-540),
which is linear-Gaussian, so the law of (q_T, p_T) from a fixed x_0 is an exact bivariate normal.

Arms
  A. one-step (vectorised, N = 1e6): draft step + verify_step (verifiers.py L664-728) with draft_override_method
     "reflect" (likelihoods.py L237-267) and "rejection_resample" (L193-234). Target: one exact ABOBA target step.
  B. pipeline (code path): BaseSpeculativeLangevin.step / _draft_step (integrators.py L119-152, L189-244),
     Verifier.update / schedule_verification / _schedule (verifiers.py L327-487) with W workers, random verification
     durations (so returns arrive out of order and are processed in random order within a poll), speculative error
     correction on (default, integrators.py L39, L147, L217; verifiers.py L672, L689), forces_slack = 0 (default).
     Law of the T-th committed state vs the exact target Gaussian.
  C. power check: arm B with the flush on rejection removed (verifiers.py L388-395 skipped), which must fail.
  control: direct sequential target ABOBA, same N.
Statistic: PIT of the Mahalanobis^2 (chi^2_2) and of the marginals of q_T, p_T; KS sqrt(N)*D, max |z| over 50 bins.
"""
import heapq
import math
import sys
from collections import deque

import numpy as np
from scipy import stats

SEED = 20261121
DT, FR, KT, M = 0.5, 0.4, 1.0, 1.0
K_T, K_D, C_D = 1.0, 0.55, 0.35
E = math.exp(-FR * DT)
SIG = math.sqrt(-M * KT * math.expm1(-2 * FR * DT))  # integrators.py L514
X0 = (0.8, -0.3)


def F_t(q):
    return -K_T * q


def F_d(q):
    return -K_D * q + C_D


def mu_dp(forces, p):  # integrators.py L512
    return math.expm1(-FR * DT) * p + (1 + E) * DT / 2 * forces


def pit_stats(u):
    u = np.asarray(u)
    n = u.size
    ks = stats.kstest(u, "uniform").statistic
    counts = np.histogram(u, bins=50, range=(0, 1))[0]
    pr = 1 / 50
    z = (counts - n * pr) / math.sqrt(n * pr * (1 - pr))
    return math.sqrt(n) * ks, float(np.max(np.abs(z)))


def exact_law(T):
    """ABOBA with target force: x' = A x + b * SIG * xi."""
    a = DT / (2 * M)
    # q_half = q + a p ; F = -K_T q_half ; p' = p + mu_dp(F, p) + SIG xi ; q' = q_half + a p'
    Ah = np.array([[1, a], [0, 1]])
    Fq = -K_T * Ah[0]  # force as a linear functional of (q, p)
    Pp = np.array([0, 1]) + math.expm1(-FR * DT) * np.array([0, 1]) + (1 + E) * DT / 2 * Fq
    Q = Ah[0] + a * Pp
    A = np.vstack([Q, Pp])
    b = np.array([a, 1.0])
    mean = np.array(X0, float)
    cov = np.zeros((2, 2))
    for _ in range(T):
        mean = A @ mean
        cov = A @ cov @ A.T + SIG ** 2 * np.outer(b, b)
    return mean, cov


def score(xs, T):
    mean, cov = exact_law(T)
    w = xs - mean
    if T == 1:  # from a fixed x_0 one step is rank-1 (q_1 is affine in p_1): use the p marginal only
        nan = (float("nan"), float("nan"))
        return (nan, pit_stats(stats.norm.cdf(w[:, 0] / math.sqrt(cov[0, 0]))),
                pit_stats(stats.norm.cdf(w[:, 1] / math.sqrt(cov[1, 1]))), w.mean(0), np.cov(w.T) - cov)
    m2 = np.einsum("ij,jk,ik->i", w, np.linalg.inv(cov), w)
    return (pit_stats(stats.chi2.cdf(m2, 2)), pit_stats(stats.norm.cdf(w[:, 0] / math.sqrt(cov[0, 0]))),
            pit_stats(stats.norm.cdf(w[:, 1] / math.sqrt(cov[1, 1]))), w.mean(0), np.cov(w.T) - cov)


# ------------------------------------------------------------------ Arm A: one step, vectorised
def one_step(rng, n, method):
    q0, p0 = X0
    a = DT / (2 * M)
    qh = q0 + a * p0  # L524-525
    off = 0.0
    md = mu_dp(F_d(qh) + off, p0)  # L216-224 (draft likelihood, forces + offset)
    dp = md + SIG * rng.standard_normal(n)  # likelihoods.py L185
    mt = mu_dp(F_t(qh), p0)  # verifiers.py L670, L682-688 (slack 0)
    llt = -0.5 * ((dp - mt) / SIG) ** 2
    lld = -0.5 * ((dp - md) / SIG) ** 2
    ratio = np.exp(llt - lld)  # likelihoods.py L90-93
    u = rng.random(n)
    rej = ~((ratio > 1.0) | (u < ratio))  # verifiers.py L699
    if method == "reflect":  # likelihoods.py L253-266 (1-D: unit normal = sign(mt - md))
        nrm = math.copysign(1.0, mt - md)
        z = (dp - md) / SIG
        dpn = (z - 2 * (z * nrm) * nrm) * SIG + mt
    else:  # likelihoods.py L210-224, batch 128, first accepted proposal
        dpn = np.empty(n)
        idx = np.nonzero(rej)[0]
        todo = idx
        for _ in range(100):
            if todo.size == 0:
                break
            prop = mt + SIG * rng.standard_normal((todo.size, 128))
            r = np.exp(-0.5 * ((prop - md) / SIG) ** 2 + 0.5 * ((prop - mt) / SIG) ** 2)
            diff = 1 - r - rng.random((todo.size, 128))
            first = (diff > 0).argmax(1)
            ok = diff[np.arange(todo.size), first] > 0
            dpn[todo[ok]] = prop[np.arange(todo.size), first][ok]
            todo = todo[~ok]
        assert todo.size == 0
    dp = np.where(rej, dpn, dp)
    p1 = p0 + dp  # L534-537
    q1 = qh + DT * p1 / (2 * M)  # L539-540
    return np.stack([q1, p1], 1), rej.mean()


def direct(rng, n, T):
    q = np.full(n, X0[0]); p = np.full(n, X0[1])
    for _ in range(T):  # integrators.py L600-622 (LangevinABOBA) with target force
        q = q + DT * p / (2 * M)
        f = F_t(q)
        p = p + f * DT / 2
        p = E * p
        p = p + SIG * rng.standard_normal(n)
        p = p + f * DT / 2
        q = q + DT * p / (2 * M)
    return np.stack([q, p], 1)


# ------------------------------------------------------------------ Arm B: the pipeline
class Step:
    __slots__ = ("id", "draft_forces", "pre", "dp", "post", "rejected", "force_error")

    def __init__(self, id, draft_forces, pre, dp, post, force_error):
        self.id, self.draft_forces, self.pre, self.dp, self.post = id, draft_forces, pre, dp, post
        self.rejected, self.force_error = False, force_error

    def copy(self):
        s = Step(self.id, self.draft_forces, self.pre, self.dp, self.post, self.force_error)
        s.rejected = self.rejected
        return s

    def __lt__(self, other):  # verifiers.py L95-96
        return self.id < other.id


class Sim:
    def __init__(self, rng, W, B, ec, flush=True):
        self.rng, self.W, self.B, self.ec, self.flush = rng, W, B, ec, flush
        # integrator
        self.atoms = X0
        self.offset = 0.0
        self.counter = 0
        self.clock = 0.0
        # verifier (reset_step_buffers L225-242)
        self.idle = list(range(W))
        self.pending = {}  # ref -> (finish_time, worker, result)
        self.ref = 0
        self.eligible = set()
        self.queue = deque(maxlen=B)
        self.cv = []
        self.verified = deque()
        self.head = None

    # ---- worker: verify_step (verifiers.py L664-728), reflect override
    def verify(self, step):
        q, p = step.pre
        tf = F_t(q)  # L670
        corrected = step.draft_forces + step.force_error  # L671-672
        md = mu_dp(corrected, p)  # L673-680
        mt = mu_dp(tf, p)  # L682-688, slack 0 (L738-740 adds 0)
        step.force_error = tf - step.draft_forces  # L689
        ratio = math.exp(-0.5 * ((step.dp - mt) / SIG) ** 2 + 0.5 * ((step.dp - md) / SIG) ** 2)  # L691-695
        if not (ratio > 1.0 or self.rng.random() < ratio):  # L699
            step.rejected = True
            step.post = None
            z = (step.dp - md) / SIG
            nrm = math.copysign(1.0, mt - md) if mt != md else 0.0
            step.dp = (z - 2 * z * nrm * nrm) * SIG + mt  # likelihoods.py L253-266
        return step

    # ---- integrator helpers (integrators.py)
    @staticmethod
    def post_sampling(qh, p, dp):  # L527-540
        p = p + dp
        return qh + DT * p / (2 * M), p

    def set_from_step(self, step):  # L170-187
        if step is not None and step.post is not None:
            self.atoms = step.post
        elif step is not None:
            qh, p = step.pre
            self.atoms = self.post_sampling(qh, p, step.dp)

    def draft_step(self, cur):  # L189-244
        self.set_from_step(cur)
        q, p = self.atoms
        qh = q + DT * p / (2 * M)  # L518-525
        forces = F_d(qh)  # L214
        md = mu_dp(forces + self.offset, p)  # L216-223
        dp = md + SIG * self.rng.standard_normal()  # L224, likelihoods.py L185
        post = self.post_sampling(qh, p, dp)  # L229-231
        self.atoms = post
        st = Step(self.counter, forces, (qh, p), dp, post, self.offset)  # L233-241
        self.counter += 1
        self.clock += 1.0  # draft call costs one time unit
        return st

    # ---- verifier (verifiers.py)
    def update(self):  # L327-422
        rejected_any = False
        if not self.pending:
            return rejected_any
        ready = [r for r, (t, _, _) in self.pending.items() if t <= self.clock]
        self.rng.shuffle(ready)  # ray.wait order is not relied upon
        for r in ready:
            _, w, step = self.pending.pop(r)
            self.idle.append(w)
            sid = step.id
            if sid not in self.eligible:
                continue  # L373-375
            self.eligible.remove(sid)
            if step.rejected:
                rejected_any = True
                if self.flush:
                    self.eligible = {s for s in self.eligible if s < sid}  # L388
                    self.cv = [s for s in self.cv if s.id < sid] + [step]  # L390-392
                    heapq.heapify(self.cv)
                    self.queue.clear()  # L394
                    self.head = step  # L395
                else:
                    heapq.heappush(self.cv, step)
            else:
                heapq.heappush(self.cv, step)  # L398
            while self.cv:  # L400-420
                nxt = min(self.eligible) if self.eligible else None
                cand = self.cv[0]
                if nxt is None or cand.id < nxt:
                    heapq.heappop(self.cv)
                    self.verified.append(cand)
                else:
                    break
        return rejected_any

    def _schedule(self, step):  # L424-440
        w = self.idle.pop()
        dur = self.rng.uniform(0.5, 3.0 * self.W)  # verification much slower than drafting, highly variable
        self.pending[self.ref] = (self.clock + dur, w, self.verify(step.copy()))  # Ray snapshots the argument
        self.ref += 1
        self.eligible.add(step.id)

    def schedule_verification(self, step):  # L442-487
        if len(self.idle) == 0 and len(self.queue) >= self.B:
            self.clock = max(self.clock, min(t for t, _, _ in self.pending.values()))  # ray.wait(num_returns=1)
            if self.update():
                return
        while self.queue and self.idle:
            self._schedule(self.queue.popleft())
        if self.idle:
            self._schedule(step)
        else:
            self.queue.append(step)
        self.head = step

    def step(self):  # integrators.py L119-152
        self.update()
        nxt = self.verified.popleft() if self.verified else None
        while nxt is None:
            cur = self.head
            new = self.draft_step(cur)
            self.schedule_verification(new)
            self.update()
            nxt = self.verified.popleft() if self.verified else None
        self.offset = nxt.force_error if self.ec else 0.0  # L147
        self.set_from_step(nxt)  # L152
        return nxt.rejected


def run_pipeline(seed, n, T, W, B, ec, flush=True):
    rng = np.random.default_rng(seed)
    out = np.empty((n, 2))
    rej = 0
    for i in range(n):
        s = Sim(rng, W, B, ec, flush)
        for _ in range(T):
            rej += s.step()
        out[i] = s.atoms
    return out, rej / (n * T)


def fmt(name, res, extra=""):
    (c2, cq, cp, mw, dcov) = res
    print(f"  {name:<44} chi2-PIT KS*sqrtN {c2[0]:6.3f} max|z| {c2[1]:5.2f} | q: {cq[0]:6.3f} {cq[1]:5.2f} | "
          f"p: {cp[0]:6.3f} {cp[1]:5.2f} | mean shift ({mw[0]:+.4f}, {mw[1]:+.4f}) max|dCov| {np.abs(dcov).max():.4f} {extra}")


def main():
    n_pipe = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    T = 5
    print(f"seed {SEED}; dt {DT}, friction {FR}, kT {KT}; target k {K_T}; draft k {K_D}, offset {C_D}")
    rng = np.random.default_rng(SEED)
    print("Arm A, one step (N = 1e6), vs exact one-step target law:")
    for method in ("reflect", "rejection_resample"):
        xs, rr = one_step(rng, 1_000_000, method)
        fmt(f"code verify_step, {method}", score(xs, 1), f"rej {rr:.3f}")
    fmt("control: direct target ABOBA", score(direct(rng, 1_000_000, 1), 1))
    print(f"Arm B, pipeline, T = {T} committed steps, N = {n_pipe:,} trajectories each:")
    for (W, B, ec) in ((3, 0, True), (4, 2, True), (3, 0, False)):
        xs, rr = run_pipeline(SEED + 10 * W + B + int(ec), n_pipe, T, W, B, ec)
        fmt(f"code pipeline W={W} buffer={B} EC={ec}", score(xs, T), f"rej {rr:.3f}")
    fmt(f"control: direct target ABOBA, T = {T}", score(direct(rng, n_pipe, T), T))
    n_pow = min(n_pipe, 200_000)
    xs, rr = run_pipeline(SEED + 99, n_pow, T, 3, 0, True, flush=False)
    fmt(f"power check: no flush on rejection (N={n_pow:,})", score(xs, T), f"rej {rr:.3f}")
    print("Reference: KS*sqrtN under H0 median ~0.83, 99th pct ~1.63; max|z| over 50 bins 99th pct ~3.5.")


if __name__ == "__main__":
    main()
