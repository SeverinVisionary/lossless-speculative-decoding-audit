"""E3a v2 (2026-11-24). AI-prepared; all N are ESTIMATES.
Two targets, both alpha = 0.01-equivalent, power 0.8:
  K_PRE    = 2.576 + 0.842 = 3.42 : one PRESPECIFIED two-sided test at the defect's cell (a test a paper could run
             if it knew where to look).
  K_SCREEN = 5 + 0.842 = 5.84     : our A5 screen, max over 50 cells >= 5 (any-cell rule; the AR gate ignored).
Selection: an observed max over 50 cells overstates the cell's true z by up to E max|N(0,1)| over 50 ~ 2.25 under
the null part, so each row gives a range: deflated z_lo = max(z_obs - 2.25, 0) (pessimistic) .. z_obs (raw).
N(z) = N0 * (K / z)^2 per arm, one-sample against the exact target law. Real-model rows only use real-model z."""
import numpy as np
from scipy.stats import norm
K_PRE, K_SCREEN, INFL = norm.ppf(0.995) + norm.ppf(0.8), 5 + norm.ppf(0.8), 2.25
def rng_n(z, N0, K):
    lo, hi = N0 * (K / z) ** 2, (N0 * (K / max(z - INFL, 1e-9)) ** 2 if z > INFL else float("inf"))
    return lo, hi
rows = {  # row: (label, z_obs, N0 trajectories per arm, real model?)
 "23": ("SpecTr-GBV K=3 paper scale (W9.2)", 6.70, 7_070, True),
 "23w7": ("SpecTr-GBV K=2 SmolLM2 (W7)", 96.4, 13_908, True),
 "25": ("Sequoia paper scale (W9.4)", 26.35, 9_593, True),
 "25b": ("Sequoia SpecInfer baseline paper scale (W10)", 38.4, 4_604, True),
 "30i": ("TPP-SD intervals, authors' checkpoints (A10)", 69.0, 80_000, True),
 "30k": ("TPP-SD types O-E, authors' checkpoints (A10)", 19.99, 80_000, True),
 "9": ("SCD synthetic", 82.1, 200_000, False),
 "24": ("GLS synthetic (min)", 29.0, 200_000, False),
 "22b": ("PEARL synthetic", 114.8, 200_000, False),
 "2": ("SJD-PAC recycled siblings (N=1e6)", 6.45, 1_000_000, False),
}
print(f"K_PRE {K_PRE:.2f}  K_SCREEN {K_SCREEN:.2f}  selection inflation {INFL}")
for r, (lab, z, N0, real) in rows.items():
    a = rng_n(z, N0, K_PRE); b = rng_n(z, N0, K_SCREEN)
    f = lambda x: "inf" if x == float("inf") else f"{x:,.0f}"
    print(f"{r:5s} {lab:46s} z {z:6.2f} N0 {N0:>9,} {'real' if real else 'synth'}  "
          f"prespecified {f(a[0])}-{f(a[1])}  screen {f(b[0])}-{f(b[1])}")
# DSBD S4: combined chi2 over prompts, authors' driver (OPT-125m/350m, layer 1). Report p and per-width n per prompt.
print("DSBD S4: W2 dsbd vs iid chi2 537.3/101 p 1.1e-60; W3 1205.8/240 p 2.3e-128 (8 prompts, ~2,036 beams per prompt per arm)")
# TPP-SD at the paper's own Wasserstein N = 100: expected interval z for our PIT statistic
print("TPP-SD intervals at N=100 trajectories: z ~ %.1f (raw) / %.1f (deflated)" % (69.0*np.sqrt(100/80000), (69.0-INFL)*np.sqrt(100/80000)))
print("TPP-SD types at N=100: z ~ %.2f" % (19.99*np.sqrt(100/80000)))
