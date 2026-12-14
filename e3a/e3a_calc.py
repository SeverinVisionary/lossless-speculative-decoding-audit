"""E3A helper: rough minimum-N estimates. All outputs are ESTIMATES.
Rule: measured max|z| at N0 trajectories (vs exact target law, one-sample) scales ~ sqrt(N);
need expected z = z_{1-a/2} + z_{power} = 2.576 + 0.842 = 3.418 (alpha .01 two-sided, power .8).
N_one = N0*(3.418/z)^2 ; two-sample vs an AR arm of equal size ~ 2*N_one per arm.
Caveats: max over cells (selection), synthetic laws chosen by us, real models differ."""
from scipy.stats import norm, binom
za = norm.ppf(1-0.005); zb = norm.ppf(0.8); k = za+zb
rows = {  # name: (z, N0)
 "SCD TV.080": (82.1,200_000), "SCD TV.073": (74.9,200_000),
 "GBV K2 synth": (55.3,200_000), "GBV K1 synth": (49.8,200_000),
 "GBV K3 paper-scale (our W9.2)": (6.70,7_070),
 "Sequoia synth": (161,200_000), "Sequoia W9.4 paper-scale": (26.35,9_593),
 "SpecExec trim_budget perm": (46.0,20_000),
 "GLS synth min": (29,200_000), "GLS synth max": (134,200_000),
 "PEARL synth": (114.8,200_000),
 "SJD-PAC synth 1": (45.8,200_000), "SJD-PAC synth 2": (79.9,200_000),
 "SJD-PAC 2nd defect (N=1e6,z6.45)": (6.45,1_000_000),
}
print("k =",round(k,3))
for n,(z,N0) in rows.items():
    n1 = N0*(k/z)**2
    print(f"{n:38s} z={z:7.2f} N0={N0:>9,} N_one~{n1:>9,.0f}  N_two/arm~{2*n1:>9,.0f}")
# DSBD toy cell: P(a,a) 7/16 vs 9/16
p1,p2=7/16,9/16; d=p2-p1
n=(k**2)*(p1*(1-p1)+p2*(1-p2))/d**2
print("DSBD toy cell two-sample per arm ~",round(n))
# TPP-SD sign test on D^k_WS: SD > AR in 8 of 12 cells
print("TPP sign test P(X>=8|12,.5) =",round(1-binom.cdf(7,12,.5),3))
# binomial SEs
import math
for nm,p,N in [("DSBD SQuAD EM .86 (N unknown; N=100 illustrative)",.86,100),("DSBD Spider EA .31 N=100 illustr.",.31,100),
               ("PEARL HumanEval pass-like p=.5 N=164",.5,164),("GSM8K p=.5 N=100",.5,100)]:
    print(nm,"SE =",round(math.sqrt(p*(1-p)/N),3))
# TPP: null TV between two N=100 empirical histograms over K equiprobable types
import numpy as np
rng=np.random.default_rng(0)
for K in (10,16,22):
    t=[0.5*np.abs(np.bincount(rng.integers(0,K,100),minlength=K)/100-np.bincount(rng.integers(0,K,100),minlength=K)/100).sum() for _ in range(2000)]
    print("TPP null TV K=%d N=100: mean %.3f p95 %.3f"%(K,np.mean(t),np.quantile(t,.95)))
# KS: n implied by D_KS ~ .87/sqrt(n) mean under H0
for D in (.03,.05,.08): print("D_KS",D,"-> n~",round((0.87/D)**2))
