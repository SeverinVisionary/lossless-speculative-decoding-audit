"""Per-row minimum detectable effect (MDE) for the tested exonerations (H6). AI-prepared.
Rule used by W6 (PLAN.md S7): a case flags if max|z| vs the exact law > 3.5. MDE = the per-cell probability shift
delta whose expected z reaches 3.5 + 0.842 (power 0.8 at that cell, one cell, no multiplicity credit):
  delta(pi) = 4.342 * sqrt(pi (1 - pi) / N).
Reported at pi = 1/V (first token, mean cell), pi = 1/V^2 (two-token joint, mean cell) and pi = 0.5 (worst case).
A one-cell shift delta moves total variation by at least delta, so delta is also a TV bound for a one-cell defect."""
import math
Z = 3.5 + 0.842
d = lambda pi, n: Z * math.sqrt(pi * (1 - pi) / n)
ROWS = [  # (row, label, N per case, V values used)
    ("5 SJD original", "W6 T1", 200_000, [6]),
    ("12 OPT-Tree opt_eagle", "W6 T5", 200_000, [6]),
    ("14 EAGLE-2/3", "W6 T2", 200_000, [6]),
    ("15 HSD G", "W6 T7 G", 200_000, [5]),
    ("15 HSD S/E", "W6 T7 S/E", 200_000, [6]),
    ("22c JetSpec", "W6 T8", 200_000, [4, 5]),
    ("SpecDiff-2", "W6 T9", 200_000, [5]),
    ("T10 SpecInfer/SpecTr/Strong (multi-draft repo)", "W6 T10", 200_000, [6]),
    ("Lookahead", "W6 T4", 200_000, [4, 5]),
    ("13 SpecInfer baseline (spec_SI.py default)", "W6 T6 b", 200_000, [6]),
]
print("| Row | Test | N/case | V | δ first token (π=1/V) | δ two-token (π=1/V²) | δ worst cell (π=0.5) |")
print("|---|---|---|---|---|---|---|")
for r, t, n, vs in ROWS:
    for v in vs:
        print(f"| {r} | {t} | {n:,} | {v} | {d(1/v, n):.4f} | {d(1/v**2, n):.4f} | {d(0.5, n):.4f} |")
n = 1_000_000
print(f"\nMonte-Carlo toys at N = 1e6/arm (D-GRS, LSD): worst-cell δ = {d(0.5, n):.4f}; "
      f"KS sup-CDF MDE ≈ (1.628 + 0.842)/√N = {(1.628 + 0.842) / math.sqrt(n):.4f} (α 0.01, power 0.8).")
