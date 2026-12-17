"""DSBD row 29: two-sample chi-square of layer-1 beam multisets, shipped (dsbd) vs the repository's beam_ar baseline,
per prompt, summed over the 8 prompts, from the stored S4 shard counts. Cells (multisets) with pooled count < 5 are
merged into one cell per prompt. Also shipped vs iid_T1 for reference. usage: python3 -I dsbd_two_sample.py RESULTS_DIR"""
import sys, json, glob, collections, math
from scipy.stats import chi2
root = sys.argv[1]
for W in ("W2", "W3"):
    tot = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for f in glob.glob(f"{root}/{W}/s4_shard*.json"):
        d = json.load(open(f))
        for pi, arms in d["counts"][W].items():
            for arm, v in arms.items():
                tot[pi][arm].update(v["ms"])
    for a, b in (("dsbd", "beam_ar"), ("dsbd_wr2", "beam_ar"), ("iid_T1", "beam_ar"), ("dsbd", "iid_T1")):
        X2, df, na, nb = 0.0, 0, 0, 0
        for pi in sorted(tot):
            A, B = tot[pi].get(a, collections.Counter()), tot[pi].get(b, collections.Counter())
            n1, n2 = sum(A.values()), sum(B.values())
            if n1 == 0 or n2 == 0: continue
            na += n1; nb += n2
            cells, small = [], [0, 0]
            for k in set(A) | set(B):
                if A[k] + B[k] >= 5: cells.append((A[k], B[k]))
                else: small[0] += A[k]; small[1] += B[k]
            if sum(small): cells.append(tuple(small))
            N = n1 + n2
            for o1, o2 in cells:
                t = o1 + o2
                for o, n in ((o1, n1), (o2, n2)):
                    e = t * n / N; X2 += (o - e) ** 2 / e
            df += len(cells) - 1
        print(f"{W} {a} vs {b}: n={na}/{nb} chi2={X2:.1f} df={df} p={chi2.sf(X2, df):.3g}", flush=True)
