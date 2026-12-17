"""C2d (row 23): off-top first tokens per arm, exact Poisson tails, Fisher shipped vs full64, first-position residual
reach, and the decision rule of confirm/c2d/README.md (fixed before launch).
usage: python3 -I c2d_f64.py TRAJ_JSONL[.gz] REF_FIRST_TOKEN_JSON"""
import sys, json, gzip
from scipy.stats import poisson, fisher_exact
op = gzip.open if sys.argv[1].endswith(".gz") else open
ref = {i: r for i, r in enumerate(json.load(open(sys.argv[2])))}
ref = {r.get("prompt", i): r for i, r in ref.items()}
A = {}
for line in op(sys.argv[1], "rt"):
    t = json.loads(line); r = ref[t["prompt"]]
    a = A.setdefault(t["arm"], {"n": 0, "O": 0, "E": 0.0, "res0": 0, "off_from_res0": 0})
    a["n"] += 1; a["E"] += 1.0 - r["top_p"][0]
    res0 = any(ev[0] == "res" and ev[1] == 0 for ev in t["trace"])
    a["res0"] += res0
    if t["tok"][0] != r["top_ids"][0]:
        a["O"] += 1; a["off_from_res0"] += res0
tail = {}
for arm in ("shipped", "full64"):
    a = A[arm]; tail[arm] = poisson.sf(a["O"] - 1, a["E"]) if a["O"] else 1.0
    print(f"{arm:8s} n={a['n']} O={a['O']} E={a['E']:.3f} P(X>=O)={tail[arm]:.2e} residual@0={a['res0']} "
          f"off-top from residual@0={a['off_from_res0']}")
s, b = A["shipped"], A["full64"]
fis = fisher_exact([[s["O"], s["n"] - s["O"]], [b["O"], b["n"] - b["O"]]])[1]
print(f"Fisher(shipped, full64) p={fis:.2e}")
if tail["shipped"] >= 1e-6: v = "INCONCLUSIVE (shipped excess not replicated)"
elif tail["full64"] >= 1e-3 and fis < 1e-6: v = "float32 block masses"
elif tail["full64"] < 1e-6: v = "not precision"
else: v = "INCONCLUSIVE"
print("DECISION:", v)
