"""C2b (row 23): off-top first tokens per arm against the reference law, exact Poisson tails, and Fisher exact
tests against `shipped`, with the decision rule of confirm/c2b/README.md (fixed before launch).
usage: python3 -I c2b_attr.py TRAJ_JSONL[.gz] REF_FIRST_TOKEN_JSON"""
import sys, json, gzip
from scipy.stats import poisson, fisher_exact
op = gzip.open if sys.argv[1].endswith(".gz") else open
ref = {i: r for i, r in enumerate(json.load(open(sys.argv[2])))}
ref = {r.get("prompt", i): r for i, r in ref.items()}
arms = {}
for line in op(sys.argv[1], "rt"):
    t = json.loads(line); r = ref[t["prompt"]]
    a = arms.setdefault(t["arm"], {"n": 0, "O": 0, "E": 0.0, "prompts": set()})
    a["n"] += 1; a["E"] += 1.0 - r["top_p"][0]
    if t["tok"][0] != r["top_ids"][0]:
        a["O"] += 1; a["prompts"].add(t["prompt"])
tail = {}
for arm in ("shipped", "shipped64", "fixres"):
    a = arms[arm]; tail[arm] = poisson.sf(a["O"] - 1, a["E"]) if a["O"] else 1.0
    print(f"{arm:9s} n={a['n']} O={a['O']} E={a['E']:.3f} P(X>=O)={tail[arm]:.2e} prompts_with_offtop={len(a['prompts'])}")
fis = {}
for arm in ("shipped64", "fixres"):
    s, b = arms["shipped"], arms[arm]
    fis[arm] = fisher_exact([[s["O"], s["n"] - s["O"]], [b["O"], b["n"] - b["O"]]], alternative="two-sided")[1]
    print(f"Fisher(shipped,{arm}) p={fis[arm]:.2e}")
if tail["shipped"] >= 1e-6: verdict = "INCONCLUSIVE (shipped excess not replicated)"
else:
    attr = [name for arm, name in (("shipped64", "precision"), ("fixres", "residual formula"))
            if tail[arm] >= 1e-3 and fis[arm] < 1e-6]
    if attr: verdict = "attributed: " + " + ".join(attr)
    elif tail["shipped64"] < 1e-6 and tail["fixres"] < 1e-6: verdict = "neither precision nor residual formula"
    else: verdict = "INCONCLUSIVE"
print("DECISION:", verdict)
