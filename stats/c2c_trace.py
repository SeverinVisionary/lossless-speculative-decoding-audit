"""C2c (row 23): statistics 1-3 and the decision rule of confirm/c2c/README.md (fixed before launch).
1. Off-top first tokens O vs E = sum(1 - p_top) per arm, exact Poisson tails, Fisher shipped vs stated.
2. First-position residual reach O_res (trace 'res' with offset 0) vs E_res = sum of the Eq. 4 mass
   sum_x p(x)(1 - min(q/p, 1))^K. The first-position laws are fixed per prompt, so the exact mass recorded by any
   offset-0 'res' event of a prompt applies to every trajectory of that prompt. Prompts with no offset-0 'res' event
   get bounds from the 'end' event's top-5 target and draft probabilities (deviation: the plan assumed a per-
   trajectory mass, but 'res' fires only when the residual is drawn).
3. Emitting branch of each off-top first token: offset-0 residual, or accepted draft j (level or full block).
usage: python3 -I c2c_trace.py TRAJ_JSONL[.gz] REF_FIRST_TOKEN_JSON"""
import sys, json, gzip
from collections import Counter, defaultdict
from scipy.stats import poisson, fisher_exact

K = 3
op = gzip.open if sys.argv[1].endswith(".gz") else open
ref = {i: r for i, r in enumerate(json.load(open(sys.argv[2])))}
ref = {r.get("prompt", i): r for i, r in ref.items()}

recs = [json.loads(l) for l in op(sys.argv[1], "rt")]
arms = defaultdict(lambda: {"n": 0, "O": 0, "E": 0.0, "Ores": 0, "branch": Counter(), "branch_all": Counter(),
                            "hskip": 0, "per_prompt": Counter()})
mass = {}            # prompt -> (eq4 mass, code mass) from an offset-0 res event
bounds = {}          # prompt -> (lo, hi) from top-5 probabilities
for t in recs:
    p = t["prompt"]; a = arms[t["arm"]]; r = ref[p]
    a["n"] += 1; a["per_prompt"][p] += 1; a["E"] += 1.0 - r["top_p"][0]
    tr = t["trace"]
    end = next(ev for ev in tr if ev[0] == "end")
    res0 = [ev for ev in tr if ev[0] == "res" and ev[1] == 0]
    a["hskip"] += sum(1 for ev in tr if ev[0] == "hskip")
    if res0:
        a["Ores"] += 1
        mass.setdefault(p, (res0[0][6], res0[0][7]))
        br = "residual@0"
    else:
        br = f"draft{end[2]}"
    a["branch_all"][br] += 1
    if t["tok"][0] != r["top_ids"][0]:
        a["O"] += 1; a["branch"][br] += 1
    if p not in bounds:
        tid, tpv, did, dpv = end[6], end[7], end[8], end[9]
        dq = dict(zip(did, dpv)); q5 = min(dpv)
        lo = hi = 0.0
        for x, px in zip(tid, tpv):
            if px <= 0: continue
            if x in dq:
                v = px * (1 - min(dq[x] / px, 1.0)) ** K; lo += v; hi += v
            else:
                lo += px * (1 - min(q5 / px, 1.0)) ** K; hi += px
        hi += max(0.0, 1.0 - sum(tpv))
        bounds[p] = (lo, hi)

def tail(O, E):
    return poisson.sf(O - 1, E) if O else 1.0

res = {}
for name in ("shipped", "stated"):
    a = arms[name]
    Elo = sum(n * (mass[p][0] if p in mass else bounds[p][0]) for p, n in a["per_prompt"].items())
    Ehi = sum(n * (mass[p][0] if p in mass else bounds[p][1]) for p, n in a["per_prompt"].items())
    Ecode = sum(n * mass[p][1] for p, n in a["per_prompt"].items() if p in mass)
    res[name] = dict(n=a["n"], O=a["O"], E=a["E"], tail=tail(a["O"], a["E"]), Ores=a["Ores"], Eres_lo=Elo,
                     Eres_hi=Ehi, tail_res_hi=tail(a["Ores"], Ehi), branch_offtop=dict(a["branch"]),
                     branch_all=dict(a["branch_all"]), hskip=a["hskip"], Ecode_known=Ecode)
    print(f"{name:8s} n={a['n']} O={a['O']} E={a['E']:.3f} P(X>=O)={res[name]['tail']:.2e} | O_res={a['Ores']} "
          f"E_res in [{Elo:.1f}, {Ehi:.1f}] P(X>=O_res | E_hi)={res[name]['tail_res_hi']:.2e} | hskip={a['hskip']}")
    print(f"         off-top branches {dict(a['branch'])}  all branches {dict(a['branch_all'])}")
print(f"prompts with exact Eq.4 mass: {len(mass)} of {len(bounds)}")
s, b = res["shipped"], res["stated"]
fis = fisher_exact([[s["O"], s["n"] - s["O"]], [b["O"], b["n"] - b["O"]]])[1]
print(f"Fisher(shipped, stated) p={fis:.2e}")
if s["tail"] >= 1e-6: verdict = "INCONCLUSIVE (shipped excess not replicated)"
elif b["tail"] < 1e-6: verdict = "stated rule departs (locus R)"
elif b["tail"] >= 1e-3 and fis < 1e-6: verdict = "code deviation (R+H)"
else: verdict = "INCONCLUSIVE"
print("DECISION:", verdict)
offres = s["branch_offtop"].get("residual@0", 0)
if offres > s["O"] / 2 and s["tail_res_hi"] < 1e-6:
    print("LINE ATTRIBUTION: off-top tokens come from the first-position residual, reached too often -> acceptance "
          "probabilities (L147-160 level test, L182-190 full block)")
else:
    print(f"LINE ATTRIBUTION: rule not met (off-top from residual@0: {offres} of {s['O']}, "
          f"residual tail at E_hi {s['tail_res_hi']:.2e})")
