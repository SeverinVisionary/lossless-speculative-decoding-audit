"""Exact merge of the C4 shard summaries (raw jsonl.gz were not pushed: .gitignore *.jsonl.gz; deviation logged).
Per arm: n, O = acc_obs*n, E = acc_exact*n are stored; V follows from z = (O-E)/sqrt(V). Grids add."""
import json, math, glob, sys
R = sys.argv[1] if len(sys.argv) > 1 else "confirm/c4/results"
tot = {}
for f in sorted(glob.glob(f"{R}/c4_*_g0.jsonl.analysis.json")):
    for arm, d in json.load(open(f)).items():
        if not isinstance(d, dict): continue
        n = d["pairs"]; o = d["cond_acc_observed"] * n; e = d["cond_acc_exact"] * n; v = ((o - e) / d["cond_oe_z"]) ** 2
        t = tot.setdefault(arm, dict(shards=0, traj=0, pairs=0, o=0.0, e=0.0, v=0.0, reused=0, fails=0, grid=[[0]*5 for _ in range(5)]))
        t["shards"] += 1; t["traj"] += d["trajectories"]; t["pairs"] += n; t["o"] += o; t["e"] += e; t["v"] += v
        t["reused"] += d["reused_seed"]; t["fails"] += d["emitted_token_check_failures"]
        for i in range(5):
            for j in range(5): t["grid"][i][j] += d["counts"][i][j]
res = {}
for arm, t in tot.items():
    n = t["pairs"]; z = (t["o"] - t["e"]) / math.sqrt(t["v"]); ex = n / 25; sd = math.sqrt(n / 25 * 24 / 25)
    res[arm] = dict(shards=t["shards"], trajectories=t["traj"], pairs=n, reused_seed=t["reused"], check_failures=t["fails"],
                    acc_obs=t["o"] / n, acc_exact=t["e"] / n, cond_oe_z=z,
                    grid_max_abs_z=max(abs((c - ex) / sd) for r in t["grid"] for c in r), counts=t["grid"])
    print(f"{arm:8s} shards {t['shards']} traj {t['traj']} pairs {n} reused {t['reused']} fails {t['fails']} | "
          f"acc {t['o']/n:.4f} vs exact {t['e']/n:.4f} O-E z {z:+.2f} | grid max|z| {res[arm]['grid_max_abs_z']:.2f}")
c, p = abs(res["control"]["cond_oe_z"]), abs(res["pearl"]["cond_oe_z"])
res["label"] = "VOID" if c > 3 else ("CONFIRMED" if p >= 4 else "NOT CONFIRMED")
print("LABEL", res["label"], f"(pearl {p:.2f}, control {c:.2f})")
json.dump(res, open(f"{R}/C4_MERGED.json", "w"), indent=1)
