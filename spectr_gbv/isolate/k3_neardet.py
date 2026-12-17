"""Row 23, K = 3: does the exact port of the shipped engine.py block (isolate.port_iter) put excess first-token mass on
target rank 2 when the target is near-deterministic, as C2 observed (55 vs 0.17 expected)? Context-free laws, V = 3,
gamma = 2. Also prints the C2 per-prompt spread of rank>=2 first tokens if the C2 tarball is unpacked at argv[1]."""
import sys, json, collections, numpy as np, isolate as I
for p2, qs in [(4e-5, [0.9, 0.08, 0.02]), (4e-5, [0.97, 0.025, 0.005]), (1e-3, [0.9, 0.08, 0.02])]:
    P = np.array([1 - p2 - p2 / 10, p2, p2 / 10]); Qv = np.array(qs)
    I.P0 = lambda c, P=P: P; I.Q = lambda c, Qv=Qv: Qv
    for K in (1, 2, 3):
        f = I.first_n(1, K, 2, T=I.P0)
        print(f"target rank2 {P[1]:.1e} draft {qs} K={K}: shipped-port rank2 mass {f.get((1,), 0):.3e} ratio {f.get((1,), 0) / P[1]:.2f}")
if len(sys.argv) > 1:
    d = sys.argv[1]; ref = {r["prompt"]: r for r in json.load(open(f"{d}/ref_first_token.json"))}
    c, pp = collections.Counter(), collections.Counter()
    for l in open(f"{d}/trajectories.jsonl"):
        t = json.loads(l)
        if t["arm"] != "shipped": continue
        ids = ref[t["prompt"]]["top_ids"]; rk = ids.index(t["tok"][0]) if t["tok"][0] in ids else 99
        if rk >= 1: c[rk + 1] += 1; pp[t["prompt"]] += 1
    print("C2 shipped first tokens by target rank (>=2):", dict(c), "| prompts involved:", len(pp), "| max per prompt:", max(pp.values()))
