"""Merge s4_tppsd.py shard cell counts and report max|z| per arm and reading (AI-prepared).
usage: python3 -I merge_cells.py <shard.cells.json> ..."""
import json, sys
import numpy as np
GROUPS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16)]
tot, n, cfg, oe = {}, 0, None, {}
for f in sys.argv[1:]:
    d = json.load(open(f)); cfg = cfg or d["config"]; assert d["config"] == cfg; n += d["n"]
    for a, r in d["counts"].items():
        for k, c in r.items():
            tot.setdefault(a, {}).setdefault(k, np.zeros((5, 10)))
            tot[a][k] += np.array(c)
    for a, m in d.get("type_oe", {}).items():
        oe[a] = oe.get(a, 0) + np.array(m)
print(f"config {cfg}: {len(sys.argv) - 1} shards, {n} trajectories per arm")
for a in tot:
    for k, c in tot[a].items():
        t = c.sum(1, keepdims=True); z = (c - 0.1 * t) / np.sqrt(np.maximum(0.09 * t, 1e-12))
        i = np.unravel_index(np.argmax(np.abs(z)), z.shape)
        top = " ".join(f"{z[g, 9]:+.1f}" for g in range(5)); bot = " ".join(f"{z[g, 0]:+.1f}" for g in range(5))
        print(f"{a:8s} {k:10s} max|z| {np.abs(z).max():6.2f} at group {GROUPS[i[0]]} bin {i[1] + 1}; "
              f"events {int(c.sum())}; bin10 z by group {top}; bin1 {bot}")
for a, m in oe.items():
    o, e, v = m; z = (o - e) / np.sqrt(np.maximum(v, 1e-12))
    g, k = np.unravel_index(np.argmax(np.abs(z)), z.shape)
    print(f"{a:8s} type O-E   max|z| {np.abs(z).max():6.2f} at group {GROUPS[g]} mark {k}; z by group (mark 1) "
          + " ".join(f"{z[i, min(1, z.shape[1] - 1)]:+.1f}" for i in range(len(GROUPS))))
