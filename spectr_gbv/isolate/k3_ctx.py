"""Row 23: as k3_float32.py, but only the FIRST position is near-deterministic; later positions use the harness's
context-dependent Dirichlet(2) laws (V = 3). Authors' engine.py, K = 3, gamma = 8 (or argv[2]), float32 logits."""
import sys, types, collections, numpy as np, torch
sys.path.insert(0, ".."); import gbv_check as G
N = int(sys.argv[1]); g = int(sys.argv[2]) if len(sys.argv) > 2 else 8
P0 = np.array([1 - 4.4e-5, 4e-5, 4e-6])
for qs in ([0.9999, 5e-5, 5e-5], [0.99, 0.008, 0.002]):
    Q0 = np.array(qs)
    fp = lambda c: P0 if len(c) == 0 else G.law(c, "target")
    fq = lambda c: Q0 if len(c) == 0 else G.law(c, "draft")
    for K in (1, 3):
        class M(G.MockModel):
            def __call__(self, input_ids, past_key_values=None, use_cache=True):
                o = G.MockModel.__call__(self, input_ids, past_key_values, use_cache)
                return types.SimpleNamespace(logits=o.logits.float(), past_key_values=o.past_key_values)
        torch.manual_seed(20261216); c = collections.Counter()
        for _ in range(N):
            e = G.make(K, g, 1); e.draft_model, e.target_model = M(fq), M(fp)
            out = e.speculative_decoding(torch.zeros(1, G.L0, dtype=torch.long), K)
            seq = out[0] if isinstance(out, tuple) else out
            c[int(seq[0, G.L0])] += 1
        print(f"K={K} g={g} draft0 {qs}: rank2+3 {c[1]+c[2]} of {N}; expected {N*(P0[1]+P0[2]):.2f}", flush=True)
