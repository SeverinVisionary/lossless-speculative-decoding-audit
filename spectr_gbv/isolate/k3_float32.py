"""Row 23: run the authors' engine.py (L68-253, fetched at the pin via ../gbv_check.py) on mocked models with
near-deterministic context-free laws (V = 3), K = 3, gamma = 8, first token only, with the mock logits in float32
(as in C2, where logits are cast to float32) or float64. Counts first tokens by target rank."""
import sys, types, collections, numpy as np, torch
sys.path.insert(0, ".."); sys.argv = [sys.argv[0]] + sys.argv[1:]
import gbv_check as G
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
P = np.array([1 - 4.4e-5, 4e-5, 4e-6])
for dt in (torch.float32, torch.float64):
    for qs in ([1 - 2e-6, 1e-6, 1e-6], [0.9999, 5e-5, 5e-5], [0.99, 0.008, 0.002]):
        Qv = np.array(qs)
        class M(G.MockModel):
            def __call__(self, input_ids, past_key_values=None, use_cache=True):
                o = G.MockModel.__call__(self, input_ids, past_key_values, use_cache)
                return types.SimpleNamespace(logits=o.logits.to(dt), past_key_values=o.past_key_values)
        torch.manual_seed(20261216); c = collections.Counter()
        for _ in range(N):
            e = G.make(3, 8, 1); e.draft_model, e.target_model = M(lambda c: Qv), M(lambda c: P)
            out = e.speculative_decoding(torch.zeros(1, G.L0, dtype=torch.long), 3)
            seq = out[0] if isinstance(out, tuple) else out
            c[int(seq[0, G.L0])] += 1
        print(f"{str(dt):14s} draft {qs}: rank1 {c[0]} rank2 {c[1]} rank3 {c[2]} of {N}; expected rank2 {N*P[1]:.2f}", flush=True)
