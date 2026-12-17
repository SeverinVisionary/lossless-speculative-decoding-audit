"""Row 23: authors' engine.py (fetched at the pin via ../gbv_check.py) on a mock with a LARGE vocabulary
(V = 32,256 as DeepSeek-coder), K = 3, gamma = 8, first token only. Position 0: near-deterministic target and draft
(target rank-2 mass 4e-5). Positions >= 1: fixed peaked laws softmax(z / 0.4), z ~ N(0, 2.5) (target and draft drawn
with correlated logits). Logits in float32 (as C2) or float64. Counts first tokens off the top rank.
usage: python3 k3_bigV_det.py N [a b]"""
import sys, types, collections, numpy as np, torch
sys.path.insert(0, ".."); import gbv_check as G
N = int(sys.argv[1]); V = 32256; rs = np.random.RandomState(20261216)
def peaked(z): z = z / 0.4; z = z - z.max(); e = np.exp(z); return e / e.sum()
zt = rs.normal(0, 2.5, V); zd = zt + rs.normal(0, 0.8, V)
P1, Q1 = peaked(zt), peaked(zd)
if len(sys.argv) > 2:  # near-deterministic later positions too: top mass 1 - a (target), 1 - b (draft)
    a, b = float(sys.argv[2]), float(sys.argv[3])
    P1 = np.full(V, a / (V - 1)); P1[5] = 1 - a; Q1 = np.full(V, b / (V - 1)); Q1[5] = 1 - b
P0 = np.full(V, 4e-12); P0[1] = 4e-5; P0[2] = 4e-6; P0[0] = 0; P0[0] = 1 - P0.sum()
Q0 = np.full(V, 1e-12); Q0[1] = 1e-6; Q0[0] = 0; Q0[0] = 1 - Q0.sum()
class Mock:
    device = torch.device("cpu")
    def __init__(self, a, b, dt): self.a, self.b, self.dt = np.log(a), np.log(b), dt
    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        if past_key_values is None: full, start, cache = input_ids, 0, G.MockCache(input_ids)
        else:
            cache = past_key_values; start = cache.get_seq_length()
            full = torch.cat((cache.ids, input_ids), dim=1); cache.ids = full
        T = full.shape[1] - start; out = np.empty((full.shape[0], T, V))
        for t in range(start, full.shape[1]): out[:, t - start] = self.a if t + 1 - G.L0 == 0 else self.b
        return types.SimpleNamespace(logits=torch.tensor(out).to(self.dt), past_key_values=cache)
print(f"TV(P1,Q1) {0.5*np.abs(P1-Q1).sum():.3f}  P1 max {P1.max():.3f}", flush=True)
for dt in (torch.float32, torch.float64):
    torch.manual_seed(20261216); c = collections.Counter()
    for _ in range(N):
        e = G.make(3, 8, 1); e.vocab_size = V
        e.draft_model, e.target_model = Mock(Q0, Q1, dt), Mock(P0, P1, dt)
        out = e.speculative_decoding(torch.zeros(1, G.L0, dtype=torch.long), 3)
        seq = out[0] if isinstance(out, tuple) else out
        c[int(seq[0, G.L0]) != 0] += 1
    print(f"{dt}: off-top first tokens {c[True]} of {N} (expected {N*(1-P0[0]):.3f})", flush=True)
