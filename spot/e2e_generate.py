"""SPOT row 34, end-to-end: runs the pinned SPOT-dLLM@d2822a78 `generate` (spot/decode.py L443-1134, imported unedited
from the fetched package, sha256-checked) with draft="none", verify="match", unmasking="single", cache="off", T=1.
Only the model is mocked: an adapter whose block probabilities are the conditionals of an explicit joint J over
{0,1}^L (as toy_coupled_noise.py / s4_pinned.py), vocab {0, 1, MASK}. One generate call per sample with
cfg.seed = sample index (the package draws one CoupledNoise table per call). Compares the output law with J.
usage: python3 -I e2e_generate.py SRC_DIR [N=20000]"""
import hashlib, sys, os, types, collections, math
import torch
src, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20000
PIN = {"decode.py": "cdb3075db9717a5f", "sampling.py": "bb4688bd57bd2921", "drafters.py": "eafef2d41dc02f61",
       "graphs.py": "f86a34d8cb8e7456", "__init__.py": "e3b0c44298fc1c14"}
for f, h in PIN.items():
    assert hashlib.sha256(open(os.path.join(src, "spot", f), "rb").read()).hexdigest().startswith(h), f
sys.path.insert(0, src)
from spot.decode import generate, DecodeConfig
MASK, V = 2, 3

class Adapter:
    device, mask_id, vocab_size, block_causal, logit_shift = torch.device("cpu"), MASK, V, False, 0
    def __init__(self, J, P, L):
        self.J, self.P, self.L, self.sample_temp = J, P, L, 1.0
    def cond(self, gen):  # conditional law of each slot given the committed slots of `gen`
        out = torch.full((self.L, V), 0.0)
        for s in range(self.L):
            num = den = 0.0
            for y, w in self.J.items():
                if all(int(gen[i]) == MASK or int(gen[i]) == y[i] for i in range(self.L)):
                    den += w; num += w * (y[s] == 0)
            out[s, 0], out[s, 1] = num / den, 1 - num / den
        return out
    def forward(self, input_ids, position_ids=None, attn_bias=None, past=None, use_cache=False, **kw):
        assert input_ids.shape[0] == 1 and past is None
        pos = (torch.arange(input_ids.shape[1]) if position_ids is None
               else position_ids.reshape(-1)[-input_ids.shape[1]:])
        x = torch.full((self.P + self.L,), MASK, dtype=torch.long)
        x[pos] = input_ids[0]
        pr = torch.full((1, input_ids.shape[1], V), 1e-30)
        c = self.cond(x[self.P:])
        for k, p in enumerate(pos.tolist()):
            if p >= self.P:
                pr[0, k, :2] = c[p - self.P, :2]
        return types.SimpleNamespace(logits=pr.log(), past=None, n_positions=input_ids.shape[1], key_len=input_ids.shape[1])
    def trim_cache(self, past, n): return None
    def block_probs(self, logits, lo, hi, row=0):
        return torch.softmax(logits[row, lo:hi] / self.sample_temp, dim=-1)
    def decode(self, ids): return ""

cases = [("case 1, L=2, correlated", {(0, 0): .5, (0, 1): .1, (1, 0): .1, (1, 1): .3}, 2),
         ("case 2, L=2, independent 0.7/0.3", {(a, b): (.7 if a == 0 else .3) * (.7 if b == 0 else .3)
                                                for a in (0, 1) for b in (0, 1)}, 2)]
P = 1
for name, J, L in cases:
    ad = Adapter(J, P, L); c = collections.Counter()
    for sd in range(N):
        cfg = DecodeConfig(); cfg.draft, cfg.verify, cfg.unmasking, cfg.cache = "none", "match", "single", "off"
        cfg.temperature, cfg.block_length, cfg.gen_length, cfg.seed = 1.0, L, L, sd
        out = generate(ad, torch.zeros((1, P), dtype=torch.long), cfg)
        c[tuple(out["tokens"])] += 1
    tv = 0.5 * sum(abs(c[y] / N - w) for y, w in J.items())
    print(f"{name}: N={N} TV={tv:.4f} counts={dict(sorted(c.items()))} target={J}", flush=True)
