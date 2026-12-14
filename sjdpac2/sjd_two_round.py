"""Row 2 -- SJD-PAC (KangJialiang/SJD-PAC @4fbc099): multi-round driver around the AUTHORS' code.

Executed verbatim from the pinned evidence copy (external/, sha256 aefde379...):
  L116-222  SJDPACSpeculativeSampler          L346-359 get_multi_token_for_preparation
  L362-429  generate_tree_mask_and_retrieve   L432-489 setup_speculative_tree_buffers
The outer loop is re-typed from L869-924 (index glue only): paths = hstack(ids,-1)[retrieve_indices];
sampler(draft_tokens, draft_prob, advanced_prob); committed += path[acc_row,1:acc_len] + [new[0]];
ids = sampled.flatten()[from_tree_ids]; draft_prob = returned scores.
The model is synthetic: p(. | full history) is a fixed dense pseudo-random vector keyed by the history,
so the exact law of the first two committed tokens is p(x1|root) p(x2|root,x1).

Shim (same as sjdpac/sjd_original_check.py): torch.multinomial input +1e-12, because a toy residual can
have fewer than tree_width positive entries. Activations (a used residual row with < tree_width entries
> 1e-9) are counted; the run is valid only if their rate is < 1e-3 per sampler call.

tree_depth = 2 everywhere, so the longest-path defect (row 0a) is inert (one tree layer).
Variants: init=authors (i.i.d. uniform round-0 drafts, as shipped) | init=distinct (round-0 siblings
drawn without replacement, which is what the sampler's q bookkeeping assumes).

usage: python3 sjd_two_round.py smoke | run [N=200000]
"""
import hashlib, itertools, math, os, sys, zlib
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "external", "sjd_pac_iteration_lumina_mgpt_4fbc099.py")
raw = open(SRC, "rb").read(); lines = raw.decode().split("\n")
SHA = hashlib.sha256(raw).hexdigest()
STATS = {"calls": 0, "shim": 0}
class TorchProxy:
    def __getattr__(self, k): return getattr(torch, k)
    @staticmethod
    def multinomial(x, n, **kw):
        if x.dim() == 2 and n > 1: STATS["last"] = x.clone()
        return torch.multinomial(x + 1e-12, n, **kw)
ns = {"torch": TorchProxy()}
code = "\n".join(lines[115:222]) + "\n\n" + "\n".join(lines[345:359]) + "\n\n" + "\n".join(lines[361:429]) + "\n\n" + "\n".join(lines[431:489]) + "\n"
exec(compile(code, "sjd_pac_4fbc099_excerpts", "exec"), ns)
Sampler, setup, gen_tree, prep = (ns["SJDPACSpeculativeSampler"], ns["setup_speculative_tree_buffers"],
                                  ns["generate_tree_mask_and_retrieve"], ns["get_multi_token_for_preparation"])

V, ALPHA, ROOT, CONC = 20, list(range(4, 20)), 4, 2.0     # 16 tokens, Dirichlet(2) conditionals
NODES, K, NB = 14, 4, 4                                    # window 14 nodes; measure x1..x4; bucket = token % 4
_cache = {}
def target(hist, seed):
    k = (seed,) + tuple(hist)
    if k not in _cache:
        if len(_cache) > 200000: _cache.clear()      # A3: bound memory; values are a pure function of k
        rs = np.random.RandomState(zlib.crc32(repr(k).encode()))
        v = np.zeros(V, dtype=np.float32); v[ALPHA] = rs.dirichlet(CONC * np.ones(len(ALPHA))).astype(np.float32)
        _cache[k] = torch.from_numpy(v / v.sum())
    return _cache[k]

def trial(W, n_nodes, seed, init, s, ri, fti):
    img_vocab = torch.tensor(ALPHA)
    add_tok, add_sc = prep(img_vocab, V, n_nodes - 1, torch.zeros(1, 1, dtype=torch.long), "cpu")
    ids = torch.cat([torch.tensor([[ROOT]]), add_tok], dim=1)                 # [1, n_nodes]
    if init == "distinct" and W > 1:                                          # node M is the sibling of node 1
        M = n_nodes - 1
        while ids[0, M] == ids[0, 1]: ids[0, M] = img_vocab[torch.randint(0, len(ALPHA), (1,))]
    scores = torch.hstack((torch.zeros_like(add_sc[:, :1]), add_sc))          # L798-800
    committed, rounds = [ROOT], 0
    while len(committed) < K + 1:
        mi = torch.hstack((ids, -torch.ones_like(ids[:, -1:])))[0, ri]        # L875-880
        adv = torch.zeros(mi.shape[0], mi.shape[1], V)
        for b in range(mi.shape[0]):
            h = list(committed)
            for c in range(mi.shape[1]):
                if c > 0:
                    if mi[b, c] < 0: break
                    h.append(mi[b, c].item())
                adv[b, c] = target(h, seed)
        if W > 1:
            acc_len, acc_row, add_tok, add_sc = s(draft_tokens=mi, draft_prob=scores, advanced_prob=adv)
            STATS["calls"] += 1
            res_len = (mi.shape[1] - 1) - (acc_len - 1)
            if res_len > 0 and ((STATS["last"][:res_len] > 1e-9).sum(-1) < W).any(): STATS["shim"] += 1
        else:                                                                 # plain chain SJD reference, same glue
            acc_len, acc_row, add_tok, add_sc = chain_ref(mi, scores, adv)
        committed += mi[acc_row, 1:acc_len].tolist() + [add_tok.flatten()[fti][0].item()]   # L923 + push_forward
        ids = add_tok.flatten()[fti][None]; scores = add_sc; rounds += 1
    return tuple(committed[1:K + 1]), rounds

def chain_ref(mi, scores, adv):
    """W=1 control written here (not authors' code): standard SJD refresh on one chain."""
    L = mi.shape[1]; p = adv[0, :L - 1]; q = scores[0, 1:L]; d = mi[0, 1:L]
    pt = p.gather(-1, d[:, None]).squeeze(-1); qt = q.gather(-1, d[:, None]).squeeze(-1)
    accm = pt > qt * torch.rand(L - 1)
    a = int(accm.cumprod(0).sum().item())
    new = torch.zeros(L, dtype=torch.long); sc = torch.zeros(L, V); k = 0
    for c in range(a, L - 1):
        if accm[c] and c > a: new[k] = d[c]
        else: new[k] = torch.multinomial((p[c] - q[c]).clamp_min(0) + 1e-12, 1)
        sc[k] = p[c]; k += 1
    while k < L:
        new[k] = torch.tensor(ALPHA)[torch.randint(0, len(ALPHA), (1,))]; sc[k, ALPHA] = 1.0 / len(ALPHA); k += 1
    return a + 1, 0, new[None], sc[None]

def reference(seed):
    """Exact bucketed laws: S1 = (b(x1), b(x2)), S2 = (b(x3), b(x4)), b(x) = x % NB."""
    S1 = np.zeros((NB, NB)); S2 = np.zeros((NB, NB))
    for x1 in ALPHA:
        p1 = target([ROOT], seed)[x1].item(); q2 = target([ROOT, x1], seed)
        for x2 in ALPHA:
            w2 = p1 * q2[x2].item(); S1[x1 % NB, x2 % NB] += w2; q3 = target([ROOT, x1, x2], seed)
            for x3 in ALPHA:
                w3 = w2 * q3[x3].item(); q4 = target([ROOT, x1, x2, x3], seed).numpy()
                for x4 in ALPHA: S2[x3 % NB, x4 % NB] += w3 * float(q4[x4])
    return S1, S2

def run_case(name, W, seed, init, N, report=True):
    D = 2 if W > 1 else 1
    _, ri, fti = gen_tree(NODES, W, D)
    s = Sampler()
    if W > 1: setup(s, W, D, "cpu")
    STATS["calls"] = STATS["shim"] = 0
    E1 = np.zeros((NB, NB)); E2 = np.zeros((NB, NB)); rsum = 0; off = 0
    for _ in range(N):
        x, r = trial(W, NODES, seed, init, s, ri, fti); rsum += r
        if any(t not in ALPHA for t in x): off += 1; continue
        E1[x[0] % NB, x[1] % NB] += 1; E2[x[2] % NB, x[3] % NB] += 1
    rate = STATS["shim"] / max(STATS["calls"], 1)
    print(f"\n{name}: W={W} init={init} model-seed={seed} N={N} mean rounds {rsum / N:.3f} shim-rate {rate:.2e} off-alphabet {off / N:.2e}", flush=True)
    if not report: return rate
    S1, S2 = reference(seed); assert abs(S1.sum() - 1) < 1e-5 and abs(S2.sum() - 1) < 1e-5
    for nm, E, S in (("S1 (x1,x2)", E1, S1), ("S2 (x3,x4)", E2, S2)):
        e = E / N; z = (e - S) / np.sqrt(S * (1 - S) / N)
        print(f"  {nm}: TV(bucketed) = {np.abs(e - S).sum() / 2:.4f}   max|z| = {np.abs(z).max():.2f}", flush=True)
    return rate

if __name__ == "__main__":
    mode = sys.argv[1]
    print("source sha256", SHA)
    torch.manual_seed(20261117); torch.set_num_threads(1)
    if mode == "smoke":                           # code path + shim rate only; prints no law
        for seed in (0, 1, 2):
            for init in ("authors", "distinct"):
                run_case("smoke", 2, seed, init, 300, report=False)
        run_case("smoke", 1, 0, "authors", 300, report=False)
    else:
        N = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
        seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        which = sys.argv[4] if len(sys.argv) > 4 else "ABC"
        if "A" in which: run_case("A as shipped", 2, seed, "authors", N)
        if "B" in which: run_case("B distinct-init (isolates the recorded-proposal defect)", 2, seed, "distinct", N)
        if "C" in which: run_case("C control: plain chain (W=1), same glue and model", 1, seed, "authors", N)
