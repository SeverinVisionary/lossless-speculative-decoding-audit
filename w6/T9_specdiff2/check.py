"""W6 T9 -- SpecDiff-2 (repo J-sandler/SpecDiff-2 @5a7e5638dce6d457735d925965b88e21be86517b; no licence file, so sources
are fetched at the pin and sha256-checked, not copied here). Authorship of this repo as the paper's (arXiv
2511.00606) official code is NOT verified.

Pins (sha256):
  specdiff_decode.py    9c50dfc5a156a1e17c9cb4cc2a0f93b85c6f31ab6a2de23811ed0eef7eca9e9c  (README entry point)
  specdiff_acceptor.py  1997dfaf243f0865f5558547be74d67f08236540fe5990dab0f3baafb660dc3d  (acceptance, imported by it)
Executed verbatim:
  specdiff_decode.py L640-755 (decode's own `_filter_logits`, `_sample_from_probs`, `_sample_k_sequences`,
    `_draft_probs_from_logits`, `_build_tree_from_sequences`: the DRAFT side), L757-806 (`_reorder_tree`),
    L1080-1082 (diff_valid_mask and the unk-filled sample map), L1264 (`chain_seq_nodes`, k_chains mode),
    L1565-1572 (masking unmapped diffusion ids to -inf), L1591 (sample id map), L1608 (k_chains flat tokens),
    The collapsed-tree call order (L1619 build, then L1631 _reorder_tree) and the _accept_leviathan call
    (L1744-1758) are mirrored by our driver with the same arguments.
  specdiff_acceptor.py L201-288 (its own `_filter_logits`, `_sample_from_logits`, `_sample_from_probs`,
    `_sample_k_sequences`, `_draft_probs_from_logits`: the q used by acceptance) and L1160-1318 (`_rand_scalar`,
    `_accept_leviathan`, the rule under test), in their own namespace, as `from specdiff_acceptor import` gives.
Mocked (ours): the diffusion drafter and the verifier only. diff_logits[0, d] = log q_d(ctx) (one Dirichlet(2) row
per block position d keyed by (ctx, d): the diffusion model emits per-position marginals for the whole block,
independent of the in-block draft tokens). prefix_next_logits = log p(ctx); tree_logits[node] = log p(ctx + path),
with path(node) read from the code's own seq_nodes and samples (asserted consistent across sequences sharing a node).
torch.Generator(seeded) passed as `generator`, as main() does (L982).
Target per step = verifier law: softmax of filter(log p / T_verify) with the verifier's top-k / top-p (numpy, ours).

Statistic (fixed before any law was seen): joint law of the first two committed tokens (accepted + replacement,
next round if the first commits one) and the first-token marginal.
Cases (all leviathan accept mode, the default):
  A  collapsed tree (build + _reorder_tree), V = Vd = 4, identity map, K = 3 i.i.d. drafts, gamma = 2,
     diffusion T = 1 (no filter), verify T = 1. Duplicate candidates are frequent (multi-round residual L1284-1300,
     candidate filtering L1306-1312).
  B  k_chains tree (default mode), V = 5, Vd = 7: diff ids 0-4 -> verify (i+2) mod 5, diff 5 -> verify 1 (many-to-one,
     scatter_add L1206-1212), diff 6 unmapped (masked by L1565-1572). K = 4, gamma = 3, diffusion T = 1.2 top-k 4
     (decode's fast top-k path L683-690 vs acceptor's filter), verify T = 0.8 top-k 3.
  C  k_chains, V = Vd = 4, K = 2, gamma = 2, diffusion T = 1 top-p 0.8 (decode filter vs acceptor filter, the two
     top-p implementations differ textually), verify T = 1 top-p 0.9.
Planted defect (case A settings): acceptor L1297 `p_work = (p_work - q_dist).clamp(min=0.0)` replaced by `pass`
(no residual update: every candidate tested against p, replacement from p -- independent candidate tests).

usage: python3.12 check.py smoke | run [N=200000] [cases=ABCP]
"""
import hashlib, itertools, math, subprocess, sys, textwrap, time, zlib
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch

torch.set_num_threads(1)
COMMIT = "5a7e5638dce6d457735d925965b88e21be86517b"
PIN = {"specdiff_decode.py": "9c50dfc5a156a1e17c9cb4cc2a0f93b85c6f31ab6a2de23811ed0eef7eca9e9c",
       "specdiff_acceptor.py": "1997dfaf243f0865f5558547be74d67f08236540fe5990dab0f3baafb660dc3d"}
SEED = 20261117


def fetch(path):
    raw = subprocess.run(["curl", "-fsSL", "--max-time", "60",
                          f"https://raw.githubusercontent.com/J-sandler/SpecDiff-2/{COMMIT}/{path}"],
                         check=True, capture_output=True).stdout
    assert hashlib.sha256(raw).hexdigest() == PIN[path], f"pinned hash mismatch: {path}"
    return raw.decode().split("\n")


DEC, ACC = fetch("specdiff_decode.py"), fetch("specdiff_acceptor.py")
PLANT = 1297 - 1
assert ACC[PLANT].strip() == "p_work = (p_work - q_dist).clamp(min=0.0)", ACC[PLANT]
assert ACC[1165].startswith("def _accept_leviathan(") and ACC[200].startswith("def _filter_logits(")
assert DEC[639].startswith("def _filter_logits(") and DEC[756].startswith("def _reorder_tree(")
TYPES = {"torch": torch, "Dict": Dict, "List": List, "Optional": Optional, "Sequence": Sequence, "Tuple": Tuple}

ACCEPT = {}
for planted in (False, True):
    ns = dict(TYPES)
    exec(compile("\n".join(ACC[200:288]) + "\n", "acceptor_L201-288", "exec"), ns)
    body = list(ACC[1159:1318])
    if planted:
        l = body[PLANT - 1159]
        body[PLANT - 1159] = l[:len(l) - len(l.lstrip())] + "pass"
    exec(compile("\n".join(body) + "\n", "acceptor_L1160-1318" + ("_planted" if planted else ""), "exec"), ns)
    ACCEPT[planted] = ns["_accept_leviathan"]
D = dict(TYPES)
exec(compile("\n".join(DEC[639:755]) + "\n", "decode_L640-755", "exec"), D)
exec(compile("\n".join(DEC[756:806]) + "\n", "decode_L757-806", "exec"), D)
SNIP = {k: compile(textwrap.dedent("\n".join(DEC[a - 1:b])) + "\n", f"decode_L{a}-{b}", "exec")
        for k, (a, b) in {"maps": (1080, 1082), "chain": (1264, 1264), "mask": (1565, 1572),
                          "gather": (1591, 1591), "flat": (1608, 1608)}.items()}

_LAW = {}
def law(key, n):
    r = _LAW.get((key, n))
    if r is None:
        rs = np.random.RandomState(zlib.crc32(repr((key, n)).encode()) & 0x7FFFFFFF)
        r = _LAW[(key, n)] = rs.dirichlet([2.0] * n)
    return r

#        V  Vd mode         K  g  dT   dk dp   vT   vk vp   diff->verify map
CASES = {"A": (4, 4, "collapsed", 3, 2, 1.0, 0, 1.0, 1.0, 0, 1.0, [0, 1, 2, 3]),
         "B": (5, 7, "k_chains", 4, 3, 1.2, 4, 1.0, 0.8, 3, 1.0, [2, 3, 4, 0, 1, 1, -1]),
         "C": (4, 4, "k_chains", 2, 2, 1.0, 0, 0.8, 1.0, 0, 0.9, [0, 1, 2, 3])}
CASES["P"] = CASES["A"]


def one_round(c, ctx, gen, stats):
    V, Vd, mode, K, g, dT, dk, dp, vT, vk, vp, mp = CASES[c]
    env = {"torch": torch, "device": "cpu", "diff_to_verify": torch.tensor(mp, dtype=torch.long), "verify_unk": 0,
           "k_val": K, "gamma_val": g}
    exec(SNIP["maps"], env)
    env["diff_logits"] = torch.tensor(np.stack([np.log(law(("draft", ctx, d), Vd)) for d in range(g)]),
                                      dtype=torch.float32)[None]
    exec(SNIP["mask"], env)
    env["samples"] = D["_sample_k_sequences"](env["diff_logits"], K, temperature=dT, top_k=dk, top_p=dp, generator=gen)
    exec(SNIP["gather"], env)
    sv = env["samples_verify"]
    if mode == "k_chains":
        exec(SNIP["chain"], env); exec(SNIP["flat"], env)
        seq_nodes, n_nodes = env["chain_seq_nodes"], int(env["flat_tokens"].numel())
    else:
        flat, parents, depths, seq_nodes = D["_build_tree_from_sequences"](sv)
        flat, parents, depths, seq_nodes, _ = D["_reorder_tree"](flat_tokens=flat, parents=parents, seq_nodes=seq_nodes)
        n_nodes = len(parents)
    path = {}
    for i in range(K):
        for d in range(g):
            pth = tuple(sv[i, :d + 1].tolist())
            assert path.setdefault(seq_nodes[i][d], pth) == pth
    assert sorted(path) == list(range(n_nodes))
    stats["nodes"] += n_nodes
    tree_logits = torch.tensor(np.stack([np.log(law(("target", ctx + path[n]), V)) for n in range(n_nodes)]),
                               dtype=torch.float32)
    prefix = torch.tensor(np.log(law(("target", ctx), V)), dtype=torch.float32)
    acc, n, _, rep = ACCEPT[c == "P"](sv, seq_nodes, tree_logits, prefix, env["diff_logits"], env["diff_to_verify"], V,
                                      diffusion_temperature=dT, diffusion_top_k=dk, diffusion_top_p=dp,
                                      verify_temperature=vT, verify_top_k=vk, verify_top_p=vp, generator=gen)
    return tuple(acc) + (rep,)


def trial(c, gen, stats):
    ctx = ()
    while len(ctx) < 2:
        ctx += one_round(c, ctx, gen, stats)
        stats["rounds"] += 1
    return ctx[0], ctx[1]


def vlaw(V, ctx, T, k, tp):
    lp = np.log(law(("target", ctx), V)) / T
    if k:
        lp = np.where(lp < np.sort(lp)[-k], -np.inf, lp)
    pr = np.exp(lp - lp.max()); pr /= pr.sum()
    if tp < 1.0:
        o = np.argsort(-pr, kind="stable"); cum = np.cumsum(pr[o]); drop = cum > tp; drop[0] = False
        pr[o[drop]] = 0.0; pr /= pr.sum()
    return pr


def target2(c):
    V, vT, vk, vp = CASES[c][0], CASES[c][8], CASES[c][9], CASES[c][10]
    a = vlaw(V, (), vT, vk, vp)
    return np.concatenate([a[x] * vlaw(V, (x,), vT, vk, vp) for x in range(V)])


def zstats(cnt, ref, N):
    return [(cnt[v] - N * ref[v]) / math.sqrt(max(N * ref[v] * (1 - ref[v]), 1e-12)) for v in range(len(ref))
            if ref[v] > 0 or cnt[v] > 0]


def run(N, cases):
    for c in cases:
        gen = torch.Generator().manual_seed(SEED); torch.manual_seed(SEED)
        V = CASES[c][0]; cnt = np.zeros(V * V); st = {"rounds": 0, "nodes": 0}; t0 = time.process_time()
        for _ in range(N):
            a, b = trial(c, gen, st)
            cnt[a * V + b] += 1
        tgt = target2(c); t1 = tgt.reshape(V, V).sum(1); c1 = cnt.reshape(V, V).sum(1)
        print(f"case {c}{' (planted L1297)' if c == 'P' else ''} N={N}: first-token freq {np.round(c1 / N, 5).tolist()} "
              f"target {np.round(t1, 5).tolist()} TV {0.5 * np.abs(c1 / N - t1).sum():.5f} "
              f"max|z| {max(map(abs, zstats(c1, t1, N))):.2f} | two-token TV {0.5 * np.abs(cnt / N - tgt).sum():.5f} "
              f"max|z| vs target {max(map(abs, zstats(cnt, tgt, N))):.2f} | cpu {time.process_time() - t0:.1f}s",
              flush=True)


def smoke():
    for c in "ABCP":
        gen = torch.Generator().manual_seed(SEED); torch.manual_seed(SEED)
        n, st = 300, {"rounds": 0, "nodes": 0}; t0 = time.process_time()
        for _ in range(n):
            trial(c, gen, st)
        dt = (time.process_time() - t0) / n
        print(f"smoke case {c}: {n} trials ok, rounds/trial {st['rounds'] / n:.2f}, tree nodes/round "
              f"{st['nodes'] / st['rounds']:.2f}, cpu {dt * 1e3:.2f} ms/trial -> N=200000: {dt * 2e5 / 60:.1f} min",
              flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if mode == "smoke":
        smoke()
    else:
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 200000, sys.argv[3] if len(sys.argv) > 3 else "ABCP")
