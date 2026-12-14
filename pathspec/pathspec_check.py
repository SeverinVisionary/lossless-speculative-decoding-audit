"""PathSpec (arXiv 2606.10492, repo Haodong-Lei-Ray/PathSpec @8a3df484, MIT-0) -- released default path
(`script/*_pathspec.sh`: --method speculative_jacobi --static_tree --tree_choices Grouped_Tree_2).

Runs the AUTHORS' code verbatim from the pinned evidence copies on synthetic tensors:
  scheduler/tree_until.py L5-204          class SpeculativeSampler (per-path plain min(1,p/q) test)
  scheduler/jacobi_iteration_lumina_mgpt.py L627-679  prefix_matching_next_tree_tokens (max over paths)
and compares the law of the first committed token with the target and with an exact Fraction
enumeration of the same rule. No shim. Toy assumption (stated, not the authors'): the K chains'
draft tokens are drawn independently from the recorded proposal q_d at each depth.

usage: python3 pathspec_check.py [N=200000]
"""
import hashlib, itertools, math, os, sys, textwrap
from fractions import Fraction as F
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
E = os.path.join(HERE, "evidence")
src_s = open(os.path.join(E, "tree_until_8a3df484.py")).read()
src_j = open(os.path.join(E, "jacobi_iteration_lumina_mgpt_8a3df484.py")).read()
for n, s in (("tree_until", src_s), ("jacobi_iteration", src_j)):
    print(n, "sha256", hashlib.sha256(s.encode()).hexdigest())
ns = {"torch": torch, "F": torch.nn.functional}
exec(compile("\n".join(src_s.split("\n")[4:204]), "tree_until_L5-204", "exec"), ns)
exec(compile(textwrap.dedent("\n".join(src_j.split("\n")[626:679])), "jacobi_L627-679", "exec"), ns)
Sampler, match = ns["SpeculativeSampler"], ns["prefix_matching_next_tree_tokens"]

def exact(K, D, q, pfn, V):
    """Law of the first committed token under the code's rule; pfn(d, prefix) = target conditional."""
    def path_law(x):  # x = drafts of one chain; returns {(length, first_token): prob}
        out, alive = {}, F(1)
        for d in range(D):
            p = pfn(d, x[:d]); a = min(F(1), p[x[d]] / q[d][x[d]])
            if a < 1:
                res = [max(p[v] - q[d][v], F(0)) for v in range(V)]; Z = sum(res)
                for v in range(V):
                    if res[v] > 0:
                        y = v if d == 0 else x[0]
                        out[(d + 1, y)] = out.get((d + 1, y), F(0)) + alive * (1 - a) * res[v] / Z
            alive *= a
        if alive > 0: out[(D + 1, x[0])] = out.get((D + 1, x[0]), F(0)) + alive
        return out
    law = [F(0)] * V
    chains = list(itertools.product(range(V), repeat=D))
    w = {x: math.prod(q[d][x[d]] for d in range(D)) for x in chains}
    pl = {x: path_law(x) for x in chains}
    for xs in itertools.product(chains, repeat=K):
        pr = math.prod(w[x] for x in xs)
        if pr == 0: continue
        for outs in itertools.product(*[pl[x].items() for x in xs]):
            m = max(o[0][0] for o in outs)                 # code: max(first_misaligned...)
            first = next(o for o in outs if o[0][0] == m)  # code: max_indices[0]
            law[first[0][1]] += pr * math.prod(o[1] for o in outs)
    return law

def simulate(K, D, q, pfn, V, N):
    L = D + 1
    ri = torch.tensor([[0] + [1 + k * D + d for d in range(D)] for k in range(K)])
    n = 1 + K * D
    qt = [torch.tensor([float(v) for v in qd]) for qd in q]
    s = Sampler(generator=None, reject_sampling_relative_ids=-torch.ones(1, dtype=torch.long),
                reject_sampling_draft_token_logits=torch.zeros((1, V), dtype=torch.long),
                sampling_last_draft_token=torch.zeros(1, dtype=torch.long))
    counts = [0] * V
    for _ in range(N):
        ids = torch.zeros(1, n, dtype=torch.long); dq = torch.zeros(1, n, V); adv = torch.zeros(1, n, V)
        for k in range(K):
            pre = []
            for d in range(D):
                node = 1 + k * D + d
                t = torch.multinomial(qt[d], 1).item()
                ids[0, node] = t; dq[0, node] = qt[d]
                adv[0, 0 if d == 0 else node - 1] = torch.tensor([float(v) for v in pfn(d, tuple(pre))])
                pre.append(t)
            adv[0, 1 + k * D + D - 1] = 1.0 / V            # bonus-token law past the leaf; not used for token 1
        nxt = torch.multinomial(adv[0], 1).T               # the pipeline's fresh target samples per node
        m, toks, *_ = match(model_input_ids=ids, next_tokens=nxt, next_token_scores=adv,
                            input_token_scores=dq, prefix_token_sampler=s,
                            all_collected_input_ids=torch.zeros(1, 1, dtype=torch.long), retrieve_indices=ri)
        counts[toks[0, 0].item()] += 1
    return [c / N for c in counts]

p1 = [F(3, 4), F(1, 4)]; q1 = [F(1, 2), F(1, 2)]
def pfn_a(d, pre): return p1
t0 = [F(3, 10), F(3, 10), F(2, 5)]; g0 = [F(1, 2), F(3, 10), F(1, 5)]; g1 = [F(2, 5), F(2, 5), F(1, 5)]
t1 = {0: [F(1, 10), F(1, 10), F(4, 5)], 1: [F(2, 5), F(2, 5), F(1, 5)], 2: [F(1, 2), F(3, 10), F(1, 5)]}
def pfn_b(d, pre): return t0 if d == 0 else t1[pre[0]]
CASES = [("K=2 chains, depth 1, V=2 (accept-any)", 2, 1, [q1], pfn_a, 2, p1),
         ("control K=1, depth 1, V=2", 1, 1, [q1], pfn_a, 2, p1),
         ("K=2 chains, depth 2, V=3 (longest path)", 2, 2, [g0, g1], pfn_b, 3, t0),
         ("control K=1, depth 2, V=3", 1, 2, [g0, g1], pfn_b, 3, t0)]

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
    torch.manual_seed(20261117); torch.set_num_threads(1)
    for name, K, D, q, pfn, V, tgt in CASES:
        ex = exact(K, D, q, pfn, V); assert sum(ex) == 1
        tv_ex = sum(abs(a - b) for a, b in zip(ex, tgt)) / 2
        emp = simulate(K, D, q, pfn, V, N)
        tv_emp = sum(abs(e - float(b)) for e, b in zip(emp, tgt)) / 2
        z_t = [(e - float(x)) / math.sqrt(float(x) * (1 - float(x)) / N) for e, x in zip(emp, tgt)]
        z_e = [(e - float(x)) / math.sqrt(float(x) * (1 - float(x)) / N) for e, x in zip(emp, ex)]
        print(f"\n{name}  N={N}")
        print("  target        ", [str(x) for x in tgt])
        print("  exact rule    ", [str(x) for x in ex], " TV(rule,target) =", tv_ex)
        print("  authors' code ", [f"{e:.4f}" for e in emp], f" TV(code,target) = {tv_emp:.4f}")
        print("  z vs target   ", [f"{z:+.2f}" for z in z_t])
        print("  z vs exact    ", [f"{z:+.2f}" for z in z_e], flush=True)
