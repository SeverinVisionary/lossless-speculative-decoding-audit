"""Row 25 follow-up: Sequoia's own SpecInfer baseline, Tree/SpecInferTree.py @0ff3ff71 (AI-prepared).
Source fetched at the pin and sha256-checked, never copied into the repo:
  Tree/SpecInferTree.py fb9c8bd5dcd8c32544642e9209598f187d3f07747aba40bac3da784300ee318e
Executed verbatim: SpecInferTree.py L7-291 (the class), with the W6 check.py namespace (Tree.py L3-39, utils.py
get_residual / get_sampling_logits / ChildrenAccept), the W6 mock engines, laws, tree grow maps and target law.
Lead from an earlier check (round 17): verify() writes the bonus token (L229) before the gather (L231),
the same order as SpecTree L222/L224 (W6 defect). This script checks it.
Arms (fixed before any law was seen), all with fresh self.r per round (as W6 control C, so only the order differs):
  shipped : the code as pinned.
  fixed   : L229 draws into a temporary; the write to tokens[accept_length] moves after L231 (the W6 reorder).
Statistic: law of generated token 1 and joint law of tokens 1-2 vs the exact target law (W6 eff_target).
usage: python3.12 specinfer_check.py [N=40000]
"""
import hashlib, importlib.util, subprocess, sys
import numpy as np
import torch

HERE = __file__.rsplit("/", 1)[0]
spec = importlib.util.spec_from_file_location("chk", f"{HERE}/check.py")
sys_argv, sys.argv = sys.argv, ["check.py", "none"]
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); sys.argv = sys_argv

SHA = "fb9c8bd5dcd8c32544642e9209598f187d3f07747aba40bac3da784300ee318e"
raw = subprocess.run(["curl", "-fsSL", "--max-time", "60",
                      f"https://raw.githubusercontent.com/Infini-AI-Lab/Sequoia/{m.COMMIT}/Tree/SpecInferTree.py"],
                     check=True, capture_output=True).stdout
assert hashlib.sha256(raw).hexdigest() == SHA
SIT = raw.decode().split("\n")
L229 = "                self.tokens[accept_length] = residual.multinomial(num_samples=1, replacement=True)"
L231 = "        self.tokens[:accept_length] = self.tokens[accept_list]"
assert SIT[228] == L229 and SIT[230] == L231
assert SIT[6].startswith("class SpecInferTree(Tree):")


def build(fixed):
    ns = m.build(False)                     # W6 namespace: Tree, utils functions, CPU graph stand-ins
    src = list(SIT)
    if fixed:
        src[228] = "                _bonus = residual.multinomial(num_samples=1, replacement=True)"
        src[230] = L231 + "\n        if not terminal: self.tokens[accept_length] = _bonus"
    exec(compile("\n".join(src[6:291]) + "\n", "SpecInferTree_L7-291" + ("_FIXED" if fixed else ""), "exec"), ns)
    return ns


def make(tree, fixed, T=0.6, P=1.0):
    ns = build(fixed); gm = m.grow_map(tree); steps = len(gm["roots"]); gather = {}
    for i in range(steps - 1):
        mx = max(gm["branches"][i])
        gather[i] = torch.cat([torch.arange(b, dtype=torch.long) + j * mx for j, b in enumerate(gm["branches"][i])])
    def trial():
        dtype = torch.float16
        attn = torch.full((m.M, m.M), torch.finfo(dtype).min, dtype=dtype)
        st = ns["SpecInferTree"](draft_model_engine=m.MockEngine("draft", T), target_model_engine=m.MockEngine("target", T),
                                 prefix=torch.tensor([1] * m.L0), temperature=T, top_p=P, draft_kv_len=0, target_kv_len=0,
                                 max_length=m.M, device="cpu", max_target_seq=m.M, vocab_size=m.V, grow_map=gm,
                                 attn_mask=attn, sequence=torch.arange(m.M).long().unsqueeze(-1),
                                 new_tokens_buffer=torch.zeros(m.M).long(), parents_buffer=torch.zeros(m.M).long(),
                                 position_ids=torch.zeros(m.M).long(), residual_graph=ns["_residual_graph"],
                                 sampling_callables=None, sample_gather_indices=gather)
        n, terminate = m.L0, False
        while n < m.L0 + 2 and not terminate:
            st.r = torch.rand(st.r.shape, dtype=st.r.dtype)
            st.construct_grow_map()
            vt, _, _, terminate = st.verify(); n = vt.shape[0]
        return vt[m.L0:].tolist()
    return trial


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
    torch.set_num_threads(1)
    T12, _, T1 = m.target("C")                      # case C config: T 0.6, top_p 1.0
    for tname, tree in [("star3", {0: [1, 2, 3]}), ("treeA", m.TREE_A)]:
        for arm in ("shipped", "fixed"):
            torch.manual_seed(m.SEED); trial = make(tree, arm == "fixed")
            C1, C12, short, dup = np.zeros(m.V), np.zeros(m.V * m.V), 0, 0
            for _ in range(N):
                g = trial(); C1[g[0]] += 1
                if len(g) < 2: short += 1; continue
                C12[g[0] * m.V + g[1]] += 1; dup += g[0] == g[1]
            n = N - short; z1 = m.zst(C1, T1, N); z12 = m.zst(C12, T12, n)
            print(f"{tname} {arm} N={N} short={short}: token1 TV {0.5 * np.abs(C1 / N - T1).sum():.4f} "
                  f"max|z| {max(map(abs, z1)):.1f}; tokens1-2 TV {0.5 * np.abs(C12 / n - T12).sum():.4f} "
                  f"max|z| {max(map(abs, z12)):.1f}; P(t1==t2) {dup / n:.4f} vs target "
                  f"{sum(T12[a * m.V + a] for a in range(m.V)):.4f}", flush=True)
