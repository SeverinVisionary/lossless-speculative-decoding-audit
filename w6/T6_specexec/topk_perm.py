import sys, os, importlib.util, torch
mode=sys.argv[1]; N=int(sys.argv[2])
_tk = torch.Tensor.topk
g = torch.Generator().manual_seed(7)
def topk(self, k, dim=-1, largest=True, sorted=True):
    r = _tk(self, k, dim=dim, largest=largest, sorted=sorted)
    if sorted or mode == "none": return r
    n = r.values.shape[dim]; perm = torch.randperm(n, generator=g)
    if mode == "rev": perm = torch.arange(n - 1, -1, -1)
    return torch.return_types.topk((r.values.index_select(dim, perm), r.indices.index_select(dim, perm)))
torch.Tensor.topk = topk
sys.argv = ["diag.py", str(N), "a2tree_T1p1"]
__file__ = os.path.abspath("diag.py"); exec(compile(open("diag.py").read(), __file__, "exec"))
