# Isolate the order-dependent topk call site: permute topk(sorted=False) output only when called from one function.
import sys, os, inspect, torch
site = sys.argv[1]; N = int(sys.argv[2]); here = sys.argv[3]
_tk = torch.Tensor.topk
g = torch.Generator().manual_seed(7)
def topk(self, k, dim=-1, largest=True, sorted=True):
    r = _tk(self, k, dim=dim, largest=largest, sorted=sorted)
    if sorted or site == "none": return r
    fn = inspect.currentframe().f_back.f_code.co_name
    if (site == "trim" and fn != "trim_budget") or (site == "beams" and fn != "get_next_beams") : return r
    n = r.values.shape[dim]; perm = torch.randperm(n, generator=g)
    return torch.return_types.topk((r.values.index_select(dim, perm), r.indices.index_select(dim, perm)))
torch.Tensor.topk = topk
os.chdir(here); sys.argv = ["diag.py", str(N), "a2tree_T1p1"]
__file__ = os.path.join(here, "diag.py"); exec(compile(open("diag.py").read(), __file__, "exec"))
