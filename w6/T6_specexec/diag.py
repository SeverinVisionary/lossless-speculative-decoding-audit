"""T6 a2 diagnostic (2026-11-19, AI-prepared). Case a2 failed in the cloud (torch 2.15: z 37 / 170) but is clean
locally (torch 2.7, N = 20k: z 1.42 / 2.06; the four one-factor variants below also clean at 20k).
Runs check.py's harness unchanged with extra cases that each change one factor of a2, plus a2 itself.
usage: python3 diag.py N [cases]   (cases default: a2,a1tree_T.6p.5,a2tree_T1p1,a2tree_T.6p1,a2tree_T1p.5)"""
import os, sys, importlib.util
import torch
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
cases = sys.argv[2].split(",") if len(sys.argv) > 2 else ["a2", "a1tree_T.6p.5", "a2tree_T1p1", "a2tree_T.6p1", "a2tree_T1p.5"]
sys.argv = ["check.py", "none"]
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("chk", os.path.join(here, "check.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
print("torch", torch.__version__, flush=True)
for name, kw in [("a1tree_T.6p.5", dict(m.SXK1, temperature=0.6, top_p=0.5)), ("a2tree_T1p1", dict(m.SXK2, temperature=1.0, top_p=1.0)),
                 ("a2tree_T.6p1", dict(m.SXK2, top_p=1.0)), ("a2tree_T1p.5", dict(m.SXK2, temperature=1.0))]:
    m.CASES[name] = (m.SX, kw)
m.run(N, cases)
