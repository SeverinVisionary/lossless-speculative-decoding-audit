import sys, importlib.util, numpy as np, torch
N=int(sys.argv[1]); sys.argv=["check.py","none"]
spec=importlib.util.spec_from_file_location("chk","check.py"); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
L222="                self.tokens[accept_length] = residual.multinomial(num_samples=1, replacement=True)"
L224="        self.tokens[:accept_length] = self.tokens[accept_list]"
assert m.SPT[221]==L222 and m.SPT[223]==L224
s=list(m.SPT); m.SPT[221]="                _bonus = residual.multinomial(num_samples=1, replacement=True)"
m.SPT[223]=L224+"\n        if not terminal: self.tokens[accept_length] = _bonus"
torch.set_num_threads(1)
for name,tree in [("star3",{0:[1,2,3]}),("treeA",m.TREE_A)]:
    m.CASES[name]=dict(tree=tree,T=0.6,P=1.0,fresh=True,planted=False)
    torch.manual_seed(m.SEED); trial=m.make(name); C=np.zeros(8)
    for _ in range(N): g,_=trial(); C[g[0]]+=1
    t=m.eff_target((),0.6,1.0); e=C/N; z=np.max(np.abs(e-t)/np.sqrt(np.maximum(t*(1-t),1e-12)/N))
    print("fixed", name, N, f"TV {0.5*np.abs(e-t).sum():.4f} max|z| {z:.1f}", flush=True)
