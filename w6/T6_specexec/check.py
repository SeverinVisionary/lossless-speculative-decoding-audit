"""W6 / T6 -- SpecExec and its SpecInfer baseline (repo yandex-research/specexec @c7f24b32638dcbb0ef2d1176719980631730c4e8).
Sources are fetched at the pinned commit and sha256-checked, never copied into this repo.

Pinned files (sha256), each executed VERBATIM AS A WHOLE FILE (all lines) as a synthetic package `specdec`:
  specdec/utils.py      33cf6bbb7e4e976e344f8c62d4655a07b1de60ef9e83d50bfe82d633f7a70bdf
  specdec/trees.py      0ff2a8d3ead64e1a700babc2271dbafbcd0f3613be50d0546cc0e1ce94999f29
  specdec/spec_base.py  6aeea647fe11ac4dd1f6e7aa5bb7db5fd31a0d2f9ae7b5826a53fe583473f544
  specdec/spec_SI.py    92630c12659fa6f83dba33673b3114f0e6bc1598c6fe4d4f595605dbd1641024
  specdec/specexec.py   ead3310975d4adf53bba8f220510183570374e2a0af37d3082a1823f5f28e65c
  (read only, not executed: run_exp.py 33a61adfc9dd4125682e41252cbfa6ef149613b7c35500fa9731fb31c0a21cd6 -- L519
   `--replacement` is action="store_true", i.e. default False; engine/engines.py L16-110 read to write the engine mock.)
The driven entry point is the authors' SpecBase.generate (spec_base.py L24-143: warmup grow/validate + main loop),
which calls SpecExecBase.grow_tree/validate_tree (specexec.py L36-189, incl. the L141-171 match-to-one-target-sample
rule) or SpecInfer.grow_tree/select_best_children/validate_tree/_inference_step (spec_SI.py L22-295), and Tree
(trees.py, all of it).

Mocks / shims (ours), nothing else is replaced:
  * MockEngine stands in for engine.EngineRegular (draft and target). forward() records (token, position) at each
    cache_position (as DynamicCachePlus.update does with cache_position), reads the attended cache slots from the
    attention mask it is given (inverted mask: 0 = attend), orders them by their position ids and returns float32
    log-probabilities of a synthetic context-dependent law of the tokens after the prompt. reorder_cache_tokens,
    kv_len_used, clear_kv, set_max_len, max_len, device, model.dtype, config.model_type="llama" mirror
    EngineRegular L44-110 on that token store. Contexts that hit an unwritten slot or non-contiguous positions are
    counted (ANOM) and reported, not hidden.
  * Laws: V = 6, Dirichlet(2) rows keyed by crc32((salt, ctx)), salts "draft" / "target".
  * Tokenizer mock: encode(list)->list, decode/convert_ids_to_tokens -> "", eos_token_id = -1 (never emitted).
  * torch.cuda.synchronize / reset_peak_memory_stats / empty_cache / max_memory_allocated -> no-ops (CPU run).
  * Root logger set to WARNING after the modules load (utils.get_logger sets INFO and prints every iteration).

Cases (fixed before any law was seen; all V = 6, prompt = 2 dummy tokens, generate(max_new_tokens=1) = warmup
iteration + one main iteration, so >= 2 tokens always exist):
  a1  SpecExecBase  T=1,   top_p=1,   max_budget=8,  max_beam_len=3, max_n_beams=4, max_branch_width=3
  a2  SpecExecBase  T=0.6, top_p=0.5, max_budget=12, max_beam_len=4, max_n_beams=6, max_branch_width=4
  aP  PLANTED a1: specexec.py L146 `target_token_choices = interim_t[target_parent_idxs]` replaced by an
      independent fresh target sample per tree node (siblings tested independently; L159-162 longest accepted
      path still selected). Failure class: independent sibling tests + longest-path selection.
  b1  SpecInfer default (replacement=False)  T=1,   top_p=1,   max_n_beams=3, max_beam_len=2
  b2  SpecInfer default (replacement=False)  T=0.6, top_p=0.5, max_n_beams=4, max_beam_len=3
  bP  PLANTED b1: spec_SI.py L286 `q[candidate_token_id] = 0` replaced by `q[candidate_token_id] = q[candidate_token_id]`
      (q not updated after a rejected sibling drawn without replacement). Failure class: stale q / i.i.d. residual
      rule on without-replacement drafts.
  c1  SpecInfer --replacement (replacement=True), config of b1     -- measured test of the opt-in flag (S4 rule)
  c2  SpecInfer --replacement (replacement=True), config of b2
  top_p = 0.5 is used instead of the paper's 0.9 because the code's top-p filter (utils.py L177-187,
  specexec.py L210-221) sorts DESCENDING and removes head tokens with cumulative mass <= 1 - top_p; at V = 6 with
  0.9 it removes nothing, at 0.5 it zeroes the top token(s) and so exercises zero-mass target entries.
Target law (the statistic's reference): the code's own target sampling law, utils.get_sampling_probas(target
logits, T, top_p) (same filter as specexec.sampler_from_logits), composed over the first two tokens.
Statistic (fixed in advance): primary = law of the FIRST generated token; secondary = joint law of the first TWO
generated tokens (36 cells). Per case: empirical law, TV and max|z| vs target. No exact port is written; b1/b2
serve as the A1 control for c1/c2.

usage: python3.12 check.py smoke | run [N=200000] [cases=a1,a2,aP,b1,b2,bP,c1,c2]
"""
import hashlib, logging, math, subprocess, sys, time, types, zlib
import numpy as np
import torch

COMMIT = "c7f24b32638dcbb0ef2d1176719980631730c4e8"
PIN = {"specdec/utils.py": "33cf6bbb7e4e976e344f8c62d4655a07b1de60ef9e83d50bfe82d633f7a70bdf",
       "specdec/trees.py": "0ff2a8d3ead64e1a700babc2271dbafbcd0f3613be50d0546cc0e1ce94999f29",
       "specdec/spec_base.py": "6aeea647fe11ac4dd1f6e7aa5bb7db5fd31a0d2f9ae7b5826a53fe583473f544",
       "specdec/spec_SI.py": "92630c12659fa6f83dba33673b3114f0e6bc1598c6fe4d4f595605dbd1641024",
       "specdec/specexec.py": "ead3310975d4adf53bba8f220510183570374e2a0af37d3082a1823f5f28e65c"}
SEED, V, L0 = 20261117, 6, 2
torch.set_num_threads(1)

def fetch(path):
    raw = subprocess.run(["curl", "-fsSL", "--max-time", "60",
                          f"https://raw.githubusercontent.com/yandex-research/specexec/{COMMIT}/{path}"],
                         check=True, capture_output=True).stdout
    assert hashlib.sha256(raw).hexdigest() == PIN[path], f"pinned hash mismatch: {path}"
    return raw.decode()
SRC = {p: fetch(p) for p in PIN}

# --- shims: CPU run of code that calls torch.cuda.* for timing/memory stats only
torch.cuda.synchronize = lambda *a, **k: None
torch.cuda.reset_peak_memory_stats = lambda *a, **k: None
torch.cuda.empty_cache = lambda *a, **k: None
torch.cuda.max_memory_allocated = lambda *a, **k: 0

pkg = types.ModuleType("specdec"); pkg.__path__ = []; sys.modules["specdec"] = pkg
def load(name, src):
    m = types.ModuleType("specdec." + name); m.__package__ = "specdec"
    sys.modules["specdec." + name] = m; setattr(pkg, name, m)
    exec(compile(src, f"specdec/{name}.py@{COMMIT[:7]}", "exec"), m.__dict__)
    return m
for n in ["utils", "trees", "spec_base", "spec_SI", "specexec"]:
    load(n, SRC[f"specdec/{n}.py"])

def planted(path, lineno, old, new, modname):
    lines = SRC[path].split("\n")
    assert lines[lineno - 1] == old, (path, lineno, lines[lineno - 1])
    lines[lineno - 1] = new
    return load(modname, "\n".join(lines))
SX_OLD = "        target_token_choices = interim_t[target_parent_idxs]"
SX_NEW = ("        target_token_choices = torch.stack([(lambda t: (t.__setitem__(input_token_map_bool, "
          "self.sampler_from_logits(logits=target_logits, temperature=temperature, top_p=top_p)[0]), t)[1])"
          "(torch.ones_like(self.tree.tokens))[pi] for pi in target_parent_idxs]) if target_parent_idxs.numel() "
          "else interim_t[target_parent_idxs]")
SI_OLD = "                q[candidate_token_id] = 0"
SI_NEW = "                q[candidate_token_id] = q[candidate_token_id]"
sx_planted = planted("specdec/specexec.py", 146, SX_OLD, SX_NEW, "specexec_planted")
si_planted = planted("specdec/spec_SI.py", 286, SI_OLD, SI_NEW, "spec_SI_planted")
logging.getLogger().setLevel(logging.WARNING)

# --- synthetic laws
_LAW = {}
def law(salt, ctx):
    k = (salt, ctx)
    if k not in _LAW:
        rs = np.random.RandomState(zlib.crc32(repr(k).encode()) & 0x7FFFFFFF)
        _LAW[k] = rs.dirichlet([2.0] * V)
    return _LAW[k]
ANOM, PATH = [0], []

class MockEngine:
    def __init__(self, salt):
        self.salt, self.device, self.max_len = salt, torch.device("cpu"), 64
        self.model = types.SimpleNamespace(dtype=torch.float32)
        self.config = types.SimpleNamespace(model_type="llama", _name_or_path=f"mock-{salt}")
        self.store = []                                   # per cache slot: (token, position); (-1, -1) unwritten
    @property
    def kv_len_used(self): return len(self.store)
    def clear_kv(self): self.store = []
    def set_max_len(self, n): self.max_len = n
    def forward(self, input_ids, attention_mask=None, position_ids=None, cache_position=None):
        attention_mask = attention_mask[..., : cache_position.max() + 1]   # as EngineRegular L44
        cp, ids, pos = cache_position.tolist(), input_ids[0].tolist(), position_ids[0].tolist()
        if len(self.store) < max(cp) + 1: self.store += [(-1, -1)] * (max(cp) + 1 - len(self.store))
        for c, t, p in zip(cp, ids, pos): self.store[c] = (t, p)
        if self.salt == "target" and not PATH:              # code-path record (smoke only): first validate's tree
            root = [t for t, p in zip(ids, pos) if p == L0]
            PATH.append((len(cp), len(root), len(set(root)), max(np.unique(pos, return_counts=True)[1])))
        m = attention_mask[0, 0]
        allowed = (m == 0) if m.min() < 0 else (m != 0)
        out = np.empty((len(cp), V))
        for r in range(len(cp)):
            ent = sorted((self.store[j][1], self.store[j][0]) for j in torch.where(allowed[r])[0].tolist())
            if any(t < 0 for _, t in ent) or [p for p, _ in ent] != list(range(len(ent))): ANOM[0] += 1
            out[r] = np.log(law(self.salt, tuple(t for _, t in ent)[L0:]))
        return torch.tensor(out, dtype=torch.float32)[None]
    def reorder_cache_tokens(self, source_token_idxs, dest_token_idxs=None):   # EngineRegular L81-105 semantics
        size = len(self.store)
        if source_token_idxs.dtype == torch.bool: source_token_idxs = torch.where(source_token_idxs)[0]
        left = int(dest_token_idxs.min()) if dest_token_idxs is not None else 0
        src = [s for s in source_token_idxs.tolist() if s < size]
        self.store = self.store[:left] + [self.store[s] for s in src]

class Tok:
    eos_token_id, vocab_size = -1, V
    def encode(self, prompt): return list(prompt)
    def decode(self, *a, **k): return ""
    def convert_ids_to_tokens(self, *a, **k): return ""

SXK1 = dict(temperature=1.0, top_p=1.0, max_budget=8, max_beam_len=3, max_n_beams=4, max_branch_width=3)
SXK2 = dict(temperature=0.6, top_p=0.5, max_budget=12, max_beam_len=4, max_n_beams=6, max_branch_width=4)
SIK1 = dict(temperature=1.0, top_p=1.0, max_n_beams=3, max_beam_len=2)
SIK2 = dict(temperature=0.6, top_p=0.5, max_n_beams=4, max_beam_len=3)
SX, SI = sys.modules["specdec.specexec"].SpecExecBase, sys.modules["specdec.spec_SI"].SpecInfer
CASES = {"a1": (SX, SXK1), "a2": (SX, SXK2), "aP": (sx_planted.SpecExecBase, SXK1),
         "b1": (SI, dict(SIK1, replacement=False)), "b2": (SI, dict(SIK2, replacement=False)),
         "bP": (si_planted.SpecInfer, dict(SIK1, replacement=False)),
         "c1": (SI, dict(SIK1, replacement=True)), "c2": (SI, dict(SIK2, replacement=True))}

def trial(cls, kw):
    g = cls(MockEngine("draft"), MockEngine("target"), Tok())
    out = g.generate(prompt=[0] * L0, max_new_tokens=1, seed=None, **kw)
    return out[L0:L0 + 2]

def tgt(ctx, T, top_p):
    lg = torch.tensor(np.log(law("target", ctx)), dtype=torch.float64)[None]
    return sys.modules["specdec.utils"].get_sampling_probas(lg, T, top_p)[0].numpy()
def hf_nucleus(ctx, T, top_p):                      # standard (ascending-sort) nucleus, for information only
    pr = np.exp(np.log(law("target", ctx)) / T); pr /= pr.sum()
    o = np.argsort(pr); cum = np.cumsum(pr[o]); rm = cum <= 1 - top_p; rm[-1] = False
    pr = pr.copy(); pr[o[rm]] = 0; return pr / pr.sum()
def zstats(c, ref, N):
    return [(c[v] - N * ref[v]) / math.sqrt(max(N * ref[v] * (1 - ref[v]), 1e-12)) for v in range(len(ref))]

def run(N, cases):
    for c in cases:
        cls, kw = CASES[c]; T, tp = kw["temperature"], kw["top_p"]
        torch.manual_seed(SEED); ANOM[0] = 0
        c1, c2 = np.zeros(V), np.zeros(V * V); t0 = time.time()
        for _ in range(N):
            a, b = trial(cls, kw); c1[a] += 1; c2[a * V + b] += 1
        t1 = tgt((), T, tp); t2 = np.array([t1[a] * tgt((a,), T, tp)[b] for a in range(V) for b in range(V)])
        z1, z2 = zstats(c1, t1, N), zstats(c2, t2, N)
        print(f"case {c} N={N} {kw}: first-token freq {np.round(c1 / N, 5).tolist()} target {np.round(t1, 5).tolist()} "
              f"TV {0.5 * np.abs(c1 / N - t1).sum():.5f} max|z| {max(map(abs, z1)):.2f} | two-token TV "
              f"{0.5 * np.abs(c2 / N - t2).sum():.5f} max|z| {max(map(abs, z2)):.2f} | ctx anomalies {ANOM[0]} | "
              f"{time.time() - t0:.0f}s", flush=True)
        if tp < 1:
            h = hf_nucleus((), T, tp)
            print(f"  info: TV(code top-p target, standard nucleus target) first token = {0.5 * np.abs(h - t1).sum():.5f}")

def smoke(n=30):
    print("pinned", {k.split('/')[-1]: v[:12] for k, v in PIN.items()})
    tot = 0.0
    for c, (cls, kw) in CASES.items():
        torch.manual_seed(SEED); ANOM[0] = 0; t0 = time.process_time(); rec = []
        for _ in range(n):
            PATH.clear(); r = trial(cls, kw); assert len(r) == 2; rec.append(PATH[0])
        dt = (time.process_time() - t0) / n; tot += dt
        rec = np.array(rec)
        print(f"smoke {c}: {n} trials ok, {dt * 1e3:.1f} ms CPU/trial -> N=200000 ~ {dt * 2e5 / 3600:.2f} h; ctx anomalies {ANOM[0]}; "
              f"first validate: mean inputs {rec[:, 0].mean():.1f}, mean root children {rec[:, 1].mean():.1f}, "
              f"trials with duplicate root children {int((rec[:, 1] > rec[:, 2]).sum())}, max level width {rec[:, 3].max()}")
    print(f"smoke total projected N=200000 all cases: {tot * 2e5 / 3600:.2f} h single thread (no law printed)")

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if mode == "smoke": smoke()
    else: run(int(sys.argv[2]) if len(sys.argv) > 2 else 200000,
              sys.argv[3].split(",") if len(sys.argv) > 3 else list(CASES))
