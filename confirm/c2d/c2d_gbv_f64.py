"""C2d (row 23, precision follow-up to C2, C2b and C2c; AI-prepared). Same harness as ../c2c/c2c_gbv_trace.py (copied).
C2c traced every first-iteration test and found every off-top first token emitted by the residual at the first
position, which the shipped code reached 105 times in 2,100 against 0.3 expected. The level-0 test there divides two
numbers near 1e-7 to 1e-5, and the denominators are multiples of 2^-24. engine.py L122-123 and L129-130 start the block
masses as torch.ones(1) (float32, shape (1,)), so they stay float32 after multiplying by 0-dim float64 probabilities, and
L94-95 make `one` and `eps` float32. C2b's float64-logits arm therefore still computed the level-test denominator
(L152-156) in float32. Arms, interleaved per prompt in random order, on C2b's 35 prompts, first token only:
  shipped  as C2 (float32 logits), with C2c's logging lines (no change to any computed value or random draw)
  full64   float64 logits (C2b's LogitsF64) and float64 `one`, `eps`, ms_final, mb_final, m_s, m_b (dtype only;
           no other change), with the same logging
Fixed N per arm, no interim looks. Plan and decision rule: README.md in this folder, committed before launch.
"""
#!/usr/bin/env python3
"""q38a C2 (../../CONFIRM_PLAN.md, job C2; "Common rules" binding): row 23 SpecTr-GBV K = 3 at paper scale with a
matched-shape numerics control. Colab L4. AI-prepared 2026-11-24, before any run of this job.

Engine, pins, prompts and settings are those of ../../w9/w92_gbv.py (copied, not imported): junemily/SpecTr-GBV
@89021709f, src/util.py L74-113, src/kvcache.py L6-79, src/engine.py L68-253 (Decoding.speculative_decoding) executed
as a class body, all sha256-checked; DeepSeek-coder 6.7B base target / 1.3B base draft, float16, revisions pinned;
HumanEval prompts (data/humaneval.jsonl, strip + encode with special tokens); temperature 0.4, top_k 0, top_p 1,
gamma 8; logits cast to float32 before the authors' code (W7 M1); transformers 4.55.4 / accelerate 1.9.0.

Arms, interleaved in a random order per (sweep, prompt):
  shipped           authors' speculative_decoding(prefix, K = 3) as released.
  exact_same_shape  the SAME KVCacheModel calls (draft_cache.generate(prefix.repeat(3, 1), 8), then
                    target_cache.generate(x, 1): one target forward over the 3 x (prompt + 8) batch, same dtype,
                    kernels and float32 norm_logits), the SAME select_candidate / rollback bookkeeping, but the
                    accept/reject rule replaced by multi-draft recursive rejection sampling over the K = 3 i.i.d.
                    drafts (SpecInfer / Miao et al. 2024 Alg. "multi-step speculative sampling", unmerged drafts):
                    at depth a the surviving drafts (those whose first a tokens equal the accepted prefix) are tested
                    in index order; draft j's token y is accepted with prob min(1, p(y) / q_j(y)), else
                    p <- norm(max(p - q_j, 0)); if all survivors are rejected the correction token is drawn from the
                    final residual; if all 8 are accepted the bonus token is drawn from the target at that row.
                    Exact for independent proposals (each survivor's token is a fresh draw from its own q_j given the
                    accepted prefix, independent of the earlier tests), so any deviation of this arm from the
                    batch-1 reference law is numerics (batch/shape), not the rule. Self-tested on CPU in every run
                    (selftest(): V = 3 mock laws, exact two/three-token law; abort if it fails).
  ar                target-only: KVCacheModel(target).generate(prefix, 1) repeated, batch 1 (as w92).

PRIMARY (prespecified, CONFIRM_PLAN C2): first-token deterministic O-E over the top-50 target tokens. Reference law
per prompt: float64 softmax(target logits[:V] / 0.4) from ONE batch-1 float16 target forward over the prompt alone
(stored in ref_first_token.json). Cell r = 1..50 (r-th most probable token of each prompt, ties by id), pooled over
prompts and trajectories: O_r = sum 1[x_1 = top_r], E_r = sum p_r, Var_r = sum p_r (1 - p_r); z_r = (O-E)/sqrt(Var);
statistic = max_r |z_r|. Labels: CONFIRMED if shipped >= 4 and exact_same_shape <= 3 and ar <= 3; NOT CONFIRMED if
shipped < 4 and both controls pass; VOID if ar > 3 (rerun once, fresh seeds, same N; the rerun is final);
"VOID: numerics artifact" if ar <= 3 and exact_same_shape > 3 (then the W9.2 z 6.70 is a numerics artifact).
SECONDARY: A5 max|z| of w92 (first 16 tokens, randomised PIT against one full float16 forward over prompt + tokens,
10 u-bins x position groups {1,2,3-4,5-8,9-16}).
N: fixed C2_N per arm (default 4,200, reduced symmetrically from 7,000 for the ~4 h L4 budget; see README.md).
No interim statistics: progress lines and periodic files carry counts and elapsed time only; z is computed once,
after the last trajectory. Per-trajectory JSONL: arm, prompt, sweep, seed, 16 tokens, PIT (F, px, U), and every
verification uniform vu (torch.rand calls of the authors' code, logged by a delegating proxy that changes nothing;
for exact_same_shape also the residual / bonus inverse-CDF uniforms). Shipped's multinomial draws are not logged.

Run: see README.md. Env C2_*. Local: `--mark-done --results ...`; `--analyse trajectories.jsonl[.gz] ref_first_token.json`;
CPU smoke: C2_SMOKE=1 /usr/local/bin/python3 c2_gbv.py
"""
# BEGIN RUN_STATUS
RUN_STATUS_JSON = r'''{"done": false}'''
# END RUN_STATUS

import datetime
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import textwrap
import threading
import time
import traceback
import types
import zlib

ENV = os.environ
ENV.setdefault("TOKENIZERS_PARALLELISM", "false")
SMOKE = ENV.get("C2D_SMOKE", "0") == "1"
CFG = {
    "n_per_arm": int(ENV.get("C2D_N", "4" if SMOKE else "1050")),
    "work_hours": float(ENV.get("C2D_HOURS", "0.05" if SMOKE else "1.5")),     # safety time box only
    "total_hours": float(ENV.get("C2D_TOTAL_HOURS", "0.5" if SMOKE else "2.5")),
    "out": ENV.get("C2D_OUT", "/tmp/q38a_c2d_smoke" if SMOKE else "<runtime>/q38a_c2d"),
    "work": ENV.get("C2D_WORK", "/tmp/q38a_c2d_smoke_work" if SMOKE else "<runtime>/q38a_c2d_work"),
    "wait_min": float(ENV.get("C2D_WAIT_MIN", "0.1" if SMOKE else "20")),
    "partial_min": float(ENV.get("C2D_PARTIAL_MIN", "0.02" if SMOKE else "15")),
    "seed": int(ENV.get("C2D_SEED", "20261218")),
    "selftest_n": int(ENV.get("C2D_SELFTEST_N", "4000" if SMOKE else "6000")),
    "progress_sec": 180.0,
    "pit_tokens": 1,
    "top_cells": 50,
    "K": 3,
    "gpu": "L4",
    "smoke": SMOKE,
}
REPO_RAW = "https://raw.githubusercontent.com/junemily/SpecTr-GBV/"
REPO_SHA = "89021709f8ee00f0f94b8074fe6b188d9bdeb818"
FILES = {
    "src/engine.py": "3aaa7e3afedc33f9d3fc4f408c38113fb8f3c7264bb7431d633b74828ca979c0",
    "src/kvcache.py": "90039fcec4607a806ded2cac4981d271fd800641f34f1f42bb9fcb2b5c4513e0",
    "src/util.py": "6c30ee3073dc1a8c307f597076625b04c22a0638f5e24f99d39cd128c66101dc",
    "data/humaneval.jsonl": "4a74508c994b8b52830e5e32ac59792f5ff398950633a4784cb8a26594760eeb",
}
TARGET = ("deepseek-ai/deepseek-coder-6.7b-base", "ce2207a8bfef3ee92bd7dd4cc31c52cfa0046912")
DRAFT = ("deepseek-ai/deepseek-coder-1.3b-base", "c919139c3a9b4070729c8b2cca4847ab29ca8d94")
TEMP, TOP_K, TOP_P, GAMMA = 0.4, 0, 1.0, 8
POS_GROUPS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16)]
N_BINS = 10
ARMS = ("shipped", "full64")
SUBSET = [7, 25, 37, 45, 67, 68, 69, 72, 76, 79, 80, 85, 92, 93, 95, 96, 99, 106, 121, 124, 127, 131, 133, 136, 140, 141, 144, 146, 147, 148, 149, 150, 152, 153, 157]
RES_OLD = ("one\n                    - torch.minimum(\n                        ms_final * prob_s / (mb_final * prob_b + eps),\n"
           "                        one,\n                    )\n                    ** k_tensor")
RES_NEW = ("(one\n                    - torch.minimum(\n                        ms_final * prob_s / (mb_final * prob_b + eps),\n"
           "                        one,\n                    ))\n                    ** k_tensor")
TAG = "c2d"
SESSION = "q38a-c2d"
HF_TOKEN_FILE = "<runtime>/hf_token_upload"   # uploaded by the operator; read in place, never printed or moved


def now():
    return time.time()


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg):
    line = f"[{TAG} {stamp()}] {msg}"
    print(line, flush=True)
    try:
        with open(os.path.join(CFG["out"], f"{TAG}.log"), "a") as f:
            f.write(line + "\n")
    except Exception:
        pass


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path, obj):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def in_colab():
    try:
        return importlib.util.find_spec("google.colab") is not None
    except Exception:
        return False


def release_runtime(why):
    if SMOKE or not in_colab():
        log(f"release skipped outside Colab ({why})")
        return
    for attempt in range(4):
        try:
            log(f"run-once: {why}; releasing the runtime")
            from google.colab import runtime
            runtime.unassign()
            return
        except Exception as e:
            log(f"run-once: release attempt {attempt + 1} failed: {e!r}")
            time.sleep(15 * (attempt + 1))
    log(f"run-once: COULD NOT RELEASE THE RUNTIME. Run `colab stop -s {SESSION}` now.")


def guard():
    st = json.loads(RUN_STATUS_JSON)
    if not st.get("done"):
        print("run-once guard: OK to run (RUN_STATUS done=false)", flush=True)
        return
    msg = (f"Already completed {st.get('date', '?')}; results: {st.get('results', '?')}. Not re-running. "
           "To re-run on purpose (VOID rerun only), set done=false in confirm/c2d/RUN_STATUS_c2d.json and in this "
           "script's RUN_STATUS block, and change C2_SEED.")
    print(msg, flush=True)
    release_runtime("run already complete")
    raise SystemExit(msg)


def mark_done_local(results, note):
    me = pathlib.Path(__file__).resolve()
    status = {"done": True, "date": datetime.date.today().isoformat(), "results": results, "note": note}
    src = me.read_text()
    a, b = src.index("# BEGIN RUN_STATUS\n"), src.index("# END RUN_STATUS\n")
    me.write_text(src[:a] + "# BEGIN RUN_STATUS\nRUN_STATUS_JSON = r'''" + json.dumps(status) + "'''\n" + src[b:])
    (me.parent / "RUN_STATUS_c2d.json").write_text(json.dumps(status, indent=1) + "\n")
    print("marked DONE:", me, me.parent / "RUN_STATUS_c2d.json")


def sh(cmd):
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def assert_gpu():
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True)
    name = out.stdout.strip()
    log(f"GPU: {name!r}")
    if CFG["gpu"] not in name:
        raise SystemExit(f"GPU assert failed: want {CFG['gpu']}, got {name!r}")
    return name


def hf_token():
    """Token text from the operator's upload, read in place (not moved, not printed). The pinned models are public,
    so None is fine."""
    try:
        with open(HF_TOKEN_FILE) as f:
            t = f.read().strip()
        return t or None
    except Exception:
        return None


def install_deps():
    if "transformers" in sys.modules:
        import transformers
        if transformers.__version__ != "4.55.4":
            raise SystemExit("transformers already imported at " + transformers.__version__ +
                             f"; run `colab restart-kernel -s {SESSION}` and exec again")
    # As w92 (A9 note): the repo's pinned 4.45.2 returns a legacy tuple cache that KVCacheModel cannot use.
    sh([sys.executable, "-m", "pip", "install", "-q", "transformers==4.55.4", "accelerate==1.9.0", "hf_transfer"])


def fetch_repo():
    src = os.path.join(CFG["work"], "gbv_src")
    os.makedirs(src, exist_ok=True)
    out = {}
    for rel, want in FILES.items():
        dest = os.path.join(src, os.path.basename(rel))
        if not os.path.exists(dest):
            subprocess.run(["curl", "-fsSL", "--max-time", "60", "-o", dest, REPO_RAW + REPO_SHA + "/" + rel],
                           check=True)
        got = sha256_file(dest)
        if got != want:
            raise SystemExit(f"sha256 mismatch {rel}: {got}")
        out[rel] = open(dest).read()
    log(f"sha256 OK: {len(FILES)} files @ {REPO_SHA[:8]}")
    return out


class TorchProxy(types.ModuleType):
    """Delegates every attribute to torch; torch.rand is wrapped to append the drawn values to `sink` (logging only;
    the call and the returned tensor are unchanged)."""
    def __init__(self, torch):
        super().__init__("torch")
        object.__setattr__(self, "_t", torch)
        object.__setattr__(self, "sink", None)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_t"), name)

    def rand(self, *a, **kw):
        r = object.__getattribute__(self, "_t").rand(*a, **kw)
        s = object.__getattribute__(self, "sink")
        if s is not None:
            s.extend(float(v) for v in r.flatten().tolist())
        return r


TRACE_PATCHES = [  # (anchor, inserted after the anchor line, same indentation as the anchor); logging only
    ("                    acceptance_prob = numerator / (denominator + eps)\n",
     "                    _TR.append(('lvl', j, i, float(acceptance_prob), float(numerator), float(denominator), float(m_s), float(m_b)))\n"),
    ("                    if candidate_key in seen_prefixes:\n",
     "                        _TR.append(('skip', j, i))\n"),
    ("                acceptance_prob = (m_b * (1 - exp_term(ratio))) / (1 - exp_term(m_s) + eps)\n",
     "                _TR.append(('fin', j, float(acceptance_prob), float(m_s), float(m_b)))\n"),
    ("            accepted_tokens = n - prefix_len + 1\n",
     "            _TR.append(('end', int(n - prefix_len + 1), int(selected_candidate), x[:, prefix_len:prefix_len + gamma].tolist(), "
     "draft_cache.prob_history[:, prefix_len - 1:prefix_len + gamma - 1].gather(-1, x[:, prefix_len:prefix_len + gamma].unsqueeze(-1)).squeeze(-1).tolist(), "
     "target_probs[:, prefix_len - 1:prefix_len + gamma - 1].gather(-1, x[:, prefix_len:prefix_len + gamma].unsqueeze(-1)).squeeze(-1).tolist(), "
     "torch.topk(target_probs[0, prefix_len - 1], 5).indices.tolist(), torch.topk(target_probs[0, prefix_len - 1], 5).values.tolist(), "
     "torch.topk(draft_cache.prob_history[0, prefix_len - 1], 5).indices.tolist(), torch.topk(draft_cache.prob_history[0, prefix_len - 1], 5).values.tolist()))\n"),
    ("                residual = residual / residual.sum().clamp_min(eps)\n",
     "                _TR.append(('res', int(n - prefix_len + 1), torch.topk(residual, 5).indices.tolist(), torch.topk(residual, 5).values.tolist(), "
     "float(ms_final), float(mb_final), "
     "float((prob_b.double() * (1 - torch.minimum(prob_s.double() / (prob_b.double() + 1e-300), torch.ones((), dtype=torch.float64, device=prob_b.device))) ** K).sum()), "
     "float((prob_b.double() * (1 - torch.minimum(prob_s.double() / (prob_b.double() + 1e-300), torch.ones((), dtype=torch.float64, device=prob_b.device)) ** K)).sum())))\n"),
]
H_OLD = ("                if torch.rand(1, device=draft_device) < acceptance_prob:\n"
         "                    accepted_sequence = final_sequence\n")
H_NEW = ("                _fk = tuple(final_sequence.tolist())\n"
         "                if _fk in seen_prefixes:\n"
         "                    _TR.append(('hskip', j))\n"
         "                if _fk not in seen_prefixes and torch.rand(1, device=draft_device) < acceptance_prob:\n"
         "                    accepted_sequence = final_sequence\n")
H_ADD_OLD = ("                    mb_final = m_b\n                    break\n")
H_ADD_NEW = ("                    mb_final = m_b\n                    break\n                seen_prefixes.add(_fk)\n")


def load_gbv(files, torch, fixres=False, stated=False, acc64=False):
    """As w92 / w7 load_gbv: util L74-113, kvcache L6-79, engine L68-253 as a class body; `torch` is the proxy."""
    import torch.nn.functional as Fnn
    tp = TorchProxy(torch)
    e_src = files["src/engine.py"]
    if fixres or stated:
        assert e_src.count(RES_OLD) == 1, "residual patch site not found"
        e_src = e_src.replace(RES_OLD, RES_NEW)
    if stated:   # Alg. 1 L12 (x^L_k not in H) and L15 (H <- H + {x^L_k}) on the full block
        assert e_src.count(H_OLD) == 1 and e_src.count(H_ADD_OLD) == 1, "H patch site not found"
        e_src = e_src.replace(H_OLD, H_NEW).replace(H_ADD_OLD, H_ADD_NEW)
    if acc64:    # dtype only: float64 block masses and constants (engine.py L94-95, L122-123, L129-130)
        for o_, n_, c_ in (("torch.ones(1, device=draft_device)", "torch.ones(1, device=draft_device, dtype=torch.float64)", 4),
                           ("eps = torch.tensor(1e-20, device=draft_device)", "eps = torch.tensor(1e-20, device=draft_device, dtype=torch.float64)", 1),
                           ("one = torch.tensor(1.0, device=draft_device)", "one = torch.tensor(1.0, device=draft_device, dtype=torch.float64)", 1)):
            assert e_src.count(o_) == c_, f"acc64 patch site count: {o_}"
            e_src = e_src.replace(o_, n_)
    for anchor, ins in TRACE_PATCHES:
        assert e_src.count(anchor) == 1, f"trace anchor not found: {anchor.strip()[:50]}"
        e_src = e_src.replace(anchor, anchor + ins)
    utl, kvc, eng = (files["src/util.py"].split("\n"), files["src/kvcache.py"].split("\n"), e_src.split("\n"))
    ns = {"torch": tp, "F": Fnn, "time": time, "_TR": []}
    exec(compile("\n".join(utl[73:113]) + "\n", "gbv_util_L74-113", "exec"), ns)
    exec(compile("\n".join(kvc[5:79]) + "\n", "gbv_kvcache_L6-79", "exec"), ns)
    added = e_src.count("\n") - files["src/engine.py"].count("\n")   # lines inserted by the patches
    body = textwrap.dedent("\n".join(eng[67:253 + added]))
    exec(compile("class Engine:\n" + textwrap.indent(body, "    ") + "\n", "gbv_engine_L68-253", "exec"), ns)
    ns["_proxy"] = tp
    return ns


def inv_cdf(p, u):
    """Index i with cdf(i-1) <= u * total < cdf(i); p float64 1-D (any device)."""
    import torch
    c = torch.cumsum(p, 0)
    i = int(torch.searchsorted(c, (u * c[-1]).reshape(1)).item())
    return min(i, p.shape[0] - 1)


def exact_decoding(ns, draft_model, target_model, V, prefix, K, gamma, max_tokens, temp, top_k, top_p, sink, stats):
    """exact_same_shape: speculative_decoding's model calls and cache bookkeeping (engine.py L75-116, L192-223) with
    the accept/reject rule (L118-190) replaced by recursive rejection sampling over the K i.i.d. drafts."""
    import torch
    KV = ns["KVCacheModel"]
    initial = prefix.shape[1]
    dev = draft_model.device
    prefix = prefix.long().to(dev)
    draft_cache = KV(draft_model, V, temp, top_k, top_p)
    target_cache = KV(target_model, V, temp, top_k, top_p)
    iters = 0

    def u01():
        r = float(torch.rand(1, dtype=torch.float64).item())   # CPU generator, seeded per trajectory
        sink.append(r)
        return r

    while prefix.shape[1] < initial + max_tokens:
        iters += 1
        L = prefix.shape[1]
        x = draft_cache.generate(prefix.repeat(K, 1), gamma)               # engine L112-114
        target_cache.generate(x.to(target_model.device), 1)                # engine L115
        tp = target_cache.prob_history.to(dev)                             # engine L116
        dp = draft_cache.prob_history
        surv = list(range(K))
        a, corr = 0, None
        while a < gamma:
            pos = L + a
            p = tp[surv[0], pos - 1].double()
            acc = None
            for j in surv:
                y = int(x[j, pos])
                q = dp[j, pos - 1].double()
                qy, py = float(q[y]), float(p[y])
                u = u01()
                if qy > 0 and u * qy < py:          # u < min(1, p/q)
                    acc = y
                    break
                r = torch.clamp(p - q, min=0.0)
                if float(r.sum()) <= 0.0:           # p <= q everywhere: numerically p == q; keep p (never hit if exact)
                    stats["empty_residual"] += 1
                    continue
                p = r / r.sum()
            if acc is None:
                corr = inv_cdf(p, u01())
                break
            surv = [j for j in surv if int(x[j, pos]) == acc]
            a += 1
        sel = surv[0]
        n = L - 1 + a
        if a > 0:
            prefix = torch.cat((prefix, x[sel, L:L + a].unsqueeze(0)), dim=1)
            target_cache.select_candidate(sel)
            draft_cache.select_candidate(sel)
        if a < gamma:
            nt = torch.tensor([[corr]], device=dev, dtype=torch.long)
            prefix = torch.cat((prefix, nt), dim=1).long()
            target_cache.rollback(n + 1)
            draft_cache.rollback(n + 1)
        else:
            pb = target_cache.prob_history[sel, -1, :V].double()
            nt = torch.tensor([[inv_cdf(pb, u01())]], device=dev, dtype=torch.long)
            prefix = torch.cat((prefix, nt), dim=1).long()
            target_cache.rollback(n + 2)
            draft_cache.rollback(n + 1)
    return prefix[:, :initial + max_tokens], iters


# ---------------------------------------------------------------- CPU self-test of the exact rule (every run)
def selftest(ns, n_traj, seed):
    """V = 3 context-dependent mock laws (as ../../spectr_gbv/gbv_check.py, our code), real KVCacheModel and the
    authors' engine. Law of the first 3 tokens: exact_decoding must match the target joint (max|z| over 27 cells <= 4.5);
    shipped is reported for contrast. K = 3, gamma = 2 (crosses an iteration boundary, exercises bonus + survivors)."""
    import numpy as np
    import torch
    Vm, L0 = 3, 2

    def law(ctx, salt):
        rs = np.random.RandomState(zlib.crc32(repr((salt, ctx)).encode()) & 0x7FFFFFFF)
        return rs.dirichlet([2.0] * Vm)

    class MockCache:
        def __init__(self, ids): self.ids = ids
        def get_seq_length(self): return self.ids.shape[1]
        def crop(self, n): self.ids = self.ids[:, :n]
        def batch_select_indices(self, idx): self.ids = self.ids[idx]
        def batch_repeat_interleave(self, b): self.ids = self.ids.repeat_interleave(b, dim=0)

    class MockModel:
        device = torch.device("cpu")

        def __init__(self, salt): self.salt = salt

        def __call__(self, input_ids, past_key_values=None, use_cache=True):
            if past_key_values is None:
                full, start, cache = input_ids, 0, MockCache(input_ids)
            else:
                cache = past_key_values
                start = cache.get_seq_length()
                full = torch.cat((cache.ids, input_ids), dim=1)
                cache.ids = full
            out = np.empty((full.shape[0], full.shape[1] - start, Vm))
            for b in range(full.shape[0]):
                row = full[b].tolist()
                for t in range(start, full.shape[1]):
                    out[b, t - start] = np.log(law(tuple(row[L0:t + 1]), self.salt) + 1e-300)
            return types.SimpleNamespace(logits=torch.tensor(out), past_key_values=cache)

    dm, tm = MockModel("draft"), MockModel("target")
    T = 3
    tgt = np.zeros([Vm] * T)
    for c in np.ndindex(*[Vm] * T):
        pr = 1.0
        for t in range(T):
            pr *= law(tuple(c[:t]), "target")[c[t]]
        tgt[c] = pr
    res = {}
    torch.manual_seed(seed)
    for arm, n_arm in (("exact_same_shape", n_traj), ("shipped", n_traj // 2)):
        cnt = np.zeros([Vm] * T)
        t0 = now()
        for _ in range(n_arm):
            pre = torch.zeros(1, L0, dtype=torch.long)
            if arm == "shipped":
                e = ns["Engine"]()
                e.draft_model, e.target_model, e.vocab_size = dm, tm, Vm
                e.args = types.SimpleNamespace(temp=1.0, top_k=0, top_p=1.0, gamma=2, max_tokens=T)
                out, _ = e.speculative_decoding(pre, 3)
            else:
                out, _ = exact_decoding(ns, dm, tm, Vm, pre, 3, 2, T, 1.0, 0, 1.0, [], {"empty_residual": 0})
            cnt[tuple(out[0, L0:L0 + T].tolist())] += 1
        z = (cnt - n_arm * tgt) / np.sqrt(n_arm * tgt * (1 - tgt))
        res[arm] = {"n": n_arm, "max_abs_z": round(float(np.abs(z).max()), 3),
                    "tv": round(float(0.5 * np.abs(cnt / n_arm - tgt).sum()), 4), "sec": round(now() - t0, 1)}
    log(f"selftest (V=3 mocks, K=3, gamma=2, 3-token law): {res}")
    if res["exact_same_shape"]["max_abs_z"] > 4.5:
        raise SystemExit(f"selftest FAILED: exact_same_shape is not exact on the mocks ({res})")
    return res


# ---------------------------------------------------------------- statistics (computed once, at the end)
def pos_group(t):  # t is 1-based
    for g, (lo, hi) in enumerate(POS_GROUPS):
        if lo <= t <= hi:
            return g
    return None


def zstats(cells):
    zs, mx = [], 0.0
    for row in cells:
        n = sum(row)
        zr = []
        for c in row:
            z = (c - n / N_BINS) / math.sqrt(n * (1 / N_BINS) * (1 - 1 / N_BINS)) if n > 0 else 0.0
            zr.append(round(z, 3))
            mx = max(mx, abs(z))
        zs.append(zr)
    return zs, round(mx, 3)


def primary_stats(oe):
    o, e, v = oe
    z = [(o[r] - e[r]) / math.sqrt(v[r]) if v[r] > 0 else 0.0 for r in range(len(o))]
    k = max(range(len(z)), key=lambda r: abs(z[r]))
    return {"O": o, "E": [round(x, 4) for x in e], "Var": [round(x, 4) for x in v], "z": [round(x, 3) for x in z],
            "max_abs_z": round(abs(z[k]), 3), "argmax_rank": k + 1}


def outcome(p):
    return "see README decision rule (off-top counts and exact Poisson tails computed offline)"
    s, x, a = (p[k]["max_abs_z"] for k in ARMS)
    if a > 3:
        return "VOID (AR control > 3; rerun once with fresh seeds, same N; the rerun is final)"
    if x > 3:
        return ("VOID: numerics artifact (exact_same_shape > 3 while AR <= 3; the W9.2 z 6.70 is a numerics "
                "artifact; row 23 rests on W7 plus the exact enumeration)")
    return "CONFIRMED" if s >= 4 else "NOT CONFIRMED"


class Rec:
    def __init__(self):
        self.cells = {a: [[0] * N_BINS for _ in POS_GROUPS] for a in ARMS}
        self.oe = {a: [[0] * CFG["top_cells"], [0.0] * CFG["top_cells"], [0.0] * CFG["top_cells"]] for a in ARMS}
        self.first_outside_top = {a: 0 for a in ARMS}
        self.traj = {a: 0 for a in ARMS}
        self.steps = {a: 0 for a in ARMS}
        self.gen_tokens = {a: 0 for a in ARMS}
        self.seconds = {a: 0.0 for a in ARMS}
        self.zero_px = {a: 0 for a in ARMS}
        self.errors = 0
        self.exact_stats = {"empty_residual": 0}


STATE = {"status": "starting", "t_start": now()}


def write_summary(R, extra, final=False):
    s = {"schema": "q38a-c2-summary-v1", "written": stamp(), "status": STATE["status"],
         "elapsed_h": round((now() - STATE["t_start"]) / 3600, 4), "config": CFG,
         "pins": {"repo": REPO_SHA, "target": TARGET, "draft": DRAFT, "files": FILES},
         "authors_config": {"temperature": TEMP, "top_k": TOP_K, "top_p": TOP_P, "gamma": GAMMA, "K": CFG["K"],
                            "dtype": "float16"},
         "pos_groups": POS_GROUPS}
    s.update(extra)
    if R is not None:
        res = {a: {"trajectories": R.traj[a],
                   "tokens_per_target_step": round(R.gen_tokens[a] / R.steps[a], 4) if R.steps[a] else None,
                   "seconds_per_trajectory": round(R.seconds[a] / R.traj[a], 4) if R.traj[a] else None,
                   "zero_px": R.zero_px[a]} for a in ARMS}
        res["errors"] = R.errors
        res["exact_stats"] = R.exact_stats
        if final:   # statistics only once, after the last trajectory (CONFIRM_PLAN: no interim looks)
            prim = {a: primary_stats(R.oe[a]) for a in ARMS}
            for a in ARMS:
                zs, mx = zstats(R.cells[a])
                res[a].update({"primary_first_token_top50": prim[a],
                               "first_token_outside_top50": R.first_outside_top[a],
                               "secondary_a5": {"cells": R.cells[a], "z": zs, "max_abs_z": mx}})
            res["primary_max_abs_z"] = {a: prim[a]["max_abs_z"] for a in ARMS}
            res["secondary_a5_max_abs_z"] = {a: res[a]["secondary_a5"]["max_abs_z"] for a in ARMS}
            res["outcome"] = outcome(prim)
            if min(R.traj.values()) < CFG["n_per_arm"]:
                res["outcome_note"] = (f"N short of the fixed {CFG['n_per_arm']} (stop: {extra.get('stop_reason')});"
                                       " report as a deviation")
        s["results"] = res
    atomic_write_json(os.path.join(CFG["out"], "summary.json"), s)
    return s


def smoke_models(torch):
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = dict(num_hidden_layers=2, hidden_size=32, intermediate_size=64, num_attention_heads=4,
               num_key_value_heads=4, vocab_size=32256, max_position_embeddings=2048)
    torch.manual_seed(1)
    dm = LlamaForCausalLM(LlamaConfig(**cfg)).eval()
    torch.manual_seed(2)
    tm = LlamaForCausalLM(LlamaConfig(**cfg)).eval()
    with torch.no_grad():
        dm.lm_head.weight.mul_(20)
        tm.lm_head.weight.mul_(20)
    return tm, dm


class LogitsF64:
    """C2b shipped64 arm: logits cast to float64; .device as the model's."""
    def __init__(self, m):
        self.m = m
        self.device = next(m.parameters()).device

    def __call__(self, *a, **kw):
        out = self.m(*a, **kw)
        return types.SimpleNamespace(logits=out.logits.double(), past_key_values=out.past_key_values)


class LogitsF32:
    """W7 M1 on GPU: cast logits to float32; .device as the model's."""
    def __init__(self, m):
        self.m = m
        self.device = next(m.parameters()).device

    def __call__(self, *a, **kw):
        out = self.m(*a, **kw)
        return types.SimpleNamespace(logits=out.logits.float(), past_key_values=out.past_key_values)


def dump_partial(tag="periodic"):
    """Raw files only (no statistics), written atomically into out/partial/ under the names ../colab_watch.sh pulls:
    trajectories.jsonl.gz, progress.json, c2.log, errors.log, ref_first_token.json, setup.json."""
    import gzip
    out = CFG["out"]
    pdir = os.path.join(out, "partial")
    os.makedirs(pdir, exist_ok=True)
    src = os.path.join(out, "trajectories.jsonl")
    if os.path.exists(src):
        tmp = os.path.join(pdir, "trajectories.jsonl.gz.tmp")
        with open(src, "rb") as fi, gzip.open(tmp, "wb", compresslevel=6) as fo:
            shutil.copyfileobj(fi, fo)
        os.replace(tmp, os.path.join(pdir, "trajectories.jsonl.gz"))
    for f in ("progress.json", f"{TAG}.log", "errors.log", "ref_first_token.json", "setup.json"):
        if os.path.exists(os.path.join(out, f)):
            shutil.copyfile(os.path.join(out, f), os.path.join(pdir, f + ".tmp"))
            os.replace(os.path.join(pdir, f + ".tmp"), os.path.join(pdir, f))
    log(f"partial dump ({tag}) -> {pdir}")


def run():
    os.makedirs(CFG["out"], exist_ok=True)
    os.makedirs(CFG["work"], exist_ok=True)
    guard()
    threading.Thread(target=watchdog, daemon=True).start()
    extra = {"stages": {}}
    STATE["extra"] = extra
    extra["gpu"] = "cpu-smoke" if SMOKE else assert_gpu()
    write_summary(None, extra)
    t = now()
    if not SMOKE:
        install_deps()
    extra["stages"]["install_s"] = round(now() - t)
    import numpy as np
    import torch
    import transformers
    extra["versions"] = {"python": sys.version.split()[0], "torch": torch.__version__,
                         "transformers": transformers.__version__}
    if not SMOKE and transformers.__version__ != "4.55.4":
        raise SystemExit(f"transformers {transformers.__version__} != 4.55.4")
    files = fetch_repo()
    ns = load_gbv(files, torch)
    proxy = ns["_proxy"]

    t = now()
    extra["selftest"] = "not run: no exact arm in C2c"
    ns_fix = load_gbv(files, torch, acc64=True)
    extra["stages"]["selftest_s"] = round(now() - t)
    write_summary(None, extra)

    t = now()
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tokn = hf_token()
    extra["hf_auth"] = "token-file" if tokn else "anonymous"
    tok = AutoTokenizer.from_pretrained(TARGET[0], revision=TARGET[1], token=tokn)
    tok_d = AutoTokenizer.from_pretrained(DRAFT[0], revision=DRAFT[1], token=tokn)
    if tok.get_vocab() != tok_d.get_vocab():
        raise SystemExit("draft and target tokenizers differ")
    if SMOKE:
        tm, dm = smoke_models(torch)
    else:
        tm = AutoModelForCausalLM.from_pretrained(TARGET[0], revision=TARGET[1], torch_dtype=torch.float16,
                                                  device_map="cuda", token=tokn).eval()
        dm = AutoModelForCausalLM.from_pretrained(DRAFT[0], revision=DRAFT[1], torch_dtype=torch.float16,
                                                  device_map="cuda", token=tokn).eval()
    del tokn
    V = tm.get_output_embeddings().weight.shape[0]
    if dm.get_output_embeddings().weight.shape[0] != V:
        raise SystemExit("output vocab differs")
    extra["stages"]["load_s"] = round(now() - t)
    extra["V"] = V
    if not SMOKE:
        extra["gpu_mem_after_load_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    tw, dw = LogitsF32(tm), LogitsF32(dm)
    tw64, dw64 = LogitsF64(tm), LogitsF64(dm)
    dev = tw.device
    prompts = []
    for line in files["data/humaneval.jsonl"].splitlines():
        if line.strip():
            d = json.loads(line)
            ids = tok.encode(d["prompt"].strip(), add_special_tokens=True)  # eval_humaneval.py L25-30
            prompts.append(torch.tensor(ids).unsqueeze(0))
    if SMOKE:
        prompts = prompts[:3]
        SUBSET[:] = [0, 1, 2]
    extra["n_prompts"] = len(prompts)

    # Reference first-token laws (primary statistic): one batch-1 fp16 forward over each prompt alone.
    TOPC = CFG["top_cells"]
    ref = []
    with torch.no_grad():
        for pi, pr in enumerate(prompts):
            lg = tm(pr.to(dev)).logits[0, -1, :V].double()
            p = torch.softmax(lg / TEMP, dim=-1).cpu().numpy()
            order = np.lexsort((np.arange(V), -p))[:TOPC]       # by p desc, ties by id
            ref.append({"prompt": pi, "top_ids": [int(i) for i in order], "top_p": [float(p[i]) for i in order],
                        "mass_top50": float(p[order].sum())})
    atomic_write_json(os.path.join(CFG["out"], "ref_first_token.json"), ref)
    atomic_write_json(os.path.join(CFG["out"], "setup.json"),
                      {"config": CFG, "pins": {"repo": REPO_SHA, "files": FILES, "target": TARGET, "draft": DRAFT},
                       "versions": extra["versions"], "selftest": extra["selftest"], "V": V,
                       "prompt_ids": [pr[0].tolist() for pr in prompts]})
    rank_of = [{tid: r for r, tid in enumerate(rf["top_ids"])} for rf in ref]
    log(f"reference first-token laws stored for {len(ref)} prompts")

    rng_order = np.random.default_rng(CFG["seed"] + 1)
    R = Rec()
    STATE["R"] = R
    STATE["status"] = "running"
    tf_path = os.path.join(CFG["out"], "trajectories.jsonl")
    tf = open(tf_path, "a")

    def traj_seed(arm, pi, sweep):
        return (CFG["seed"] * 1000003 + zlib.crc32(f"{arm}|{pi}|{sweep}".encode())) & 0x7FFFFFFF

    def gen(arm, prompt, max_tokens, sink):
        P0 = prompt.shape[1]
        if True:
            nsa = ns_fix if arm == "full64" else ns
            del nsa["_TR"][:]
            e = nsa["Engine"]()
            e.draft_model, e.target_model, e.vocab_size = (dw64, tw64, V) if arm == "full64" else (dw, tw, V)
            STATE["last_trace"] = nsa["_TR"]
            e.args = types.SimpleNamespace(temp=TEMP, top_k=TOP_K, top_p=TOP_P, gamma=GAMMA, max_tokens=max_tokens)
            proxy = nsa["_proxy"]
            proxy.sink = sink
            try:
                out, m = e.speculative_decoding(prompt, CFG["K"])
            finally:
                proxy.sink = None
            steps = m["target_steps"]
        if out.shape[1] != P0 + max_tokens:
            raise RuntimeError(f"unexpected output length {out.shape[1]} vs {P0 + max_tokens}")
        return out[0, P0:].tolist(), steps

    @torch.no_grad()
    def pit_law(prompt, toks):
        full = torch.cat((prompt[0], torch.tensor(toks, dtype=prompt.dtype))).unsqueeze(0).to(dev)
        P0 = prompt.shape[1]
        lg = tm(full).logits[0, P0 - 1:P0 - 1 + len(toks), :V].double()
        return torch.softmax(lg / TEMP, dim=-1).cpu().numpy()

    def sync():
        if not SMOKE:
            torch.cuda.synchronize()

    idx = np.arange(V)

    def one(arm, pi, sweep):
        prompt = prompts[pi]
        sd = traj_seed(arm, pi, sweep)
        torch.manual_seed(sd)                  # CPU + all CUDA generators
        prng = np.random.default_rng(sd)       # PIT randomisation
        sink = []
        sync()
        t0 = now()
        with torch.no_grad():
            toks, steps = gen(arm, prompt, CFG["pit_tokens"], sink)
        sync()
        dt = now() - t0
        P = pit_law(prompt, toks)
        rec = {"arm": arm, "prompt": pi, "sweep": sweep, "seed": sd, "tok": toks, "F": [], "px": [], "U": [],
               "vu": [round(v, 9) for v in sink], "steps": steps, "sec": round(dt, 4),
               "trace": [list(ev) for ev in STATE["last_trace"]]}
        Us, Fs, pxs = [], [], []
        for t_, x in enumerate(toks):
            p = P[t_]
            px = float(p[x])
            F = float(p[p > px].sum()) + float(p[(p == px) & (idx < x)].sum()) if px > 0 else 1.0
            U = float(prng.random())
            Us.append(U); Fs.append(F); pxs.append(px)
            rec["F"].append(round(F, 12)); rec["px"].append(round(px, 12)); rec["U"].append(round(U, 12))
        # all accumulation after the record is complete, so a failure above leaves no partial counts
        for t_ in range(len(toks)):
            if pxs[t_] == 0.0:
                R.zero_px[arm] += 1
            u = min(Fs[t_] + Us[t_] * pxs[t_], 1 - 1e-12)
            R.cells[arm][pos_group(t_ + 1)][min(int(u * N_BINS), N_BINS - 1)] += 1
        o, e, v = R.oe[arm]
        tp_ = ref[pi]["top_p"]
        for r in range(TOPC):
            e[r] += tp_[r]
            v[r] += tp_[r] * (1 - tp_[r])
        r1 = rank_of[pi].get(toks[0])
        if r1 is None:
            R.first_outside_top[arm] += 1
        else:
            o[r1] += 1
        R.traj[arm] += 1
        R.steps[arm] += steps
        R.gen_tokens[arm] += len(toks)
        R.seconds[arm] += dt
        tf.write(json.dumps(rec) + "\n")
        tf.flush()
        os.fsync(tf.fileno())

    def progress():
        atomic_write_json(os.path.join(CFG["out"], "progress.json"),
                          {"written": stamp(), "elapsed_h": round((now() - STATE["t_start"]) / 3600, 4),
                           "trajectories": R.traj, "errors": R.errors})

    N = CFG["n_per_arm"]
    t_work = now()
    last_prog = last_part = now()
    sweep, consec_err, stop = 0, 0, None
    while stop is None:
        for pi in SUBSET:
            if min(R.traj.values()) >= N:
                stop = "fixed_N_reached"
                break
            if now() - t_work > CFG["work_hours"] * 3600:
                stop = "time_box"
                break
            for arm in [ARMS[j] for j in rng_order.permutation(len(ARMS))]:
                if R.traj[arm] >= N:
                    continue
                try:
                    one(arm, pi, sweep)
                    consec_err = 0
                except Exception:
                    R.errors += 1
                    consec_err += 1
                    with open(os.path.join(CFG["out"], "errors.log"), "a") as ef:
                        ef.write(f"{stamp()} arm {arm} prompt {pi} sweep {sweep}\n{traceback.format_exc()}\n")
                    if not SMOKE:
                        torch.cuda.empty_cache()
                    if consec_err >= 5:
                        raise
            if now() - last_prog > CFG["progress_sec"]:
                progress()
                last_prog = now()
                log(f"sweep {sweep} prompt {pi} traj {R.traj} errors {R.errors} "
                    f"elapsed {(now() - STATE['t_start']) / 3600:.2f} h")
            if now() - last_part > CFG["partial_min"] * 60:
                progress()
                dump_partial()
                last_part = now()
        sweep += 1
    tf.close()
    extra["stop_reason"] = stop
    extra["sweeps_started"] = sweep
    extra["stages"]["work_s"] = round(now() - t_work)
    if not SMOKE:
        extra["gpu_mem_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    log(f"generation stopped: {stop}; trajectories {R.traj}; errors {R.errors}")
    STATE["status"] = "finished"
    s = write_summary(R, extra, final=True)
    r = s["results"]
    log(f"FINAL primary max|z| {r['primary_max_abs_z']}  secondary A5 max|z| {r['secondary_a5_max_abs_z']}  "
        f"outcome: {r['outcome']}")
    return R, extra


def watchdog():
    cap = CFG["total_hours"] * 3600
    while True:
        time.sleep(30)
        if now() - STATE["t_start"] > cap:
            log(f"WATCHDOG: total cap {CFG['total_hours']} h reached; releasing")
            STATE["status"] = "watchdog_release"
            try:
                write_summary(STATE.get("R"), STATE.get("extra", {}))
                dump_partial("watchdog")
            except Exception:
                pass
            release_runtime("total wall-clock cap reached")
            os._exit(3)


def finalize():
    out = CFG["out"]
    tar = os.path.join(out, f"{TAG}_results.tar.gz")
    files = [f for f in ("summary.json", "trajectories.jsonl", f"{TAG}.log", "errors.log", "progress.json",
                         "ref_first_token.json", "setup.json") if os.path.exists(os.path.join(out, f))]
    subprocess.run(["tar", "-czf", tar, "-C", out] + files, check=True)
    digest = sha256_file(tar)
    with open(tar + ".sha256", "w") as f:
        f.write(f"{digest}  {TAG}_results.tar.gz\n")
    log(f"results tarball {tar} sha256 {digest}")
    dump_partial("final")
    pdir = os.path.join(out, "partial")
    for f in (f"{TAG}_results.tar.gz", f"{TAG}_results.tar.gz.sha256", "summary.json"):
        shutil.copyfile(os.path.join(out, f), os.path.join(pdir, f + ".tmp"))
        os.replace(os.path.join(pdir, f + ".tmp"), os.path.join(pdir, f))
    log(f"copied results tarball, .sha256 and summary.json to {pdir}")
    hub = os.path.expanduser("~/.cache/huggingface/hub")
    if not SMOKE and os.path.isdir(hub):
        shutil.rmtree(hub, ignore_errors=True)
        log("deleted HF model cache")
    open(os.path.join(out, "FINISHED"), "w").write(stamp() + "\n")


def wait_for_download(minutes=None):
    """Full CFG wait_min (45 min) on a real run, not shortenable; 3 min if setup failed before any trajectory."""
    out = CFG["out"]
    until = now() + (CFG["wait_min"] if minutes is None else min(minutes, CFG["wait_min"])) * 60
    hhmm = datetime.datetime.fromtimestamp(until, datetime.timezone.utc).strftime("%H:%M")
    log(f"WAITING FOR DOWNLOAD until {hhmm} (UTC): pull {out}/partial/{TAG}_results.tar.gz (+ .sha256, summary.json), "
        f"verify, then `colab stop -s {SESSION}`")
    while now() < until:
        time.sleep(20 if not SMOKE else 1)
        print(f"[{TAG}] waiting for download, {int((until - now()) / 60)} min left", flush=True)


def analyse(traj_path, ref_path):
    """Offline: recompute the primary and secondary statistics from trajectories.jsonl(.gz) + ref_first_token.json."""
    import gzip
    ref = json.load(open(ref_path))
    rank_of = [{tid: r for r, tid in enumerate(rf["top_ids"])} for rf in ref]
    TOPC = len(ref[0]["top_ids"])
    oe = {a: [[0] * TOPC, [0.0] * TOPC, [0.0] * TOPC] for a in ARMS}
    cells = {a: [[0] * N_BINS for _ in POS_GROUPS] for a in ARMS}
    n = {a: 0 for a in ARMS}
    op = gzip.open if traj_path.endswith(".gz") else open
    bad = 0
    with op(traj_path, "rt") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                bad += 1            # a partial copy may end in a torn line
                continue
            a, pi = r["arm"], r["prompt"]
            n[a] += 1
            for t_, (F, px, U) in enumerate(zip(r["F"], r["px"], r["U"])):
                u = min(F + U * px, 1 - 1e-12)
                cells[a][pos_group(t_ + 1)][min(int(u * N_BINS), N_BINS - 1)] += 1
            o, e, v = oe[a]
            for k, pk in enumerate(ref[pi]["top_p"]):
                e[k] += pk
                v[k] += pk * (1 - pk)
            k1 = rank_of[pi].get(r["tok"][0])
            if k1 is not None:
                o[k1] += 1
    prim = {a: primary_stats(oe[a]) for a in ARMS}
    res = {"trajectories": n, "torn_lines": bad,
           "primary_max_abs_z": {a: prim[a]["max_abs_z"] for a in ARMS},
           "primary_argmax_rank": {a: prim[a]["argmax_rank"] for a in ARMS},
           "secondary_a5_max_abs_z": {a: zstats(cells[a])[1] for a in ARMS},
           "outcome": outcome(prim)}
    print(json.dumps(res, indent=1))
    return res


def main():
    if "--analyse" in sys.argv:
        i = sys.argv.index("--analyse")
        return analyse(sys.argv[i + 1], sys.argv[i + 2])
    if "--mark-done" in sys.argv and "ipykernel" not in sys.modules:
        import argparse
        ap = argparse.ArgumentParser(allow_abbrev=False)
        ap.add_argument("--mark-done", action="store_true")
        ap.add_argument("--results", required=True)
        ap.add_argument("--note", default="")
        a = ap.parse_args()
        return mark_done_local(a.results, a.note)
    os.makedirs(CFG["out"], exist_ok=True)
    try:
        run()
        finalize()
    except KeyboardInterrupt:
        log("KeyboardInterrupt: not releasing (operator is in control)")
        raise
    except SystemExit as e:
        log(f"SystemExit: {e}")
        STATE["status"] = f"exit: {e}"
        try:
            write_summary(STATE.get("R"), STATE.get("extra", {}))
        except Exception:
            pass
        if not str(e).startswith("Already completed"):
            wait_for_download(minutes=3)
            release_runtime("setup check failed")
        raise
    except BaseException:
        log("FATAL\n" + traceback.format_exc())
        STATE["status"] = "fatal"
        try:
            write_summary(STATE.get("R"), STATE.get("extra", {}))
            finalize()
        except Exception:
            log("finalize after fatal failed:\n" + traceback.format_exc())
        R = STATE.get("R")
        wait_for_download(None if R is not None and sum(R.traj.values()) > 0 else 3)
        release_runtime("fatal error (results kept in the tarball until release)")
        raise
    wait_for_download()
    release_runtime("run complete")


if __name__ == "__main__":
    main()
