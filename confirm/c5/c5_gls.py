#!/usr/bin/env python3
"""q38a C5 / row 24 (../../CONFIRM_PLAN.md job C5; "Common rules" binding): jsrowan GLS / InvariantMultiDraft on the
paper's pair (Qwen2.5-7B-Instruct target, Qwen2.5-0.5B-Instruct draft), Colab L4. AI-prepared 2026-11-24, before any
run of this job. Not launched.

Engine, pins, prompts and settings are those of ../../w9/w91_multidraft.py (copied, not imported): jsrowan/
MultiDraftSpeculativeDecoding@a9d0429 generator.py, strategy.py, utils.py, test.py (create_prompt via ast), all
sha256-checked; config qwen2_std.json `invariant_4_8` (max_draft_len 4, max_num_drafts 8, temperature [1.0]*9,
top_k 50), bf16, GSM8K train prompts 0..199, 16 new tokens per trajectory, transformers 4.55.0 / accelerate 1.9.0.

Arms (interleaved in a random order per (sweep, prompt)):
  shipped  InvariantMultiDraftStrategy as released (strategy.py L636: fresh target sample when every draft is
           rejected; the coupled line is commented out at L634-635).
  fix      the same file with L636 replaced by the W6/W9.1 repair: emit the coupled target sample
           target_ids[alive_group_id] when drafts were rejected; a fresh sample only after all were accepted.
  ar       the authors' BasicGenerator (temperature 1.0, top_k 50).

Instrumentation (authors' files unchanged): forward hooks on the two models record their logits only while a wrapped
strategy method runs; generate_draft / verify_draft are wrapped per instance (call the original, return its value
unchanged) and record their arguments. After each verify call the wrapper reconstructs, from the recorded tensors and
the authors' own utils.gumbel_sample, the alive set A at the stopping depth d, the drafts D_A, the coupled target
sample T and the processed laws p (target, row alive_group_id, depth d) and q_k (draft row k, step d).

EVENT: a verify call that returns accept_count = d + 1 with d < max_draft_len, i.e. every alive draft was rejected
at depth d (T not in D_A).

PRIMARY (prespecified): deterministic O-E of the emitted correction token at events, against the exact conditional
law the correct (coupled) rule implies, pi(i) = P(T = i, T not in D_A) / P(T not in D_A), given p, the q_k of the m
alive drafts and the event, integrating over the depth-d noise (the alive set and prefix depend only on earlier noise
rows, which are independent). Gumbel coupling as coded: D_k = argmax(log q_k + G_k), T = argmax(log p + max_k G_k),
G_k i.i.d. Gumbel vectors. With E = exp(-G) ~ Exp(1) (exponential race), r_v = p_v / p_i, s_kv = q_kv / q_ki,
R = (1 - p_i) / p_i, B_k(u) = sum_{v != i} max(r_v, u s_kv):
   P(T = i, all D_k != i) = sum_{k0} int_0^inf e^{-m a} f_k0(a) prod_{k != k0} g_k(a) da,
   f_k(a) = e^{-aR} - e^{-a B_k(1)},   g_k(a) = e^{-aR} - a e^{a} int_1^inf e^{-a(u + B_k(u))} du
(f = g = e^{-aR} when q_ki = 0). B_k is piecewise linear, so the inner integral is a closed-form sum over segments;
the outer integral is composite Gauss-Legendre on log-spaced panels (s = m a / p_i). Self-tested in every run
against direct Monte Carlo of the coupling and the K = 1 worked example of w6/T10 (pi = (0, 1)).
Cells r = 1..50 = the r-th most probable token of p at that event (ties by token id); O_r = #events emitting it,
E_r = sum pi(rank r), Var_r = sum pi(1 - pi); z_r = (O - E) / sqrt(Var); statistic max_r |z_r|. Cells with E_r < 5
(from the laws only, never from O) are pooled into one cell (per-event probability = sum of pi over the pooled
ranks), because a tail cell with E ~ 0.2 reaches |z| = 4 on two hits (prespecified here, before any data).
CONTROLS: fix arm, same statistic (exact rule at the same batch shape); ar arm, same deterministic O-E of the emitted
token against its own generating law (processed top-50 logits captured from the BasicGenerator forward) at ONE
position per trajectory, preselected by a seeded RNG before generation (count-matched to the events, conservative).
LABELS: VOID if ar > 3 or fix > 3 (rerun once, fresh seeds, same N; the rerun is final); else CONFIRMED if
shipped >= 4, NOT CONFIRMED otherwise.
SECONDARY (reported, not gated): A5 max|z| of w91 (first 16 tokens, randomised PIT vs one full target forward);
count of events whose emitted token is in D_A (impossible under the coupled rule; expected sum p(D_A) under a
fresh sample); shipped's reconstructed coupled T vs pi (an internal null check); ar O-E over all positions.

N: fixed C5G_N trajectories per arm (default 6,000 per CONFIRM_PLAN C5). The work box C5G_HOURS is a safety stop
only. No interim statistics: progress lines and periodic files carry counts and elapsed time only; z is computed
once, after the last trajectory (or offline: `--analyse trajectories.jsonl[.gz]`).
Stored per trajectory (JSONL): arm, prompt, sweep, torch seed (all uniforms of the authors' code come from the global
torch RNG, reseeded per trajectory), tokens, PIT (F, px, U), and every event's p / q_k top-50 logits, D_A, T, emitted.

Run: see README.md. Env C5G_*. CPU smoke: C5_SMOKE=1 /usr/local/bin/python3 c5_gls.py . Local: --mark-done.
"""
# BEGIN RUN_STATUS
RUN_STATUS_JSON = r'''{"done": true, "date": "2026-11-24", "results": "confirm/c5/results/c5g_results.tar.gz (sha256 4fc5beb90e9a847b\u2026)", "note": "CONFIRMED: shipped max|z| 7.49, fix 2.15, AR 1.82; N 3000/arm; runtime stopped 04:46Z"}'''
# END RUN_STATUS

import ast
import datetime
import gzip
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time
import traceback
import zlib

ENV = os.environ
ENV.setdefault("TOKENIZERS_PARALLELISM", "false")
SMOKE = ENV.get("C5_SMOKE", "0") == "1"
CFG = {
    "n_per_arm": int(ENV.get("C5G_N", "6" if SMOKE else "3000")),
    "work_hours": float(ENV.get("C5G_HOURS", "0.04" if SMOKE else "3.6")),      # safety stop only
    "total_hours": float(ENV.get("C5G_TOTAL_HOURS", "0.5" if SMOKE else "4.85")),
    "out": ENV.get("C5G_OUT", "/tmp/q38a_c5g_smoke" if SMOKE else "<runtime>/q38a_c5g"),
    "work": ENV.get("C5G_WORK", "/tmp/q38a_c5g_smoke_work" if SMOKE else "<runtime>/q38a_c5g_work"),
    "wait_min": float(ENV.get("C5G_WAIT_MIN", "0.05" if SMOKE else "45")),
    "partial_min": float(ENV.get("C5G_PARTIAL_MIN", "0.02" if SMOKE else "15")),
    "seed": int(ENV.get("C5G_SEED", "20261124")),
    "selftest_mc": int(ENV.get("C5G_SELFTEST_MC", "200000")),
    "progress_sec": 180.0,
    "n_prompts": 200,
    "pit_tokens": 16,
    "top_cells": 50,
    "min_cell_E": 5.0,     # cells with expected count < 5 (from the laws only) are pooled into one cell
    "gpu": "L4",
    "smoke": SMOKE,
}
if not SMOKE and CFG["wait_min"] < 45:
    raise SystemExit("C5G_WAIT_MIN < 45 is not allowed on a real run")
REPO_RAW = "https://raw.githubusercontent.com/jsrowan/MultiDraftSpeculativeDecoding/"
REPO_SHA = "a9d042912b42e5b2b0ea48d650f1b2e8f05af68a"
FILES = {
    "SpeculativeDecoding/strategy.py": "56270b8b339fef1205fae278a6cb7fbc0375c6ceaa894f1acb889224d2128c52",
    "SpeculativeDecoding/generator.py": "a6839a5a7c3de7498b2cd258b4ae60ce291591abc2f46d743650aedbb4aef507",
    "SpeculativeDecoding/utils.py": "5fa221ee2a04b9f0e29e3c192aab18c372001e81d7a821611c4c716a315e6dea",
    "SpeculativeDecoding/test.py": "ecab989a0a83c599a97d6a75b3f6782db918fa6d4868757ca5bd370adf7fd2e5",
}
L636 = "        last_token = gumbel_sample(logits[alive_group_id, depth]).unsqueeze(0)\n"
L636_FIX = ("        last_token = (target_ids[alive_group_id] if depth < self.max_draft_len "
            "else gumbel_sample(logits[alive_group_id, depth])).unsqueeze(0)\n")
TARGET = ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28")
DRAFT = ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775")
DATASET = ("openai/gsm8k", "main", "740312add88f781978c0658806c59bc2815b9866")
K, LD, TOPK = 8, 4, 50
TEMPS = [1.0] * (K + 1)
POS_GROUPS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16)]
N_BINS = 10
ARMS = ("shipped", "fix", "ar")
TAG = "c5g"
SESSION = "q38a-c5g"
HF_TOKEN_FILE = "<runtime>/hf_token_upload"   # uploaded by the operator; read in place, never printed or moved
HERE = pathlib.Path(__file__).resolve().parent if "__file__" in globals() else pathlib.Path.cwd()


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
           "To re-run on purpose, set done=false in confirm/c5/RUN_STATUS_c5_gls.json and in this script's "
           "RUN_STATUS block.")
    print(msg, flush=True)
    if SMOKE and ENV.get("RUN_ONCE_SMOKE") == "1":
        print("run-once guard: DONE, but RUN_ONCE_SMOKE=1 in a CPU smoke: continuing", flush=True)
        return
    release_runtime("run already complete")
    raise SystemExit(msg)


def mark_done_local(results, note):
    me = pathlib.Path(__file__).resolve()
    status = {"done": True, "date": datetime.date.today().isoformat(), "results": results, "note": note}
    src = me.read_text()
    a, b = src.index("# BEGIN RUN_STATUS\n"), src.index("# END RUN_STATUS\n")
    me.write_text(src[:a] + "# BEGIN RUN_STATUS\nRUN_STATUS_JSON = r'''" + json.dumps(status) + "'''\n" + src[b:])
    (me.parent / "RUN_STATUS_c5_gls.json").write_text(json.dumps(status, indent=1) + "\n")
    print("marked DONE:", me, me.parent / "RUN_STATUS_c5_gls.json")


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
    """Token text from the operator's upload, read in place (not moved, not printed). Models are public: None ok."""
    try:
        with open(HF_TOKEN_FILE) as f:
            t = f.read().strip()
        return t or None
    except Exception:
        return None


def install_deps():
    if "transformers" in sys.modules:
        import transformers
        if transformers.__version__ != "4.55.0":
            raise SystemExit("transformers already imported at " + transformers.__version__ +
                             f"; run `colab restart-kernel -s {SESSION}` and exec again")
    # requirements.txt @a9d0429: accelerate==1.9.0, transformers==4.55.0, datasets (torch: Colab's)
    sh([sys.executable, "-m", "pip", "install", "-q", "transformers==4.55.0", "accelerate==1.9.0", "datasets",
        "hf_transfer"])


def fetch_repo():
    src = os.path.join(CFG["work"], "md_src")
    os.makedirs(src, exist_ok=True)
    for rel, want in FILES.items():
        dest = os.path.join(src, os.path.basename(rel))
        if not os.path.exists(dest):
            subprocess.run(["curl", "-fsSL", "--max-time", "60", "-o", dest, REPO_RAW + REPO_SHA + "/" + rel],
                           check=True)
        got = sha256_file(dest)
        if got != want:
            raise SystemExit(f"sha256 mismatch {rel}: {got}")
    log(f"sha256 OK: {len(FILES)} files @ {REPO_SHA[:8]}")
    lines = open(os.path.join(src, "strategy.py")).readlines()
    if lines[635] != L636:
        raise SystemExit(f"strategy.py L636 is not the expected line: {lines[635]!r}")
    lines[635] = L636_FIX
    open(os.path.join(src, "strategy_fix.py"), "w").writelines(lines)
    return src


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def extract_create_prompt(src):
    text = open(os.path.join(src, "test.py")).read()
    tree = ast.parse(text)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "create_prompt")
    ns = {}
    exec(compile(ast.get_source_segment(text, fn), "test.py:create_prompt", "exec"), ns)
    return ns["create_prompt"]


# ------------------------------------------------------------------------------------------------------------
# exact conditional law of the coupled target sample given "every alive draft rejected"
# ------------------------------------------------------------------------------------------------------------
def _gl_nodes(np, panels=48, per=12, lo=1e-12, hi=80.0):
    x, w = np.polynomial.legendre.leggauss(per)
    edges = np.concatenate([[0.0], np.geomspace(lo, hi, panels)])
    s, ws = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        s.append(0.5 * (b - a) * x + 0.5 * (b + a))
        ws.append(0.5 * (b - a) * w)
    return np.concatenate(s), np.concatenate(ws)


_NODES = {}


def cond_law(np, p, qs, panels=48):
    """p: float64 [S] target law; qs: list of (q [S] float64, count c_k); m = sum c_k alive drafts.
    Returns (P [S] with P_i = P(T = i, T not in D_A), sum P = P(all rejected))."""
    key = panels
    if key not in _NODES:
        _NODES[key] = _gl_nodes(np, panels=panels)
    s_nodes, s_w = _NODES[key]
    S = p.shape[0]
    m = sum(c for _, c in qs)
    P = np.zeros(S)
    for i in range(S):
        pi_ = p[i]
        if pi_ <= 0:
            continue
        R = (1.0 - pi_) / pi_
        a = s_nodes * pi_ / m                      # a = s p_i / m
        r = p / pi_
        r[i] = 0.0
        Ft, Gt = [], []                            # F~ = f e^{aR}, G~ = g e^{aR}, both in [0, 1]
        for q, c in qs:
            if q[i] <= 0:
                Ft.append(np.ones_like(a)); Gt.append(np.ones_like(a)); continue
            sv = q / q[i]
            sv[i] = 0.0
            mask = np.ones(S, bool); mask[i] = False
            rv, sv = r[mask], sv[mask]
            keep = (rv > 0) | (sv > 0)
            rv, sv = rv[keep], sv[keep]
            const = rv[sv <= 0].sum()
            rr, ss = rv[sv > 0], sv[sv > 0]
            t = rr / ss                             # breakpoints in u
            o = np.argsort(t)
            t, rr, ss = t[o], rr[o], ss[o]
            # on u in [t_j, t_{j+1}): B = C_j + D_j u, C_j = const + sum_{l>=j} rr_l... (tokens not yet switched)
            C = const + np.concatenate([np.cumsum(rr[::-1])[::-1], [0.0]])   # C_j for j = 0..n (before t_j)
            D = np.concatenate([[0.0], np.cumsum(ss)])                        # D_j
            bounds = np.concatenate([[1.0], np.clip(t, 1.0, None), [np.inf]])
            # segment j spans [max(1, t_{j-1}), max(1, t_j)) with coefficients (C_j, D_j); j = 0..n
            u0, u1 = bounds[:-1], bounds[1:]
            B1 = C[np.searchsorted(t, 1.0, side="right")] + D[np.searchsorted(t, 1.0, side="right")] * 1.0
            # F~ = 1 - exp(-a (B(1) - R))
            Ft.append(-np.expm1(-a * (B1 - R)))
            # a e^{a} e^{aR} int_1^inf e^{-a(u + B(u))} du
            #   = sum_j e^{a(1 + R - C_j)} (e^{-a(1+D_j)u0} - e^{-a(1+D_j)u1}) / (1 + D_j)
            Aa = a[:, None]
            k1 = 1.0 + D[None, :]
            seg = u1 > u0
            e0 = np.exp(Aa * (1.0 + R - C[None, :]) - Aa * k1 * u0[None, :])
            with np.errstate(over="ignore", invalid="ignore"):
                e1 = np.where(np.isinf(u1)[None, :], 0.0,
                              np.exp(Aa * (1.0 + R - C[None, :]) - Aa * k1 * np.where(np.isinf(u1), 0, u1)[None, :]))
            h = ((e0 - e1) / k1) * seg[None, :]
            Gt.append(np.clip(1.0 - h.sum(1), 0.0, 1.0))
        Phi = np.zeros_like(a)
        logG = [np.log(np.clip(g, 1e-300, None)) for g in Gt]
        cs = [c for _, c in qs]
        tot = sum(c * lg for c, lg in zip(cs, logG))
        for (F, G, lg, c) in zip(Ft, Gt, logG, cs):
            Phi += c * F * np.exp(tot - lg)        # minimizer in this row group; others contribute g each
        P[i] = (pi_ / m) * np.sum(s_w * np.exp(-s_nodes) * Phi)
    return P


def mc_cond_law(np, torch, p, qs, n, seed):
    """Direct Monte Carlo of the coded coupling (float64), for the self-test."""
    g = torch.Generator().manual_seed(seed)
    S = p.shape[0]
    qrows = [q for q, c in qs for _ in range(c)]
    m = len(qrows)
    lp = torch.log(torch.tensor(p)).clamp(min=-1e300)
    lq = torch.stack([torch.log(torch.tensor(q)) for q in qrows])
    cnt = np.zeros(S)
    left = n
    while left > 0:
        b = min(left, 50000)
        u = torch.rand(b, m, S, generator=g, dtype=torch.float64).clamp(1e-300, 1 - 1e-16)
        G = -torch.log(-torch.log(u))
        D = (lq[None] + G).argmax(-1)                          # [b, m]
        T = (lp[None] + G.max(1).values).argmax(-1)            # [b]
        rej = (D != T[:, None]).all(1)
        cnt += np.bincount(T[rej].numpy(), minlength=S)
        left -= b
    return cnt, n


def selftest(np, torch):
    out = {}
    # K = 1 worked example (w6/T10 NOTES): p = (.5, .5), q = (.9, .1): output law on rejection is (0, 1)
    P = cond_law(np, np.array([0.5, 0.5]), [(np.array([0.9, 0.1]), 1)])
    out["worked_example"] = {"P": P.tolist(), "pi": (P / P.sum()).tolist(), "P_reject": float(P.sum())}
    ok = abs(P[0]) < 1e-9 and abs(P[1] - 0.4) < 1e-7
    rng = np.random.default_rng(CFG["seed"] + 3)
    cases = []
    for ci, (S, rows, zero) in enumerate([(6, [(1, 3)], False), (7, [(1, 1), (1, 2)], True), (5, [(1, 8)], True),
                                          (8, [(1, 1), (1, 1), (1, 2)], False)]):
        p = rng.dirichlet(np.ones(S))
        qs = []
        for _, c in rows:
            q = rng.dirichlet(np.ones(S) * 0.7)
            if zero:
                q[rng.integers(S)] = 0.0
                q /= q.sum()
            qs.append((q, c))
        if zero:
            p[rng.integers(S)] = 0.0
            p /= p.sum()
        P = cond_law(np, p, qs)
        P2 = cond_law(np, p, qs, panels=96)
        cnt, n = mc_cond_law(np, torch, p, qs, CFG["selftest_mc"], CFG["seed"] + 10 + ci)
        z = (cnt - n * P) / np.sqrt(np.maximum(n * P * (1 - P), 1e-12))
        zmax = float(np.abs(z[P > 1e-9]).max()) if (P > 1e-9).any() else 0.0
        bad_zero = int(cnt[P <= 1e-12].sum())
        quad = float(np.abs(P - P2).max())
        cases.append({"S": S, "rows": rows, "zero": zero, "P_reject": float(P.sum()), "mc_reject": float(cnt.sum() / n),
                      "max_abs_z": round(zmax, 3), "quad_diff": quad, "mc_hits_on_zero_cells": bad_zero})
        ok = ok and zmax < 4.5 and quad < 1e-9 and bad_zero == 0
    out["cases"] = cases
    out["ok"] = bool(ok)
    return out


# ------------------------------------------------------------------------------------------------------------
# instrumentation (read-only)
# ------------------------------------------------------------------------------------------------------------
class Tap:
    def __init__(self, torch, utils, vocab):
        self.torch, self.utils, self.vocab = torch, utils, vocab
        self.mode = None
        self.draft_logits = []     # per draft step: [K, V] raw logits (clone of the last position)
        self.verify_logits = None  # [K, LD+1, V] raw logits slice
        self.ar_steps = []         # per AR step: raw logits [V] of the last position
        self.events = []
        self.checks = {"verify_calls": 0, "events": 0, "T_in_DA": 0, "fix_emit_ne_T": 0, "p_rows_maxdiff": 0.0,
                       "q_rows_distinct_max": 0, "alive_empty": 0, "logits_dtype": None}

    def target_hook(self, module, args, output):
        if self.mode == "verify":
            self.verify_logits = output.logits[:, -(LD + 1):, :self.vocab].detach().clone()
        elif self.mode == "ar":
            self.ar_steps.append(output.logits[0, -1, :].detach().clone())   # BasicGenerator does not slice
        if self.checks["logits_dtype"] is None and self.mode in ("verify", "ar"):
            self.checks["logits_dtype"] = str(output.logits.dtype)

    def draft_hook(self, module, args, output):
        if self.mode == "draft":
            self.draft_logits.append(output.logits[:, -1, :self.vocab].detach().clone())

    def wrap(self, strategy, arm):
        tap = self
        orig_gd, orig_vd = strategy.generate_draft, strategy.verify_draft

        def generate_draft(*a, **kw):
            tap.mode, tap.draft_logits = "draft", []
            tap.draft_proc = kw.get("logits_processor")
            try:
                return orig_gd(*a, **kw)
            finally:
                tap.mode = None

        def verify_draft(*a, **kw):
            tap.mode, tap.verify_logits = "verify", None
            try:
                out = orig_vd(*a, **kw)
            finally:
                tap.mode = None
            tap.on_verify(arm, kw, out)
            return out

        strategy.generate_draft = generate_draft
        strategy.verify_draft = verify_draft

    def on_verify(self, arm, kw, out):
        torch = self.torch
        self.checks["verify_calls"] += 1
        d = int(out.accept_count) - 1
        if d >= LD:
            return
        self.checks["events"] += 1
        input_ids = kw["input_ids"]
        position = int(kw["position"])
        randomness = kw["randomness"]
        tproc = kw["logits_processor"]
        draft_ids = input_ids[:, -LD:]                       # [K, LD]
        seq = out.sequences[0]
        emitted = int(seq[-1])
        accepted = seq[-(d + 1):-1]                          # d accepted tokens
        alive = (draft_ids[:, :d] == accepted[None, :].to(draft_ids.device)).all(1) if d > 0 else \
            torch.ones(draft_ids.shape[0], dtype=torch.bool, device=draft_ids.device)
        idx = torch.nonzero(alive).flatten().tolist()
        if not idx:
            self.checks["alive_empty"] += 1
            return
        gid = idx[0]
        P = tproc(self.verify_logits)                       # [K, LD+1, V] processed, as verify_draft does
        prow = P[gid, d]
        for k in idx[1:]:
            fin = torch.isfinite(prow)
            if not torch.equal(fin, torch.isfinite(P[k, d])):
                self.checks["p_rows_maxdiff"] = float("inf")
            else:
                self.checks["p_rows_maxdiff"] = max(self.checks["p_rows_maxdiff"],
                                                    float((P[k, d][fin].float() - prow[fin].float()).abs().max()))
        rn = randomness[position + d]                        # [K, V], as rn[depth] in verify_draft
        noise = rn[alive].max(dim=0).values
        T = int(self.utils.gumbel_sample(P[:, d], noise)[gid])
        DA = draft_ids[alive, d].tolist()
        if T in DA:
            self.checks["T_in_DA"] += 1
        if arm == "fix" and emitted != T:
            self.checks["fix_emit_ne_T"] += 1
        # draft laws at step d for the alive rows, processed as generate_draft does
        dl = self.draft_logits[d][:, None, :]               # [K, 1, V]
        Q = self.draft_proc(dl)[:, 0]                        # [K, V]
        rows = []
        for k in idx:
            fin = torch.isfinite(Q[k])
            ids = torch.nonzero(fin).flatten()
            vals = Q[k][ids].float()
            key = (tuple(ids.tolist()), tuple(vals.tolist()))
            for r in rows:
                if r["key"] == key:
                    r["count"] += 1
                    break
            else:
                rows.append({"key": key, "count": 1})
        self.checks["q_rows_distinct_max"] = max(self.checks["q_rows_distinct_max"], len(rows))
        fin = torch.isfinite(prow)
        pids = torch.nonzero(fin).flatten()
        self.events.append({
            "pos": position + d, "d": d, "m": len(idx), "gid": gid, "emitted": emitted, "T": T, "DA": DA,
            "p_ids": pids.tolist(), "p_logit": prow[pids].float().tolist(),
            "q": [{"ids": list(r["key"][0]), "logit": list(r["key"][1]), "count": r["count"]} for r in rows],
        })


# ------------------------------------------------------------------------------------------------------------
# statistics (computed once, at the end, or offline)
# ------------------------------------------------------------------------------------------------------------
def softmax64(np, x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def event_law(np, ev):
    """(support ids, p, pi, P_reject) for one event, from the stored logits."""
    ids = list(ev["p_ids"])
    for q in ev["q"]:
        ids += q["ids"]
    S = sorted(set(ids))
    pos = {t: j for j, t in enumerate(S)}
    p = np.zeros(len(S))
    p[[pos[t] for t in ev["p_ids"]]] = softmax64(np, ev["p_logit"])
    qs = []
    for q in ev["q"]:
        v = np.zeros(len(S))
        v[[pos[t] for t in q["ids"]]] = softmax64(np, q["logit"])
        qs.append((v, q["count"]))
    P = cond_law(np, p, qs)
    return S, p, P / P.sum(), float(P.sum())


def rank_order(ids, probs):
    return sorted(range(len(ids)), key=lambda j: (-probs[j], ids[j]))


def oe_cells(np, items, ncell, min_e=None):
    """items: (ids, rank_law, law, emitted). Cell r = r-th token of rank_law (ties by id), r = 1..ncell.
    Cells whose expected count under `law` is below min_e (computed from the laws only, never from O) are pooled
    into one cell; its per-item probability is the sum over the pooled ranks, so Var = sum P(1 - P)."""
    min_e = CFG["min_cell_E"] if min_e is None else min_e
    orders = []
    E = np.zeros(ncell)
    for ids, rank_law, law, x in items:
        order = rank_order(ids, rank_law)[:ncell]
        orders.append(order)
        for r, j in enumerate(order):
            E[r] += law[j]
    pooled = [r for r in range(ncell) if E[r] < min_e]
    keep = [r for r in range(ncell) if E[r] >= min_e]
    O, Vr = np.zeros(ncell), np.zeros(ncell)
    Op, Ep, Vp = 0.0, 0.0, 0.0
    pset = set(pooled)
    for (ids, rank_law, law, x), order in zip(items, orders):
        Pp, hit = 0.0, 0
        for r, j in enumerate(order):
            if r in pset:
                Pp += law[j]
                hit |= int(ids[j] == x)
            else:
                Vr[r] += law[j] * (1 - law[j])
                O[r] += int(ids[j] == x)
        Op += hit; Ep += Pp; Vp += Pp * (1 - Pp)
    z = {r + 1: float((O[r] - E[r]) / math.sqrt(Vr[r])) if Vr[r] > 0 else 0.0 for r in keep}
    if pooled:
        z["pooled"] = float((Op - Ep) / math.sqrt(Vp)) if Vp > 0 else 0.0
    mx = max((abs(v) for v in z.values()), default=0.0)
    arg = max(z, key=lambda k: abs(z[k])) if z else None
    return {"O": O.tolist(), "E": [round(float(e), 4) for e in E], "z": {str(k): round(v, 3) for k, v in z.items()},
            "pooled_ranks": [r + 1 for r in pooled], "pooled": {"O": Op, "E": round(Ep, 3)},
            "max_abs_z": round(mx, 3), "argmax_cell": arg, "n": len(items)}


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


def pos_group(t):
    for g, (lo, hi) in enumerate(POS_GROUPS):
        if lo <= t <= hi:
            return g
    return None


def analyse(records):
    import numpy as np
    nc = CFG["top_cells"]
    res = {"n_traj": {a: 0 for a in ARMS}}
    items = {"shipped": [], "fix": [], "shipped_T": []}
    inD = {a: {"events": 0, "emitted_in_DA": 0, "expected_if_fresh": 0.0} for a in ("shipped", "fix")}
    ar_one, ar_all = [], []
    pit = {a: [[0] * N_BINS for _ in POS_GROUPS] for a in ARMS}
    preject = {a: [] for a in ("shipped", "fix")}
    for rec in records:
        a = rec["arm"]
        res["n_traj"][a] += 1
        for t_, (F, px, U) in enumerate(zip(rec["F"], rec["px"], rec["U"])):
            u = min(F + U * px, 1 - 1e-12)
            pit[a][pos_group(t_ + 1)][min(int(u * N_BINS), N_BINS - 1)] += 1
        if a in ("shipped", "fix"):
            for ev in rec["events"]:
                S, p, pi, pr = event_law(np, ev)
                preject[a].append(pr)
                items[a].append((S, p, pi, ev["emitted"]))
                if a == "shipped":
                    items["shipped_T"].append((S, p, pi, ev["T"]))
                inD[a]["events"] += 1
                inD[a]["emitted_in_DA"] += int(ev["emitted"] in ev["DA"])
                inD[a]["expected_if_fresh"] += float(sum(p[S.index(t)] for t in set(ev["DA"]) if t in S))
        else:
            for j, st in enumerate(rec["ar_law"]):
                law = softmax64(np, st["logit"])
                it = (st["ids"], law, law, st["x"])
                ar_all.append(it)
                if j == rec["ar_j"]:
                    ar_one.append(it)
    prim = {a: oe_cells(np, items[a], nc) for a in ("shipped", "fix")}
    prim["ar"] = oe_cells(np, ar_one, nc)
    sh_, fx, ar = prim["shipped"]["max_abs_z"], prim["fix"]["max_abs_z"], prim["ar"]["max_abs_z"]
    if ar > 3 or fx > 3:
        label = "VOID"
    elif sh_ >= 4:
        label = "CONFIRMED"
    else:
        label = "NOT CONFIRMED"
    res["primary"] = prim
    res["label"] = label
    res["secondary"] = {
        "shipped_coupled_T_vs_pi": oe_cells(np, items["shipped_T"], nc),
        "emitted_in_alive_drafts": {a: dict(v, expected_if_fresh=round(v["expected_if_fresh"], 2))
                                    for a, v in inD.items()},
        "ar_all_positions": oe_cells(np, ar_all, nc),
        "A5": {a: {"cells": pit[a], "max_abs_z": zstats(pit[a])[1]} for a in ARMS},
        "mean_P_all_rejected_at_event": {a: (round(float(np.mean(v)), 5) if v else None) for a, v in preject.items()},
    }
    return res


# ------------------------------------------------------------------------------------------------------------
# run
# ------------------------------------------------------------------------------------------------------------
STATE = {"status": "starting", "t_start": now()}


def progress(R, extra):
    s = {"schema": "q38a-c5g-progress-v1", "written": stamp(), "status": STATE["status"],
         "elapsed_h": round((now() - STATE["t_start"]) / 3600, 4), "config": CFG,
         "pins": {"repo": REPO_SHA, "target": TARGET, "draft": DRAFT, "dataset": DATASET}}
    s.update(extra)
    if R is not None:
        s["counts"] = {"trajectories": R["traj"], "events": R["events"], "errors": R["errors"]}  # counts only
    atomic_write_json(os.path.join(CFG["out"], "progress.json"), s)


def dump_partial():
    out = CFG["out"]
    pdir = os.path.join(out, "partial")
    os.makedirs(pdir, exist_ok=True)
    tj = os.path.join(out, "trajectories.jsonl")
    if os.path.exists(tj):
        tmp = os.path.join(pdir, "trajectories.jsonl.gz.tmp")
        with open(tj, "rb") as fi, gzip.open(tmp, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        os.replace(tmp, os.path.join(pdir, "trajectories.jsonl.gz"))
    for f in ("progress.json", f"{TAG}.log", "errors.log", "setup.json"):
        p = os.path.join(out, f)
        if os.path.exists(p):
            shutil.copyfile(p, os.path.join(pdir, f + ".tmp"))
            os.replace(os.path.join(pdir, f + ".tmp"), os.path.join(pdir, f))
    log("partial dump written")


def watchdog():
    cap = CFG["total_hours"] * 3600
    while True:
        time.sleep(30)
        if now() - STATE["t_start"] > cap:
            log(f"WATCHDOG: total cap {CFG['total_hours']} h reached; releasing")
            STATE["status"] = "watchdog_release"
            try:
                progress(STATE.get("R"), STATE.get("extra", {}))
                dump_partial()
            except Exception:
                pass
            release_runtime("total wall-clock cap reached")
            os._exit(3)


def build_smoke_models(torch):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    mk = lambda h, l: Qwen2ForCausalLM(Qwen2Config(vocab_size=151936, hidden_size=h, intermediate_size=2 * h,
                                                   num_hidden_layers=l, num_attention_heads=4,
                                                   num_key_value_heads=2, tie_word_embeddings=True)).eval()
    big = mk(32, 2).to(torch.bfloat16)
    if ENV.get("C5G_SMOKE_CLOSE") == "1":   # draft = target with perturbed weights: exercises acceptances, d > 0
        import copy
        small = copy.deepcopy(big)
        with torch.no_grad():
            for prm in small.parameters():
                prm.add_(0.15 * prm.float().std() * torch.randn_like(prm.float()).to(prm.dtype))
        return big, small
    return big, mk(16, 1).to(torch.bfloat16)


def run():
    os.makedirs(CFG["out"], exist_ok=True)
    os.makedirs(CFG["work"], exist_ok=True)
    guard()
    threading.Thread(target=watchdog, daemon=True).start()
    extra = {"stages": {}}
    STATE["extra"] = extra
    extra["gpu"] = "cpu-smoke" if SMOKE else assert_gpu()
    progress(None, extra)
    t = now()
    if not SMOKE:
        install_deps()
    extra["stages"]["install_s"] = round(now() - t)
    import numpy as np
    import torch
    import transformers
    extra["versions"] = {"python": sys.version.split()[0], "torch": torch.__version__,
                         "transformers": transformers.__version__}
    if not SMOKE and transformers.__version__ != "4.55.0":
        raise SystemExit(f"transformers {transformers.__version__} != 4.55.0")
    t = now()
    extra["selftest"] = selftest(np, torch)
    extra["stages"]["selftest_s"] = round(now() - t)
    log(f"self-test of the conditional law: ok={extra['selftest']['ok']} (worked example and MC cases)")
    if not extra["selftest"]["ok"]:
        progress(None, extra)
        raise SystemExit("conditional-law self-test failed: " + json.dumps(extra["selftest"]))
    device = torch.device("cpu" if SMOKE else "cuda")

    src = fetch_repo()
    sys.path.insert(0, src)
    import generator as gen_mod  # noqa: E402  (authors' generator.py; imports utils by name)
    import utils as utils_mod  # noqa: E402
    strat = load_module("strategy", os.path.join(src, "strategy.py"))
    strat_fix = load_module("strategy_fix", os.path.join(src, "strategy_fix.py"))
    create_prompt = extract_create_prompt(src)

    t = now()
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from datasets import load_dataset
    tokn = None if SMOKE else hf_token()
    extra["hf_auth"] = "token-file" if tokn else "anonymous"
    tok = AutoTokenizer.from_pretrained(TARGET[0], revision=TARGET[1], token=tokn)
    if SMOKE:
        big, small = build_smoke_models(torch)
    else:
        big = AutoModelForCausalLM.from_pretrained(TARGET[0], revision=TARGET[1], device_map="auto",
                                                   torch_dtype=torch.bfloat16, token=tokn).eval()
        small = AutoModelForCausalLM.from_pretrained(DRAFT[0], revision=DRAFT[1], device_map="auto",
                                                     torch_dtype=torch.bfloat16, token=tokn).eval()
    dset = load_dataset(DATASET[0], DATASET[1], revision=DATASET[2], token=tokn)["train"]
    del tokn
    extra["stages"]["load_s"] = round(now() - t)
    if not SMOKE:
        extra["gpu_mem_after_load_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    vocab = tok.vocab_size
    eos = tok.eos_token_id
    extra["vocab_size"], extra["eos_token_id"] = vocab, eos

    tap = Tap(torch, utils_mod, vocab)
    big.register_forward_hook(tap.target_hook)
    small.register_forward_hook(tap.draft_hook)
    s_ship = strat.InvariantMultiDraftStrategy(big, small, tok, LD, K)
    s_fix = strat_fix.InvariantMultiDraftStrategy(big, small, tok, LD, K)
    tap.wrap(s_ship, "shipped")
    tap.wrap(s_fix, "fix")
    gens = {"shipped": gen_mod.InvariantGenerator(s_ship), "fix": gen_mod.InvariantGenerator(s_fix),
            "ar": gen_mod.BasicGenerator(big)}
    temp = {"shipped": TEMPS, "fix": TEMPS, "ar": 1.0}
    ar_proc = utils_mod.LogitsProcessor(1.0, 1.0, TOPK)      # as BasicGenerator builds it (temperature 1.0)
    prompts = []
    for i in range(CFG["n_prompts"] if not SMOKE else 3):
        prompts.append(tok.apply_chat_template(create_prompt(dset[i], DATASET[0]), add_generation_prompt=True,
                                               return_tensors="pt"))
    atomic_write_json(os.path.join(CFG["out"], "setup.json"), {"extra": extra, "config": CFG})
    rng = np.random.default_rng(CFG["seed"] + 1)
    R = {"traj": {a: 0 for a in ARMS}, "events": {"shipped": 0, "fix": 0}, "errors": 0}
    STATE["R"] = R
    STATE["status"] = "running"
    traj_path = os.path.join(CFG["out"], "trajectories.jsonl")
    tf = open(traj_path, "a")

    @torch.no_grad()
    def pit_law(full_ids, input_len, n):
        out = big(input_ids=full_ids.to(big.device), use_cache=False, return_dict=True)
        lg = out.logits[0, input_len - 1: input_len - 1 + n, :vocab].float()
        val, ind = torch.topk(lg, TOPK, dim=-1)
        z = torch.full_like(lg, float("-inf"))
        z.scatter_(-1, ind, val)
        return torch.softmax(z.double(), dim=-1).cpu().numpy()

    def one(arm, pi, sweep):
        ids = prompts[pi].to(big.device)
        L0 = ids.size(-1)
        seed = int(zlib.crc32(f"{CFG['seed']}|{arm}|{pi}|{sweep}".encode()))
        ar_j = int(rng.integers(CFG["pit_tokens"]))         # preselected AR control position (0-based)
        torch.manual_seed(seed)
        tap.events, tap.ar_steps = [], []
        tap.mode = "ar" if arm == "ar" else None
        t0 = now()
        try:
            with torch.no_grad():
                o = gens[arm](input_ids=ids, eos_token_id=eos, max_new_tokens=CFG["pit_tokens"],
                              temperature=temp[arm])
        finally:
            tap.mode = None
        if not SMOKE:
            torch.cuda.synchronize()
        dt = now() - t0
        seq = o.sequences[0, L0:].tolist()
        n = min(len(seq), CFG["pit_tokens"])
        toks = seq[:n]
        if eos in toks:
            n = toks.index(eos) + 1
            toks = toks[:n]
        P = pit_law(torch.cat([prompts[pi][0], torch.tensor(toks, dtype=prompts[pi].dtype)]).unsqueeze(0), L0, n)
        rec = {"arm": arm, "prompt": pi, "sweep": sweep, "seed": seed, "tok": toks, "gen": seq,
               "F": [], "px": [], "U": [], "inv": o.num_invocations, "sec": round(dt, 4)}
        for t_, x in enumerate(toks):
            p = P[t_]
            px = float(p[x]) if x < vocab else 0.0
            F = float(p[p > px].sum()) + float(p[(p == px) & (np.arange(vocab) < x)].sum()) if px > 0 else 1.0
            rec["F"].append(round(F, 12)); rec["px"].append(round(px, 12)); rec["U"].append(round(float(rng.random()), 12))
        if arm == "ar":
            laws = []
            for j, lg in enumerate(tap.ar_steps[:len(seq)]):
                pr = ar_proc(lg[None, :])[0]
                fin = torch.isfinite(pr)
                ids_ = torch.nonzero(fin).flatten()
                laws.append({"ids": ids_.tolist(), "logit": pr[ids_].float().tolist(), "x": seq[j]})
            rec["ar_law"] = laws[:n]
            rec["ar_j"] = min(ar_j, len(rec["ar_law"]) - 1)
        else:
            rec["events"] = tap.events
            R["events"][arm] += len(tap.events)
        R["traj"][arm] += 1
        tf.write(json.dumps(rec) + "\n")
        tf.flush()
        os.fsync(tf.fileno())

    t_work = now()
    last_prog, last_part = now(), now()
    sweep, consec_err, stop = 0, 0, None
    N = CFG["n_per_arm"]
    while stop is None:
        for pi in range(len(prompts)):
            if min(R["traj"].values()) >= N:
                stop = "n_reached"
                break
            if now() - t_work > CFG["work_hours"] * 3600:
                stop = "time_box"
                break
            for arm in [ARMS[j] for j in rng.permutation(3)]:
                if R["traj"][arm] >= N:
                    continue
                try:
                    one(arm, pi, sweep)
                    consec_err = 0
                except Exception:
                    R["errors"] += 1
                    consec_err += 1
                    with open(os.path.join(CFG["out"], "errors.log"), "a") as ef:
                        ef.write(f"{stamp()} arm {arm} prompt {pi} sweep {sweep}\n{traceback.format_exc()}\n")
                    if not SMOKE:
                        torch.cuda.empty_cache()
                    if consec_err >= 5:
                        raise
            if now() - last_prog > CFG["progress_sec"]:
                progress(R, extra)
                last_prog = now()
                log(f"sweep {sweep} prompt {pi} traj {R['traj']} events {R['events']} errors {R['errors']} "
                    f"elapsed {(now() - t_work) / 3600:.2f} h")
            if now() - last_part > CFG["partial_min"] * 60:
                progress(R, extra)
                dump_partial()
                last_part = now()
        sweep += 1
    tf.close()
    extra["stop_reason"] = stop
    extra["checks"] = tap.checks
    if not SMOKE:
        extra["gpu_mem_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    log(f"generation stopped: {stop}; trajectories {R['traj']}; events {R['events']}; checks {tap.checks}")
    STATE["status"] = "analysing"
    progress(R, extra)
    dump_partial()
    t = now()
    recs = [json.loads(l) for l in open(traj_path)]
    analysis = analyse(recs)
    analysis["analysis_s"] = round(now() - t)
    analysis["n_target_reached"] = all(v >= N for v in analysis["n_traj"].values())
    STATE["status"] = "finished"
    summ = {"schema": "q38a-c5g-summary-v1", "written": stamp(), "config": CFG, "extra": extra, "analysis": analysis}
    atomic_write_json(os.path.join(CFG["out"], "summary.json"), summ)
    log(f"ANALYSIS (once, after the last trajectory): label {analysis['label']}; primary max|z| shipped "
        f"{analysis['primary']['shipped']['max_abs_z']} fix {analysis['primary']['fix']['max_abs_z']} "
        f"ar {analysis['primary']['ar']['max_abs_z']}; n {analysis['n_traj']}")
    return R


def finalize():
    out = CFG["out"]
    tar = os.path.join(out, f"{TAG}_results.tar.gz")
    files = [f for f in ("summary.json", "progress.json", "setup.json", "trajectories.jsonl", f"{TAG}.log",
                         "errors.log") if os.path.exists(os.path.join(out, f))]
    subprocess.run(["tar", "-czf", tar, "-C", out] + files, check=True)
    digest = sha256_file(tar)
    with open(tar + ".sha256", "w") as f:
        f.write(f"{digest}  {TAG}_results.tar.gz\n")
    pdir = os.path.join(out, "partial")
    os.makedirs(pdir, exist_ok=True)
    for f in (tar, tar + ".sha256", os.path.join(out, "summary.json")):
        if os.path.exists(f):
            shutil.copyfile(f, os.path.join(pdir, os.path.basename(f)))
    log(f"results tarball {tar} sha256 {digest} (copied to {pdir})")
    hub = os.path.expanduser("~/.cache/huggingface/hub")
    if not SMOKE and os.path.isdir(hub):
        shutil.rmtree(hub, ignore_errors=True)
        log("deleted HF cache")
    open(os.path.join(out, "FINISHED"), "w").write(stamp() + "\n")


def wait_for_download(minutes=None):
    out = CFG["out"]
    m = CFG["wait_min"] if minutes is None else min(minutes, CFG["wait_min"])
    until = now() + m * 60
    hhmm = datetime.datetime.fromtimestamp(until, datetime.timezone.utc).strftime("%H:%M")
    log(f"WAITING FOR DOWNLOAD until {hhmm}Z: pull {out}/partial/ ({TAG}_results.tar.gz + .sha256, summary.json), "
        f"then `colab stop -s {SESSION}`")
    while now() < until:
        time.sleep(20 if not SMOKE else 1)
        print(f"[{TAG}] waiting for download, {int((until - now()) / 60)} min left", flush=True)


def main():
    if "--mark-done" in sys.argv and "ipykernel" not in sys.modules:
        import argparse
        ap = argparse.ArgumentParser(allow_abbrev=False)
        ap.add_argument("--mark-done", action="store_true")
        ap.add_argument("--results", required=True)
        ap.add_argument("--note", default="")
        a = ap.parse_args()
        return mark_done_local(a.results, a.note)
    if "--analyse" in sys.argv and "ipykernel" not in sys.modules:
        p = sys.argv[sys.argv.index("--analyse") + 1]
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt") as f:
            recs = [json.loads(l) for l in f]
        print(json.dumps(analyse(recs), indent=1))
        return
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
            progress(STATE.get("R"), STATE.get("extra", {}))
            dump_partial()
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
            progress(STATE.get("R"), STATE.get("extra", {}))
            dump_partial()
            finalize()
        except Exception:
            log("finalize after fatal failed:\n" + traceback.format_exc())
        R = STATE.get("R")
        wait_for_download(None if R is not None and sum(R["traj"].values()) > 0 else 3)
        release_runtime("fatal error (results kept in partial/ until release)")
        raise
    wait_for_download()
    release_runtime("run complete")


if __name__ == "__main__":
    main()
