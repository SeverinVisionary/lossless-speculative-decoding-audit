#!/usr/bin/env python3
"""q38a W11 (AUDIT.md row 26; PLAN_w11.md): SpecExec (NeurIPS 2024, arXiv 2406.02532v3) on a configuration the paper
itself reports that fits one L4: App. H / Fig. 9, target meta-llama/Llama-2-7b-chat-hf, draft
TinyLlama/TinyLlama-1.1B-Chat-v1.0, t = 0.6, top_p = 0.9, MT-Bench prompts, WITHOUT the penalty (the unpenalised
baseline). Budget 128 (the App. G in-memory budget; README sweep value). Colab L4. Built from w9/w94_sequoia.py.

Authors' code, fetched at yandex-research/specexec@c7f24b32638dcbb0ef2d1176719980631730c4e8, sha256-checked, written to
a work dir and imported VERBATIM as packages `specdec` and `engine` (every file listed in FILES; nothing edited):
  driver   run_exp.py `create_spec_generator` (L28-146, ast-extracted, executed as written: EngineRegular for the
           draft and the target, SpecExecBase) and the run_tests generate call (L165-182, re-typed with the run_exp
           defaults + the README SpecExec command: max_n_beams 128, max_beam_len 32, max_branch_width 32,
           max_new_tokens 32, branching None, replacement False, draft_temperature None, min_log_prob None,
           tree_max_len 4096, temperature 0.6, top_p 0.9, max_budget 128).
  method   specdec/spec_base.py SpecBase.generate_and_yield, specdec/specexec.py SpecExecBase (grow_tree,
           validate_tree, sampler_from_logits, get_next_beams), specdec/trees.py Tree, engine/engines.py
           EngineRegular + DynamicCachePlus; specdec/utils.get_dataset for data/mtbench_prompts.json (80 prompts).
Arms, interleaved in a random order per (sweep, prompt):
  shipped  SpecExecBase as released, on CUDA.
  sorted   the repair: the two `topk(sorted=False)` calls whose returned ORDER reaches later code switched to
           sorted=True, in a second in-memory package `specdec_sorted` (trees.py L197 in Tree.trim_budget: the
           source order of gather_tree, which decides the index order of the trimmed tree; specexec.py L248 in
           get_next_beams: leaf order inside each row). Pinned line text asserted. By read, L197 is the
           order-dependent one (a non-topological index order after the trim makes validate_tree commit the
           accepted path in index order and take the bonus token at the highest-index node, L164-171); L248's order
           is re-sorted at L254 and only matters for ties. specexec.py L81/L263 use `.values.min()` and trees.py
           L71 re-sorts its indices (L73), so they are order-free and left as shipped.
  ar       control: plain target sampling with the same warping: HF forward of the same target model with a
           standard DynamicCache, one token at a time, sampled by the authors' own SpecExecBase.sampler_from_logits
           (T 0.6, top_p 0.9, its descending-sort filter), 16 tokens.
Statistic (A5): first 16 committed tokens (cut at EOS 2 inclusive); randomised PIT against the code's own target law
p = sampler_from_logits' filter applied to target logits / 0.6 (sort descending, remove tokens with cumulative mass
<= 1 - top_p, always keep the last, i.e. least likely, sorted entry; softmax), from ONE uncached HF forward of the
target over prompt + committed tokens, float64; ties by token id; 10 u-bins x position groups {1,2,3-4,5-8,9-16};
max|z| over 50; label "bias visible at paper scale" iff shipped (and separately sorted) max|z| >= 5 and ar <= 3.5,
otherwise "not resolvable at this N".
Reported, not gated: per arm, Tree.trim_budget(budget=) calls and how many left a node whose parent index >= its own
index (topology violations: the mechanism), tokens per target forward, s per token; CUDA topk order probe.

Shims (ours), each with its reason; the authors' files are not edited:
  S1 transformers 4.45.2 / accelerate 0.34.2 (requirements.txt says >=4.41; DynamicCachePlus needs the pre-4.47
     DynamicCache with key_cache lists, _seen_tokens and 4D masks passed through uninverted; 4.45.2 has all three,
     read at the v4.45.2 tag; the last commit is 2024-11-04).
  S2 model ids are replaced by local snapshot dirs at pinned revisions (create_spec_generator ignores rev_0 for
     EngineRegular, so an `id::rev` name would load `main`).
  S3 generate is called with seed=None, the run is seeded once (run_tests passes args.seed = 0, which reseeds the
     RNG on every call and would make every trajectory for a prompt identical).
  S4 generate_and_yield is iterated and closed once >= 16 tokens are committed (the law of the first 16 tokens does
     not depend on later iterations; max_new_tokens stays 32 so engine/tree max_len, and thus the L262/L270 trim
     path, are as in the paper run).
  S5 instrumentation (read-only): an instance wrapper on validate_tree records the raw token list each call returns
     (generate strips EOS from main-loop lists, not from warmup), and a class wrapper on Tree.trim_budget counts
     calls and topology violations after the call.
  S6 root logger set to WARNING after load (run_exp's --loglevel default; utils.get_logger sets INFO at import).
  S7 defensive, as w94 shim (4): scaled_dot_product_attention gets a contiguous copy of a non-contiguous attn_mask
     (same values; torch 2.x mem-efficient SDPA rejects misaligned mask views).
  S8 `args` / `logger` / `device` globals that create_spec_generator reads are provided (args.tree_max_len = 4096).
Preflight (fail fast): L4; HF token + Llama-2-chat access; sha256 pins; transformers 4.45.2; CUDA topk order probe;
EngineRegular tree forward vs plain HF forward on prompt 0 (max|dlogit| < 0.5); target prompt-0 NLL < 5; PIT law vs
utils.get_sampling_probas on one row; memory after load < 20.5 GB; one discarded warm-up trajectory per arm.

Run: `colab exec -s q38a-w11 -f w11/w11_specexec.py --timeout 0`. Env W11_*. HF token: upload the token file to
<runtime>/hf_token_upload first (moved to ~/.cache/huggingface/token, never printed). Local: `--mark-done`,
W11_SMOKE=1 (syntax and guard only; the engines need CUDA).
"""
# BEGIN RUN_STATUS
RUN_STATUS_JSON = r'''{"done": true, "date": "2026-11-21", "results": "w11/results/partial/ (exec stream lost 05:5xZ; stopped by root)", "note": "0/835 trim violations; max|z| shipped 2.84 sorted 2.68 ar 2.31 at 226/arm"}'''
# END RUN_STATUS

import ast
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
import threading
import time
import traceback
import types

ENV = os.environ
SMOKE = ENV.get("W11_SMOKE", "0") == "1"
CFG = {
    "work_hours": float(ENV.get("W11_HOURS", "3.0")),
    "total_hours": float(ENV.get("W11_TOTAL_HOURS", "4.0")),
    "out": ENV.get("W11_OUT", "/tmp/q38a_w11_smoke" if SMOKE else "<runtime>/q38a_w11"),
    "work": ENV.get("W11_WORK", "/tmp/q38a_w11_smoke_work" if SMOKE else "<runtime>/q38a_w11_work"),
    "wait_min": float(ENV.get("W11_WAIT_MIN", "30")),
    "seed": int(ENV.get("W11_SEED", "20261121")),
    "summary_sec": 180.0,
    "pit_tokens": 16,
    "gpu": "L4",
    "smoke": SMOKE,
}
REPO_RAW = "https://raw.githubusercontent.com/yandex-research/specexec/"
REPO_SHA = "c7f24b32638dcbb0ef2d1176719980631730c4e8"
FILES = {
    "run_exp.py": "33a61adfc9dd4125682e41252cbfa6ef149613b7c35500fa9731fb31c0a21cd6",
    "specdec/__init__.py": "dadda9a17694deaaac16d358caa8a0df2940502e676f810decf73650a23ed54f",
    "specdec/utils.py": "33cf6bbb7e4e976e344f8c62d4655a07b1de60ef9e83d50bfe82d633f7a70bdf",
    "specdec/trees.py": "0ff2a8d3ead64e1a700babc2271dbafbcd0f3613be50d0546cc0e1ce94999f29",
    "specdec/spec_base.py": "6aeea647fe11ac4dd1f6e7aa5bb7db5fd31a0d2f9ae7b5826a53fe583473f544",
    "specdec/spec_SI.py": "92630c12659fa6f83dba33673b3114f0e6bc1598c6fe4d4f595605dbd1641024",
    "specdec/specexec.py": "ead3310975d4adf53bba8f220510183570374e2a0af37d3082a1823f5f28e65c",
    "engine/__init__.py": "da9b1826ba864b888780670eed8d8cd10c4b31e03218cb6eb07fd2a74ebd167a",
    "engine/engines.py": "ecbf942203ce3fff14c83b6c0c75f135c4c7d012a30b79929c4de084eb2522b8",
    "engine/engines_static.py": "0bbf2e76aaf660908f6f06dca3153679e8b173ad6e49aa6efc9e0df33cc1065c",
    "engine/EngineFast.py": "1bd488431fe6a1484806ebec9dcf736ba8afeb5b513d78b01eb6cea6c7f4f039",
    "engine/Llama_KV.py": "67b42946024244e6e9163d5dc0799649b6db352287c91ccdc7c2eb23d0f63d9e",
    "engine/Llama_model.py": "d9d70ee4ab494675115e723e04acb6f9f8902d9dc8b2b6b0d00f7d8dad011f07",
    "engine/Llama_modules.py": "a1b4d8ad67c5b14e4f146b0761b006db06a5c8e5c9612be78cf34498fd34892a",
    "data/mtbench_prompts.json": "fe0ce3a099c38f789b8b253a8e2a32931ef7ff4d7317f4325e18d1e08e138023",
}
DRAFT = ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "fe8a4ea1ffedaf415f4da2f062534de366a451e6")
TARGET = ("meta-llama/Llama-2-7b-chat-hf", "f5db02db724555f92da89c216ac04704f23d4590")
TEMP, TOP_P, BUDGET = 0.6, 0.9, 128
GEN_KW = dict(max_n_beams=128, max_beam_len=32, max_new_tokens=32, branching=None, max_budget=BUDGET,
              max_branch_width=32, replacement=False, verbose=False, temperature=TEMP, draft_temperature=None,
              top_p=TOP_P, min_log_prob=None, tree_max_len=4096)
L197 = ("            source_idxs = self.log_probs[self.prefix_len : self.end].topk(budget, sorted=False).indices"
        " + self.prefix_len")
L248 = "        logprobs_k = logprobs.topk(k=max_branch_width, dim=-1, sorted=False)"
EOS = 2
POS_GROUPS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16)]
N_BINS = 10
ARMS = ("shipped", "sorted", "ar")
TAG = "w11"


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
    log("run-once: COULD NOT RELEASE THE RUNTIME. Run `colab stop -s q38a-w11` now.")


def guard():
    st = json.loads(RUN_STATUS_JSON)
    if not st.get("done"):
        print("run-once guard: OK to run (RUN_STATUS done=false)", flush=True)
        return
    msg = (f"Already completed {st.get('date', '?')}; results: {st.get('results', '?')}. Not re-running. "
           "To re-run on purpose, set done=false in w11/RUN_STATUS_w11.json and in this script's RUN_STATUS block.")
    print(msg, flush=True)
    release_runtime("run already complete")
    raise SystemExit(msg)


def mark_done_local(results, note):
    me = pathlib.Path(__file__).resolve()
    status = {"done": True, "date": datetime.date.today().isoformat(), "results": results, "note": note}
    src = me.read_text()
    a, b = src.index("# BEGIN RUN_STATUS\n"), src.index("# END RUN_STATUS\n")
    me.write_text(src[:a] + "# BEGIN RUN_STATUS\nRUN_STATUS_JSON = r'''" + json.dumps(status) + "'''\n" + src[b:])
    (me.parent / "RUN_STATUS_w11.json").write_text(json.dumps(status, indent=1) + "\n")
    print("marked DONE:", me, me.parent / "RUN_STATUS_w11.json")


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


def hf_auth():
    """A12 route: the token file uploaded to <runtime>/hf_token_upload is moved to the HF cache path. Never printed."""
    if ENV.get("HF_TOKEN"):
        return "env"
    up = "<runtime>/hf_token_upload"
    dst = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.exists(up):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(up, dst)
        os.chmod(dst, 0o600)
    try:
        with open(dst) as f:      # read directly: importing huggingface_hub before the pip step leaves stale modules
            t = f.read().strip()
    except Exception:
        t = None
    if not t:
        raise SystemExit("no HF token: upload the token file to <runtime>/hf_token_upload")
    os.environ["HF_TOKEN"] = t
    return "hf-token-file"


def check_llama_access():
    import urllib.request
    req = urllib.request.Request(f"https://huggingface.co/{TARGET[0]}/resolve/{TARGET[1]}/config.json",
                                 headers={"Authorization": "Bearer " + os.environ["HF_TOKEN"]})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            code = r.status
    except Exception as e:
        code = getattr(e, "code", repr(e)[:80])
    log(f"Llama-2-chat access check: HTTP {code}")
    if code != 200:
        raise SystemExit(f"Llama-2-chat access check failed: {code}")


def install_deps():
    sh([sys.executable, "-m", "pip", "install", "-q", "transformers==4.45.2", "accelerate==0.34.2", "hf_transfer",
        "sentencepiece", "protobuf"])


def fetch_repo():
    root = os.path.join(CFG["work"], "specexec")
    for rel, want in FILES.items():
        dest = os.path.join(root, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if not os.path.exists(dest):
            subprocess.run(["curl", "-fsSL", "--max-time", "120", "-o", dest, REPO_RAW + REPO_SHA + "/" + rel],
                           check=True)
        got = sha256_file(dest)
        if got != want:
            raise SystemExit(f"sha256 mismatch {rel}: {got}")
    log(f"sha256 OK: {len(FILES)} files @ {REPO_SHA[:8]}")
    return root


def apply_sdpa_shim(torch):
    """S7: contiguous copy of a non-contiguous attn_mask (same values)."""
    F = torch.nn.functional
    if getattr(F.scaled_dot_product_attention, "_q38a", False):
        return
    _sdpa = F.scaled_dot_product_attention

    def sdpa(q, k, v, attn_mask=None, *a, **kw):
        if attn_mask is not None and not attn_mask.is_contiguous():
            attn_mask = attn_mask.contiguous()
        return _sdpa(q, k, v, attn_mask, *a, **kw)
    sdpa._q38a = True
    F.scaled_dot_product_attention = sdpa


def load_sorted_package(root):
    """`specdec_sorted`: trees.py with L197 sorted=True, spec_base.py verbatim, specexec.py with L248 sorted=True;
    `.utils` is the shipped specdec.utils; trees.py's absolute `from specdec import utils` also resolves to it."""
    import specdec.utils
    pkg = types.ModuleType("specdec_sorted")
    pkg.__path__ = []
    sys.modules["specdec_sorted"] = pkg
    sys.modules["specdec_sorted.utils"] = specdec.utils
    pkg.utils = specdec.utils

    def src_of(rel, lineno=None, old=None, new=None):
        lines = open(os.path.join(root, rel)).read().split("\n")
        if lineno is not None:
            if lines[lineno - 1] != old:
                raise SystemExit(f"{rel} L{lineno} text differs from the pin: {lines[lineno - 1]!r}")
            lines[lineno - 1] = new
        return "\n".join(lines)

    def load(name, src):
        m = types.ModuleType("specdec_sorted." + name)
        m.__package__ = "specdec_sorted"
        m.__file__ = os.path.join(root, f"specdec/{name}.py(sorted variant)")
        sys.modules["specdec_sorted." + name] = m
        setattr(pkg, name, m)
        exec(compile(src, f"specdec_sorted/{name}.py", "exec"), m.__dict__)
        return m
    load("trees", src_of("specdec/trees.py", 197, L197, L197.replace("sorted=False", "sorted=True")))
    load("spec_base", src_of("specdec/spec_base.py"))
    sx = load("specexec", src_of("specdec/specexec.py", 248, L248, L248.replace("sorted=False", "sorted=True")))
    return sx.SpecExecBase, sys.modules["specdec_sorted.trees"].Tree


def extract_create_spec_generator(root, namespace):
    """run_exp.py create_spec_generator, ast-extracted and executed as written (S8: its module globals provided)."""
    src = open(os.path.join(root, "run_exp.py")).read()
    tree = ast.parse(src)
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "create_spec_generator"][0]
    seg = ast.get_source_segment(src, fn)
    exec(compile(seg, "run_exp.py:create_spec_generator", "exec"), namespace)
    return namespace["create_spec_generator"]


def topk_order_probe(torch):
    """Returned order of topk(sorted=False) on CUDA for the call shapes that matter: trees.py L197 (1-D float32 tree
    log-probs, k = budget 128, n = 129..1024) and specexec.py L248 ([n_beams, 32000] float32, k = 32)."""
    g = torch.Generator(device="cuda").manual_seed(1)
    res = {}
    for n in (129, 160, 200, 256, 384, 512, 1024):
        cls = {"value_sorted": 0, "index_ascending": 0, "other": 0}
        for _ in range(100):
            x = -torch.rand(n, device="cuda", generator=g) * 30
            r = x.topk(BUDGET, sorted=False)
            if bool((r.values[1:] <= r.values[:-1]).all()):
                cls["value_sorted"] += 1
            elif bool((r.indices[1:] > r.indices[:-1]).all()):
                cls["index_ascending"] += 1
            else:
                cls["other"] += 1
        res[f"L197_n{n}_k{BUDGET}"] = cls
    for nb in (1, 8, 32, 128):
        x = torch.log_softmax(torch.randn(nb, 32000, device="cuda", generator=g) * 3, dim=-1)
        r = x.topk(32, dim=-1, sorted=False)
        res[f"L248_{nb}x32000_k32"] = {
            "value_sorted_rows": int((r.values[:, 1:] <= r.values[:, :-1]).all(dim=-1).sum()),
            "index_ascending_rows": int((r.indices[:, 1:] > r.indices[:, :-1]).all(dim=-1).sum()), "rows": nb}
    return res


class Rec:
    def __init__(self):
        self.cells = {a: [[0] * N_BINS for _ in POS_GROUPS] for a in ARMS}
        self.traj = {a: 0 for a in ARMS}
        self.steps = {a: 0 for a in ARMS}
        self.gen_tokens = {a: 0 for a in ARMS}
        self.seconds = {a: 0.0 for a in ARMS}
        self.zero_px = {a: 0 for a in ARMS}
        self.eos_cut = {a: 0 for a in ARMS}
        self.trim_calls = {a: 0 for a in ARMS}
        self.trim_viol = {a: 0 for a in ARMS}
        self.traj_with_viol = {a: 0 for a in ARMS}
        self.errors = 0


STATE = {"status": "starting", "t_start": now()}
TRIM = {"arm": None, "calls": 0, "viol": 0}


def pos_group(t):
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


def write_summary(R, extra):
    s = {"schema": "q38a-w11-summary-v1", "written": stamp(), "status": STATE["status"],
         "elapsed_h": round((now() - STATE["t_start"]) / 3600, 4), "config": CFG,
         "pins": {"repo": REPO_SHA, "draft": DRAFT, "target": TARGET, "files": FILES},
         "authors_config": GEN_KW, "pos_groups": POS_GROUPS}
    s.update(extra)
    if R is not None:
        res = {}
        for a in ARMS:
            zs, mx = zstats(R.cells[a])
            res[a] = {"trajectories": R.traj[a], "cells": R.cells[a], "n_by_group": [sum(r) for r in R.cells[a]],
                      "z": zs, "max_abs_z": mx,
                      "tokens_per_target_step": round(R.gen_tokens[a] / R.steps[a], 4) if R.steps[a] else None,
                      "seconds_per_token": round(R.seconds[a] / R.gen_tokens[a], 5) if R.gen_tokens[a] else None,
                      "zero_px": R.zero_px[a], "eos_cut": R.eos_cut[a], "trim_budget_calls": R.trim_calls[a],
                      "trim_topology_violations": R.trim_viol[a], "trajectories_with_violation": R.traj_with_viol[a]}
        c = res["ar"]["max_abs_z"]
        res["label_preview"] = {a: ("bias visible at paper scale" if res[a]["max_abs_z"] >= 5 and c <= 3.5
                                    else "not resolvable at this N") for a in ("shipped", "sorted")}
        res["errors"] = R.errors
        s["results"] = res
    atomic_write_json(os.path.join(CFG["out"], "summary.json"), s)


def run():
    os.makedirs(CFG["out"], exist_ok=True)
    os.makedirs(CFG["work"], exist_ok=True)
    guard()
    if SMOKE:
        log("smoke: guard OK; the engines need CUDA, nothing else runs locally")
        return None, {}
    threading.Thread(target=watchdog, daemon=True).start()
    extra = {"stages": {}}
    STATE["extra"] = extra
    extra["gpu"] = assert_gpu()
    write_summary(None, extra)
    extra["hf_auth"] = hf_auth()
    check_llama_access()
    t = now()
    install_deps()
    extra["stages"]["install_s"] = round(now() - t)
    import logging
    import numpy as np
    import torch
    import transformers
    extra["versions"] = {"python": sys.version.split()[0], "torch": torch.__version__,
                         "transformers": transformers.__version__}
    if transformers.__version__ != "4.45.2":
        raise SystemExit(f"transformers {transformers.__version__} != 4.45.2 (restart the kernel)")
    root = fetch_repo()
    sys.path.insert(0, root)
    apply_sdpa_shim(torch)
    import specdec
    import specdec.utils as sutils
    import specdec.trees as strees
    import engine
    SXShipped = specdec.SpecExecBase
    SXSorted, TreeSorted = load_sorted_package(root)
    logging.getLogger().setLevel(logging.WARNING)            # S6

    extra["topk_probe"] = topk_order_probe(torch)
    log(f"CUDA topk(sorted=False) order probe: {json.dumps(extra['topk_probe'])}")

    # S5: trim_budget counter (read-only, after the authors' call), one wrapper per Tree class
    def wrap_trim(TreeCls):
        orig = TreeCls.trim_budget

        def trim_budget(self, *, budget=None, min_log_prob=None):
            r = orig(self, budget=budget, min_log_prob=min_log_prob)
            if budget is not None:
                idx = torch.arange(self.prefix_len, self.end, device=self.device)
                TRIM["calls"] += 1
                TRIM["viol"] += int(bool((self.parents[self.prefix_len:self.end] >= idx).any()))
            return r
        TreeCls.trim_budget = trim_budget
    wrap_trim(strees.Tree)
    wrap_trim(TreeSorted)

    t = now()
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from huggingface_hub import snapshot_download
    dpath = snapshot_download(DRAFT[0], revision=DRAFT[1],
                              allow_patterns=["*.json", "model.safetensors", "tokenizer.model"])
    tpath = snapshot_download(TARGET[0], revision=TARGET[1],
                              allow_patterns=["*.json", "*.safetensors", "tokenizer.model"])
    extra["stages"]["download_s"] = round(now() - t)

    t = now()
    ns = {"transformers": transformers, "torch": torch, "engine": engine, "SpecExecBase": SXShipped,
          "SpecExecBeams": specdec.SpecExecBeams, "SpecInfer": specdec.SpecInfer, "utils": sutils,
          "logger": logging.getLogger(), "device": torch.device("cuda:0"), "_DEFAULT_DEVICE_SIZE": 2,
          "args": types.SimpleNamespace(tree_max_len=GEN_KW["tree_max_len"])}            # S8
    create_spec_generator = extract_create_spec_generator(root, ns)
    gen_shipped = create_spec_generator(model_name_0=dpath, model_name_1=tpath, draft_engine_class="EngineRegular",
                                        gen_type="SpecExecBase", offload=False, device_size=2,
                                        check_tokenizer=False)                          # run_exp main L309-317
    logging.getLogger().setLevel(logging.WARNING)
    draft_engine, target_engine, tokenizer = gen_shipped.draft_engine, gen_shipped.target_engine, gen_shipped.tokenizer
    gen_sorted = SXSorted(draft_engine, target_engine, tokenizer)
    tmodel = target_engine.model
    extra["stages"]["load_s"] = round(now() - t)
    extra["dtypes"] = {"draft": str(draft_engine.model.dtype), "target": str(tmodel.dtype)}
    extra["gpu_mem_after_load_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    log(f"loaded: dtypes {extra['dtypes']}, GPU mem {extra['gpu_mem_after_load_gb']} GB")
    if extra["gpu_mem_after_load_gb"] > 20.5:
        raise SystemExit(f"memory after load {extra['gpu_mem_after_load_gb']} GB > 20.5")

    prompts = sutils.get_dataset("mtbench_prompts", path_to_data=os.path.join(root, "data"))
    enc = [tokenizer.encode(p) for p in prompts]                    # spec_base L42
    extra["n_prompts"] = len(prompts)
    extra["prompt_ids_sha256"] = hashlib.sha256(json.dumps(enc).encode()).hexdigest()
    extra["prompt_len"] = {"min": min(map(len, enc)), "max": max(map(len, enc))}
    log(f"{len(prompts)} MT-Bench prompts, token lengths {extra['prompt_len']}, ids sha256 "
        f"{extra['prompt_ids_sha256'][:16]}")

    sampler = SXShipped.sampler_from_logits

    @torch.inference_mode()
    def pit_law(lg):
        """sampler_from_logits' filter (specexec.py L204-224) on float64 logits: rows of probabilities."""
        scores = lg.double() / TEMP
        sl, si = torch.sort(scores, descending=True)
        cum = torch.softmax(sl, dim=-1).cumsum(dim=-1)
        rm = cum <= (1 - TOP_P)
        rm[..., -1:] = 0
        rm = rm.scatter(1, si, rm)
        scores = scores.masked_fill(rm, -float("inf"))
        return torch.softmax(scores, dim=-1)

    @torch.inference_mode()
    def full_logits(ids):
        return tmodel(torch.tensor([ids], device="cuda:0")).logits[0]

    # Preflight: EngineRegular tree-path forward vs plain HF forward (prompt 0); prompt NLL; PIT law vs authors' fn.
    with torch.inference_mode():
        ids = enc[0]
        L = len(ids)
        target_engine.clear_kv()
        am = torch.tril(torch.ones(L, L, dtype=torch.float16, device="cuda:0"))[None, None]
        eng = target_engine.forward(input_ids=torch.tensor([ids], device="cuda:0"),
                                    attention_mask=strees.Tree.invert_mask(am, dtype=tmodel.dtype),
                                    position_ids=torch.arange(L, device="cuda:0")[None],
                                    cache_position=torch.arange(L, device="cuda:0"))[0].float()
        target_engine.clear_kv()
        ref = full_logits(ids).float()
        dmax = float((eng - ref).abs().max())
        nll = float(-torch.log_softmax(ref[:-1].double(), -1).gather(
            1, torch.tensor(ids[1:], device="cuda:0")[:, None]).mean())
        p_ours = pit_law(ref[-1:])
        p_auth = sutils.get_sampling_probas(ref[-1:].clone(), TEMP, TOP_P).double()
        pdiff = float((p_ours - p_auth).abs().max())
    extra["preflight"] = {"engine_vs_hf_max_abs_logit_diff": round(dmax, 4), "target_prompt0_nll": round(nll, 3),
                          "pit_law_vs_get_sampling_probas_max_abs": pdiff}
    log(f"preflight: engine vs HF max|dlogit| {dmax:.4f}; prompt-0 NLL {nll:.3f}; PIT law diff {pdiff:.2e}")
    if not (dmax < 0.5 and nll < 5.0 and pdiff < 1e-4):
        raise SystemExit(f"preflight failed: {extra['preflight']}")
    write_summary(None, extra)

    torch.manual_seed(CFG["seed"])
    torch.cuda.manual_seed_all(CFG["seed"])
    rng = np.random.default_rng(CFG["seed"] + 1)
    R = Rec()
    NT = CFG["pit_tokens"]

    def gen_spec(gen, pi):
        """generate_and_yield (S4), with the run_tests kwargs and seed=None (S3); raw validate lists recorded (S5)."""
        raw = []
        cls_validate = type(gen).validate_tree

        def validate_tree(**kw):
            stats, toks = cls_validate(gen, **kw)
            raw.append(list(toks))
            return stats, toks
        gen.validate_tree = validate_tree
        try:
            g = gen.generate_and_yield(prompts[pi], seed=None, **GEN_KW)
            for _ in g:
                committed = [x for r in raw for x in r]
                if len(committed) >= NT or EOS in committed:
                    break
            g.close()
            if not raw:                                  # generate always runs warmup + >= 1 main iteration
                raise RuntimeError("no validate_tree call recorded")
        finally:
            del gen.validate_tree
        return [x for r in raw for x in r], len(raw)

    @torch.inference_mode()
    def gen_ar(pi):
        ids = torch.tensor([enc[pi]], device="cuda:0")
        cache = transformers.DynamicCache()
        toks = []
        out = tmodel(ids, past_key_values=cache, use_cache=True)
        while True:
            x = int(sampler(out.logits[:, -1, :], temperature=TEMP, top_p=TOP_P)[0][0])
            toks.append(x)
            if len(toks) >= NT or x == EOS:
                break
            out = tmodel(torch.tensor([[x]], device="cuda:0"), past_key_values=out.past_key_values, use_cache=True)
        return toks, len(toks)

    tf = open(os.path.join(CFG["out"], "trajectories.jsonl"), "a")

    def one(arm, pi, sweep, record=True):
        TRIM["calls"], TRIM["viol"] = 0, 0
        torch.cuda.synchronize()
        t0 = now()
        if arm == "ar":
            toks, steps = gen_ar(pi)
        else:
            toks, steps = gen_spec(gen_shipped if arm == "shipped" else gen_sorted, pi)
        torch.cuda.synchronize()
        dt = now() - t0
        trims, viol = TRIM["calls"], TRIM["viol"]
        n = min(len(toks), NT)
        for k, x in enumerate(toks[:NT]):
            if x == EOS:
                n = k + 1
                if record:
                    R.eos_cut[arm] += 1
                break
        toks = toks[:n]
        if not record:
            return {"arm": arm, "sec": round(dt, 3), "steps": steps, "n": n, "trims": trims, "viol": viol}
        P0 = len(enc[pi])
        P = pit_law(full_logits(enc[pi] + toks)[P0 - 1:P0 - 1 + n]).cpu().numpy()
        rec = {"arm": arm, "prompt": pi, "sweep": sweep, "tok": toks, "F": [], "px": [], "U": [], "steps": steps,
               "sec": round(dt, 4), "trims": trims, "viol": viol}
        idx = np.arange(P.shape[1])
        for t_, x in enumerate(toks):
            p = P[t_]
            px = float(p[x])
            F = float(p[p > px].sum()) + float(p[(p == px) & (idx < x)].sum()) if px > 0 else 1.0
            U = float(rng.random())
            if px == 0.0:
                R.zero_px[arm] += 1
            u = min(F + U * px, 1 - 1e-12)
            R.cells[arm][pos_group(t_ + 1)][min(int(u * N_BINS), N_BINS - 1)] += 1
            rec["F"].append(round(F, 12)); rec["px"].append(round(px, 12)); rec["U"].append(round(U, 12))
        R.traj[arm] += 1
        R.steps[arm] += steps
        R.gen_tokens[arm] += len(toks)
        R.seconds[arm] += dt
        R.trim_calls[arm] += trims
        R.trim_viol[arm] += viol
        R.traj_with_viol[arm] += int(viol > 0)
        tf.write(json.dumps(rec) + "\n")
        tf.flush()
        os.fsync(tf.fileno())

    warm = [one(a, 0, -1, record=False) for a in ARMS]          # discarded warm-up, timing only
    extra["warmup_trajectories"] = warm
    log(f"warm-up (discarded): {warm}")
    STATE["R"] = R
    STATE["status"] = "running"

    t_work = now()
    last_sum = now()
    sweep, consec_err, stop = 0, 0, None
    while stop is None:
        for pi in range(len(prompts)):
            if now() - t_work > CFG["work_hours"] * 3600:
                stop = "time_box"
                break
            for arm in [ARMS[j] for j in rng.permutation(3)]:
                try:
                    one(arm, pi, sweep)
                    consec_err = 0
                except Exception:
                    R.errors += 1
                    consec_err += 1
                    with open(os.path.join(CFG["out"], "errors.log"), "a") as ef:
                        ef.write(f"{stamp()} arm {arm} prompt {pi} sweep {sweep}\n{traceback.format_exc()}\n")
                    draft_engine.clear_kv()
                    target_engine.clear_kv()
                    torch.cuda.empty_cache()
                    if consec_err >= 5:
                        raise
            if now() - last_sum > CFG["summary_sec"]:
                write_summary(R, extra)
                last_sum = now()
                log(f"sweep {sweep} prompt {pi} traj {R.traj} maxz {({a: zstats(R.cells[a])[1] for a in ARMS})} "
                    f"trim viol {R.trim_viol} / {R.trim_calls} errors {R.errors}")
        sweep += 1
    extra["pit_stop_reason"] = stop
    extra["sweeps_started"] = sweep
    tf.close()
    extra["gpu_mem_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    log(f"PIT stage stopped: {stop}; trajectories {R.traj}")
    STATE["status"] = "finished"
    write_summary(R, extra)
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
            except Exception:
                pass
            release_runtime("total wall-clock cap reached")
            os._exit(3)


def finalize():
    out = CFG["out"]
    tar = os.path.join(out, f"{TAG}_results.tar.gz")
    files = [f for f in ("summary.json", "trajectories.jsonl", f"{TAG}.log", "errors.log")
             if os.path.exists(os.path.join(out, f))]
    subprocess.run(["tar", "-czf", tar, "-C", out] + files, check=True)
    digest = sha256_file(tar)
    with open(tar + ".sha256", "w") as f:
        f.write(f"{digest}  {TAG}_results.tar.gz\n")
    log(f"results tarball {tar} sha256 {digest}")
    hub = os.path.expanduser("~/.cache/huggingface/hub")
    if os.path.isdir(hub):
        shutil.rmtree(hub, ignore_errors=True)
        log("deleted HF cache")
    open(os.path.join(out, "FINISHED"), "w").write(stamp() + "\n")


def wait_for_download(minutes=None):
    out = CFG["out"]
    ack = os.path.join(out, "ACK")
    until = now() + (CFG["wait_min"] if minutes is None else min(minutes, CFG["wait_min"])) * 60
    hhmm = datetime.datetime.fromtimestamp(until, datetime.timezone.utc).strftime("%H:%M")
    log(f"WAITING FOR DOWNLOAD until {hhmm}Z: pull {out}/{TAG}_results.tar.gz (+ .sha256), "
        f"then `colab stop -s q38a-w11` (or upload a file to {ack})")
    while now() < until and not os.path.exists(ack):
        time.sleep(20)
        print(f"[{TAG}] waiting for download/ACK, {int((until - now()) / 60)} min left", flush=True)


def main():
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
        R, _ = run()
        if SMOKE:
            return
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
