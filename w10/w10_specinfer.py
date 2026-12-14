#!/usr/bin/env python3
"""q38a W10 (ENRICH.md E1d): row 25 follow-up, Sequoia's own SpecInfer baseline (Tree/SpecInferTree.py) on the paper's
A100 pair (JackFram/llama-68m draft -> meta-llama/Llama-2-7b-hf target), Colab L4. Built from w9/w94_sequoia.py
(same engines, shims A11/A12, CNN prompts, PIT statistic and run-once handling); only the tree class, the tree and
the CUDA-graph capture list differ.

Authors' code at Infini-AI-Lab/Sequoia@0ff3ff71, sha256-checked: Engine/*, Tree/{SpecInferTree,Tree}.py, utils.py;
driver tests/test_specinfer.py (read, re-typed): simulation_fast L43-90 and setup L236-271 (graph_capture_list =
range(1, 129); residual graph; sampling_callables all None; sample gather indices as testbed).
Tree: the paper's SpecInfer baseline, "5x8 trees (5 independent sequences of length 8)" (§4.1, Table 1). The repo ships
no SpecInfer grow map, so the 5x8 tree is built here in the repo's grow-map format (roots / branches / Successors /
mask / depth / size), by the builder validated on the W6 mocks (w6/sequoia/check.py grow_map).
T 0.6, top_p 1.0, M 384 (as W9.4; the paper's Table 1 CNN row is T 0.6).
Arms, interleaved in a random order per (sweep, prompt):
  shipped  SpecInferTree as released.
  fix      SpecInferTree with the L229/L231 write order repaired (as w6/sequoia/specinfer_check.py): the bonus is
           drawn into a temporary at L229 and written to tokens[accept_length] after L231's gather.
  ar       control: testbed simulation_baseline (as W9.4), 16 tokens.
Statistic (A5, unchanged): first 16 committed tokens, randomised PIT vs softmax(target logits / 0.6) from one target
prefill; 10 u-bins x position groups {1,2,3-4,5-8,9-16}; label "bias visible at paper scale" iff max|z| >= 5 and
ar <= 3.5.

Run: `colab exec -s q38a-w10 -f w10/w10_specinfer.py --timeout 0`. Env W10_*. Local: `--mark-done`, W10_SMOKE=1.
"""
# BEGIN RUN_STATUS
RUN_STATUS_JSON = r'''{"done": true, "date": "2026-11-21", "results": "w10/results/exec.log (tarball lost: not pulled in the 45-min window; sha256 7bcf2636...)", "note": "4604 traj/arm, last logged at 4554: max|z| shipped 38.40, fix 2.39, ar 2.90; ~3.8 h L4"}'''
# END RUN_STATUS

import datetime
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import random
import shutil
import subprocess
import sys
import threading
import time
import traceback
import types

ENV = os.environ
SMOKE = ENV.get("W10_SMOKE", "0") == "1"
CFG = {
    "work_hours": float(ENV.get("W10_HOURS", "3.0")),
    "total_hours": float(ENV.get("W10_TOTAL_HOURS", "4.0")),
    "out": ENV.get("W10_OUT", "/tmp/q38a_w10_smoke" if SMOKE else "<runtime>/q38a_w10"),
    "work": ENV.get("W10_WORK", "/tmp/q38a_w10_smoke_work" if SMOKE else "<runtime>/q38a_w10_work"),
    "wait_min": float(ENV.get("W10_WAIT_MIN", "45")),
    "seed": int(ENV.get("W10_SEED", "20261121")),
    "summary_sec": 180.0,
    "pit_tokens": 16,
    "gpu": "L4",
    "smoke": SMOKE,
}
REPO_RAW = "https://raw.githubusercontent.com/Infini-AI-Lab/Sequoia/"
REPO_SHA = "0ff3ff71475ca148f2dfb7545e0de5caf5c67b39"
E3 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
FILES = {
    "Engine/__init__.py": E3,
    "Engine/Engine.py": "8ef9d12ee8453b1a201314f4c00d28611b2bfe1a08401c4051b07397b3317f2a",
    "Engine/Llama_KV.py": "c2bbe60d59f03ccb3337d3f6061c486f9d6145f3fa661a6599610c3822c33813",
    "Engine/Llama_model.py": "c080205ee277eb22e41f8e927ff8a846f9fc0aa845851964535699cd73e43113",
    "Engine/Llama_modules.py": "68d02d13ade88a9a168dced98d862b0390aac8e4c4335a5e74ad61c2cd4cb5ab",
    "Tree/__init__.py": E3,
    "Tree/SpecInferTree.py": "fb9c8bd5dcd8c32544642e9209598f187d3f07747aba40bac3da784300ee318e",
    "Tree/Tree.py": "f7eb3c446b262e81a8562dc873511c3096079aa15e0e3ddedd1a357f5ab765a1",
    "utils.py": "5d7091d83f2947f7425461e80e442f0cc70fe6c0f8981b129f869acfe5abd80f",
    "data_converter.py": "c5083c54e6e43f9b77a366a1b33f09b84e3bc54ddea59161f1f1a079fb2022b4",
    "tests/testbed.py": "b8beb47cf3cf66583e87b48282a048a8ad3f03301d54467bfddec5238e40292f",
    "tests/test_specinfer.py": "5a808a0fa7e30a6f2d6cab219f85c040a0f40f0ca57ba78e288f056819f79859",
}
GROWMAP = "built here: SpecInfer 5x8 (5 independent chains of 8)"
DRAFT = ("JackFram/llama-68m", "9de84537b6aa98de634ad0fbb1608e9d6a019355")
TARGET = ("meta-llama/Llama-2-7b-hf", "01c7f73d771dfac7d292323805ebc428287df4f9")
CNN = ("abisee/cnn_dailymail", "96df5e686bee6baa90b8bee7c28b81fa3fa6223d")
TEMP, TOP_P, M = 0.6, 1.0, 384
L229 = "                self.tokens[accept_length] = residual.multinomial(num_samples=1, replacement=True)"
L231 = "        self.tokens[:accept_length] = self.tokens[accept_list]"
POS_GROUPS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16)]
N_BINS = 10
ARMS = ("shipped", "fix", "ar")
TAG = "w10"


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
    log("run-once: COULD NOT RELEASE THE RUNTIME. Run `colab stop -s q38a-w10` now.")


def guard():
    st = json.loads(RUN_STATUS_JSON)
    if not st.get("done"):
        print("run-once guard: OK to run (RUN_STATUS done=false)", flush=True)
        return
    msg = (f"Already completed {st.get('date', '?')}; results: {st.get('results', '?')}. Not re-running. "
           "To re-run on purpose, set done=false in w10/RUN_STATUS_w10.json and in this script's RUN_STATUS block.")
    print(msg, flush=True)
    release_runtime("run already complete")
    raise SystemExit(msg)


def mark_done_local(results, note):
    me = pathlib.Path(__file__).resolve()
    status = {"done": True, "date": datetime.date.today().isoformat(), "results": results, "note": note}
    src = me.read_text()
    a, b = src.index("# BEGIN RUN_STATUS\n"), src.index("# END RUN_STATUS\n")
    me.write_text(src[:a] + "# BEGIN RUN_STATUS\nRUN_STATUS_JSON = r'''" + json.dumps(status) + "'''\n" + src[b:])
    (me.parent / "RUN_STATUS_w10.json").write_text(json.dumps(status, indent=1) + "\n")
    print("marked DONE:", me, me.parent / "RUN_STATUS_w10.json")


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
    """HF_TOKEN from the Colab secret (never printed). userdata.get runs in a thread with a timeout so a missing
    frontend consent fails fast instead of hanging."""
    if ENV.get("HF_TOKEN"):
        return "env"
    # A12: Colab secrets are unreadable from a CLI exec, so the token file is uploaded to the HF cache path.
    up = "<runtime>/hf_token_upload"
    if os.path.exists(up):
        import shutil
        dst = os.path.expanduser("~/.cache/huggingface/token")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(up, dst)
        os.chmod(dst, 0o600)
    # Read the file directly: importing huggingface_hub here, before the pip step, leaves stale modules (run 2).
    try:
        with open(os.path.expanduser("~/.cache/huggingface/token")) as f:
            t = f.read().strip()
    except Exception:
        t = None
    if t:
        os.environ["HF_TOKEN"] = t
        return "hf-token-file"
    box = {}

    def get():
        try:
            from google.colab import userdata
            box["t"] = userdata.get("HF_TOKEN")
        except Exception as e:
            box["e"] = repr(e)[:200]
    th = threading.Thread(target=get, daemon=True)
    th.start()
    th.join(90)
    if box.get("t"):
        os.environ["HF_TOKEN"] = box["t"]
        return "colab-secret"
    raise SystemExit(f"no HF token: Colab secret HF_TOKEN not readable ({box.get('e', 'timeout')})")


def check_llama_access():
    import urllib.request
    req = urllib.request.Request(f"https://huggingface.co/{TARGET[0]}/resolve/{TARGET[1]}/config.json",
                                 headers={"Authorization": "Bearer " + os.environ["HF_TOKEN"]})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            code = r.status
    except Exception as e:
        code = getattr(e, "code", repr(e)[:80])
    log(f"Llama-2 access check: HTTP {code}")
    if code != 200:
        raise SystemExit(f"Llama-2 access check failed: {code}")


def install_deps():
    sh([sys.executable, "-m", "pip", "install", "-q", "transformers==4.55.4", "accelerate==1.9.0", "hf_transfer",
        "sentencepiece", "protobuf"])


def fetch_repo():
    root = os.path.join(CFG["work"], "sequoia")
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


def apply_shims(torch):
    """Shim (1): transformers 4.36.2 apply_rotary_pos_emb (cos/sin indexed by position_ids), ACT2FN re-export."""
    import transformers.models.llama.modeling_llama as ml

    # A12 shim (4): torch 2.x mem-efficient SDPA rejects a misaligned attn_mask pointer, and SpecTree passes a
    # column-offset view of full_attn_mask. A contiguous copy holds the same values, so the math is unchanged.
    F = torch.nn.functional
    if not getattr(F.scaled_dot_product_attention, "_q38a", False):
        _sdpa = F.scaled_dot_product_attention

        def sdpa(q, k, v, attn_mask=None, *a, **kw):
            if attn_mask is not None and not attn_mask.is_contiguous():
                attn_mask = attn_mask.contiguous()
            return _sdpa(q, k, v, attn_mask, *a, **kw)
        sdpa._q38a = True
        F.scaled_dot_product_attention = sdpa

    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)

    def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):  # transformers 4.36.2 body
        # A12: HF 4.55's own LlamaAttention (used by the preflight reference model) calls this name with cos/sin
        # already gathered and no position_ids; keep its semantics on that path.
        if position_ids is not None:
            cos, sin = cos[position_ids], sin[position_ids]
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        q_embed = (q * cos) + (rotate_half(q) * sin)
        k_embed = (k * cos) + (rotate_half(k) * sin)
        return q_embed, k_embed
    ml.apply_rotary_pos_emb = apply_rotary_pos_emb
    if not hasattr(ml, "ACT2FN"):
        from transformers.activations import ACT2FN
        ml.ACT2FN = ACT2FN


def fix_rotary(model, torch):
    """Shim (2): recompute each LlamaRotaryEmbedding_FI's non-persistent buffers with its own __init__ code."""
    n = 0
    for mod in model.modules():
        if type(mod).__name__ == "LlamaRotaryEmbedding_FI":
            dev = next(model.parameters()).device
            inv = 1.0 / (mod.base ** (torch.arange(0, mod.dim, 2).float().to(dev) / mod.dim))
            mod.register_buffer("inv_freq", inv, persistent=False)
            mod._set_cos_sin_cache(seq_len=mod.max_position_embeddings, device=dev, dtype=torch.get_default_dtype())
            n += 1
    return n


def load_specinfer_variants(root):
    import importlib
    shipped = importlib.import_module("Tree.SpecInferTree")
    src = open(os.path.join(root, "Tree/SpecInferTree.py")).read().split("\n")
    if src[228] != L229 or src[230] != L231:
        raise SystemExit("SpecInferTree L229/L231 text differs from the pin")
    src[228] = "                _bonus = residual.multinomial(num_samples=1, replacement=True)"
    src[230] = L231 + "\n        if not terminal: self.tokens[accept_length] = _bonus"
    mod = types.ModuleType("Tree.SpecInferTree_fix")
    mod.__package__ = "Tree"
    mod.__file__ = os.path.join(root, "Tree/SpecInferTree_fix(virtual).py")
    exec(compile("\n".join(src), "SpecInferTree_fix(L229/L231 reordered)", "exec"), mod.__dict__)
    return shipped.SpecInferTree, mod.SpecInferTree


def specinfer_grow_map(torch, width=5, depth=8):
    """k independent sequences of length L in the repo's grow-map format (BFS numbering, root 0); the builder of
    w6/sequoia/check.py grow_map, which the W6 mocks validated against the tree mask / KV glue."""
    children, nid, tips = {}, 1, []
    children[0] = list(range(1, width + 1)); tips = list(range(1, width + 1)); nid = width + 1
    for _ in range(depth - 1):
        nxt = []
        for t in tips:
            children[t] = [nid]; nxt.append(nid); nid += 1
        tips = nxt
    size = 1 + sum(len(v) for v in children.values())
    par = {k: p for p, ks in children.items() for k in ks}
    mask = torch.zeros(size, size)
    depth_l = [0] * size
    for n in range(size):
        a = n
        while True:
            mask[n, a] = 1
            if a == 0:
                break
            a = par[a]
        depth_l[n] = int(mask[n].sum()) - 1
    levels = [[0]]
    while True:
        nx = [k for n in levels[-1] for k in children.get(n, [])]
        if not nx:
            break
        levels.append(nx)
    roots, branches = [], []
    for lv in levels[:-1]:
        r = [n for n in lv if children.get(n)]
        roots.append(r)
        branches.append([len(children[n]) for n in r])
    roots.append(levels[-1])
    return {"roots": roots, "branches": branches, "Successors": [children.get(n, []) for n in range(size)],
            "mask": mask, "size": size, "depth": torch.tensor(depth_l)}


def cnn_prompts(tokenizer):
    """data_converter.convert_cnn_dataset L20-26 with the dataset id shim, then testbed L225-241 + L61-64."""
    from datasets import load_dataset
    dataset = load_dataset(CNN[0], "1.0.0", split="test[0:2000]", revision=CNN[1])

    def tokenize_function(examples):
        return tokenizer(examples["article"], return_tensors='pt', max_length=256, padding=True, truncation=True)
    dataset = dataset.map(tokenize_function, batched=True, remove_columns=['article'])
    dataset.set_format(type='torch', columns=['input_ids', 'attention_mask'])
    random.seed(17)                       # testbed setup_seed(17) seeds `random` before L227's shuffle
    eval_list = list(range(200, 2000))
    random.shuffle(eval_list)
    sel = dataset.select(eval_list[0:200])
    prompts, skipped = [], 0
    for row in sel:
        ids = row["input_ids"][:128]
        # DataCollatorForLanguageModeling sets labels to -100 where input_ids == pad (= eos = 2); testbed L64
        # terminates at once if labels[0][-1] == -100. Only input_ids reach SpecTree (attention_mask unused).
        if int(ids[-1]) == tokenizer.pad_token_id:
            skipped += 1
            continue
        prompts.append(ids.clone())
    return prompts, skipped


class Rec:
    def __init__(self):
        self.cells = {a: [[0] * N_BINS for _ in POS_GROUPS] for a in ARMS}
        self.traj = {a: 0 for a in ARMS}
        self.steps = {a: 0 for a in ARMS}
        self.gen_tokens = {a: 0 for a in ARMS}
        self.seconds = {a: 0.0 for a in ARMS}
        self.zero_px = {a: 0 for a in ARMS}
        self.eos_cut = {a: 0 for a in ARMS}
        self.dup_adjacent = {a: 0 for a in ARMS}
        self.errors = 0


STATE = {"status": "starting", "t_start": now()}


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
    s = {"schema": "q38a-w10-summary-v1", "written": stamp(), "status": STATE["status"],
         "elapsed_h": round((now() - STATE["t_start"]) / 3600, 4), "config": CFG,
         "pins": {"repo": REPO_SHA, "draft": DRAFT, "target": TARGET, "cnn": CNN, "growmap": GROWMAP},
         "authors_config": {"T": TEMP, "P": TOP_P, "M": M, "dtype": "float16"}, "pos_groups": POS_GROUPS}
    s.update(extra)
    if R is not None:
        res = {}
        for a in ARMS:
            zs, mx = zstats(R.cells[a])
            res[a] = {"trajectories": R.traj[a], "cells": R.cells[a], "n_by_group": [sum(r) for r in R.cells[a]],
                      "z": zs, "max_abs_z": mx,
                      "tokens_per_target_step": round(R.gen_tokens[a] / R.steps[a], 4) if R.steps[a] else None,
                      "seconds_per_token": round(R.seconds[a] / R.gen_tokens[a], 5) if R.gen_tokens[a] else None,
                      "zero_px": R.zero_px[a], "eos_cut": R.eos_cut[a], "dup_adjacent": R.dup_adjacent[a]}
        c = res["ar"]["max_abs_z"]
        res["label_preview"] = {a: ("bias visible at paper scale" if res[a]["max_abs_z"] >= 5 and c <= 3.5
                                    else "not resolvable at this N") for a in ("shipped", "fix")}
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
    import numpy as np
    import torch
    import transformers
    from torch.nn.functional import softmax
    extra["versions"] = {"python": sys.version.split()[0], "torch": torch.__version__,
                         "transformers": transformers.__version__}
    if transformers.__version__ != "4.55.4":
        raise SystemExit(f"transformers {transformers.__version__} != 4.55.4 (restart the kernel)")
    root = fetch_repo()
    sys.path.insert(0, root)
    apply_shims(torch)
    from Engine.Engine import GraphInferenceEngine, GraphInferenceEngineTG
    from utils import get_sampling_logits, _make_causal_mask, cuda_graph_for_residual, \
        cuda_graph_for_sampling_without_replacement
    SpecShipped, SpecFix = load_specinfer_variants(root)

    t = now()
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from huggingface_hub import snapshot_download
    dpath = snapshot_download(DRAFT[0], revision=DRAFT[1], allow_patterns=["*.json", "*.bin", "*.model"],
                              ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state.pth", "training_args.bin"])
    tpath = snapshot_download(TARGET[0], revision=TARGET[1],
                              allow_patterns=["*.json", "*.safetensors", "tokenizer.model"])
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tpath, use_fast=False)   # testbed L223-224
    tokenizer.pad_token = tokenizer.eos_token
    prompts, skipped = cnn_prompts(tokenizer)
    extra["n_prompts"], extra["prompts_skipped"] = len(prompts), skipped
    pid_hash = hashlib.sha256(json.dumps([p.tolist() for p in prompts]).encode()).hexdigest()
    extra["prompt_ids_sha256"] = pid_hash
    with open(os.path.join(CFG["out"], "prompts.json"), "w") as f:
        json.dump([p.tolist() for p in prompts], f)
    log(f"{len(prompts)} CNN prompts ({skipped} skipped as too short), ids sha256 {pid_hash[:16]}")

    draft_model = GraphInferenceEngine(max_length=M, model_name_or_path=dpath, dtype=torch.float16, device="cuda:0")
    target_model = GraphInferenceEngineTG(max_length=M, model_name_or_path=tpath, dtype=torch.float16,
                                          device="cuda:0")
    extra["rotary_fixed"] = [fix_rotary(draft_model.engine.model, torch), fix_rotary(target_model.engine.model, torch)]
    extra["stages"]["load_s"] = round(now() - t)
    extra["gpu_mem_after_load_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)

    # testbed L256-285, verbatim logic
    residual_graph = cuda_graph_for_residual()
    grow_map = specinfer_grow_map(torch, 5, 8)                        # paper §4.1: SpecInfer 5x8
    tree_size = grow_map["size"]
    idx_lists = grow_map["roots"]
    branch_lists = grow_map['branches']
    draft_step = len(grow_map["roots"])
    graph_capture_list = list(range(1, 129))                           # test_specinfer.py L249
    draft_model.initialize_cuda_graph(graph_capture_list)
    sampling_callables = {}
    sample_gather_indices = {}
    for i in range(draft_step - 1):                                    # test_specinfer.py L259-271
        sampling_callables[i] = None
    for i in range(draft_step - 1):
        ith_gather_list = []
        max_num_samples = max(branch_lists[i])
        for j, branch in enumerate(branch_lists[i]):
            branch_index = torch.arange(branch, device="cuda:0", dtype=torch.long)
            branch_index = branch_index + j * max_num_samples
            ith_gather_list.append(branch_index)
        sample_gather_indices[i] = torch.cat(ith_gather_list)
    extra["tree"] = {"size": tree_size, "draft_step": draft_step, "branches": [sum(b) for b in branch_lists]}

    dtype = torch.float16
    attn_mask = torch.full((M, M), torch.finfo(dtype).min, dtype=dtype, device='cuda:0')
    sequence = torch.tensor(list(range(M)), device='cuda:0').long().unsqueeze(-1)
    new_tokens_buffer = torch.zeros(M).long().to('cuda:0')
    parents_buffer = torch.zeros(M).long().to('cuda:0')
    position_ids_buf = torch.zeros(M).long().to('cuda:0')
    causal = _make_causal_mask((M, M), target_model.engine.dtype, 'cuda:0')
    ar_pos = torch.arange(M).to('cuda:0').unsqueeze(0)
    ar_store = torch.arange(M).to('cuda:0')

    @torch.no_grad()
    def prefill_logits(engine, ids):
        L = ids.shape[0]
        engine.clear_kv()
        out = engine.inference(input_ids=ids.unsqueeze(0).to('cuda:0'), storage_ids=ar_store[:L],
                               position_ids=ar_pos[..., :L],
                               # A12: the draft (FI) engine attends over the full M-wide cache; TG slices to kv_len.
                               attn_mask=causal[:L, :(M if engine is draft_model else L)][None, None, :, :])
        engine.clear_kv()
        return out[0]

    # Preflight: draft engine vs HF LlamaForCausalLM on prompt 0; target NLL on prompt 0.
    from transformers import LlamaForCausalLM
    hf_d = LlamaForCausalLM.from_pretrained(dpath, torch_dtype=torch.float16).to("cuda:0").eval()
    with torch.no_grad():
        ref = hf_d(prompts[0].unsqueeze(0).to("cuda:0")).logits[0].float()
    eng = prefill_logits(draft_model, prompts[0]).float()
    dmax = float((ref - eng).abs().max())
    del hf_d
    torch.cuda.empty_cache()
    tl = prefill_logits(target_model, prompts[0]).double()
    nll = float(-torch.log_softmax(tl[:-1], -1).gather(1, prompts[0][1:].to('cuda:0').unsqueeze(1)).mean())
    extra["preflight"] = {"draft_engine_vs_hf_max_abs_logit_diff": round(dmax, 4), "target_prompt0_nll": round(nll, 3)}
    log(f"preflight: draft engine vs HF max |dlogit| {dmax:.4f}; target prompt-0 NLL {nll:.3f} nats/token")
    if not (dmax < 0.5 and nll < 4.0):
        raise SystemExit(f"preflight failed: dmax {dmax}, nll {nll}")
    write_summary(None, extra)

    torch.manual_seed(CFG["seed"])
    torch.cuda.manual_seed_all(CFG["seed"])
    rng = np.random.default_rng(CFG["seed"] + 1)
    R = Rec()
    STATE["R"] = R
    STATE["status"] = "running"
    tf = open(os.path.join(CFG["out"], "trajectories.jsonl"), "a")
    NT = CFG["pit_tokens"]

    def gen_tree(cls, prompt):
        """testbed simulation_fast L60-93 for one prompt, stopping after NT committed tokens."""
        input_ids = prompt.unsqueeze(0).to('cuda:0')
        P0 = input_ids.shape[1]
        terminate = False
        attn_mask.fill_(torch.finfo(dtype).min)
        spectree = cls(prefix=input_ids.squeeze(0), device='cuda:0', temperature=TEMP, top_p=TOP_P,
                       draft_kv_len=0, target_kv_len=0, draft_model_engine=draft_model,
                       target_model_engine=target_model, max_length=M, max_target_seq=M, grow_map=grow_map,
                       attn_mask=attn_mask, sequence=sequence, new_tokens_buffer=new_tokens_buffer,
                       parents_buffer=parents_buffer, position_ids=position_ids_buf,
                       residual_graph=residual_graph, sampling_callables=sampling_callables,
                       sample_gather_indices=sample_gather_indices)
        steps = 0
        while input_ids.shape[1] < P0 + NT and terminate is False:
            spectree.construct_grow_map()
            valid_tokens, draft_kv_len, target_kv_len, terminate = spectree.verify()
            steps += 1
            input_ids = valid_tokens.unsqueeze(0)
            if (input_ids[0][-1] == 2) or (input_ids[0][-1] == 0):
                terminate = True
        draft_model.clear_kv()
        target_model.clear_kv()
        return input_ids[0, P0:P0 + NT].tolist(), steps

    def gen_ar(prompt):
        """testbed simulation_baseline L105-136 for one prompt, NT tokens."""
        input_ids = prompt.unsqueeze(0).to('cuda:0')
        start_length = input_ids.shape[1]
        toks = []
        inner = 0
        target_model.clear_kv()
        while inner < NT:
            if inner == 0:
                logits = target_model.inference(input_ids=input_ids, storage_ids=ar_store[:start_length],
                                                position_ids=ar_pos[..., :start_length],
                                                attn_mask=causal[:start_length, :start_length][None, None, :, :])[0][-1]
            else:
                logits = target_model.inference(
                    input_ids=input_ids, storage_ids=ar_store[start_length + inner - 1: start_length + inner],
                    position_ids=ar_pos[..., start_length + inner - 1: start_length + inner],
                    attn_mask=causal[start_length + inner - 1: start_length + inner,
                                     :start_length + inner][None, None, :, :])[0][-1]
            logits = get_sampling_logits(logits=logits, top_p=TOP_P, T=TEMP)
            p = softmax(logits / TEMP, dim=-1)
            new_token = p.multinomial(num_samples=1).unsqueeze(0)
            input_ids = new_token
            toks.append(int(new_token))
            inner += 1
            if int(new_token) == 2:
                break
        target_model.clear_kv()
        return toks, len(toks)

    def one(arm, pi, sweep):
        prompt = prompts[pi]
        torch.cuda.synchronize()
        t0 = now()
        if arm == "ar":
            toks, steps = gen_ar(prompt)
        else:
            toks, steps = gen_tree(SpecShipped if arm == "shipped" else SpecFix, prompt)
        torch.cuda.synchronize()
        dt = now() - t0
        n = len(toks)
        for k, x in enumerate(toks):
            if x in (0, 2):
                n = k + 1
                R.eos_cut[arm] += 1
                break
        toks = toks[:n]
        R.dup_adjacent[arm] += sum(1 for a, b in zip(toks, toks[1:]) if a == b)
        full = torch.cat((prompt, torch.tensor(toks, dtype=prompt.dtype)))
        P0 = prompt.shape[0]
        lg = prefill_logits(target_model, full)[P0 - 1:P0 - 1 + n, :].double()
        P = torch.softmax(lg / TEMP, dim=-1).cpu().numpy()
        rec = {"arm": arm, "prompt": pi, "sweep": sweep, "tok": toks, "F": [], "px": [], "U": [], "steps": steps,
               "sec": round(dt, 4)}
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
        tf.write(json.dumps(rec) + "\n")
        tf.flush()
        os.fsync(tf.fileno())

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
                    draft_model.clear_kv()
                    target_model.clear_kv()
                    torch.cuda.empty_cache()
                    if consec_err >= 5:
                        raise
            if now() - last_sum > CFG["summary_sec"]:
                write_summary(R, extra)
                last_sum = now()
                log(f"sweep {sweep} prompt {pi} traj {R.traj} maxz {({a: zstats(R.cells[a])[1] for a in ARMS})} "
                    f"errors {R.errors}")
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
    files = [f for f in ("summary.json", "trajectories.jsonl", "prompts.json", f"{TAG}.log", "errors.log")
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
        f"then `colab stop -s q38a-w10` (or upload a file to {ack})")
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
