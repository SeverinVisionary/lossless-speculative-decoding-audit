#!/usr/bin/env python3
"""q38a C1 (CONFIRM_PLAN.md, row 25): confirmatory rerun of W9.4 (Sequoia SpecTree, authors' A100 CNN 68m->7b
stochastic tree) and W10 (Sequoia's own SpecInferTree, 5x8) in ONE Colab L4 runtime, fresh seeds, fixed N.

Harness: w9/w94_sequoia.py and w10/w10_specinfer.py, unchanged in engines, shims (A11/A12), pins, CNN prompts, the
generation loops (testbed simulation_fast / simulation_baseline, 16 committed tokens, EOS 0/2 cut inclusive), the
L222/L224 (SpecTree) and L229/L231 (SpecInferTree) write-order repairs, the PIT and run-once handling. The only
engine-side merge: the draft engine's CUDA graphs are captured for W9.4's list first, then W10's range(1, 129)
(Engine.initialize_cuda_graph skips seqlens already captured), so each tree finds the same graphs it had.
Pair: JackFram/llama-68m -> meta-llama/Llama-2-7b-hf, T 0.6, top_p 1.0, M 384, fp16.

Arms per tree (tree in {sequoia, specinfer}): shipped (as released), fix (write order repaired; also the
matched-shape exact control), ar (testbed simulation_baseline). The six (tree, arm) cells run interleaved in a fresh
random order per prompt, so a time box cuts every arm at the same N.

Prereg (CONFIRM_PLAN.md common rules, binding):
  fixed N per arm per tree (C1_N, default 4,000: the 5,000 of the prereg would cost ~14 CU, over the 12 CU target, so
  N is reduced symmetrically; see README). No interim looks: progress lines and partial dumps carry counts and
  elapsed time only, never z or any statistic. Statistics are computed once, at the end (or offline with
  `--analyse`).
  PRIMARY: adjacent-duplicate rate over the first 16 committed tokens, i.e. per trajectory the count of j in 1..15
  with t_j == t_{j+1} over its len-1 adjacent pairs; two-proportion z (pooled) over all pairs, shipped vs ar, per
  tree. Control: fix vs ar, same z. Label per tree: VOID if |z_fix-ar| > 3; else CONFIRMED if |z_shipped-ar| >= 4;
  else NOT CONFIRMED.
  SECONDARY: A5 max|z| (randomised PIT vs softmax(target logits / 0.6) from one target prefill; 10 u-bins x position
  groups {1,2,3-4,5-8,9-16}).
  Stored per trajectory (trajectories.jsonl.gz): tree, arm, prompt id, sweep, ordinal, seeds, the <= 16 emitted
  tokens, and per token F, p(x), U and the PIT u.
Seeds: torch is seeded once with C1_SEED (as the harness); each trajectory's PIT U values come from
numpy default_rng(SeedSequence([C1_SEED, ord])), recorded as "seed": [C1_SEED, ord].

Off-runtime copies: every C1_PARTIAL_MIN (15) minutes the JSONL (gzip) + a counts-only progress.json + logs are
written atomically to <out>/partial/; at the end the results tarball (+ .sha256) and summary.json go there too.
Then the line `WAITING FOR DOWNLOAD until HH:MM` (UTC) is printed and the runtime waits >= 45 min before release.

Run: see confirm/c1/README.md. Local: C1_SMOKE=1 (mock engines on CPU, end to end), `--mark-done`,
`--analyse <trajectories.jsonl[.gz]>`.
"""
# BEGIN RUN_STATUS
RUN_STATUS_JSON = r'''{"done": true, "date": "2026-11-24", "results": "confirm/c1/results/c1_results.tar.gz (sha256 d5cb71a57542dd63\u2026)", "note": "CONFIRMED both trees: Sequoia Welch z 19.11 (control 1.24), SpecInfer 24.43 (control 0.73); N 4000/arm/tree; runtime stopped 01:43Z"}'''
# END RUN_STATUS

import datetime
import gzip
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
SMOKE = ENV.get("C1_SMOKE", "0") == "1"
TAG = "c1"
SESSION = "q38a-c1"
CFG = {
    "n_per_arm": int(ENV.get("C1_N", "60" if SMOKE else "4000")),
    "work_hours": float(ENV.get("C1_HOURS", "0.05" if SMOKE else "5.4")),
    "total_hours": float(ENV.get("C1_TOTAL_HOURS", "0.2" if SMOKE else "6.45")),
    "out": ENV.get("C1_OUT", "/tmp/q38a_c1_smoke" if SMOKE else "<runtime>/q38a_c1"),
    "work": ENV.get("C1_WORK", "/tmp/q38a_c1_smoke_work" if SMOKE else "<runtime>/q38a_c1_work"),
    "wait_min": float(ENV.get("C1_WAIT_MIN", "0.05" if SMOKE else "45")),
    "partial_sec": 60.0 * float(ENV.get("C1_PARTIAL_MIN", "0.02" if SMOKE else "15")),
    "progress_sec": 2.0 if SMOKE else 180.0,
    "seed": int(ENV.get("C1_SEED", "20261124")),
    "pit_tokens": 16,
    "gpu": "L4",
    "smoke": SMOKE,
    "smoke_fetch": ENV.get("C1_SMOKE_FETCH", "1") == "1",
}
if not SMOKE and CFG["wait_min"] < 45:
    raise SystemExit("C1_WAIT_MIN must be >= 45 on a real run (CONFIRM_PLAN / run-once rule)")

REPO_RAW = "https://raw.githubusercontent.com/Infini-AI-Lab/Sequoia/"
REPO_SHA = "0ff3ff71475ca148f2dfb7545e0de5caf5c67b39"
E3 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
FILES = {   # union of the w94 and w10 pins
    "Engine/__init__.py": E3,
    "Engine/Engine.py": "8ef9d12ee8453b1a201314f4c00d28611b2bfe1a08401c4051b07397b3317f2a",
    "Engine/Llama_KV.py": "c2bbe60d59f03ccb3337d3f6061c486f9d6145f3fa661a6599610c3822c33813",
    "Engine/Llama_model.py": "c080205ee277eb22e41f8e927ff8a846f9fc0aa845851964535699cd73e43113",
    "Engine/Llama_modules.py": "68d02d13ade88a9a168dced98d862b0390aac8e4c4335a5e74ad61c2cd4cb5ab",
    "Tree/__init__.py": E3,
    "Tree/SpecTree.py": "ff7318d88785bed478e8f21b1415ebcd25399df3c66aa499343fca2854342174",
    "Tree/SpecInferTree.py": "fb9c8bd5dcd8c32544642e9209598f187d3f07747aba40bac3da784300ee318e",
    "Tree/Tree.py": "f7eb3c446b262e81a8562dc873511c3096079aa15e0e3ddedd1a357f5ab765a1",
    "utils.py": "5d7091d83f2947f7425461e80e442f0cc70fe6c0f8981b129f869acfe5abd80f",
    "data_converter.py": "c5083c54e6e43f9b77a366a1b33f09b84e3bc54ddea59161f1f1a079fb2022b4",
    "tests/testbed.py": "b8beb47cf3cf66583e87b48282a048a8ad3f03301d54467bfddec5238e40292f",
    "tests/test_specinfer.py": "5a808a0fa7e30a6f2d6cab219f85c040a0f40f0ca57ba78e288f056819f79859",
    "A100_growmaps/68m_7b/growmaps/A100-CNN-68m-7b-stochastic.pt":
        "05c3f149adb3c85bcf4f1ea277f541a2d9632c2a1043cd549a8ef7a7771e9413",
}
GROWMAP_SEQUOIA = "A100_growmaps/68m_7b/growmaps/A100-CNN-68m-7b-stochastic.pt"
GROWMAP_SPECINFER = "built here: SpecInfer 5x8 (5 independent chains of 8), as w10"
DRAFT = ("JackFram/llama-68m", "9de84537b6aa98de634ad0fbb1608e9d6a019355")
TARGET = ("meta-llama/Llama-2-7b-hf", "01c7f73d771dfac7d292323805ebc428287df4f9")
CNN = ("abisee/cnn_dailymail", "96df5e686bee6baa90b8bee7c28b81fa3fa6223d")
TEMP, TOP_P, M = 0.6, 1.0, 384
BONUS = "                self.tokens[accept_length] = residual.multinomial(num_samples=1, replacement=True)"
GATHER = "        self.tokens[:accept_length] = self.tokens[accept_list]"
PATCH_LINES = {"sequoia": ("Tree/SpecTree.py", "SpecTree", 221, 223),          # L222 / L224 (0-based 221 / 223)
               "specinfer": ("Tree/SpecInferTree.py", "SpecInferTree", 228, 230)}  # L229 / L231
POS_GROUPS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16)]
N_BINS = 10
TREES = ("sequoia", "specinfer")
ARMS = ("shipped", "fix", "ar")
CELLS = [(t, a) for t in TREES for a in ARMS]
Z_CONFIRM, Z_CONTROL = 4.0, 3.0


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
           "To re-run on purpose, set done=false in confirm/c1/RUN_STATUS_c1.json and in this script's "
           "RUN_STATUS block.")
    print(msg, flush=True)
    release_runtime("run already complete")
    raise SystemExit(msg)


def mark_done_local(results, note):
    me = pathlib.Path(__file__).resolve()
    status = {"done": True, "date": datetime.date.today().isoformat(), "results": results, "note": note}
    src = me.read_text()
    a, b = src.index("# BEGIN RUN_STATUS\n"), src.index("# END RUN_STATUS\n")
    me.write_text(src[:a] + "# BEGIN RUN_STATUS\nRUN_STATUS_JSON = r'''" + json.dumps(status) + "'''\n" + src[b:])
    (me.parent / "RUN_STATUS_c1.json").write_text(json.dumps(status, indent=1) + "\n")
    print("marked DONE:", me, me.parent / "RUN_STATUS_c1.json")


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
    """As w94/w10: HF token from the uploaded token file (never printed), else env, else Colab secret."""
    if ENV.get("HF_TOKEN"):
        return "env"
    # A12: Colab secrets are unreadable from a CLI exec, so the token file is uploaded to the HF cache path.
    up = "<runtime>/hf_token_upload"
    if os.path.exists(up):
        dst = os.path.expanduser("~/.cache/huggingface/token")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(up, dst)
        os.chmod(dst, 0o600)
    # Read the file directly: importing huggingface_hub here, before the pip step, leaves stale modules (W9.4 run 2).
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
    raise SystemExit(f"no HF token: upload ~/.cache/huggingface/token as <runtime>/hf_token_upload "
                     f"({box.get('e', 'timeout')})")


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


def fix_source(root, tree):
    """The w94 / w10 one-line reorder, as source text: bonus drawn into a temporary, written after the gather."""
    rel, _, ib, ig = PATCH_LINES[tree]
    src = open(os.path.join(root, rel)).read().split("\n")
    if src[ib] != BONUS or src[ig] != GATHER:
        raise SystemExit(f"{rel} L{ib + 1}/L{ig + 1} text differs from the pin")
    src[ib] = "                _bonus = residual.multinomial(num_samples=1, replacement=True)"
    src[ig] = GATHER + "\n        if not terminal: self.tokens[accept_length] = _bonus"
    return "\n".join(src)


def load_variants(root, tree):
    import importlib
    rel, cls, ib, ig = PATCH_LINES[tree]
    shipped = importlib.import_module("Tree." + cls)
    mod = types.ModuleType(f"Tree.{cls}_fix")
    mod.__package__ = "Tree"
    mod.__file__ = os.path.join(root, f"Tree/{cls}_fix(virtual).py")
    exec(compile(fix_source(root, tree), f"{cls}_fix(L{ib + 1}/L{ig + 1} reordered)", "exec"), mod.__dict__)
    return getattr(shipped, cls), getattr(mod, cls)


def apply_shims(torch):
    """w94/w10 shims (1) and (4): transformers 4.36.2 apply_rotary_pos_emb, ACT2FN re-export, contiguous SDPA mask."""
    import transformers.models.llama.modeling_llama as ml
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


def specinfer_grow_map(torch, width=5, depth=8):
    """w10's builder (w6/sequoia/check.py grow_map): k independent sequences of length L, repo grow-map format."""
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
        if int(ids[-1]) == tokenizer.pad_token_id:
            skipped += 1
            continue
        prompts.append(ids.clone())
    return prompts, skipped


# ----------------------------------------------------------------------------------------------------------------
# Backends: gen(tree, arm, pi) -> (tokens, target steps); probs(pi, tokens) -> float64 [n, V] target law per token.

def build_real_backend(extra):
    import numpy as np
    import torch
    import transformers
    from torch.nn.functional import softmax
    extra["versions"] = {"python": sys.version.split()[0], "torch": torch.__version__,
                         "transformers": transformers.__version__, "numpy": np.__version__}
    if transformers.__version__ != "4.55.4":
        raise SystemExit(f"transformers {transformers.__version__} != 4.55.4 (restart the kernel)")
    root = fetch_repo()
    sys.path.insert(0, root)
    apply_shims(torch)
    from Engine.Engine import GraphInferenceEngine, GraphInferenceEngineTG
    from utils import get_sampling_logits, _make_causal_mask, cuda_graph_for_residual, \
        cuda_graph_for_sampling_without_replacement
    classes = {tr: load_variants(root, tr) for tr in TREES}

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
    plist = [p.tolist() for p in prompts]
    extra["prompt_ids_sha256"] = hashlib.sha256(json.dumps(plist).encode()).hexdigest()
    with open(os.path.join(CFG["out"], "prompts.json"), "w") as f:
        json.dump(plist, f)
    log(f"{len(prompts)} CNN prompts ({skipped} skipped), ids sha256 {extra['prompt_ids_sha256'][:16]} "
        "(W9.4/W10: dda39ae1e8a6b291)")

    draft_model = GraphInferenceEngine(max_length=M, model_name_or_path=dpath, dtype=torch.float16, device="cuda:0")
    target_model = GraphInferenceEngineTG(max_length=M, model_name_or_path=tpath, dtype=torch.float16,
                                          device="cuda:0")
    extra["rotary_fixed"] = [fix_rotary(draft_model.engine.model, torch), fix_rotary(target_model.engine.model, torch)]
    extra["stages"]["load_s"] = round(now() - t)
    extra["gpu_mem_after_load_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)

    residual_graph = cuda_graph_for_residual()

    def gather_indices(branch_lists, draft_step):
        out = {}
        for i in range(draft_step - 1):
            ith_gather_list = []
            max_num_samples = max(branch_lists[i])
            for j, branch in enumerate(branch_lists[i]):
                branch_index = torch.arange(branch, device="cuda:0", dtype=torch.long)
                branch_index = branch_index + j * max_num_samples
                ith_gather_list.append(branch_index)
            out[i] = torch.cat(ith_gather_list)
        return out

    trees, extra["tree"] = {}, {}
    # W9.4 (testbed L256-285): authors' growmap; capture list = per-step widths + 1; graph samplers.
    gm = torch.load(os.path.join(root, GROWMAP_SEQUOIA), weights_only=True)
    bl, ds = gm["branches"], len(gm["roots"])
    draft_model.initialize_cuda_graph([sum(x) for x in bl] + [1])
    sc = {i: cuda_graph_for_sampling_without_replacement(max_length=M, idx_len=len(gm["roots"][i]),
                                                         num_samples=max(bl[i]), temperature=TEMP,
                                                         tree_size=gm["size"]) for i in range(ds - 1)}
    trees["sequoia"] = (gm, sc, gather_indices(bl, ds))
    # W10 (test_specinfer.py L236-271): 5x8 grow map; capture list range(1, 129) (already-captured sizes skipped);
    # sampling callables all None.
    gm2 = specinfer_grow_map(torch, 5, 8)
    bl2, ds2 = gm2["branches"], len(gm2["roots"])
    draft_model.initialize_cuda_graph(list(range(1, 129)))
    trees["specinfer"] = (gm2, {i: None for i in range(ds2 - 1)}, gather_indices(bl2, ds2))
    for tr, (g, _, _) in trees.items():
        extra["tree"][tr] = {"size": g["size"], "draft_step": len(g["roots"]),
                             "branches": [sum(b) for b in g["branches"]]}
    extra["draft_graphs_captured"] = sorted(draft_model.callables.keys())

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
                               attn_mask=causal[:L, :(M if engine is draft_model else L)][None, None, :, :])
        engine.clear_kv()
        return out[0]

    # Preflight (as w94/w10): draft engine vs HF LlamaForCausalLM on prompt 0; target NLL on prompt 0.
    from transformers import LlamaForCausalLM
    hf_d = LlamaForCausalLM.from_pretrained(dpath, torch_dtype=torch.float16).to("cuda:0").eval()
    with torch.no_grad():
        ref = hf_d(prompts[0].unsqueeze(0).to("cuda:0")).logits[0].float()
    dmax = float((ref - prefill_logits(draft_model, prompts[0]).float()).abs().max())
    del hf_d
    torch.cuda.empty_cache()
    tl = prefill_logits(target_model, prompts[0]).double()
    nll = float(-torch.log_softmax(tl[:-1], -1).gather(1, prompts[0][1:].to('cuda:0').unsqueeze(1)).mean())
    extra["preflight"] = {"draft_engine_vs_hf_max_abs_logit_diff": round(dmax, 4), "target_prompt0_nll": round(nll, 3)}
    log(f"preflight: draft engine vs HF max |dlogit| {dmax:.4f}; target prompt-0 NLL {nll:.3f} (W9.4: 0.0234 / 2.017)")
    if not (dmax < 0.5 and nll < 4.0):
        raise SystemExit(f"preflight failed: dmax {dmax}, nll {nll}")

    torch.manual_seed(CFG["seed"])
    torch.cuda.manual_seed_all(CFG["seed"])
    NT = CFG["pit_tokens"]

    def gen_tree(cls, tree, prompt):
        """testbed simulation_fast L60-93 for one prompt, stopping after NT committed tokens (as w94/w10)."""
        grow_map, sampling_callables, sample_gather_indices = trees[tree]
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
        """testbed simulation_baseline L105-136 for one prompt, NT tokens (as w94/w10)."""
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

    def gen(tree, arm, pi):
        torch.cuda.synchronize()
        if arm == "ar":
            out = gen_ar(prompts[pi])
        else:
            shipped, fix = classes[tree]
            out = gen_tree(shipped if arm == "shipped" else fix, tree, prompts[pi])
        torch.cuda.synchronize()
        return out

    def probs(pi, toks):
        prompt = prompts[pi]
        full = torch.cat((prompt, torch.tensor(toks, dtype=prompt.dtype)))
        P0 = prompt.shape[0]
        lg = prefill_logits(target_model, full)[P0 - 1:P0 - 1 + len(toks), :].double()
        return torch.softmax(lg / TEMP, dim=-1).cpu().numpy()

    def on_error():
        draft_model.clear_kv()
        target_model.clear_kv()
        torch.cuda.empty_cache()

    def peak():
        return round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return {"n_prompts": len(prompts), "gen": gen, "probs": probs, "on_error": on_error, "peak": peak}


def build_smoke_backend(extra):
    """CPU mock with the real interface: vocab 40, a fixed pseudo-random target law per (prompt, position, previous
    token); ar and fix sample it exactly; shipped repeats the previous token with prob 0.12 (the W6 mechanism's
    signature) so the primary statistic has something to find. Also checks the pinned sources and both patches."""
    import numpy as np
    extra["versions"] = {"python": sys.version.split()[0], "numpy": np.__version__}
    if CFG["smoke_fetch"]:
        root = fetch_repo()
        for tr in TREES:
            rel, cls, ib, ig = PATCH_LINES[tr]
            compile(fix_source(root, tr), f"{cls}_fix", "exec")
            compile(open(os.path.join(root, rel)).read(), cls, "exec")
        log("smoke: pinned sources sha256 OK; both write-order patches apply and compile")
    V, NP, NT = 40, 12, CFG["pit_tokens"]
    extra["n_prompts"], extra["prompts_skipped"] = NP, 0
    with open(os.path.join(CFG["out"], "prompts.json"), "w") as f:
        json.dump([[1, 100 + i] for i in range(NP)], f)
    mrng = np.random.default_rng(CFG["seed"] + 7)

    def law(pi, pos, prev):
        g = np.random.default_rng([pi, pos, prev + 1])
        lg = g.normal(0, 2.0, V)
        lg[0] -= 6.0; lg[2] -= 6.0             # EOS rare
        p = np.exp((lg - lg.max()) / TEMP)
        return p / p.sum()

    def gen(tree, arm, pi):
        toks, prev = [], -1
        for pos in range(NT):
            if arm == "shipped" and toks and mrng.random() < 0.12:
                x = toks[-1]
            else:
                x = int(mrng.choice(V, p=law(pi, pos, prev)))
            toks.append(x)
            prev = x
            if x in (0, 2):
                break
        time.sleep(0.001)
        return toks, max(1, len(toks) // (1 if arm == "ar" else 3))

    def probs(pi, toks):
        prev, out = -1, []
        for pos, x in enumerate(toks):
            out.append(law(pi, pos, prev))
            prev = x
        return np.array(out)
    return {"n_prompts": NP, "gen": gen, "probs": probs, "on_error": lambda: None, "peak": lambda: 0.0}


# ----------------------------------------------------------------------------------------------------------------
# Statistics (computed only at the end, or offline). Progress output never calls these.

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


def two_prop_z(d1, n1, d2, n2):
    if n1 == 0 or n2 == 0:
        return None
    p = (d1 + d2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return round((d1 / n1 - d2 / n2) / se, 3) if se > 0 else 0.0


def welch_z(x1, x2):
    """Trajectory-level z on per-trajectory duplicate counts (robust to within-trajectory correlation; amendment C1-a)."""
    n1, n2 = len(x1), len(x2)
    if n1 < 2 or n2 < 2:
        return None
    m1, m2 = sum(x1) / n1, sum(x2) / n2
    v1 = sum((x - m1) ** 2 for x in x1) / (n1 - 1); v2 = sum((x - m2) ** 2 for x in x2) / (n2 - 1)
    se = math.sqrt(v1 / n1 + v2 / n2)
    return round((m1 - m2) / se, 3) if se > 0 else 0.0


def read_records(path):
    op = gzip.open if str(path).endswith(".gz") else open
    bad = 0
    with op(path, "rt") as f:
        for line in f:
            try:
                yield json.loads(line)
            except Exception:
                bad += 1            # a partial copy may end in a torn line
    if bad:
        print(f"read_records: skipped {bad} malformed line(s)", file=sys.stderr)


def analyse(path):
    acc = {f"{t}/{a}": {"trajectories": 0, "pairs": 0, "dups": 0, "tokens": 0, "steps": 0, "sec": 0.0, "zero_px": 0,
                        "eos_cut": 0, "per_traj": [], "cells": [[0] * N_BINS for _ in POS_GROUPS]} for t, a in CELLS}
    for r in read_records(path):
        c = acc[f"{r['tree']}/{r['arm']}"]
        tk = r["tok"]
        c["trajectories"] += 1
        c["pairs"] += max(0, len(tk) - 1)
        d_ = sum(1 for x, y in zip(tk, tk[1:]) if x == y)
        c["dups"] += d_
        c["per_traj"].append(d_)
        c["tokens"] += len(tk)
        c["steps"] += r["steps"]
        c["sec"] += r["sec"]
        c["eos_cut"] += int(bool(tk) and tk[-1] in (0, 2))
        c["zero_px"] += sum(1 for p in r["px"] if p == 0.0)
        for t_, u in enumerate(r["u"]):
            c["cells"][pos_group(t_ + 1)][min(int(u * N_BINS), N_BINS - 1)] += 1
    out = {"per_arm": {}, "primary": {}, "secondary": {}, "labels": {}}
    for k, c in acc.items():
        zs, mx = zstats(c["cells"])
        out["per_arm"][k] = {"trajectories": c["trajectories"], "adjacent_pairs": c["pairs"], "adjacent_dups": c["dups"],
                             "dup_rate": round(c["dups"] / c["pairs"], 6) if c["pairs"] else None,
                             "tokens_per_target_step": round(c["tokens"] / c["steps"], 4) if c["steps"] else None,
                             "seconds_per_token": round(c["sec"] / c["tokens"], 5) if c["tokens"] else None,
                             "zero_px": c["zero_px"], "eos_cut": c["eos_cut"], "pit_cells": c["cells"], "pit_z": zs,
                             "pit_max_abs_z": mx}
    for t in TREES:
        g = lambda a: acc[f"{t}/{a}"]
        zs = welch_z(g("shipped")["per_traj"], g("ar")["per_traj"])
        zf = welch_z(g("fix")["per_traj"], g("ar")["per_traj"])
        zs_pair = two_prop_z(g("shipped")["dups"], g("shipped")["pairs"], g("ar")["dups"], g("ar")["pairs"])
        zf_pair = two_prop_z(g("fix")["dups"], g("fix")["pairs"], g("ar")["dups"], g("ar")["pairs"])
        n_reached = min(g(a)["trajectories"] for a in ARMS)
        out["primary"][t] = {"z_shipped_vs_ar": zs, "z_fix_vs_ar_control": zf, "n_reached_min_per_arm": n_reached,
                             "stat": "Welch z on per-trajectory adjacent-duplicate counts (amendment C1-a)",
                             "pairwise_two_prop_z_reported_only": {"shipped": zs_pair, "fix": zf_pair}}
        if zs is None or zf is None:
            lab = "NO DATA"
        elif abs(zf) > Z_CONTROL:
            lab = "VOID"
        elif abs(zs) >= Z_CONFIRM:
            lab = "CONFIRMED"
        else:
            lab = "NOT CONFIRMED"
        out["labels"][t] = lab
        ar_mx = out["per_arm"][f"{t}/ar"]["pit_max_abs_z"]
        out["secondary"][t] = {a: out["per_arm"][f"{t}/{a}"]["pit_max_abs_z"] for a in ARMS}
        out["secondary"][t]["a5_label"] = {a: ("bias visible at paper scale"
                                               if out["per_arm"][f"{t}/{a}"]["pit_max_abs_z"] >= 5 and ar_mx <= 3.5
                                               else "not resolvable at this N") for a in ("shipped", "fix")}
    out["rule"] = (f"per tree: VOID if |z_fix_vs_ar| > {Z_CONTROL}; else CONFIRMED if |z_shipped_vs_ar| >= {Z_CONFIRM}; "
                   "else NOT CONFIRMED (CONFIRM_PLAN.md C1)")
    return out


# ----------------------------------------------------------------------------------------------------------------

STATE = {"status": "starting", "t_start": now(), "counts": None, "extra": {}}


def counts_view():
    c = STATE.get("counts")
    return {f"{t}/{a}": c[(t, a)] for t, a in CELLS} if c else None


def write_progress():
    """Counts and elapsed time only (no-interim-look rule)."""
    p = {"schema": "q38a-c1-progress-v1", "written": stamp(), "status": STATE["status"],
         "elapsed_h": round((now() - STATE["t_start"]) / 3600, 4), "trajectories": counts_view(),
         "errors": STATE.get("errors", 0), "config": CFG}
    atomic_write_json(os.path.join(CFG["out"], "progress.json"), p)
    return p


def partial_dump(tag="periodic"):
    out = CFG["out"]
    pd = os.path.join(out, "partial")
    os.makedirs(pd, exist_ok=True)
    src = os.path.join(out, "trajectories.jsonl")
    if os.path.exists(src):
        tmp = os.path.join(pd, "trajectories.jsonl.gz.tmp")
        with open(src, "rb") as fi, gzip.open(tmp, "wb", compresslevel=6) as fo:
            shutil.copyfileobj(fi, fo)
        os.replace(tmp, os.path.join(pd, "trajectories.jsonl.gz"))
    write_progress()
    for f in ("progress.json", f"{TAG}.log", "errors.log", "prompts.json", "setup.json"):
        s = os.path.join(out, f)
        if os.path.exists(s):
            shutil.copyfile(s, os.path.join(pd, f + ".tmp"))
            os.replace(os.path.join(pd, f + ".tmp"), os.path.join(pd, f))
    log(f"partial dump ({tag}) -> {pd}: trajectories {counts_view()}")


def run():
    os.makedirs(CFG["out"], exist_ok=True)
    os.makedirs(CFG["work"], exist_ok=True)
    guard()
    threading.Thread(target=watchdog, daemon=True).start()
    extra = {"stages": {}, "pins": {"repo": REPO_SHA, "draft": DRAFT, "target": TARGET, "cnn": CNN,
                                    "growmaps": {"sequoia": GROWMAP_SEQUOIA, "specinfer": GROWMAP_SPECINFER}},
             "authors_config": {"T": TEMP, "P": TOP_P, "M": M, "dtype": "float16"}, "pos_groups": POS_GROUPS}
    STATE["extra"] = extra
    import numpy as np
    if SMOKE:
        B = build_smoke_backend(extra)
    else:
        extra["gpu"] = assert_gpu()
        extra["hf_auth"] = hf_auth()
        check_llama_access()
        t = now()
        install_deps()
        extra["stages"]["install_s"] = round(now() - t)
        B = build_real_backend(extra)
    atomic_write_json(os.path.join(CFG["out"], "setup.json"), extra)

    N = CFG["n_per_arm"]
    counts = {c: 0 for c in CELLS}
    STATE["counts"], STATE["errors"], STATE["status"] = counts, 0, "running"
    order_rng = np.random.default_rng([CFG["seed"], 1])
    tf = open(os.path.join(CFG["out"], "trajectories.jsonl"), "a")
    ordinal = [0]

    def one(tree, arm, pi, sweep):
        t0 = now()
        toks, steps = B["gen"](tree, arm, pi)
        dt = now() - t0
        n = len(toks)
        for k, x in enumerate(toks):
            if x in (0, 2):
                n = k + 1
                break
        toks = [int(x) for x in toks[:n]]
        P = B["probs"](pi, toks) if toks else np.zeros((0, 1))
        ordn = ordinal[0]
        urng = np.random.default_rng(np.random.SeedSequence([CFG["seed"], ordn]))
        rec = {"tree": tree, "arm": arm, "prompt": pi, "sweep": sweep, "ord": ordn, "seed": [CFG["seed"], ordn],
               "torch_seed": CFG["seed"], "tok": toks, "F": [], "px": [], "U": [], "u": [], "steps": steps,
               "sec": round(dt, 4)}
        idx = np.arange(P.shape[1])
        for t_, x in enumerate(toks):
            p = P[t_]
            px = float(p[x])
            F = float(p[p > px].sum()) + float(p[(p == px) & (idx < x)].sum()) if px > 0 else 1.0
            U = float(urng.random())
            u = min(F + U * px, 1 - 1e-12)
            rec["F"].append(round(F, 12)); rec["px"].append(round(px, 12)); rec["U"].append(round(U, 12))
            rec["u"].append(round(u, 12))
        tf.write(json.dumps(rec) + "\n")
        tf.flush()
        os.fsync(tf.fileno())
        ordinal[0] += 1
        counts[(tree, arm)] += 1

    t_work = now()
    last_prog = last_part = now()
    sweep, consec_err, stop = 0, 0, None
    log(f"PIT stage: N {N}/arm x {len(CELLS)} (tree, arm) cells, box {CFG['work_hours']} h")
    while stop is None:
        for pi in range(B["n_prompts"]):
            if min(counts.values()) >= N:
                stop = "n_reached"
                break
            if now() - t_work > CFG["work_hours"] * 3600:
                stop = "time_box"
                break
            for j in order_rng.permutation(len(CELLS)):
                tree, arm = CELLS[j]
                if counts[(tree, arm)] >= N:
                    continue
                try:
                    one(tree, arm, pi, sweep)
                    consec_err = 0
                except Exception:
                    STATE["errors"] += 1
                    consec_err += 1
                    with open(os.path.join(CFG["out"], "errors.log"), "a") as ef:
                        ef.write(f"{stamp()} {tree}/{arm} prompt {pi} sweep {sweep}\n{traceback.format_exc()}\n")
                    B["on_error"]()
                    if consec_err >= 5:
                        raise
            if now() - last_prog > CFG["progress_sec"]:
                el = (now() - t_work) / 3600
                log(f"progress: sweep {sweep} prompt {pi} elapsed {el:.2f} h trajectories {counts_view()} "
                    f"errors {STATE['errors']}")
                last_prog = now()
            if now() - last_part > CFG["partial_sec"]:
                partial_dump()
                last_part = now()
        sweep += 1
    tf.close()
    extra["pit_stop_reason"], extra["sweeps_started"] = stop, sweep
    extra["pit_hours"] = round((now() - t_work) / 3600, 3)
    extra["gpu_mem_peak_gb"] = B["peak"]()
    log(f"PIT stage stopped: {stop}; trajectories {counts_view()}; {extra['pit_hours']} h")
    STATE["status"] = "finished"
    return extra


def watchdog():
    cap = CFG["total_hours"] * 3600
    while True:
        time.sleep(5 if SMOKE else 30)
        if now() - STATE["t_start"] > cap:
            log(f"WATCHDOG: total cap {CFG['total_hours']} h reached; dumping partial and releasing")
            STATE["status"] = "watchdog_release"
            try:
                partial_dump("watchdog")
            except Exception:
                pass
            release_runtime("total wall-clock cap reached")
            os._exit(3)


def finalize():
    out = CFG["out"]
    pd = os.path.join(out, "partial")
    os.makedirs(pd, exist_ok=True)
    src = os.path.join(out, "trajectories.jsonl")
    gz = os.path.join(out, "trajectories.jsonl.gz")
    if os.path.exists(src):
        with open(src, "rb") as fi, gzip.open(gz, "wb", compresslevel=6) as fo:
            shutil.copyfileobj(fi, fo)
    summary = {"schema": "q38a-c1-summary-v1", "written": stamp(), "status": STATE["status"],
               "elapsed_h": round((now() - STATE["t_start"]) / 3600, 4), "config": CFG,
               "setup": STATE.get("extra", {}), "errors": STATE.get("errors", 0)}
    if os.path.exists(gz):
        summary["trajectories_sha256"] = sha256_file(gz)
        summary["analysis"] = analyse(gz)
    atomic_write_json(os.path.join(out, "summary.json"), summary)
    if "analysis" in summary:
        a = summary["analysis"]
        for t in TREES:
            log(f"FINAL {t}: primary {a['primary'][t]} -> {a['labels'][t]}; secondary max|z| {a['secondary'][t]}")
    tarname = f"{TAG}_results.tar.gz"
    tar = os.path.join(out, tarname)
    files = [f for f in ("summary.json", "trajectories.jsonl.gz", "prompts.json", "setup.json", "progress.json",
                         f"{TAG}.log", "errors.log") if os.path.exists(os.path.join(out, f))]
    subprocess.run(["tar", "-czf", tar, "-C", out] + files, check=True)
    digest = sha256_file(tar)
    with open(tar + ".sha256", "w") as f:
        f.write(f"{digest}  {tarname}\n")
    log(f"results tarball {tar} sha256 {digest}")
    for f in (tarname, tarname + ".sha256", "summary.json"):
        shutil.copyfile(os.path.join(out, f), os.path.join(pd, f + ".tmp"))
        os.replace(os.path.join(pd, f + ".tmp"), os.path.join(pd, f))
    partial_dump("final")
    hub = os.path.expanduser("~/.cache/huggingface/hub")
    if not SMOKE and os.path.isdir(hub):
        shutil.rmtree(hub, ignore_errors=True)
        log("deleted HF cache")
    open(os.path.join(out, "FINISHED"), "w").write(stamp() + "\n")


def wait_for_download(minutes=None):
    out = CFG["out"]
    wait = CFG["wait_min"] if minutes is None else minutes
    until = now() + wait * 60
    hhmm = datetime.datetime.fromtimestamp(until, datetime.timezone.utc).strftime("%H:%M")
    print(f"WAITING FOR DOWNLOAD until {hhmm}", flush=True)
    log(f"(UTC) pull {out}/partial/{TAG}_results.tar.gz (+ .sha256), verify, then `colab stop -s {SESSION}`")
    while now() < until:
        time.sleep(min(20, max(0.5, until - now())))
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
        print(json.dumps(analyse(sys.argv[sys.argv.index("--analyse") + 1]), indent=1))
        return
    os.makedirs(CFG["out"], exist_ok=True)
    try:
        STATE["extra"] = run()
        finalize()
    except KeyboardInterrupt:
        log("KeyboardInterrupt: not releasing (operator is in control)")
        raise
    except SystemExit as e:
        log(f"SystemExit: {e}")
        STATE["status"] = f"exit: {e}"
        if str(e).startswith("Already completed"):
            raise
        has_data = bool(STATE.get("counts")) and sum(STATE["counts"].values()) > 0
        try:
            finalize() if has_data else partial_dump("setup-exit")
        except Exception:
            log("finalize after exit failed:\n" + traceback.format_exc())
        wait_for_download(None if has_data else 3)
        release_runtime("setup check failed")
        raise
    except BaseException:
        log("FATAL\n" + traceback.format_exc())
        STATE["status"] = "fatal"
        has_data = bool(STATE.get("counts")) and sum(STATE["counts"].values()) > 0
        try:
            finalize()
        except Exception:
            log("finalize after fatal failed:\n" + traceback.format_exc())
        wait_for_download(None if has_data else 3)
        release_runtime("fatal error (results kept in partial/ until release)")
        raise
    wait_for_download()
    release_runtime("run complete")


if __name__ == "__main__":
    main()
