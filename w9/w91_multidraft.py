#!/usr/bin/env python3
"""q38a W9.1 (PLAN.md W9 preregistration): row 24, drafter-invariant Gumbel multi-draft, on the paper's own pair
(Qwen2.5-7B-Instruct target, Qwen2.5-0.5B-Instruct draft), Colab L4. Also runs the W9.3 SpecExec CUDA topk probe
first (same runtime, no model).

Authors' code, fetched at jsrowan/MultiDraftSpeculativeDecoding@a9d0429 and sha256-checked, runs VERBATIM:
  generator.py (InvariantGenerator, BasicGenerator), strategy.py (InvariantMultiDraftStrategy), utils.py,
  and test.py's create_prompt (extracted by ast, not retyped). Config = qwen2_std.json entry `invariant_4_8`
  (strategy invariant_multi_draft, max_draft_len 4, max_num_drafts 8, temperature [1.0]*9), generator defaults
  top_k 50, models in bf16 on one GPU as in test.py L120-127, GSM8K train prompts 0..199 (num_test_prompts 200).
Arms, interleaved in a random order per (sweep, prompt):
  shipped  InvariantMultiDraftStrategy as released.
  fix      the same file with strategy.py L636 replaced by the W6 T10 repair (IMR): on rejection emit the coupled
           target sample `target_ids[alive_group_id]`; a fresh sample only when every draft was accepted.
  ar       the authors' BasicGenerator (test.py config basic_1_1: temperature 1.0, top_k 50): the control.
Statistic (A5): first 16 committed tokens (cut at EOS inclusive); randomised PIT against softmax(top-50(target
logits[:vocab_size]) / 1.0) from ONE full target forward over prompt + committed tokens; ties ordered by token id;
cells 10 u-bins x position groups {1,2,3-4,5-8,9-16}; max|z| over 50; label "bias visible at paper scale" iff
shipped max|z| >= 5 and ar <= 3.5. The fix arm is reported the same way (expected clean).
max_new_tokens = 16 in the PIT stage (the law of the first 16 tokens does not depend on the stop length). A final
speed stage runs the paper's gen_length 128 on prompts 0..49 for all three arms (wall-clock, tokens per target
forward).

Run: `colab exec -s q38a-w91 -f w9/w91_multidraft.py --timeout 0`. Env W91_*. Local: `--mark-done`, W91_SMOKE=1.
"""
# BEGIN RUN_STATUS
RUN_STATUS_JSON = r'''{"done": true, "date": "2026-11-20", "results": "w9/results_w91/partial/trajectories.jsonl (sha256 18d76fb2c20d0a34c1961121d2edd17be85f41188e49173e1aa6ffc241fc195c)", "note": "A10 fallback: runtime lost after OAuth expiry; label from 07:25Z copy, 5486/arm, not resolvable (shipped 2.75, fix 2.14, ar 3.28)"}'''
# END RUN_STATUS

import ast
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

ENV = os.environ
SMOKE = ENV.get("W91_SMOKE", "0") == "1"
CFG = {
    "work_hours": float(ENV.get("W91_HOURS", "0.05" if SMOKE else "6.0")),
    "total_hours": float(ENV.get("W91_TOTAL_HOURS", "0.5" if SMOKE else "7.0")),
    "speed_prompts": int(ENV.get("W91_SPEED_PROMPTS", "2" if SMOKE else "50")),
    "speed_minutes": float(ENV.get("W91_SPEED_MIN", "2" if SMOKE else "25")),
    "out": ENV.get("W91_OUT", "/tmp/q38a_w91_smoke" if SMOKE else "<runtime>/q38a_w91"),
    "work": ENV.get("W91_WORK", "/tmp/q38a_w91_smoke_work" if SMOKE else "<runtime>/q38a_w91_work"),
    "wait_min": float(ENV.get("W91_WAIT_MIN", "0.2" if SMOKE else "45")),
    "seed": int(ENV.get("W91_SEED", "20261119")),
    "summary_sec": 180.0,
    "n_prompts": 200,
    "pit_tokens": 16,
    "gpu": "L4",
    "smoke": SMOKE,
}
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
TAG = "w91"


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


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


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
    log("run-once: COULD NOT RELEASE THE RUNTIME. Run `colab stop -s q38a-w91` now.")


def guard():
    st = json.loads(RUN_STATUS_JSON)
    if not st.get("done"):
        print("run-once guard: OK to run (RUN_STATUS done=false)", flush=True)
        return
    msg = (f"Already completed {st.get('date', '?')}; results: {st.get('results', '?')}. Not re-running. "
           "To re-run on purpose, set done=false in w9/RUN_STATUS_w91.json and in this script's RUN_STATUS block.")
    print(msg, flush=True)
    release_runtime("run already complete")
    raise SystemExit(msg)


def mark_done_local(results, note):
    me = pathlib.Path(__file__).resolve()
    status = {"done": True, "date": datetime.date.today().isoformat(), "results": results, "note": note}
    src = me.read_text()
    a, b = src.index("# BEGIN RUN_STATUS\n"), src.index("# END RUN_STATUS\n")
    me.write_text(src[:a] + "# BEGIN RUN_STATUS\nRUN_STATUS_JSON = r'''" + json.dumps(status) + "'''\n" + src[b:])
    (me.parent / "RUN_STATUS_w91.json").write_text(json.dumps(status, indent=1) + "\n")
    print("marked DONE:", me, me.parent / "RUN_STATUS_w91.json")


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


def install_deps():
    if "transformers" in sys.modules:
        import transformers
        if transformers.__version__ != "4.55.0":
            raise SystemExit("transformers already imported at " + transformers.__version__ +
                             "; run `colab restart-kernel -s q38a-w91` and exec again")
    # requirements.txt @a9d0429: accelerate==1.9.0, transformers==4.55.0, datasets (torch: Colab's)
    sh([sys.executable, "-m", "pip", "install", "-q", "transformers==4.55.0", "accelerate==1.9.0", "datasets",
        "hf_transfer"])


def fetch_repo():
    import urllib.request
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
    # fix arm: a separate copy of strategy.py with L636 replaced (the line text is asserted)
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
    """test.py's create_prompt, executed verbatim (its source segment, sha-pinned file)."""
    text = open(os.path.join(src, "test.py")).read()
    tree = ast.parse(text)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "create_prompt")
    ns = {}
    exec(compile(ast.get_source_segment(text, fn), "test.py:create_prompt", "exec"), ns)
    return ns["create_prompt"]


# ------------------------------------------------------------------------------------------------------------
# W9.3: SpecExec CUDA topk(sorted=False) order probe (no model)
# ------------------------------------------------------------------------------------------------------------
def topk_probe(torch, device):
    """specdec/specexec.py @c7f24b3: L81 and L263 use topk(sorted=False).values.min() (order-free); L248
    `logprobs.topk(k=max_branch_width, dim=-1, sorted=False)` keeps .indices / .values in returned order. We record
    whether the returned order equals descending order, on the L248 shape [n_beams, 32000] (Llama vocab)."""
    g = torch.Generator(device=device).manual_seed(CFG["seed"])
    res = []
    for dtype in (torch.float32, torch.float16):
        for nb in (1, 8, 32, 128):
            for k in (2, 4, 8, 16, 32, 64):
                trials, unsorted_rows, rows = 50, 0, 0
                for _ in range(trials):
                    x = torch.randn(nb, 32000, generator=g, device=device).to(dtype)
                    lp = torch.log_softmax(x, dim=-1)
                    v = lp.topk(k=k, dim=-1, sorted=False).values
                    d = (v[:, 1:] > v[:, :-1]).any(dim=-1)
                    unsorted_rows += int(d.sum())
                    rows += nb
                res.append({"dtype": str(dtype), "n_beams": nb, "k": k, "rows": rows,
                            "unsorted_rows": unsorted_rows, "frac_unsorted": round(unsorted_rows / rows, 4)})
    any_uns = any(r["unsorted_rows"] for r in res)
    log(f"W9.3 topk probe on {device}: any unsorted = {any_uns}; "
        + "; ".join(f"{r['dtype'][6:]} nb{r['n_beams']} k{r['k']} {r['frac_unsorted']}" for r in res if r["unsorted_rows"])[:1500])
    return {"device": str(device), "torch": torch.__version__, "any_unsorted": any_uns, "cases": res}


# ------------------------------------------------------------------------------------------------------------
# PIT recorder
# ------------------------------------------------------------------------------------------------------------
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


class Rec:
    def __init__(self):
        self.cells = {a: [[0] * N_BINS for _ in POS_GROUPS] for a in ARMS}
        self.traj = {a: 0 for a in ARMS}
        self.tokens = {a: 0 for a in ARMS}
        self.invocations = {a: 0 for a in ARMS}
        self.gen_tokens = {a: 0 for a in ARMS}
        self.seconds = {a: 0.0 for a in ARMS}
        self.zero_px = {a: 0 for a in ARMS}
        self.eos_cut = {a: 0 for a in ARMS}
        self.errors = 0
        self.speed = {a: {"tokens": 0, "invocations": 0, "seconds": 0.0, "runs": 0} for a in ARMS}


STATE = {"status": "starting", "t_start": now()}


def write_summary(R, extra):
    s = {"schema": "q38a-w91-summary-v1", "written": stamp(), "status": STATE["status"],
         "elapsed_h": round((now() - STATE["t_start"]) / 3600, 4), "config": CFG,
         "pins": {"repo": REPO_SHA, "target": TARGET, "draft": DRAFT, "dataset": DATASET},
         "authors_config": {"strategy": "invariant_multi_draft", "max_draft_len": LD, "max_num_drafts": K,
                            "temperature": TEMPS, "top_k": TOPK, "dtype": "bfloat16"},
         "pos_groups": POS_GROUPS}
    s.update(extra)
    if R is not None:
        res = {}
        for a in ARMS:
            zs, mx = zstats(R.cells[a])
            res[a] = {"trajectories": R.traj[a], "cells": R.cells[a], "n_by_group": [sum(r) for r in R.cells[a]],
                      "z": zs, "max_abs_z": mx,
                      "tokens_per_target_forward": round(R.gen_tokens[a] / R.invocations[a], 4) if R.invocations[a] else None,
                      "seconds_per_token": round(R.seconds[a] / R.gen_tokens[a], 5) if R.gen_tokens[a] else None,
                      "zero_px": R.zero_px[a], "eos_cut": R.eos_cut[a]}
            sp = R.speed[a]
            res[a]["speed_stage_128"] = dict(sp, tokens_per_target_forward=round(sp["tokens"] / sp["invocations"], 4)
                                             if sp["invocations"] else None,
                                             seconds_per_token=round(sp["seconds"] / sp["tokens"], 5) if sp["tokens"] else None)
        sh_, ar_ = res["shipped"]["max_abs_z"], res["ar"]["max_abs_z"]
        res["label_preview"] = "bias visible at paper scale" if sh_ >= 5 and ar_ <= 3.5 else "not resolvable at this N"
        res["errors"] = R.errors
        s["results"] = res
    atomic_write_json(os.path.join(CFG["out"], "summary.json"), s)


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


def build_smoke_models(torch, tok_dir):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    mk = lambda h, l: Qwen2ForCausalLM(Qwen2Config(vocab_size=151936, hidden_size=h, intermediate_size=2 * h,
                                                   num_hidden_layers=l, num_attention_heads=4,
                                                   num_key_value_heads=2, tie_word_embeddings=True)).eval()
    return mk(32, 2).to(torch.bfloat16), mk(16, 1).to(torch.bfloat16)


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
    if not SMOKE and transformers.__version__ != "4.55.0":
        raise SystemExit(f"transformers {transformers.__version__} != 4.55.0")
    device = torch.device("cpu" if SMOKE else "cuda")
    if not SMOKE:
        extra["w93_topk_probe"] = topk_probe(torch, device)
        write_summary(None, extra)

    src = fetch_repo()
    sys.path.insert(0, src)
    import generator as gen_mod  # noqa: E402  (authors' generator.py; imports utils by name)
    strat = load_module("strategy", os.path.join(src, "strategy.py"))
    strat_fix = load_module("strategy_fix", os.path.join(src, "strategy_fix.py"))
    create_prompt = extract_create_prompt(src)

    t = now()
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from datasets import load_dataset
    tok = AutoTokenizer.from_pretrained(TARGET[0], revision=TARGET[1])
    if SMOKE:
        big, small = build_smoke_models(torch, None)
    else:
        big = AutoModelForCausalLM.from_pretrained(TARGET[0], revision=TARGET[1], device_map="auto",
                                                   torch_dtype=torch.bfloat16).eval()
        small = AutoModelForCausalLM.from_pretrained(DRAFT[0], revision=DRAFT[1], device_map="auto",
                                                     torch_dtype=torch.bfloat16).eval()
    dset = load_dataset(DATASET[0], DATASET[1], revision=DATASET[2])["train"]
    extra["stages"]["load_s"] = round(now() - t)
    if not SMOKE:
        extra["gpu_mem_after_load_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    vocab = tok.vocab_size
    eos = tok.eos_token_id
    extra["vocab_size"] = vocab
    extra["eos_token_id"] = eos

    gens = {
        "shipped": gen_mod.InvariantGenerator(strat.InvariantMultiDraftStrategy(big, small, tok, LD, K)),
        "fix": gen_mod.InvariantGenerator(strat_fix.InvariantMultiDraftStrategy(big, small, tok, LD, K)),
        "ar": gen_mod.BasicGenerator(big),
    }
    temp = {"shipped": TEMPS, "fix": TEMPS, "ar": 1.0}
    prompts = []
    for i in range(CFG["n_prompts"] if not SMOKE else 3):
        ids = tok.apply_chat_template(create_prompt(dset[i], DATASET[0]), add_generation_prompt=True,
                                      return_tensors="pt")
        prompts.append(ids)
    torch.manual_seed(CFG["seed"])
    rng = np.random.default_rng(CFG["seed"] + 1)
    R = Rec()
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
        return torch.softmax(z.double() / 1.0, dim=-1).cpu().numpy()

    def one(arm, pi, sweep, max_new, record_pit):
        ids = prompts[pi].to(big.device)
        L0 = ids.size(-1)
        if not SMOKE:
            torch.cuda.synchronize()
        t0 = now()
        o = gens[arm](input_ids=ids, eos_token_id=eos, max_new_tokens=max_new, temperature=temp[arm])
        if not SMOKE:
            torch.cuda.synchronize()
        dt = now() - t0
        seq = o.sequences[0, L0:].tolist()
        if not record_pit:
            return seq, o.num_invocations, dt
        n = min(len(seq), CFG["pit_tokens"])
        toks = seq[:n]
        if eos in toks:
            n = toks.index(eos) + 1
            toks = toks[:n]
            R.eos_cut[arm] += 1
        P = pit_law(torch.cat([prompts[pi][0], torch.tensor(toks, dtype=prompts[pi].dtype)]).unsqueeze(0), L0, n)
        rec = {"arm": arm, "prompt": pi, "sweep": sweep, "tok": toks, "F": [], "px": [], "U": [],
               "inv": o.num_invocations, "gen_tokens": len(seq), "sec": round(dt, 4)}
        for t_, x in enumerate(toks):
            p = P[t_]
            px = float(p[x]) if x < vocab else 0.0
            F = float(p[p > px].sum()) + float(p[(p == px) & (np.arange(vocab) < x)].sum()) if px > 0 else 1.0
            U = float(rng.random())
            if px == 0.0:
                R.zero_px[arm] += 1
            u = min(F + U * px, 1 - 1e-12)
            g = pos_group(t_ + 1)
            R.cells[arm][g][min(int(u * N_BINS), N_BINS - 1)] += 1
            rec["F"].append(round(F, 12)); rec["px"].append(round(px, 12)); rec["U"].append(round(U, 12))
        R.traj[arm] += 1
        R.tokens[arm] += n
        R.invocations[arm] += o.num_invocations
        R.gen_tokens[arm] += len(seq)
        R.seconds[arm] += dt
        tf.write(json.dumps(rec) + "\n")
        tf.flush()
        os.fsync(tf.fileno())
        return seq, o.num_invocations, dt

    # PIT stage
    t_work = now()
    last_sum = now()
    sweep, consec_err = 0, 0
    stop = None
    while stop is None:
        for pi in range(len(prompts)):
            if now() - t_work > CFG["work_hours"] * 3600:
                stop = "time_box"
                break
            for arm in [ARMS[j] for j in rng.permutation(3)]:
                try:
                    one(arm, pi, sweep, CFG["pit_tokens"], True)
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
            if now() - last_sum > CFG["summary_sec"]:
                write_summary(R, extra)
                last_sum = now()
                mz = {a: zstats(R.cells[a])[1] for a in ARMS}
                log(f"sweep {sweep} prompt {pi} traj {R.traj} maxz {mz} errors {R.errors}")
        if SMOKE and sweep >= 1:
            stop = "smoke"
        sweep += 1
    extra["pit_stop_reason"] = stop
    extra["sweeps_started"] = sweep + (0 if stop else 1)
    log(f"PIT stage stopped: {stop}; trajectories {R.traj}")
    write_summary(R, extra)

    # speed stage at the paper's gen_length 128
    STATE["status"] = "speed_stage"
    t_sp = now()
    for pi in range(min(CFG["speed_prompts"], len(prompts))):
        if now() - t_sp > CFG["speed_minutes"] * 60:
            break
        for arm in [ARMS[j] for j in rng.permutation(3)]:
            try:
                seq, inv, dt = one(arm, pi, -1, 128, False)
                sp = R.speed[arm]
                sp["tokens"] += len(seq); sp["invocations"] += inv; sp["seconds"] += dt; sp["runs"] += 1
            except Exception:
                R.errors += 1
                with open(os.path.join(CFG["out"], "errors.log"), "a") as ef:
                    ef.write(f"{stamp()} speed arm {arm} prompt {pi}\n{traceback.format_exc()}\n")
    log(f"speed stage done: {R.speed}")
    tf.close()
    if not SMOKE:
        extra["gpu_mem_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    STATE["status"] = "finished"
    write_summary(R, extra)
    return R, extra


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
    if not SMOKE and os.path.isdir(hub):
        shutil.rmtree(hub, ignore_errors=True)
        log("deleted HF cache")
    open(os.path.join(out, "FINISHED"), "w").write(stamp() + "\n")


def wait_for_download(minutes=None):
    out = CFG["out"]
    ack = os.path.join(out, "ACK")
    until = now() + (CFG["wait_min"] if minutes is None else min(minutes, CFG["wait_min"])) * 60
    hhmm = datetime.datetime.fromtimestamp(until, datetime.timezone.utc).strftime("%H:%M")
    log(f"WAITING FOR DOWNLOAD until {hhmm}Z: pull {out}/{TAG}_results.tar.gz (+ .sha256), "
        f"then `colab stop -s q38a-w91` (or upload a file to {ack})")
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
