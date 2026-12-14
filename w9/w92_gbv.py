#!/usr/bin/env python3
"""q38a W9.2 (PLAN.md W9 preregistration): row 23, SpecTr-GBV, on the paper's Table 1 pair (DeepSeek-coder 6.7B
target, 1.3B draft; base models, HumanEval completion), Colab L4.

Authors' code, fetched at junemily/SpecTr-GBV@89021709f and sha256-checked, runs VERBATIM as in W7
(w7/real_check.py load_gbv): src/util.py L74-113 (norm_logits, sample), src/kvcache.py L6-79 (KVCacheModel),
src/engine.py L68-253 (Decoding.speculative_decoding) executed as a class body. Prompts: the repo's
data/humaneval.jsonl (164 tasks), preprocessed as benchmark/eval_humaneval.py L25-30 (strip, encode with special
tokens). Settings (paper Table 1, 6.7B row): temperature 0.4, top_k 0, top_p 1.0 (both off in their util.py),
gamma 8; models in float16 as in scripts/run_humaneval.sh; transformers 4.55.4 / accelerate 1.9.0 (the pinned
4.45.2 returns a legacy tuple cache that KVCacheModel cannot use; W7 ran this code on 4.55.4) (torch: Colab's).
Arms, interleaved in a random order per (sweep, prompt):
  spectrgbv  K = 3 (paper main), gamma 8.
  gbv        K = 1, gamma 8 (the paper's GBV baseline path of the same function).
  ar         control: the target's own KVCacheModel.generate(prefix, 1) repeated (same norm_logits, temperature).
Wrapper (as W7 M1): the models' logits are cast to float32 before the authors' code sees them; nothing else.
Statistic (A5): first 16 committed tokens; randomised PIT against softmax(target logits[:V] / 0.4) from ONE full
float16 target forward over prompt + committed tokens (float64 softmax); ties ordered by token id; cells 10 u-bins x
position groups {1,2,3-4,5-8,9-16}; max|z| over 50; label "bias visible at paper scale" iff spectrgbv (and,
separately, gbv) max|z| >= 5 and ar <= 3.5. GBV generates to max_tokens without an EOS stop, so no EOS cut.
Speed stage: run script settings for length (max_tokens 64, prompts 0..31), all three arms.

Run: `colab exec -s q38a-w92 -f w9/w92_gbv.py --timeout 0`. Env W92_*. Local: `--mark-done`, W92_SMOKE=1.
"""
# BEGIN RUN_STATUS
RUN_STATUS_JSON = r'''{"done": true, "date": "2026-11-19", "results": "w9/results_w92/ (summary.json, w92.log, tarball sha256 4d033ad9\u2026); w9/RESULTS.md", "note": "finished 2026-11-20T04:55Z; 7,070 traj/arm; spectrgbv max|z| 6.70 (bias visible), gbv 3.73, ar 2.16; session stopped 05:00Z"}'''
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

ENV = os.environ
SMOKE = ENV.get("W92_SMOKE", "0") == "1"
CFG = {
    "work_hours": float(ENV.get("W92_HOURS", "0.03" if SMOKE else "6.0")),
    "total_hours": float(ENV.get("W92_TOTAL_HOURS", "0.5" if SMOKE else "7.0")),
    "speed_prompts": int(ENV.get("W92_SPEED_PROMPTS", "2" if SMOKE else "32")),
    "speed_minutes": float(ENV.get("W92_SPEED_MIN", "2" if SMOKE else "25")),
    "out": ENV.get("W92_OUT", "/tmp/q38a_w92_smoke" if SMOKE else "<runtime>/q38a_w92"),
    "work": ENV.get("W92_WORK", "/tmp/q38a_w92_smoke_work" if SMOKE else "<runtime>/q38a_w92_work"),
    "wait_min": float(ENV.get("W92_WAIT_MIN", "0.2" if SMOKE else "45")),
    "seed": int(ENV.get("W92_SEED", "20261120")),
    "summary_sec": 180.0,
    "pit_tokens": 16,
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
ARM_K = {"spectrgbv": 3, "gbv": 1}
POS_GROUPS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16)]
N_BINS = 10
ARMS = ("spectrgbv", "gbv", "ar")
TAG = "w92"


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
    log("run-once: COULD NOT RELEASE THE RUNTIME. Run `colab stop -s q38a-w92` now.")


def guard():
    st = json.loads(RUN_STATUS_JSON)
    if not st.get("done"):
        print("run-once guard: OK to run (RUN_STATUS done=false)", flush=True)
        return
    msg = (f"Already completed {st.get('date', '?')}; results: {st.get('results', '?')}. Not re-running. "
           "To re-run on purpose, set done=false in w9/RUN_STATUS_w92.json and in this script's RUN_STATUS block.")
    print(msg, flush=True)
    release_runtime("run already complete")
    raise SystemExit(msg)


def mark_done_local(results, note):
    me = pathlib.Path(__file__).resolve()
    status = {"done": True, "date": datetime.date.today().isoformat(), "results": results, "note": note}
    src = me.read_text()
    a, b = src.index("# BEGIN RUN_STATUS\n"), src.index("# END RUN_STATUS\n")
    me.write_text(src[:a] + "# BEGIN RUN_STATUS\nRUN_STATUS_JSON = r'''" + json.dumps(status) + "'''\n" + src[b:])
    (me.parent / "RUN_STATUS_w92.json").write_text(json.dumps(status, indent=1) + "\n")
    print("marked DONE:", me, me.parent / "RUN_STATUS_w92.json")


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
        if transformers.__version__ != "4.55.4":
            raise SystemExit("transformers already imported at " + transformers.__version__ +
                             "; run `colab restart-kernel -s q38a-w92` and exec again")
    # requirements.txt @89021709f pins transformers 4.45.2, but there the first uncached forward returns a legacy
    # tuple cache and KVCacheModel L33 calls .get_seq_length() on it (run 1, 2026-11-19T22:47Z). W7 ran this code
    # under 4.55.4; we use that (Amendment A9 note).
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


def load_gbv(files, torch):
    """Exactly w7/real_check.py load_gbv: util L74-113, kvcache L6-79, engine L68-253 as a class body."""
    import torch.nn.functional as Fnn
    utl, kvc, eng = (files[f].split("\n") for f in ("src/util.py", "src/kvcache.py", "src/engine.py"))
    ns = {"torch": torch, "F": Fnn, "time": time}
    exec(compile("\n".join(utl[73:113]) + "\n", "gbv_util_L74-113", "exec"), ns)
    exec(compile("\n".join(kvc[5:79]) + "\n", "gbv_kvcache_L6-79", "exec"), ns)
    body = textwrap.dedent("\n".join(eng[67:253]))
    exec(compile("class Engine:\n" + textwrap.indent(body, "    ") + "\n", "gbv_engine_L68-253", "exec"), ns)
    return ns


class LogitsF32:
    """W7 M1 on GPU: cast logits to float32; .device as the model's."""
    def __init__(self, m):
        self.m = m
        self.device = next(m.parameters()).device

    def __call__(self, *a, **kw):
        out = self.m(*a, **kw)
        return types.SimpleNamespace(logits=out.logits.float(), past_key_values=out.past_key_values)


class Rec:
    def __init__(self):
        self.cells = {a: [[0] * N_BINS for _ in POS_GROUPS] for a in ARMS}
        self.traj = {a: 0 for a in ARMS}
        self.steps = {a: 0 for a in ARMS}
        self.gen_tokens = {a: 0 for a in ARMS}
        self.seconds = {a: 0.0 for a in ARMS}
        self.zero_px = {a: 0 for a in ARMS}
        self.errors = 0
        self.speed = {a: {"tokens": 0, "steps": 0, "seconds": 0.0, "runs": 0} for a in ARMS}


STATE = {"status": "starting", "t_start": now()}


def write_summary(R, extra):
    s = {"schema": "q38a-w92-summary-v1", "written": stamp(), "status": STATE["status"],
         "elapsed_h": round((now() - STATE["t_start"]) / 3600, 4), "config": CFG,
         "pins": {"repo": REPO_SHA, "target": TARGET, "draft": DRAFT},
         "authors_config": {"temperature": TEMP, "top_k": TOP_K, "top_p": TOP_P, "gamma": GAMMA, "K": ARM_K,
                            "dtype": "float16"},
         "pos_groups": POS_GROUPS}
    s.update(extra)
    if R is not None:
        res = {}
        for a in ARMS:
            zs, mx = zstats(R.cells[a])
            sp = R.speed[a]
            res[a] = {"trajectories": R.traj[a], "cells": R.cells[a], "n_by_group": [sum(r) for r in R.cells[a]],
                      "z": zs, "max_abs_z": mx,
                      "tokens_per_target_step": round(R.gen_tokens[a] / R.steps[a], 4) if R.steps[a] else None,
                      "seconds_per_token": round(R.seconds[a] / R.gen_tokens[a], 5) if R.gen_tokens[a] else None,
                      "zero_px": R.zero_px[a],
                      "speed_stage_64": dict(sp, tokens_per_target_step=round(sp["tokens"] / sp["steps"], 4)
                                             if sp["steps"] else None,
                                             seconds_per_token=round(sp["seconds"] / sp["tokens"], 5)
                                             if sp["tokens"] else None)}
        c = res["ar"]["max_abs_z"]
        res["label_preview"] = {a: ("bias visible at paper scale" if res[a]["max_abs_z"] >= 5 and c <= 3.5
                                    else "not resolvable at this N") for a in ("spectrgbv", "gbv")}
        res["errors"] = R.errors
        s["results"] = res
    atomic_write_json(os.path.join(CFG["out"], "summary.json"), s)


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

    t = now()
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(TARGET[0], revision=TARGET[1])
    tok_d = AutoTokenizer.from_pretrained(DRAFT[0], revision=DRAFT[1])
    if tok.get_vocab() != tok_d.get_vocab():
        raise SystemExit("draft and target tokenizers differ")
    if SMOKE:
        tm, dm = smoke_models(torch)
    else:
        tm = AutoModelForCausalLM.from_pretrained(TARGET[0], revision=TARGET[1], torch_dtype=torch.float16,
                                                  device_map="cuda").eval()
        dm = AutoModelForCausalLM.from_pretrained(DRAFT[0], revision=DRAFT[1], torch_dtype=torch.float16,
                                                  device_map="cuda").eval()
    V = tm.get_output_embeddings().weight.shape[0]
    if dm.get_output_embeddings().weight.shape[0] != V:
        raise SystemExit("output vocab differs")
    extra["stages"]["load_s"] = round(now() - t)
    extra["V"] = V
    if not SMOKE:
        extra["gpu_mem_after_load_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    tw, dw = LogitsF32(tm), LogitsF32(dm)
    dev = tw.device
    prompts = []
    for line in files["data/humaneval.jsonl"].splitlines():
        if line.strip():
            d = json.loads(line)
            ids = tok.encode(d["prompt"].strip(), add_special_tokens=True)  # eval_humaneval.py L25-30
            prompts.append(torch.tensor(ids).unsqueeze(0))
    if SMOKE:
        prompts = prompts[:3]
    extra["n_prompts"] = len(prompts)
    torch.manual_seed(CFG["seed"])
    rng = np.random.default_rng(CFG["seed"] + 1)
    R = Rec()
    STATE["R"] = R
    STATE["status"] = "running"
    tf = open(os.path.join(CFG["out"], "trajectories.jsonl"), "a")

    def gen(arm, prompt, max_tokens):
        if arm == "ar":
            tc = ns["KVCacheModel"](tw, V, TEMP, TOP_K, TOP_P)
            prefix = prompt.long().to(dev)
            P0 = prefix.shape[1]
            while prefix.shape[1] < P0 + max_tokens:
                prefix = tc.generate(prefix, 1)
            return prefix[0, P0:P0 + max_tokens].tolist(), max_tokens
        e = ns["Engine"]()
        e.draft_model, e.target_model, e.vocab_size = dw, tw, V
        e.args = types.SimpleNamespace(temp=TEMP, top_k=TOP_K, top_p=TOP_P, gamma=GAMMA, max_tokens=max_tokens)
        out, m = e.speculative_decoding(prompt, ARM_K[arm])
        P0 = prompt.shape[1]
        if out.shape[1] != P0 + max_tokens:
            raise RuntimeError(f"unexpected output length {out.shape[1]} vs {P0 + max_tokens}")
        return out[0, P0:].tolist(), m["target_steps"]

    @torch.no_grad()
    def pit_law(prompt, toks):
        full = torch.cat((prompt[0], torch.tensor(toks, dtype=prompt.dtype))).unsqueeze(0).to(dev)
        P0 = prompt.shape[1]
        lg = tm(full).logits[0, P0 - 1:P0 - 1 + len(toks), :V].double()
        return torch.softmax(lg / TEMP, dim=-1).cpu().numpy()

    def sync():
        if not SMOKE:
            torch.cuda.synchronize()

    def one(arm, pi, sweep):
        prompt = prompts[pi]
        sync()
        t0 = now()
        with torch.no_grad():
            toks, steps = gen(arm, prompt, CFG["pit_tokens"])
        sync()
        dt = now() - t0
        P = pit_law(prompt, toks)
        rec = {"arm": arm, "prompt": pi, "sweep": sweep, "tok": toks, "F": [], "px": [], "U": [], "steps": steps,
               "sec": round(dt, 4)}
        idx = np.arange(V)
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
                    if not SMOKE:
                        torch.cuda.empty_cache()
                    if consec_err >= 5:
                        raise
            if now() - last_sum > CFG["summary_sec"]:
                write_summary(R, extra)
                last_sum = now()
                log(f"sweep {sweep} prompt {pi} traj {R.traj} maxz {({a: zstats(R.cells[a])[1] for a in ARMS})} "
                    f"errors {R.errors}")
        if SMOKE and sweep >= 1:
            stop = "smoke"
        sweep += 1
    extra["pit_stop_reason"] = stop
    extra["sweeps_started"] = sweep
    log(f"PIT stage stopped: {stop}; trajectories {R.traj}")
    write_summary(R, extra)

    STATE["status"] = "speed_stage"
    t_sp = now()
    for pi in range(min(CFG["speed_prompts"], len(prompts))):
        if now() - t_sp > CFG["speed_minutes"] * 60:
            break
        for arm in [ARMS[j] for j in rng.permutation(3)]:
            try:
                sync()
                t0 = now()
                with torch.no_grad():
                    toks, steps = gen(arm, prompts[pi], 64)
                sync()
                sp = R.speed[arm]
                sp["tokens"] += len(toks); sp["steps"] += steps; sp["seconds"] += now() - t0; sp["runs"] += 1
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
        f"then `colab stop -s q38a-w92` (or upload a file to {ack})")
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

