"""C3 (row 30, TPP-SD): does the shipped all-or-nothing acceptance reach the paper's speedup? (AI-prepared)

Preregistered in ../../CONFIRM_PLAN.md (C3): descriptive, not gated. Fixed N per arm, no interim decision.
Pin: GONGSHUKAI/tppsd@f80610d631a164a59feaf9875e3a1d250225d3a4, code/sd_sampling_exp.py sha256 c68caca2ff309660...
Loading and the fixn repair are those of ../../tppsd/s4_tppsd.py (copied, not imported: that file is a script).
Executed verbatim: SpeculativeTPPSampler.sample / sample_step / standard_sample / rejection_sampling, the dpp package,
utils.load_models, the shipped multi_hawkes config (SAHP, gamma 10, t_end 100, max_events 1000) and its checkpoints.
Settings follow the authors' benchmark_comparison (main(): t_end and max_events from the config, batch_size 1), so a
trajectory is one full [t0, 100] window, as in the paper's Table 1 wall times. CPU, 1 thread per process.
Arms:
  shipped : sample() as pinned (L322 takes the row index of the [1, gamma] tensor -> n in {0, gamma}).
  fixn    : the s4 repair: L322 [0] -> [1] (column index), reshape(-1) at L340/L356. Types still unverified.
  ar      : standard_sample(), the authors' AR baseline.
Instrumentation by wrapping instance attributes (the authors' file is not edited): target.get_context and
draft.get_context are replaced by counting wrappers; sampler.sample_step by a wrapper that records, per round, the
returned n (accepted drafts) and the number of events the round emitted. Wall time: perf_counter around sample() /
standard_sample() (includes the wrappers, whose cost is a counter increment).
Per trajectory (JSONL): i, arm, seed, events (emitted, after the authors' t_end truncation), target_calls,
draft_calls, rounds, n_per_round, emitted_per_round, wall_s, and the authors' own metrics dict for SD arms.
Arm order rotates with i so no arm always runs first.
usage: python3 c3_tppsd_speed.py run <repo_root> <N> <out.jsonl> [start]
       python3 c3_tppsd_speed.py summary <out1.jsonl[.gz]> [...]   (pool all 4 jobs' shards for the final table)
"""
import contextlib, gzip, hashlib, io, json, math, os, sys, time, types

PAPER = ("Paper (arXiv 2507.09252v3) Table 1, Multi-Hawkes, gamma = 10, S_AR/SD = T_AR/T_SD (wall time, mean of 3 seeds;"
         " trained on one RTX 4090): THP 2.117 (4.007/1.893 s), SAHP 1.277 (2.490/1.647 s), AttNHP 4.467"
         " (12.403/2.770 s). Table 3 (AttNHP, Multi-Hawkes): draft 1h1L 4.680 (alpha 0.600), 2h4L 4.130 (0.710),"
         " 4h6L 2.676 (0.740). Section 5.2 states a 1-head 1-layer draft for Table 1; the shipped multi_hawkes config"
         " is SAHP with a 4-head 6-layer draft, a combination the paper does not tabulate.")


def summary(paths):
    rows = [json.loads(l) for p in paths for l in (gzip.open(p, "rt") if p.endswith(".gz") else open(p))]
    by = {}
    for r in rows:
        by.setdefault(r["arm"], []).append(r)
    print(f"trajectories: " + ", ".join(f"{a} {len(v)}" for a, v in by.items()))
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    ar_t = mean([r["wall_s"] for r in by.get("ar", [])])
    ar_tc = mean([r["target_calls"] for r in by.get("ar", [])])
    out = {}
    for a, v in by.items():
        ev = sum(r["events"] for r in v); tc = sum(r["target_calls"] for r in v); t = mean([r["wall_s"] for r in v])
        n = [x for r in v for x in r["n_per_round"]]; em = [x for r in v for x in r["emitted_per_round"]]
        sd = math.sqrt(mean([(r["wall_s"] - t) ** 2 for r in v]))
        d = {"events_per_traj": ev / len(v), "target_calls_per_traj": tc / len(v), "events_per_target_call": ev / tc,
             "mean_of_ratio": mean([r["events"] / max(1, r["target_calls"]) for r in v]),
             "wall_s_mean": t, "wall_s_se": sd / math.sqrt(len(v)), "speedup_vs_ar": ar_t / t,
             "target_call_ratio_vs_ar": ar_tc / (tc / len(v))}
        if n:
            g = max(n)
            d.update(rounds=len(n), accepted_per_round=mean(n), emitted_per_round=mean(em),
                     frac_rounds_n0=mean([x == 0 for x in n]), frac_rounds_full=mean([x == g for x in n]),
                     n_max=g)
        out[a] = d
        print(f"{a:8s} " + " ".join(f"{k}={x:.4f}" if isinstance(x, float) else f"{k}={x}" for k, x in d.items()))
    print(PAPER)
    return out


if sys.argv[1] == "summary":
    json.dump(summary(sys.argv[2:]), open(sys.argv[2].removesuffix(".gz") + ".summary.json", "w"), indent=1)
    sys.exit(0)

assert sys.argv[1] == "run"
REPO, N, OUT = sys.argv[2], int(sys.argv[3]), sys.argv[4]
START = int(sys.argv[5]) if len(sys.argv) > 5 else 0
CFG = "multi_hawkes"
ARMS = ["shipped", "fixn", "ar"]
import numpy as np
import torch, yaml

CODE = os.path.join(REPO, "code")
sys.path.insert(0, CODE); os.chdir(CODE)
for name in ("statsmodels", "statsmodels.stats", "statsmodels.stats.diagnostic", "statsmodels.tsa",
             "statsmodels.tsa.stattools"):
    sys.modules[name] = types.ModuleType(name)
sys.modules["statsmodels.stats.diagnostic"].acorr_ljungbox = None
sys.modules["statsmodels.tsa.stattools"].bds = None
src = open("sd_sampling_exp.py").read()
assert hashlib.sha256(src.encode()).hexdigest().startswith("c68caca2ff309660"), "pin mismatch"
L322 = "        rejection_indices = (rejected == 1).nonzero(as_tuple=True)[0]"
L340 = "                result_inter_times = torch.cat([result_inter_times, next_inter_time.unsqueeze(0)])"
L356 = "                        result_marks = torch.cat([result_marks, next_mark])"
lines = src.split("\n")
assert lines[321] == L322 and lines[339] == L340 and lines[355] == L356


def load_module(fixn):
    s = src
    if fixn:
        s = (s.replace(L322, L322[:-3] + "[1]")
              .replace(L340, L340.replace("next_inter_time.unsqueeze(0)", "next_inter_time.reshape(-1)"))
              .replace(L356, L356.replace("next_mark]", "next_mark.reshape(-1)]")))
    mod = types.ModuleType("sdx_fixn" if fixn else "sdx")
    mod.__file__ = os.path.join(CODE, "sd_sampling_exp.py")
    exec(compile(s, mod.__file__ + (" [fixn L322]" if fixn else ""), "exec"), mod.__dict__)
    return mod


torch.set_num_threads(1)
config = yaml.safe_load(open(f"scripts/sd_config_{CFG}.yaml"))
mods = {"shipped": load_module(False), "fixn": load_module(True)}
dpp = mods["shipped"].dpp
import numpy.dtypes as _dt
with torch.serialization.safe_globals([(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype,
                                       _dt.Float64DType, _dt.Int64DType, _dt.Float32DType]):
    dataset = dpp.data.load_dataset(config["dataset_name"])
_, _, d_test = dataset.train_val_test_split(seed=config["seed"])
mli, sli = d_test.get_inter_time_statistics()
config.update(num_marks=d_test.num_marks, mean_log_inter_time=mli, std_log_inter_time=sli)
target, draft = mods["shipped"].load_models(config)
init_batch = dpp.data.Batch.from_list([d_test[0]])       # = first element of the authors' dl_test (see s4_tppsd.py)
gamma = config["sampling"]["gamma"]; T_END = config["sampling"]["t_end"]; MAXEV = config["sampling"]["max_events"]
samplers = {k: mods[k].SpeculativeTPPSampler(target, draft, gamma=gamma, device="cpu") for k in mods}

CNT = {"target": 0, "draft": 0}
def counting(model, key):
    orig = model.get_context                              # bound method of the authors' class
    def wrapped(*a, **k):
        CNT[key] += 1
        return orig(*a, **k)
    model.get_context = wrapped                           # instance attribute shadows the class method
counting(target, "target"); counting(draft, "draft")
ROUNDS = []
for s in samplers.values():
    orig_step = s.sample_step
    def step(batch, t_end=100, _orig=orig_step):
        nb, n = _orig(batch, t_end)
        ROUNDS.append((int(n), 0 if nb is None else int(nb.event_times.shape[1])))
        return nb, n
    s.sample_step = step
print(f"C3 config {CFG}: gamma {gamma}, t_end {T_END}, max_events {MAXEV}, encoder {config['model_type']}, "
      f"target {config['target_model']['transformer']}, draft {config['draft_model']['transformer']}, "
      f"N {N}/arm from {START}", flush=True)

f = open(OUT, "a"); t0 = time.time()
for i in range(START, START + N):
    for a in ARMS[i % 3:] + ARMS[:i % 3]:
        seed = 2_000_003 * i + {"shipped": 11, "fixn": 23, "ar": 37}[a]
        torch.manual_seed(seed)
        CNT["target"] = CNT["draft"] = 0; ROUNDS.clear()
        s = samplers["fixn" if a == "fixn" else "shipped"]
        with contextlib.redirect_stdout(io.StringIO()) as so:   # sample_step prints every round (L328)
            tic = time.perf_counter()
            if a == "ar":
                b = s.standard_sample(init_batch, 1, T_END, MAXEV); met = None
            else:
                b, met = s.sample(init_batch, 1, T_END, MAXEV)
            wall = time.perf_counter() - tic
        rec = {"i": i, "arm": a, "seed": seed, "events": int(b.event_times.shape[1]) - 1,
               "target_calls": CNT["target"], "draft_calls": CNT["draft"], "rounds": len(ROUNDS),
               "n_per_round": [r[0] for r in ROUNDS], "emitted_per_round": [r[1] for r in ROUNDS],
               "wall_s": wall, "rs_cap_warnings": so.getvalue().count("Reached maximum attempts"),
               "sha": "f80610d631a164a59feaf9875e3a1d250225d3a4"}
        if met is not None:
            rec["authors_metrics"] = {k: float(v) for k, v in met.items()}
        f.write(json.dumps(rec) + "\n")
    if (i + 1 - START) % max(1, N // 20) == 0 or i + 1 - START == N:
        f.flush()
        print(f"[{time.strftime('%H:%M:%S')}] {i + 1 - START}/{N} ({time.time() - t0:.0f}s)", flush=True)
f.close()
print("DONE", flush=True)
