"""Row 30 (TPP-SD) S4: the authors' sampler on the authors' shipped checkpoints (AI-prepared).

Pin: GONGSHUKAI/tppsd@f80610d631a164a59feaf9875e3a1d250225d3a4, code/sd_sampling_exp.py sha256 c68caca2ff309660...
Executed verbatim: SpeculativeTPPSampler (sample, sample_step, standard_sample, rejection_sampling), dpp package,
utils.load_models, the shipped configs and checkpoints. Ours: the driver below, a stub for statsmodels (plot-only
import in utils.py L14-15), CPU device, t_end = 1e6 and max_events = 16 (prefix law of the first 16 events).
Arms (fixed before any output was seen):
  shipped : sample() as pinned.
  fixn    : L322 `.nonzero(as_tuple=True)[0]` -> `[1]` (column index, so n = first rejection), plus reshape(-1) at
            L340/L356 so the partial-acceptance branch runs. Types still unverified.
  ar      : standard_sample(), the authors' AR baseline.
Statistic (A5 analogue): for emitted events j = 1..16, randomised PIT of the interval (continuous CDF, log_cdf) and of
the type (ties ordered by type id) under the TARGET model, read two ways:
  lag     : context row j-1 of get_context(batch, remove_last=False), the conditional both samplers use
            (get_context(...)[:, -1] with the default remove_last=True, L195 and standard_sample).
  trained : context row j, the conditional log_prob trains (row i predicts interval i).
10 u-bins x position groups {1, 2, 3-4, 5-8, 9-16}; max|z| over cells, per arm and per reading.
usage: python3 s4_tppsd.py <repo_root> <config: multi_hawkes|myhawkes|inhomo_poi> <N per arm> <out.jsonl> [arms] [start]
(start: first trajectory index, for shards; seeds depend only on the index, so shards are disjoint.)
Also writes <out.jsonl>.cells.json: per arm and reading, counts [5 groups][10 bins] (merge with merge_cells.py).
"""
import importlib, json, math, os, sys, time, types
import numpy as np
import torch, yaml

REPO, CFG, N, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
ARMS = sys.argv[5].split(",") if len(sys.argv) > 5 and sys.argv[5] else ["shipped", "fixn", "ar"]
START = int(sys.argv[6]) if len(sys.argv) > 6 else 0
CODE = os.path.join(REPO, "code")
sys.path.insert(0, CODE); os.chdir(CODE)
for name in ("statsmodels", "statsmodels.stats", "statsmodels.stats.diagnostic", "statsmodels.tsa",
             "statsmodels.tsa.stattools"):
    sys.modules[name] = types.ModuleType(name)
sys.modules["statsmodels.stats.diagnostic"].acorr_ljungbox = None
sys.modules["statsmodels.tsa.stattools"].bds = None
import hashlib
src = open("sd_sampling_exp.py").read()
assert hashlib.sha256(src.encode()).hexdigest().startswith("c68caca2ff309660"), "pin mismatch"
L322 = "        rejection_indices = (rejected == 1).nonzero(as_tuple=True)[0]"
assert src.split("\n")[321] == L322


L340 = "                result_inter_times = torch.cat([result_inter_times, next_inter_time.unsqueeze(0)])"
L356 = "                        result_marks = torch.cat([result_marks, next_mark])"
assert src.split("\n")[339] == L340 and src.split("\n")[355] == L356


def load_module(fixn):
    # fixn also needs shape fixes in the partial-acceptance branch (L340, L356), which the shipped L322 never reaches
    # and which raises "Tensors must have same number of dimensions" once it is reached.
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
# Some shipped .pkl files carry numpy scalars; allowlist only those (never weights_only=False on third-party pickles).
import numpy.dtypes as _dt
with torch.serialization.safe_globals([(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype,
                                       _dt.Float64DType, _dt.Int64DType, _dt.Float32DType]):
    dataset = dpp.data.load_dataset(config["dataset_name"])
_, _, d_test = dataset.train_val_test_split(seed=config["seed"])
mli, sli = d_test.get_inter_time_statistics()
config.update(num_marks=d_test.num_marks, mean_log_inter_time=mli, std_log_inter_time=sli)
target, draft = mods["shipped"].load_models(config)
# get_dataloader (dataset.py L76) hard-codes torch.Generator('cuda'); its first element with shuffle=False is d_test[0]
# collated by Batch.from_list, which is what we build here on CPU.
init_batch = dpp.data.Batch.from_list([d_test[0]])
gamma = config["sampling"]["gamma"]
samplers = {k: mods[k].SpeculativeTPPSampler(target, draft, gamma=gamma, device="cpu") for k in mods}
K = d_test.num_marks
print(f"config {CFG}: gamma {gamma}, num_marks {K}, encoder {config['model_type']}, N {N}/arm, arms {ARMS}", flush=True)


def pit(batch, rng):
    """u values for events 1..16 under both readings."""
    with torch.no_grad():
        C = target.get_context(batch, remove_last=False)       # rows 0..n+1
        dist = target.get_inter_time_dist(C)
        et = batch.event_times[0]; n = min(16, et.shape[0] - 1)
        tau = (et[1:n + 1] - et[:n]).clamp(1e-10)
        probs = torch.softmax(target.mark_linear(C), dim=-1)[0] if K > 1 else None
        out = {}
        for name, off in (("lag", 0), ("trained", 1)):
            rows = torch.arange(n) + off                       # event j (1-based) -> row j-1 (lag) or j (trained)
            x = torch.full((1, C.shape[1]), 1.0); x[0, rows] = tau
            lc = dist.log_cdf(x)[0, rows].exp().tolist()
            out[f"t_{name}"] = lc
            if K > 1:
                ks = batch.marks[0, 1:n + 1].tolist(); us = []
                if name == "lag":
                    out["k_oe"] = [(int(k), probs[rows[j]].double().tolist()) for j, k in enumerate(ks)]
                for j, k in enumerate(ks):
                    p = probs[rows[j]].double(); us.append(float(p[:k].sum() + rng.random() * p[k]))
                out[f"k_{name}"] = us
    return out


GROUPS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16)]
def maxz(us_by_traj):
    cnt = np.zeros((len(GROUPS), 10)); tot = np.zeros(len(GROUPS))
    for us in us_by_traj:
        for j, u in enumerate(us, start=1):
            g = next(i for i, (a, b) in enumerate(GROUPS) if a <= j <= b)
            cnt[g, min(9, int(u * 10))] += 1; tot[g] += 1
    z = (cnt - tot[:, None] * 0.1) / np.sqrt(np.maximum(tot[:, None] * 0.09, 1e-12))
    i = np.unravel_index(np.argmax(np.abs(z)), z.shape)
    return float(np.abs(z).max()), f"group {GROUPS[i[0]]} bin {i[1] + 1} z {z[i]:+.2f}", z


# Tie-breaking uniforms for the type PIT. Seeded per shard (START): a constant seed made every shard reuse one stream,
# which correlates pooled type counts (A10). Intervals use no uniforms and are unaffected.
rng = np.random.default_rng([20261121, START])
OE = {}
res = {a: {} for a in ARMS}; f = open(OUT, "a"); t0 = time.time()
for i in range(START, START + N):
    for a in ARMS:
        torch.manual_seed(1_000_003 * i + hash(a) % 997)
        s = samplers["fixn" if a == "fixn" else "shipped"]
        if a == "ar":
            b = s.standard_sample(init_batch, 1, 1e6, 16)
        else:
            import contextlib, io
            with contextlib.redirect_stdout(io.StringIO()):     # sample_step prints every step (L328)
                b, _ = s.sample(init_batch, 1, 1e6, 16)
        u = pit(b, rng)
        for k, v in u.items():
            if k != "k_oe": res[a].setdefault(k, []).append(v)
        if "k_oe" in u:
            oe = OE.setdefault(a, np.zeros((3, len(GROUPS), K)))   # observed, expected, variance
            for j, (k, p) in enumerate(u["k_oe"], start=1):
                g = next(gi for gi, (lo, hi) in enumerate(GROUPS) if lo <= j <= hi)
                pv = np.array(p); oe[0, g, k] += 1; oe[1, g] += pv; oe[2, g] += pv * (1 - pv)
        f.write(json.dumps({"i": i, "arm": a, **u}) + "\n")
    if (i + 1 - START) % max(1, N // 20) == 0 or i + 1 - START == N:
        f.flush()
        line = [f"[{time.strftime('%H:%M:%S')}] {i + 1 - START}/{N} ({time.time() - t0:.0f}s)"]
        for a in ARMS:
            line.append(a + " " + " ".join(f"{k}={maxz(v)[0]:.2f}" for k, v in res[a].items()))
        print(" | ".join(line), flush=True)
cells = {a: {k: maxz(v)[2].tolist() for k, v in res[a].items()} for a in ARMS}
counts = {}
for a in ARMS:
    counts[a] = {}
    for k, v in res[a].items():
        c = np.zeros((len(GROUPS), 10), dtype=int)
        for us in v:
            for j, u in enumerate(us, start=1):
                g = next(gi for gi, (lo, hi) in enumerate(GROUPS) if lo <= j <= hi)
                c[g, min(9, int(u * 10))] += 1
        counts[a][k] = c.tolist()
json.dump({"config": CFG, "start": START, "n": N, "arms": ARMS, "counts": counts,
           "type_oe": {a: OE[a].tolist() for a in OE}}, open(OUT + ".cells.json", "w"))
print("FINAL")
for a in OE:
    o, e, v = OE[a]; z = (o - e) / np.sqrt(np.maximum(v, 1e-12))
    print(f"{a:8s} type O-E  max|z| {np.abs(z).max():6.2f}  (groups x marks, no uniforms)", flush=True)
for a in ARMS:
    for k, v in res[a].items():
        m, where, _ = maxz(v); print(f"{a:8s} {k:10s} max|z| {m:6.2f}  {where}", flush=True)
