"""Row 29 (DSBD) S4: the authors' beam_speculative_sampling on facebook/opt-125m -> opt-350m, CPU (AI-prepared).

Pin: ZongyueQin/DSBD@1daf13fb8361cf8c774923903efa96548c533d33 (MIT). The authors' `sampling` package is imported
verbatim from <repo_root>; sha256 prefixes are asserted below. Their files are not edited.

Observable: the layer-1 beam set B_1 (the W first-token beams) for one input prompt, which is exactly Thm 3.1's
object (one layer; x~(i) iid ~ p_beam). Not the returned best beam: the DSBD loop (speculative_sampling.py L83) adds
1..gamma+1 tokens per iteration, so it overshoots max_len by a random, content-dependent amount, and the best beam is
chosen with a length-normalised score at that random length (L492, L518). The returned prefix law therefore differs
from a fixed-length baseline even for an exact algorithm; B_1 has no such confound. B_1 does not depend on gamma
(layer 1 is drafted, verified and refilled the same way for any gamma >= 1); gamma = 3 as in evaluation.py L521.

Arms (fixed before any output was seen):
  dsbd     : beam_speculative_sampling as shipped, args as evaluation.py L517-530 (gamma 3, width = num_beams = W,
             min_num_beams = W, extra_sample_cnt -1 -> num_beams, expect_thres 0.9, top_k 10, top_p 0.8).
             min_num_beams = W (in the evaluation grid, L480-487) fixes W_L = W, so B_1 always has W beams.
  dsbd_wr  : dsbd with the draft step switched to the commented-out line kvcache_model.py L826
             (torch.multinomial(..., replacement=True)) instead of L827 (utils.sample, without replacement).
             Done by rebinding kvcache_model.sample, whose only call on this path is L827 (L824 is the unused
             optimization=True branch; L283/L288 are in _generate_with_kvcache, not called by the beam path).
  dsbd_wr2 : every utils.sample draw with replacement, via the authors' own debug switch utils.py L216-217
             ("#    replacement = True" uncommented; the argmax swap L224-226 is kept). Covers drafts (L827) and the
             refill (speculative_sampling.py L417). Expected to match iid_T2; a prediction, not a validity gate.
  beam_ar  : random_width_beam_sampling (autoregressive_sampling.py L63-207) as called in evaluation.py L637-640,
             max = min = W; B_1 = the first sample() draw (L138), tokens t % vocab (L144).
  iid_T2   : Thm 3.1's target for the code's own p_beam: W i.i.d. draws from p2 = T(log T(logits)), T = norm_logits
             (utils.py L180-208, top_k 10, top_p 0.8, temperature 1). The target cache warps each row (kvcache_model.py
             L77) and the verifier warps again over the beam x vocab joint (speculative_sampling.py L217, L224).
  iid_T1   : Eq. 1 with a single warp: W i.i.d. draws from p1 = T(logits) (one norm_logits, as kvcache L77).
             p1 != p2 in general (top-p applied twice truncates the nucleus again); reported, not a DSBD gate.

Shims (all outside the authors' files):
  1. Models load in float32 on CPU with OPTForCausalLM from the repo (sampling/models/modeling_opt.py), not float16
     with device_map="auto" (evaluation.py L198-233): CPU only, no accelerate.
  2. Observation hooks rebind speculative_sampling.get_num_acc_prob, speculative_sampling.sample and
     autoregressive_sampling.sample with wrappers that call the original function, read the caller frame's locals,
     and, once B_1 is fixed, raise Abort (a BaseException, so the authors' `except Exception` at L511 does not catch
     it). Abort skips layers >= 2 only; B_1 is final when it is read:
       accept branch: at the layer-2 call of get_num_acc_prob (L248, i == 1), `accept` still holds layer 1's
         (reassigned only at L273); all W drafts were accepted, B_1 = all_next_token[0].
       refill branch (layer 1 not fully accepted): at L423 (new_t = sample(cur_p_prob, 1)), B_1 = t with
         t[acc_cnt] = new_t (L417-424).
     At the layer-1 call (i == 0) the hook also records p_next_token_scores (the verifier's p_beam) and q_prob
     (the draft's q) for the exact checks in merge_dsbd.py.
  3. dsbd_wr / dsbd_wr2 rebind module-level `sample` names as described above.

usage:
  python3 -I s4_dsbd.py <repo_root> <models_dir> smoke <out.json>
  python3 -I s4_dsbd.py <repo_root> <models_dir> run <N> <START> <out.json> [arms] [cfgs]
arms: comma list, default all six; "arm:C" runs that arm only for the first C indices of the shard. cfgs: W2,W3.
models_dir holds opt-125m/ and opt-350m/ (HF snapshots). Seeds depend only on (cfg, prompt, arm, index), so shards
with disjoint [START, START+N) are disjoint. Loop order is round-robin over (cfg, prompt, arm) inside each index, so a
deadline (env DSBD_DEADLINE_S, seconds of wall time) leaves balanced partial counts. Output JSON is rewritten every
60 s; merge with merge_dsbd.py.
"""
import hashlib, inspect, json, os, random, sys, time

REPO, MODELS, MODE = sys.argv[1], sys.argv[2], sys.argv[3]
if MODE == "smoke":
    N, START, OUT = 1, 0, sys.argv[4]  # one index: every arm x cfg x prompt once
    ARMS_ARG, CFGS_ARG = "", ""
else:
    N, START, OUT = int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    ARMS_ARG = sys.argv[7] if len(sys.argv) > 7 else ""
    CFGS_ARG = sys.argv[8] if len(sys.argv) > 8 else ""
DEADLINE = float(os.environ.get("DSBD_DEADLINE_S", "1e18"))
T0 = time.time()

PIN = "1daf13fb8361cf8c774923903efa96548c533d33"
SHA = {"sampling/speculative_sampling.py": "34e5f309f2887859", "sampling/kvcache_model.py": "91e466a656ef33ea",
       "sampling/utils.py": "d79a07642d4385ac", "sampling/autoregressive_sampling.py": "42ed8cf1ed01df2f",
       "sampling/__init__.py": "694dc46b67b9f796", "sampling/models/modeling_opt.py": "0af18a594b0fa9ad"}
for f, h in SHA.items():
    got = hashlib.sha256(open(os.path.join(REPO, f), "rb").read()).hexdigest()
    assert got.startswith(h), f"pin mismatch {f}: {got[:16]} != {h}"

import torch
torch.set_num_threads(1)
sys.path.insert(0, REPO)
import sampling  # noqa: E402  (the authors' package, verbatim)
# sampling/__init__.py rebinds the names speculative_sampling / autoregressive_sampling to functions, so the
# submodules are taken from sys.modules
SS = sys.modules["sampling.speculative_sampling"]
KM = sys.modules["sampling.kvcache_model"]
AR = sys.modules["sampling.autoregressive_sampling"]
U = sys.modules["sampling.utils"]
from sampling.models.modeling_opt import OPTForCausalLM  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
import transformers  # noqa: E402

# line checks for the hook and repair sites
km_src = open(KM.__file__).read().split("\n")
assert km_src[825].strip() == "#            next_tokens = torch.multinomial(probs, num_samples=num_beams, replacement=True)".strip()
assert km_src[826].strip() == "next_tokens = sample(probs, num_beams)"
ss_src = open(SS.__file__).read().split("\n")
assert ss_src[416].strip() == "t = sample(p_next_token_scores, num_samples = extra_sample_cnt)"
assert ss_src[422].strip() == "new_t = sample(cur_p_prob, num_samples = 1)"
assert ss_src[247].strip().startswith("p_width, e_width = get_num_acc_prob(p_next_token_scores,")
assert ss_src[272].strip() == "accept = from_valid_beam.clone()"

TOP_K, TOP_P, TEMP, GAMMA, THRES = 10, 0.8, 1, 3, 0.9
CFGS = {"W2": 2, "W3": 3}
if CFGS_ARG:
    CFGS = {c: CFGS[c] for c in CFGS_ARG.split(",")}
ARMS = ["dsbd", "dsbd_wr", "dsbd_wr2", "beam_ar", "iid_T2", "iid_T1"]
CAPS = {}  # arm -> run only for indices k < START + cap (arm spec "beam_ar:200")
if ARMS_ARG:
    ARMS = []
    for a in ARMS_ARG.split(","):
        nm, _, cap = a.partition(":")
        ARMS.append(nm)
        if cap:
            CAPS[nm] = int(cap)
PROMPTS = [
    "The weather today is",
    "My favorite food is",
    "She opened the door and",
    "In the morning, I usually",
    "It was a",
    "He looked up at the sky and",
    "Once upon a time, there was a",
    "The meeting was postponed because",
]

ORIG = {"ss_sample": SS.sample, "ss_gnap": SS.get_num_acc_prob, "km_sample": KM.sample, "ar_sample": AR.sample}

# dsbd_wr2: the authors' utils.sample with their debug switch (L216-217) turned on
_src = inspect.getsource(U.sample)
assert _src.count("#    replacement = True") == 1
_ns = dict(U.__dict__)
exec(compile(_src.replace("#    replacement = True", "    replacement = True"), U.__file__ + " [L217 switch on]",
             "exec"), _ns)
SAMPLE_WR2 = _ns["sample"]


def sample_l826(probs, num_samples=1):
    # kvcache_model.py L826 (commented out in the pin): torch.multinomial(probs, num_samples=num_beams, replacement=True)
    return torch.multinomial(probs, num_samples=num_samples, replacement=True)


class Abort(BaseException):
    pass


CAP = {}


def _is_bss(f):
    return f.f_code.co_name == "beam_speculative_sampling" and f.f_code.co_filename == SS.__file__


def gnap_hook(*a, **k):
    f = sys._getframe(1)
    if _is_bss(f):
        L = f.f_locals
        if L["i"] == 0:
            CAP["p"] = a[0].detach().clone()
            CAP["q"] = a[1].detach().clone()
        elif L["i"] == 1:
            acc = L["accept"]
            assert bool(acc.all()) and int(L["acc_cnt"]) == acc.numel(), "layer 1 not fully accepted at i == 1"
            CAP["beams"] = [int(x) for x in L["all_next_token"][0]]
            CAP["branch"] = "accept"
            raise Abort
    return ORIG["ss_gnap"](*a, **k)


def make_ss_sample(base):
    def hook(probs, num_samples=1):
        ret = base(probs, num_samples)
        f = sys._getframe(1)
        if _is_bss(f):
            L = f.f_locals
            assert L["max_l"] == 0, "post-loop sample with layer 1 accepted (unexpected before abort)"
            ln = f.f_lineno
            assert ln in (417, 423), f"unexpected sample call at L{ln}"
            if ln == 423:
                t = L["t"].clone()
                acc_cnt = int(L["acc_cnt"])
                t[acc_cnt] = ret.view(-1)[0]
                V = L["vocab_size"]
                assert bool((t < V).all()), "layer-1 refill drew from a beam other than the prompt"
                CAP["beams"] = [int(x) for x in t % V]
                CAP["branch"] = f"refill{acc_cnt}"
                raise Abort
        return ret
    return hook


def ar_hook(probs, num_samples=1):
    ret = ORIG["ar_sample"](probs, num_samples)
    f = sys._getframe(1)
    if f.f_code.co_name == "random_width_beam_sampling":
        V = probs.size(-1) // num_samples  # num_samples == W == number of identical prompt rows at step 1
        CAP["beams"] = [int(x) for x in ret.view(-1) % V]
        CAP["branch"] = "ar"
        raise Abort
    return ret


def install(arm):
    SS.get_num_acc_prob = gnap_hook
    AR.sample = ar_hook
    if arm == "dsbd":
        SS.sample, KM.sample = make_ss_sample(ORIG["ss_sample"]), ORIG["km_sample"]
    elif arm == "dsbd_wr":
        SS.sample, KM.sample = make_ss_sample(ORIG["ss_sample"]), sample_l826
    elif arm == "dsbd_wr2":
        SS.sample, KM.sample = make_ss_sample(SAMPLE_WR2), SAMPLE_WR2
    else:
        SS.sample, KM.sample = make_ss_sample(ORIG["ss_sample"]), ORIG["km_sample"]


tok = AutoTokenizer.from_pretrained(os.path.join(MODELS, "opt-125m"))
tok2 = AutoTokenizer.from_pretrained(os.path.join(MODELS, "opt-350m"))
assert tok.get_vocab() == tok2.get_vocab()  # evaluation.py L171-178
small = OPTForCausalLM.from_pretrained(os.path.join(MODELS, "opt-125m"), torch_dtype=torch.float32).eval()
large = OPTForCausalLM.from_pretrained(os.path.join(MODELS, "opt-350m"), torch_dtype=torch.float32).eval()
IDS = [tok.encode(s, return_tensors="pt") for s in PROMPTS]  # evaluation.py L253 (no truncation needed)

# exact layer-1 laws from our own forward of the same model, with the authors' norm_logits
EXACT = {}
with torch.no_grad():
    for pi, ids in enumerate(IDS):
        lg = large(ids).logits[0, -1].float()
        p1 = U.norm_logits(lg.view(1, -1).clone(), TEMP, TOP_K, TOP_P)[0]
        p2 = U.norm_logits(p1.log().view(1, -1), TEMP, TOP_K, TOP_P)[0]
        EXACT[pi] = {"T1": p1, "T2": p2}
        for cfg, W in CFGS.items():
            # beam_ar step-1 cell law (autoregressive_sampling.py L123, L131-132): W identical prompt rows,
            # warped jointly over the flattened W x vocab vector; cell index = row * vocab + token
            EXACT[pi]["AR_" + cfg] = U.norm_logits(torch.log_softmax(lg, -1).repeat(W).view(1, -1),
                                                   TEMP, TOP_K, TOP_P)[0]


def sparse(v):
    nz = torch.nonzero(v > 0).view(-1)
    return {int(i): float(v[i]) for i in nz}


def seed_of(cfg, pi, arm, k):
    return int(hashlib.sha256(f"{cfg}|{pi}|{arm}|{k}".encode()).hexdigest()[:15], 16)


def one(arm, W, pi):
    CAP.clear()
    ids = IDS[pi]
    if arm.startswith("iid"):
        pr = EXACT[pi]["T2" if arm == "iid_T2" else "T1"]
        return [int(x) for x in torch.multinomial(pr, W, replacement=True)], "iid"
    install(arm)
    try:
        if arm == "beam_ar":
            AR.random_width_beam_sampling(ids, large, 1, max_num_beams=W, min_num_beams=W,
                                          eos_token_id=tok.eos_token_id, top_k=TOP_K, top_p=TOP_P,
                                          pad_token_id=tok.pad_token_id)
        else:
            SS.beam_speculative_sampling(ids, small, large, eos_token_id=tok.eos_token_id,
                                         pad_token_id=tok.pad_token_id, max_len=20, gamma=GAMMA, width=W,
                                         num_beams=W, min_num_beams=W, extra_sample_cnt=-1, expect_thres=THRES,
                                         top_k=TOP_K, top_p=TOP_P, random_seed=123, details=True)
        raise RuntimeError("run finished without B_1 being captured")
    except Abort:
        pass
    assert len(CAP["beams"]) == W, CAP
    return CAP["beams"], CAP["branch"]


res = {"pin": PIN, "mode": MODE, "start": START, "n_req": N, "prompts": PROMPTS,
       "params": {"top_k": TOP_K, "top_p": TOP_P, "temperature": TEMP, "gamma": GAMMA, "expect_thres": THRES,
                  "cfgs": CFGS, "extra_sample_cnt": -1, "dtype": "float32"},
       "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                    "transformers": transformers.__version__},
       "vocab": int(EXACT[0]["T1"].numel()),
       "exact": {str(pi): {kk: sparse(vv) for kk, vv in EXACT[pi].items()} for pi in EXACT},
       "counts": {}, "timing": {}}


def save():
    tmp = OUT + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(res, fh)
    os.replace(tmp, OUT)


last = time.time()
stopped = False
for k in range(START, START + N):
    for cfg, W in CFGS.items():
        for pi in range(len(PROMPTS)):
            for arm in ARMS:
                if arm in CAPS and k >= START + CAPS[arm]:
                    continue
                s = seed_of(cfg, pi, arm, k)
                torch.manual_seed(s)
                random.seed(s)
                t0 = time.process_time()
                beams, branch = one(arm, W, pi)
                dt = time.process_time() - t0
                tm = res["timing"].setdefault(arm, [0.0, 0])
                tm[0] += dt
                tm[1] += 1
                c = res["counts"].setdefault(cfg, {}).setdefault(str(pi), {}).setdefault(
                    arm, {"n": 0, "ms": {}, "slot": [{} for _ in range(W)], "branch": {}})
                c["n"] += 1
                key = ",".join(str(x) for x in sorted(beams))
                c["ms"][key] = c["ms"].get(key, 0) + 1
                for j, x in enumerate(beams):
                    c["slot"][j][str(x)] = c["slot"][j].get(str(x), 0) + 1
                c["branch"][branch] = c["branch"].get(branch, 0) + 1
                if arm.startswith("dsbd") and "p" in CAP:
                    e = res["exact"][str(pi)]
                    if "p_code" not in e:
                        e["p_code"] = sparse(CAP["p"].float())
                        V = CAP["p"].numel()
                        e["q_code"] = sparse(CAP["q"][:V].float())
                        e["max_abs_p_code_minus_T2"] = float((CAP["p"].float() - EXACT[pi]["T2"]).abs().max())
                        e["max_abs_T1_minus_T2"] = float((EXACT[pi]["T1"] - EXACT[pi]["T2"]).abs().max())
                if time.time() - T0 > DEADLINE:
                    stopped = True
                    break
            if stopped:
                break
        if stopped:
            break
    if time.time() - last > 60:
        save()
        last = time.time()
    if stopped:
        break
res["stopped_by_deadline"] = stopped
res["wall_s"] = time.time() - T0
save()
print(f"done mode={MODE} start={START} wall {res['wall_s']:.1f}s stopped={stopped}")
for arm, (tt, nn) in res["timing"].items():
    print(f"  {arm:9s} {nn:6d} runs  {tt / max(nn, 1):.4f} CPU-s/run")
for pi, e in res["exact"].items():
    print(f"  prompt {pi}: |supp T1| {len(e['T1'])} |supp T2| {len(e['T2'])}"
          f" |p_code - T2|max {e.get('max_abs_p_code_minus_T2', float('nan')):.2e}"
          f" |supp q| {len(e.get('q_code', {}))}")
