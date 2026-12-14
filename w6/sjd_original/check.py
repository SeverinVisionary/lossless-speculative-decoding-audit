"""W6 T1 -- SJD original (tyshiwo1/Accelerating-T2I-AR-with-SJD @b389cfb2b6aa228efab32190f98bc13c3fd4b8e6).
Sources are fetched at the pin and sha256-checked, never copied into the repo:
  scheduler/jacobi_iteration_lumina_mgpt.py  133c57bd7e946748c51dc7b7f9f4bee20717effb6725d21a4aa6b12bd6867d29
  scheduler/logit_processor_3dim.py          cabc0240351f6393191875d1647cfcfef1ba8a94ea9a38ec25412978931656b9

Executed verbatim (exec of exact line ranges):
  jacobi_iteration_lumina_mgpt.py L36-1251: set_seed .. sampling_logits2tokens, SpeculativeSampler (L134-315),
    prefix_matching_next_tokens, push_forward_model_kwargs_and_inputs, get_multi_token_for_preparation and the whole
    renew_sampler class, including JacobiSampler._sample (the multi-iteration Jacobi loop, L912-1249) and
    prepare_inputs_for_generation_jacobi (draft/score assembly across iterations, L606-740).
  logit_processor_3dim.py L158-204 (MultiTokensInterleavedTopKLogitsWarper, case B) and L513-538
    (gather_from_split_tensors).
So the outer loop is NOT re-typed here: the authors' _sample drives every Jacobi iteration.

Mocks / shims (ours), each listed:
  * MockLM (the base model class): forward() returns log p(. | generated prefix) for every input position from a
    synthetic context-dependent law (V = 6, Dirichlet(2) rows keyed by crc32 of the generated tokens after the
    prompt); asserts that cache length == cache_position[0] (validates the KV-roll-back glue).
    _has_unfinished_sequences -> cur_len < max_length; _extract_past_from_model_output -> ("past_key_values", ...).
  * MockCache: key_cache/value_cache lists holding token ids (delete_false_key_value L47-54 crops them verbatim);
    passed empty in model_kwargs, as HF generate() pre-builds an empty DynamicCache.
  * torch proxy: torch.cuda.Event / torch.cuda.synchronize no-ops (count_time=True is hard-coded at L1050, CPU run).
  * print / logging no-ops inside the exec'd module (L1218-1223 timing prints).
  * Cache = CacheBase (MockCache's base, for the isinstance at L784). Import-time names only: StaticCache, ModelOutput, Generate*Output, LogitsWarper base = empty classes;
    is_torchdynamo_compiling -> False; MultiTokensVLLogitsProcessor / get_double_cfg_input_ids unused stubs.
  * LP: minimal LogitsProcessorList (list whose __call__ applies each element). Case A: one identity element.
  * _init_new_params(use_chameleon_tokenizer=False, seed=None, do_cfg=False, multi_token_init_scheme='random',
    max_num_new_tokens=W); img_vocab = arange(V). seed=None because seed=42 (default) re-seeds every generate call
    (L1021-1023) and would make every trial identical. Defaults otherwise (jacobi_loop_interval_l=1: generated
    tokens 1-2 are plain samples, Jacobi windows start at token 3).
  * generation_config: do_sample=True, max_length = prompt + 5, no eos stopping criteria.

Cases (fixed before any law was seen):
  A  W = 4 (max_num_new_tokens), no warper. Rejected windows recycle the p-samples drawn under the stale (rejected)
     prefix as next-iteration drafts with stored q = p(.|stale prefix): the cross-iteration q bookkeeping.
  B  W = 3, authors' top-k warper (text_top_k = 3 of V = 6) in logits_processor, as in the pipeline (L456-464):
     target law and residual both pass through the warper (L106, L225-229).
  P  planted defect on case A config: one edit to the executed source, L374
       `unmatched_next_scores = next_token_scores[:, matched_num:]`
     -> `unmatched_next_scores = torch.roll(next_token_scores, 1, dims=1)[:, matched_num:]`
     i.e. each recycled draft carries the q of its predecessor position (an off-by-one in the cross-iteration q).
Statistic (fixed in advance): joint law of generated tokens 3 and 4 (the first two Jacobi-committed tokens),
V^2 = 36 cells, vs the exact target law (sum over tokens 1-2 of the warped chain). Also reported: marginal of
token 5. z = (count - N p) / sqrt(N p (1 - p)), cells with p = 0 reported as count.

usage: python3.12 check.py smoke | run [N=200000] [cases=ABP]
"""
import hashlib, itertools, math, subprocess, sys, time, types, zlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

COMMIT = "b389cfb2b6aa228efab32190f98bc13c3fd4b8e6"
PIN = {"scheduler/jacobi_iteration_lumina_mgpt.py": "133c57bd7e946748c51dc7b7f9f4bee20717effb6725d21a4aa6b12bd6867d29",
       "scheduler/logit_processor_3dim.py": "cabc0240351f6393191875d1647cfcfef1ba8a94ea9a38ec25412978931656b9"}
def fetch(path):
    raw = subprocess.run(["curl", "-fsSL", "--max-time", "60",
                          f"https://raw.githubusercontent.com/tyshiwo1/Accelerating-T2I-AR-with-SJD/{COMMIT}/{path}"],
                         check=True, capture_output=True).stdout
    assert hashlib.sha256(raw).hexdigest() == PIN[path], f"pinned hash mismatch: {path}"
    return raw.decode().split("\n")
JAC = fetch("scheduler/jacobi_iteration_lumina_mgpt.py"); LP3 = fetch("scheduler/logit_processor_3dim.py")

PLANT_OLD = "        unmatched_next_scores = next_token_scores[:, matched_num:]"
PLANT_NEW = "        unmatched_next_scores = torch.roll(next_token_scores, 1, dims=1)[:, matched_num:]"
assert JAC[373] == PLANT_OLD

class TorchProxy:
    cuda = types.SimpleNamespace(Event=lambda **kw: types.SimpleNamespace(record=lambda: None, elapsed_time=lambda o: 0.0),
                                 synchronize=lambda: None)
    def __getattr__(self, k): return getattr(torch, k)
class _Empty: pass
class CacheBase: pass                # stands in for transformers.cache_utils.Cache (isinstance check at L784)
def build(planted):
    src = list(JAC)
    if planted: src[373] = PLANT_NEW
    ns = {"torch": TorchProxy(), "nn": nn, "F": F, "np": np, "math": math, "random": __import__("random"),
          "json": None, "copy": __import__("copy"), "time": time, "print": lambda *a, **k: None,
          "logging": types.SimpleNamespace(info=lambda *a, **k: None)}
    import typing
    for n in ("Optional", "Tuple", "Union", "List", "Dict", "Sequence", "Any"): ns[n] = getattr(typing, n)
    ns["Cache"] = CacheBase
    for n in ("StaticCache", "AttentionMaskConverter", "GenerationConfig", "ModelOutput", "GenerateNonBeamOutput",
              "GenerateEncoderDecoderOutput", "GenerateDecoderOnlyOutput", "StoppingCriteriaList", "LogitsProcessorList",
              "MultiTokensVLLogitsProcessor", "LogitsWarper"):
        ns[n] = type(n, (_Empty,), {})
    ns["is_torchdynamo_compiling"] = lambda: False
    ns["get_double_cfg_input_ids"] = None
    exec(compile("\n".join(LP3[157:204]) + "\n\n" + "\n".join(LP3[512:538]) + "\n", "lp3_L158-204_L513-538", "exec"), ns)
    exec(compile("\n".join(src[35:1251]) + "\n", "jacobi_L36-1251" + ("_PLANTED_L374" if planted else ""), "exec"), ns)
    return ns

V, L0, SEED = 6, 2, 20261117
def law(ctx):
    rs = np.random.RandomState(zlib.crc32(repr(("target", ctx)).encode()) & 0x7FFFFFFF)
    return rs.dirichlet([2.0] * V)
def warp(pv, k):                     # exact law after top-k (ties kept, as L201 `scores < kth`)
    if k is None: return pv
    kth = np.sort(pv)[-k]; w = np.where(pv >= kth, pv, 0.0); return w / w.sum()

NFE = [0]
class MockCache(CacheBase):                   # empty at start, as generate() pre-builds an empty DynamicCache in model_kwargs
    def __init__(self): self.key_cache, self.value_cache = [], []
    def __len__(self): return len(self.key_cache)
    def get_seq_length(self): return self.ids().shape[1]
    def ids(self): return self.key_cache[0][:, 0, :, 0] if self.key_cache else torch.zeros(1, 0, dtype=torch.long)
class MockLM:
    def forward(self, input_ids=None, past_key_values=None, cache_position=None, **kw):
        NFE[0] += 1; cache = past_key_values; start = cache.ids().shape[1]
        assert int(cache_position.reshape(-1)[0]) == start, "cache/cache_position misaligned"
        full = torch.cat((cache.ids(), input_ids), 1)
        cache.key_cache[:] = [full[:, None, :, None].clone()]; cache.value_cache[:] = [full[:, None, :, None].clone()]
        row = full[0].tolist(); out = np.empty((1, full.shape[1] - start, V))
        for t in range(start, full.shape[1]): out[0, t - start] = np.log(law(tuple(row[L0:t + 1])) + 1e-300)
        return types.SimpleNamespace(logits=torch.tensor(out, dtype=torch.float32), past_key_values=cache)
    def _has_unfinished_sequences(self, this_peer_finished, synced_gpus, device=None, cur_len=None, max_length=None):
        return cur_len < max_length
    def _extract_past_from_model_output(self, outputs): return "past_key_values", outputs.past_key_values

class LP(list):
    def __call__(self, ids, scores):
        for f in self: scores = f(ids, scores)
        return scores
class Stop:
    def __iter__(self): return iter(())
    def __call__(self, ids, scores): return torch.zeros(ids.shape[0], dtype=torch.bool)

CASES = {"A": dict(W=4, k=None, planted=False), "B": dict(W=3, k=3, planted=False), "P": dict(W=4, k=None, planted=True)}
def make(c):
    cfg = CASES[c]; ns = build(cfg["planted"])
    cls = ns["renew_sampler"](MockLM)
    m = cls.__new__(cls); nn.Module.__init__(m)
    m.config = types.SimpleNamespace(vocab_size=V, is_encoder_decoder=False, pad_token_id=0)
    m.img_vocab = torch.arange(V)
    m._init_new_params(use_chameleon_tokenizer=False, seed=None, do_cfg=False, multi_token_init_scheme="random",
                       max_num_new_tokens=cfg["W"])
    if cfg["k"] is None: lp = LP([lambda ids, s: s])
    else: lp = LP([ns["MultiTokensInterleavedTopKLogitsWarper"](image_top_k=cfg["k"], text_top_k=cfg["k"],
                                                                image_start_token_id=-5, image_end_token_id=-6)])
    gc = types.SimpleNamespace(_pad_token_tensor=torch.tensor(0), output_attentions=False, output_hidden_states=False,
                               output_scores=False, output_logits=False, return_dict_in_generate=False,
                               max_length=L0 + 5, do_sample=True)
    def trial():
        ids = torch.zeros(1, L0, dtype=torch.long)
        out = m._sample(ids, lp, Stop(), gc, False, None, logits_warper=None,
                        attention_mask=torch.ones(1, L0, dtype=torch.long), use_cache=True,
                        past_key_values=MockCache())
        return out[0, L0:].tolist()
    return trial

def target(k):
    T34, T5 = np.zeros(V * V), np.zeros(V)
    for x1, x2, x3, x4 in itertools.product(range(V), repeat=4):
        w = (warp(law(()), k)[x1] * warp(law((x1,)), k)[x2] * warp(law((x1, x2)), k)[x3]
             * warp(law((x1, x2, x3)), k)[x4])
        if w == 0: continue
        T34[x3 * V + x4] += w; T5 += w * warp(law((x1, x2, x3, x4)), k)
    assert abs(T34.sum() - 1) < 1e-9 and abs(T5.sum() - 1) < 1e-9
    return T34, T5
def zst(cnt, ref, N):
    return [((cnt[i] - N * r) / math.sqrt(N * r * (1 - r))) if r > 0 else (float("inf") if cnt[i] else 0.0)
            for i, r in enumerate(ref)]

def run(N, cases, report=True):
    for c in cases:
        torch.manual_seed(SEED); np.random.seed(SEED)
        NFE[0] = 0; trial = make(c); C34, C5 = np.zeros(V * V), np.zeros(V); t0 = time.process_time(); short = 0
        for _ in range(N):
            g = trial()
            if len(g) < 5: short += 1; continue
            C34[g[2] * V + g[3]] += 1; C5[g[4]] += 1
        dt = time.process_time() - t0
        if not report:
            print(f"smoke case {c}: N={N} cpu {dt:.2f}s ({1e3 * dt / N:.2f} ms/trial) short={short} mean NFE {NFE[0] / N:.2f}", flush=True); continue
        T34, T5 = target(CASES[c]["k"]); n = N - short
        z34, z5 = zst(C34, T34, n), zst(C5, T5, n)
        print(f"case {c} {CASES[c]} N={n} short={short} cpu {dt:.0f}s\n"
              f"  tokens(3,4): TV {0.5 * np.abs(C34 / n - T34).sum():.5f} max|z| {max(map(abs, z34)):.2f} "
              f"top cells emp {np.round(np.sort(C34 / n)[::-1][:4], 4).tolist()} tgt {np.round(np.sort(T34)[::-1][:4], 4).tolist()}\n"
              f"  token 5: emp {np.round(C5 / n, 4).tolist()} tgt {np.round(T5, 4).tolist()} "
              f"TV {0.5 * np.abs(C5 / n - T5).sum():.5f} max|z| {max(map(abs, z5)):.2f}", flush=True)

if __name__ == "__main__":
    torch.set_num_threads(1)
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if mode == "smoke": run(300, "ABP", report=False)
    else: run(int(sys.argv[2]) if len(sys.argv) > 2 else 200000, sys.argv[3] if len(sys.argv) > 3 else "ABP")
