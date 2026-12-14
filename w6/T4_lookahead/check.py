"""W6 T4 -- Lookahead decoding (hao-ai-lab/LookaheadDecoding @eed010da9c7b1867912675d480feec5629e0c2d0, Apache-2.0;
fetched at the pin and sha256-checked, not copied here).

Pin: lade/decoding.py sha256 dbbfbf3d07e93e65261df845ad7e25ae9f25d154fa7b01b1385c6971e6b9825f
Executed verbatim: lade/decoding.py L1-692 (module imports and globals, the n-gram pool helpers
`update_token_map` / `append_new_generated_pool` / `fill_pool_with_prompt` / `filter_window`, and the whole sampling
loop `jacobi_sample_multilevel`, whose verification branch L484-546 is the rule under test: point-mass n-gram
candidates, accept candidate token w.p. min(1, p(x)), on rejection zero p(x) and renormalise, filter the
surviving candidates to those sharing the accepted token, fall back to a sample from the residual).
Real (not mocked): transformers 4.55 LogitsProcessorList / TemperatureLogitsWarper / TopKLogitsWarper,
StoppingCriteriaList / MaxLengthCriteria; Python `random` and torch RNGs as the code uses them.
Mocked (ours, the model side only), as `self`:
  - `prepare_inputs_for_generation`: as lade/models/modeling_llama.py L1610-1620 (position ids from the attention
    mask, last token when a cache exists); it also stashes the full input_ids for a consistency assertion.
  - `jforward_multilevel`: lays out [context, lookahead window levels 0..fill_level, guess n-grams] exactly as
    modeling_llama.py L1488-1513 and returns the fields L1570-1606 define (out_logits, inp_logits, guess_logits,
    kvcache_len, step_len, past_key_values). Logits are log-probabilities of synthetic laws: out_logits = log p(ctx);
    guess_logits[o + j] = log p(ctx + ngram[0..j]); inp_logits[i] = log p(ctx + (window_token_i,)) (a deterministic
    stand-in for the lookahead branch: it only feeds argmax into the window and the n-gram pool).
    The KV "cache" stores token ids in k; the code's own KV copy (L583-590) therefore decides the next context, and
    the mock asserts that context == the input_ids the code holds.
  - `_update_model_kwargs_for_generation`: stores past_key_values, appends one attention-mask column (HF behaviour).
  - generation_config (eos None, pad None, return_dict_in_generate False), config.is_encoder_decoder False.
Synthetic laws: p(ctx) = Dirichlet(2) row keyed by crc32 of (salt "target", generated-token tuple). Target law of a
step = the warper chain applied to log p(ctx) (temperature, then top-k).

Statistic (fixed before any law was seen): the joint law of the two generated tokens at 0-based generated indices
(s, s+1), where s = LEVEL-2 for cases A, B (the first two tokens the first verification round commits; tokens before s
come from the fill rounds L458-480, which never verify) and s = 2 for case C. Target = exact marginal of those two
positions under the step law (enumerated over the s earlier tokens). Also the s-th token marginal.

Cases:
  A  V=4, LEVEL=3, WINDOW=3, GUESS_SET_SIZE=3, POOL_FROM_PROMPT=1, T=1. Prompt chosen so every key holds 3 n-grams,
     two of which share their first token (exercises L509-521 candidate filtering, L525-526 residual, L530 switch).
  B  V=5, LEVEL=4, WINDOW=4, GUESS_SET_SIZE=4, POOL_FROM_PROMPT=1, Temperature 0.8 + TopK 3 (zeros in p: drafted
     tokens outside top-k), 3-token n-grams.
  C  V=4, LEVEL=3, WINDOW=3, GUESS_SET_SIZE=3, POOL_FROM_PROMPT=0, T=1: candidates come only from the pool the code
     builds from model outputs (update_token_map, L553) in earlier rounds; multi-round.
Planted defect (case A settings): decoding.py L525 `probs_next[draft_guess] = 0` replaced by `pass`, i.e. every
candidate is tested against the unmodified p and the fallback samples from p, not the residual (the
"independent candidate tests" failure class).

usage: python3.12 check.py smoke | run [N=200000] [cases=ABCP]
"""
import hashlib, itertools, math, random, subprocess, sys, time, types, zlib
import numpy as np
import torch

torch.set_num_threads(1)
COMMIT = "eed010da9c7b1867912675d480feec5629e0c2d0"
PIN = {"lade/decoding.py": "dbbfbf3d07e93e65261df845ad7e25ae9f25d154fa7b01b1385c6971e6b9825f"}
SEED = 20261117


def fetch(path):
    raw = subprocess.run(["curl", "-fsSL", "--max-time", "60",
                          f"https://raw.githubusercontent.com/hao-ai-lab/LookaheadDecoding/{COMMIT}/{path}"],
                         check=True, capture_output=True).stdout
    assert hashlib.sha256(raw).hexdigest() == PIN[path], f"pinned hash mismatch: {path}"
    return raw.decode().split("\n")


SRC = fetch("lade/decoding.py")
PLANT_LINE = 525 - 1
assert SRC[PLANT_LINE].strip() == "probs_next[draft_guess] = 0", SRC[PLANT_LINE]


def load(planted):
    lines = list(SRC[:692])
    if planted:
        ind = lines[PLANT_LINE][:len(lines[PLANT_LINE]) - len(lines[PLANT_LINE].lstrip())]
        lines[PLANT_LINE] = ind + "pass"
    ns = {"__name__": "lade_decoding"}
    exec(compile("\n".join(lines) + "\n", "decoding_L1-692" + ("_planted" if planted else ""), "exec"), ns)
    return ns


NS = {False: load(False), True: load(True)}
from transformers import (LogitsProcessorList, TemperatureLogitsWarper, TopKLogitsWarper,
                          StoppingCriteriaList, MaxLengthCriteria)

_LAW = {}
def law(V, ctx):
    key = (V, ctx)
    r = _LAW.get(key)
    if r is None:
        rs = np.random.RandomState(zlib.crc32(repr(("target", V, ctx)).encode()) & 0x7FFFFFFF)
        r = _LAW[key] = rs.dirichlet([2.0] * V)
    return r


class MockLM:
    """The model side of `self` in jacobi_sample_multilevel (see module docstring)."""
    def __init__(self, V, L0):
        self.V, self.L0, self.vocab_size = V, L0, V
        self.generation_config = types.SimpleNamespace(pad_token_id=None, eos_token_id=None, output_scores=False,
                                                       output_attentions=False, output_hidden_states=False,
                                                       return_dict_in_generate=False)
        self.config = types.SimpleNamespace(is_encoder_decoder=False)
        self.calls = self.guess_calls = self.ngrams = 0

    def logp(self, ids):
        return np.log(law(self.V, tuple(ids[self.L0:])) + 1e-300)

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, **kw):
        self._full = input_ids[0].tolist()
        ids = input_ids[:, -1:] if past_key_values else input_ids
        pos = attention_mask.long().cumsum(-1) - 1
        pos.masked_fill_(attention_mask == 0, 1)
        if past_key_values:
            pos = pos[:, -ids.shape[1]:]
        return {"input_ids": ids, "position_ids": pos, "past_key_values": past_key_values,
                "attention_mask": attention_mask, "use_cache": True}

    def jforward_multilevel(self, input_ids=None, past_tokens=None, guess_tokens=None, guess_size=2, level=3,
                            fill_level=-1, attention_mask=None, past_key_values=None, **kw):
        self.calls += 1
        assert level == len(past_tokens) + 1 and guess_size == level - 1 and fill_level != -1
        cache = [] if past_key_values is None else [int(t) for t in past_key_values[0][0][0, 0, :, 0].tolist()]
        ctx = cache + input_ids[0].tolist()
        assert ctx == self._full, "KV bookkeeping diverged from input_ids"
        assert attention_mask.size(1) == len(ctx)
        all_past = []
        for ll in range(fill_level + 1):
            all_past += past_tokens[ll]
        guess = list(guess_tokens) if guess_tokens is not None else []
        if guess:
            self.guess_calls += 1; self.ngrams += len(guess) // guess_size
        seq = ctx + all_past + guess
        step_len = len(seq)
        k = torch.tensor(seq, dtype=torch.float64).view(1, 1, -1, 1)
        ret = types.SimpleNamespace(past_key_values=[(k, k.clone())], kvcache_len=len(ctx), step_len=step_len)
        ret.out_logits = torch.tensor(self.logp(ctx), dtype=torch.float32)[None]
        window = past_tokens[fill_level]
        ret.inp_logits = torch.tensor(np.stack([self.logp(ctx + [w]) for w in window]), dtype=torch.float32)[None]
        if guess:
            rows = []
            for o in range(0, len(guess), guess_size):
                for j in range(guess_size):
                    rows.append(self.logp(ctx + guess[o:o + j + 1]))
            ret.guess_logits = torch.tensor(np.stack(rows), dtype=torch.float32)[None]
        return ret

    def _update_model_kwargs_for_generation(self, outputs, model_kwargs, is_encoder_decoder=False):
        model_kwargs["past_key_values"] = outputs.past_key_values
        am = model_kwargs["attention_mask"]
        model_kwargs["attention_mask"] = torch.cat([am, am.new_ones((am.shape[0], 1))], dim=-1)
        return model_kwargs


CASES = {
    #     V  LEVEL WIN GSS POOL  T    topk  s   prompt
    "A": (4, 3, 3, 3, 1, 1.0, 0, 1, [0, 1, 2, 0, 1, 3, 0, 2, 1, 1, 0, 2, 1, 0, 3, 1, 2, 0, 2, 3, 1, 2, 3, 0, 2, 0, 1,
                                     3, 2, 0, 3, 2, 1, 3, 0, 3]),
    "B": (5, 4, 4, 4, 1, 0.8, 3, 2, [0, 1, 2, 3, 0, 1, 2, 4, 0, 1, 3, 2, 1, 0, 2, 3, 1, 0, 2, 4, 2, 0, 1, 3, 2, 0, 3,
                                     1, 3, 1, 0, 2, 3, 1, 4, 0, 4, 2, 1, 0, 4, 2, 3, 1, 2, 4]),
    "C": (4, 3, 3, 3, 0, 1.0, 0, 2, [0, 1, 2, 3, 1, 0, 3, 2]),
}
CASES["P"] = CASES["A"]          # planted variant runs on case A's settings


def warpers(T, topk):
    w = [TemperatureLogitsWarper(T)]
    if topk:
        w.append(TopKLogitsWarper(topk))
    return LogitsProcessorList(w)


def step_law(V, ctx, T, topk):
    lp = np.log(law(V, ctx)) / T
    if topk:
        cut = np.sort(lp)[-topk]
        lp = np.where(lp < cut, -np.inf, lp)
    e = np.exp(lp - lp.max())
    return e / e.sum()


def target_pair(V, s, T, topk):
    out = np.zeros(V * V)
    for pre in itertools.product(range(V), repeat=s):
        w = math.prod(step_law(V, pre[:i], T, topk)[pre[i]] for i in range(s))
        a = step_law(V, pre, T, topk)
        for x in range(V):
            b = step_law(V, pre + (x,), T, topk)
            out[x * V:(x + 1) * V] += w * a[x] * b
    return out


def trial(c, model_cache={}):
    V, LEVEL, W, GSS, POOL, T, topk, s, prompt = CASES[c]
    ns = NS[c == "P"]
    ns["CONFIG_MAP"].clear()
    ns["CONFIG_MAP"].update({"WINDOW_SIZE": W, "GUESS_SET_SIZE": GSS, "LEVEL": LEVEL, "POOL_FROM_PROMPT": POOL,
                             "ALWAYS_FWD_ONE": 1, "DEBUG": 0, "DIST_WORKERS": 1, "LOCAL_RANK": 0, "USE_FLASH": 0})
    m = model_cache.get(c)
    if m is None:
        m = model_cache[c] = MockLM(V, len(prompt))
    L0 = len(prompt)
    ids = torch.tensor([prompt], dtype=torch.long)
    out = ns["jacobi_sample_multilevel"](
        m, ids, logits_warper=warpers(T, topk),
        stopping_criteria=StoppingCriteriaList([MaxLengthCriteria(max_length=L0 + s + 2)]),
        attention_mask=torch.ones(1, L0, dtype=torch.long))
    g = out[0, L0:].tolist()
    assert len(g) == s + 2, g
    return g[s], g[s + 1], m


def zstats(counts, ref, N):
    return [(counts[v] - N * ref[v]) / math.sqrt(max(N * ref[v] * (1 - ref[v]), 1e-12)) for v in range(len(ref))
            if ref[v] > 0 or counts[v] > 0]


def run(N, cases):
    random.seed(SEED); torch.manual_seed(SEED)
    for c in cases:
        V, LEVEL, W, GSS, POOL, T, topk, s, prompt = CASES[c]
        cnt = np.zeros(V * V)
        t0 = time.process_time()
        for _ in range(N):
            a, b, m = trial(c)
            cnt[a * V + b] += 1
        tgt = target_pair(V, s, T, topk)
        tgt1 = tgt.reshape(V, V).sum(1); c1 = cnt.reshape(V, V).sum(1)
        z2, z1 = zstats(cnt, tgt, N), zstats(c1, tgt1, N)
        print(f"case {c}{' (planted L525)' if c == 'P' else ''} N={N} stat=gen tokens ({s},{s+1}): "
              f"token-{s} freq {np.round(c1 / N, 5).tolist()} target {np.round(tgt1, 5).tolist()} "
              f"TV {0.5 * np.abs(c1 / N - tgt1).sum():.5f} max|z| {max(map(abs, z1)):.2f} | "
              f"pair TV {0.5 * np.abs(cnt / N - tgt).sum():.5f} max|z| vs target {max(map(abs, z2)):.2f} "
              f"| verify-rounds-with-candidates/trial {m.guess_calls / N:.3f} cpu {time.process_time() - t0:.1f}s",
              flush=True)
        m.guess_calls = m.calls = m.ngrams = 0


def smoke():
    random.seed(SEED); torch.manual_seed(SEED)
    for c in "ABCP":
        n = 300
        t0 = time.process_time()
        for _ in range(n):
            _, _, m = trial(c)
        dt = (time.process_time() - t0) / n
        print(f"smoke case {c}: {n} trials ok, forward calls/trial {m.calls / n:.2f}, rounds with n-gram "
              f"candidates/trial {m.guess_calls / n:.2f}, candidates per such round "
              f"{m.ngrams / max(m.guess_calls, 1):.2f}, cpu {dt * 1e3:.2f} ms/trial -> N=200000: "
              f"{dt * 2e5 / 60:.1f} min", flush=True)
        m.guess_calls = m.calls = m.ngrams = 0


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if mode == "smoke":
        smoke()
    else:
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 200000, sys.argv[3] if len(sys.argv) > 3 else "ABCP")
