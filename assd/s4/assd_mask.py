#!/usr/bin/env python3
"""q38a ASSD S4 (row 35): mask-token mass on the authors' checkpoint, and the per-row bias it causes in the shipped code.
AI-prepared 2026-12-14, before any run of this job.

Question (Tier-3 open item): the shipped speculative_decoding.py zeroes probs[:, <mask>] in the draft and oracle rows
without renormalising (L135, L176) and uses those rows in the ratio (L192-194) and the residual (L205-207). The S3 toy
(../toy_assd.py) bounds the resulting TV by the mask mass: <= 7e-3 at mass <= 0.01, about 6e-2 at 0.1. Both shipped
scripts run `python -O`, so the asserts that mass < 1e-2 (L134, L175) never fire. This job measures the mass on the
authors' checkpoint in the authors' own speculative-decoding setting.

Pins: gabeguo/any-order-speculative-decoding@4af4e00f7e99e09f268cbb0335d77a64c9b719dc (MIT); files fetched at that
commit and sha256-checked. Model: therealgabeguo/ASARM, branch `nlp` = HF commit 71d296249a9baae2806dffb2a3aafeaa3acd8bc1
(the branch _run_speculative_decoding.sh uses). Tokenizer xlnet/xlnet-base-cased. Data: Salesforce/wikitext
wikitext-2-raw-v1 test, packed to 512 tokens by the authors' PackedDataset. Settings of _run_speculative_decoding.sh:
start_percentage 0.05, k 5, T 1, eps 0, r_atol 0; order sigma from the authors' create_pos_to_rank (extracted by ast).

The authors' speculative_decoding() runs unchanged, compiled with optimize=1 (asserts stripped, as under `python -O`).
The model is wrapped: the wrapper calls the model, returns its output unchanged, and records, for each call, the
softmax rows. Calls alternate draft (parallel perm mask) and oracle (GT perm mask) within a step; the last step has a
draft call only. For every oracle row j of a step it computes, from the recorded draft row d and oracle row g:
  m_d = d[<mask>], m_g = g[<mask>];
  the law the shipped code emits at that position if it is reached: A(x) = d'(x) min(1, g0(x)/d0(x)) plus
  rho * normalise(max(g0 - d0, 0)), where d0, g0 are the rows with <mask> zeroed (unnormalised), d' = d0/sum d0 (what
  torch.multinomial samples) and rho = 1 - sum A; crash probability = rho when max(g0 - d0, 0) is all zero;
  the target law g' = g0 / sum g0 (what regular_decoding samples); TV(code row, g').
Row j = 0 has d = g up to float error, so its TV is 0 by construction; it is reported separately.

N: ASSD_N trials (default 200, the authors ran 700), safety stop ASSD_MINUTES (default 40). Seeds: torch.manual_seed(trial).
Output: progress lines, then one JSON summary line starting `SUMMARY ` on stdout; per-row records in
<runtime>/assd_rows.jsonl.gz.
"""
import ast, gzip, hashlib, json, math, os, subprocess, sys, time, types, urllib.request

REPO = "gabeguo/any-order-speculative-decoding"
COMMIT = "4af4e00f7e99e09f268cbb0335d77a64c9b719dc"
FILES = {
    "speculative_decoding.py": "8b420a0091853809be64217dcf4710a8436f8a4849e427f5128a35406b71d039",
    "context_ngram.py": "b3ed314eaeeca77b5dbbd022a40a620ae56ef6cbe80433baafde0851760d64b9",
    "packed_dataset.py": "268ec3abcf5715a6ce304d80b0399d8528c32ae8825dcb489cd43b1f56ddfade",
    "finetune_xlnet_distributed.py": "188013ea4e06d7b1418c13a4108ecc10819dfe603cf76f0930d92b3fcfd5b748",
}
HF_MODEL, HF_REV = "therealgabeguo/ASARM", "71d296249a9baae2806dffb2a3aafeaa3acd8bc1"
MASK = 6
N = int(os.environ.get("ASSD_N", "200"))
MINUTES = float(os.environ.get("ASSD_MINUTES", "40"))
WORK = os.environ.get("ASSD_WORK", "<runtime>/assd_work")
OUT = os.environ.get("ASSD_OUT", "<runtime>/assd_rows.jsonl.gz")


def log(*a):
    print(time.strftime("%H:%M:%SZ", time.gmtime()), *a, flush=True)


def fetch():
    os.makedirs(WORK, exist_ok=True)
    src = {}
    for f, h in FILES.items():
        b = urllib.request.urlopen(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{f}", timeout=60).read()
        assert hashlib.sha256(b).hexdigest() == h, f"sha256 mismatch {f}"
        src[f] = b.decode()
    return src


def load_modules(src):
    sys.modules["context_ngram"] = m = types.ModuleType("context_ngram")
    exec(compile(src["context_ngram.py"], "context_ngram.py", "exec"), m.__dict__)
    sd = types.ModuleType("speculative_decoding")
    exec(compile(src["speculative_decoding.py"], "speculative_decoding.py", "exec", optimize=1), sd.__dict__)
    pdm = types.ModuleType("packed_dataset")
    exec(compile(src["packed_dataset.py"], "packed_dataset.py", "exec"), pdm.__dict__)
    tree = ast.parse(src["finetune_xlnet_distributed.py"])
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "create_pos_to_rank"]
    import torch
    ns = {"torch": torch}
    exec(compile(ast.Module(body=fn, type_ignores=[]), "finetune_xlnet_distributed.py", "exec"), ns)
    return sd, pdm.PackedDataset, ns["create_pos_to_rank"]


class Rec:
    """Calls the model and returns its output unchanged; records draft/oracle rows and per-row diagnostics."""

    def __init__(self, model):
        self.model, self.draft, self.rows = model, None, []

    def cuda(self):
        return self

    def __call__(self, seq, perm_mask=None, target_mapping=None):
        import torch
        out = self.model(seq, perm_mask=perm_mask, target_mapping=target_mapping)
        p = torch.softmax(out[0].double(), dim=-1)[0]  # (k, V), T = 1
        if self.draft is None:
            self.draft = p
            return out
        d, g, self.draft = self.draft, p, None
        for j in range(g.shape[0]):
            self.rows.append(row_diag(d[j], g[j], j))
        return out

    def end_step_draft_only(self):
        self.draft = None


def row_diag(d, g, j):
    import torch
    md, mg = d[MASK].item(), g[MASK].item()
    d0, g0 = d.clone(), g.clone()
    d0[MASK] = 0
    g0[MASK] = 0
    dp = d0 / d0.sum()
    ratio = torch.where(d0 > 0, g0 / torch.where(d0 > 0, d0, torch.ones_like(d0)), torch.ones_like(d0))
    A = dp * torch.clamp(ratio, max=1.0)
    rho = max(0.0, 1.0 - A.sum().item())
    res = torch.clamp(g0 - d0, min=0)
    crash = 0.0
    law = A.clone()
    if res.sum().item() > 0:
        law += rho * res / res.sum()
    else:
        crash = rho
    tgt = g0 / g0.sum()
    tv = 0.5 * (law - tgt).abs().sum().item() + 0.5 * crash
    return {"j": j, "md": md, "mg": mg, "tv": tv, "crash": crash}


def q(xs, ps=(0.5, 0.9, 0.99, 0.999, 1.0)):
    s = sorted(xs)
    return {str(p): (s[min(len(s) - 1, int(p * len(s)))] if s else None) for p in ps}


def main():
    t0 = time.time()
    if os.path.exists("<runtime>/ASSD_DONE"):
        log("run-once: <runtime>/ASSD_DONE exists, not re-running")
        return
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "transformers==4.48.3", "sentencepiece"], check=True)
    src = fetch()
    sd, PackedDataset, create_pos_to_rank = load_modules(src)
    import torch
    from transformers import AutoTokenizer, XLNetLMHeadModel
    from datasets import load_dataset
    assert torch.cuda.is_available()
    log("gpu", torch.cuda.get_device_name(0), "torch", torch.__version__)
    tok = AutoTokenizer.from_pretrained("xlnet/xlnet-base-cased")
    model = XLNetLMHeadModel.from_pretrained(HF_MODEL, use_safetensors=True, revision=HF_REV).cuda().eval()
    rec = Rec(model)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", streaming=True)["test"]
    packed = PackedDataset(ds, tok, max_length=512, is_code=False)
    fo = gzip.open(OUT, "wt")
    trials = crashes_seen = 0
    all_rows = []
    for trial, ids in enumerate(packed):
        if trial >= N or time.time() - t0 > MINUTES * 60:
            break
        torch.manual_seed(trial)
        ids = ids.unsqueeze(0).cuda()
        start = int(ids.shape[1] * 0.05) + 1
        sigma = create_pos_to_rank(ids.shape[-1], curr_masking_rate=1 - 0.05, fixed_visible_ratio=True).unsqueeze(0).cuda()
        prompt = ids.clone()
        prompt[sigma >= start] = MASK
        rec.rows, rec.draft = [], None
        err = None
        try:
            with torch.no_grad():
                sd.speculative_decoding(model=rec, tokenizer=tok, prompt_tokens=prompt.clone(), sigma=sigma, start=start,
                                        k=5, eps=0, T=1, ngram_model=False, no_temp_oracle=False, r_atol=0)
        except Exception as e:  # a zero residual reaches torch.multinomial(0/0) under -O
            err = f"{type(e).__name__}: {str(e)[:200]}"
            crashes_seen += 1
        for r in rec.rows:
            r["trial"] = trial
            fo.write(json.dumps(r) + "\n")
        all_rows.extend(rec.rows)
        trials += 1
        if trials % 10 == 0 or err:
            log(f"trial {trials} rows {len(all_rows)} crashes {crashes_seen}" + (f" ERR {err}" if err else ""))
    fo.close()
    v = [r for r in all_rows if r["j"] > 0]
    md = [r["md"] for r in all_rows]
    mg = [r["mg"] for r in all_rows]
    s = {
        "pins": {"repo": f"{REPO}@{COMMIT}", "model": f"{HF_MODEL}@{HF_REV}"},
        "settings": {"start_percentage": 0.05, "k": 5, "T": 1, "eps": 0, "r_atol": 0, "max_length": 512, "asserts": "stripped"},
        "trials": trials, "crashes_seen": crashes_seen, "rows": len(all_rows), "verified_rows_j_ge_1": len(v),
        "mask_mass_draft_q": q(md), "mask_mass_oracle_q": q(mg),
        "frac_rows_mass_over_1e-2": sum(max(a, b) > 1e-2 for a, b in zip(md, mg)) / max(1, len(md)),
        "frac_rows_mass_over_1e-3": sum(max(a, b) > 1e-3 for a, b in zip(md, mg)) / max(1, len(md)),
        "tv_rows_j_ge_1_q": q([r["tv"] for r in v]),
        "tv_rows_j_ge_1_mean": sum(r["tv"] for r in v) / max(1, len(v)),
        "crash_prob_rows_j_ge_1_max": max([r["crash"] for r in v] or [0]),
        "tv_rows_j0_max": max([r["tv"] for r in all_rows if r["j"] == 0] or [0]),
        "rows_sha256": hashlib.sha256(open(OUT, "rb").read()).hexdigest(),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    print("SUMMARY " + json.dumps(s), flush=True)
    open("<runtime>/ASSD_DONE", "w").write(json.dumps(s))


if __name__ == "__main__":
    main()
