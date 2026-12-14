"""SWEEP row 11 (heterogeneous-vocabulary SD, arXiv 2502.05202v3) S3 exact toy (AI-prepared).

Two small tokenizers over the string alphabet {a, b} (plus a space marker), exact fractions.
Arms (one verification step; first emitted target token, and for SLEM/greedy the emitted block):
  A. TLI (Alg. 4) as stated: q' = drafter law restricted to T cap D and renormalised; standard SD (Alg. 5).
  B. TLI as shipped in transformers @2f1bc5e3 (sampling path, utils.py L1368-1389 forces assistant_prune_lm_head=True):
       - assistant vocab = get_vocab() (tokenization_utils_tokenizers.py L719-720: the Rust std HashMap, iteration
         order is not id order); space-sign rewrite L775-785 (dict comprehension: a collision drops one id, which
         makes the string map non-injective); a2t / t2a built L787-794 in that iteration order;
       - pruned head rows = list(t2a.values()) (L728-731), prune keeps that row order (pytorch_utils.py L76);
       - draft samples pruned index j ~ softmax(pruned logits); target id = a2t[overlap[j]] (L818-821);
       - reported draft logits: target_logits[a2t[mask]] = pruned logits (L832-837), a2t[mask] is in ASCENDING
         assistant-id order;
       - _speculative_sampling (utils.py L4464-4499): accept iff u <= p/q_reported, residual max(p - q_reported, 0).
     Swept over every permutation of the get_vocab() iteration order.
  C. control: arm B with get_vocab() iteration in id order (what a SentencePiece backend returns,
     tokenization_utils_sentencepiece.py L104-108). Expected TV 0.
  D. SLEM as stated (Alg. 2, sampling): candidate target tokens = T(norm(d1 + ... + di)), any draft law; target samples
     t'_j at each candidate prefix; accept up to the first mismatch plus t'_j. Block law vs target AR law.
  E. HF greedy UAG path (do_sample=False -> AssistedCandidateGeneratorDifferentTokenizers, utils.py L1390-1400):
     selected = argmax at each candidate prefix, n_matches by cumsum (L4143-4148). Checked against AR greedy for
     arbitrary (even garbage) re-tokenised candidates.
  F. SLRS as stated (Alg. 3, Thm 3.2) with a non-injective normalisation (upper-case draft token 'A' -> 'a').
"""
from fractions import Fraction as Fr
from itertools import permutations, product
import random

ONE = Fr(1)


def tv(a, b):
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)) / 2


def residual(p, q):
    w = {k: max(p.get(k, 0) - q.get(k, 0), 0) for k in set(p) | set(q)}; s = sum(w.values())
    return {k: v / s for k, v in w.items() if v} if s else {}


def sd_one(p, q_true, q_rep):
    """Standard SD for one draft token: x ~ q_true, accept w.p. min(1, p/q_rep), else residual(p, q_rep)."""
    out = {}; rej = Fr(0)
    for x, qx in q_true.items():
        if not qx: continue
        a = min(ONE, p.get(x, 0) / q_rep[x]) if q_rep.get(x, 0) else ONE  # q_rep = 0 -> ratio inf (accept)
        out[x] = out.get(x, 0) + qx * a; rej += qx * (1 - a)
    if rej:
        for k, v in residual(p, q_rep).items(): out[k] = out.get(k, 0) + rej * v
    return out


# ---------- TLI ----------
TARGET_VOCAB = {"a": 0, "b": 1, "Ga": 2, "Gb": 3, "ba": 4}           # target space sign 'G'
ASSIST_VOCAB = {"a": 0, "_a": 1, "Ga": 2, "b": 3, "_b": 4, "aa": 5}  # assistant space sign '_' ; '_a' collides with 'Ga'


def hf_maps(assist_items):
    """Re-type of AssistantToTargetTranslator._get_assistant_to_target_input_ids (L762-795) for a given iteration
    order of the assistant get_vocab() dict. Returns (a2t list, t2a dict in insertion order)."""
    av = {(tok.replace("_", "G", 1) if tok.startswith("_") else tok): idx for tok, idx in assist_items}  # L778-785
    a2t = [-1] * (max(idx for _, idx in assist_items) + 1)                                             # L787-788
    t2a = {}
    for tok, aid in av.items():                                                                          # L790-794
        tid = TARGET_VOCAB.get(tok)
        if tid is not None:
            a2t[aid] = tid; t2a[tid] = aid
    return a2t, t2a


def tli_code(p, draft_logw, assist_items):
    """draft_logw: dict assistant id -> positive weight (exp of the assistant logit). Returns law of the emitted token."""
    a2t, t2a = hf_maps(assist_items)
    overlap = list(t2a.values())                                         # L728-731
    pruned = [Fr(draft_logw[aid]) for aid in overlap]                    # L640 + pytorch_utils L76 (row order kept)
    Z = sum(pruned)
    supported = [a2t[aid] for aid in range(len(a2t)) if a2t[aid] != -1]  # L832-834 (ascending assistant id)
    q_rep = {tid: pruned[k] / Z for k, tid in enumerate(supported)}     # L836-837
    q_true = {}
    for j, aid in enumerate(overlap):                                    # sampled pruned index j -> L818-821
        tid = a2t[aid]; q_true[tid] = q_true.get(tid, 0) + pruned[j] / Z
    return sd_one(p, q_true, q_rep)


def tli_stated(p, draft_logw):
    inter = {TARGET_VOCAB[t]: Fr(draft_logw[a]) for t, a in ASSIST_VOCAB.items() if t in TARGET_VOCAB}
    Z = sum(inter.values()); q = {k: v / Z for k, v in inter.items()}
    return sd_one(p, q, q)


# ---------- string-level (SLEM / greedy / SLRS) ----------
def tokenize(s, vocab):
    """Longest-prefix tokenisation (paper §3 notation)."""
    out = []
    while s:
        t = max((v for v in vocab if s.startswith(v)), key=len); out.append(t); s = s[len(t):]
    return tuple(out)


TV2 = ("a", "b", "ab")           # target vocabulary
DV2 = ("a", "b", "aa", "A")      # draft vocabulary; 'A' normalises to 'a' (non-injective string map)
norm = lambda s: s.lower()


def target_cond(rng_tab, prefix):
    return rng_tab[prefix]


def make_target(rng, L):
    tab = {}
    for n in range(L + 2):
        for pre in product(TV2, repeat=n):
            w = [rng.randint(1, 6) for _ in TV2]; tab[pre] = {t: Fr(x, sum(w)) for t, x in zip(TV2, w)}
    return tab


def ar_law(tab, n):
    out = {}
    for s in product(TV2, repeat=n):
        w = ONE
        for i in range(n): w *= tab[s[:i]][s[i]]
        out[s] = w
    return out


def slem_block(tab, cand):
    """Alg. 2 L8-11 for fixed candidate target tokens cand: law of the accepted block."""
    out = {}
    def rec(i, pre, w):
        dist = tab[pre]
        for t, pt in dist.items():
            if i < len(cand) and t == cand[i]:
                rec(i + 1, pre + (t,), w * pt)
            else:
                out[pre + (t,)] = out.get(pre + (t,), 0) + w * pt
    rec(0, (), ONE)
    return out


def extend_to(block_law, tab, n):
    """Continue each emitted block by target AR sampling up to n tokens; marginal law of the first n tokens."""
    out = {}
    for blk, w in block_law.items():
        if len(blk) >= n:
            out[blk[:n]] = out.get(blk[:n], 0) + w; continue
        for s, ws in ar_law_from(tab, blk, n).items(): out[s] = out.get(s, 0) + w * ws
    return out


def ar_law_from(tab, pre, n):
    out = {}
    for s in product(TV2, repeat=n - len(pre)):
        w = ONE; cur = pre
        for t in s: w *= tab[cur][t]; cur = cur + (t,)
        out[cur] = w
    return out


def greedy(tab, pre=(), n=3):
    cur = pre
    while len(cur) < n:
        d = tab[cur]; cur = cur + (max(TV2, key=lambda t: (d[t], t)),)
    return cur


if __name__ == "__main__":
    rng = random.Random(11)
    p = {0: Fr(1, 10), 1: Fr(2, 10), 2: Fr(3, 10), 3: Fr(1, 10), 4: Fr(3, 10)}
    dw = {0: 1, 1: 2, 2: 5, 3: 3, 4: 1, 5: 4}
    ids_order = sorted(ASSIST_VOCAB.items(), key=lambda kv: kv[1])
    print(f"TLI stated: TV = {tv(tli_stated(p, dw), p)}  (T cap D by raw string identity)")
    print(f"TLI code, id-ordered get_vocab (control): TV = {tv(tli_code(p, dw, ids_order), p)}")
    tvs = [tv(tli_code(p, dw, list(perm)), p) for perm in permutations(ASSIST_VOCAB.items())]
    print(f"TLI code over all {len(tvs)} get_vocab iteration orders: TV 0 in {sum(t == 0 for t in tvs)}, "
          f"max {float(max(tvs)):.4f}, mean {float(sum(tvs) / len(tvs)):.4f}")
    worst = 0; zero_ctl = True; n_bad = 0
    for _ in range(200):
        pw = [rng.randint(1, 9) for _ in range(5)]; pc = {i: Fr(x, sum(pw)) for i, x in enumerate(pw)}
        dwc = {i: rng.randint(1, 9) for i in range(6)}
        zero_ctl &= tv(tli_code(pc, dwc, ids_order), pc) == 0
        perm = list(ASSIST_VOCAB.items()); rng.shuffle(perm)
        t = tv(tli_code(pc, dwc, perm), pc); worst = max(worst, t); n_bad += t > 0
    print(f"200 random (p, draft, iteration order): control TV 0 in all = {zero_ctl}; code TV > 0 in {n_bad}, "
          f"max {float(worst):.4f}")
    # SLEM (sampling, as stated) with arbitrary candidates from a non-injective draft->string map
    worst_slem = 0; greedy_ok = True; worst_slrs = 0
    for _ in range(200):
        tab = make_target(rng, 4)
        ds = "".join(rng.choice(DV2) for _ in range(rng.randint(1, 3)))
        cand = tokenize(norm(ds), TV2)[:3]
        blk = slem_block(tab, cand)
        worst_slem = max(worst_slem, tv(extend_to(blk, tab, 4), ar_law(tab, 4)))
        # HF greedy: selected = argmax at candidate prefixes; valid = selected[:n_matches+1]
        sel = []; cur = ()
        for i in range(len(cand) + 1):
            d = tab[(tuple(cand[:i]))]; sel.append(max(TV2, key=lambda t: (d[t], t)))
        nm = 0
        while nm < len(cand) and cand[nm] == sel[nm]: nm += 1
        valid = tuple(sel[:nm + 1])
        greedy_ok &= valid == greedy(tab, (), len(valid))
        # SLRS (Alg. 3) one token, lookahead i = 2, i.i.d. drafter over DV2, normalisation lower()
        qw = [rng.randint(1, 6) for _ in DV2]; q = {d: Fr(x, sum(qw)) for d, x in zip(DV2, qw)}
        psi = {}
        for d1, d2 in product(DV2, repeat=2):
            t1 = tokenize(norm(d1 + d2), TV2)[0]; psi[t1] = psi.get(t1, 0) + q[d1] * q[d2]
        p1 = tab[()]
        worst_slrs = max(worst_slrs, tv(sd_one(p1, psi, psi), p1))
    print(f"200 random cases: SLEM(stated, sampling) TV max {worst_slem}; HF greedy UAG == AR greedy in all: {greedy_ok}; "
          f"SLRS(stated) TV max {worst_slrs}")
