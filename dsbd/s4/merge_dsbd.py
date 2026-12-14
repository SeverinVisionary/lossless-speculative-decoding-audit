"""Merge s4_dsbd.py shard JSONs; exact layer-1 laws; one- and two-sample tests on B_1 (AI-prepared).

usage: python3 -I merge_dsbd.py <shard.json> ...

Exact laws over B_1 (W first-token beams; multiset = sorted tuple), from the p and q the code itself used
(p_code = the verifier's p_beam at layer 1, q_code = the draft's q, both captured by s4_dsbd.py's hook):
  iid_T2    : W i.i.d. draws from p_code (Thm 3.1 for the code's own p_beam).
  iid_T1    : W i.i.d. draws from T1 (single warp).
  pred_code : the pinned code path re-typed (as dsbd/toy_layer1.py, adapted to layer 1 of the real code): drafts =
              W draws WITHOUT replacement over W identical rows of cells q/W (kvcache_model.py L806-827, so one
              token can be drafted twice from different rows); accept iff p'(x)/(q(x)+1e-6) > r (L284); reject ->
              p' = max_fn(p' - q) (L290); accept -> p' = p (L297); all W accepted -> B_1 = drafts; else refill
              t = W draws from p without replacement (L417; with replacement if |supp p| < W, utils.py L212-213),
              t[:acc] = accepted (L420), t[acc] = one draw from p' (L423). Argmax swap for any drawn entry with
              probability < 1e-3 (utils.py L224-226).
  pred_wr   : pred_code with i.i.d. drafts from q and no swap on drafts (kvcache_model.py L826).
  pred_wr2  : every draw with replacement, swap kept (utils.py L217 switch).
  pred_ar   : beam_ar step 1: W draws without replacement over the W x vocab cells AR_<cfg> (L132, L138), swap kept.
"""
import json, math, sys
from itertools import combinations_with_replacement

try:
    from scipy.stats import chi2 as _chi2
except Exception:  # scipy optional
    _chi2 = None

SWAP = 1e-3


def add(d, k, w):
    d[k] = d.get(k, 0.0) + w


def norm(d):
    s = sum(d.values())
    return {k: v / s for k, v in d.items()}


def argmax_key(d):
    m = max(d.values())
    return min(k for k, v in d.items() if v == m)  # torch.argmax returns the first maximal index


def swapped(d):
    """map of item -> item actually returned by utils.sample (argmax swap L224-226)."""
    am = argmax_key(d)
    return {k: (k if v >= SWAP else am) for k, v in d.items()}


def wor(cells, k, swap=True):
    """law of ordered k-tuples of cell keys drawn without replacement proportional to cells (dict key->prob)."""
    sw = swapped(cells) if swap else {c: c for c in cells}
    out = {}

    def rec(seq, used, w, rem):
        if len(seq) == k:
            add(out, tuple(sw[c] for c in seq), w)
            return
        for c, pc in cells.items():
            if c in used or pc <= 0:
                continue
            rec(seq + (c,), used | {c}, w * pc / rem, rem - pc)
    rec((), frozenset(), 1.0, sum(cells.values()))
    return out


def iid(cells, k, swap=True):
    sw = swapped(cells) if swap else {c: c for c in cells}
    out = {(): 1.0}
    for _ in range(k):
        nxt = {}
        for seq, w in out.items():
            for c, pc in cells.items():
                if pc > 0:
                    add(nxt, seq + (sw[c],), w * pc)
        out = nxt
    return out


def max_fn(pp, q):
    r = {k: max(pp.get(k, 0.0) - q.get(k, 0.0), 0.0) for k in set(pp) | set(q)}
    r = {k: v for k, v in r.items() if v > 0}
    return norm(r) if r else None


def predict(p, q, W, variant):
    p, q = norm(p), norm(q)  # float32 captures, renormalised in float64
    if variant == "code":
        cells = {(row, t): v / W for t, v in q.items() for row in range(W)}
        dl = wor(cells, W)
        drafts = {}
        for tup, w in dl.items():
            add(drafts, tuple(c[1] for c in tup), w)
    elif variant == "wr":
        drafts = iid(q, W, swap=False)
    else:  # wr2: cells with replacement, swap on q/W
        cells = {(row, t): v / W for t, v in q.items() for row in range(W)}
        drafts = {}
        for tup, w in iid(cells, W).items():
            add(drafts, tuple(c[1] for c in tup), w)
    if variant == "wr2" or len(p) < W:
        refill_law = iid(p, W)
    else:
        refill_law = wor(p, W)
    res_cache = {}
    out = {}
    for d, wd in drafts.items():
        states = [(0, (), p, wd, 0)]  # j, accepted, p', weight, consecutive rejections
        while states:
            j, acc, pp, w, nrej = states.pop()
            if len(acc) == W:
                add(out, acc, w)
                continue
            if j == W:
                key = (acc, nrej)
                if key not in res_cache:
                    rr = {}
                    swr = swapped(pp)
                    for t, wt in refill_law.items():
                        for r1, pr1 in pp.items():
                            add(rr, acc + (swr[r1],) + t[len(acc) + 1:], wt * pr1)
                    res_cache[key] = rr
                for tup, wr in res_cache[key].items():
                    add(out, tup, w * wr)
                continue
            x = d[j]
            a = min(1.0, pp.get(x, 0.0) / (q.get(x, 0.0) + 1e-6))
            if a > 0:
                states.append((j + 1, acc + (x,), p, w * a, 0))
            if a < 1:
                nxt = max_fn(pp, q)
                assert nxt is not None, "empty residual"
                states.append((j + 1, acc, nxt, w * (1 - a), nrej + 1))
    s = sum(out.values())
    assert abs(s - 1) < 1e-9, s
    return out


def pred_ar(cells, W, V):
    cells = norm(cells)
    out = {}
    for tup, w in wor(cells, W).items():
        add(out, tuple(c % V for c in tup), w)
    return out


def ms(law):
    out = {}
    for tup, w in law.items():
        add(out, ",".join(str(x) for x in sorted(tup)), w)
    return out


def iid_ms(p, W):
    out = {}
    keys = sorted(p)
    for comb in combinations_with_replacement(keys, W):
        w = math.factorial(W)
        for x in set(comb):
            w //= math.factorial(comb.count(x))
        pr = float(w)
        for x in comb:
            pr *= p[x]
        out[",".join(str(x) for x in sorted(comb))] = pr
    return out


def tv(a, b):
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b))


def pval(x, df):
    if _chi2 is None or df <= 0:
        return float("nan")
    return float(_chi2.sf(x, df))


def one_sample(obs, n, law):
    """chi2 vs an exact law; cells with n*pi < 5 merged into 'other'."""
    big = {k for k, v in law.items() if n * v >= 5}
    e = {k: n * law[k] for k in big}
    o = {k: obs.get(k, 0) for k in big}
    eo = n - sum(e.values())
    oo = n - sum(o.values())
    impossible = sum(c for k, c in obs.items() if law.get(k, 0.0) == 0.0)
    cells = list(big)
    if eo > 1e-9:
        e["other"], o["other"] = eo, oo
        cells.append("other")
    x = sum((o[k] - e[k]) ** 2 / e[k] for k in cells if e[k] > 0)
    zs = {k: (o[k] - e[k]) / math.sqrt(e[k] * (1 - e[k] / n)) for k in cells if 0 < e[k] < n}
    kmax = max(zs, key=lambda k: abs(zs[k])) if zs else None
    tvh = tv({k: c / n for k, c in obs.items()}, law)
    return {"chi2": x, "df": len(cells) - 1, "p": pval(x, len(cells) - 1),
            "maxz": abs(zs[kmax]) if kmax else 0.0, "at": kmax, "tv_hat": tvh, "impossible": impossible}


def two_sample(o1, n1, o2, n2):
    keys = set(o1) | set(o2)
    pooled = {k: (o1.get(k, 0) + o2.get(k, 0)) / (n1 + n2) for k in keys}
    big = [k for k in keys if min(n1, n2) * pooled[k] >= 5]
    a = {k: o1.get(k, 0) for k in big}
    b = {k: o2.get(k, 0) for k in big}
    a["other"], b["other"] = n1 - sum(a.values()), n2 - sum(b.values())
    cells = big + (["other"] if a["other"] + b["other"] > 0 else [])
    x = 0.0
    zs = {}
    for k in cells:
        tot = a[k] + b[k]
        for oc, nn in ((a[k], n1), (b[k], n2)):
            ex = tot * nn / (n1 + n2)
            x += (oc - ex) ** 2 / ex
        ph = tot / (n1 + n2)
        if 0 < ph < 1:
            zs[k] = (a[k] / n1 - b[k] / n2) / math.sqrt(ph * (1 - ph) * (1 / n1 + 1 / n2))
    kmax = max(zs, key=lambda k: abs(zs[k])) if zs else None
    tvh = tv({k: c / n1 for k, c in o1.items()}, {k: c / n2 for k, c in o2.items()})
    return {"chi2": x, "df": len(cells) - 1, "p": pval(x, len(cells) - 1),
            "maxz": abs(zs[kmax]) if kmax else 0.0, "at": kmax, "tv_hat": tvh}


def n_for_z(law_a, law_b, z=6.0):
    """n per arm at which a one-sample test of law_a against law_b reaches |z| = z on the best single cell."""
    best = float("inf")
    for k in set(law_a) | set(law_b):
        pb = law_b.get(k, 0.0)
        d = abs(law_a.get(k, 0.0) - pb)
        if d > 0 and 0 < pb < 1:
            best = min(best, z * z * pb * (1 - pb) / (d * d))
    return best


def main(files):
    tot = {}
    exact = {}
    meta = None
    timing = {}
    cfgs_all = {}
    for f in files:
        d = json.load(open(f))
        meta = meta or d
        strip = lambda pr: {k: v for k, v in pr.items() if k != "cfgs"}
        assert d["pin"] == meta["pin"] and strip(d["params"]) == strip(meta["params"]) and d["prompts"] == meta["prompts"]
        cfgs_all.update(d["params"]["cfgs"])
        for pi, e in d["exact"].items():
            if pi not in exact or ("p_code" in e and "p_code" not in exact[pi]):
                exact[pi] = e
        for arm, (t, n) in d["timing"].items():
            tm = timing.setdefault(arm, [0.0, 0])
            tm[0] += t
            tm[1] += n
        for cfg, r in d["counts"].items():
            for pi, ra in r.items():
                for arm, c in ra.items():
                    T = tot.setdefault(cfg, {}).setdefault(pi, {}).setdefault(
                        arm, {"n": 0, "ms": {}, "slot": [{} for _ in c["slot"]], "branch": {}})
                    T["n"] += c["n"]
                    for k, v in c["ms"].items():
                        T["ms"][k] = T["ms"].get(k, 0) + v
                    for j, s in enumerate(c["slot"]):
                        for k, v in s.items():
                            T["slot"][j][k] = T["slot"][j].get(k, 0) + v
                    for k, v in c["branch"].items():
                        T["branch"][k] = T["branch"].get(k, 0) + v
    V = meta["vocab"]
    cfgs = cfgs_all
    print(f"pin {meta['pin']}  {len(files)} shard(s)  versions {meta['versions']}  params {meta['params']}")
    print("timing (CPU-s per run): " + ", ".join(f"{a} {t / max(n, 1):.3f} ({n})" for a, (t, n) in timing.items()))
    summary = {}
    combined = {}
    for cfg in sorted(tot):
        W = cfgs[cfg]
        for pi in sorted(tot[cfg], key=int):
            e = exact[pi]
            ints = lambda dd: {int(k): v for k, v in dd.items()}
            T1, T2 = ints(e["T1"]), ints(e["T2"])
            pc = ints(e["p_code"]) if "p_code" in e else T2
            print(f"\n== {cfg} prompt {pi} {meta['prompts'][int(pi)]!r}: |supp T2| {len(T2)}, |supp q| "
                  f"{len(e.get('q_code', {}))}, |p_code-T2|max {e.get('max_abs_p_code_minus_T2', float('nan')):.1e},"
                  f" TV(T1,T2) {tv(T1, T2):.4f}")
            laws = {"iid_T2": iid_ms(pc, W), "iid_T1": iid_ms(T1, W)}
            if "q_code" in e:
                q = ints(e["q_code"])
                for v in ("code", "wr", "wr2"):
                    laws["pred_" + v] = ms(predict(pc, q, W, v))
            arc = e.get("AR_" + cfg)
            if arc:
                laws["pred_ar"] = ms(pred_ar({int(k): v for k, v in arc.items()}, W, V))
            for nm in ("pred_code", "pred_wr", "pred_wr2", "pred_ar", "iid_T1"):
                if nm in laws:
                    print(f"  exact TV({nm}, iid_T2) = {tv(laws[nm], laws['iid_T2']):.4f};"
                          f" n for |z|=6 vs iid_T2: {n_for_z(laws[nm], laws['iid_T2']):.0f}")
            A = tot[cfg][pi]
            ref = {"dsbd": "pred_code", "dsbd_wr": "pred_wr", "dsbd_wr2": "pred_wr2", "beam_ar": "pred_ar",
                   "iid_T2": "iid_T2", "iid_T1": "iid_T1"}
            for arm, c in A.items():
                n = c["n"]
                r2 = one_sample(c["ms"], n, laws["iid_T2"])
                line = (f"  {arm:9s} n {n:6d}  vs iid_T2: max|z| {r2['maxz']:6.2f} chi2 {r2['chi2']:8.1f}/{r2['df']}"
                        f" p {r2['p']:.1e} TV^ {r2['tv_hat']:.4f} impossible {r2['impossible']}")
                summary.setdefault(arm, []).append(r2["maxz"])
                cs = combined.setdefault((cfg, arm, "iid_T2"), [0.0, 0])
                cs[0] += r2["chi2"]
                cs[1] += r2["df"]
                if ref.get(arm) in laws and ref[arm] != "iid_T2":
                    rp = one_sample(c["ms"], n, laws[ref[arm]])
                    line += f" | vs {ref[arm]}: max|z| {rp['maxz']:.2f} p {rp['p']:.1e}"
                    summary.setdefault(arm + "|" + ref[arm], []).append(rp["maxz"])
                    cs = combined.setdefault((cfg, arm, ref[arm]), [0.0, 0])
                    cs[0] += rp["chi2"]
                    cs[1] += rp["df"]
                if arm.startswith("dsbd"):
                    zs = []
                    for j, s in enumerate(c["slot"]):
                        rs = one_sample(s, n, {str(k): v for k, v in pc.items()})
                        zs.append(rs["maxz"])
                    line += " | slot max|z| vs p " + " ".join(f"{z:.1f}" for z in zs)
                    line += f" | branch {c['branch']}"
                print(line)
            for a1, a2 in (("dsbd", "beam_ar"), ("dsbd", "iid_T2"), ("dsbd_wr", "iid_T2"), ("dsbd_wr2", "iid_T2"),
                           ("dsbd", "dsbd_wr2"), ("beam_ar", "iid_T1")):
                if a1 in A and a2 in A:
                    r = two_sample(A[a1]["ms"], A[a1]["n"], A[a2]["ms"], A[a2]["n"])
                    print(f"  2-sample {a1:8s} vs {a2:8s}: max|z| {r['maxz']:6.2f} chi2 {r['chi2']:8.1f}/{r['df']}"
                          f" p {r['p']:.1e} TV^ {r['tv_hat']:.4f}")
                    summary.setdefault(f"2s {a1}~{a2}", []).append(r["maxz"])
    print("\nSUMMARY max over (cfg, prompt) of max|z|:")
    for k, v in summary.items():
        print(f"  {k:28s} {max(v):7.2f}  over {len(v)} (cfg, prompt) pairs")
    print("COMBINED one-sample chi2 over prompts (sum of chi2, sum of df):")
    for (cfg, arm, ref), (x, df) in sorted(combined.items()):
        print(f"  {cfg} {arm:9s} vs {ref:9s} chi2 {x:9.1f} / {df:4d}  p {pval(x, df):.2e}")


if __name__ == "__main__":
    main(sys.argv[1:])
