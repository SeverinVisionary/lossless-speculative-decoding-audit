#!/usr/bin/env bash
# Self-asserting CPU check of this release. Exits non-zero on any mismatch.
# Needs Python 3.10+ with numpy and scipy. No GPU, no network, no model downloads.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
"$PY" -I -B -c "import sys, numpy, scipy; assert sys.version_info >= (3, 10)" 2>/dev/null || { echo "need Python 3.10+ with numpy and scipy importable under -I (set PYTHON=...)"; exit 2; }
fail() { echo "FAIL: $*"; exit 1; }

echo "[1/5] checksums"
if command -v sha256sum >/dev/null; then sha256sum -c --quiet SHA256SUMS || fail checksums
else shasum -a 256 -c --quiet SHA256SUMS || fail checksums; fi

echo "[2/5] exact toys reproduce their recorded output"
for t in cast/toy_round dsbd/toy_layer1 forespark/toy_topb heterovocab/toy_hetero hvt/toy_hvt \
         specrl/toy_spec_rollout tev/toy_round tppsd/toy_first_event treespark/toy_round; do
  out=$(cd "$(dirname "$t")" && "$PY" -I -B "$(basename "$t").py")
  [ "$out" = "$(cat "$t.out")" ] || fail "$t.out differs"
  echo "  ok $t"
done

echo "[3/5] confirmation statistics recomputed from the shipped records"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
(cd confirm/c1 && "$PY" -I -B c1_sequoia.py --analyse results/trajectories.jsonl.gz) > "$TMP/c1.json"
(cd confirm/c5 && "$PY" -I -B c5_gls.py --analyse results/trajectories.jsonl.gz) > "$TMP/c5.json"
(cd confirm/c2 && "$PY" -I -B c2_gbv.py --analyse results/trajectories.jsonl.gz results/ref_first_token.json) > "$TMP/c2.json"
for j in c2b:c2b_gbv_attr c2c:c2c_gbv_trace c2d:c2d_gbv_f64; do
  (cd "confirm/${j%%:*}" && "$PY" -I -B "${j##*:}.py" --analyse results/trajectories.jsonl.gz results/ref_first_token.json) > "$TMP/${j%%:*}.json"
done
cp -R confirm/c4/results "$TMP/c4" && "$PY" -I -B confirm/c4/merge_shards.py "$TMP/c4" > "$TMP/c4.txt"
"$PY" -I -B - "$TMP" <<'PYEOF'
import json, sys, re
t = sys.argv[1]
c1 = json.load(open(f"{t}/c1.json"))["primary"]
c5 = json.load(open(f"{t}/c5.json"))
c2 = json.load(open(f"{t}/c2.json"))["primary_max_abs_z"]
c4 = open(f"{t}/c4.txt").read()
fz = {j: json.load(open(f"{t}/{j}.json"))["primary_max_abs_z"] for j in ("c2b", "c2c", "c2d")}
checks = [
    ("C2 SpecTr-GBV first-token max|z| shipped", c2["shipped"], 140.51),
    ("C2 SpecTr-GBV exact rule, same batch shape", c2["exact_same_shape"], 0.42),
    ("C2 SpecTr-GBV AR", c2["ar"], 0.42),
    ("C1 Sequoia adjacent-duplicate Welch z", c1["sequoia"]["z_shipped_vs_ar"], 19.11),
    ("C1 SpecInfer baseline Welch z", c1["specinfer"]["z_shipped_vs_ar"], 24.43),
    ("C1 Sequoia repair z", c1["sequoia"]["z_fix_vs_ar_control"], 1.24),
    ("C1 SpecInfer repair z", c1["specinfer"]["z_fix_vs_ar_control"], 0.73),
    ("C5 GLS conditioned max|z| shipped", c5["primary"]["shipped"]["max_abs_z"], 7.49),
    ("C5 GLS conditioned max|z| repair", c5["primary"]["fix"]["max_abs_z"], 2.15),
    ("C5 GLS conditioned max|z| AR", c5["primary"]["ar"]["max_abs_z"], 1.82),
    ("C5 GLS whole-output PIT max|z| shipped", c5["secondary"]["A5"]["shipped"]["max_abs_z"], 2.84),
    ("C2b shipped", fz["c2b"]["shipped"], 135.38),
    ("C2b float64 logits", fz["c2b"]["shipped64"], 163.62),
    ("C2b Eq. 4 residual", fz["c2b"]["fixres"], 149.50),
    ("C2c shipped", fz["c2c"]["shipped"], 184.81),
    ("C2c partial patch", fz["c2c"]["stated"], 156.56),
    ("C2d shipped", fz["c2d"]["shipped"], 134.07),
    ("C2d float64 masses and logits", fz["c2d"]["full64"], 89.48),
    ("C4 PEARL boundary O-E z", float(re.search(r"pearl .*O-E z ([+-][0-9.]+)", c4).group(1)), 41.75),
    ("C4 standard SD boundary O-E z", float(re.search(r"control .*O-E z ([+-][0-9.]+)", c4).group(1)), 0.34),
]
bad = 0
for name, got, want in checks:
    ok = abs(got - want) < 0.006
    bad += not ok
    print(f"  {'ok' if ok else 'MISMATCH'} {name}: {got:.3f} (README {want})")
sys.exit(1 if bad else 0)
PYEOF
echo "[4/5] exact-tail and follow-up statistics reproduce their recorded output (stats/)"
chk() { out=$("$PY" -I -B "stats/$1.py" "${@:2}") || fail "stats/$1.py"; [ "$out" = "$(cat "stats/$1.out")" ] || fail "stats/$1.out differs"; echo "  ok stats/$1"; }
for j in c2b:c2b_attr c2c:c2c_trace c2d:c2d_f64; do
  chk "${j##*:}" "confirm/${j%%:*}/results/trajectories.jsonl.gz" "confirm/${j%%:*}/results/ref_first_token.json"
done
chk dsbd_two_sample dsbd/s4/results
gunzip -c confirm/c5/results/trajectories.jsonl.gz > "$TMP/c5.jsonl"
chk c5_exact_tails confirm/c5 "$TMP/c5.jsonl"
chk c5_traj_test confirm/c5 "$TMP/c5.jsonl"
echo "[5/5] negative control: a tampered record must fail"
./negative_control.sh
echo "ALL CHECKS PASSED"
