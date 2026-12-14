#!/usr/bin/env bash
# Self-asserting CPU check of this release. Exits non-zero on any mismatch.
# Needs Python 3.10+ with numpy (for C5). No GPU, no network, no model downloads.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
"$PY" -c "import sys, numpy; assert sys.version_info >= (3, 10)" 2>/dev/null || { echo "need Python 3.10+ with numpy importable under -I (set PYTHON=...)"; exit 2; }
fail() { echo "FAIL: $*"; exit 1; }

echo "[1/4] checksums"
if command -v sha256sum >/dev/null; then sha256sum -c --quiet SHA256SUMS || fail checksums
else shasum -a 256 -c --quiet SHA256SUMS || fail checksums; fi

echo "[2/4] exact toys reproduce their recorded output"
for t in cast/toy_round dsbd/toy_layer1 forespark/toy_topb heterovocab/toy_hetero hvt/toy_hvt \
         specrl/toy_spec_rollout tev/toy_round tppsd/toy_first_event treespark/toy_round; do
  out=$(cd "$(dirname "$t")" && "$PY" -I "$(basename "$t").py")
  [ "$out" = "$(cat "$t.out")" ] || fail "$t.out differs"
  echo "  ok $t"
done

echo "[3/4] confirmation statistics recomputed from the shipped records"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
(cd confirm/c1 && "$PY" -I c1_sequoia.py --analyse results/trajectories.jsonl.gz) > "$TMP/c1.json"
(cd confirm/c5 && "$PY" -I c5_gls.py --analyse results/trajectories.jsonl.gz) > "$TMP/c5.json"
(cd confirm/c2 && "$PY" -I c2_gbv.py --analyse results/trajectories.jsonl.gz results/ref_first_token.json) > "$TMP/c2.json"
cp -R confirm/c4/results "$TMP/c4" && "$PY" -I confirm/c4/merge_shards.py "$TMP/c4" > "$TMP/c4.txt"
"$PY" -I - "$TMP" <<'PYEOF'
import json, sys, re
t = sys.argv[1]
c1 = json.load(open(f"{t}/c1.json"))["primary"]
c5 = json.load(open(f"{t}/c5.json"))
c2 = json.load(open(f"{t}/c2.json"))["primary_max_abs_z"]
c4 = open(f"{t}/c4.txt").read()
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
echo "[4/4] negative control: a tampered record must fail"
./negative_control.sh
echo "ALL CHECKS PASSED"
