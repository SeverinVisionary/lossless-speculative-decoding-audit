#!/usr/bin/env bash
# Two tampered copies of the release must fail: one byte added to a confirmation record (checksum step),
# and one changed digit in a toy's recorded output, which recomputing the toy must catch.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
if command -v sha256sum >/dev/null; then SUM="sha256sum"; elif command -v shasum >/dev/null; then SUM="shasum -a 256"; else echo "no sha256 tool"; exit 2; fi
$SUM -c --quiet SHA256SUMS || { echo "baseline SHA256SUMS does not verify"; exit 2; }
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
cp -R . "$TMP/a"; printf ' ' >> "$TMP/a/confirm/c1/results/summary.json"
if (cd "$TMP/a" && $SUM -c --quiet SHA256SUMS) >/dev/null 2>&1; then echo "negative control FAILED: tampered record passed the checksum"; exit 1; fi
echo "  ok tampered record rejected by checksum"
cp -R . "$TMP/b"; f="$TMP/b/tppsd/toy_first_event.out"
"$PY" -I -B - "$f" <<'PYEOF'
import re, sys
p = sys.argv[1]; s = open(p).read()
m = re.search(r"[0-9]", s); assert m, "no digit to tamper"
open(p, "w").write(s[:m.start()] + str((int(m.group(0)) + 1) % 10) + s[m.end():])
PYEOF
out=$(cd "$TMP/b/tppsd" && "$PY" -I -B toy_first_event.py)
if [ "$out" = "$(cat "$f")" ]; then echo "negative control FAILED: tampered toy output matched"; exit 1; fi
echo "  ok tampered toy output rejected by recomputation"
