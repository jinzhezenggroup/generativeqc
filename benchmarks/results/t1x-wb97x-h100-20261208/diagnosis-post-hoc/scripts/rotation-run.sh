#!/bin/bash
set -u
R=${R:?Set R to the absolute qz campaign root}
D=$R/stage2/round2/diag-l5-rxn6966
FROZEN=$R/stage2/round2/remeasure-F/frozen
PY=${R}/../h100-portability/20261027-fd06/env/bin/python
C=/tmp/gqc-entry-gate-on-F-5f8269e5c/snapshot/campaign-config-g4p-latest.json
OUT=/tmp/gqc-diag-l5-rxn6966/rotation; mkdir -p $OUT
G4P_ENV=$("$PY" -I -c 'import json,shlex,sys; c=json.load(open(sys.argv[1])); e={**c["environment"],**c["arm_environment"]["gpu4pyscf"]}; print(" ".join(f"{k}={shlex.quote(v)}" for k,v in e.items()))' "$C")
start=$(date -u +%FT%TZ)
eval env -i $G4P_ENV HOME=/tmp CUPY_CACHE_DIR=$OUT/g4p-cupy "$PY" -B -u "$D/rotation_probe.py" "$FROZEN/stream" "$R/inputs/basis" "$OUT/rotation.json" "$D/state3/gqc-df-l5.npz" "$D/state3/gqc-df-l3.npz" > "$OUT/rotation.log" 2>&1
code=$?; echo "$start $(date -u +%FT%TZ) rotation rc=$code" >> "$OUT/ledger.txt"
mkdir -p "$D/rotation" && cp "$OUT"/rotation.* "$OUT"/ledger.txt "$D/rotation/"; echo done >> "$OUT/ledger.txt"
