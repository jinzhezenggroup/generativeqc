#!/bin/bash
set -u
R=${R:?Set R to the absolute qz campaign root}
D=$R/stage2/round2/diag-l5-rxn6966
FROZEN=$R/stage2/round2/remeasure-F/frozen
PY=${R}/../h100-portability/20261027-fd06/env/bin/python
C=/tmp/gqc-entry-gate-on-F-5f8269e5c/snapshot/campaign-config-g4p-latest.json
OUT=/tmp/gqc-diag-l5-rxn6966/${RUN:-state2}
G4P_ENV=$("$PY" -I -c 'import json,shlex,sys; c=json.load(open(sys.argv[1])); e={**c["environment"],**c["arm_environment"]["gpu4pyscf"]}; print(" ".join(f"{k}={shlex.quote(v)}" for k,v in e.items()))' "$C")
start=$(date -u +%FT%TZ)
eval env -i $G4P_ENV HOME=/tmp CUPY_CACHE_DIR=$OUT/g4p-cupy OMP_NUM_THREADS=16 "$PY" -B -u "$D/analyze_state.py" "$FROZEN/stream" "$R/inputs/basis" "$OUT/analysis.json" $OUT/gqc-*.npz > "$OUT/analysis.log" 2>&1
code=$?; echo "$start $(date -u +%FT%TZ) analyze rc=$code" >> "$OUT/ledger.txt"
mkdir -p "$D/${RUN:-state2}" && cp "$OUT"/*.json "$OUT"/*.log "$OUT"/ledger.txt "$OUT"/*.npz "$D/${RUN:-state2}/" 2>/dev/null; echo done >> "$OUT/ledger.txt"
