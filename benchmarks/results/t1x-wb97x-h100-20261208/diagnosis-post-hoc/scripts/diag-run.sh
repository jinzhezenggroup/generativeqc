#!/bin/bash
# Post-hoc diagnosis of t1x:C3H3NO3/rxn6966:201. Captures GQC KS states, then analyzes them with PySCF/GPU4PySCF.
set -u
R=${R:?Set R to the absolute qz campaign root}
D=$R/stage2/round2/diag-l5-rxn6966
FROZEN=$R/stage2/round2/remeasure-F/frozen
PY=${R}/../h100-portability/20261027-fd06/env/bin/python
C=/tmp/gqc-entry-gate-on-F-5f8269e5c/snapshot/campaign-config-g4p-latest.json
OUT=/tmp/gqc-diag-l5-rxn6966/${RUN:-state2}
mkdir -p "$OUT"
envfor() { "$PY" -I -c 'import json,shlex,sys; c=json.load(open(sys.argv[1])); e={**c["environment"],**c["arm_environment"][sys.argv[2]]}; print(" ".join(f"{k}={shlex.quote(v)}" for k,v in e.items()))' "$C" "$1"; }
GQC_ENV=$(envfor gqc); G4P_ENV=$(envfor gpu4pyscf)
specs=${SPECS:-"df:5 df:3 direct:5"}
for spec in $specs; do
  jk=${spec%%:*}; lv=${spec##*:}; name=gqc-$jk-l$lv
  start=$(date -u +%FT%TZ)
  eval env -i $GQC_ENV HOME=/tmp CUPY_CACHE_DIR=$OUT/$name-cupy GENERATIVEQC_STATIONARY_CACHE=$OUT/$name-rt GENERATIVEQC_JIT_SCCACHE_ROOT=$OUT/$name-jit \
    "$PY" -B -u "$D/capture.py" "$FROZEN/stream" "$R/inputs/t1x-v3/geometries.json" "$R/inputs/basis" "$jk" "$lv" "$OUT/$name.npz" > "$OUT/$name.log" 2>&1
  code=$?; echo "$start $(date -u +%FT%TZ) capture $name rc=$code" >> "$OUT/ledger.txt"
done
start=$(date -u +%FT%TZ)
eval env -i $G4P_ENV HOME=/tmp CUPY_CACHE_DIR=$OUT/g4p-cupy OMP_NUM_THREADS=16 "$PY" -B -u "$D/analyze_state.py" "$FROZEN/stream" "$R/inputs/basis" "$OUT/analysis.json" $OUT/gqc-*.npz > "$OUT/analysis.log" 2>&1
code=$?; echo "$start $(date -u +%FT%TZ) analyze rc=$code" >> "$OUT/ledger.txt"
mkdir -p "$D/${RUN:-state2}" && cp "$OUT"/*.json "$OUT"/*.log "$OUT"/ledger.txt "$OUT"/*.npz "$D/${RUN:-state2}/" && echo done >> "$OUT/ledger.txt"
