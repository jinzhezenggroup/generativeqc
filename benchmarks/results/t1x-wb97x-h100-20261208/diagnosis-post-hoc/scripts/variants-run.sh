#!/bin/bash
# Post-hoc diagnosis of t1x:C3H3NO3/rxn6966:201: GQC variants on build F (frozen environment).
set -u
R=${R:?Set R to the absolute qz campaign root}
D=$R/stage2/round2/diag-l5-rxn6966
FROZEN=$R/stage2/round2/remeasure-F/frozen
PY=${R}/../h100-portability/20261027-fd06/env/bin/python
C=/tmp/gqc-entry-gate-on-F-5f8269e5c/snapshot/campaign-config-g4p-latest.json
OUT=/tmp/gqc-diag-l5-rxn6966/variants
mkdir -p "$OUT"
GQC_ENV=$("$PY" -I -c 'import json,shlex,sys; c=json.load(open(sys.argv[1])); e={**c["environment"],**c["arm_environment"]["gqc"]}; print(" ".join(f"{k}={shlex.quote(v)}" for k,v in e.items()))' "$C")
one() { # name jk level guess [ENV=VAL ...]
  local name=$1 jk=$2 lv=$3 guess=$4 start code; shift 4
  start=$(date -u +%FT%TZ)
  eval env -i $GQC_ENV HOME=/tmp CUPY_CACHE_DIR=$OUT/$name-cupy GENERATIVEQC_STATIONARY_CACHE=$OUT/$name-rt GENERATIVEQC_JIT_SCCACHE_ROOT=$OUT/$name-jit "$@" \
    "$PY" -B -u "$D/variant.py" "$FROZEN/stream" "$R/inputs/t1x-v3/geometries.json" "$R/inputs/basis" "$jk" "$lv" "$guess" "$OUT/$name.json" > "$OUT/$name.log" 2>&1
  code=$?; echo "$start $(date -u +%FT%TZ) $name rc=$code" >> "$OUT/ledger.txt"
}
for lv in 3 4 5 6 7; do one df-l$lv df $lv auto; done
one df-l5-occxc0 df 5 auto GENERATIVEQC_CUDA_KS_OCCUPIED_XC=0
one direct-l5-occxc0 direct 5 auto GENERATIVEQC_CUDA_KS_OCCUPIED_XC=0
one df-l5-minao df 5 minao
one direct-l5-minao direct 5 minao
one df-l3-minao df 3 minao
for lv in 4 6; do one direct-l$lv direct $lv auto; done
mkdir -p "$D/variants" && cp "$OUT"/*.json "$OUT"/*.log "$OUT"/ledger.txt "$D/variants/" && echo done >> "$OUT/ledger.txt"
