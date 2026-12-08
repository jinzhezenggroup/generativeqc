#!/bin/bash
# Post-hoc diagnosis of t1x:C3H3NO3/rxn6966:201 (user decision 2026-12-08 ~14:58Z). Frozen worker and build F on NB5.
set -u
R=${R:?Set R to the absolute qz campaign root}
D=$R/stage2/round2/diag-l5-rxn6966
FROZEN=$R/stage2/round2/remeasure-F/frozen
PY=${R}/../h100-portability/20261027-fd06/env/bin/python
GW=/tmp/gqc-entry-gate-on-F-5f8269e5c
C=$GW/snapshot/campaign-config-g4p-latest.json
[ "$(sha256sum $GW/snapshot/build/libgenerativeqc.so.0.1.0 | cut -d' ' -f1)" = 61fdb2c2936cf2ff7f23a28e120f142fd41f8effae27966f493dbe93ab32b6e4 ] || exit 4
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || exit 6
OUT=/tmp/gqc-diag-l5-rxn6966/reproduce
mkdir -p "$OUT"
run() { # name level arms
  local name=$1 level=$2 arms=$3 start
  start=$(date -u +%FT%TZ)
  env -u CACHE_ROOT THREADS=1 WARMUP=1 "$PY" -I -B "$FROZEN/stream/run_streams.py" "$C" "$D/inputs-201" "$R/inputs/basis" measure wb97x "$level" \
    "$FROZEN/stream/gates-measure-wb97x-l$level-589b5c1.json" "$OUT/$name" default "$arms" C3H3NO3/rxn6966 > "$OUT/$name.log" 2>&1
  echo "$start $(date -u +%FT%TZ) $name rc=$?" >> "$OUT/ledger.txt"
}
run l5-a 5 gqc:df,gqc:direct,gpu4pyscf:df
run l3-a 3 gqc:df,gqc:direct
run l5-b 5 gqc:df
run l5-c 5 gqc:df
mkdir -p "$D/reproduce" && cp -r "$OUT"/. "$D/reproduce/" && echo done >> "$OUT/ledger.txt"
