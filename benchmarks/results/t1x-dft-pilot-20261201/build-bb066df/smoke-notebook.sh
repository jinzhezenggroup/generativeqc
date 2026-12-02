#!/bin/sh
set -eu
B=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
R=${B%/*}
W=$R/work-v8
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
mode=${1:-smoke}
case "$mode" in
  smoke|trace) ;;
  *) exit 2 ;;
esac
OUT=$B/$mode
mkdir "$OUT"
cd "$B/source"
test -s "$B/campaign-config-g4p-latest.json"
test -s "$R/inputs/t1x-v3-short/ids/C2H2N4__rxn0834.txt"
unset GENERATIVEQC_DF_TRACE GENERATIVEQC_DF_PROGRESS_TRACE GENERATIVEQC_DF_HOST_TRACE
unset GENERATIVEQC_VV10_FROZEN_POTENTIAL_SEED GENERATIVEQC_VV10_NATIVE_SEED GQC_TILE_POINTS
unset CACHE_ROOT WARMUP RESIDUALS GQC_CONV STEP_SAMPLER
export THREADS=1 NLC_GRID=3
code=0
for level in 3 5; do
  if [ "$mode" = trace ]; then
    export GENERATIVEQC_DF_TRACE="$OUT/l$level.trace.jsonl"
  fi
  "$PY" -I -B "$W/stream/run_streams.py" "$B/campaign-config-g4p-latest.json" \
    "$R/inputs/t1x-v3-short" "$R/inputs/basis" tune wb97mv "$level" "$W/stream/gates-tune.json" \
    "$OUT/l$level" default gqc:df,gqc:direct C2H2N4/rxn0834 > "$OUT/l$level.log" 2>&1 || code=$?
  printf '%s\n' "$code" > "$OUT/l$level.exit"
  if [ "$code" -ne 0 ]; then
    break
  fi
done
printf '%s\n' "$code" > "$OUT/exit"
printf 'Finished %s with status %s\n' "$mode" "$code"
exit "$code"
