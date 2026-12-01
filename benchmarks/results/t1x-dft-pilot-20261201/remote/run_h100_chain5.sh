#!/bin/sh
# H100 notebook chain 5 (after chain 4), tune block, build 1cb7b7b16, work-v5 scripts, 8 protocol IDs per stream:
#   1. GenerativeQC DF arm with tight thresholds (energy 1e-12, density 1e-10; strict AO-residual rule), B3LYP and wB97M-V
#   2. GenerativeQC DF and Direct arms at the defaults with the iteration-composition diagnostics
#      (initial guess, incremental Direct J/K, frozen-VV10 schedule), B3LYP and wB97M-V
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
B=$R/build-1cb7b7b
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
W=$R/work-v5; BS=$R/inputs/basis; Q=$R/runs/quick5; INP=$R/inputs/t1x-v3-protocol
G=$W/stream/gates-tune.json; C=$B/campaign-config.json; RS=$W/stream/run_streams.py
mkdir "$Q" || exit 3
while [ ! -e "$R/runs/quick4/finished" ]; do sleep 15; done
cd "$B/source" || exit 1
date -u +%FT%TZ > "$Q/started"
for m in b3lyp wb97mv; do
  env GQC_CONV=1e-12:1e-10 "$PY" -I "$RS" "$C" "$INP" "$BS" tune $m 3 "$G" "$Q/resid-$m-gqc-tight" default gqc:df > "$Q/resid-$m-gqc-tight.log" 2>&1
  echo $? > "$Q/resid-$m-gqc-tight.exit"
  "$PY" -I "$RS" "$C" "$INP" "$BS" tune $m 3 "$G" "$Q/diag-$m" default gqc:df,gqc:direct > "$Q/diag-$m.log" 2>&1
  echo $? > "$Q/diag-$m.exit"
done
date -u +%FT%TZ > "$Q/finished"
