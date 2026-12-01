#!/bin/sh
# H100 notebook chain 4 (after chain 3), tune block, build 1cb7b7b16, work-v4 scripts:
#   1. start-up overhead (B3LYP, warm-up + 3 structures per stream): empty caches, then one persistent cache per arm
#   2. stopping-threshold check on the DF arm (8 protocol IDs per stream): both engines at their defaults with
#      GPU4PySCF post-call residuals, and a tight GPU4PySCF reference; B3LYP, wB97M-V, and wB97X (GPU4PySCF only)
#   3. level-5 grid pair (B3LYP, 8 protocol IDs per stream, all four arms)
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
B=$R/build-1cb7b7b
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
W=$R/work-v4; BS=$R/inputs/basis; Q=$R/runs/quick4
INS=$R/inputs/t1x-v3-short; INP=$R/inputs/t1x-v3-protocol
G=$W/stream/gates-tune.json; C=$B/campaign-config.json; RS=$W/stream/run_streams.py
ALL=gqc:df,gpu4pyscf:df,gqc:direct,gpu4pyscf:direct
DF=gqc:df,gpu4pyscf:df
mkdir "$Q" || exit 3
while [ ! -e "$R/runs/protocol3/finished" ]; do sleep 15; done
cd "$B/source" || exit 1
date -u +%FT%TZ > "$Q/started"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader > "$Q/gpu-apps-before.txt" 2>&1

env WARMUP=1 "$PY" -I "$RS" "$C" "$INS" "$BS" tune b3lyp 3 "$G" "$Q/startup-empty" default $ALL > "$Q/startup-empty.log" 2>&1
echo $? > "$Q/startup-empty.exit"
mkdir "$Q/startup-cache"
env WARMUP=1 CACHE_ROOT="$Q/startup-cache" "$PY" -I "$RS" "$C" "$INS" "$BS" tune b3lyp 3 "$G" "$Q/startup-warm" default $ALL > "$Q/startup-warm.log" 2>&1
echo $? > "$Q/startup-warm.exit"
date -u +%FT%TZ > "$Q/startup-finished"

for m in b3lyp wb97mv; do
  env RESIDUALS=1 "$PY" -I "$RS" "$C" "$INP" "$BS" tune $m 3 "$G" "$Q/resid-$m-default" default $DF > "$Q/resid-$m-default.log" 2>&1
  echo $? > "$Q/resid-$m-default.exit"
  env RESIDUALS=1 "$PY" -I "$RS" "$C" "$INP" "$BS" tune $m 3 "$G" "$Q/resid-$m-tight" 1e-12:1e-8 gpu4pyscf:df > "$Q/resid-$m-tight.log" 2>&1
  echo $? > "$Q/resid-$m-tight.exit"
done
env RESIDUALS=1 "$PY" -I "$RS" "$C" "$INP" "$BS" tune wb97x 3 "$G" "$Q/resid-wb97x-default" default gpu4pyscf:df > "$Q/resid-wb97x-default.log" 2>&1
echo $? > "$Q/resid-wb97x-default.exit"
env RESIDUALS=1 "$PY" -I "$RS" "$C" "$INP" "$BS" tune wb97x 3 "$G" "$Q/resid-wb97x-tight" 1e-12:1e-8 gpu4pyscf:df > "$Q/resid-wb97x-tight.log" 2>&1
echo $? > "$Q/resid-wb97x-tight.exit"
date -u +%FT%TZ > "$Q/resid-finished"

"$PY" -I "$RS" "$C" "$INP" "$BS" tune b3lyp 5 "$G" "$Q/b3lyp-level5" default $ALL > "$Q/b3lyp-level5.log" 2>&1
echo $? > "$Q/b3lyp-level5.exit"
date -u +%FT%TZ > "$Q/finished"
