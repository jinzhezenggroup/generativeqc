#!/bin/sh
# H100 Job diag 11 (issue #3461): does an explicit larger SCF XC tile speed up GenerativeQC wB97M-V?
# Build 9d0b83c, the same 4 tune streams as diag 8/9 (warm-up + 3 structures), one thread, empty caches,
# VV10 grid level 3.  The automatic CUDA SCF tile for nonlocal owners with < 512 AOs is 256 points
# (src/dft/ks_tile_policy.hpp); semilocal owners use 1024.  GQC_TILE_POINTS (diag driver only) passes
# KsOptions(tile_points=N), an exact public override that also governs the force tile.
# Diagnostic only; not a measurement-protocol run.
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
B=$R/build-9d0b83c; C=$R/g4p-latest-20261202/campaign-config.json
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
W=$R/work-diag11; IN=$R/inputs/t1x-v3-short; BS=$R/inputs/basis; G=$W/stream/gates-tune.json; RS=$W/stream/run_streams.py
O=$R/runs/diag11
STREAMS="C2H2N4/rxn0834 C4H6O2/rxn4050 C5H10O2/rxn5719 C6H12O/rxn5941"
ARMS=gqc:df:energy,gqc:direct:energy,gqc:df,gqc:direct
mkdir "$O" || exit 3
cd "$B/source" || exit 1
date -u +%FT%TZ > "$O/started"
{ hostname; nvidia-smi --query-gpu=name,uuid,pci.bus_id --format=csv,noheader; nproc; sha256sum "$W/stream/dft_stream.py" "$RS" "$B/build/libgenerativeqc.so"; } > "$O/context.txt" 2>&1
unset GQC_TILE_POINTS GENERATIVEQC_VV10_FROZEN_POTENTIAL_SEED GENERATIVEQC_VV10_NATIVE_SEED CACHE_ROOT THREADS STEP_SAMPLER GQC_CONV RESIDUALS
step() {  # name level [VAR=value ...]
  name=$1 level=$2
  shift 2
  env WARMUP=1 NLC_GRID=3 "$@" "$PY" -I "$RS" "$C" "$IN" "$BS" tune wb97mv "$level" "$G" "$O/$name" default "$ARMS" $STREAMS > "$O/$name.log" 2>&1
  echo $? > "$O/$name.exit"
}
failed=0
for L in 5 3; do
  step l$L-auto "$L" || failed=1
  step l$L-t1024 "$L" GQC_TILE_POINTS=1024 || failed=1
  step l$L-t2048 "$L" GQC_TILE_POINTS=2048 || failed=1
done
date -u +%FT%TZ > "$O/finished"
exit "$failed"
