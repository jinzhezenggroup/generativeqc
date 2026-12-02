#!/bin/sh
# H100 notebook diag 9: does GenerativeQC's cold frozen-VV10 proposal schedule cost or save
# time for wB97M-V/6-31G(d) on small Transition1x molecules?  Same build, same four tune
# streams and structures as diag 8 (warm-up + 3 structures, one thread, empty caches,
# VV10 grid level 3).  "off" sets GENERATIVEQC_VV10_FROZEN_POTENTIAL_SEED=0 and
# GENERATIVEQC_VV10_NATIVE_SEED=0 (docs/user/initial_guesses.md: this disables the
# provisional schedule, not VV10).  Diagnostic only; not a measurement-protocol run.
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
B=$R/build-9d0b83c; C=$R/g4p-latest-20261202/campaign-config.json
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
W=$R/work-v7; IN=$R/inputs/t1x-v3-short; BS=$R/inputs/basis; G=$W/stream/gates-tune.json; RS=$W/stream/run_streams.py
O=$R/runs/diag9
STREAMS="C2H2N4/rxn0834 C4H6O2/rxn4050 C5H10O2/rxn5719 C6H12O/rxn5941"
GQC_E=gqc:df:energy,gqc:direct:energy
mkdir "$O" || exit 3
cd "$B/source" || exit 1
date -u +%FT%TZ > "$O/started"
nvidia-smi --query-gpu=name,uuid,pci.bus_id --format=csv,noheader > "$O/gpu.txt"
unset GENERATIVEQC_VV10_FROZEN_POTENTIAL_SEED GENERATIVEQC_VV10_NATIVE_SEED CACHE_ROOT THREADS STEP_SAMPLER GQC_CONV RESIDUALS
step() {  # name level arms [VAR=value ...]
  name=$1 level=$2 arms=$3
  shift 3
  env WARMUP=1 NLC_GRID=3 "$@" "$PY" -I "$RS" "$C" "$IN" "$BS" tune wb97mv "$level" "$G" "$O/$name" default "$arms" $STREAMS > "$O/$name.log" 2>&1
  echo $? > "$O/$name.exit"
}
OFF="GENERATIVEQC_VV10_FROZEN_POTENTIAL_SEED=0 GENERATIVEQC_VV10_NATIVE_SEED=0"
step l5-base 5 $GQC_E,gpu4pyscf:direct:energy
step l5-off 5 $GQC_E $OFF
step l3-base 3 $GQC_E
step l3-off 3 $GQC_E $OFF
step l5-off-ef 5 gqc:df,gqc:direct $OFF
step l5-base-ef 5 gqc:direct
date -u +%FT%TZ > "$O/finished"
