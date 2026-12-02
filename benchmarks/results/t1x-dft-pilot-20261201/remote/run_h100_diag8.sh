#!/bin/sh
# H100 notebook diag 8 (after the wB97M-V re-tune chain): where the level-5 GenerativeQC wB97M-V time goes.
# Four tune streams of 8-19 atoms from t1x-v3-short (warm-up + 3 structures), one thread, empty caches.
#   l5-nlc3: XC level 5, VV10 level 3 (the protocol setting), energy+forces and energy-only, both engines (DF)
#   l5-nlc5: XC level 5, VV10 level 5 (shared grid), energy+forces, both engines (DF)
#   l3-nlc3: XC level 3, VV10 level 3, energy-only, both engines (DF)
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
B=$R/build-9d0b83c; C=$R/g4p-latest-20261202/campaign-config.json
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
W=$R/work-v6; IN=$R/inputs/t1x-v3-short; BS=$R/inputs/basis; G=$W/stream/gates-tune.json; RS=$W/stream/run_streams.py
O=$R/runs/diag8
STREAMS="C2H2N4/rxn0834 C4H6O2/rxn4050 C5H10O2/rxn5719 C6H12O/rxn5941"
while [ ! -e "$R/runs/retune-wb97mv-9d0b83c.launcher.exit" ]; do sleep 30; done
mkdir "$O" || exit 3
cd "$B/source" || exit 1
date -u +%FT%TZ > "$O/started"
env WARMUP=1 NLC_GRID=3 "$PY" -I "$RS" "$C" "$IN" "$BS" tune wb97mv 5 "$G" "$O/l5-nlc3" default gqc:df,gpu4pyscf:df,gqc:df:energy,gpu4pyscf:df:energy $STREAMS > "$O/l5-nlc3.log" 2>&1
echo $? > "$O/l5-nlc3.exit"
env WARMUP=1 NLC_GRID=5 "$PY" -I "$RS" "$C" "$IN" "$BS" tune wb97mv 5 "$G" "$O/l5-nlc5" default gqc:df,gpu4pyscf:df $STREAMS > "$O/l5-nlc5.log" 2>&1
echo $? > "$O/l5-nlc5.exit"
env WARMUP=1 NLC_GRID=3 "$PY" -I "$RS" "$C" "$IN" "$BS" tune wb97mv 3 "$G" "$O/l3-nlc3" default gqc:df:energy,gpu4pyscf:df:energy $STREAMS > "$O/l3-nlc3.log" 2>&1
echo $? > "$O/l3-nlc3.exit"
date -u +%FT%TZ > "$O/finished"
