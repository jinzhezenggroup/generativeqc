#!/bin/sh
# H100 notebook diagnostic (untimed; may share the GPU with the accuracy-only protocol variants):
# phase timers and cProfile of a GPU4PySCF exact-J/K SCF on an 8-atom and a 19-atom stream, B3LYP and wB97X.
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
B=$R/build-1cb7b7b
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
W=$R/work-v5; BS=$R/inputs/basis; Q=$R/runs/diag7; C=$B/campaign-config.json
mkdir "$Q" || exit 3
while [ ! -e "$R/runs/diag6/finished" ]; do sleep 5; done
cd "$B/source" || exit 1
date -u +%FT%TZ > "$Q/started"
for xc in B3LYP HYB_GGA_XC_WB97X; do
  "$PY" -I "$W/stream/arm_exec.py" "$C" gpu4pyscf "$Q/profile-cache-$xc" "$W/protocol/g4p_direct_profile_v2.py" "$R/inputs/t1x-v3" "$BS" \
    "$Q/g4p-direct-profile-$xc.json" $xc C2H2N4/rxn0834 C6H12O/rxn5941 > "$Q/g4p-direct-profile-$xc.log" 2>&1
  echo $? > "$Q/g4p-direct-profile-$xc.exit"
done
date -u +%FT%TZ > "$Q/finished"
