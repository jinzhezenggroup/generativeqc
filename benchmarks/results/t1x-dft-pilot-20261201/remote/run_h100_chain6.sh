#!/bin/sh
# H100 notebook chain 6 (after chain 5), tune block, build 1cb7b7b16, work-v5 scripts:
#   1. two reruns of the wB97M-V DF GenerativeQC stream whose device memory rose from 2.3 to 13.4 GB at its
#      14th structure (C6H12O/rxn5941, full tune IDs), to see whether the rise recurs at the same structure
#   2. the GPU4PySCF exact-J/K phase profile again with the GPU to itself
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
B=$R/build-1cb7b7b
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
W=$R/work-v5; BS=$R/inputs/basis; Q=$R/runs/quick6
G=$W/stream/gates-tune.json; C=$B/campaign-config.json; RS=$W/stream/run_streams.py
mkdir "$Q" || exit 3
while [ ! -e "$R/runs/quick5/finished" ]; do sleep 15; done
cd "$B/source" || exit 1
date -u +%FT%TZ > "$Q/started"
for i in 1 2; do
  "$PY" -I "$RS" "$C" "$R/inputs/t1x-v3" "$BS" tune wb97mv 3 "$G" "$Q/wb97mv-df-rerun$i" default gqc:df C6H12O/rxn5941 > "$Q/wb97mv-df-rerun$i.log" 2>&1
  echo $? > "$Q/wb97mv-df-rerun$i.exit"
done
for xc in B3LYP HYB_GGA_XC_WB97X; do
  "$PY" -I "$W/stream/arm_exec.py" "$C" gpu4pyscf "$Q/profile-cache-$xc" "$W/protocol/g4p_direct_profile_v2.py" "$R/inputs/t1x-v3" "$BS" \
    "$Q/g4p-direct-profile-$xc.json" $xc C2H2N4/rxn0834 C6H12O/rxn5941 > "$Q/g4p-direct-profile-$xc.log" 2>&1
  echo $? > "$Q/g4p-direct-profile-$xc.exit"
done
date -u +%FT%TZ > "$Q/finished"
