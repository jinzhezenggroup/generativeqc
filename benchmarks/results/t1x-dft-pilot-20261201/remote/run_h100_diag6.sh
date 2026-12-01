#!/bin/sh
# H100 notebook diagnostics (untimed; may share the GPU with the accuracy-only protocol variants):
#   1. smoke of the tight GenerativeQC option, the warm-up flag and the iteration diagnostics (3 structures)
#   2. phase timers and cProfile of a GPU4PySCF exact-J/K SCF on an 8-atom and a 19-atom stream, B3LYP and wB97X
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
B=$R/build-1cb7b7b
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
W=$R/work-v5; BS=$R/inputs/basis; Q=$R/runs/diag6; C=$B/campaign-config.json
mkdir "$Q" || exit 3
cd "$B/source" || exit 1
date -u +%FT%TZ > "$Q/started"
"$PY" -I "$W/stream/arm_exec.py" "$C" gqc "$Q/smoke-cache" "$W/stream/dft_stream.py" --engine gqc --method b3lyp --jk df \
  --geometries "$R/inputs/t1x-v3-short/geometries.json" --stream C2H2N4/rxn0834 --ids "$R/inputs/t1x-v3-short/ids/C2H2N4__rxn0834.txt" \
  --orbital-basis "$BS/bse-6-31g_st_-v1.json.xz" --aux-basis "$BS/bse-def2-universal-jkfit-v1.json.xz" --grid-level 3 \
  --gates "$W/stream/gates-tune.json" --out "$Q/smoke-gqc-tight" --warmup --gqc-energy-tolerance 1e-12 --gqc-density-tolerance 1e-10 \
  > "$Q/smoke-gqc-tight.log" 2>&1
echo $? > "$Q/smoke-gqc-tight.exit"
for xc in B3LYP HYB_GGA_XC_WB97X; do
  "$PY" -I "$W/stream/arm_exec.py" "$C" gpu4pyscf "$Q/profile-cache-$xc" "$W/protocol/g4p_direct_profile.py" "$R/inputs/t1x-v3" "$BS" \
    "$Q/g4p-direct-profile-$xc.json" $xc C2H2N4/rxn0834 C6H12O/rxn5941 > "$Q/g4p-direct-profile-$xc.log" 2>&1
  echo $? > "$Q/g4p-direct-profile-$xc.exit"
done
date -u +%FT%TZ > "$Q/finished"
