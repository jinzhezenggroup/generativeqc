#!/bin/sh
# H100 notebook chain: (1) GPU4PySCF wB97X core protocol variants, (2) B3LYP/6-31G(d) quick test,
# (3) wB97M-V Direct indicator, (4) the two refinement protocol variants. Sequential, one GPU.
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
B=$R/build-1cb7b7b
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
W=$R/work; IN=$R/inputs/t1x-v2; BS=$R/inputs/basis; P=$R/runs/protocol2; Q=$R/runs/quick2
mkdir "$P" "$Q" || exit 3
cd "$B/source" || exit 1
date -u +%FT%TZ > "$P/started"
timeout 10800 "$PY" -I "$W/stream/arm_exec.py" "$B/campaign-config.json" gpu4pyscf "$P/g4p-cache-core" "$W/protocol/protocol_g4p.py" "$IN" "$BS" "$P/protocol-g4p-core.jsonl" sph-direct-l3 cart-direct-l3 sph-dfjk-l3 > "$P/protocol-g4p-core.log" 2>&1
echo $? > "$P/protocol-g4p-core.exit"
date -u +%FT%TZ > "$P/core-finished"
while [ ! -e "$R/runs/smoke2/gqc-smoke.exit" ]; do sleep 15; done
date -u +%FT%TZ > "$Q/started"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader > "$Q/gpu-apps-before.txt" 2>&1
"$PY" -I "$W/stream/run_streams.py" "$B/campaign-config.json" "$IN" "$BS" tune b3lyp 3 "$W/stream/gates-tune.json" "$Q/b3lyp" default \
  gqc:direct,gpu4pyscf:direct,gqc:df,gpu4pyscf:df,gqc:direct:energy,gqc:df:energy > "$Q/b3lyp.log" 2>&1
echo $? > "$Q/b3lyp.exit"
"$PY" -I "$W/stream/run_streams.py" "$B/campaign-config.json" "$IN" "$BS" tune wb97mv 3 "$W/stream/gates-tune.json" "$Q/wb97mv" default \
  gqc:direct,gpu4pyscf:direct > "$Q/wb97mv.log" 2>&1
echo $? > "$Q/wb97mv.exit"
date -u +%FT%TZ > "$Q/finished"
timeout 14400 "$PY" -I "$W/stream/arm_exec.py" "$B/campaign-config.json" gpu4pyscf "$P/g4p-cache-refine" "$W/protocol/protocol_g4p.py" "$IN" "$BS" "$P/protocol-g4p-refine.jsonl" sph-direct-l5 sph-direct-l3-pyscf631gs > "$P/protocol-g4p-refine.log" 2>&1
echo $? > "$P/protocol-g4p-refine.exit"
date -u +%FT%TZ > "$P/finished"
