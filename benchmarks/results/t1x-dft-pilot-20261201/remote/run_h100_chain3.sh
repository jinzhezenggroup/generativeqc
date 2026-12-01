#!/bin/sh
# H100 notebook chain 3 (after the chain-2 quick test): wB97M-V DF pair, thread check, extra protocol variants.
# Uses the work-v3 scripts and t1x-v3 inputs (tune streams identical to t1x-v2).
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
B=$R/build-1cb7b7b
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
W=$R/work-v3; IN=$R/inputs/t1x-v3; BS=$R/inputs/basis; Q=$R/runs/quick3; P=$R/runs/protocol3
mkdir "$Q" "$P" || exit 3
while [ ! -e "$R/runs/quick2/finished" ]; do sleep 15; done
# The chain-2 refinement variants are rerun at the end of this chain; stop that stage so timed runs own the GPU.
sleep 5; pkill -f protocol-g4p-refine.jsonl; sleep 5
echo "stopped-by-chain3 $(date -u +%FT%TZ)" > "$R/runs/protocol2/refine-STOPPED"
cd "$B/source" || exit 1
date -u +%FT%TZ > "$Q/started"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader > "$Q/gpu-apps-before.txt" 2>&1
"$PY" -I "$W/stream/run_streams.py" "$B/campaign-config.json" "$IN" "$BS" tune wb97mv 3 "$W/stream/gates-tune.json" "$Q/wb97mv-df" default \
  gqc:df,gpu4pyscf:df > "$Q/wb97mv-df.log" 2>&1
echo $? > "$Q/wb97mv-df.exit"
THREADS=8 "$PY" -I "$W/stream/run_streams.py" "$B/campaign-config.json" "$IN" "$BS" tune b3lyp 3 "$W/stream/gates-tune.json" "$Q/b3lyp-threads8" default \
  gqc:direct,gpu4pyscf:direct,gqc:df,gpu4pyscf:df C2H2N4/rxn0834 C4H6O2/rxn4050 C5H10O2/rxn5719 C6H12O/rxn5941 > "$Q/b3lyp-threads8.log" 2>&1
echo $? > "$Q/b3lyp-threads8.exit"
date -u +%FT%TZ > "$Q/finished"
date -u +%FT%TZ > "$P/started"
timeout 14400 "$PY" -I "$W/stream/arm_exec.py" "$B/campaign-config.json" gpu4pyscf "$P/g4p-cache" "$W/protocol/protocol_g4p.py" "$IN" "$BS" "$P/protocol-g4p-extra.jsonl" sph-rij-exactk-l3 sph-direct-l5 sph-direct-l3-pyscf631gs > "$P/protocol-g4p-extra.log" 2>&1
echo $? > "$P/protocol-g4p-extra.exit"
date -u +%FT%TZ > "$P/finished"
