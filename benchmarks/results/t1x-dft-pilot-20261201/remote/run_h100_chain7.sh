#!/bin/sh
# H100 notebook chain 7 (after chain 6): GPU4PySCF 1.9.3 against 1.9.0 on four tune streams (8 to 19 atoms),
# DF and Direct arms, default thresholds, level 3, one thread, empty caches, work-v5 scripts.
#   1.9.3: B3LYP and wB97X.  1.9.0: wB97X (its B3LYP streams exist in runs/quick2/b3lyp).
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
B=$R/build-1cb7b7b
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
W=$R/work-v5; BS=$R/inputs/basis; Q=$R/runs/quick7; IN=$R/inputs/t1x-v3
G=$W/stream/gates-tune.json; C0=$B/campaign-config.json; C3=$R/g4p-193/campaign-config-g4p193.json; RS=$W/stream/run_streams.py
ARMS=gpu4pyscf:df,gpu4pyscf:direct
STREAMS="C2H2N4/rxn0834 C4H6O2/rxn4050 C5H10O2/rxn5719 C6H12O/rxn5941"
mkdir "$Q" || exit 3
while [ ! -e "$R/runs/quick6/finished" ]; do sleep 15; done
cd "$B/source" || exit 1
date -u +%FT%TZ > "$Q/started"
"$PY" -I "$RS" "$C3" "$IN" "$BS" tune wb97x 3 "$G" "$Q/g4p193-wb97x" default $ARMS $STREAMS > "$Q/g4p193-wb97x.log" 2>&1
echo $? > "$Q/g4p193-wb97x.exit"
"$PY" -I "$RS" "$C0" "$IN" "$BS" tune wb97x 3 "$G" "$Q/g4p190-wb97x" default $ARMS $STREAMS > "$Q/g4p190-wb97x.log" 2>&1
echo $? > "$Q/g4p190-wb97x.exit"
"$PY" -I "$RS" "$C3" "$IN" "$BS" tune b3lyp 3 "$G" "$Q/g4p193-b3lyp" default $ARMS $STREAMS > "$Q/g4p193-b3lyp.log" 2>&1
echo $? > "$Q/g4p193-b3lyp.exit"
date -u +%FT%TZ > "$Q/finished"
