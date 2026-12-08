#!/bin/bash
# Addendum 22: rehearse run-remeasure-F.sh on NB3 with one tune stream at L3.
# Run 1 must time every step. Run 2 reuses the name in a new batch and must be refused at the run-once slot.
set -uo pipefail
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
K=$R/stage2/round2/remeasure-F
O=$K/rehearsal-nb3
GW=/tmp/gqc-entry-gate-on-F-5f8269e5c
mkdir "$O" || exit 3
{ date -u +%FT%TZ; hostname; nvidia-smi --query-gpu=name,uuid --format=csv,noheader; } > "$O/context.txt"
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo busy > "$O/exit"; exit 6; }
mv "$GW" "$GW.requal-nb3"
export REHEARSAL_NAME=rehearsal-nb3 REHEARSAL_STREAMS=C2H2N4/rxn0834 REHEARSAL_SHORT_STREAMS=C2H2N4/rxn0834
bash "$K/run-remeasure-F.sh" tune 3 rehearsal-nb3-1 rehearsal-nb3 > "$O/run1.out" 2>&1
echo $? > "$O/run1.exit"
mv "$GW" "$GW.rehearsal-nb3-1"
rm -rf /tmp/gqc-remeasure-F-rehearsal-nb3.run1 && mv /tmp/gqc-remeasure-F-rehearsal-nb3 /tmp/gqc-remeasure-F-rehearsal-nb3.run1
bash "$K/run-remeasure-F.sh" tune 3 rehearsal-nb3-2 rehearsal-nb3 > "$O/run2.out" 2>&1
echo $? > "$O/run2.exit"
REHEARSAL_NAME=x bash "$K/run-remeasure-F.sh" measure 3 guard-check measure-l3 > "$O/guard.out" 2>&1
echo $? > "$O/guard.exit"
date -u +%FT%TZ >> "$O/context.txt"
echo 0 > "$O/exit"
