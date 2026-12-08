#!/bin/bash
# Addendum 22 amendment: start one formal re-measurement run on this dedicated notebook.
# Usage: bash launch-on-notebook.sh BLOCK LEVEL BATCH
set -euo pipefail
BLOCK=$1 LEVEL=$2 BATCH=$3
NAMES=measure-l3,measure-l5,extension-l3,extension-l5
K=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/stage2/round2/remeasure-F
GW=/tmp/gqc-entry-gate-on-F-5f8269e5c
NAME=$BLOCK-l$LEVEL
mkdir -p "$K/launch"
L=$K/launch/$NAME--$BATCH
mkdir "$L"
{
  date -u +%FT%TZ; hostname
  nvidia-smi --query-gpu=name,uuid,pci.bus_id --format=csv,noheader
  echo "compute-apps: [$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')]"
  ps -eo pid,etimes,args | grep -E 'run_streams|dft_stream|gate_run|run-gate|chain-gate|run-remeasure' | grep -v grep || true
} > "$L/pre-launch.txt" 2>&1
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]
if [ -e "$GW" ]; then mv "$GW" "$GW.before-remeasure-$BATCH"; echo "moved $GW aside" >> "$L/pre-launch.txt"; fi
[ ! -e "/tmp/gqc-remeasure-F-$NAME" ]
nohup bash "$K/run-remeasure-F.sh" "$BLOCK" "$LEVEL" "$BATCH" "$NAMES" > "$L/run.out" 2>&1 < /dev/null &
echo "$!" > "$L/pid"
echo "launched $NAME pid $! at $(date -u +%FT%TZ)"
