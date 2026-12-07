#!/bin/bash
set -euo pipefail
project=$1
bundle=$2
work=$3
previous=$4
receipts=$5
node=$6
cutoff=$7
finish() { status=$?; trap - EXIT; printf '%d\n' "$status" > "$receipts/controller.exit"; exit "$status"; }
trap finish EXIT
test "$(( $(date -d "$cutoff" +%s) - $(date +%s) ))" -ge 5400
test "$(cat "$previous/qualification/exit")" = 0
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
ln -s "$previous/build-C2-final" "$receipts/build-C2-final"
bash "$bundle/build-arm.sh" "$project" "$bundle" "$work" "$receipts" "$node" M2-prime C2-final
ln -s build-M2-prime "$receipts/build-M2"
bash "$bundle/build-arm.sh" "$project" "$bundle" "$work" "$receipts" "$node" C2-prime M2-prime
ln -s build-C2-prime "$receipts/build-C2"
