#!/bin/bash
set -euo pipefail
project=$1
bundle=$2
work=$3
initial_receipts=$4
receipts=$5
node=$6
(
  finish() { status=$?; trap - EXIT; printf '%d\n' "$status" > "$receipts/controller.exit"; exit "$status"; }
  trap finish EXIT
  printf '%s\n' "$(date -u +%FT%TZ) waiting for first baseline build"
  while [[ ! -s "$initial_receipts/build-M2/exit" ]]; do sleep 20; done
  test "$(cat "$initial_receipts/build-M2/exit")" = 0
  test -f "$work/snapshots/M2/campaign-config-g4p-latest.json"
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
  ln -s "$initial_receipts/build-M2" "$receipts/build-M2-initial"
  bash "$bundle/build-arm.sh" "$project" "$bundle" "$work" "$receipts" "$node" M2-current M2-initial
  ln -s build-M2-current "$receipts/build-M2"
  bash "$bundle/build-arm.sh" "$project" "$bundle" "$work" "$receipts" "$node" C2 M2-current
)
