#!/bin/bash
set -euo pipefail
project=$1
bundle=$2
trace_bundle=$3
work=$4
receipt=$5
node=$6
cutoff=$7
finish() { status=$?; trap - EXIT; printf '%s\n' "$status" > "$receipt/untimed-controller.exit"; exit "$status"; }
trap finish EXIT
test "$(cat "$receipt/controller.exit")" = 0
bash "$bundle/run-m2-controls.sh" "$project" "$bundle" "$work" "$receipt" "$node" "$cutoff" qualification
bash "$trace_bundle/trace-3581.sh" "$project" "$trace_bundle" "$receipt" "$work" "$node" "$cutoff"
