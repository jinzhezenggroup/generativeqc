#!/bin/bash
# Entry gate on F. Run one notebook's registered grids in order: L3, then L5 (v2: explicit build receipt directory).
# Written by Claude after both Codex sessions hit their usage limits.
# The chain waits for its own build to pass. It also waits for the coordination
# receipt, which Claude writes only after the final-master qualification passes.
# Then it runs the unchanged run-gate wrapper once per grid. It stops at the
# first nonzero exit, and it never retries.
set -euo pipefail
project=$1
bundle=$2
work=$3
node=$4
notebook=$5
block=$6
label=entry-gate-on-F
nbdir=$bundle/$notebook
build=$7
coordination=$bundle/coordination-$label.json
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
log "chain start $notebook $block node=$node"
until [[ -f "$build/exit-$label.txt" ]]; do sleep 30; done
test "$(cat "$build/exit-$label.txt")" = 0
log "build passed"
until [[ -f "$coordination" ]]; do sleep 30; done
log "coordination present sha256=$(sha256sum "$coordination" | cut -d' ' -f1)"
for level in 3 5; do
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    log "grid L$level start"
    status=0
    bash "$bundle/run-gate-$label.sh" "$project" "$bundle" "$work" "$nbdir/gate-$block-l$level" \
        "$node" "$notebook" "$block" "$coordination" "$build" "$level" || status=$?
    log "grid L$level exit $status"
    test "$status" = 0
done
log "chain complete"
