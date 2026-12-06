#!/bin/bash
set -euo pipefail
project=$1
scratch=$2
receipts=$3
node=$4
cutoff=$5
overlay=$6
kind=$7

# The pinned promotion stage and PS-1 must have retired before building.
test "$(cat "$receipts/qualification-cache.exit")" = 0
test "$(cat "$receipts/ps1-packed-single/exit")" = 0
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
drivers=$scratch/add6-build-drivers
if [[ ! -d "$drivers" ]]; then
  (cd "$scratch/build-drivers" && sha256sum -c SHA256SUMS)
  mkdir "$drivers"
  cp -a "$scratch/build-drivers/." "$drivers/"
  cp -a "$overlay/." "$drivers/"
  cp "$drivers/add6-checks.sha256" "$drivers/SHA256SUMS"
fi
export S2R2_BUILD_DRIVERS=$drivers
exec /bin/bash "$drivers/build-round2-variants.sh" \
  "$project" "$scratch" "$receipts" "$node" "$cutoff" "$kind"
