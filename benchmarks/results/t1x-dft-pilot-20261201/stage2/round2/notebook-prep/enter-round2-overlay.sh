#!/bin/bash
set -euo pipefail
project=$1
scratch=$2
receipts=$3
node=$4
cutoff=$5
overlay=$6
label=$7
previous_drivers=$8
shift 8
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
(cd "$overlay"; sha256sum -c SHA256SUMS)
(cd "$previous_drivers"; sha256sum -c SHA256SUMS)
drivers=$scratch/$label-build-drivers
mkdir "$drivers"
cp -a "$previous_drivers/." "$drivers/"
cp "$overlay/patches/"*.patch "$drivers/patches/"
cp "$overlay/source-lock/"*.json "$drivers/source-lock/"
cd "$drivers"
{
  grep -vE '  (patches|source-lock)/' "$previous_drivers/SHA256SUMS" || true
  sha256sum patches/*.patch source-lock/*.json
} > SHA256SUMS
export S2R2_BUILD_DRIVERS=$drivers
exec /bin/bash "$drivers/build-round2-variants.sh" \
  "$project" "$scratch" "$receipts" "$node" "$cutoff" "$@"
