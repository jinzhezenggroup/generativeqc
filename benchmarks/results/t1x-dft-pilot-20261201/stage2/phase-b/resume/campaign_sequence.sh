#!/bin/bash
set -euo pipefail
project=$1
receipts=$2
drivers=$3
local_root=$4
node=$5
configs=$6
shift 6
test "$#" -gt 0
mkdir "$local_root"
cp "$drivers/campaign.sh" "$local_root/campaign.sh"
printf '%s\n' "$@" > "$receipts/c1-sequence.txt"
for step in "$@"; do
  # The child logs its own GPU window, caps and route before advancing.
  date -u +%FT%TZ
  printf 'Starting %s\n' "$step"
  set +e
  bash "$local_root/campaign.sh" "$project" "$receipts" "$drivers" "$local_root/$step" \
    "$node" "$configs" "$step"
  rc=$?
  set -e
  printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$step" "$rc" >> "$receipts/c1-sequence-outcomes.tsv"
  if (( rc != 0 )); then exit "$rc"; fi
done
