#!/bin/bash
set -euo pipefail
project=$1
shared=$2
work=$3
node=$4
cutoff=$5
saved=$shared/receipts/qualification
archive=$project/stage2/round2/add14-source-matched/bundle-v4
python=${project%/*}/h100-portability/20261027-fd06/env/bin/python
local=$work/qual-F-drivers
raw=$work/qualification-F
ledger=$project/wb97x-20261203/windows.txt
export PYTHONDONTWRITEBYTECODE=1 THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for name in ${!GENERATIVEQC_@} ${!S2R2_@}; do
  case "$name" in GENERATIVEQC_DIAG_*|GENERATIVEQC_*TRACE*|GENERATIVEQC_DF_VALUE_STORAGE|S2R2_*)
      printf 'ambient diagnostic override: %s\n' "$name" >&2; exit 2;;
  esac
done
test "$(cat "$shared/receipts/build-F/exit")" = 0
test "$(( $(date -d "$cutoff" +%s) - $(date +%s) ))" -gt 2700
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir "$saved" "$local"
start=$(date -u +%FT%TZ)
finish() {
  status=$?
  trap - EXIT
  set +e
  if [[ -f "$raw/qualification.jsonl" ]]; then
    gzip -n -c "$raw/qualification.jsonl" > "$saved/qualification.jsonl.gz"
  fi
  if [[ -f "$raw/F/commands.jsonl" ]]; then
    cp "$raw/F/commands.jsonl" "$saved/F-commands.jsonl"
  fi
  if [[ "$status" != 0 && -d "$raw/F" ]]; then
    find "$raw/F" -maxdepth 1 -name 'L[35]-*.log' -printf '%f\n' | sort | tail -1 | while read -r last; do
      cp "$raw/F/$last" "$saved/failed-call.log"
    done
  fi
  printf '%s\t%s\t%s\ts2r1-round2-entry-gate-library-61fdb2c2-requalification\t%s\n' "$start" "$(date -u +%FT%TZ)" "$node" "$status" |
    tee -a "$ledger" > "$saved/window"
  printf '%s\n' "$status" > "$saved/exit"
  exit "$status"
}
trap finish EXIT
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader > "$saved/placement.txt"
(
  cd "$archive"
  for file in arm_exec.py bse_inputs.py devset-v1.json endpoint-cases.json paired_campaign.py \
      profile_one.py prototype_pairs.py ps-owner-split-campaign.py ps1-campaign.py \
      registered-cohort.json both-packed-stack-campaign.py verify_build.py d10-qualification.json.gz \
      packed-planner-campaign.py resident-ao-campaign.py qualify-production.py qualify-retained.py \
      final-route-readback.py dft_stream.py ks_execution_readback.py source-matched.py; do
    line=$(awk -v file="$file" '$2 == file {print $0}' SHA256SUMS)
    test -n "$line"
    printf '%s\n' "$line" | sha256sum --check
    cp "$file" "$local/"
  done
) > "$saved/archive-check.txt"
(
  cd "$shared/qual-input"
  sha256sum --check SHA256SUMS
  for file in F-plan.json C2-plan.json qualified-C2-ranks.jsonl read_qualified_C2.py qualify_F.py qualify-m2.py \
      qualification.jsonl.gz oracles.json.gz; do
    cp "$file" "$local/"
  done
) > "$saved/bundle-check.txt"
config=$(cat "$shared/receipts/build-F/config")
revision=5f8269e5c630855e07bde02e06caedecb14d4ffb
"$python" -I -B "$local/arm_exec.py" "$config" gqc "$local/identity-cache" \
  "$local/verify_build.py" "$config" "$revision" > "$saved/native-F.json"
cmp "$saved/native-F.json" "$shared/receipts/build-F/snapshot-native-readback.json"
"$python" -I -B -u "$local/qualify_F.py" "$project" "$shared/receipts" "$raw" \
  "$local/F-plan.json" > "$saved/qualification.log" 2>&1
