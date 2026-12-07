#!/bin/bash
set -euo pipefail

project=$1
bundle=$2
work=$3
builds=$4
node=$5
cutoff=$6
stage=$7
saved=$builds/$stage
archive=$project/stage2/round2/add14-source-matched/bundle-v4
python=${project%/*}/h100-portability/20261027-fd06/env/bin/python
local=$work/$stage-drivers
ledger=$project/wb97x-20261203/windows.txt

export PYTHONDONTWRITEBYTECODE=1 THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for name in ${!GENERATIVEQC_@} ${!S2R2_@}; do
  case "$name" in GENERATIVEQC_DIAG_*|GENERATIVEQC_*TRACE*|GENERATIVEQC_DF_VALUE_STORAGE|S2R2_*)
      printf 'ambient diagnostic override: %s\n' "$name" >&2; exit 2;;
  esac
done
case "$stage" in
  qualification) wall_budget=2700; plan=qualification-inputs.json ;;
  timing) wall_budget=5400; plan=declared-timing.json ;;
  *) printf 'unknown stage %s\n' "$stage" >&2; exit 2;;
esac
test "$(( $(date -d "$cutoff" +%s) - $(date +%s) ))" -gt "$wall_budget"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir "$saved" "$local"
start=$(date -u +%FT%TZ)
finish() {
  status=$?
  trap - EXIT
  printf '%s\t%s\t%s\ts2r1-round2-add18-%s\t%s\n' \
    "$start" "$(date -u +%FT%TZ)" "$node" "$stage" "$status" |
    tee -a "$ledger" > "$saved/window"
  printf '%s\n' "$status" > "$saved/exit"
  exit "$status"
}
trap finish EXIT
printf '%s\n' "$start" > "$saved/start.utc"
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
(cd "$bundle" && sha256sum --check SHA256SUMS) > "$saved/bundle-check.txt"
cp "$bundle/$plan" "$bundle/qualify-m2.py" "$bundle/time-m2.py" "$local/"
for arm in M2 C2; do
  test "$(cat "$builds/build-$arm/exit")" = 0
  config=$(cat "$builds/build-$arm/config")
  revision=$("$python" -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["arms"][sys.argv[2]]["revision"])' "$local/$plan" "$arm")
  "$python" -I -B "$local/arm_exec.py" "$config" gqc "$local/identity-cache-$arm" \
    "$local/verify_build.py" "$config" "$revision" > "$saved/native-$arm.json"
  cmp "$saved/native-$arm.json" "$builds/build-$arm/snapshot-native-readback.json"
done
if [[ $stage == qualification ]]; then
  "$python" -I -B -u "$local/qualify-m2.py" "$project" "$builds" "$work/qualification" \
    "$local/$plan" > "$saved/qualification.log" 2>&1
  gzip -n -c "$work/qualification/qualification.jsonl" > "$saved/qualification.jsonl.gz"
  gzip -n -c "$work/qualification/oracles.json" > "$saved/oracles.json.gz"
else
  test "$(cat "$builds/qualification/exit")" = 0
  read -r commit pushed expected_sha qualified_sha < "$bundle/declaration-push.tsv"
  test "${#commit}" = 40
  test "$(sha256sum "$local/$plan" | cut -d ' ' -f 1)" = "$expected_sha"
  test "$(sha256sum "$work/qualification/qualification.jsonl" | cut -d ' ' -f 1)" = "$qualified_sha"
  test "$(( $(date +%s) - $(date -u -d "$pushed" +%s) ))" -gt 0
  cp "$bundle/declaration-push.tsv" "$saved/"
  "$python" -I -B -u "$local/time-m2.py" "$project" "$builds" "$work/timing" \
    "$local/$plan" "$work/qualification" > "$saved/timing.log" 2>&1
  gzip -n -c "$work/timing/paired-records.jsonl" > "$saved/paired-records.jsonl.gz"
fi
for arm in M2 C2; do
  cp "$work/$stage/$arm/commands.jsonl" "$saved/$arm-commands.jsonl"
done
(cd "$saved" && sha256sum ./*.jsonl.gz > SHA256SUMS)
