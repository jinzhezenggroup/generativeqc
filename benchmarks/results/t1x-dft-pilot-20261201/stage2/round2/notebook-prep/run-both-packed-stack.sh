#!/bin/bash
set -euo pipefail
project=$1
shared=$2
bundle=$3
work=$4
node=$5
config=$6
revision=$7
cutoff=$8
receipt=$9
mode=${10:-full}
prior=${11:-}

end=$(date -u -d "$cutoff" +%s)
python=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
mkdir "$work" "$shared"
cp -a "$bundle/." "$work/drivers"
cd "$work/drivers"
sha256sum -c SHA256SUMS
test "$(sha256sum dft_stream.py | cut -d ' ' -f 1)" = 8619baf35b4386dce74acd89f28ba0fb04f68c9667f2a679d6ba8539c7a2b2de
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1

run_stage() (
  local stage=$1 allowance=$2 start
  local output=$work/$stage saved=$shared/$stage
  mkdir "$saved"
  if (( end - $(date -u +%s) < allowance )); then
    printf '%s remaining runway below %s seconds for %s\n' "$(date -u +%FT%TZ)" \
      "$allowance" "$stage" > "$saved/deferred"
    exit 3
  fi
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
  nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader > "$saved/placement.txt"
  start=$(date -u +%FT%TZ)
  printf '%s\n' "$start" > "$saved/start.utc"
  finish_stage() {
    local status=$? archive_status=0 stop
    stop=$(date -u +%FT%TZ)
    trap - EXIT
    printf '%s\t%s\t%s\ts2r1-round2-both-packed-stack-%s\t%s\n' \
      "$start" "$stop" "$node" "$stage" "$status" |
      tee -a "$project/wb97x-20261203/windows.txt" > "$saved/window"
    if [[ -d "$output" ]]; then
      (
        cd "$output"
        find . -type d -name '*.cache' -prune -o -type f \( \
          -name '*.json' -o -name '*.jsonl' -o -name '*.log' -o -name '*.memory-mib' \) \
          -print0 | tar --null -T - -czf "$saved/raw.tar.gz"
        sha256sum "$saved/raw.tar.gz" > "$saved/raw.sha256"
        find . -maxdepth 1 -type f -name '*.json' -print0 |
          tar --null -T - -czf "$saved/derived.tar.gz"
      ) || archive_status=$?
      for name in qualification.json comparisons.json summary.json; do
        [[ ! -r "$output/$name" ]] || cp "$output/$name" "$saved/"
      done
    fi
    if (( status == 0 )); then status=$archive_status; fi
    printf '%s\n' "$status" > "$saved/exit"
    exit "$status"
  }
  trap finish_stage EXIT
  if [[ "$stage" == engagement || "$stage" == resume-stack-engagement ]]; then
    "$python" -I -B arm_exec.py "$config" gqc "$work/identity.cache" \
      "$work/drivers/verify_build.py" "$config" "$revision" > "$shared/native.json"
    "$python" -I -B - "$receipt" "$shared/native.json" <<'PY'
import json
from pathlib import Path
import sys

build, loaded = (json.loads(Path(name).read_text()) for name in sys.argv[1:])
assert build["source"]["revision"] == loaded["revision"]
assert build["library_sha256"] == loaded["sha256"]
assert build["native_source_identity"] == loaded["native_identity"]
PY
  fi
  local prerequisite=$work/engagement/qualification.json
  if [[ "$mode" == resume ]]; then
    prerequisite=$prior/qualification.json
    if [[ "$stage" == resume-stack-engagement ]]; then prerequisite=$prior; fi
  fi
  "$python" -I -B both-packed-stack-campaign.py "$project" "$config" "$output" \
    "$revision" "$stage" "$prerequisite" > "$saved/controller.log" 2>&1
)

# Independent stages keep the measured window and the raw outputs attributable.
# The longest timing stage budgets for seven repeats of each comparison.
case "$mode" in
  full) run_stage engagement 5400 ;;
  resume) run_stage resume-stack-engagement 2700 ;;
  *) exit 2 ;;
esac
run_stage profile 1200
run_stage pairs 17100
date -u +%FT%TZ > "$shared/finished"
