#!/bin/bash
set -euo pipefail
project=$1
shared=$2
drivers=$3
work=$4
node=$5
variant_configs=$6
step=$7
python=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
mkdir "$work"
cp -a "$drivers/." "$work/drivers"
cd "$work/drivers"
sha256sum -c SHA256SUMS
nvidia-smi --query-gpu=name,uuid --format=csv,noheader
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
start=$(date -u +%FT%TZ)
finish() {
  rc=$?
  trap - EXIT
  printf '%s\n' "$rc" > "$shared/$step.exit"
  printf '%s\t%s\t%s\ts2r1-c1-%s\t%s\n' "$start" "$(date -u +%FT%TZ)" "$node" "$step" "$rc" |
    tee -a "$project/wb97x-20261203/windows.txt" > "$shared/$step.window"
  for name in cohort summary cap-failure route-failure trace-receipts; do
    [[ ! -f "$work/results/$name.json" ]] || cp "$work/results/$name.json" "$shared/$step-$name.json"
  done
  [[ ! -f "$work/driver.log" ]] || tail -n 80 "$work/driver.log" > "$shared/$step-driver-tail.log"
  if (( rc )); then
    find "$work/results" -maxdepth 1 -type f -name '*.log' -print 2>/dev/null |
      sort | tail -1 | while read -r f; do tail -n 80 "$f"; done > "$shared/$step-last-child.log"
  fi
  exit "$rc"
}
trap finish EXIT
"$python" -B "$work/drivers/paired_campaign.py" \
  --project "$project" --out "$work/results" --configs "$variant_configs" --step "$step" > "$work/driver.log" 2>&1
