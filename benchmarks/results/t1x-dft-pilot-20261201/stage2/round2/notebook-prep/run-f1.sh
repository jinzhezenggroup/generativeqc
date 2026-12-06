#!/bin/bash
set -euo pipefail
project=$1
shared=$2
bundle=$3
work=$4
node=$5
base=$6
candidate=$7
cutoff=$8
end=$(date -u -d "$cutoff" +%s)
(( end - $(date -u +%s) >= 4500 ))
python=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
mkdir "$work" "$shared"
cp -a "$bundle/." "$work/drivers"
cd "$work/drivers"
sha256sum -c SHA256SUMS
test "$(sha256sum dft_stream.py | cut -d ' ' -f 1)" = 8619baf35b4386dce74acd89f28ba0fb04f68c9667f2a679d6ba8539c7a2b2de
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader > "$shared/placement.txt"
start=$(date -u +%FT%TZ)
finish() {
  local rc=$?
  local archive_rc=0
  trap - EXIT
  if [[ -d "$work/results" ]]; then
    (cd "$work/results" && find . -type f ! -path '*.cache/*' ! -path '*/cupy-compiled/*' \
       -print0 | tar --null -T - -czf "$shared/raw.tar.gz") || archive_rc=$?
    if (( archive_rc == 0 )); then
      sha256sum "$shared/raw.tar.gz" > "$shared/raw.sha256" || archive_rc=$?
      for name in engagement/qualification.json paired/summary.json paired/trace-receipts.json; do
        if [[ -f "$work/results/$name" ]]; then
          mkdir -p "$shared/$(dirname "$name")"
          cp "$work/results/$name" "$shared/$name"
        fi
      done
    fi
  fi
  if (( rc == 0 )); then rc=$archive_rc; fi
  printf '%s\t%s\t%s\ts2r1-round2-f1\t%s\n' "$start" "$(date -u +%FT%TZ)" "$node" \
    "$rc" | tee -a "$project/wb97x-20261203/windows.txt" > "$shared/window"
  printf '%s\n' "$rc" > "$shared/exit"
  exit "$rc"
}
trap finish EXIT
for config in "$base" "$candidate"; do
  revision=$("$python" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_revision"])' "$config")
  THREADS=1 "$python" -I -B arm_exec.py "$config" gqc "$work/identity-${revision:0:7}" \
    "$work/drivers/verify_build.py" "$config" "$revision" > "$shared/loaded-${revision:0:7}.json"
done
"$python" -I -B "$work/drivers/f1-campaign.py" "$project" "$base" "$candidate" "$work/results" \
  > "$shared/controller.log" 2>&1
