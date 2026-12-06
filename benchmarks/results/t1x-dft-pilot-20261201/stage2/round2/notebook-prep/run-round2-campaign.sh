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
label=$9
shift 9
end=$(date -u -d "$cutoff" +%s)
(( end - $(date -u +%s) >= 5400 ))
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
    (
      cd "$work/results"
      # Large intermediate arrays stay in /tmp. The raw archive preserves
      # plain records, launch commands, logs, counts and traces for review.
      find . -type f ! -path '*.cache/*' ! -path '*/cupy-compiled/*' \
        ! -name '*.bin' ! -name '*.npy' -print0 |
        tar --null -T - -czf "$shared/raw.tar.gz"
      while IFS= read -r name; do
        mkdir -p "$shared/$(dirname "$name")"
        cp "$name" "$shared/$name"
      done < <(find . -maxdepth 2 -type f -name '*.json' | sort)
    ) || archive_rc=$?
    if (( archive_rc == 0 )); then
      sha256sum "$shared/raw.tar.gz" > "$shared/raw.sha256" || archive_rc=$?
    fi
  fi
  if (( rc == 0 )); then rc=$archive_rc; fi
  printf '%s\t%s\t%s\ts2r1-round2-%s\t%s\n' "$start" "$(date -u +%FT%TZ)" "$node" \
    "$label" "$rc" | tee -a "$project/wb97x-20261203/windows.txt" > "$shared/window"
  printf '%s\n' "$rc" > "$shared/exit"
  exit "$rc"
}
trap finish EXIT
export THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
"$python" -I -B arm_exec.py "$config" gqc "$work/identity.cache" \
  "$work/drivers/verify_build.py" "$config" "$revision" > "$shared/native.json"
"$python" -I -B "$work/drivers/$label-campaign.py" "$project" "$config" "$work/results" "$@" \
  > "$shared/controller.log" 2>&1
