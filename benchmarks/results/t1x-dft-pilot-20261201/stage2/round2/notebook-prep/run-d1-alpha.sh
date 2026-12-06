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
end=$(date -u -d "$cutoff" +%s)
(( end - $(date -u +%s) >= 2700 ))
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
  tar -C "$work" --exclude='*.cache' -czf "$shared/raw.tar.gz" results || archive_rc=$?
  if (( archive_rc == 0 )); then
    sha256sum "$shared/raw.tar.gz" > "$shared/raw.sha256" || archive_rc=$?
    for case in "$work"/results/*; do
      if [[ -s "$case/receipt.json" ]]; then
        cp "$case/receipt.json" "$shared/$(basename "$case").json" || archive_rc=$?
      fi
    done
  fi
  if (( rc == 0 )); then rc=$archive_rc; fi
  printf '%s\t%s\t%s\ts2r1-round2-d1-alpha\t%s\n' "$start" "$(date -u +%FT%TZ)" "$node" \
    "$rc" | tee -a "$project/wb97x-20261203/windows.txt" > "$shared/window"
  printf '%s\n' "$rc" > "$shared/exit"
  exit "$rc"
}
mkdir "$work/results"
trap finish EXIT
unset GENERATIVEQC_DF_TRACE GENERATIVEQC_DF_PROGRESS_TRACE GENERATIVEQC_DF_HOST_TRACE
unset GENERATIVEQC_DF_VALUE_STORAGE GENERATIVEQC_DIAGNOSTIC_GEOMETRY_RYS_LR
export THREADS=1
"$python" -I -B arm_exec.py "$config" gqc "$work/identity.cache" \
  "$work/drivers/verify_build.py" "$config" "$revision" > "$shared/native.json"
for level in 3 5; do
  for frame in 1941 9; do
    stream=C6H12O/rxn5941
    sid=t1x:$stream:$frame
    case_dir=$work/results/L$level-$frame
    mkdir "$case_dir"
    command=(
      env "GENERATIVEQC_DIAGNOSTIC_GEOMETRY_RYS_LR=$case_dir/action"
      "$python" -I -B arm_exec.py "$config" gqc "$case_dir/cold.cache" "$work/drivers/profile_one.py"
      "$project" "$project/work-wb97x-589b5c1" "$case_dir/result" gqc-direct "$stream" "$level" "$sid" plain
    )
    printf '%q ' "${command[@]}" > "$case_dir/command.txt"
    printf '\n' >> "$case_dir/command.txt"
    "${command[@]}" > "$case_dir/run.log" 2>&1
    "$python" -I -B read-d1-alpha.py "$case_dir" "$sid" "$level" \
      > "$case_dir/receipt.json" 2> "$case_dir/receipt.log"
  done
done
