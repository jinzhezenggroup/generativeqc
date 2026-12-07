#!/bin/bash
set -euo pipefail

project=$1
bundle=$2
receipts=$3
work=$4
node=$5
cutoff=$6
local=$work/qualification-drivers
out=$work/trace-3581
published=$receipts/trace-3581
python=${project%/*}/h100-portability/20261027-fd06/env/bin/python
versions=$project/stage2/round2/20261206/tools/nsys-collector.tar.xz

test "$(( $(date -d "$cutoff" +%s) - $(date +%s) ))" -gt 2700
test "$(cat "$receipts/qualification/exit")" = 0
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test -f "$local/profile_one.py"
(
  cd "$bundle"
  sha256sum -c SHA256SUMS
)
export PYTHONDONTWRITEBYTECODE=1 THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for name in ${!GENERATIVEQC_@} ${!S2R2_@}; do
  case "$name" in GENERATIVEQC_DIAG_*|GENERATIVEQC_*TRACE*|GENERATIVEQC_DF_VALUE_STORAGE|S2R2_*)
      printf 'ambient diagnostic override: %s\n' "$name" >&2; exit 2;;
  esac
done
mkdir "$out" "$published"
start=$(date -u +%FT%TZ)
finish() {
  status=$?
  trap - EXIT
  printf '%s\t%s\t%s\ts2r1-round2-add18-trace-3581\t%s\n' \
    "$start" "$(date -u +%FT%TZ)" "$node" "$status" |
    tee -a "$project/wb97x-20261203/windows.txt" > "$published/window"
  printf '%s\n' "$status" > "$published/exit"
  exit "$status"
}
trap finish EXIT
printf '%s\n' "$start" > "$published/start.utc"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader > "$published/placement.txt"
sha256sum "$versions" > "$published/profiler-sha256.txt"
tar -tJf "$versions" > "$out/tool-files.txt"
if grep -qE '(^|/)\.env' "$out/tool-files.txt"; then
  printf 'unexpected dotenv filename in the profiler archive\n' >&2
  exit 2
fi
mkdir "$out/nsight"
tar -xJf "$versions" -C "$out/nsight"
nsys=$out/nsight/bin/nsys
"$nsys" --version > "$published/nsys-version.txt"
cp "$bundle/reduce-3581.py" "$out/"
for arm in M2 C2; do
  config=$(cat "$receipts/build-$arm/config")
  for level in 3 5; do
    for frame in 9 1941; do
      id=t1x:C6H12O/rxn5941:$frame
      case_dir="$out/$arm-L$level-$frame"
      mkdir "$case_dir"
      command=("$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none
        --cuda-graph-trace=node --export=none --output "$case_dir/xc"
        "$python" -I -B "$local/arm_exec.py" "$config" gqc "$case_dir/cold.cache"
        "$local/profile_one.py" "$project" "$project/work-wb97x-589b5c1" "$case_dir/result"
        gqc C6H12O/rxn5941 "$level" "$id" plain)
      printf '%q ' "${command[@]}" > "$case_dir/command.txt"
      printf '\n' >> "$case_dir/command.txt"
      "${command[@]}" > "$case_dir/nsys.log" 2>&1
      "$nsys" export --type=sqlite --output "$case_dir/xc.sqlite" "$case_dir/xc.nsys-rep" \
        > "$case_dir/export.log" 2>&1
      sha256sum "$case_dir/xc.nsys-rep" >> "$published/raw-sha256.txt"
      printf 'PASS %s L%s %s\n' "$arm" "$level" "$id"
    done
  done
done
"$python" -I -B "$out/reduce-3581.py" "$out" "$published/launches.json"
