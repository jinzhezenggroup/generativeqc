#!/bin/bash
set -euo pipefail
project=$1
shared=$2
drivers=$3
work=$4
node=$5
phase=$6
mkdir "$work"
cp -a "$drivers/." "$work/drivers"
cd "$work/drivers"
sha256sum -c SHA256SUMS
python=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
source_dir() { awk -F '\t' -v key="$1" '$1==key {print $3}' "$shared/heads.tsv"; }
cfg_path() { printf '%s/build-%s/campaign-config-g4p-latest.json\n' "$ROOT" "${1:0:7}"; }
arm() {
  local config=$1 engine=$2 stem=$3 script=$4
  shift 4
  THREADS=1 "$python" -I -B "$work/drivers/arm_exec.py" "$config" "$engine" "$work/cache-$stem" "$script" "$@"
}
start=$(date -u +%FT%TZ)
finish() {
  local rc=$?
  trap - EXIT
  printf '%s\n' "$rc" > "$shared/$phase.exit"
  printf '%s\t%s\t%s\ts2r1-%s\t%s\n' "$start" "$(date -u +%FT%TZ)" "$node" "$phase" "$rc" |
    tee -a "$project/wb97x-20261203/windows.txt" > "$shared/$phase.window"
  exit "$rc"
}
trap finish EXIT
nvidia-smi --query-gpu=name,uuid --format=csv,noheader
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
ROOT=$(dirname "$(cat "$shared/build-base/artifact")")
base=$(source_dir base)
audit=$(source_dir audit)
export_sha=$(source_dir export)
case "$phase" in
build-identities*)
  while IFS=$'\t' read -r kind branch expected; do
    config=$(cfg_path "$expected")
    arm "$config" gqc "verify-$kind" "$work/drivers/verify_build.py" "$config" "$expected" \
      > "$shared/$phase-$kind.json"
  done < "$shared/heads.tsv"
  ;;
track0-a*)
  base_build=$ROOT/build-${base:0:7}
  fixed_src=$ROOT/build-${audit:0:7}/source
  config=$(cfg_path "$base")
  arm "$config" gqc verify-a "$work/drivers/verify_build.py" "$config" "$base" > "$shared/$phase.identity.json"
  audit_run() {
    local src=$1 label=$2
    local tree=$base_build/build
    arm "$config" gqc "$label" "$work/drivers/audit_observer.py" "$src/tools/audit_stationary_aot_package.py" "$tree" "$work/$label-coverage.json" \
      --directory "$tree" --architecture sm_90 --native-library "$tree/libgenerativeqc.so" --require-native-cubin \
      --profile b3lyp_rks --profile wb97mv_rks --profile libxc_262154_rks --output "$work/$label.json" \
      > "$shared/$phase-$label.log" 2>&1
  }
  incumbent_exit=0
  audit_run "$base_build/source" incumbent || incumbent_exit=$?
  printf '%s\n' "$incumbent_exit" > "$shared/$phase-incumbent.exit"
  test "$incumbent_exit" != 0
  grep -F 'generated automatic XC CUDA shards do not register functional 0x4000a' "$shared/$phase-incumbent.log"
  audit_run "$fixed_src" fixed
  "$python" -I -B - "$work/fixed-coverage.json" <<'PY'
import json, sys
result = json.load(open(sys.argv[1]))
assert result["inspected_units"] > 0, result
print(result)
PY
  cp "$work/"{incumbent-coverage,fixed-coverage,fixed}.json "$shared/"
  ;;
track0-e*)
  config=$(cfg_path "$export_sha")
  if [[ "$phase" == track0-e-pbe ]]; then
    config=$(cat "$shared/track0-e-pbe-config")
  fi
  arm "$config" gqc verify-e "$work/drivers/verify_build.py" "$config" "$export_sha" > "$shared/$phase.identity.json"
  cd "$(dirname "$config")/source"
  printf '%s\n' 'import pytest, sys; raise SystemExit(pytest.main(sys.argv[1:]))' > "$work/drivers/pytest_main.py"
  GENERATIVEQC_RESOURCE_CUDA_TEST=1 arm "$config" gqc pytest-e "$work/drivers/pytest_main.py" \
    -q -rs tests/python/test_cuda_ks_result_work.py > "$shared/$phase-pytest.log" 2>&1
  tail -20 "$shared/$phase-pytest.log"
  ;;
worker*)
  config=$project/build-589b5c1/campaign-config-g4p-latest.json
  old=589b5c13e5328cdb108712a7b17f0d97cde2325e
  arm "$config" gqc verify-worker "$work/drivers/verify_build.py" "$config" "$old" > "$shared/$phase.identity.json"
  worker_rc=0
  for engine in gqc gpu4pyscf; do
    rc=0
    arm "$config" "$engine" "worker-$engine" "$work/drivers/worker_smoke.py" "$engine" "$project/inputs/basis" "$work/$engine" 2>&1 |
      tee "$shared/$phase-$engine.jsonl" || rc=$?
    printf '%s\n' "$rc" > "$shared/$phase-$engine.exit"
    (( rc == 0 )) || worker_rc=$rc
  done
  exit "$worker_rc"
  ;;
*) exit 2 ;;
esac
