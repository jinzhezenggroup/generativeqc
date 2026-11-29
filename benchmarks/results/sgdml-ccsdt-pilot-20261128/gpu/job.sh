#!/usr/bin/env bash
# sGDML DF-CCSD(T) pilot on one qz H100.
# Usage (from the staged task dir): job.sh <phase: tune|measure> <out-name> <library-path> <budget-gib>
#   tune:    both DF models on the first two tune IDs per molecule, --repeat-first
#   measure: full_df then corr_df on the 50 measure IDs per molecule, one fresh
#            process per (molecule, mode), settings frozen from the tune phase.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
phase=$1; out="$root/$2"; lib=$3; budget=$4
base=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC
env_root="$base/h100-portability/20261027-fd06"
python="$env_root/env/bin/python"
cuda=/opt/generativeqc-reuse/cuda-12.9
provider="$env_root/env/lib/python3.11/site-packages/scipy_openblas32/lib"
expected_identity=8dfa36b019a0f51eba6daf578876a914a9d525a80f607dbf10b8a9311aafa257
export GENERATIVEQC_LIBRARY="$lib"
export LD_LIBRARY_PATH="$(dirname "$lib"):$provider:$cuda/lib64:$cuda/targets/x86_64-linux/lib"
export PATH="$env_root/env/bin:$cuda/bin:/usr/bin:/bin"
export PYTHONPATH="$root/source/python:$root/source"
export CUBLAS_WORKSPACE_CONFIG=:16:8 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export NVCC_CCBIN=/usr/bin/g++-12 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$out"
exec > "$out/job.log" 2>&1
echo "START $(date -u +%FT%TZ) phase=$phase lib=$lib budget=$budget host=$(hostname)"
trap 'status=$?; echo "EXIT $status $(date -u +%FT%TZ)"; exit "$status"' EXIT
nvidia-smi > "$out/nvidia-smi.txt"
sha256sum "$lib" > "$out/library-sha256.txt"
"$python" - "$lib" "$expected_identity" <<'PY' > "$out/library-identity.txt"
import ctypes, sys
f = ctypes.CDLL(sys.argv[1]).generativeqc_get_source_identity
f.restype = ctypes.c_char_p
found = f().decode()
print(found)
if found != sys.argv[2]:
    raise SystemExit(f"native source identity {found} != {sys.argv[2]}")
PY
cat "$out/library-identity.txt"
inputs="$root/inputs"
run() {  # run <molecule> <mode> <ids-file> <timeout-s> [extra args]
  local mol=$1 mode=$2 ids=$3 limit=$4; shift 4
  local orb aux
  orb=$("$python" -c "import json,sys;e=json.load(open(sys.argv[1]))[sys.argv[2]];b=e['basis'];print(e['basis_files'][b])" "$inputs/geometries.json" "$mol")
  aux=$("$python" -c "import json,sys;e=json.load(open(sys.argv[1]))[sys.argv[2]];b=e['basis'];print(e['basis_files'][b+'-jkfit'])" "$inputs/geometries.json" "$mol")
  local tag="$mol-$mode"
  local cache="$out/cache/$tag"
  mkdir -p "$cache"
  echo "RUN $tag $(date -u +%FT%TZ)"
  set +e
  GENERATIVEQC_STATIONARY_CACHE="$cache/runtime" GENERATIVEQC_JIT_SCCACHE_ROOT="$cache/jit" \
    timeout "$limit" "$python" -B -u "$root/gqc_stream.py" --geometries "$inputs/geometries.json" \
      --molecule "$mol" --ids "$ids" --mode "$mode" --orbital-basis "$inputs/basis/$orb" \
      --aux-basis "$inputs/basis/$aux" --budget-gib "$budget" --out "$out/$tag" "$@" > "$out/$tag.log" 2>&1
  echo "DONE $tag exit=$? $(date -u +%FT%TZ)"
  set -e
}
case "$phase" in
  tune)
    for mol in malonaldehyde benzene toluene ethanol; do
      head -2 "$inputs/$mol-tune.txt" > "$out/$mol-tune2.txt"
      for mode in full_df corr_df; do run "$mol" "$mode" "$out/$mol-tune2.txt" 3600 --repeat-first; done
    done ;;
  measure)
    for mode in full_df corr_df; do
      for mol in malonaldehyde benzene toluene ethanol; do run "$mol" "$mode" "$inputs/$mol-measure.txt" 21600; done
    done ;;
  *) exit 2 ;;
esac
