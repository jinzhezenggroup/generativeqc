#!/bin/bash
set -euo pipefail
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
P=$R/stage2/phase-a
B=$R/build-589b5c1
W=$R/work-wb97x-589b5c1
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
CUDA=/opt/generativeqc-reuse/cuda-12.9
D=/tmp/wb97x-s2r1a
C=$B/campaign-config-g4p-latest.json
node=$1 phase=$2
mkdir -p "$D"
mkdir "$P/claim-$phase"
mkdir "$D/$phase"
start=$(date -u +%FT%TZ)
finish() {
    rc=$?
    trap - EXIT
    printf '%s\t%s\t%s\ts2r1-%s\t%s\n' "$start" "$(date -u +%FT%TZ)" "$node" "$phase" "$rc" | tee -a "$R/wb97x-20261203/windows.txt" > "$P/$phase.window"
    printf '%s\n' "$rc" > "$P/$phase.exit"
    exit "$rc"
}
trap finish EXIT
printf '%s\t%s\n' "$start" "$node" > "$P/$phase.started"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
command -v nsys || true
sha256sum -c "$R/analysis/retune-wb97x-589b5c1/frozen-sha256.txt"
printf '%s  %s\n' 9cf394473252ce4d27bd5a6fce8964da279175b37d157880e8599ced270c78e3 "$C" | sha256sum -c -
printf '%s  %s\n' b70a24a65d62a04e2f431a44292282e366978bd10384281b4341e1d20b164ca0 "$B/build/libgenerativeqc.so" | sha256sum -c -
LD_LIBRARY_PATH="$B/build:${PY%/bin/python}/lib/python3.11/site-packages/scipy_openblas32/lib:$CUDA/targets/x86_64-linux/lib" "$PY" -I -B -c '
import ctypes, sys
library = ctypes.CDLL(sys.argv[1])
library.generativeqc_get_source_identity.restype = ctypes.c_char_p
value = library.generativeqc_get_source_identity().decode()
assert value == sys.argv[2], value
print("NATIVE_IDENTITY_OK", value)
' "$B/build/libgenerativeqc.so" 1bf369e615b82c964bd94e0edb919e7fba01b80a8b50fd1ffb653906b10518c4
unset CACHE_ROOT RESIDUALS GQC_CONV STEP_SAMPLER NLC_GRID GENERATIVEQC_DF_TRACE GENERATIVEQC_DF_PROGRESS_TRACE GENERATIVEQC_DF_HOST_TRACE
export THREADS=1 CUDA_CACHE_PATH="$D/cuda" TMPDIR="$D" PYTHONDONTWRITEBYTECODE=1
cd "$B/source"
"$PY" -I -B -c 'import gzip,json,sys; print(*json.load(gzip.open(sys.argv[1],"rt")),sep="\n")' "$P/cases.json.gz" > "$D/$phase/streams"
failed=0
run_arm() {
    local mode=$1 engine=$2 stream=$3 cfg=$4 suffix=$5
    local stem="${stream/\//__}" rc=0
    local out="$D/$phase/$stem--$mode$suffix"
    "$PY" -I -B "$W/stream/arm_exec.py" "$cfg" "$engine" "$out-cache" "$P/worker.py" "$R" "$W" "$out" "$mode" "$stream" || rc=$?
    printf '%s\t%s\t%s\n' "$stream" "$mode$suffix" "$rc" >> "$P/$phase-commands.tsv"
    if [[ $rc != 0 ]]; then failed=1; fi
}
set -x
case "$phase" in
  scan)
    while IFS= read -r stream; do run_arm scan gqc "$stream" "$C" ""; done < "$D/$phase/streams"
    find "$D/$phase" -name results.jsonl -exec cat {} + | gzip > "$P/$phase.jsonl.gz"
    ;;
  *) exit 2;;
esac
exit "$failed"
