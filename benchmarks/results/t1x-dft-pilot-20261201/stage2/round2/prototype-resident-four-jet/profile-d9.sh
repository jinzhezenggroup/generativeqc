#!/bin/bash
set -euo pipefail
project=$1
prior=$2
work=$3
output=$4
node=$5
snapshot=$6
declaration=$7
nsys=$8
revision=fcf4366d5d6158c71deea0a0ca53bd6bb5bf8d05
python=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
config=$snapshot/campaign-config-g4p-latest.json
mkdir "$work" "$output"
cp -a "$prior/." "$work/drivers/"
cd "$work/drivers"
sha256sum -c SHA256SUMS
test "$(sha256sum dft_stream.py | cut -d ' ' -f 1)" = 8619baf35b4386dce74acd89f28ba0fb04f68c9667f2a679d6ba8539c7a2b2de
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(date -u +%s)" -lt "$(date -u -d 2026-12-07T00:10:00Z +%s)"
start=$(date -u +%FT%TZ)
printf '%s\n' "$start" > "$output/start.utc"
finish() {
    local status=$? archive_status=0 finish
    trap - EXIT
    finish=$(date -u +%FT%TZ)
    printf '%s\t%s\t%s\ts2r1-round2-add10-d9-profile\t%s\n' "$start" "$finish" "$node" "$status" |
        tee -a "$project/wb97x-20261203/windows.txt" > "$output/window"
    if [[ -d "$work/profiles" ]]; then
        (
            cd "$work/profiles"
            find . -type d -name '*.cache' -prune -o -type f -print0 |
              tar --null -T - -czf "$output/raw.tar.gz"
            sha256sum "$output/raw.tar.gz" > "$output/raw.sha256"
        ) || archive_status=$?
    fi
    if (( status == 0 )); then status=$archive_status; fi
    printf '%s\n' "$status" > "$output/exit"
    exit "$status"
}
trap finish EXIT
"$nsys" --version > "$output/nsys-version"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader > "$output/placement.txt"
export THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$python" -I -B ./arm_exec.py "$config" gqc "$work/identity.cache" \
    "$work/drivers/verify_build.py" "$config" "$revision" > "$output/native.json"
"$python" -I -B - "$declaration" "$output/native.json" "$config" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
declaration, native, config = map(Path,sys.argv[1:])
locked, observed = (json.loads(p.read_text()) for p in (declaration,native))
assert observed["revision"] == locked["revision"]
assert observed["sha256"] == locked["build_sha256"]
assert observed["native_identity"] == locked["native_source_identity"]
assert hashlib.sha256(config.read_bytes()).hexdigest() == locked["cfg_sha256"]
assert locked["flags"] == {
    "GENERATIVEQC_DIAG_DF_AUTOMATIC_PACKED":"1",
    "GENERATIVEQC_DIAG_DF_CAPACITY_SPECTRAL_TILE":"1",
    "GENERATIVEQC_DIAG_KS_DF_SCF_TILE_8192":"1",
    "GENERATIVEQC_DIAG_KS_DF_MATCH_FORCE_TILE":"1",
}
PY
export GENERATIVEQC_DIAG_DF_AUTOMATIC_PACKED=1 GENERATIVEQC_DIAG_DF_CAPACITY_SPECTRAL_TILE=1
export GENERATIVEQC_DIAG_KS_DF_SCF_TILE_8192=1 GENERATIVEQC_DIAG_KS_DF_MATCH_FORCE_TILE=1
export S2R2_COLLECT_AO_DIAGNOSTIC=1
unset GENERATIVEQC_DF_TRACE GENERATIVEQC_DF_PROGRESS_TRACE GENERATIVEQC_DF_HOST_TRACE
mkdir "$work/profiles"
for level in 3 5; do
    for id in t1x:C6H12O/rxn5941:9 t1x:C5H12O2/rxn6065:103; do
        stream=${id#t1x:}
        stream=${stream%:*}
        case_dir=$work/profiles/L$level-${id##*:}
        mkdir "$case_dir"
        command=( "$nsys" profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none
            --cuda-graph-trace=node --export=none --output "$case_dir/d9"
            "$python" -I -B "$work/drivers/arm_exec.py" "$config" gqc
            "$case_dir/cold.cache" "$work/drivers/profile_one.py" "$project"
            "$project/work-wb97x-589b5c1" "$case_dir/result" gqc "$stream" "$level" "$id" trace )
        printf '%q ' "${command[@]}" > "$case_dir/command.txt"
        printf '\n' >> "$case_dir/command.txt"
        "${command[@]}" > "$case_dir/nsys.log" 2>&1
        "$nsys" export --type=sqlite --output "$case_dir/d9.sqlite" "$case_dir/d9.nsys-rep" \
            > "$case_dir/export.log" 2>&1
    done
done
