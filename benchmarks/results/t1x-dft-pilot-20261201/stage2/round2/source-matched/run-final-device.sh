#!/bin/bash
# Untimed checkout qualification on the existing notebook snapshots.
set -euo pipefail

project=$1
snapshot=$2
builds=$3
bundle=$4
work=$5
receipts=$6
node=$7
cutoff=$8
mode=${9:-all}
python=${project%/*}/h100-portability/20261027-fd06/env/bin/python
ledger=$project/wb97x-20261203/windows.txt
driver=$work/drivers

case "$mode" in
    all) stages=(direct negatives worker) ;;
    direct|negatives|worker) stages=("$mode") ;;
    *) exit 2 ;;
esac
if (( $(date -u -d "$cutoff" +%s) - $(date -u +%s) < 1200 )); then
    printf 'insufficient notebook time for untimed endpoint qualification\n' >&2
    exit 3
fi
for name in ${!GENERATIVEQC_@} ${!S2R2_@}; do
    case "$name" in
        GENERATIVEQC_DIAG_*|GENERATIVEQC_*TRACE*|GENERATIVEQC_DF_VALUE_STORAGE|S2R2_*)
            printf 'ambient diagnostic override: %s\n' "$name" >&2
            exit 2 ;;
    esac
done
umask 077
export PYTHONDONTWRITEBYTECODE=1 THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir "$work" "$receipts" "$driver"
(cd "$snapshot/drivers" && sha256sum -c SHA256SUMS)
(cd "$bundle" && sha256sum -c SHA256SUMS)
cp "$snapshot/drivers/"*.py "$snapshot/drivers/"*.json "$driver/"
cp "$bundle/"*.py "$bundle/"*.json.gz "$driver/"
test "$(sha256sum "$driver/dft_stream.py" | cut -d ' ' -f 1)" = \
    75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2

verify() {
    local arm=$1 lock=$builds/build-$1 cfg revision
    test "$(cat "$lock/exit")" = 0
    cfg=$(cat "$lock/config")
    revision=$("$python" -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["revision"])' "$lock/source.json")
    "$python" -I -B "$driver/arm_exec.py" "$cfg" gqc "$work/identity-$arm-cache" \
        "$driver/verify_build.py" "$cfg" "$revision" > "$receipts/native-$arm.json"
    cmp "$receipts/native-$arm.json" "$lock/snapshot-native-readback.json"
}

archive() {
    local stage=$1 raw=$2 saved=$3
    case "$stage" in
        direct)
            for file in "$raw/direct.json" "$raw/ACB/direct.json" "$raw"/{M,ACB}/commands.jsonl; do
                [[ ! -r "$file" ]] || cp "$file" "$saved/$(basename "$(dirname "$file")")-$(basename "$file")"
            done
            for arm in M ACB; do
                for case_dir in "$raw/$arm"/L*-1941 "$raw/$arm"/L*-9; do
                    [[ ! -r "$case_dir/results.jsonl" ]] ||
                        cp "$case_dir/results.jsonl" "$saved/$arm-$(basename "$case_dir").json"
                done
            done
            ;;
        negatives)
            for file in negatives.json commands.jsonl; do
                [[ ! -r "$raw/$file" ]] || cp "$raw/$file" "$saved/"
            done
            ;;
        worker)
            for file in membership.json gate-diagnostics.json commands.jsonl; do
                [[ ! -r "$raw/$file" ]] || cp "$raw/$file" "$saved/"
            done
            for jk in direct df; do
                for grid in 3 5; do
                    for file in records.jsonl summary.json; do
                        [[ ! -r "$raw/$jk-l$grid/$file" ]] ||
                            cp "$raw/$jk-l$grid/$file" "$saved/$jk-l$grid-$file"
                    done
                done
            done
            ;;
    esac
}

run_stage() (
    set -e
    local stage=$1 raw=$work/$1 saved=$receipts/$1 start
    mkdir "$saved"
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader > "$saved/placement.txt"
    start=$(date -u +%FT%TZ)
    finish() {
        local status=$? stop arc=0
        trap - EXIT
        stop=$(date -u +%FT%TZ)
        printf '%s\t%s\t%s\ts2r1-round2-add15-%s\t%s\n' "$start" "$stop" "$node" "$stage" "$status" |
            tee -a "$ledger" > "$saved/window"
        archive "$stage" "$raw" "$saved" || arc=$?
        if (( status == 0 )); then status=$arc; fi
        printf '%s\n' "$status" > "$saved/exit"
        exit "$status"
    }
    trap finish EXIT
    "$python" -I -B -u "$driver/validate-final-device.py" "$stage" "$project" "$builds" "$raw" \
        > "$saved/controller.log" 2>&1
)

verify M
verify ACB
status=0
for stage in "${stages[@]}"; do
    # Disable the parent shell's early exit, but keep the stage's failure trap.
    set +e
    run_stage "$stage"
    code=$?
    set -e
    if (( code != 0 )); then status=$code; fi
done
printf '%s\n' "$status" > "$receipts/exit"
exit "$status"
