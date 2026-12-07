#!/usr/bin/env bash
# CPU-only branch validation. The checkout and compiler cache live on qz /tmp.
set -euo pipefail
work=$1
branch=$2
source=$3
phase=$4
files=$5
logs=$work/logs/$branch
mkdir -p "$logs"

toolchain=/tmp/gqc-s2r2-ci-processor
export PATH="$work/venv/bin:$work/ccache-root/usr/bin:$toolchain/bin:$PATH"
export LD_LIBRARY_PATH="$work/ccache-root/usr/lib/x86_64-linux-gnu:$toolchain/root/usr/lib/x86_64-linux-gnu"
export PRE_COMMIT_HOME="$work/pre-commit" CCACHE_DIR="$work/ccache"
export SCCACHE_DIR="$work/sccache"
export PYTHONPATH="$source/python:$source"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset GENERATIVEQC_DFT_CUDA_TEST GENERATIVEQC_DF_TRACE GENERATIVEQC_DF_PROGRESS_TRACE
if [[ "$phase" == tests ]]; then
    export PATH="$work/venv313/bin:$PATH"
fi
cd "$source"
if [[ -e /dev/nvidiactl ]]; then
    printf 'CPU validation requires the qz CPU container\n' >&2
    exit 2
fi

log="$logs/$phase.txt"
exec >"$log" 2>&1
finish() {
    local status=$?
    printf 'exit_code=%d\n' "$status"
    printf '%d\n' "$status" > "$logs/$phase.exit"
}
trap finish EXIT

run() {
    printf '$'
    printf ' %q' "$@"
    printf '\n'
    "$@"
}

run git rev-parse HEAD
run python --version
run hostname
if [[ "$phase" == hooks ]]; then
    run pre-commit --version
    mapfile -t changed < "$files"
    run pre-commit run --files "${changed[@]}"
elif [[ "$phase" == build ]]; then
    run sccache --version
    run sccache --show-stats
    run c++ --version
    run cmake --fresh -S "$source" -B "$work/build-$branch" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DGENERATIVEQC_ENABLE_CUDA=OFF \
        -DGENERATIVEQC_BUILD_TESTS=OFF -DGENERATIVEQC_BUILD_CLI=OFF \
        -DGENERATIVEQC_CPU_LINALG_PROVIDER=openblas \
        -DCMAKE_CXX_COMPILER="$toolchain/bin/c++" \
        -DCMAKE_AR:FILEPATH="$toolchain/root/usr/bin/x86_64-linux-gnu-ar" \
        -DCMAKE_RANLIB:FILEPATH="$toolchain/root/usr/bin/x86_64-linux-gnu-ranlib" \
        -DCMAKE_CXX_COMPILER_LAUNCHER="$work/venv/bin/sccache" \
        -DPython3_EXECUTABLE="$work/venv/bin/python"
    build_status=0
    run cmake --build "$work/build-$branch" --parallel 12 || build_status=$?
    run sccache --show-stats
    if (( build_status != 0 )); then exit "$build_status"; fi
    run sha256sum "$work/build-$branch/libgenerativeqc.so"
elif [[ "$phase" == tests ]]; then
    export GENERATIVEQC_LIBRARY="$work/build-$branch/libgenerativeqc.so"
    test -r "$GENERATIVEQC_LIBRARY"
    run ccache --version
    run pytest --version
    modules=(test_ks_tile_policy test_cuda_lowering_profile test_dft_potential_lowering
             test_range_separated_df test_rhf_compact_source_admission
             test_df_promotion_storage test_df_policy_evidence_storage
             test_df_retained_response_storage test_df_final_occupied_evidence_storage
             test_df_response_tile_budget test_cuda_ks_local_ao_capability
             test_lr_df_admission_failures)
    if [[ -f tests/python/test_compact_range_df_storage.py ]]; then
        modules+=(test_compact_range_df_storage)
    fi
    for i in "${!modules[@]}"; do
        modules[$i]="tests/python/${modules[$i]}.py"
    done
    run pytest -q -rs "${modules[@]}"
else
    printf 'Unknown phase %s\n' "$phase" >&2
    exit 2
fi
