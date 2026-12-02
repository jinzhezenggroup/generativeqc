#!/bin/sh
# H100 notebook follow-up to run_h100_ab3461.sh (issue #3461): rerun each candidate's CUDA test list verbosely
# (-v -rA, so passing/skipped node ids and skip reasons are recorded) on the same builds and configs.
# The first run's host tile-policy probes errored because the notebook PATH has no c++/ccache; here they get
# the image's /usr/bin/g++-12 and the toolchain's sccache (a ccache-compatible launcher) with a private cache.
# The pilot builds package only the b3lyp_rks and wb97mv_rks stationary force AOT profiles, so PBE and M06-2X
# force nodes fail with "missing packaged stationary CUDA artifact"; that is a build-profile limit, recorded as is.
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
BIN=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin
PY=$BIN/python
W=$R/work-v7/stream; A=$R/runs/ab3461
O=$R/runs/ab3461-tests2
mkdir "$O" || exit 3
date -u +%FT%TZ > "$O/started"
unset CACHE_ROOT STEP_SAMPLER GQC_CONV RESIDUALS GQC_TILE_POINTS GENERATIVEQC_VV10_FROZEN_POTENTIAL_SEED GENERATIVEQC_VV10_NATIVE_SEED GENERATIVEQC_VV10_COLD_SEED_STAGE GENERATIVEQC_VV10_RMS_HANDOFF
T=tests/python/test_ks_grid_convergence_cuda.py::test_grid_preserves_standard_orbital_stopping_and_strict_opt_out
WATER=tests/python/test_wb97mv_default_convergence_cuda.py::test_default_and_explicit_strict_complete_physical_endpoints
run() {  # arm build-dir nodes...
  arm=$1 dir=$2
  shift 2
  (cd "$R/$dir/source" && env THREADS=1 GENERATIVEQC_DFT_CUDA_TEST=1 CXX=/usr/bin/g++-12 CCACHE="$BIN/sccache" \
    SCCACHE_DIR="$O/sccache-$arm" SCCACHE_SERVER_UDS="$O/sccache-$arm.sock" SCCACHE_IDLE_TIMEOUT=120 \
    "$PY" -I "$W/arm_exec.py" "$A/config-$arm.json" gqc "$O/pytest-cache-$arm" "$A/run_pytest.py" \
    -v -rA -p no:cacheprovider "$@") > "$O/pytest-$arm.log" 2>&1
  echo $? > "$O/pytest-$arm.exit"
}
run B build-4bee186 "$T[wb97mv-l5-nlc3-direct]" "$T[wb97mv-l5-nlc3-df]" "$T[wb97mv-l4-nlc3-direct]" "$T[wb97mv-l3-nlc4-direct]" "$WATER[0.0]" \
  tests/python/test_ks_grid_convergence_cuda.py tests/python/test_nonlocal_scf_work_receipt.py tests/python/test_nonlocal_grid_endpoints.py
run C build-5088c78 $(cat "$R/build-5088c78/h100-tests.txt")
date -u +%FT%TZ > "$O/finished"
