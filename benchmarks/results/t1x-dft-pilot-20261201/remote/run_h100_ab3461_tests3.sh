#!/bin/sh
# H100 notebook (issue #3461): rerun candidate 2's host tile-policy probes. In tests2 the sccache launcher
# failed with "path must be shorter than SUN_LEN" (server socket under the long /inspire run path); the
# same probe compiled directly with g++-12. Here the socket lives in /tmp. Waits for diag 12 to finish.
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
BIN=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin
PY=$BIN/python
W=$R/work-v7/stream; A=$R/runs/ab3461
O=$R/runs/ab3461-tests3
while [ ! -e "$R/runs/diag12/finished" ]; do sleep 20; done
mkdir "$O" || exit 3
date -u +%FT%TZ > "$O/started"
"$BIN/sccache" --version > "$O/launcher.txt" 2>&1
(cd "$R/build-5088c78/source" && env THREADS=1 GENERATIVEQC_DFT_CUDA_TEST=1 CXX=/usr/bin/g++-12 CCACHE="$BIN/sccache" \
  SCCACHE_DIR="$O/sccache-C" SCCACHE_SERVER_UDS=/tmp/gqc-t1x-tests3.sock SCCACHE_IDLE_TIMEOUT=120 \
  "$PY" -I "$W/arm_exec.py" "$A/config-C.json" gqc "$O/pytest-cache-C" "$A/run_pytest.py" \
  -v -rA -p no:cacheprovider tests/python/test_ks_tile_policy.py) > "$O/pytest-C.log" 2>&1
echo $? > "$O/pytest-C.exit"
SCCACHE_SERVER_UDS=/tmp/gqc-t1x-tests3.sock "$BIN/sccache" --show-stats >> "$O/launcher.txt" 2>&1
date -u +%FT%TZ > "$O/finished"
