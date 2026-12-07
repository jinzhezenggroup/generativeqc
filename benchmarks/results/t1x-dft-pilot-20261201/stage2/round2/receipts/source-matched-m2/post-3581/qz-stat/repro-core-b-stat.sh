#!/bin/bash
set -euo pipefail
root=$1
run=$root/logs/ci-C-69798d3c0/core-b
out=$root/logs/ci-C-69798d3c0/qz-runtime-stat
mkdir "$out"
cd "$run/checkout"
export PATH="$run/runner-temp/tool-bin:/usr/local/bin:/usr/bin:/bin:$root/bin"
export PYTHONPATH="$PWD/python:$PWD:$root" GENERATIVEQC_ENABLE_CUDA=OFF
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$run/runner-temp" CCACHE_DIR="$root/noble-ccache-core-b" CCACHE_MAXSIZE=256M
export GQC_QZ_STAT_SCRATCH
GQC_QZ_STAT_SCRATCH=$(cat "$root/stat-mount-path.txt")
spec=tests/python/test_native_runtime_cache.py::test_replay_runtime_artifact_verifies_without_probing_compiler_or_launcher
for mode in overlay high-resolution; do
  flag=()
  if [[ "$mode" == high-resolution ]]; then flag=(-p qz_ci_stat_scratch); fi
  for repetition in 1 2 3 4 5 6; do
    status=0
    .venv/bin/python -m pytest -q "$spec" "${flag[@]}" --basetemp "$out/$mode-$repetition" \
      > "$out/$mode-$repetition.txt" 2>&1 || status=$?
    printf '%s\t%s\t%s\n' "$mode" "$repetition" "$status"
  done
done
.venv/bin/python -I -B - "$out" "$GQC_QZ_STAT_SCRATCH" <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

for directory in map(Path, sys.argv[1:]):
    identical = 0
    with TemporaryDirectory(dir=directory) as fixture:
        probe = Path(fixture) / "coeff.hpp"
        for _ in range(400):
            probe.write_bytes(b"constexpr int coeff = 6;\n")
            before = probe.stat()
            probe.write_bytes(b"constexpr int coeff = 9;\n")
            after = probe.stat()
            a = before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns
            b = after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns
            identical += a == b
    print(f"{directory}: {identical}/400 equal stat tuples on unequal bytes")
PY
