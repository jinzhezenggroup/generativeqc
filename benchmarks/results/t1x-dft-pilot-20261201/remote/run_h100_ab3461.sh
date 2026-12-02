#!/bin/sh
# H100 notebook: matched A/B for issue #3461 candidate 1 (split-grid WB97M-V proposal model).
# Arms come from $R/ab3461-arms.txt, one 'ARM:build-dir' per line, written by the coordinator:
# A = origin/master 7d324f748 (build-7d324f7), B = candidate 1 4bee18637 on A (build-4bee186),
# C = candidate 2 (small nonlocal SCF tile) on A, if present. Same image/toolchain/build_task.py.
# Four Transition1x tune streams (warm-up + 3 structures), one math thread, empty caches, VV10
# level 3, XC level 5 and 3, DF and Direct, E and E+F; per level the arm order is forward then
# reversed (A B C C B A). Then each candidate's CUDA tests.
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
C0=$R/g4p-latest-20261202/campaign-config.json
W=$R/work-v7/stream; IN=$R/inputs/t1x-v3-short; BS=$R/inputs/basis; G=$W/gates-tune.json
O=$R/runs/ab3461
STREAMS="C2H2N4/rxn0834 C4H6O2/rxn4050 C5H10O2/rxn5719 C6H12O/rxn5941"
ARMS=gqc:df:energy,gqc:direct:energy,gqc:df,gqc:direct
while [ ! -e "$R/ab3461-arms.txt" ]; do sleep 30; done
ARMSPEC=$(cat "$R/ab3461-arms.txt")
for X in $ARMSPEC; do
  while [ ! -e "$R/${X#*:}/finished" ]; do sleep 30; done
done
mkdir "$O" || exit 3
date -u +%FT%TZ > "$O/started"
cp "$R/ab3461-arms.txt" "$O/arms.txt"
for X in $ARMSPEC; do
  arm=${X%%:*} dir=${X#*:}
  test "$(cat "$R/$dir/build.exit")" = 0 || { echo "build $dir not successful" > "$O/error"; exit 4; }
  "$PY" -I - "$C0" "$R/$dir" "$O/config-$arm.json" <<'EOF' || exit 5
import hashlib, json, sys
from pathlib import Path
base, build, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
config = json.loads(base.read_text())
old = str(Path(config["source"]).parent)
text = json.dumps(config).replace(old, str(build))
config = json.loads(text)
source = json.loads((build / "source.json").read_text())
config["source_revision"] = source["revision"]
config["native_source_identity"] = source["native_source_identity"]
config["library_sha256"] = hashlib.sha256((build / "build/libgenerativeqc.so").read_bytes()).hexdigest()
assert "9d0b83c" not in json.dumps(config)
out.write_text(json.dumps(config, indent=1))
EOF
done
{ hostname; nvidia-smi --query-gpu=name,uuid,pci.bus_id --format=csv,noheader; nproc; sha256sum "$O"/config-*.json "$W/dft_stream.py" "$W/run_streams.py"; } > "$O/context.txt" 2>&1
unset CACHE_ROOT THREADS STEP_SAMPLER GQC_CONV RESIDUALS GQC_TILE_POINTS GENERATIVEQC_VV10_FROZEN_POTENTIAL_SEED GENERATIVEQC_VV10_NATIVE_SEED GENERATIVEQC_VV10_COLD_SEED_STAGE GENERATIVEQC_VV10_RMS_HANDOFF
step() {  # name level arm
  env WARMUP=1 NLC_GRID=3 "$PY" -I "$W/run_streams.py" "$O/config-$3.json" "$IN" "$BS" tune wb97mv "$2" "$G" "$O/$1" default "$ARMS" $STREAMS > "$O/$1.log" 2>&1
  echo $? > "$O/$1.exit"
}
ORDER=""; for X in $ARMSPEC; do ORDER="$ORDER ${X%%:*}"; done
REVERSE=""; for a in $ORDER; do REVERSE="$a $REVERSE"; done
for L in 5 3; do
  for a in $ORDER; do step l$L-${a}1 $L $a; done
  for a in $REVERSE; do step l$L-${a}2 $L $a; done
done
# Candidate CUDA tests on each candidate's own library and source tree.
T=tests/python/test_ks_grid_convergence_cuda.py::test_grid_preserves_standard_orbital_stopping_and_strict_opt_out
WATER=tests/python/test_wb97mv_default_convergence_cuda.py::test_default_and_explicit_strict_complete_physical_endpoints
printf '%s\n' 'import sys, pytest' 'sys.exit(pytest.main(sys.argv[1:]))' > "$O/run_pytest.py"
for X in $ARMSPEC; do
  arm=${X%%:*} dir=${X#*:}
  test "$arm" = A && continue
  if [ "$arm" = B ]; then
    set -- "$T[wb97mv-l5-nlc3-direct]" "$T[wb97mv-l5-nlc3-df]" "$T[wb97mv-l4-nlc3-direct]" "$T[wb97mv-l3-nlc4-direct]" "$WATER[0.0]" \
      tests/python/test_ks_grid_convergence_cuda.py tests/python/test_nonlocal_scf_work_receipt.py tests/python/test_nonlocal_grid_endpoints.py
  else
    set -- $(cat "$R/$dir/h100-tests.txt")
  fi
  (cd "$R/$dir/source" && env THREADS=1 GENERATIVEQC_DFT_CUDA_TEST=1 "$PY" -I "$W/arm_exec.py" "$O/config-$arm.json" gqc "$O/pytest-cache-$arm" "$O/run_pytest.py" \
    -q -p no:cacheprovider "$@") > "$O/pytest-$arm.log" 2>&1
  echo $? > "$O/pytest-$arm.exit"
done
date -u +%FT%TZ > "$O/finished"
