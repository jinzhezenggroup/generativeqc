#!/bin/sh
# Re-tune the selected functional on one H100 with the fresh GPU4PySCF stack.
if [ "$#" -ne 1 ]; then
  echo "usage: $0 METHOD" >&2
  exit 2
fi
METHOD=$1
case "$METHOD" in
  b3lyp|wb97x|wb97mv) ;;
  *) echo "unknown method: $METHOD" >&2; exit 2 ;;
esac

R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
B=$R/build-9d0b83c
C=$R/g4p-latest-20261202/campaign-config.json
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
W=$R/work-v6
IN=$R/inputs/t1x-v3
INP=$R/inputs/t1x-v3-protocol
BS=$R/inputs/basis
OUT=$R/runs/retune-$METHOD-9d0b83c
G=$W/stream/gates-tune.json
RS=$W/stream/run_streams.py
ALL=gqc:df,gpu4pyscf:df,gqc:direct,gpu4pyscf:direct
G4P_TIGHT=1e-12:1e-8   # run_h100_chain4.sh, resid-*-tight
GQC_TIGHT=1e-12:1e-10  # run_h100_chain5.sh, resid-*-gqc-tight

mkdir "$OUT" || exit 3
cd "$B/source" || exit 1
date -u +%FT%TZ > "$OUT/started"
export THREADS=1 RESIDUALS=1 NLC_GRID=3
unset CACHE_ROOT WARMUP
failed=0

run_step() (
  step=$1 inputs=$2 level=$3 g4p_conv=$4 gqc_conv=$5 arms=$6 sample=$7
  dir=$OUT/$step
  date -u +%FT%TZ > "$dir.started"
  (
    if [ "$sample" = 1 ]; then
      mkdir "$dir" || exit 3
      : > "$dir/nvidia-smi.csv" || exit 3
      nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -lms 250 \
        > "$dir/nvidia-smi.csv" &
      sampler=$!
      trap 'kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null' 0
      trap 'exit 129' HUP
      trap 'exit 130' INT
      trap 'exit 143' TERM
    fi
    # With no explicit stream list, run_streams.py reads inputs/tune-streams.txt.
    STEP_SAMPLER=$sample GQC_CONV=$gqc_conv "$PY" -I "$RS" "$C" "$inputs" "$BS" tune \
      "$METHOD" "$level" "$G" "$dir" "$g4p_conv" "$arms"
  ) > "$dir.log" 2>&1
  code=$?
  echo "$code" > "$dir.exit"
  date -u +%FT%TZ > "$dir.finished"
  exit "$code"
)

# Level 3 first (tune block, tight references, default protocol pass), level 5 last.
# dft_stream.py runs its own nvidia-smi sampler per process, so no step sampler.
run_step tune-l3 "$IN" 3 default "" "$ALL" 0 || failed=1
# Single-arm tight roots can be used as references by residual_analyze.py.
for jk in df direct; do
  run_step "protocol-gpu4pyscf-$jk-tight" "$INP" 3 "$G4P_TIGHT" "" "gpu4pyscf:$jk" 0 || failed=1
  run_step "protocol-gqc-$jk-tight" "$INP" 3 default "$GQC_TIGHT" "gqc:$jk" 0 || failed=1
done
run_step protocol-default "$INP" 3 default "" "$ALL" 0 || failed=1
run_step tune-l5 "$IN" 5 default "" "$ALL" 0 || failed=1
date -u +%FT%TZ > "$OUT/finished"
exit "$failed"
