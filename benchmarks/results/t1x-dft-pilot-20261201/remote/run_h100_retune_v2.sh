#!/bin/sh
# Re-tune the selected functional on one H100 with the fresh GPU4PySCF stack.
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "usage: $0 TAG METHOD [--l3-only|--l5-only]" >&2
  exit 2
fi
TAG=$1
METHOD=$2
MODE=${3:---all}
case "$TAG" in
  ''|*[!0-9a-f]*) echo "invalid revision tag: $TAG" >&2; exit 2 ;;
esac
case "$MODE" in
  --all|--l3-only|--l5-only) ;;
  *) echo "unknown retune mode: $MODE" >&2; exit 2 ;;
esac
case "$METHOD" in
  b3lyp|wb97x|wb97mv) ;;
  *) echo "unknown method: $METHOD" >&2; exit 2 ;;
esac

R=${R:-/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201}
B=$R/build-$TAG
C=$B/campaign-config-g4p-latest.json
PY=${PY:-/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python}
case "$METHOD" in
  wb97x) W=${W:-$R/work-wb97x-$TAG} ;;
  *) W=${W:-$R/work-v8} ;;
esac
IN=$R/inputs/t1x-v3
INP=$R/inputs/t1x-v3-protocol
BS=$R/inputs/basis
OUT=$R/runs/retune-$METHOD-$TAG
G=$W/stream/gates-tune.json
RS=$W/stream/run_streams.py
ALL=gqc:df,gpu4pyscf:df,gqc:direct,gpu4pyscf:direct
G4P_TIGHT=1e-12:1e-8   # run_h100_chain4.sh, resid-*-tight
GQC_TIGHT=1e-12:1e-10  # run_h100_chain5.sh, resid-*-gqc-tight

for input in "$C" "$G" "$RS"; do
  if [ ! -r "$input" ]; then
    printf 'Missing or unreadable retune input: %s\n' "$input" >&2
    exit 2
  fi
done
cd "$B/source" || exit 1
mkdir -p "$OUT" || exit 3
export THREADS=1 RESIDUALS=1
if [ "$METHOD" = wb97mv ]; then export NLC_GRID=3; else unset NLC_GRID; fi
unset CACHE_ROOT WARMUP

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

# Each level has its own exclusive claim so the notebook and Job can share OUT.
# The per-process sampler in dft_stream.py makes the step sampler unnecessary.
run_l3() {
  run_step tune-l3 "$IN" 3 default "" "$ALL" 0 || return "$?"
  # Single-arm tight roots can be used as references by residual_analyze.py.
  for jk in df direct; do
    run_step "protocol-gpu4pyscf-$jk-tight" "$INP" 3 "$G4P_TIGHT" "" "gpu4pyscf:$jk" 0 || return "$?"
    run_step "protocol-gqc-$jk-tight" "$INP" 3 default "$GQC_TIGHT" "gqc:$jk" 0 || return "$?"
  done
  run_step protocol-default "$INP" 3 default "" "$ALL" 0
}

run_level() (
  level=$1
  mkdir "$OUT/l$level.claim" || exit 3
  date -u +%FT%TZ > "$OUT/l$level.started" || exit 1
  failed=0
  if [ "$level" = 3 ]; then
    run_l3 || failed=$?
  else
    run_step tune-l5 "$IN" 5 default "" "$ALL" 0 || failed=$?
  fi
  date -u +%FT%TZ > "$OUT/l$level.finished" || exit 1
  printf '%s\n' "$failed" > "$OUT/l$level.exit" || exit 1
  exit "$failed"
)

case "$MODE" in
  --l3-only) run_level 3 ;;
  --l5-only) run_level 5 ;;
  --all)
    run_level 3 && run_level 5
    ;;
esac
