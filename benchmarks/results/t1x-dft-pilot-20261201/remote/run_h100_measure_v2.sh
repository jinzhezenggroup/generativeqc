#!/bin/sh
# Run the frozen Transition1x measurement protocol in a single-H100 Job.
set -u

if [ "$#" -ne 3 ]; then
  echo "usage: $0 TAG METHOD LEVEL" >&2
  exit 2
fi
TAG=$1
METHOD=$2
LEVEL=$3
case "$TAG" in
  ''|*[!0-9a-f]*) echo "invalid revision tag: $TAG" >&2; exit 2 ;;
esac
case "$METHOD" in
  b3lyp|wb97x|wb97mv) ;;
  *) echo "unknown method: $METHOD" >&2; exit 2 ;;
esac
case "$LEVEL" in
  3) EXTRAS=${EXTRAS:-1} ;;
  5) EXTRAS=${EXTRAS:-0} ;;
  *) echo "unknown XC grid level: $LEVEL" >&2; exit 2 ;;
esac
case "$EXTRAS" in
  0|1) ;;
  *) echo 'EXTRAS must be 0 or 1' >&2; exit 2 ;;
esac

R=${R:-/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201}
B=$R/build-$TAG
C=$B/campaign-config-g4p-latest.json
PY=${PY:-/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python}
W=${W:-$R/work-v8}
IN=$R/inputs/t1x-v3
INS=$R/inputs/t1x-v3-short
BS=$R/inputs/basis
GATES=$W/stream/gates-measure-$METHOD-l$LEVEL-$TAG.json
CAPS=$W/stream/caps-measure-$METHOD-l$LEVEL-$TAG.json
OUT=$R/runs/measure-$METHOD-l$LEVEL-$TAG
ALL=gqc:df,gpu4pyscf:df,gqc:direct,gpu4pyscf:direct

for input in "$GATES" "$CAPS" "$C"; do
  if [ ! -f "$input" ] || [ ! -r "$input" ]; then
    printf 'Missing or unreadable measurement input: %s\n' "$input" >&2
    exit 2
  fi
done
mkdir "$OUT" || exit 3
cd "$B/source" || exit 1

write_context() {
  printf 'utc=' && date -u +%FT%TZ || return 1
  printf 'hostname=' && hostname || return 1
  printf '%s\n' 'gpu (name,uuid,pci.bus_id,driver_version,power.limit):'
  nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version,power.limit --format=csv,noheader || return 1
  printf 'nproc=' && nproc || return 1
  if [ -r /sys/fs/cgroup/cpu.max ]; then
    printf 'cpu.max=' && cat /sys/fs/cgroup/cpu.max || return 1
  fi
  # Keep platform job identifiers under the GQC_QZ_ prefix in the context file.
  awk 'BEGIN {
    for (name in ENVIRON) {
      if (name == "CUDA_VISIBLE_DEVICES" ||
          name ~ /^GQC_QZ_(JOB_ID|JOB_NAME|INSTANCE_ID|INSTANCE_NAME|PROJECT|PROJECT_ID|PROJECT_NAME)$/)
        field = name
      else if (name ~ /^INSPIRE_JOB_(ID|NAME|INSTANCE_ID)$/)
        field = "GQC_QZ_" name
      else
        continue
      value = ENVIRON[name]
      gsub(/[[:cntrl:]]/, "?", value)
      print field "=" value
    }
  }' || return 1
  printf '%s\n' 'sha256:'
  find "$W" -type f ! -name '.env' ! -name '.env.*' ! -name '*.env' -exec sha256sum {} + || return 1
  sha256sum "$C" "$GATES" "$CAPS" "$B/build/libgenerativeqc.so"
}

write_context > "$OUT/job-context.txt" 2>&1 || exit 1
date -u +%FT%TZ > "$OUT/started" || exit 1
unset CACHE_ROOT THREADS RESIDUALS GQC_CONV STEP_SAMPLER
export NLC_GRID=3 WARMUP=1

run_step() (
  step=$1 inputs=$2 block=$3
  shift 3
  dir=$OUT/$step
  date -u +%FT%TZ > "$dir.started" || exit 1
  (
    if [ "$step" = startup-warm ]; then
      mkdir "$OUT/startup-cache" || exit 3
    fi
    env "$@" "$PY" -I "$W/stream/run_streams.py" "$C" "$inputs" "$BS" "$block" \
      "$METHOD" "$LEVEL" "$GATES" "$dir" default "$ALL"
  ) > "$dir.log" 2>&1
  code=$?
  printf '%s\n' "$code" > "$dir.exit" || exit 1
  date -u +%FT%TZ > "$dir.finished" || exit 1
  exit "$code"
)

failed=0
run_step measure "$IN" measure THREADS=1 || failed=1
if [ "$EXTRAS" = 1 ]; then
  run_step startup-empty "$INS" tune || failed=1
  run_step startup-warm "$INS" tune CACHE_ROOT="$OUT/startup-cache" || failed=1
  run_step threads-1 "$INS" tune || failed=1
  run_step threads-8 "$INS" tune THREADS=8 || failed=1
fi
date -u +%FT%TZ > "$OUT/finished" || exit 1
exit "$failed"
