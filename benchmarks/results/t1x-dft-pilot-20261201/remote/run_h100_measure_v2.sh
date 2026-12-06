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
  5) EXTRAS=${EXTRAS:-startup} ;;
  *) echo "unknown XC grid level: $LEVEL" >&2; exit 2 ;;
esac
case "$EXTRAS" in
  0|startup|1) ;;
  *) echo 'EXTRAS must be 0, startup, or 1' >&2; exit 2 ;;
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
INS=$R/inputs/t1x-v3-short
BS=$R/inputs/basis
GATES=$W/stream/gates-measure-$METHOD-l$LEVEL-$TAG.json
CAPS=$W/stream/caps-measure-$METHOD-l$LEVEL-$TAG.json
OUT=$R/runs/measure-$METHOD-l$LEVEL-$TAG
ALL=gqc:df,gpu4pyscf:df,gqc:direct,gpu4pyscf:direct

for input in "$GATES" "$CAPS" "$C" "$B/build-receipts/build.json"; do
  if [ ! -f "$input" ] || [ ! -r "$input" ]; then
    printf 'Missing or unreadable measurement input: %s\n' "$input" >&2
    exit 2
  fi
done
# The launcher passes the frozen build identity. The library on disk, the
# campaign config and the build receipt must all match it before any timing.
for value in "${EXPECT_LIBRARY_SHA256:-}" "${EXPECT_NATIVE_SOURCE_IDENTITY:-}"; do
  case "$value" in
    ''|*[!0-9a-f]*) value= ;;
  esac
  if [ "${#value}" -ne 64 ]; then
    echo 'EXPECT_LIBRARY_SHA256 and EXPECT_NATIVE_SOURCE_IDENTITY must be 64-digit hex' >&2
    exit 2
  fi
done
mkdir "$OUT" || exit 3
if [ "$METHOD" = wb97x ]; then
  LAUNCH_CHECK=$W/remote/launch_streams_checked.py
  BASELINE=$OUT/container-baseline.json
  "$PY" -I -B "$LAUNCH_CHECK" baseline "$BASELINE" || exit 1
  "$PY" -I -B "$LAUNCH_CHECK" check "$C" "$BASELINE" "$ALL" \
    > "$OUT/launch-env-preflight.log" 2>&1 || exit 1
fi
cd "$B/source" || exit 1

verify_build() {
  library=$(sha256sum "$B/build/libgenerativeqc.so") || return 1
  library=${library%% *}
  recorded=$("$PY" -I -c 'import json, sys
c, r = (json.load(open(path)) for path in sys.argv[1:])
print(c["library_sha256"], c["native_source_identity"], r["library_sha256"], r["native_source_identity"])' \
    "$C" "$B/build-receipts/build.json") || return 1
  printf 'build_identity library_sha256=%s config/receipt=%s\n' "$library" "$recorded"
  [ "$recorded" = "$EXPECT_LIBRARY_SHA256 $EXPECT_NATIVE_SOURCE_IDENTITY $EXPECT_LIBRARY_SHA256 $EXPECT_NATIVE_SOURCE_IDENTITY" ] &&
    [ "$library" = "$EXPECT_LIBRARY_SHA256" ]
}

if ! verify_build > "$OUT/build-identity.txt" 2>&1; then
  echo 'build identity does not match the frozen build' >> "$OUT/build-identity.txt"
  echo 4 > "$OUT/build-identity.exit"
  exit 4
fi
echo 0 > "$OUT/build-identity.exit"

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
export WARMUP=1
if [ "$METHOD" = wb97mv ]; then export NLC_GRID=3; else unset NLC_GRID; fi

run_step() (
  step=$1 inputs=$2 block=$3
  shift 3
  dir=$OUT/$step
  date -u +%FT%TZ > "$dir.started" || exit 1
  (
    if [ "$step" = startup-warm ]; then
      mkdir "$OUT/startup-cache" || exit 3
    fi
    if [ "$METHOD" = wb97x ]; then
      env "$@" "$PY" -I -B "$LAUNCH_CHECK" run "$W/stream/run_streams.py" \
        "$BASELINE" "$dir.environment.jsonl" "$C" "$inputs" "$BS" "$block" \
        "$METHOD" "$LEVEL" "$GATES" "$dir" default "$ALL"
    else
      env "$@" "$PY" -I "$W/stream/run_streams.py" "$C" "$inputs" "$BS" "$block" \
        "$METHOD" "$LEVEL" "$GATES" "$dir" default "$ALL"
    fi
  ) > "$dir.log" 2>&1
  code=$?
  printf '%s\n' "$code" > "$dir.exit" || exit 1
  date -u +%FT%TZ > "$dir.finished" || exit 1
  exit "$code"
)

failed=0
run_step measure "$IN" measure THREADS=1 || failed=1
if [ "$EXTRAS" = startup ] || [ "$EXTRAS" = 1 ]; then
  run_step startup-empty "$INS" tune || failed=1
  run_step startup-warm "$INS" tune CACHE_ROOT="$OUT/startup-cache" || failed=1
fi
if [ "$EXTRAS" = 1 ]; then
  run_step threads-1 "$INS" tune || failed=1
  run_step threads-8 "$INS" tune THREADS=8 || failed=1
fi
date -u +%FT%TZ > "$OUT/finished" || exit 1
exit "$failed"
