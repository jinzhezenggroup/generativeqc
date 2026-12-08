#!/bin/bash
# Re-measurement on F: one single-H100 Job per block and grid (addendum 22).
# Usage: run-remeasure-F.sh BLOCK LEVEL
#   BLOCK: measure | extension   (tune only for the notebook rehearsal, with REHEARSAL_STREAMS)
#   LEVEL: 3 | 5
# The Job executes the entry-gate library 61fdb2c2 by adopting NB1's snapshot at the same absolute
# path. It times the block with the frozen measure protocol of 589b5c1: four arms, rotated order,
# one fresh process per stream and arm, empty kernel caches, one math thread, an uncounted warm-up,
# the registered worker 75930d71, and the frozen gates. The only changes from that protocol are the
# build, the worker and the launch-environment receipt that the goal registered. The receipt
# directory is created first and must not exist, so a block and grid can be timed only once.
set -uo pipefail
BLOCK=$1
LEVEL=$2
case "$BLOCK:$LEVEL" in
  measure:3|measure:5|extension:3|extension:5) ;;
  tune:3|tune:5) [ -n "${REHEARSAL_STREAMS:-}" ] || { echo 'tune is only for the rehearsal' >&2; exit 2; } ;;
  *) echo "usage: $0 measure|extension 3|5" >&2; exit 2 ;;
esac
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
K=$R/stage2/round2/remeasure-F
FROZEN=$K/frozen
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
ARCHIVED=$R/stage2/round2/add14-source-matched/bundle-v4
TAR=$R/stage2/round2/entry-gate-F/NB1/snapshot-entry-gate-on-F.tar
GW=/tmp/gqc-entry-gate-on-F-5f8269e5c
C=$GW/snapshot/campaign-config-g4p-latest.json
LIB_SHA=61fdb2c2936cf2ff7f23a28e120f142fd41f8effae27966f493dbe93ab32b6e4
CONFIG_SHA=c1bb808a20e4cb23b36350767a2161bab6f558c0c17170bc206d7020928a41a2
REVISION=5f8269e5c630855e07bde02e06caedecb14d4ffb
ALL=gqc:df,gpu4pyscf:df,gqc:direct,gpu4pyscf:direct
GATES=$FROZEN/stream/gates-measure-wb97x-l$LEVEL-589b5c1.json
BS=$R/inputs/basis
case "$BLOCK" in
  measure|tune) IN=$R/inputs/t1x-v3 ;;
  extension) IN=$R/inputs/t1x-v3-extension ;;
esac
INS=$R/inputs/t1x-v3-short
NAME=${REHEARSAL_NAME:-$BLOCK-l$LEVEL}
SAVE=$K/jobs/$NAME
LOCAL=/tmp/gqc-remeasure-F-$NAME
LEDGER=$R/wb97x-20261203/windows.txt

mkdir -p "$K/jobs" || exit 3
mkdir "$SAVE" || { echo "receipt directory exists: $SAVE (a block and grid is timed once)" >&2; exit 3; }
fail() { printf '%s\n' "$2" > "$SAVE/$1.exit"; echo "$1 failed ($2)" >> "$SAVE/steps.log"; exit "$2"; }
date -u +%FT%TZ > "$SAVE/job.started"

# 1. Context and frozen inputs.
{
  printf 'utc=%s\nhostname=%s\nblock=%s level=%s name=%s\n' "$(date -u +%FT%TZ)" "$(hostname)" "$BLOCK" "$LEVEL" "$NAME"
  nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version,power.limit --format=csv,noheader
  printf 'nproc=%s\n' "$(nproc)"
  [ -r /sys/fs/cgroup/cpu.max ] && printf 'cpu.max=%s\n' "$(cat /sys/fs/cgroup/cpu.max)"
  env | grep -E '^(INSPIRE_JOB_(ID|NAME|INSTANCE_ID)|CUDA_VISIBLE_DEVICES)=' | sed 's/[[:cntrl:]]/?/g'
} > "$SAVE/job-context.txt" 2>&1 || fail context 1
(cd "$FROZEN" && sha256sum --check SHA256SUMS) > "$SAVE/frozen-check.txt" 2>&1 || fail frozen-check 4
[ "$(sha256sum "$FROZEN/stream/dft_stream.py" | cut -d' ' -f1)" = 75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2 ] || fail worker-check 4
"$PY" -I -B "$FROZEN/verify-block-inputs.py" "$FROZEN/manifest-v3.json" "$IN" "$BLOCK" \
  > "$SAVE/inputs-check.json" 2>&1 || fail inputs-check 4
case "$BLOCK" in
  measure) "$PY" -I -B "$FROZEN/verify-block-inputs.py" "$FROZEN/manifest-v3.json" "$INS" tune \
             > "$SAVE/short-inputs-check.json" 2>&1 || fail short-inputs-check 4 ;;
esac

# 2. Adopt the entry-gate snapshot at its absolute path and prove the library identity.
[ ! -e "$GW" ] || fail adopt 5
[ "$(sha256sum "$TAR" | cut -d' ' -f1)" = "$(cat "$FROZEN/snapshot-entry-gate-on-F.tar.sha256")" ] || fail adopt 5
mkdir "$GW" "$GW/runtime-sccache" && tar -C "$GW" -xf "$TAR" || fail adopt 5
sha256sum "$GW/snapshot/build/libgenerativeqc.so.0.1.0" "$C" > "$SAVE/build-identity.txt" 2>&1 || fail build-identity 4
"$PY" -I -B "$ARCHIVED/arm_exec.py" "$C" gqc "$LOCAL-identity-cache" "$ARCHIVED/verify_build.py" "$C" "$REVISION" \
  > "$SAVE/snapshot-native-readback.json" 2> "$SAVE/snapshot-native-readback.stderr" || fail build-identity 4
[ "$(sha256sum "$GW/snapshot/build/libgenerativeqc.so.0.1.0" | cut -d' ' -f1)" = "$LIB_SHA" ] || fail build-identity 4
[ "$(sha256sum "$C" | cut -d' ' -f1)" = "$CONFIG_SHA" ] || fail build-identity 4
cmp "$SAVE/snapshot-native-readback.json" "$FROZEN/snapshot-native-readback-entry-gate-on-F.json" || fail build-identity 4
echo 0 > "$SAVE/build-identity.exit"

# 3. Start barrier: no Job times while another is still extracting the snapshot.
mkdir -p "$K/barrier"
date -u +%FT%TZ > "$K/barrier/$NAME.ready"
waited=0
expected=${BARRIER_JOBS:-4}
while [ "$(ls "$K/barrier" | grep -c '\.ready$')" -lt "$expected" ] && [ "$waited" -lt 2700 ]; do
  sleep 15; waited=$((waited + 15))
done
printf 'barrier ready=%s expected=%s waited_s=%s utc=%s\n' "$(ls "$K/barrier" | grep -c '\.ready$')" "$expected" "$waited" "$(date -u +%FT%TZ)" > "$SAVE/barrier.txt"
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || fail gpu-busy 6

# 4. Timed steps. Records stay on container-local disk until each step ends.
"$PY" -I -B "$FROZEN/remote/launch_streams_checked.py" baseline "$SAVE/container-baseline.json" || fail baseline 1
mkdir "$LOCAL" || fail local 1
copy_step() {
  tar -C "$LOCAL" --exclude='*-cupy-cache' --exclude='*-runtime-cache' --exclude='*-jit-owners' \
      --exclude='startup-cache' -czf "$SAVE/$1-records.tar.gz" "$1"
}
run_step() {
  step=$1 inputs=$2 block=$3
  shift 3
  date -u +%FT%TZ > "$SAVE/$step.started"
  start=$(date -u +%FT%TZ)
  env -u CACHE_ROOT -u THREADS -u RESIDUALS -u GQC_CONV -u STEP_SAMPLER -u NLC_GRID WARMUP=1 "$@" \
    "$PY" -I -B "$FROZEN/remote/launch_streams_checked.py" run "$FROZEN/stream/run_streams.py" \
      "$SAVE/container-baseline.json" "$SAVE/$step.environment.jsonl" \
      "$C" "$inputs" "$BS" "$block" wb97x "$LEVEL" "$GATES" "$LOCAL/$step" default "$ALL" \
      ${STEP_STREAMS:-} > "$SAVE/$step.log" 2>&1
  code=$?
  printf '%s\n' "$code" > "$SAVE/$step.exit"
  date -u +%FT%TZ > "$SAVE/$step.finished"
  printf '%s\t%s\t%s\tremeasure-F-%s-%s\t%s\n' "$start" "$(date -u +%FT%TZ)" "$(hostname)" "$NAME" "$step" "$code" >> "$LEDGER"
  copy_step "$step" || echo "copy of $step failed" >> "$SAVE/steps.log"
  return "$code"
}

failed=0
STEP_STREAMS=${REHEARSAL_STREAMS:-} run_step "$BLOCK" "$IN" "$BLOCK" THREADS=1 || failed=1
if [ "$BLOCK" = measure ] || [ -n "${REHEARSAL_STREAMS:-}" ]; then
  SHORT=${REHEARSAL_SHORT_STREAMS:-}
  STEP_STREAMS=$SHORT run_step startup-empty "$INS" tune || failed=1
  mkdir "$LOCAL/startup-cache"
  STEP_STREAMS=$SHORT run_step startup-warm "$INS" tune CACHE_ROOT="$LOCAL/startup-cache" || failed=1
  if [ "$LEVEL" = 3 ]; then
    STEP_STREAMS=$SHORT run_step threads-1 "$INS" tune || failed=1
    STEP_STREAMS=$SHORT run_step threads-8 "$INS" tune THREADS=8 || failed=1
  fi
fi
date -u +%FT%TZ > "$SAVE/job.finished"
echo "$failed" > "$SAVE/job.exit"
exit "$failed"
