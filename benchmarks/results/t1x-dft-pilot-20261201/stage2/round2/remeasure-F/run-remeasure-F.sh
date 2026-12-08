#!/bin/bash
# Re-measurement on F: one single-H100 Job per block and grid (addendum 22). Run with bash 4.4+.
# Usage: bash run-remeasure-F.sh BLOCK LEVEL BATCH NAMES
#   BLOCK  measure | extension    (tune only for the notebook rehearsal, see REHEARSAL_* below)
#   LEVEL  3 | 5
#   BATCH  one label shared by the Jobs submitted together, e.g. 20261208a
#   NAMES  comma list of the Jobs in that batch, e.g. measure-l3,measure-l5,extension-l3,extension-l5
# The Job executes the entry-gate library 61fdb2c2 by adopting NB1's snapshot at the same absolute
# path, then times the block with the frozen measure protocol of 589b5c1 (four arms in rotated
# order, one fresh process per stream and arm, empty kernel caches, one math thread, an uncounted
# warm-up, the frozen gates) with the registered worker 75930d71 and launch-environment receipt.
# Records, receipts and caches stay on container-local disk while a step runs, as in the entry gate.
# Pre-timing checks write to an attempt directory. The run-once slot timed/NAME is claimed only
# after every check and the start barrier pass, immediately before the first timed step.
set -uo pipefail
if [ "$#" -ne 4 ]; then echo "usage: $0 BLOCK LEVEL BATCH NAMES" >&2; exit 2; fi
if (( BASH_VERSINFO[0] < 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] < 4) )); then
  echo "bash 4.4 or later is required" >&2; exit 2
fi
BLOCK=$1
LEVEL=$2
BATCH=$3
NAMES=$4
case "$BLOCK:$LEVEL" in
  measure:3|measure:5|extension:3|extension:5)
    if compgen -v REHEARSAL_ > /dev/null; then echo 'REHEARSAL_* is refused for measure and extension' >&2; exit 2; fi
    NAME=$BLOCK-l$LEVEL ;;
  tune:3|tune:5)
    # Rehearsal only: REHEARSAL_NAME, REHEARSAL_STREAMS and REHEARSAL_SHORT_STREAMS are all required.
    : "${REHEARSAL_NAME:?}" "${REHEARSAL_STREAMS:?}" "${REHEARSAL_SHORT_STREAMS:?}"
    case "$REHEARSAL_NAME" in rehearsal-*) ;; *) echo 'REHEARSAL_NAME must start with rehearsal-' >&2; exit 2 ;; esac
    NAME=$REHEARSAL_NAME ;;
  *) echo "usage: $0 measure|extension 3|5 BATCH NAMES" >&2; exit 2 ;;
esac
[[ "$BATCH" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "invalid batch label" >&2; exit 2; }
case ",$NAMES," in *",$NAME,"*) ;; *) echo "$NAME is not in the batch list $NAMES" >&2; exit 2 ;; esac

R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
K=$R/stage2/round2/remeasure-F
FROZEN=$K/frozen
FROZEN_SUMS_SHA=6757d351580db1df5238d9a24c8773a7b19d41ddb2704847424c593737ca2895
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
TAR=$R/stage2/round2/entry-gate-F/NB1/snapshot-entry-gate-on-F.tar
GW=/tmp/gqc-entry-gate-on-F-5f8269e5c
C=$GW/snapshot/campaign-config-g4p-latest.json
LIB_SHA=61fdb2c2936cf2ff7f23a28e120f142fd41f8effae27966f493dbe93ab32b6e4
CONFIG_SHA=c1bb808a20e4cb23b36350767a2161bab6f558c0c17170bc206d7020928a41a2
TAR_SHA=32a58230598e4ef35e64f8d44c00831384aa8f7b3eb76b331d68aa387b26521e
REVISION=5f8269e5c630855e07bde02e06caedecb14d4ffb
WORKER_SHA=75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2
ALL=gqc:df,gpu4pyscf:df,gqc:direct,gpu4pyscf:direct
GATES=$FROZEN/stream/gates-measure-wb97x-l$LEVEL-589b5c1.json
BS=$R/inputs/basis
case "$BLOCK" in
  measure|tune) IN=$R/inputs/t1x-v3 ;;
  extension) IN=$R/inputs/t1x-v3-extension ;;
esac
INS=$R/inputs/t1x-v3-short
ATT=$K/attempts/$NAME--$BATCH
BARRIER=$K/barrier/$BATCH
LOCAL=/tmp/gqc-remeasure-F-$NAME
LEDGER=$R/wb97x-20261203/windows.txt
BARRIER_LIMIT_S=5400

mkdir -p "$K/attempts" "$K/timed" || exit 3
mkdir "$ATT" || { echo "attempt directory exists: $ATT (use a new batch label)" >&2; exit 3; }
current=""
child=""
claimed=0
fail() {
  printf '%s\n' "$2" > "$ATT/$1.exit"
  echo "$1 failed ($2) at $(date -u +%FT%TZ)" >> "$ATT/steps.log"
  # Before the slot is claimed, tell the rest of the batch to stop waiting at the barrier.
  if [ "$claimed" = 0 ]; then mkdir -p "$BARRIER" && echo "$1" > "$BARRIER/$NAME.failed"; fi
  date -u +%FT%TZ > "$ATT/job.finished"
  echo "$2" > "$ATT/job.exit"
  exit "$2"
}
copy_step() {
  tar -C "$LOCAL" --exclude='*-cupy-cache' --exclude='*-runtime-cache' --exclude='*-jit-owners' \
      -czf "$ATT/$1-records.tar.gz" "$1" "$1.environment.jsonl" "$1.log" 2>> "$ATT/steps.log" \
    || echo "archive of $1 returned nonzero" >> "$ATT/steps.log"
}
on_term() {
  trap - TERM INT
  echo "signal during ${current:-pre-timing} at $(date -u +%FT%TZ)" >> "$ATT/steps.log"
  if [ -n "$child" ]; then kill -TERM "$child" 2>/dev/null; wait "$child" 2>/dev/null; fi
  if [ -n "$current" ]; then echo 143 > "$ATT/$current.exit"; date -u +%FT%TZ > "$ATT/$current.finished"; copy_step "$current"; fi
  date -u +%FT%TZ > "$ATT/job.finished"
  echo 143 > "$ATT/job.exit"
  exit 143
}
trap on_term TERM INT
date -u +%FT%TZ > "$ATT/job.started"

# 1. Context and frozen inputs.
{
  printf 'utc=%s\nhostname=%s\nblock=%s level=%s name=%s batch=%s names=%s\n' \
    "$(date -u +%FT%TZ)" "$(hostname)" "$BLOCK" "$LEVEL" "$NAME" "$BATCH" "$NAMES"
  printf 'bash=%s\n' "$BASH_VERSION"
  sha256sum "$0"
  nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version,power.limit --format=csv,noheader
  printf 'nproc=%s\n' "$(nproc)"
  if [ -r /sys/fs/cgroup/cpu.max ]; then printf 'cpu.max=%s\n' "$(cat /sys/fs/cgroup/cpu.max)"; fi
  df -k /tmp
  env | grep -E '^(INSPIRE_JOB_(ID|NAME|INSTANCE_ID)|CUDA_VISIBLE_DEVICES)=' | sed 's/[[:cntrl:]]/?/g' || true
} > "$ATT/job-context.txt" 2>&1
[ "$(sha256sum "$FROZEN/SHA256SUMS" | cut -d' ' -f1)" = "$FROZEN_SUMS_SHA" ] || fail frozen-check 4
(cd "$FROZEN" && sha256sum --check --strict SHA256SUMS) > "$ATT/frozen-check.txt" 2>&1 || fail frozen-check 4
[ "$(sha256sum "$FROZEN/stream/dft_stream.py" | cut -d' ' -f1)" = "$WORKER_SHA" ] || fail worker-check 4
"$PY" -I -B "$FROZEN/verify-block-inputs.py" "$FROZEN/manifest-v3.json" "$IN" "$BLOCK" \
  > "$ATT/inputs-check.json" 2>&1 || fail inputs-check 4
if [ "$BLOCK" != extension ]; then
  "$PY" -I -B "$FROZEN/verify-block-inputs.py" "$FROZEN/manifest-v3.json" "$INS" tune --short-of "$R/inputs/t1x-v3" \
    > "$ATT/short-inputs-check.json" 2>&1 || fail short-inputs-check 4
fi
free_kb=$(df -Pk /tmp | awk 'NR == 2 {print $4}')
[ "${free_kb:-0}" -ge 20971520 ] || fail tmp-space 5

# 2. Adopt the entry-gate snapshot at its absolute path and prove the library identity.
[ ! -e "$GW" ] || fail adopt 5
[ "$(sha256sum "$TAR" | cut -d' ' -f1)" = "$TAR_SHA" ] || fail adopt 5
mkdir "$GW" && tar -C "$GW" -xf "$TAR" && mkdir "$GW/runtime-sccache" || fail adopt 5
[ "$(ls -A "$GW" | tr '\n' ' ')" = "runtime-sccache snapshot " ] || fail adopt 5
[ "$(sha256sum "$GW/snapshot/build/libgenerativeqc.so.0.1.0" | cut -d' ' -f1)" = "$LIB_SHA" ] || fail build-identity 4
[ "$(sha256sum "$C" | cut -d' ' -f1)" = "$CONFIG_SHA" ] || fail build-identity 4
"$PY" -I -B "$FROZEN/build/arm_exec.py" "$C" gqc "$GW/adopt-identity-cache" "$FROZEN/build/verify_build.py" "$C" "$REVISION" \
  > "$ATT/snapshot-native-readback.json" 2> "$ATT/snapshot-native-readback.stderr" || fail build-identity 4
cmp "$ATT/snapshot-native-readback.json" "$FROZEN/snapshot-native-readback-entry-gate-on-F.json" || fail build-identity 4
echo 0 > "$ATT/build-identity.exit"
mkdir "$LOCAL" || fail local 5
"$PY" -I -B "$FROZEN/remote/launch_streams_checked.py" baseline "$LOCAL/container-baseline.json" || fail baseline 5
cp "$LOCAL/container-baseline.json" "$ATT/container-baseline.json" || fail baseline 5
"$PY" -I -B "$FROZEN/remote/launch_streams_checked.py" check "$C" "$LOCAL/container-baseline.json" "$ALL" \
  > "$ATT/launch-check.txt" 2>&1 || fail launch-check 5

# 3. Start barrier: every Job of the batch has finished its snapshot extraction before any Job times.
mkdir -p "$BARRIER"
date -u +%FT%TZ > "$BARRIER/$NAME.ready"
expected=$(tr ',' '\n' <<< "$NAMES" | grep -c .)
ready_count() { local n=0 x; for x in ${NAMES//,/ }; do [ -e "$BARRIER/$x.ready" ] && n=$((n + 1)); done; echo "$n"; }
peer_failed() { local x; for x in ${NAMES//,/ }; do [ -e "$BARRIER/$x.failed" ] && return 0; done; return 1; }
waited=0
while [ "$(ready_count)" -lt "$expected" ] && [ "$waited" -lt "$BARRIER_LIMIT_S" ] && ! peer_failed; do
  sleep 15
  waited=$((waited + 15))
done
ready=$(ready_count)
printf 'ready=%s expected=%s waited_s=%s utc=%s\n' "$ready" "$expected" "$waited" "$(date -u +%FT%TZ)" > "$ATT/barrier.txt"
if peer_failed; then rm -f "$BARRIER/$NAME.ready"; fail barrier-peer-failed 7; fi
if [ "$ready" -lt "$expected" ]; then rm -f "$BARRIER/$NAME.ready"; fail barrier 7; fi
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || fail gpu-busy 6

# 4. Claim the run-once slot, then time.
mkdir "$K/timed/$NAME" || fail already-timed 3
claimed=1
printf '%s\n' "$ATT" > "$K/timed/$NAME/attempt"
run_step() {
  local step=$1 inputs=$2 block=$3 start code
  shift 3
  current=$step
  start=$(date -u +%FT%TZ)
  echo "$start" > "$ATT/$step.started"
  env -u CACHE_ROOT -u THREADS -u RESIDUALS -u GQC_CONV -u STEP_SAMPLER -u NLC_GRID WARMUP=1 ${1+"$@"} \
    "$PY" -I -B "$FROZEN/remote/launch_streams_checked.py" run "$FROZEN/stream/run_streams.py" \
      "$LOCAL/container-baseline.json" "$LOCAL/$step.environment.jsonl" \
      "$C" "$inputs" "$BS" "$block" wb97x "$LEVEL" "$GATES" "$LOCAL/$step" default "$ALL" \
      ${STEP_STREAMS:-} > "$LOCAL/$step.log" 2>&1 &
  child=$!
  wait "$child"
  code=$?
  child=""
  printf '%s\n' "$code" > "$ATT/$step.exit"
  date -u +%FT%TZ > "$ATT/$step.finished"
  printf '%s\t%s\t%s\tremeasure-F-%s-%s\t%s\n' "$start" "$(date -u +%FT%TZ)" "$(hostname)" "$NAME" "$step" "$code" >> "$LEDGER"
  copy_step "$step"
  current=""
  return "$code"
}

failed=0
STEP_STREAMS=${REHEARSAL_STREAMS:-} run_step "$BLOCK" "$IN" "$BLOCK" THREADS=1 || failed=1
if [ "$BLOCK" != extension ]; then
  SHORT=${REHEARSAL_SHORT_STREAMS:-}
  STEP_STREAMS=$SHORT run_step startup-empty "$INS" tune || failed=1
  mkdir "$LOCAL/startup-cache"
  STEP_STREAMS=$SHORT run_step startup-warm "$INS" tune CACHE_ROOT="$LOCAL/startup-cache" || failed=1
  if [ "$LEVEL" = 3 ]; then
    STEP_STREAMS=$SHORT run_step threads-1 "$INS" tune || failed=1
    STEP_STREAMS=$SHORT run_step threads-8 "$INS" tune THREADS=8 || failed=1
  fi
fi
df -k /tmp >> "$ATT/job-context.txt" 2>&1
date -u +%FT%TZ > "$ATT/job.finished"
echo "$failed" > "$ATT/job.exit"
exit "$failed"
