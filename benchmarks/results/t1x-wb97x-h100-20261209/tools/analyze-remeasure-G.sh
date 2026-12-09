#!/bin/bash
# Re-measurement on G (addendum 23): the F analysis chain with the G build identity. Frozen analysis of one run (block and grid), off the platform.
# Usage: bash analyze-remeasure-G.sh NAME ATTEMPT_COPY OUT PYTHON MANIFEST LABELS INPUTS_SHA256
#   NAME           measure-l3 | measure-l5 | extension-l3 | extension-l5
#   ATTEMPT_COPY   local copy of attempts/NAME--BATCH (the step archives and receipts)
#   OUT            new output directory
#   PYTHON         the estimator interpreter (numpy)
#   MANIFEST       manifest-v3.json, SHA-256 de892a63... (checked)
#   LABELS         labels.json of the block's inputs (t1x-v3 for measure, t1x-v3-extension for extension)
#   INPUTS_SHA256  sha256sum listing of the block's inputs directory: ./geometries.json, ./labels.json,
#                  ./ids/<stream>.txt (checked against LABELS and against every summary)
# The chain is that of remote/run_measure_analysis_v2.sh, which analyzed 589b5c1: stream_analyze,
# engine_agreement with the frozen caps, memory_peaks, and for the measure block startup_analyze +
# dataset_hours and (L3) compare_runs. Added: the integrity check (which must pass before any estimate
# is written), the configuration-weighted estimate through preliminary_estimate (the same
# dataset_estimate, applied to either block), route counters, device memory and the label comparison.
# DESCRIPTIVE=1 continues after a failed integrity check; the outputs are then marked CHECK-FAILED and
# carry no goal decision.
set -uo pipefail
[ "$#" -eq 7 ] || { echo "usage: $0 NAME ATTEMPT_COPY OUT PYTHON MANIFEST LABELS INPUTS_SHA256" >&2; exit 2; }
NAME=$1 ATT=$2 OUT=$3 PY=$4 MANIFEST=$5 LABELS=$6 INPUTS_SHA=$7
BLOCK=${NAME%-l*}
LEVEL=${NAME##*-l}
case "$BLOCK:$LEVEL" in measure:3|measure:5|extension:3|extension:5) ;; *) echo "bad name $NAME" >&2; exit 2 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd -P)
STREAM=$(cd "$HERE/../../../stream" && pwd -P)
GATES=$STREAM/gates-measure-wb97x-l$LEVEL-589b5c1.json
CAPS=$STREAM/caps-measure-wb97x-l$LEVEL-589b5c1.json
MANIFEST_SHA=de892a63c93977dfbff1095d31bfa58e0f5c4715aafcf866bd2377d0d249dddf
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
[ "$(sha "$MANIFEST")" = "$MANIFEST_SHA" ] || { echo "manifest is not the registered manifest-v3.json" >&2; exit 2; }
[ "$(sha "$LABELS")" = "$(awk '$2 == "./labels.json" || $2 == "labels.json" {print $1}' "$INPUTS_SHA")" ] ||
  { echo "labels file differs from the inputs listing" >&2; exit 2; }

# Receipts: the build identity and the block step must have passed; auxiliary steps are needed only
# for their own analyzers.
[ "$(cat "$ATT/build-identity.exit" 2>/dev/null)" = 0 ] || { echo "build identity did not pass" >&2; exit 4; }
step_ok() { [ "$(cat "$ATT/$1.exit" 2>/dev/null)" = 0 ] && [ -f "$ATT/$1-records.tar.gz" ]; }
step_ok "$BLOCK" || { echo "block step $BLOCK did not exit 0 or has no archive" >&2; exit 4; }
AUX=()
if [ "$BLOCK" = measure ]; then
  AUX=(startup-empty startup-warm)
  [ "$LEVEL" = 3 ] && AUX+=(threads-1 threads-8)
fi

mkdir "$OUT" || exit 3
RUN=$OUT/run
mkdir "$RUN"
failed=0
tar -C "$RUN" -xzf "$ATT/$BLOCK-records.tar.gz" || exit 4
for step in ${AUX[@]+"${AUX[@]}"}; do
  if step_ok "$step"; then
    tar -C "$RUN" -xzf "$ATT/$step-records.tar.gz" || exit 4
  else
    echo "auxiliary step $step did not exit 0 or has no archive" >> "$OUT/receipts.log"
    failed=1
  fi
done
{
  shasum -a 256 "$MANIFEST" "$LABELS" "$INPUTS_SHA" "$GATES" "$CAPS" \
    "$STREAM"/{stream_analyze,engine_agreement,preliminary_estimate,memory_peaks,startup_analyze,dataset_hours,compare_runs,ks_execution_readback}.py \
    "$HERE/../notebook-prep/final-route-report.py" "$HERE/reduce-remeasure-G.py" "$0" "$ATT"/*.exit
  "$PY" -c 'import numpy, sys; print("python", sys.version.split()[0], "numpy", numpy.__version__)'
} > "$OUT/inputs.sha256" 2>&1

run_analysis() (
  script=$1
  shift
  "$PY" -I -B -c '
import runpy, sys
from pathlib import Path
script, *args = sys.argv[1:]
sys.path[:0] = [str(Path(script).parent)]
sys.argv = [script, *args]
runpy.run_path(script, run_name="__main__")
' "$STREAM/$script.py" "$@" > "$OUT/$script.log" 2>&1
)

if ! "$PY" -I -B "$HERE/reduce-remeasure-G.py" check "$RUN/$BLOCK" "$MANIFEST" "$BLOCK" "$LEVEL" "$GATES" "$INPUTS_SHA" \
    "/tmp/gqc-remeasure-G-$NAME" "$OUT/check.json" > "$OUT/check.log" 2>&1; then
  if [ "${DESCRIPTIVE:-0}" != 1 ]; then
    echo 5 > "$OUT/analysis.exit"
    echo "integrity check failed; see $OUT/check.json" >&2
    exit 5
  fi
  echo "integrity check failed; descriptive outputs only, no goal decision" > "$OUT/CHECK-FAILED"
  failed=1
fi
run_analysis stream_analyze "$RUN/$BLOCK" "$MANIFEST" "$BLOCK" "$OUT/stream_analyze.json" || failed=1
run_analysis preliminary_estimate "$OUT/stream_analyze.json" "$MANIFEST" "$BLOCK" "$OUT/estimate.json" || failed=1
run_analysis engine_agreement "$RUN/$BLOCK" "$OUT/engine_agreement.json" --caps "$CAPS" || failed=1
run_analysis memory_peaks "$RUN/$BLOCK" "$OUT/memory_peaks.json" || failed=1
if [ "$BLOCK" = measure ]; then
  if [ -d "$RUN/startup-empty" ] && [ -d "$RUN/startup-warm" ]; then
    run_analysis startup_analyze "$RUN/startup-empty" "$RUN/startup-warm" "$MANIFEST" tune "$OUT/startup_analyze.json" &&
      run_analysis dataset_hours "$OUT/stream_analyze.json" "$OUT/startup_analyze.json" "$MANIFEST" "$OUT/dataset_hours.json" || failed=1
  fi
  if [ "$LEVEL" = 3 ] && [ -d "$RUN/threads-1" ] && [ -d "$RUN/threads-8" ]; then
    run_analysis compare_runs "$RUN/threads-1" "$RUN/threads-8" "$OUT/compare_runs.json" || failed=1
  fi
fi
"$PY" -I -B "$HERE/reduce-remeasure-G.py" routes "$RUN/$BLOCK" "$NAME" "$OUT/routes.json" > "$OUT/routes.log" 2>&1 || failed=1
"$PY" -I -B "$HERE/reduce-remeasure-G.py" memory "$RUN/$BLOCK" "$OUT/device_memory.json" > "$OUT/memory.log" 2>&1 || failed=1
"$PY" -I -B "$HERE/reduce-remeasure-G.py" labels "$RUN/$BLOCK" "$LABELS" "$OUT/label_comparison.json.xz" > "$OUT/labels.log" 2>&1 || failed=1
echo "$failed" > "$OUT/analysis.exit"
exit "$failed"
