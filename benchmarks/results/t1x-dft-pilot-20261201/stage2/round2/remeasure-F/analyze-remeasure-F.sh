#!/bin/bash
# Re-measurement on F: frozen analysis of one run (block and grid), off the platform.
# Usage: bash analyze-remeasure-F.sh NAME ATTEMPT_COPY OUT PYTHON MANIFEST LABELS
#   NAME          measure-l3 | measure-l5 | extension-l3 | extension-l5
#   ATTEMPT_COPY  local copy of attempts/NAME--BATCH (the step archives and receipts)
#   OUT           new output directory
#   PYTHON        the estimator interpreter (numpy)
#   MANIFEST      manifest-v3.json (sha256 de892a63...)
#   LABELS        labels.json of the block's inputs (t1x-v3 for measure, t1x-v3-extension for extension)
# The chain is that of remote/run_measure_analysis_v2.sh, which analyzed 589b5c1: stream_analyze,
# engine_agreement with the frozen caps, memory_peaks, and for the measure block startup_analyze +
# dataset_hours and (L3) compare_runs. Added: the integrity check, the configuration-weighted estimate
# through preliminary_estimate (the same dataset_estimate, applied to any block), route counters and the
# label comparison.
set -uo pipefail
[ "$#" -eq 6 ] || { echo "usage: $0 NAME ATTEMPT_COPY OUT PYTHON MANIFEST LABELS" >&2; exit 2; }
NAME=$1 ATT=$2 OUT=$3 PY=$4 MANIFEST=$5 LABELS=$6
BLOCK=${NAME%-l*}
LEVEL=${NAME##*-l}
case "$BLOCK:$LEVEL" in measure:3|measure:5|extension:3|extension:5) ;; *) echo "bad name $NAME" >&2; exit 2 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd -P)
STREAM=$(cd "$HERE/../../../stream" && pwd -P)
GATES=$STREAM/gates-measure-wb97x-l$LEVEL-589b5c1.json
CAPS=$STREAM/caps-measure-wb97x-l$LEVEL-589b5c1.json
mkdir "$OUT" || exit 3
RUN=$OUT/run
mkdir "$RUN"
for archive in "$ATT"/*-records.tar.gz; do tar -C "$RUN" -xzf "$archive" || exit 4; done
{
  shasum -a 256 "$MANIFEST" "$LABELS" "$GATES" "$CAPS" "$STREAM"/{stream_analyze,engine_agreement,preliminary_estimate,memory_peaks,startup_analyze,dataset_hours,compare_runs,ks_execution_readback}.py \
    "$HERE/reduce-remeasure-F.py" "$0"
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

failed=0
"$PY" -I -B "$HERE/reduce-remeasure-F.py" check "$RUN/$BLOCK" "$MANIFEST" "$BLOCK" "$GATES" "$OUT/check.json" || failed=1
run_analysis stream_analyze "$RUN/$BLOCK" "$MANIFEST" "$BLOCK" "$OUT/stream_analyze.json" || failed=1
run_analysis preliminary_estimate "$OUT/stream_analyze.json" "$MANIFEST" "$BLOCK" "$OUT/estimate.json" || failed=1
run_analysis engine_agreement "$RUN/$BLOCK" "$OUT/engine_agreement.json" --caps "$CAPS" || failed=1
run_analysis memory_peaks "$RUN/$BLOCK" "$OUT/memory_peaks.json" || failed=1
if [ "$BLOCK" = measure ]; then
  run_analysis startup_analyze "$RUN/startup-empty" "$RUN/startup-warm" "$MANIFEST" tune "$OUT/startup_analyze.json" &&
    run_analysis dataset_hours "$OUT/stream_analyze.json" "$OUT/startup_analyze.json" "$MANIFEST" "$OUT/dataset_hours.json" || failed=1
  if [ "$LEVEL" = 3 ]; then
    run_analysis compare_runs "$RUN/threads-1" "$RUN/threads-8" "$OUT/compare_runs.json" || failed=1
  fi
fi
"$PY" -I -B "$HERE/reduce-remeasure-F.py" routes "$RUN/$BLOCK" "$NAME" "$OUT/routes.json" > "$OUT/routes.log" 2>&1 || failed=1
"$PY" -I -B "$HERE/reduce-remeasure-F.py" labels "$RUN/$BLOCK" "$LABELS" "$OUT/label_comparison.json.xz" > "$OUT/labels.log" 2>&1 || failed=1
echo "$failed" > "$OUT/analysis.exit"
exit "$failed"
