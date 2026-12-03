#!/bin/sh
# MANIFEST defaults to the schema-3 manifest that made inputs/t1x-v3 (prep-out/manifest-v3.json).
set -u

if [ "$#" -ne 3 ]; then
  echo "usage: MANIFEST=/path/to/manifest-v3.json sh $0 TAG METHOD LEVEL" >&2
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
  3|5) ;;
  *) echo "unknown XC grid level: $LEVEL" >&2; exit 2 ;;
esac

R=${R:-/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201}
PY=${PY:-$HOME/.local/bin/python3.11}
case "$METHOD" in
  wb97x) W=${W:-$R/work-wb97x-$TAG} ;;
  *) W=${W:-$R/work-v8} ;;
esac
MANIFEST=${MANIFEST:-$R/prep-out/manifest-v3.json}
GATES=$W/stream/gates-measure-$METHOD-l$LEVEL-$TAG.json
CAPS=$W/stream/caps-measure-$METHOD-l$LEVEL-$TAG.json
RUN=$R/runs/measure-$METHOD-l$LEVEL-$TAG
OUT=$R/analysis/measure-$METHOD-l$LEVEL-$TAG

if [ -z "$MANIFEST" ]; then
  echo 'Set MANIFEST to the uncompressed schema-3 JSON used to generate the t1x-v3 inputs.' >&2
  exit 2
fi
for input in "$MANIFEST" "$GATES" "$CAPS"; do
  if [ ! -f "$input" ] || [ ! -r "$input" ]; then
    printf 'Missing or unreadable analysis input: %s\n' "$input" >&2
    exit 2
  fi
done
if [ ! -d "$RUN/measure" ]; then
  printf 'Missing measure run root: %s\n' "$RUN/measure" >&2
  exit 2
fi
mkdir -p "$R/analysis" || exit 3
mkdir "$OUT" || exit 3

run_analysis() (
  script=$1
  shift
  # Isolated mode omits the script directory. The analyzers share stream_analyze.
  "$PY" -I -B -c '
import json
import runpy
import sys
from pathlib import Path

pytools, gates_file, script, *args = sys.argv[1:]
sys.path[:0] = [str(Path(script).parent), pytools]
if Path(script).name == "stream_analyze.py":
    gates = json.loads(Path(gates_file).read_text())
    for summary in sorted(Path(args[0]).glob("*/summary.json")):
        if json.loads(summary.read_text())["gates"] != gates:
            raise SystemExit(f"{summary}: recorded gates differ from {gates_file}")
sys.argv = [script, *args]
runpy.run_path(script, run_name="__main__")
' "$R/pytools" "$GATES" "$W/stream/$script.py" "$@" > "$OUT/$script.log" 2>&1
)

failed=0
run_analysis stream_analyze "$RUN/measure" "$MANIFEST" measure "$OUT/stream_analyze.json" || failed=1
run_analysis engine_agreement "$RUN/measure" "$OUT/engine_agreement.json" --caps "$CAPS" || failed=1
run_analysis memory_peaks "$RUN/measure" "$OUT/memory_peaks.json" || failed=1
# Apply the same dataset-hours rule at either level when the startup pair exists.
if [ -d "$RUN/startup-empty" ] && [ -d "$RUN/startup-warm" ]; then
  run_analysis startup_analyze "$RUN/startup-empty" "$RUN/startup-warm" "$MANIFEST" tune \
    "$OUT/startup_analyze.json" &&
    run_analysis dataset_hours "$OUT/stream_analyze.json" "$OUT/startup_analyze.json" "$MANIFEST" \
      "$OUT/dataset_hours.json" || failed=1
elif [ -d "$RUN/startup-empty" ] || [ -d "$RUN/startup-warm" ]; then
  printf 'Incomplete startup pair under %s\n' "$RUN" >&2
  failed=1
fi
if [ -d "$RUN/threads-1" ] && [ -d "$RUN/threads-8" ]; then
  run_analysis compare_runs "$RUN/threads-1" "$RUN/threads-8" "$OUT/compare_runs.json" || failed=1
elif [ -d "$RUN/threads-1" ] || [ -d "$RUN/threads-8" ]; then
  printf 'Incomplete thread-count pair under %s\n' "$RUN" >&2
  failed=1
fi
exit "$failed"
