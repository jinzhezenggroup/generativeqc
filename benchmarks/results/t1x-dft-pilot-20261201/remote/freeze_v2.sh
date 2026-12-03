#!/bin/sh
# Freeze both XC levels from the tagged retune on the CPU notebook.
set -eu

if [ "$#" -ne 2 ]; then
  echo "usage: $0 TAG METHOD" >&2
  exit 2
fi
TAG=$1
METHOD=$2
case "$TAG" in
  ''|*[!0-9a-f]*) echo "invalid revision tag: $TAG" >&2; exit 2 ;;
esac
case "$METHOD" in
  b3lyp|wb97x|wb97mv) ;;
  *) echo "unknown method: $METHOD" >&2; exit 2 ;;
esac

R=${R:-/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201}
case "$METHOD" in
  wb97x) W=${W:-$R/work-wb97x-$TAG} ;;
  *) W=${W:-$R/work-v8} ;;
esac
PY=${PY:-$HOME/.local/bin/python3.11}
RUN=$R/runs/retune-$METHOD-$TAG
STREAM=$W/stream

# Compute both levels before publishing any final files. Serialize freezes
# for this tag/method, and preserve any already-reviewed outputs.
stage=$STREAM/.freeze-$METHOD-$TAG
mkdir "$stage" || exit 3
trap 'rm -f "$stage"/*.json; rmdir "$stage"' 0
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

for level in 3 5; do
  step=$RUN/tune-l$level
  suffix=measure-$METHOD-l$level-$TAG.json
  if [ ! -f "$step.exit" ] || [ "$(cat "$step.exit")" != 0 ] || [ ! -s "$step/runs.json" ]; then
    printf 'Missing or unsuccessful tune step: %s\n' "$step" >&2
    exit 2
  fi
  for kind in gates caps; do
    path=$STREAM/$kind-$suffix
    if [ -e "$path" ] || [ -L "$path" ]; then
      printf 'Frozen output already exists: %s\n' "$path" >&2
      exit 3
    fi
  done
  "$PY" -I -B -c '
import runpy
import sys
from pathlib import Path

pytools, script, *args = sys.argv[1:]
sys.path[:0] = [str(Path(script).parent), pytools]
sys.argv = [script, *args]
runpy.run_path(script, run_name="__main__")
' "$R/pytools" "$STREAM/freeze_thresholds.py" "$step" "$METHOD" "$level" \
    "$stage/gates-$suffix" "$stage/caps-$suffix"
done

# Publish the caps first. A measurement requires both files.
for file in "$stage"/caps-*.json "$stage"/gates-*.json; do
  ln "$file" "$STREAM/${file##*/}"
done
