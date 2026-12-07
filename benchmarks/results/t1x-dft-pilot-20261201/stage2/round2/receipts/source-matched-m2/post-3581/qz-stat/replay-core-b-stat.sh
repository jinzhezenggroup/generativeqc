#!/bin/bash
set -euo pipefail
root=$1
source_label=ci-C-69798d3c0
retry_label=ci-C-69798d3c0-core-b-stat
current=$root/logs/$source_label
retry=$root/logs/$retry_label
source=$root/$source_label-src
mkdir "$retry"
cp "$current/build.exit" "$current/package-exports.txt" "$retry/"
export GQC_QZ_STAT_SCRATCH
GQC_QZ_STAT_SCRATCH=$(cat "$root/stat-mount-path.txt")
python3 - "$root/run-ci-noble-final.sh" "$retry/run-ci-noble-highres-stat.sh" <<'PY'
from pathlib import Path
import sys
source, output = map(Path, sys.argv[1:])
code = source.read_text()
search = 'if [[ "$shard" == core-a || "$shard" == core-c ]]; then'
assert code.count(search) == 1
output.write_text(code.replace(search, 'if [[ "$shard" == core-a || "$shard" == core-b || "$shard" == core-c ]]; then'))
PY
date -u +%FT%TZ > "$retry/launch.utc"
nohup env -u BASH_ENV bash "$root/noble-mounted-shell.sh" "$root" "$retry/run-ci-noble-highres-stat.sh" \
  "$root" "$source" "$retry_label" core-b > "$retry/controller.txt" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$retry/controller.pid"
printf 'same-head core-b workflow replay with CI-equivalent stat scratch pid=%s\n' "$!"
