#!/bin/bash
set -euo pipefail
root=$1
previous=$2
pilot=$3
timed=$4
out=$5
python=/root/miniconda3/bin/python3.13
mkdir "$out"
finish() {
    local status=$?
    trap - EXIT
    date -u +%FT%TZ > "$out/analysis.finished"
    printf '%s\n' "$status" > "$out/analysis.exit"
    exit "$status"
}
trap finish EXIT
end=$(date -u -d 2026-12-07T00:30:00Z +%s)
while [[ ! -s "$timed/exit" ]]; do
    if (( $(date -u +%s) >= end )); then
        echo "deciding pair receipt did not become available before the cutoff" >&2
        exit 3
    fi
    sleep 35
done
test "$(cat "$timed/exit")" = 0
sha256sum -c "$timed/raw.sha256"
test "$(date -u -d "$(sed -n '2p' "$timed/declared-git.txt")" +%s)" -lt \
     "$(date -u -d "$(cat "$timed/start.utc")" +%s)"
"$python" -I -B -c 'import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$previous" "$root/project-declared.py" "$pilot" "$timed/summary.json" \
    "$previous/envelope.json" "$timed/raw.tar.gz" "$out"
gzip -n -c "$timed/summary.json" > "$out/summary.json.gz"
"$python" -I -B - "$timed/summary.json" "$out/PAIRS.tsv" <<'PY'
import csv
import json
from pathlib import Path
import sys

source, output = map(Path, sys.argv[1:])
rows = json.loads(source.read_text())["declared"]
with output.open("w", newline="") as stream:
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(("level","id","role","bin","repeats","automatic_median_s","declared_median_s",
                     "paired_median_s","paired_spread_s"))
    for row in rows:
        writer.writerow((row["level"],row["id"],row["role"],row["bin"],len(row["pairs"]),
                         row["median_seconds"]["incumbent"],row["median_seconds"]["candidate"],
                         row["paired_median_s"],row["paired_spread_s"]))
PY
