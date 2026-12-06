#!/bin/bash
set -euo pipefail
root=$1
timed=$2
stage=$3
out=$4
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
        echo "optional pair receipt did not become available before the cutoff" >&2
        exit 3
    fi
    sleep 35
done
test "$(cat "$timed/exit")" = 0
sha256sum -c "$timed/raw.sha256"
"$python" -I -B -c 'import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__")' \
    /tmp/gqc-s2r2-add8-stack "$root/read-optional.py" "$timed/raw.tar.gz" "$stage" "$out"
gzip -n -c "$timed/summary.json" > "$out/summary.json.gz"
