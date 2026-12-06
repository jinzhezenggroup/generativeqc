#!/bin/bash
set -euo pipefail
project=$1
drivers=$2
receipts=$3
base_config=$4
p6_config=$5
work=$6
node=$7
cutoff=$8
shift 8
python=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
end=$(date -u -d "$cutoff" +%s)
test "$#" -gt 0
mkdir "$work"
cd "$drivers"
sha256sum -c SHA256SUMS
cp campaign.sh verify_build.py arm_exec.py "$work/"
cd "$work"
mark() {
    printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$1" "$2" |
        tee -a "$receipts/addendum4-p6-outcomes.tsv"
}
finish() {
    rc=$?
    trap - EXIT
    mark controller "$rc"
    exit "$rc"
}
trap finish EXIT
for step; do
    case "$step" in p6-l[35]|p6-plus-p5-l[35]) ;; *) exit 2 ;; esac
    test ! -e "$receipts/$step.exit"
done
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --query-gpu=name,uuid --format=csv,noheader
THREADS=1 "$python" -I -B arm_exec.py "$base_config" gqc "$work/build-id-base" verify_build.py \
    "$base_config" b76b717f6c8a1f59763543a8ad7dc62cc3605dcc > "$receipts/p6-base-identity.json"
THREADS=1 "$python" -I -B arm_exec.py "$p6_config" gqc "$work/build-id-p6" verify_build.py \
    "$p6_config" 2d7eee194c467444fa7c426ff405ce3792b5363e > "$receipts/p6-candidate-identity.json"
"$python" -I -B - "$work/configs.json" "$base_config" "$p6_config" <<'PY'
import json
from pathlib import Path
import sys
path, base, trial = sys.argv[1:]
Path(path).write_text(json.dumps({"base": base, "p6-p5": trial}, indent=2) + "\n")
PY
# A fresh GPU worker/cold cache per timed call. The independent oracle may
# reuse a receipt only if the checked full config/geometry key matches.
if [[ -d /tmp/wb97x-s2r1b-c1/oracle-receipts ]]; then
    ln -s /tmp/wb97x-s2r1b-c1/oracle-receipts "$work/oracle-receipts"
fi
for step; do
    while pgrep -f '[r]sync.*wb97x-s2r1b-c1' >/dev/null; do
        if (( end - $(date -u +%s) < 4200 )); then
            mark "$step" "deferred: backup active at admission deadline"
            exit 0
        fi
        sleep 20
    done
    remaining=$((end - $(date -u +%s)))
    if (( remaining < 4200 )); then
        mark "$step" "deferred: remaining ${remaining}s, budget 4200s"
        exit 0
    fi
    rc=0
    bash ./campaign.sh "$project" "$receipts" "$drivers" "$work/$step" "$node" "$work/configs.json" "$step" \
        > "$receipts/$step-wrapper.log" 2>&1 || rc=$?
    mark "$step" "$rc"
    (( rc == 0 )) || exit "$rc"
done
