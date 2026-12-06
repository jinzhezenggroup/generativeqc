#!/bin/bash
set -euo pipefail
project=$1
staged=$2
receipts=$3
active=$4
builds=$5
local_work=$6
node=$7
cutoff=$8
legacy_pid=$9
python=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
cutoff_seconds=$(date -u -d "$cutoff" +%s)
started=$(date -u +%FT%TZ)
mkdir -p "$local_work"
cd "$staged"
sha256sum -c SHA256SUMS
cd "$local_work"
cp -a "$staged/scripts/." .
cp "$staged/build/incremental-late.sh" "$staged/drivers/campaign.sh" .
chmod u+x ./*.sh
mark() {
    printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$1" "$2" |
        tee -a "$receipts/addendum4-outcomes.tsv"
}
finish() {
    rc=$?
    trap - EXIT
    mark controller "$rc"
    exit "$rc"
}
trap finish EXIT
mark staged "$started"
reserve() {
    local seconds=$1 label=$2
    local remaining=$((cutoff_seconds - $(date -u +%s)))
    if (( remaining < seconds )); then
        mark "$label" "deferred: remaining ${remaining}s, budget ${seconds}s"
        return 1
    fi
}
while kill -0 "$legacy_pid" 2>/dev/null; do sleep 30; done
test "$(cat "$receipts/direct-combined.exit")" = 0
# Controller cutover requires no active GPU workload. The new build has its own
# immutable artifact root. Existing prototype snapshots remain read-only.
reserve 300 field || exit 0
gqc_artifact=$("$python" -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["export"])' \
    "$receipts/campaign-configs.json")
field_rc=0
bash ./field-check.sh "$project" "$receipts" "$gqc_artifact" "$staged/drivers" \
    "$local_work/field" "$node" "$python" > "$receipts/field.log" 2>&1 || field_rc=$?
mark field "$field_rc"
reserve 3300 build || exit 0
mkdir "$receipts/addendum4-build"
bash ./incremental-late.sh "$receipts/addendum4-build" "$project" export \
    "$active" "$builds" "$node" "$staged/build" > "$receipts/addendum4-build.log" 2>&1 &
builder=$!
wait "$builder"
mark build 0
read -r p1a p6 < <("$python" -I -B -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["p1a-census"]["revision"],d["p6-p5"]["revision"])' \
    "$staged/build/source-lock.json")
reserve 300 p1a-census || exit 0
bash ./p1a-kernel-check.sh "$project" "$receipts" "$builds/build-${p1a:0:7}/campaign-config-g4p-latest.json" \
    "$staged/drivers" "$local_work/p1a-census" "$node" "$python" "$p1a" > "$receipts/p1a-census.log" 2>&1
mark p1a-census 0
test -s "$local_work/p1a-census/receipt.json"
# Check that the original off-GPU backup finished before starting cold timings.
while pgrep -f '[r]sync.*wb97x-s2r1b-c1' >/dev/null; do
    reserve 4200 p6 || exit 0
    sleep 20
done
"$python" -I -B - "$receipts/campaign-configs.json" "$local_work/configs.json" \
    "$builds/build-${p6:0:7}/campaign-config-g4p-latest.json" <<'PY'
import json
from pathlib import Path
import sys
previous, target, p6 = sys.argv[1:]
mapping = json.loads(Path(previous).read_text())
mapping["p6-p5"] = p6
Path(target).write_text(json.dumps(mapping,indent=2)+"\n")
PY
mkdir -p "$local_work/p6-campaign"
# The timed arms still create a fresh process and independent empty caches.
ln -s /tmp/wb97x-s2r1b-c1/oracle-receipts "$local_work/p6-campaign/oracle-receipts"
for step in p6-l3 p6-l5 p6-plus-p5-l3 p6-plus-p5-l5; do
    reserve 4200 "$step" || exit 0
    bash ./campaign.sh "$project" "$receipts" "$staged/drivers" \
        "$local_work/p6-campaign/$step" "$node" "$local_work/configs.json" "$step" \
        > "$receipts/$step-wrapper.log" 2>&1
    mark "$step" 0
done
