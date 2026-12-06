#!/bin/bash
set -euo pipefail
project=$1
receipts=$2
build_input=$3
diagnostic_input=$4
node=$5
cutoff=$6
run=$7

mkdir "$run"
mkdir "$receipts/build" "$receipts/timing"
cd "$run"
cp "$build_input/rebuild-after-stop.sh" "$diagnostic_input/run-p6-levels.sh" .
read_revision() {
    awk -F '\t' -v key="$1" '$1 == key {print $3}' "$build_input/heads.tsv"
}
finish() {
    rc=$?
    trap - EXIT
    printf '%s\t%s\n' "$(date -u +%FT%TZ)" "$rc" > "$receipts/finish.tsv"
    exit "$rc"
}
trap finish EXIT

bash ./rebuild-after-stop.sh "$receipts/build" "$project" "$node" "$run/builds" "$build_input" \
    > "$receipts/build-controller.log" 2>&1
base=$(read_revision base)
candidate=$(read_revision p6-p5)
[[ "$base" == b76b717f6c8a1f59763543a8ad7dc62cc3605dcc ]]
[[ "$candidate" == 2d7eee194c467444fa7c426ff405ce3792b5363e ]]
bash ./run-p6-levels.sh "$project" "$diagnostic_input/drivers" "$receipts/timing" \
    "$run/builds/build-${base:0:7}/campaign-config-g4p-latest.json" \
    "$run/builds/build-${candidate:0:7}/campaign-config-g4p-latest.json" \
    "$run/timing" "$node" "$cutoff" p6-plus-p5-l5 \
    > "$receipts/timing-controller.log" 2>&1
[[ $(cat "$receipts/timing/p6-plus-p5-l5.exit") == 0 ]]
