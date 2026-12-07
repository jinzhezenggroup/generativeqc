#!/bin/bash
# Rehearsal on pre-merge tree R; non-deciding.
set -euo pipefail
project=$1
bundle=$2
work=$3
saved=$4
node=$5
notebook=$6
label=rehearsal-on-pre-merge-tree-R-non-deciding
archived=$project/stage2/round2/add14-source-matched/bundle-v4
python=${project%/*}/h100-portability/20261027-fd06/env/bin/python

mkdir "$saved"
start=$(date -u +%FT%TZ)
finish() {
    local status=$?
    trap - EXIT
    if [[ -f "$work/qualification/commands.jsonl" ]]; then
        cp "$work/qualification/commands.jsonl" "$saved/qualification-commands-$label.jsonl"
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$start" "$(date -u +%FT%TZ)" "$node" "$notebook" "qualification-$label" "$status" > "$saved/window-$label.tsv"
    printf '%s\n' "$status" > "$saved/exit-$label.txt"
    exit "$status"
}
trap finish EXIT
{
    printf 'Rehearsal on pre-merge tree R; non-deciding.\n%s\n%s\n%s\n' "$notebook" "$node" "$start"
    nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader
} > "$saved/placement-$label.txt"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
(cd "$bundle" && sha256sum -c "qualification-inputs-$label.sha256") > "$saved/bundle-check-$label.txt"
(cd "$archived" && sha256sum -c SHA256SUMS) >> "$saved/bundle-check-$label.txt"
config=$work/snapshot/campaign-config-g4p-latest.json
rev=$("$python" -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_revision"])' "$config")
"$python" -I -B "$archived/arm_exec.py" "$config" gqc "$work/qualification-identity-cache" \
    "$archived/verify_build.py" "$config" "$rev" > "$saved/snapshot-native-readback-$label.json"
cmp "$saved/snapshot-native-readback-$label.json" "${saved%/*}/build/snapshot-native-readback-$label.json"
"$python" -I -B -u "$bundle/qualify-$label.py" "$project" "$archived" "$work/qualification" "$config" \
    "$bundle/acb-reference-$label.json.gz" "$saved" > "$saved/controller-$label.log" 2>&1
