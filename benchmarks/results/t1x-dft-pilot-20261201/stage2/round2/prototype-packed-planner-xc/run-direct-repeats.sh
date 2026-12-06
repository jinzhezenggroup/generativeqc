#!/bin/bash
set -euo pipefail
project=$1
bundle=$2
work=$3
prior=$4
node=$5
saved=$6
expected_revision=de081a8dd0d264ed9f81bd8c02c4eb464ae15355
python=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
mkdir "$work" "$saved"
(cd "$bundle" && sha256sum -c direct-drivers.sha256)
(cd "$prior" && sha256sum -c SHA256SUMS)
cp -a "$prior/." "$work"
cp "$bundle/direct-repeats.py" "$work/"
cd "$work"
test "$(sha256sum dft_stream.py | cut -d ' ' -f 1)" = 8619baf35b4386dce74acd89f28ba0fb04f68c9667f2a679d6ba8539c7a2b2de
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
[[ $(date -u +%s) -le $(date -u -d '2026-12-07T00:15:00Z' +%s) ]]
config=/tmp/gqc-s2r2-065232/snapshots/build-de081a8/campaign-config-g4p-latest.json
export THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
start=$(date -u +%FT%TZ)
finish() {
    status=$?
    trap - EXIT
    stop=$(date -u +%FT%TZ)
    printf '%s\t%s\t%s\ts2r1-round2-add9-direct-repeat-floor\t%s\n' \
        "$start" "$stop" "$node" "$status" | tee -a "$project/wb97x-20261203/windows.txt" > "$saved/window"
    if [[ -d results ]]; then
        (cd results && find . -type d -name '*.cache' -prune -o -type f \
            \( -name '*.json' -o -name '*.jsonl' -o -name '*.log' -o -name '*.memory-mib' \) \
            -print0 | tar --null -T - -czf "$saved/raw.tar.gz")
        sha256sum "$saved/raw.tar.gz" > "$saved/raw.sha256"
        [[ ! -f results/direct-repeat-floor.json ]] || cp results/direct-repeat-floor.json "$saved/"
    fi
    printf '%s\n' "$status" > "$saved/exit"
    exit "$status"
}
trap finish EXIT
"$python" -I -B arm_exec.py "$config" gqc "$work/identity.cache" \
    "$work/verify_build.py" "$config" "$expected_revision" > "$saved/native.json"
"$python" -I -B - "$saved/native.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as stream:
    observed = json.load(stream)
assert observed["sha256"] == "40d10a47a989e5254cf10745c207c1d0e21893fd35e5ecabcbc0925828aef340"
assert observed["native_identity"] == "3e40f0a474dfca33c3b232acf65c9a4fab3e4b57f94ec216d2f8c6d1e8c1ecb0"
PY
"$python" -I -B direct-repeats.py "$project" "$config" "$work/results" "$expected_revision" \
    > "$saved/controller.log" 2>&1
