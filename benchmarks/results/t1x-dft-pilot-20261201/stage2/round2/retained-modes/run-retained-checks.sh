#!/bin/bash
# On the restricted existing H100 notebook, after both source snapshots pass.
set -euo pipefail
project=$1
run=$2
node=$3
stage=$4
bundle=$5
prior=$6
candidate=$7
master=$8
candidate_receipt=$9
master_receipt=${10}
saved=${11}
case "$stage" in
    engagement) reserve=2500 ;;
    dense) reserve=400 ;;
    worker) reserve=400 ;;
    direct) reserve=500 ;;
    negatives) reserve=600 ;;
    *) exit 2 ;;
esac

cutoff=$(date -u -d 2026-12-07T00:30:00Z +%s)
if (( cutoff - $(date -u +%s) < reserve )); then
    printf '%s insufficient runway for %s\n' "$(date -u +%FT%TZ)" "$stage" >&2
    exit 3
fi
python=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
(cd "$bundle" && sha256sum -c SHA256SUMS)
(cd "$prior" && sha256sum -c SHA256SUMS)
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(cat "$candidate_receipt/exit")" = 0
test "$(cat "$master_receipt/exit")" = 0
work=$run/add12-$stage
mkdir "$work" "$saved"
cp -a "$prior/." "$work/"
cp "$bundle/"*.py "$bundle/d10-qualification.json.gz" "$work/"
mkdir "$work/results-root"
cd "$work"
for name in ${!GENERATIVEQC_@}; do
    if [[ "$name" == GENERATIVEQC_DIAG_* || "$name" == GENERATIVEQC_DF_VALUE_STORAGE ]]; then
        printf 'ambient override %s\n' "$name" >&2
        exit 2
    fi
done
export THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
test "$(sha256sum dft_stream.py | cut -d ' ' -f 1)" = 8619baf35b4386dce74acd89f28ba0fb04f68c9667f2a679d6ba8539c7a2b2de
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader > "$saved/placement.txt"
start=$(date -u +%FT%TZ)
printf '%s\n' "$start" > "$saved/start.utc"

finish() {
    local status=$? arc=0 stop
    trap - EXIT
    stop=$(date -u +%FT%TZ)
    printf '%s\t%s\t%s\ts2r1-round2-add12-%s\t%s\n' "$start" "$stop" "$node" "$stage" "$status" |
        tee -a "$project/wb97x-20261203/windows.txt" > "$saved/window"
    (
        cd "$work/results-root"
        find . -type d \( -name '*.cache' -o -name '*-cache' -o -name 'pytest-cache-*' -o -name basis \) -prune -o \
            -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.log' -o -name '*.memory-mib' -o -name '*.csv' \) -print0 |
            tar --null -T - -czf "$saved/raw.tar.gz"
        sha256sum "$saved/raw.tar.gz" > "$saved/raw.sha256"
        for file in engagement.json dense-negative.json direct.json negatives.json; do
            [[ ! -f "results/$file" ]] || gzip -c "results/$file" > "$saved/$file.gz"
        done
        for file in worker/membership.json worker/l[35]-readback.jsonl worker/counts.json worker/worker-fields.json; do
            [[ ! -f "$file" ]] || cp "$file" "$saved/"
        done
    ) || arc=$?
    if (( status == 0 )); then status=$arc; fi
    printf '%s\n' "$status" > "$saved/exit"
    exit "$status"
}
trap finish EXIT

verify() {
    local name=$1 config=$2 receipt=$3 revision
    revision=$("$python" -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"]["revision"])' "$receipt/build.json")
    "$python" -I -B arm_exec.py "$config" gqc "$work/$name-identity.cache" \
        "$work/verify_build.py" "$config" "$revision" > "$saved/$name-native.json"
    "$python" -I -B - "$receipt/snapshot-native-readback.json" "$saved/$name-native.json" <<'PY'
import json
import sys
from pathlib import Path

pinned, observed = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
assert pinned == observed, (pinned, observed)
PY
    printf '%s\n' "$revision"
}
revision=$(verify candidate "$candidate" "$candidate_receipt")
master_rev=$(verify master "$master" "$master_receipt")
cd "$work"
case "$stage" in
    engagement)
        "$python" -I -B qualify-retained.py engagement "$project" "$candidate" \
            "$revision" "$work/results-root/results" --d10 "$work/d10-qualification.json.gz" \
            --master "$master" --master-revision "$master_rev"
        ;;
    dense)
        "$python" -I -B qualify-retained.py dense "$project" "$candidate" \
            "$revision" "$work/results-root/results"
        ;;
    direct)
        "$python" -I -B qualify-production.py direct "$project" "$candidate" \
            "$revision" "$work/results-root/results" --master "$master" --master-revision "$master_rev"
        ;;
    negatives)
        "$python" -I -B negative-campaign.py "$master" "$candidate" "$project" "$work/results-root/results"
        ;;
    worker)
        fixture=$work/results-root/worker
        "$python" -I -B prepare-worker-fixture.py "$project" "$work/dft_stream.py" "$fixture"
        for level in 3 5; do
            "$python" -I -B arm_exec.py "$candidate" gqc "$work/worker-l$level.cache" \
                "$work/trace-frozen-worker.py" --worker "$work/dft_stream.py" \
                --trace-out "$fixture/l$level-traces" --native-receipt "$saved/candidate-native.json" \
                --cohort tune-smoke -- \
                --engine gqc --method wb97x --jk df --grid-level "$level" \
                --geometries "$fixture/geometries.json" --stream C6H12O/rxn5941 --ids "$fixture/ids.txt" \
                --orbital-basis "$project/inputs/basis/bse-6-31g_st_-v1.json.xz" \
                --aux-basis "$project/inputs/basis/bse-def2-universal-jkfit-v1.json.xz" \
                --gates "$project/work-wb97x-589b5c1/stream/gates-tune.json" --out "$fixture/l$level-worker"
            "$python" -I -B "$work/final-route-readback.py" "$fixture/l$level-traces/index.json" \
                --out "$fixture/l$level-readback.jsonl"
        done
        "$python" -I -B "$work/final-route-report.py" "$fixture/l3-readback.jsonl" \
            "$fixture/l5-readback.jsonl" --out "$fixture/counts.json"
        "$python" -I -B "$work/check-worker-counters.py" "$fixture"
        ;;
esac
