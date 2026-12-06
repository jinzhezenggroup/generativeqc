#!/bin/bash
set -euo pipefail
project=$1
bundle=$2
prior_drivers=$3
work=$4
saved=$5
node=$6
config=$7
build=$8
stage=$9
declaration=${10:-}
end=$(date -u -d 2026-12-07T00:30:00Z +%s)
python=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
case "$stage" in
    engagement) allowance=5400 ;;
    decision|tile-increment|f5-increment) allowance=4500 ;;
    dense-f4) allowance=2700 ;;
    *) exit 2 ;;
esac

mkdir "$work" "$saved"
if (( end - $(date -u +%s) < allowance )); then
    printf '%s remaining runway below %s seconds for %s\n' "$(date -u +%FT%TZ)" "$allowance" "$stage" > "$saved/deferred"
    exit 3
fi
(cd "$prior_drivers" && sha256sum -c SHA256SUMS)
(cd "$bundle" && sha256sum -c campaign-drivers.sha256)
cp -a "$prior_drivers/." "$work/"
cp "$bundle/packed-planner-campaign.py" "$bundle/archive-evidence.json" "$work/"
cd "$work"
test "$(sha256sum dft_stream.py | cut -d ' ' -f 1)" = 8619baf35b4386dce74acd89f28ba0fb04f68c9667f2a679d6ba8539c7a2b2de
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(cat "$build/exit")" = 0
revision=$("$python" -I -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["source"]["revision"])' "$build/build.json")
export THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ "$stage" != engagement ]]; then
    (cd "$declaration" && sha256sum -c declaration.sha256)
    test "$(wc -l < "$declaration/declared-git.txt")" = 2
    commit_time=$(sed -n '2p' "$declaration/declared-git.txt")
    test "$(date -u -d "$commit_time" +%s)" -le "$(date -u +%s)"
    cp "$declaration/declared-arm.json" "$declaration/declared-git.txt" "$saved/"
fi
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader > "$saved/placement.txt"
start=$(date -u +%FT%TZ)
printf '%s\n' "$start" > "$saved/start.utc"
finish() {
    local status=$? archive_status=0 stop
    stop=$(date -u +%FT%TZ)
    trap - EXIT
    printf '%s\t%s\t%s\ts2r1-round2-add9-%s\t%s\n' "$start" "$stop" "$node" "$stage" "$status" |
        tee -a "$project/wb97x-20261203/windows.txt" > "$saved/window"
    if [[ -d results ]]; then
        (
            cd results
            find . -type d -name '*.cache' -prune -o -type f \( \
                -name '*.json' -o -name '*.jsonl' -o -name '*.log' -o -name '*.memory-mib' \) \
                -print0 | tar --null -T - -czf "$saved/raw.tar.gz"
            sha256sum "$saved/raw.tar.gz" > "$saved/raw.sha256"
            if [[ "$stage" == engagement ]]; then
                find . -maxdepth 1 -type f -name '*.json' -print0 |
                    tar --null -T - -czf "$saved/derived.tar.gz"
            fi
        ) || archive_status=$?
        for leaf in summary.json qualification.json comparisons.json direct-qualification.json f5-force-floor.json; do
            [[ ! -f "results/$leaf" ]] || cp "results/$leaf" "$saved/"
        done
    fi
    if (( status == 0 )); then status=$archive_status; fi
    printf '%s\n' "$status" > "$saved/exit"
    exit "$status"
}
trap finish EXIT
"$python" -I -B arm_exec.py "$config" gqc "$work/identity.cache" \
  "$work/verify_build.py" "$config" "$revision" > "$saved/native.json"
"$python" -I -B - "$build/build.json" "$saved/native.json" <<'PY'
import json
from pathlib import Path
import sys
build, loaded = (json.loads(Path(name).read_text()) for name in sys.argv[1:])
assert build["source"]["revision"] == loaded["revision"]
assert build["library_sha256"] == loaded["sha256"]
assert build["native_source_identity"] == loaded["native_identity"]
PY
"$python" -I -B packed-planner-campaign.py "$project" "$config" "$work/results" \
    "$revision" "$stage" "$work/archive-evidence.json" "${declaration}/declared-arm.json" \
    > "$saved/controller.log" 2>&1
