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
stage=${9:-resident-ao}
declaration=${10:-}
end=$(date -u -d 2026-12-07T00:30:00Z +%s)
declaration_deadline=$(date -u -d 2026-12-06T23:30:00Z +%s)
python=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python

mkdir "$work" "$saved"
case "$stage" in
    resident-ao|compact-vxc) deadline=$declaration_deadline; reserve=2100 ;;
    decision) deadline=$end; reserve=4500 ;;
    attribution) deadline=$end; reserve=2400 ;;
    *) exit 2 ;;
esac
if (( deadline - $(date -u +%s) < reserve )); then
    printf '%s insufficient runway for %s\n' "$(date -u +%FT%TZ)" "$stage" > "$saved/deferred"
    exit 3
fi
(cd "$bundle" && sha256sum -c SHA256SUMS)
(cd "$prior_drivers" && sha256sum -c SHA256SUMS)
cp -a "$prior_drivers/." "$work/"
cp "$bundle/resident-ao-campaign.py" "$bundle/packed-planner-campaign.py" "$bundle/archive-evidence.json" "$work/"
case "$stage" in
    resident-ao) driver=resident-ao-campaign.py ;;
    compact-vxc)
        driver=compact-vxc-campaign.py
        cp "$bundle/$driver" "$work/"
        ;;
    decision|attribution)
        driver=d10-decision.py
        cp "$bundle/$driver" "$bundle/compact-vxc-campaign.py" "$work/"
        (cd "$declaration" && sha256sum -c declaration.sha256)
        git_time=$(sed -n '2p' "$declaration/declared-git.txt")
        git_epoch=$(date -u -d "$git_time" +%s)
        test "$git_epoch" -le "$declaration_deadline"
        test "$git_epoch" -le "$(date -u +%s)"
        cp "$declaration/declared-arm.json" "$declaration/declared-git.txt" "$saved/"
        ;;
esac
cd "$work"
test "$(sha256sum dft_stream.py | cut -d ' ' -f 1)" = 8619baf35b4386dce74acd89f28ba0fb04f68c9667f2a679d6ba8539c7a2b2de
test "$(cat "$build/exit")" = 0
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
revision=$("$python" -I -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["source"]["revision"])' "$build/build.json")
export THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader > "$saved/placement.txt"
start=$(date -u +%FT%TZ)
printf '%s\n' "$start" > "$saved/start.utc"
finish() {
    local status=$? archive_status=0 stop
    stop=$(date -u +%FT%TZ)
    trap - EXIT
    local label=$stage
    if [[ "$stage" == resident-ao || "$stage" == compact-vxc ]]; then label=$stage-engagement; fi
    printf '%s\t%s\t%s\ts2r1-round2-add10-%s\t%s\n' "$start" "$stop" "$node" "$label" "$status" |
        tee -a "$project/wb97x-20261203/windows.txt" > "$saved/window"
    if [[ -d results ]]; then
        (
            cd results
            find . -type d -name '*.cache' -prune -o -type f \( \
                -name '*.json' -o -name '*.jsonl' -o -name '*.log' -o -name '*.memory-mib' \) \
                -print0 | tar --null -T - -czf "$saved/raw.tar.gz" || exit $?
            if [[ -f commands.jsonl ]]; then
                tar -tzf "$saved/raw.tar.gz" > "$saved/archive-members.txt" || exit $?
                grep -Fxq './commands.jsonl' "$saved/archive-members.txt" || exit $?
            fi
            sha256sum "$saved/raw.tar.gz" > "$saved/raw.sha256"
        ) || archive_status=$?
        if [[ -f results/qualification.json ]]; then gzip -c results/qualification.json > "$saved/qualification.json.gz"; fi
        for leaf in summary.json comparisons.json; do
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
"$python" -I -B - "$build/snapshot-native-readback.json" "$saved/native.json" <<'PY'
import json
import sys
from pathlib import Path

build, loaded = (json.loads(Path(name).read_text()) for name in sys.argv[1:])
assert loaded == build, (loaded, build)
PY
args=("$project" "$config" "$work/results" "$revision" "$work/archive-evidence.json")
if [[ -n "$declaration" ]]; then
    "$python" -I -B - "$saved/declared-arm.json" "$saved/native.json" "$config" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

declaration, native, config = map(Path, sys.argv[1:])
arm, built = (json.loads(path.read_text()) for path in (declaration, native))
assert arm["revision"] == built["revision"]
assert arm["build_sha256"] == built["sha256"]
assert arm["native_source_identity"] == built["native_identity"]
assert arm["cfg_sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
PY
    args+=("$saved/declared-arm.json" "$stage")
fi
"$python" -I -B "$driver" "${args[@]}" > "$saved/controller.log" 2>&1
