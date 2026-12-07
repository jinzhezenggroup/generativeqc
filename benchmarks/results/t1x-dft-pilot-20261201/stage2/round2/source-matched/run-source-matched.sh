#!/bin/bash
# Run inside the already-running H100 notebook after the coordinator restart.
set -euo pipefail

project=$1
bundle=$2
run=$3
receipts=$4
node=$5
cutoff=$6
action=$7
python=${project%/*}/h100-portability/20261027-fd06/env/bin/python
launcher=${python%/*}/sccache
end=$(date -u -d "$cutoff" +%s)
ledger=$project/wb97x-20261203/windows.txt
drivers=$run/drivers
active=$run/active
declaration=$drivers/declared-timing.json
export PYTHONDONTWRITEBYTECODE=1 THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for name in ${!GENERATIVEQC_@} ${!S2R2_@}; do
    case "$name" in
        GENERATIVEQC_DIAG_*|GENERATIVEQC_*TRACE*|GENERATIVEQC_DF_VALUE_STORAGE|S2R2_*)
            printf 'ambient diagnostic override: %s\n' "$name" >&2
            exit 2
            ;;
    esac
done

budget() {
    if (( end - $(date -u +%s) < $1 )); then
        printf '%s insufficient runway for %s\n' "$(date -u +%FT%TZ)" "$action" >&2
        exit 3
    fi
}

unoccupied() {
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
}

window() (
    local label=$1 saved=$2 start status
    shift 2
    unoccupied
    mkdir "$saved"
    nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader >"$saved/placement.txt"
    start=$(date -u +%FT%TZ)
    printf '%s\n' "$start" >"$saved/start.utc"
    finish() {
        status=$?
        trap - EXIT
        local stop
        stop=$(date -u +%FT%TZ)
        printf '%s\t%s\t%s\ts2r1-round2-add14-%s\t%s\n' "$start" "$stop" "$node" "$label" "$status" |
            tee -a "$ledger" >"$saved/window"
        printf '%s\n' "$status" >"$saved/exit"
        exit "$status"
    }
    trap finish EXIT
    "$@"
)

revision() {
    "$python" -I -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["revision"])' "$1"
}

build_arm() (
    local arm=$1 prior=$2 saved=$receipts/build-$1 lock revision_
    lock=$drivers/source-lock/$arm.json
    revision_=$(revision "$lock")
    archive_build() {
        local status=$?
        trap - EXIT
        for file in build.json cache-before.log cache-after.log aot-audit.json aot-audit.log; do
            [[ ! -f "$active/build-receipts/$file" ]] || cp "$active/build-receipts/$file" "$saved/$file"
        done
        [[ ! -f "$active/task.log" ]] || tail -n 90 "$active/task.log" >"$saved/task-tail.log"
        [[ ! -f "$active/build-receipts/build.log" ]] || tail -n 90 "$active/build-receipts/build.log" > "$saved/build-tail.log"
        exit "$status"
    }
    trap archive_build EXIT
    if [[ -n "$prior" ]]; then
        local history=$run/history/$prior
        mkdir "$history"
        for item in claim source.json build-receipts task.log campaign-config.json package-versions.json task-exit.json; do
            [[ ! -e "$active/$item" ]] || mv "$active/$item" "$history/"
        done
        if [[ "$prior" != M ]]; then
            git -C "$active/source" apply --reverse "$drivers/patches/$prior.patch"
        fi
        test "$(sha256sum "$drivers/patches/$arm.patch" | cut -d ' ' -f 1)" = \
            "$("$python" -I -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["overlay_sha256"])' "$lock")"
        git -C "$active/source" apply --check "$drivers/patches/$arm.patch"
        git -C "$active/source" apply "$drivers/patches/$arm.patch"
    fi
    cp "$lock" "$active/source.json"
    local socket_dir
    socket_dir=$(mktemp -d /tmp/gqc-add14-cc.XXXXXX)
    export SCCACHE_SERVER_UDS=$socket_dir/s
    "$python" -I -B -u "$active/build_task.py" >"$active/task.log" 2>&1
    cp "$lock" "$saved/source.json"

    local snapshot=$run/snapshots/$arm
    mkdir "$snapshot"
    if find "$active/source" "$active/build" -name '.env*' -print -quit | grep -q .; then
        printf 'unexpected dotenv filename in snapshot\n' >&2
        exit 2
    fi
    cp -a --reflink=auto "$active/source" "$active/build" "$active/source.json" "$snapshot/"
    "$python" -I -B - "$active" "$snapshot" "$run/runtime-sccache" <<'PY'
import json
from pathlib import Path
import sys

active, target, cache = sys.argv[1:]
source = Path(active) / "campaign-config.json"
data = json.loads(source.read_text().replace(active, target))
data["environment"]["SCCACHE_DIR"] = cache
(Path(target) / source.name).write_text(json.dumps(data, indent=2) + "\n")
PY
    local cfg=$snapshot/campaign-config-g4p-latest.json
    "$python" -I -B "$drivers/make_campaign_config_v2.py" "$snapshot" \
            "$project/g4p-latest-20261202/site" "$cfg"
    "$python" -I -B "$drivers/arm_exec.py" "$cfg" gqc "$snapshot/identity-cache" \
            "$drivers/verify_build.py" "$cfg" "$revision_" >"$saved/snapshot-native-readback.json"
    "$python" -I -B - "$active/build-receipts/build.json" "$saved/snapshot-native-readback.json" <<'PY'
import json
from pathlib import Path
import sys

receipt, observed = (json.loads(Path(path).read_text()) for path in sys.argv[1:])
assert receipt["status"] == "BUILD_PASS_SCIENCE_NOT_RUN"
assert receipt["source"]["revision"] == observed["revision"]
assert receipt["library_sha256"] == observed["sha256"]
assert receipt["native_source_identity"] == observed["native_identity"]
PY
    printf '%s\n' "$cfg" >"$saved/config"
)

verify_snapshots() {
    local phase=$1 arm rev config observed
    shift
    for arm in "$@"; do
        test "$(cat "$receipts/build-$arm/exit")" = 0
        config=$(cat "$receipts/build-$arm/config")
        rev=$(revision "$receipts/build-$arm/source.json")
        observed=$run/snapshots/$arm/identity-$phase.json
        "$python" -I -B "$drivers/arm_exec.py" "$config" gqc "$run/snapshots/$arm/identity-$phase-cache" \
            "$drivers/verify_build.py" "$config" "$rev" > "$observed"
        cmp "$observed" "$receipts/build-$arm/snapshot-native-readback.json"
    done
}

qualify() {
    local saved=$receipts/qualification
    verify_snapshots qualification AC ACB
    "$python" -I -B -u "$drivers/source-matched.py" qualification "$project" "$receipts" \
            "$run/qualification" "$declaration" >"$saved/controller.log" 2>&1
    cp "$run/qualification/qualification.json" "$saved/"
    gzip -n -c "$run/qualification/oracles.json" > "$saved/oracles.json.gz"
    for arm in AC ACB; do
        cp "$run/qualification/$arm/commands.jsonl" "$saved/$arm-commands.jsonl"
    done
}

worker() {
    local saved=$receipts/worker arm level cfg fixture=$run/worker
    verify_snapshots worker AC ACB
    "$python" -I -B "$drivers/prepare-worker-fixture.py" "$project" "$drivers/dft_stream.py" "$fixture"
    for arm in AC ACB; do
        cfg=$(cat "$receipts/build-$arm/config")
        for level in 3 5; do
            "$python" -I -B "$drivers/arm_exec.py" "$cfg" gqc "$fixture/$arm-l$level.cache" \
            "$drivers/dft_stream.py" --engine gqc --method wb97x --jk df --grid-level "$level" \
            --geometries "$fixture/geometries.json" --stream C6H12O/rxn5941 --ids "$fixture/ids.txt" \
            --orbital-basis "$project/inputs/basis/bse-6-31g_st_-v1.json.xz" \
            --aux-basis "$project/inputs/basis/bse-def2-universal-jkfit-v1.json.xz" \
            --gates "$project/work-wb97x-589b5c1/stream/gates-tune.json" --out "$fixture/$arm-l$level" \
            >"$saved/$arm-l$level.log" 2>&1
            cp "$fixture/$arm-l$level/records.jsonl" "$saved/$arm-l$level-records.jsonl"
            cp "$fixture/$arm-l$level/summary.json" "$saved/$arm-l$level-summary.json"
        done
    done
    "$python" -I -B "$drivers/source-matched.py" worker "$project" "$receipts" "$fixture" "$declaration"
    cp "$fixture/membership.json" "$fixture/worker-readback.json" "$saved/"
}

timing() {
    local saved=$receipts/timing commit pushed declared_sha
    test "$(cat "$receipts/qualification/exit")" = 0
    test "$(cat "$receipts/worker/exit")" = 0
    read -r commit pushed declared_sha < "$bundle/declaration-push.tsv"
    test "${#commit}" = 40
    test "$(sha256sum "$declaration" | cut -d ' ' -f 1)" = "$declared_sha"
    test "$(date -u -d "$pushed" +%s)" -lt "$(date -u +%s)"
    cp "$bundle/declaration-push.tsv" "$saved/"
    verify_snapshots timing M A AC ACB
    "$python" -I -B -u "$drivers/source-matched.py" timing "$project" "$receipts" \
            "$run/timing" "$declaration" "$run/qualification" >"$saved/controller.log" 2>&1
    gzip -n -c "$run/timing/paired-records.jsonl" >"$saved/paired-records.jsonl.gz"
    sha256sum "$saved/paired-records.jsonl.gz" >"$saved/paired-records.sha256"
    for arm in M A AC ACB; do
        cp "$run/timing/$arm/commands.jsonl" "$saved/$arm-commands.jsonl"
    done
}

build_and_qualify() {
    local previous=$1 arm
    shift
    for arm in "$@"; do
        budget 5400
        window "build-$arm" "$receipts/build-$arm" build_arm "$arm" "$previous"
        previous=$arm
    done
    budget 3600
    window qualify "$receipts/qualification" qualify
    budget 600
    window worker "$receipts/worker" worker
}

case "$action" in
    through-worker)
        budget 10800
        mkdir "$run" "$receipts"
        cp -a "$bundle" "$drivers"
        (cd "$drivers" && sha256sum -c SHA256SUMS)
        "$launcher" --version
        base=$(revision "$drivers/base-source/master-source.json")
        seed=$run/seed/build-${base:0:7}
        "$python" -I -B "$drivers/stage_master_remote.py" "$drivers/base-source" \
            "$project/build-589b5c1" "$seed"
        mkdir "$active" "$run/sccache" "$run/runtime-sccache" "$run/snapshots" "$run/history"
        mv "$seed/source" "$active/"
        cp "$seed/build_task.py" "$active/"
        ln -s "$run/sccache" "$active/sccache"
        git -C "$active/source" apply --check "$drivers/prior-master.patch"
        git -C "$active/source" apply "$drivers/prior-master.patch"
        build_and_qualify "" M A AC ACB
        ;;
    resume-after-M)
        budget 10800
        test "$(cat "$receipts/build-M/exit")" = 0
        test ! -e "$receipts/build-A"
        test "$(revision "$active/source.json")" = "$(revision "$bundle/source-lock/M.json")"
        (cd "$bundle" && sha256sum -c SHA256SUMS)
        mv "$drivers" "$run/drivers-initial"
        cp -a "$bundle" "$drivers"
        (cd "$drivers" && sha256sum -c SHA256SUMS)
        "$launcher" --version
        verify_snapshots resume-after-M M
        build_and_qualify M A AC ACB
        ;;
    timing)
        budget 5400
        (cd "$drivers" && sha256sum -c SHA256SUMS)
        window timing "$receipts/timing" timing
        ;;
    *) exit 2 ;;
esac
