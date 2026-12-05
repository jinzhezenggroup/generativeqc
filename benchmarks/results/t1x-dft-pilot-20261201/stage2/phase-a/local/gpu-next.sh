#!/bin/bash
set -euo pipefail
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
P=$R/stage2/phase-a
B=$R/build-589b5c1
W=$R/work-wb97x-589b5c1
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
CUDA=/opt/generativeqc-reuse/cuda-12.9
D=/tmp/wb97x-s2r1a
C=$B/campaign-config-g4p-latest.json
node=$1 phase=$2
mkdir -p "$D"
mkdir "$P/claim-$phase"
mkdir "$D/$phase"
start=$(date -u +%FT%TZ)
finish() {
    rc=$?
    trap - EXIT
    printf '%s\t%s\t%s\ts2r1-%s\t%s\n' "$start" "$(date -u +%FT%TZ)" "$node" "$phase" "$rc" | tee -a "$R/wb97x-20261203/windows.txt" > "$P/$phase.window"
    printf '%s\n' "$rc" > "$P/$phase.exit"
    exit "$rc"
}
trap finish EXIT
printf '%s\t%s\n' "$start" "$node" > "$P/$phase.started"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
command -v nsys || true
sha256sum -c "$R/analysis/retune-wb97x-589b5c1/frozen-sha256.txt"
printf '%s  %s\n' 9cf394473252ce4d27bd5a6fce8964da279175b37d157880e8599ced270c78e3 "$C" | sha256sum -c -
printf '%s  %s\n' b70a24a65d62a04e2f431a44292282e366978bd10384281b4341e1d20b164ca0 "$B/build/libgenerativeqc.so" | sha256sum -c -
LD_LIBRARY_PATH="$B/build:${PY%/bin/python}/lib/python3.11/site-packages/scipy_openblas32/lib:$CUDA/targets/x86_64-linux/lib" "$PY" -I -B -c '
import ctypes, sys
library = ctypes.CDLL(sys.argv[1])
library.generativeqc_get_source_identity.restype = ctypes.c_char_p
value = library.generativeqc_get_source_identity().decode()
assert value == sys.argv[2], value
print("NATIVE_IDENTITY_OK", value)
' "$B/build/libgenerativeqc.so" 1bf369e615b82c964bd94e0edb919e7fba01b80a8b50fd1ffb653906b10518c4
unset CACHE_ROOT RESIDUALS GQC_CONV STEP_SAMPLER NLC_GRID GENERATIVEQC_DF_TRACE GENERATIVEQC_DF_PROGRESS_TRACE GENERATIVEQC_DF_HOST_TRACE
export THREADS=1 CUDA_CACHE_PATH="$D/cuda" TMPDIR="$D" PYTHONDONTWRITEBYTECODE=1
cd "$B/source"
"$PY" -I -B -c 'import gzip,json,sys; print(*json.load(gzip.open(sys.argv[1],"rt")),sep="\n")' "$P/cases.json.gz" > "$D/$phase/streams"
failed=0
run_arm() {
    local mode=$1 engine=$2 stream=$3 cfg=$4 suffix=$5
    local stem="${stream/\//__}" rc=0
    local out="$D/$phase/$stem--$mode$suffix"
    "$PY" -I -B "$W/stream/arm_exec.py" "$cfg" "$engine" "$out-cache" "$P/worker.py" "$R" "$W" "$out" "$mode" "$stream" || rc=$?
    printf '%s\t%s\t%s\n' "$stream" "$mode$suffix" "$rc" >> "$P/$phase-commands.tsv"
    if [[ $rc != 0 ]]; then failed=1; fi
}
run_profile() {
    local mode=$1 engine=$2 stream=$3 cfg=$4 level=$5
    local stem="${stream/\//__}" rc=0
    local out="$D/$phase/$stem--$mode--l$level"
    "$PY" -I -B "$W/stream/arm_exec.py" "$cfg" "$engine" "$out-cache" "$P/profile_worker.py" "$R" "$W" "$out" "$mode" "$stream" "$level" || rc=$?
    printf '%s\t%s\t%s\t%s\n' "$stream" "$mode" "$level" "$rc" >> "$P/$phase-commands.tsv"
    if [[ $rc != 0 ]]; then failed=1; fi
}
build_tag=$("$PY" -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["revision"][:7])' "$P/master-source.json")
MB=$D/build-$build_tag
MC=$MB/campaign-config-g4p-latest.json
select_streams() {
    "$PY" -I -B -c '
import gzip,json,sys
d=json.load(gzip.open(sys.argv[1],"rt"))
labels=set(sys.argv[2:])
print(*(name for name, data in d.items() if any(labels.intersection(row["labels"]) for row in data["frames"])),sep="\n")
' "$P/cases.json.gz" "$@"
}
set -x
case "$phase" in
  scan)
    while IFS= read -r stream; do run_arm scan gqc "$stream" "$C" ""; done < "$D/$phase/streams"
    find "$D/$phase" -name results.jsonl -exec cat {} + | gzip > "$P/$phase.jsonl.gz"
    ;;
  endpoint)
    test "$(cat "$P/scan.exit")" = 0
    while IFS= read -r stream; do
        for level in 3 5; do
            for arm in gqc g4p; do
                engine=gqc
                if [[ "$arm" == g4p ]]; then engine=gpu4pyscf; fi
                run_profile "$arm-endpoint" "$engine" "$stream" "$C" "$level"
                run_profile "$arm-direct-endpoint" "$engine" "$stream" "$C" "$level"
                if [[ "$arm" == gqc ]]; then
                    run_profile "$arm-endpoint-minao" "$engine" "$stream" "$C" "$level"
                    run_profile "$arm-direct-endpoint-minao" "$engine" "$stream" "$C" "$level"
                else
                    run_profile "$arm-endpoint-huckel" "$engine" "$stream" "$C" "$level"
                    run_profile "$arm-direct-endpoint-huckel" "$engine" "$stream" "$C" "$level"
                fi
            done
        done
    done < <(select_streams endpoint-profile)
    ;;
  endpoint-recover2)
    "$PY" -I -B -c '
import gzip, json, sys
error="cannot access local variable "+chr(39)+"jk"+chr(39)+" where it is not associated with a value"
rows=[json.loads(line) for line in gzip.open(sys.argv[1],"rt")]
from collections import defaultdict
by_process=defaultdict(list)
for row in rows:
    by_process[(row["id"].split(":")[1],row["mode"],str(row["level"]))].append(row)
for line in open(sys.argv[2]):
    stream, mode, level, rc=line.split()
    if rc!="0":
        selected=by_process[(stream,mode,level)]
        if mode == "gqc-endpoint-minao" and not selected:
            continue
        assert selected and mode.startswith("g4p") and all(r.get("error")==error for r in selected), (stream,mode,level,rc,selected)
        print(stream,mode,level,"gpu4pyscf",sep="\t")
    elif mode=="gqc-direct-endpoint-minao" and any(r.get("fock_builds") is None for r in by_process[(stream,mode,level)] if r["role"]=="production"):
        print(stream,mode,level,"gqc",sep="\t")
' "$P/endpoint.jsonl.gz" "$P/endpoint-commands.tsv" > "$D/$phase/repair.tsv"
    while IFS=$'\t' read -r stream mode level engine; do
        run_profile "$mode" "$engine" "$stream" "$C" "$level"
    done < "$D/$phase/repair.tsv"
    ;;
  fallback)
    test "$(cat "$P/scan.exit")" = 0
    while IFS= read -r stream; do
        run_profile gqc-trace gqc "$stream" "$C" 3
        run_profile g4p-trace gpu4pyscf "$stream" "$C" 3
        run_profile direct gqc "$stream" "$C" 3
    done < <(select_streams dev-exact tune-exact build-control)
    while IFS= read -r stream; do run_profile mixed gpu4pyscf "$stream" "$C" 3; done < <(select_streams oracle tune-exact)
    ;;
  coarse)
    "$PY" -I -B -c '
import gzip,json,sys
d=json.load(gzip.open(sys.argv[1],"rt"))
print(*(name for name, data in d.items() if any("build-control" in r["labels"] and r["bin"] in (0,3,5) for r in data["frames"])),sep="\n")
' "$P/cases.json.gz" > "$D/$phase/coarse-streams.txt"
    while IFS= read -r stream; do
        for level in 3 5; do
            run_profile gqc-coarse-endpoint gqc "$stream" "$C" "$level"
            run_profile gqc-direct-coarse-endpoint gqc "$stream" "$C" "$level"
            run_profile g4p-coarse-endpoint gpu4pyscf "$stream" "$C" "$level"
            run_profile g4p-direct-coarse-endpoint gpu4pyscf "$stream" "$C" "$level"
        done
    done < "$D/$phase/coarse-streams.txt"
    test "$(cat "$P/build.exit")" = 0
    for stream in C3H6N2O/rxn2011 C4H10O2/rxn1024; do
        for rep in 1 2 3; do
            if [[ $rep == 2 ]]; then
                run_profile "df-latest-rerun-$rep" gqc "$stream" "$MC" 3
                run_profile "df-rerun-$rep" gqc "$stream" "$C" 3
            else
                run_profile "df-rerun-$rep" gqc "$stream" "$C" 3
                run_profile "df-latest-rerun-$rep" gqc "$stream" "$MC" 3
            fi
        done
    done
    ;;
  sad)
    while IFS= read -r stream; do
        for level in 3 5; do
            stem="${stream/\//__}"
            target="$D/$phase/$stem--sad--l$level"
            rc=0
            "$PY" -I -B "$W/stream/arm_exec.py" "$C" gqc "$target-cache" "$P/sad_worker.py" "$R" "$W" "$target" "$stream" "$level" || rc=$?
            printf '%s\t%s\t%s\n' "$stream" "$level" "$rc" >> "$P/$phase-commands.tsv"
            if [[ $rc != 0 ]]; then failed=1; fi
        done
    done < <(select_streams endpoint-profile)
    find "$D/$phase" -name sad-results.jsonl -exec cat {} + | gzip > "$P/$phase.jsonl.gz"
    ;;
  build)
    mkdir "$P/master-build-receipts"
    "$PY" -I -B "$P/stage_master_remote.py" "$P" "$B" "$MB"
    socket_dir=$(mktemp -d /tmp/s2r1-sccache.XXXXXXXX)
    export SCCACHE_SERVER_UDS=$socket_dir/s
    cache_keepalive() {
        while kill -0 "$1" 2>/dev/null; do
            sleep 180
            if [[ -S "$SCCACHE_SERVER_UDS" ]]; then
                "${PY%/python}/sccache" --show-stats
            fi
        done
    }
    "$PY" -I -B -u "$MB/build_task.py" > "$MB/build-task.log" 2>&1 &
    build_pid=$!
    cache_keepalive "$build_pid" > "$MB/cache-keepalive.log" 2>&1 &
    keepalive_pid=$!
    rc=0
    wait "$build_pid" || rc=$?
    kill "$keepalive_pid" 2>/dev/null || true
    rm -f "$socket_dir/s"
    rmdir "$socket_dir"
    printf '%s\n' "$rc" > "$P/master-build-receipts/build-task.exit"
    for file in build.json configure.log cache-before.log cache-after.log cache-server.log aot-audit.json aot-audit.log; do
       if [[ -f "$MB/build-receipts/$file" ]]; then cp "$MB/build-receipts/$file" "$P/master-build-receipts/"; fi
    done
    tail -100 "$MB/build-task.log" > "$P/master-build-receipts/build-task-tail.log"
    if [[ -f "$MB/build-receipts/build.log" ]]; then tail -100 "$MB/build-receipts/build.log" > "$P/master-build-receipts/build-log-tail.log"; fi
    test "$rc" = 0
    "$PY" -I -B "$W/remote/make_campaign_config_v2.py" "$MB" "$R/g4p-latest-20261202/site" "$MC"
    cp "$MC" "$P/master-build-receipts/campaign-config-g4p-latest.json"
    ;;
  master-pair)
    test "$(cat "$P/build.exit")" = 0
    select_streams oracle tune-exact build-control > "$D/$phase/recheck-streams"
    while IFS= read -r stream; do
        if grep -Fxq "$stream" "$D/$phase/recheck-streams"; then
            run_profile df gqc "$stream" "$C" 3
        fi
        run_profile df-latest gqc "$stream" "$MC" 3
        if grep -Fxq "$stream" "$D/$phase/recheck-streams"; then
            run_profile direct gqc "$stream" "$C" 3
        fi
        run_profile direct-latest gqc "$stream" "$MC" 3
    done < <(select_streams dev-exact tune-exact build-control)
    while IFS= read -r stream; do
        run_profile df gqc "$stream" "$C" 5
        run_profile df-latest gqc "$stream" "$MC" 5
        run_profile direct gqc "$stream" "$C" 5
        run_profile direct-latest gqc "$stream" "$MC" 5
    done < <(select_streams endpoint-profile)
    while IFS= read -r stream; do
        for level in 3 5; do
            run_profile df-latest-endpoint gqc "$stream" "$MC" "$level"
            run_profile direct-latest-endpoint gqc "$stream" "$MC" "$level"
        done
    done < <(select_streams endpoint-profile)
    while IFS= read -r stream; do
        GENERATIVEQC_DISABLE_DIRECT_RYS_VALUES=1 GENERATIVEQC_DISABLE_DIRECT_RYS_DERIVATIVES=1             run_profile df-latest-legacy gqc "$stream" "$MC" 3
        GENERATIVEQC_DISABLE_DIRECT_RYS_VALUES=1 GENERATIVEQC_DISABLE_DIRECT_RYS_DERIVATIVES=1             run_profile direct-latest-legacy gqc "$stream" "$MC" 3
    done < <(select_streams oracle tune-exact build-control)
    ;;
  *) exit 2;;
esac
if [[ "$phase" != scan && "$phase" != build && "$phase" != sad ]]; then
    find "$D/$phase" -name results.jsonl -exec cat {} + | gzip > "$P/$phase.jsonl.gz"
    "$PY" -I -B "$P/reduce_trace.py" "$D/$phase" "$P/$phase-native.jsonl.gz"
fi
exit "$failed"
