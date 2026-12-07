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
base=${project%/*}/h100-portability/20261027-fd06
python=$base/env/bin/python
launcher=$base/env/bin/sccache

mkdir "$saved"
mkdir "$work"
start=$(date -u +%FT%TZ)
finish() {
    status=$?
    trap - EXIT
    if [[ -d "$work/active/build-receipts" ]]; then
        for file in build.json cache-before.log cache-after.log aot-audit.json aot-audit.log; do
            path=$work/active/build-receipts/$file
            [[ ! -f "$path" ]] || cp "$path" "$saved/${file%.*}-$label.${file##*.}"
        done
    fi
    if [[ $status != 0 && -f "$work/active/build-receipts/build.log" ]]; then
        tail -n 65 "$work/active/build-receipts/build.log" > "$saved/build-error-tail-$label.log"
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$start" "$(date -u +%FT%TZ)" "$node" "$notebook" "build-$label" "$status" > "$saved/window-$label.tsv"
    printf '%s\n' "$status" > "$saved/exit-$label.txt"
    exit "$status"
}
trap finish EXIT
{
    printf 'Rehearsal on pre-merge tree R; non-deciding.\n%s\n%s\n%s\n' "$notebook" "$node" "$start"
    nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,pci.bus_id --format=csv,noheader
    findmnt -T "$work" -n -o TARGET,FSTYPE
    printf 'container_hostname='
    hostname
} > "$saved/placement-$label.txt"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$("$launcher" --version)" = 'sccache 0.16.0'
{
    "$launcher" --version
    "$python" --version
    /usr/bin/g++-12 --version
    /opt/generativeqc-reuse/cuda-12.9/bin/nvcc --version
    sha256sum /usr/bin/g++-12 /opt/generativeqc-reuse/cuda-12.9/bin/nvcc
} > "$saved/toolchain-$label.txt"
(cd "$bundle" && sha256sum --check "build-inputs-$label.sha256") > "$saved/bundle-check-$label.txt"
(
    cd "$archived"
    awk '$2 ~ /^base-source\// || $2 ~ /^(prior-master.patch|source-lock\/M.json|stage_master_remote.py|make_campaign_config_v2.py|arm_exec.py|verify_build.py)$/' SHA256SUMS | sha256sum --check
) >> "$saved/bundle-check-$label.txt"
source_label=${label/pre-merge-tree-R/pre-merge-tree-r}
lock=$bundle/source-lock/r-deployment-$source_label.json
patch=$bundle/patches/r-deployment-$source_label.patch
cp "$lock" "$saved/source-$label.json"
base_sha=$("$python" -I -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["revision"])' "$archived/base-source/master-source.json")
revision=$("$python" -I -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["revision"])' "$lock")
seed=$work/seed/build-${base_sha:0:7}
"$python" -I -B "$archived/stage_master_remote.py" "$archived/base-source" "$project/build-589b5c1" "$seed" > "$saved/stage-readback-$label.txt"
mkdir "$work/active" "$work/runtime-sccache"
if [[ -d /tmp/gqc-add14-20261207T020146Z/sccache ]] && ! pgrep -x sccache >/dev/null; then
    cache=/tmp/gqc-add14-20261207T020146Z/sccache
else
    cache=$work/build-sccache
    mkdir "$cache"
fi
printf '%s\n' "$cache" > "$saved/build-cache-path-$label.txt"
ln -s "$cache" "$work/active/sccache"
mv "$seed/source" "$work/active/"
cp "$seed/build_task.py" "$work/active/"
cp "$lock" "$work/active/source.json"
git -C "$work/active/source" apply --check "$archived/prior-master.patch"
git -C "$work/active/source" apply "$archived/prior-master.patch"
git -C "$work/active/source" apply --check "$patch"
git -C "$work/active/source" apply "$patch"
socket_dir=$(mktemp -d /tmp/gqc-r-build-cache.XXXXXX)
SCCACHE_SERVER_UDS=$socket_dir/s "$python" -I -B -u "$work/active/build_task.py" > "$saved/build-controller-$label.log" 2>&1

snapshot=$work/snapshot
mkdir "$snapshot"
cp -a --reflink=auto "$work/active/source" "$work/active/build" "$work/active/source.json" "$snapshot/"
"$python" -I -B - "$work" <<'PY'
import json
from pathlib import Path
import sys
work = Path(sys.argv[1])
active, snapshot = work / 'active', work / 'snapshot'
config = json.loads((active / 'campaign-config.json').read_text().replace(str(active), str(snapshot)))
config['environment']['SCCACHE_DIR'] = str(work / 'runtime-sccache')
(snapshot / 'campaign-config.json').write_text(json.dumps(config, indent=2) + '\n')
PY
config=$snapshot/campaign-config-g4p-latest.json
"$python" -I -B "$archived/make_campaign_config_v2.py" "$snapshot" "$project/g4p-latest-20261202/site" "$config"
"$python" -I -B "$archived/arm_exec.py" "$config" gqc "$work/identity-cache" "$archived/verify_build.py" "$config" "$revision" > "$saved/snapshot-native-readback-$label.json"
"$python" -I -B - "$work/active/build-receipts/build.json" "$saved/snapshot-native-readback-$label.json" "$snapshot/source.json" <<'PY'
import json
from pathlib import Path
import sys
receipt, observed, source = (json.loads(Path(path).read_text()) for path in sys.argv[1:])
assert receipt['status'] == 'BUILD_PASS_SCIENCE_NOT_RUN', receipt['status']
assert receipt['aot_audit'] == 'PASS', receipt['aot_audit']
assert source == receipt['source']
assert receipt['source']['revision'] == observed['revision']
assert receipt['library_sha256'] == observed['sha256']
assert source['native_source_identity'] == receipt['native_source_identity'] == observed['native_identity']
PY
cp "$config" "$saved/campaign-config-$label.json"
"$python" -I -B "$bundle/reference-environment-$label.py" "$config" > "$saved/reference-environment-$label.json"
