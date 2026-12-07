#!/bin/bash
set -euo pipefail

project=$1
bundle=$2
work=$3
receipts=$4
node=$5
arm=$6
previous=${7:-}
archive=$project/stage2/round2/add14-source-matched/bundle-v4
base=${project%/*}/h100-portability/20261027-fd06
python=$base/env/bin/python
launcher=$base/env/bin/sccache
active=$work/active
saved=$receipts/build-$arm
reference=$project/g4p-latest-20261202/site
notebook=gqc-dft-t1x-wb97x-1207c
read_revision() {
  "$python" -I -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["revision"])' "$1"
}

for name in ${!GENERATIVEQC_@} ${!S2R2_@}; do
    case "$name" in GENERATIVEQC_DIAG_*|GENERATIVEQC_*TRACE*|GENERATIVEQC_DF_VALUE_STORAGE|S2R2_*)
        printf 'ambient diagnostic override: %s\n' "$name" >&2; exit 2;;
    esac
done
mkdir -p "$receipts"
mkdir "$saved"
start=$(date -u +%FT%TZ)
finish() {
  status=$?
  trap - EXIT
  for file in build.json cache-before.log cache-after.log aot-audit.json aot-audit.log; do
    [[ ! -f "$active/build-receipts/$file" ]] || cp "$active/build-receipts/$file" "$saved/$file"
  done
  if [[ $status != 0 && -f "$active/build-receipts/build.log" ]]; then
    tail -90 "$active/build-receipts/build.log" > "$saved/build-error-tail.log"
  fi
  printf '%s\t%s\t%s\ts2r1-round2-add18-build-%s\t%s\n' "$start" "$(date -u +%FT%TZ)" "$node" "$arm" "$status" |
    tee -a "$project/wb97x-20261203/windows.txt" > "$saved/window"
  printf '%s\n' "$status" > "$saved/exit"
  exit "$status"
}
trap finish EXIT
printf '%s\n' "$start" > "$saved/start.utc"
{
  printf '%s\n%s\n' "$notebook" "$node"
  hostname
  nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,pci.bus_id --format=csv,noheader
} > "$saved/placement.txt"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$("$launcher" --version)" = 'sccache 0.16.0'
{
  "$launcher" --version; "$python" --version
  /opt/generativeqc-reuse/cuda-12.9/bin/nvcc --version
  /usr/bin/g++-12 --version
  sha256sum /opt/generativeqc-reuse/cuda-12.9/bin/nvcc /usr/bin/g++-12
} > "$saved/toolchain.txt"
(cd "$bundle" && sha256sum --check SHA256SUMS) > "$saved/input-check.txt"
{
  cd "$archive"
  awk '$2 ~ /^base-source\// || $2 ~ /^(prior-master.patch|source-lock\/M.json|stage_master_remote.py|make_campaign_config_v2.py|arm_exec.py|verify_build.py)$/' SHA256SUMS | sha256sum --check
} >> "$saved/input-check.txt"
lock=$bundle/source-lock/${arm,,}.json
patch=$bundle/patches/${arm,,}.patch
cp "$lock" "$saved/source.json"
revision=$(read_revision "$lock")
if [[ -z "$previous" ]]; then
  test "$arm" = M2
  mkdir "$work"
  base_revision=$(read_revision "$archive/base-source/master-source.json")
  seed=$work/seed/build-${base_revision:0:7}
  "$python" -I -B "$archive/stage_master_remote.py" "$archive/base-source" "$project/build-589b5c1" "$seed" > "$saved/stage-readback.txt"
  mkdir "$active" "$work/build-sccache" "$work/runtime-sccache" "$work/snapshots" "$work/history"
  ln -s "$work/build-sccache" "$active/sccache"
  mv "$seed/source" "$active/"
  cp "$seed/build_task.py" "$active/"
  git -C "$active/source" apply --check "$archive/prior-master.patch"
  git -C "$active/source" apply "$archive/prior-master.patch"
  parent_lock=$archive/source-lock/M.json
else
  test "$(cat "$receipts/build-$previous/exit")" = 0
  history=$work/history/$previous
  mkdir "$history"
  parent_lock=$receipts/build-$previous/source.json
  cmp "$parent_lock" "$active/source.json"
  for item in claim source.json build-receipts task.log campaign-config.json package-versions.json task-exit.json; do
    [[ ! -e "$active/$item" ]] || mv "$active/$item" "$history/"
  done
fi
"$python" -I -B - "$lock" "$parent_lock" "$patch" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
arm, parent, patch = map(Path, sys.argv[1:])
contract = json.loads(arm.read_text())
assert contract['base_revision'] == json.loads(parent.read_text())['revision']
assert contract['overlay_sha256'] == hashlib.sha256(patch.read_bytes()).hexdigest()
PY
git -C "$active/source" apply --check "$patch"
git -C "$active/source" apply "$patch"
cp "$lock" "$active/source.json"
socket_dir=$(mktemp -d /tmp/gqc-a18-cc.XXXXXX)
export SCCACHE_SERVER_UDS=$socket_dir/s
"$python" -I -B -u "$active/build_task.py" > "$saved/build-controller.log" 2>&1
snapshot=$work/snapshots/$arm
mkdir "$snapshot"
if find "$active/source" "$active/build" -name '.env*' -print -quit | grep -q .; then
  printf 'unexpected dotenv filename in snapshot\n' >&2; exit 2
fi
cp -a --reflink=auto "$active/source" "$active/build" "$active/source.json" "$snapshot/"
"$python" -I -B - "$active" "$snapshot" "$work/runtime-sccache" <<'PY'
import json
from pathlib import Path
import sys
active, snapshot, cache = sys.argv[1:]
source = Path(active) / 'campaign-config.json'
config = json.loads(source.read_text().replace(active, snapshot))
config['environment']['SCCACHE_DIR'] = cache
(Path(snapshot) / source.name).write_text(json.dumps(config, indent=2) + '\n')
PY
config=$snapshot/campaign-config-g4p-latest.json
"$python" -I -B "$archive/make_campaign_config_v2.py" "$snapshot" "$reference" "$config"
"$python" -I -B "$archive/arm_exec.py" "$config" gqc "$snapshot/identity-cache" \
  "$archive/verify_build.py" "$config" "$revision" > "$saved/snapshot-native-readback.json"
"$python" -I -B - "$active/build-receipts/build.json" "$saved/snapshot-native-readback.json" "$lock" <<'PY'
import json
from pathlib import Path
import sys
receipt, observed, source = (json.loads(Path(path).read_text()) for path in sys.argv[1:])
assert receipt['status'] == 'BUILD_PASS_SCIENCE_NOT_RUN'
assert receipt['aot_audit'] == 'PASS'
assert source == receipt['source']
assert source['revision'] == observed['revision']
assert source['native_source_identity'] == receipt['native_source_identity'] == observed['native_identity']
assert receipt['library_sha256'] == observed['sha256']
PY
printf '%s\n' "$config" > "$saved/config"
