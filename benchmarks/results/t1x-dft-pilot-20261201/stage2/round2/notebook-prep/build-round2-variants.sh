#!/bin/bash
# Rebuild one or more checked overlays with the incumbent's local Ninja tree.
# Save and verify the incumbent before applying the first overlay.
set -euo pipefail
project=$1
run=$2
receipts=$3
node=$4
cutoff=$5
shift 5
end=$(date -u -d "$cutoff" +%s)
python=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
launcher=${python%/*}/sccache
ledger=$project/wb97x-20261203/windows.txt
driver=${S2R2_BUILD_DRIVERS:-$run/build-drivers}
cd "$driver"
sha256sum -c SHA256SUMS
"$launcher" --version
revision() {
  "$python" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["revision"])' "$1"
}
base=$(revision source-lock/base.json)
active=$run/build-${base:0:7}
stable=$run/snapshots
history=$run/history
mkdir -p "$stable" "$history"
test "$(cat "$receipts/build-base-${base:0:7}/exit")" = 0
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"

snapshot() {
  local kind=$1 revision=$2 saved=$3 target=$stable/build-${2:0:7}
  mkdir "$target"
  if find "$active/source" "$active/build" -name '.env*' -print -quit | grep -q .; then
    echo "unexpected dotenv filename in the local build snapshot" >&2
    return 1
  fi
  cp -a --reflink=auto "$active/source" "$active/build" "$active/source.json" "$target/"
  "$python" -I -B - "$active" "$target" "$run/runtime-sccache" <<'PY'
import json
import sys
from pathlib import Path

active, target, cache = sys.argv[1:]
source = Path(active) / "campaign-config.json"
value = json.loads(source.read_text().replace(active, target))
value["environment"]["SCCACHE_DIR"] = cache
(Path(target) / source.name).write_text(json.dumps(value, indent=2) + "\n")
PY
  local config=$target/campaign-config-g4p-latest.json
  "$python" -I -B "$driver/make_campaign_config_v2.py" "$target" \
    "$project/g4p-latest-20261202/site" "$config"
  THREADS=1 "$python" -I -B "$driver/arm_exec.py" "$config" gqc "$target/identity-cache" \
    "$driver/verify_build.py" "$config" "$revision" > "$saved/snapshot-native-readback.json"
  "$python" -I -B - "$active/build-receipts/build.json" "$saved/snapshot-native-readback.json" <<'PY'
import json
import sys
from pathlib import Path

receipt, observed = (json.loads(Path(path).read_text()) for path in sys.argv[1:])
assert receipt["status"] == "BUILD_PASS_SCIENCE_NOT_RUN", receipt["status"]
assert receipt["source"]["revision"] == observed["revision"], observed["revision"]
assert receipt["library_sha256"] == observed["sha256"], observed["sha256"]
assert receipt["native_source_identity"] == observed["native_identity"], observed["native_identity"]
PY
  printf '%s\n' "$config" > "$receipts/$kind.snapshot.config"
}

if [[ ! -s "$receipts/base.snapshot.config" ]]; then
  test "$(revision "$active/source.json")" = "$base"
  snapshot base "$base" "$receipts/build-base-${base:0:7}"
fi
prior=$("$python" -B - "$active/source.json" "$driver/source-lock" <<'PY'
import json
import sys
from pathlib import Path

target, locks = map(Path, sys.argv[1:])
head = json.loads(target.read_text())["revision"]
(current,) = [
    p.stem for p in locks.glob("*.json")
    if not p.name.startswith(".") and json.loads(p.read_text())["revision"] == head
]
print(current)
PY
)
for kind; do
  if [[ ! "$kind" =~ ^[a-z0-9-]+$ || "$kind" == base ]]; then exit 2; fi
  test "$kind" != "$prior"
  test -r "patches/$kind.patch"
  if (( end - $(date -u +%s) < 5400 )); then
    printf '%s\t%s\tdeferred before cutoff\n' "$(date -u +%FT%TZ)" "$kind" >> "$receipts/variant-progress.tsv"
    exit 3
  fi
  head=$(revision "source-lock/$kind.json")
  saved=$receipts/build-$kind-${head:0:7}
  mkdir "$saved"
  (
    start=$(date -u +%FT%TZ)
    finish() {
      local rc=$?
      trap - EXIT
      for file in build.json cache-before.log cache-after.log aot-audit.json aot-audit.log; do
        [[ ! -f "$active/build-receipts/$file" ]] || cp "$active/build-receipts/$file" "$saved/$file"
      done
      [[ ! -f "$active/task.log" ]] || tail -n 80 "$active/task.log" > "$saved/task-tail.log"
      [[ ! -f "$active/build-receipts/build.log" ]] || tail -n 100 "$active/build-receipts/build.log" > "$saved/build-tail.log"
      printf '%s\t%s\t%s\ts2r1-round2-build-%s-%s\t%s\n' "$start" "$(date -u +%FT%TZ)" \
        "$node" "$kind" "${head:0:7}" "$rc" | tee -a "$ledger" > "$saved/window"
      printf '%s\n' "$rc" > "$saved/exit"
      exit "$rc"
    }
    trap finish EXIT
    printf '%s\t%s\t%s\n' "$start" "$node" "$active" > "$saved/started.tsv"
    nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader > "$saved/placement.txt"
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    mkdir "$history/$prior"
    for file in claim build-receipts source.json task.log campaign-config.json package-versions.json task-exit.json; do
      [[ ! -e "$active/$file" ]] || mv "$active/$file" "$history/$prior/"
    done
    if [[ "$prior" != base ]]; then
      git -C "$active/source" apply --reverse "$driver/patches/$prior.patch"
    fi
    git -C "$active/source" apply --check "$driver/patches/$kind.patch"
    git -C "$active/source" apply "$driver/patches/$kind.patch"
    cp "$driver/source-lock/$kind.json" "$active/source.json"
    socket_dir=$(mktemp -d /tmp/gqc-s2r2-cc.XXXXXX)
    export SCCACHE_SERVER_UDS=$socket_dir/s
    "$python" -I -B -u "$active/build_task.py" > "$active/task.log" 2>&1
    cp "$active/source.json" "$saved/"
    snapshot "$kind" "$head" "$saved"
  )
  prior=$kind
  printf '%s\t%s\t%s\t0\n' "$(date -u +%FT%TZ)" "$kind" "$head" >> "$receipts/variant-progress.tsv"
done
