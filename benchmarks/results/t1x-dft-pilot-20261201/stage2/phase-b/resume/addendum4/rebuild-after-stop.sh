#!/bin/bash
set -euo pipefail
shared=$1
project=$2
node=$3
run=$4
input=$5
export PYTHONDONTWRITEBYTECODE=1
python=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
launcher=${python%/python}/sccache
ledger=$project/wb97x-20261203/windows.txt
mkdir "$run"
cp -a "$input/." "$run/drivers"
driver=$run/drivers
cd "$driver"
sha256sum -c SHA256SUMS
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
"$launcher" --version
phase_a=$project/stage2/phase-a
old=$project/build-589b5c1
seed=$run/seed/build-b76b717
"$python" -I -B "$driver/stage_master_remote.py" "$phase_a" "$old" "$seed"
if [[ -s "$driver/patches/latest.patch" ]]; then
  git -C "$seed/source" apply --check "$driver/patches/latest.patch"
  git -C "$seed/source" apply "$driver/patches/latest.patch"
fi
cache=/tmp/wb97x-s2r1a/build-b76b717/sccache
if [[ ! -d "$cache" ]]; then
  cache=$run/sccache
  mkdir "$cache"
fi
printf '%s\n' "$cache" > "$shared/build-cache.txt"
build_one() (
  set -e
  kind=$1
  sha=$2
  tag=${sha:0:7}
  target=$run/build-$tag
  saved=$shared/build-$kind
  mkdir "$target" "$saved"
  start=$(date -u +%FT%TZ)
  printf '%s\t%s\t%s\n' "$start" "$node" "$target" > "$saved/started"
  finish() {
    rc=$?
    trap - EXIT
    printf '%s\n' "$rc" > "$saved/exit"
    printf '%s\t%s\t%s\ts2r1b-build-pending\t%s\n' "$start" "$(date -u +%FT%TZ)" "$node" "$rc" |
      sed "s/s2r1b-build-pending/s2r1-build-phase-b-$kind-$tag/" | tee -a "$ledger" > "$saved/window"
    for file in build.json cache-before.log cache-after.log aot-audit.json aot-audit.log; do
      [[ ! -f "$target/build-receipts/$file" ]] || cp "$target/build-receipts/$file" "$saved/$file"
    done
    [[ ! -f "$target/task.log" ]] || tail -n 85 "$target/task.log" > "$saved/task-tail.log"
    [[ ! -f "$target/build-receipts/build.log" ]] || tail -n 120 "$target/build-receipts/build.log" > "$saved/build-tail.log"
    exit "$rc"
  }
  trap finish EXIT
  nvidia-smi --query-gpu=name,uuid --format=csv,noheader > "$saved/placement.txt"
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
  cp -a "$seed/source" "$target/source"
  if [[ "$kind" != base ]]; then
    git -C "$target/source" apply --check "$driver/patches/$kind.patch"
    git -C "$target/source" apply "$driver/patches/$kind.patch"
  fi
  cp "$seed/build_task.py" "$target/"
  ln -s "$cache" "$target/sccache"
  "$python" -I -B - "$driver/source-lock.json" "$kind" "$target/source.json" "$target/build_task.py" <<'PY'
import hashlib,json,sys
from pathlib import Path
source,kind,target,recipe=sys.argv[1:]
contract=json.loads(Path(source).read_text())[kind]
contract["task_files"]={"build_task.py":hashlib.sha256(Path(recipe).read_bytes()).hexdigest()}
Path(target).write_text(json.dumps(contract,indent=2)+"\n")
PY
  socket_dir=$(mktemp -d /tmp/gqc-s2r1b-cc.XXXXXX)
  export SCCACHE_SERVER_UDS=$socket_dir/s
  "$python" -I -B -u "$target/build_task.py" > "$target/task.log" 2>&1 &
  builder=$!
  (
    while kill -0 "$builder" 2>/dev/null; do
      sleep 180
      if [[ -S "$SCCACHE_SERVER_UDS" ]]; then "$launcher" --show-stats; fi
    done
  ) > "$target/cache-watch.log" 2>&1 &
  watch=$!
  rc=0
  wait "$builder" || rc=$?
  kill "$watch" 2>/dev/null || true
  [[ ! -S "$socket_dir/s" ]] || rm -- "$socket_dir/s"
  rmdir "$socket_dir"
  test "$rc" = 0 || exit "$rc"
  mkdir -p "$run/runtime-sccache"
  # Compile against the existing local cache when it survived. The runtime
  # config cannot name a cache under another revision's build directory.
  "$python" -I -B - "$target/campaign-config.json" "$run/runtime-sccache" <<'PY_CACHE'
import json
from pathlib import Path
import sys
path = Path(sys.argv[1])
doc = json.loads(path.read_text())
doc["environment"]["SCCACHE_DIR"] = sys.argv[2]
path.write_text(json.dumps(doc, indent=2) + "\n")
PY_CACHE
  "$python" -I -B "$driver/make_campaign_config_v2.py"     "$target" "$project/g4p-latest-20261202/site" "$target/campaign-config-g4p-latest.json"
  cp "$target/source.json" "$saved/"
)
failed=0
while IFS=$'\t' read -r kind branch sha; do
  rc=0
  set +e
  build_one "$kind" "$sha"
  rc=$?
  set -e
  printf '%s\t%s\t%s\n' "$kind" "$sha" "$rc" >> "$shared/build-outcomes.tsv"
  if (( rc != 0 )); then failed=1; break; fi
done < "$driver/heads.tsv"
printf '%s\n' "$failed" > "$shared/build.exit"
date -u +%FT%TZ > "$shared/build.finished"
exit "$failed"
