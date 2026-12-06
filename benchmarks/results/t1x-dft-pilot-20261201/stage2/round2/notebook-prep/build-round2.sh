#!/bin/bash
set -euo pipefail
project=$1
inputs=$2
receipts=$3
run=$4
node=$5
cutoff=$6
shift 6
end=$(date -u -d "$cutoff" +%s)
python=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
launcher=${python%/*}/sccache
ledger=$project/wb97x-20261203/windows.txt
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$run/sccache" "$run/runtime-sccache" "$receipts"
if [[ ! -d "$run/build-drivers" ]]; then cp -a "$inputs/." "$run/build-drivers"; fi
cd "$run/build-drivers"
sha256sum -c SHA256SUMS
"$launcher" --version
base=$("$python" -B -c 'import json; print(json.load(open("base-source/master-source.json"))["revision"])')
seed=$run/seed/build-${base:0:7}
if [[ ! -f "$seed/source.json" ]]; then
  "$python" -I -B stage_master_remote.py base-source "$project/build-589b5c1" "$seed"
fi
build_one() (
  set -e
  kind=$1
  revision=$2
  tag=${revision:0:7}
  target=$run/build-$tag
  saved=$receipts/build-$kind-$tag
  mkdir "$target" "$saved"
  start=$(date -u +%FT%TZ)
  printf '%s\t%s\t%s\n' "$start" "$node" "$target" > "$saved/started.tsv"
  finish() {
    rc=$?
    trap - EXIT
    printf '%s\n' "$rc" > "$saved/exit"
    printf '%s\t%s\t%s\ts2r1-round2-build-%s-%s\t%s\n' "$start" "$(date -u +%FT%TZ)" \
      "$node" "$kind" "$tag" "$rc" | tee -a "$ledger" > "$saved/window"
    for file in build.json cache-before.log cache-after.log aot-audit.json aot-audit.log; do
      [[ ! -f "$target/build-receipts/$file" ]] || cp "$target/build-receipts/$file" "$saved/$file"
    done
    [[ ! -f "$target/task.log" ]] || tail -n 80 "$target/task.log" > "$saved/task-tail.log"
    [[ ! -f "$target/build-receipts/build.log" ]] || tail -n 100 "$target/build-receipts/build.log" > "$saved/build-tail.log"
    exit "$rc"
  }
  trap finish EXIT
  nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader > "$saved/placement.txt"
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
  cp -a "$seed/source" "$target/source"
  if [[ "$kind" != base ]]; then
    git -C "$target/source" apply --check "$run/build-drivers/patches/$kind.patch"
    git -C "$target/source" apply "$run/build-drivers/patches/$kind.patch"
  fi
  cp "$seed/build_task.py" "$target/"
  cp "$run/build-drivers/source-lock/$kind.json" "$target/source.json"
  ln -s "$run/sccache" "$target/sccache"
  socket_dir=$(mktemp -d /tmp/gqc-s2r2-cc.XXXXXX)
  export SCCACHE_SERVER_UDS=$socket_dir/s
  "$python" -I -B -u "$target/build_task.py" > "$target/task.log" 2>&1
  "$python" -B - "$target/campaign-config.json" "$run/runtime-sccache" <<'PY'
import json
import sys
from pathlib import Path
p, cache = sys.argv[1:]
file = Path(p)
config = json.loads(file.read_text())
config["environment"]["SCCACHE_DIR"] = cache
file.write_text(json.dumps(config, indent=2) + "\n")
PY
  config=$target/campaign-config-g4p-latest.json
  "$python" -I -B ./make_campaign_config_v2.py "$target" "$project/g4p-latest-20261202/site" "$config"
  THREADS=1 "$python" -I -B ./arm_exec.py "$config" gqc "$target/identity-cache" \
     "$run/build-drivers/verify_build.py" "$config" "$revision" > "$saved/native-readback.json"
  cp "$target/source.json" "$saved/"
  printf '%s\n' "$config" > "$receipts/$kind.config"
)
rc=0
for kind; do
  case "$kind" in base|direct-xc|df-exact-lr) ;; *) exit 2 ;; esac
  revision=$("$python" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["revision"])' "source-lock/$kind.json")
  remaining=$((end - $(date -u +%s)))
  if (( remaining < 7200 )); then
    printf '%s\t%s\tdeferred with %s seconds left\n' "$(date -u +%FT%TZ)" "$kind" "$remaining" >> "$receipts/build-progress.tsv"
    exit 3
  fi
  set +e
  build_one "$kind" "$revision"
  rc=$?
  set -e
  printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$kind" "$revision" "$rc" >> "$receipts/build-progress.tsv"
  (( rc == 0 )) || exit "$rc"
done
