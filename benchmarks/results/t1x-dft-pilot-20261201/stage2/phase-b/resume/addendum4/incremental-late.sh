#!/bin/bash
set -euo pipefail
shared=$1
project=$2
prior=$3
active=$4
artifacts=$5
node=$6
input=$7
python=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
launcher=${python%/python}/sccache
ledger=$project/wb97x-20261203/windows.txt
driver=$artifacts/drivers
mkdir "$artifacts" "$driver" "$artifacts/history"
cp -a "$input/." "$driver/"
cd "$driver"
sha256sum -c SHA256SUMS
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
"$launcher" --version
# Use the verified source left in the physical build directory. All prior
# campaign libraries run from independent immutable snapshots.
"$python" -I -B - "$driver/source-lock.json" "$active/source.json" "$prior" <<'PY_PRIOR'
import json, sys
from pathlib import Path
locked, active, prior = sys.argv[1:]
expected = json.loads(Path(locked).read_text())[prior]
loaded = json.loads(Path(active).read_text())
for key in ("revision", "tree", "native_source_identity"):
    if expected[key] != loaded[key]:
        raise ValueError(f"incremental predecessor identity disagrees for {key}")
PY_PRIOR

snapshot() {
  local kind=$1 tag=$2
  local snapshot=$artifacts/build-$tag receipt=$shared/build-$kind
  mkdir -p "$snapshot" "$receipt" "$artifacts/runtime-sccache"
  if find "$active/source" "$active/build" \( -name .env -o -name '.env.*' \) -print -quit | grep -q .; then
    echo "unexpected dotenv file name in snapshot tree" >&2
    return 1
  fi
  cp -a --reflink=auto "$active/source" "$active/build" "$active/source.json" "$snapshot/"
  "$python" -I -B - "$active/campaign-config.json" "$snapshot/campaign-config.json" "$active" "$snapshot" "$artifacts/runtime-sccache" <<'PY'
import json,sys
from pathlib import Path
src,dst,old,new,cache=sys.argv[1:]
assert old not in new
value=json.loads(Path(src).read_text().replace(old,new))
value["environment"]["SCCACHE_DIR"] = cache
assert Path(value["source"]) == Path(new)/"source"
assert Path(value["arm_environment"]["gqc"]["GENERATIVEQC_LIBRARY"]) == Path(new)/"build/libgenerativeqc.so"
Path(dst).write_text(json.dumps(value,indent=2)+"\n")
PY
  "$python" -I -B "$driver/make_campaign_config_v2.py" \
    "$snapshot" "$project/g4p-latest-20261202/site" "$snapshot/campaign-config-g4p-latest.json"
  "$python" -I -B - "$snapshot/campaign-config-g4p-latest.json" "$active/build-receipts/build.json" <<'PY_VERIFY'
import json,sys
from pathlib import Path
snapshot,build=(json.loads(Path(path).read_text()) for path in sys.argv[1:])
assert build["status"] == "BUILD_PASS_SCIENCE_NOT_RUN", build["status"]
assert next(stage for stage in build["stages"] if stage["name"] == "build")["returncode"] == 0
assert snapshot["library_sha256"] == build["library_sha256"], snapshot["library_sha256"]
assert snapshot["native_source_identity"] == build["native_source_identity"]
PY_VERIFY
  cp "$active/source.json" "$receipt/"
  printf '%s\n' "$snapshot" > "$receipt/artifact"
}
collect() {
  local kind=$1
  local receipt=$shared/build-$kind
  for file in build.json cache-before.log cache-after.log aot-audit.json aot-audit.log; do
    [[ ! -f "$active/build-receipts/$file" ]] || cp "$active/build-receipts/$file" "$receipt/$file"
  done
  [[ ! -f "$active/task.log" ]] || tail -85 "$active/task.log" > "$receipt/task-tail.log"
  [[ ! -f "$active/build-receipts/build.log" ]] || tail -120 "$active/build-receipts/build.log" > "$receipt/build-tail.log"
}

record_branch() (
  set -e
  kind=$1
  revision=$2
  tag=${revision:0:7}
  receipt=$shared/build-$kind
  mkdir "$receipt"
  begin=$(date -u +%FT%TZ)
  printf '%s\t%s\t%s\n' "$begin" "$node" "$artifacts/build-$tag" > "$receipt/started"
  finish() {
    rc=$?
    trap - EXIT
    printf '%s\n' "$rc" > "$receipt/exit"
    printf '%s\t%s\t%s\ts2r1-build-incremental-%s-%s\t%s\n' "$begin" "$(date -u +%FT%TZ)" "$node" "$kind" "$tag" "$rc" |
      tee -a "$ledger" > "$receipt/window"
    collect "$kind"
    exit "$rc"
  }
  trap finish EXIT
  nvidia-smi --query-gpu=name,uuid --format=csv,noheader > "$receipt/placement.txt"
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
  "$python" -I -B - "$driver/source-lock.json" "$kind" "$active/source.json" "$active/build_task.py" <<'PY'
import hashlib,json,sys
from pathlib import Path
source,kind,target,recipe=sys.argv[1:]
contract=json.loads(Path(source).read_text())[kind]
contract["task_files"]={"build_task.py":hashlib.sha256(Path(recipe).read_bytes()).hexdigest()}
Path(target).write_text(json.dumps(contract,indent=2)+"\n")
PY
  socket_dir=$(mktemp -d /tmp/gqc-s2r1b-cc.XXXXXX)
  export SCCACHE_SERVER_UDS=$socket_dir/s
  "$python" -I -B -u "$active/build_task.py" > "$active/task.log" 2>&1 &
  builder=$!
  (
    while kill -0 "$builder" 2>/dev/null; do
      sleep 180
      if [[ -S "$SCCACHE_SERVER_UDS" ]]; then "$launcher" --show-stats; fi
    done
  ) > "$active/cache-watch.log" 2>&1 &
  watch=$!
  rc=0
  wait "$builder" || rc=$?
  kill "$watch" 2>/dev/null || true
  [[ ! -S "$socket_dir/s" ]] || rm -- "$socket_dir/s"
  rmdir "$socket_dir"
  test "$rc" = 0 || exit "$rc"
  snapshot "$kind" "$tag"
)
failed=0
while IFS=$'\t' read -r kind branch sha; do
  [[ "$kind" != base ]] || continue
  if [[ "$prior" != base ]]; then
    git -C "$active/source" apply --reverse --check "$driver/patches/$prior.patch"
    git -C "$active/source" apply --reverse "$driver/patches/$prior.patch"
  fi
  git -C "$active/source" apply --check "$driver/patches/$kind.patch"
  git -C "$active/source" apply "$driver/patches/$kind.patch"
  archive=$artifacts/history/$prior
  mkdir "$archive"
  for file in claim build-receipts source.json task.log campaign-config.json package-versions.json task-exit.json; do
    [[ ! -e "$active/$file" ]] || mv "$active/$file" "$archive/"
  done
  set +e
  record_branch "$kind" "$sha"
  rc=$?
  set -e
  printf '%s\t%s\t%s\n' "$kind" "$sha" "$rc" >> "$shared/build-outcomes.tsv"
  if (( rc != 0 )); then failed=1; fi
  prior=$kind
  if (( rc != 0 )); then break; fi
done < "$driver/heads.tsv"
printf '%s\n' "$failed" > "$shared/build.exit"
date -u +%FT%TZ > "$shared/build.finished"
exit "$failed"
