#!/bin/bash
set -euo pipefail
shared=$1
project=$2
active=$3
artifacts=$4
node=$5
revision=$6
python=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
launcher=${python%/python}/sccache
receipt=$shared/build-export-pbe
target=$artifacts/build-${revision:0:7}-pbe-qualification
begin=$(date -u +%FT%TZ)
mkdir "$receipt"
finish() {
  rc=$?
  trap - EXIT
  printf '%s\n' "$rc" > "$receipt/exit"
  printf '%s\t%s\t%s\ts2r1-build-export-pbe-%s\t%s\n' "$begin" \
    "$(date -u +%FT%TZ)" "$node" "${revision:0:7}" "$rc" |
    tee -a "$project/wb97x-20261203/windows.txt" > "$receipt/window"
  for file in build.json cache-before.log cache-after.log aot-audit.log; do
    [[ ! -f "$active/build-receipts/$file" ]] || cp "$active/build-receipts/$file" "$receipt/"
  done
  [[ ! -f "$active/export-pbe.task.log" ]] || cp "$active/export-pbe.task.log" "$receipt/task.log"
  [[ ! -f "$active/build-receipts/build.log" ]] || tail -80 "$active/build-receipts/build.log" > "$receipt/build-tail.log"
  exit "$rc"
}
trap finish EXIT
nvidia-smi --query-gpu=name,uuid --format=csv,noheader > "$receipt/placement.txt"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
"$launcher" --version
"$python" -I -B - "$active/source.json" "$revision" <<'PY'
import json,sys
from pathlib import Path
assert json.loads(Path(sys.argv[1]).read_text())["revision"] == sys.argv[2]
PY
saved=$artifacts/history/export-standard-before-pbe
mkdir "$saved"
for f in claim build-receipts source.json task.log campaign-config.json package-versions.json task-exit.json; do
  if [[ -e "$active/$f" ]]; then mv "$active/$f" "$saved/"; fi
done
"$python" -I -B - "$active" "$saved/source.json" <<'PY'
import hashlib,json,sys
from pathlib import Path
active=Path(sys.argv[1])
task=(active/"build_task.py").read_text()
old='PROFILES = ["b3lyp_rks", "wb97mv_rks", "libxc_262154_rks"]'
new='PROFILES = ["b3lyp_rks", "wb97mv_rks", "libxc_262154_rks", "pbe_rks", "pbe_uks"]'
assert task.count(old)==1
path=active/"build_export_pbe_task.py"
path.write_text(task.replace(old,new))
contract=json.loads(Path(sys.argv[2]).read_text())
contract["task_files"]={path.name:hashlib.sha256(path.read_bytes()).hexdigest()}
(active/"source.json").write_text(json.dumps(contract,indent=2)+"\n")
PY
socket_dir=$(mktemp -d /tmp/gqc-s2r1b-pbe-cc.XXXXXX)
export SCCACHE_SERVER_UDS=$socket_dir/s
"$python" -I -B -u "$active/build_export_pbe_task.py" > "$active/export-pbe.task.log" 2>&1
[[ ! -S "$socket_dir/s" ]] || rm -- "$socket_dir/s"
rmdir "$socket_dir"
mkdir "$target"
if find "$active/source" "$active/build" \( -name .env -o -name '.env.*' \) -print -quit | grep -q .; then
  echo "unexpected dotenv file name in snapshot tree" >&2
  exit 1
fi
cp -a --reflink=auto "$active/"{source,build,source.json} "$target/"
"$python" -I -B - "$active" "$target" "$artifacts/runtime-sccache" <<'PY'
import json,sys
from pathlib import Path
active,target=map(Path,sys.argv[1:3])
value=json.loads((active/"campaign-config.json").read_text().replace(str(active),str(target)))
assert value["profiles"][-2:] == ["pbe_rks", "pbe_uks"]
value["environment"]["SCCACHE_DIR"]=sys.argv[3]
(target/"campaign-config.json").write_text(json.dumps(value,indent=2)+"\n")
PY
"$python" -I -B "$artifacts/drivers/make_campaign_config_v2.py" "$target" \
  "$project/g4p-latest-20261202/site" "$target/campaign-config-g4p-latest.json"
"$python" -I -B - "$target/campaign-config-g4p-latest.json" "$active/build-receipts/build.json" <<'PY'
import json,sys
from pathlib import Path
snapshot,build=(json.loads(Path(path).read_text()) for path in sys.argv[1:])
assert build["status"] == "BUILD_PASS_SCIENCE_NOT_RUN"
assert snapshot["library_sha256"] == build["library_sha256"]
assert snapshot["native_source_identity"] == build["native_source_identity"]
PY
printf '%s\n' "$target/campaign-config-g4p-latest.json" > "$shared/track0-e-pbe-config"
