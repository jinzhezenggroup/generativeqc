#!/bin/bash
set -euo pipefail
project=$1
shared=$2
config=$3
drivers=$4
local_root=$5
node=$6
python=$7
mkdir "$local_root"
cp "$drivers/"{dft_stream.py,bse_inputs.py,arm_exec.py,verify_build.py} "$local_root/"
cd "$local_root"
printf '%s  dft_stream.py\n' 8619baf35b4386dce74acd89f28ba0fb04f68c9667f2a679d6ba8539c7a2b2de | sha256sum -c -
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --query-gpu=name,uuid --format=csv,noheader
begin=$(date -u +%FT%TZ)
finish() {
    rc=$?
    trap - EXIT
    printf '%s\t%s\t%s\ts2r1-c1-registered-worker-export\t%s\n' "$begin" "$(date -u +%FT%TZ)" "$node" "$rc" |
        tee -a "$project/wb97x-20261203/windows.txt" > "$shared/field.window"
    for mode in df direct; do
        for file in records.jsonl summary.json; do
            [[ ! -f "$mode/$file" ]] || cp "$mode/$file" "$shared/field-$mode-$file"
        done
    done
    [[ ! -f export-identity.json ]] || cp export-identity.json "$shared/field-identity.json"
    [[ ! -f check.json ]] || cp check.json "$shared/field-check.json"
    printf '%s\n' "$rc" > "$shared/field.exit"
    exit "$rc"
}
trap finish EXIT
export THREADS=1
export PYTHONDONTWRITEBYTECODE=1
"$python" -I -B arm_exec.py "$config" gqc "$local_root/cache-identity" verify_build.py "$config" \
    b7be5ebec1c637f76c1d4cc7f84332ef621e4c70 > export-identity.json
basis=$project/inputs/basis
geometry=$project/inputs/t1x-v3/geometries.json
stream=C6H12O/rxn5941
sid=t1x:$stream:9
grep -Fx "$stream" "$project/inputs/t1x-v3/tune-streams.txt"
grep -Fx "$sid" "$project/inputs/t1x-v3/ids/C6H12O__rxn5941.txt" > inputs.txt
gates=$project/work-wb97x-589b5c1/stream/gates-tune.json
for mode in df direct; do
    "$python" -I -B arm_exec.py "$config" gqc "$local_root/cache-$mode" dft_stream.py \
        --engine gqc --method wb97x --jk "$mode" --grid-level 3 \
        --orbital-basis "$basis/bse-6-31g_st_-v1.json.xz" \
        --aux-basis "$basis/bse-def2-universal-jkfit-v1.json.xz" \
        --gates "$gates" --geometries "$geometry" --stream "$stream" --ids inputs.txt --out "$mode"
done
"$python" -I -B - <<'PY'
import json
from pathlib import Path

fields = ("mixed_stage_fock_builds", "strict_stage_fock_builds", "post_scf_fock_builds")
results = {}
for arm in ("df", "direct"):
    row, = map(json.loads, (Path(arm)/"records.jsonl").read_text().splitlines())
    results[arm] = {k: row.get(k) for k in ("id", "passed", "status", "fock_builds", *fields)}
    results[arm]["diagnostic_errors_present"] = "diagnostic_errors" in row
    if "diagnostic_errors" in row:
        results[arm]["diagnostic_errors"] = row["diagnostic_errors"]
checks = all(item["status"] == "returned" and item["passed"]
             and all(type(item[field]) is int for field in (*fields, "fock_builds"))
             and not item["diagnostic_errors_present"] for item in results.values())
Path("check.json").write_text(json.dumps({"pass": checks, "arms": results}, indent=2) + "\n")
if not checks:
    raise SystemExit("registered worker field check failed; retain both records")
PY
