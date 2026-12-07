#!/bin/bash
# Rehearsal on pre-merge tree R; non-deciding.
set -euo pipefail
project=$1
bundle=$2
work=$3
saved=$4
node=$5
notebook=$6
block=$7
coordination=$8
label=rehearsal-on-pre-merge-tree-R-non-deciding
python=${project%/*}/h100-portability/20261027-fd06/env/bin/python
build=${9:-${saved%/*}/build}
config=$work/snapshot/campaign-config-g4p-latest.json
root=$work/gate-root-$block
registered=$bundle/gate-bundle-$label

mkdir "$saved"
start=$(date -u +%FT%TZ)
finish() {
    status=$?
    trap - EXIT
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$start" "$(date -u +%FT%TZ)" "$node" "$notebook" "gate-$block-controller-$label" "$status" > "$saved/window-$label.tsv"
    printf '%s\n' "$status" > "$saved/exit-$label.txt"
    exit "$status"
}
trap finish EXIT
(cd "$bundle" && sha256sum -c "gate-dispatch-inputs-$label.sha256") > "$saved/bundle-check-$label.txt"
"$python" -I -B - "$coordination" "$config" "$build/reference-environment-$label.json" "$notebook" "$node" "$block" <<'PY'
import json
from pathlib import Path
import subprocess
import sys
coordination, config, versions = (json.loads(Path(arg).read_text()) for arg in sys.argv[1:4])
notebook, node, block = sys.argv[4:]
assert coordination['qualification']['status'] == 'PASS'
assert coordination['qualification']['calls'] == 42
assert coordination['qualification']['caps'] == {'energy_abs': 4e-8, 'force_component_abs': 5e-5}
[gpu_uuid] = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).splitlines()
assert coordination['placement'][block] == {'notebook': notebook, 'node': node, 'gpu_uuid': gpu_uuid}
assert all(config[k] == coordination['qualification'][k] for k in ('library_sha256', 'native_source_identity'))
assert config['source_revision'] == coordination['qualification']['revision']
assert versions['versions'] == coordination['reference_versions'][notebook]
if notebook == 'NB2':
    assert versions['versions'] == coordination['reference_versions']['NB1']
PY
cp "$coordination" "$saved/coordination-$label.json"
mkdir -p "$root/inputs" "$root/stage2" "$root/wb97x-20261203"
ln -s "$project/inputs/basis" "$root/inputs/basis"
case "$block" in
    tune) ln -s "$project/inputs/t1x-v3" "$root/inputs/t1x-v3" ;;
    dev) ln -s "$project/stage2/devset-v1" "$root/stage2/devset-v1" ;;
    *) exit 2 ;;
esac
shim=$work/python-$block-$label
cat > "$shim" <<'SHIM'
#!/bin/bash
set -euo pipefail
if [[ $# -ge 4 && "$3" == */stage2/phase-b/gate_run.py && "$4" == run ]]; then
    exec "$GQC_REHEARSAL_PYTHON" -I -B "$GQC_REHEARSAL_DISPATCH" "${@:3}"
fi
exec "$GQC_REHEARSAL_PYTHON" "$@"
SHIM
chmod 700 "$shim"
export GQC_REHEARSAL_PYTHON="$python" GQC_REHEARSAL_DISPATCH="$bundle/dispatch-gate-$label.py"
export GQC_REHEARSAL_BLOCK="$block" GQC_REHEARSAL_NOTEBOOK="$notebook" GQC_REHEARSAL_OUTPUT="$saved"
rev=$("$python" -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_revision"])' "$config")
bash "$registered/gate-run.sh" "$registered" "$shim" run --root "$root" --config "$config" \
    --acceptance "$build/build-$label.json" --out "$work/gate-$block-$label" --node "$node" --revision "$rev" \
    > "$saved/gate-controller-$label.log" 2>&1
