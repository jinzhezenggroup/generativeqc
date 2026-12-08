#!/bin/bash
# Entry gate on F. Make NB2 run the byte-identical NB1 build.
# CUDA relocatable objects carry generated module ids, so two independent compilations of F
# give different library hashes. As in the rehearsal's relink, NB2 takes NB1's build. Here it
# takes the whole NB1 snapshot (library, stationary manifests, source), so both notebooks
# execute the same files. NB2's own snapshot is kept beside it, renamed.
# Mode "pack" runs on NB1. Mode "adopt" runs on NB2.
set -euo pipefail
mode=$1
project=$2
bundle=$3
work=$4
label=entry-gate-on-F
tarball=$bundle/NB1/snapshot-$label.tar
case "$mode" in
pack)
    test ! -e "$tarball"
    tar -C "$work" -cf "$tarball.partial" snapshot
    sha256sum "$tarball.partial" | cut -d' ' -f1 > "$tarball.sha256"
    mv "$tarball.partial" "$tarball"
    sha256sum "$work/snapshot/build/libgenerativeqc.so.0.1.0"
    ;;
adopt)
    node=$5
    saved=$bundle/NB2/adopt-nb1
    mkdir "$saved"
    start=$(date -u +%FT%TZ)
    finish() {
        status=$?
        trap - EXIT
        printf '%s\t%s\t%s\tNB2\tadopt-nb1-build-%s\t%s\n' "$start" "$(date -u +%FT%TZ)" "$node" "$label" "$status" > "$saved/window-$label.tsv"
        printf '%s\n' "$status" > "$saved/exit-$label.txt"
        exit "$status"
    }
    trap finish EXIT
    base=${project%/*}/h100-portability/20261027-fd06
    python=$base/env/bin/python
    archived=$project/stage2/round2/add14-source-matched/bundle-v4
    nb1=$bundle/NB1/build
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,pci.bus_id --format=csv,noheader > "$saved/placement-$label.txt"
    test "$(sha256sum "$tarball" | cut -d' ' -f1)" = "$(cat "$tarball.sha256")"
    sha256sum "$tarball" > "$saved/tarball-$label.sha256"
    mv "$work/snapshot" "$work/snapshot-nb2-own"
    tar -C "$work" -xf "$tarball"
    "$python" -I -B - "$work/snapshot/build/libgenerativeqc.so.0.1.0" "$nb1/snapshot-native-readback-$label.json" <<'PY'
from hashlib import file_digest
import json, sys
with open(sys.argv[1], 'rb') as f:
    actual = file_digest(f, 'sha256').hexdigest()
expected = json.load(open(sys.argv[2]))['sha256']
assert actual == expected, (actual, expected)
PY
    config=$work/snapshot/campaign-config-g4p-latest.json
    mv "$config" "$work/snapshot/campaign-config-g4p-latest.nb1.json"
    "$python" -I -B "$archived/make_campaign_config_v2.py" "$work/snapshot" "$project/g4p-latest-20261202/site" "$config"
    cmp "$config" "$work/snapshot/campaign-config-g4p-latest.nb1.json"
    "$python" -I -B "$archived/arm_exec.py" "$config" gqc "$work/adopt-identity-cache" "$archived/verify_build.py" "$config" \
        5f8269e5c630855e07bde02e06caedecb14d4ffb > "$saved/snapshot-native-readback-$label.json"
    cmp "$saved/snapshot-native-readback-$label.json" "$nb1/snapshot-native-readback-$label.json"
    cp "$config" "$saved/campaign-config-$label.json"
    "$python" -I -B "$bundle/reference-environment-$label.py" "$config" > "$saved/reference-environment-$label.json"
    "$python" -I -B - "$nb1/build-$label.json" "$bundle/NB2/build/build-$label.json" "$saved/build-$label.json" <<'PY'
import json, sys
nb1, nb2_own, out = sys.argv[1:]
receipt = json.load(open(nb1))
own = json.load(open(nb2_own))
assert receipt['native_source_identity'] == own['native_source_identity']
assert own['status'] == 'BUILD_PASS_SCIENCE_NOT_RUN' and own['aot_audit'] == 'PASS'
receipt['adopted_by_nb2'] = {
    'label': 'entry gate on F', 'from': 'NB1', 'nb2_own_library_sha256': own['library_sha256'],
    'nb2_own_aot_audit': own['aot_audit'],
    'reason': 'independent CUDA compilations differ in generated module ids; NB2 executes the byte-identical NB1 snapshot',
}
with open(out, 'x') as f:
    json.dump(receipt, f, indent=2)
    f.write('\n')
PY
    ;;
*) exit 2 ;;
esac
