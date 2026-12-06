#!/bin/bash
# Used on the existing notebook only after C2. No provisioning or Job submission.
set -euo pipefail
if (( $# < 3 )); then
    echo 'usage: gate-run.sh STAGED_BUNDLE PYTHON3.11 {run|pack|analyze} [options]' >&2
    exit 2
fi
bundle=$(cd "$1" && pwd -P)
python=$2
shift 2
local_bundle=$(mktemp -d /tmp/gqc-s2-gate-drivers.XXXXXX)
trap 'rm -rf -- "$local_bundle"' EXIT
install -m 600 "$bundle/gate_run.py" "$bundle/gate-inputs.sha256" "$local_bundle/"
install -m 600 "$bundle/remote/launch_streams_checked.py" "$local_bundle/"
"$python" -I -B "$local_bundle/launch_streams_checked.py" baseline "$local_bundle/container-baseline.json"
while read -r hash file; do
    [[ "$hash" =~ ^[0-9a-f]{64}$ ]]
    case "$file" in
        manifest-v3.json|stage2/devset-v1.json|stream/*.py|stream/gates-*.json|stream/caps-*.json)
            [[ "$file" != *..* ]] ;;
        *) exit 2 ;;
    esac
    mkdir -p "$local_bundle/$(dirname "$file")"
    install -m 600 "$bundle/$file" "$local_bundle/$file"
done < "$local_bundle/gate-inputs.sha256"
(cd "$local_bundle" && sha256sum -c gate-inputs.sha256)
"$python" -I -B "$local_bundle/gate_run.py" "$@"
