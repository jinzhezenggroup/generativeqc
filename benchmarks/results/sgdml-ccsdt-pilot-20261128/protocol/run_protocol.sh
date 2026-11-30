#!/usr/bin/env bash
# Run the energy-only Psi4 protocol matrix on the resident CPU notebook.
set -uo pipefail
RD=$(cd "$(dirname "$0")" && pwd)
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/issue-3167-20261125/cpu-env-v3/bin/python
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PROTOCOL_THREADS=8 PROTOCOL_MEMORY="20 GB"
jobs=()
for mol in malonaldehyde benzene toluene ethanol; do
  for sample in $("$PY" -I -c "import json,sys;print(' '.join(json.load(open(sys.argv[1]))[sys.argv[2]]['samples']))" "$RD/geometries-tune2.json" "$mol"); do
    for v in ae_pk fc_pk ae_df; do jobs+=("$mol $sample $v"); done
  done
done
printf '%s\n' "${jobs[@]}" > "$RD/jobs.txt"
run_one() {
  mol=$1; sample=$2; v=$3
  tag="${mol}_${sample/:/-}_${v}"
  scratch=$(mktemp -d /tmp/sgdml-psi4-XXXXXX)
  ( cd "$scratch" && PSI_SCRATCH="$scratch" "$PY" -I "$RD/psi4_protocol.py" "$RD/geometries-tune2.json" "$mol" "$sample" "$v" "$RD/out/$tag.json" ) > "$RD/out/$tag.log" 2>&1
  echo "$tag exit=$? $(date -u +%FT%TZ)" >> "$RD/done.txt"
  rm -rf "$scratch"
}
export -f run_one; export RD PY
printf '%s\n' "${jobs[@]}" | xargs -P 3 -L 1 bash -c 'run_one $0 $1 $2'
echo ALLDONE >> "$RD/done.txt"
