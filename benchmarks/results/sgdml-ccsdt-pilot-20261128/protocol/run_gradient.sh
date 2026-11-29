#!/usr/bin/env bash
# Sequential Psi4 conventional CCSD(T) gradients: run_gradient.sh <mol> <sample> [<sample> ...]
set -uo pipefail
RD=$(cd "$(dirname "$0")" && pwd)
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/issue-3167-20261125/cpu-env-v3/bin/python
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PROTOCOL_THREADS=${PROTOCOL_THREADS:-16} PROTOCOL_MEMORY=${PROTOCOL_MEMORY:-"90 GB"}
mol=$1; shift
for sample in "$@"; do
  tag="${mol}_${sample/:/-}_ae_pk_gradient"
  scratch=$(mktemp -d /tmp/sgdml-psi4g-XXXXXX)
  start=$(date +%s)
  ( cd "$scratch" && PSI_SCRATCH="$scratch" "$PY" -I "$RD/psi4_gradient.py" "$RD/geometries-tune2.json" "$mol" "$sample" "$RD/grad/$tag.json" ) > "$RD/grad/$tag.log" 2>&1
  echo "$tag exit=$? seconds=$(( $(date +%s) - start )) $(date -u +%FT%TZ)" >> "$RD/grad-done.txt"
  rm -rf "$scratch"
done
