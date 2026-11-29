#!/usr/bin/env bash
# One Psi4 DFOCC stream per HPC allocation: cpu-run.sh <chunk> <molecule> <ids-file>
set -euo pipefail
RD=$(cd "$(dirname "$0")" && pwd)
chunk=$1; mol=$2; ids=$3
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/issue-3167-20261125/cpu-env-v3/bin/python
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$RD/logs"
scratch=$(mktemp -d /tmp/sgdml-dfocc-XXXXXX)
export PSI_SCRATCH="$scratch"
{ echo "START $(date -u +%FT%TZ) host=$(hostname) cpus=$(nproc) cgroup_cpu=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null) slurm_cpus=${SLURM_CPUS_PER_TASK:-}"; } > "$RD/logs/$chunk.log"
cd "$scratch"
set +e
"$PY" -B -u -I "$RD/psi4_dfocc_stream.py" --geometries "$RD/geometries.json" --molecule "$mol" \
  --ids "$RD/ids/$ids" --threads 8 --memory-gib 24 --expected-cpu 9462 --out "$RD/out/$chunk" >> "$RD/logs/$chunk.log" 2>&1
status=$?
set -e
echo "EXIT $status $(date -u +%FT%TZ)" >> "$RD/logs/$chunk.log"
rm -rf "$scratch"
exit $status
