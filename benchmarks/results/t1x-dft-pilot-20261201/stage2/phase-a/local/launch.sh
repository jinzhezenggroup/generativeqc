#!/bin/zsh
set -euo pipefail
Q=${0:A:h}
P=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/stage2/phase-a
phase=$1
nb=gqc-dft-t1x-wb97x-1203
space=分布式训练空间
insp() { inspire --no-env-file --account default "$@" 2>&1 | grep -v InspireSkill | grep -v -i token; }
date -u +%FT%TZ > "$Q/$phase-placement.txt"
jobs=$(insp job list --workspace "$space" --status RUNNING --keyword t1x)
printf '%s\n' "$jobs" | tee -a "$Q/$phase-placement.txt"
placement=$(insp notebook status "$nb" --workspace "$space")
printf '%s\n' "$placement" | tee -a "$Q/$phase-placement.txt"
printf '%s\n' "$placement" | grep -q '^Status: RUNNING'
node=$(printf '%s\n' "$placement" | awk '/^Node: / {print $2}')
case "$node" in
  qb-prod-gpu[0-9]*) ;;
  *) exit 2 ;;
esac
[[ "$jobs" = 'No jobs found.' ]]
insp notebook exec "$nb" --workspace "$space" --timeout 30 \
  "set -eu; test -r '$P/cases.json.gz'; test -r '$P/gpu-next.sh'; test ! -e '$P/$phase.started'; test -z \"\$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader)\"; cp '$P/gpu-next.sh' '/tmp/gqc-s2r1-${phase}.sh'; bash -n '/tmp/gqc-s2r1-${phase}.sh'; nohup bash '/tmp/gqc-s2r1-${phase}.sh' '$node' '$phase' > /tmp/gqc-s2r1-$phase.driver 2>&1 < /dev/null & echo PID=\$!"
