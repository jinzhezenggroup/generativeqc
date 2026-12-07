#!/bin/bash
# usage: run.sh VARIANT ARMS LEVELS KEY=VALUE...
SH=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/stage2/round2/add19-scf-bisection-20261207T151243Z
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
while ! grep -q -E "fixed-entry exit|fixed not run" $SH/receipts/fixed-entry.log 2>/dev/null; do sleep 20; done
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || { echo "GPU busy"; exit 3; }
cd /inspire/hdd/project/cq-scientific-cooperation-zone/czxs25220150
variant=$1; shift
$PY -I -B -u $SH/claude-override/override.py "$variant" "$@" > $SH/claude-override/$variant.log 2>&1
echo "override exit $?" >> $SH/claude-override/$variant.log
