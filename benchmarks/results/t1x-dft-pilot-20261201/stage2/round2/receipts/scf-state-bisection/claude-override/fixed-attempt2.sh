#!/bin/bash
# Claude: fixed-entry.sh attempt 1 failed its own checksum step (SHA256SUMS lists fixed-entry.sh, which it does not copy).
# Same steps, with the two copied files verified against the listed hashes; no other change.
set -euo pipefail
P=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
SH=$P/stage2/round2/add19-scf-bisection-20261207T151243Z
W=/tmp/gqc-add18-source-matched-m2-20261207T123620Z
python=$P/../h100-portability/20261027-fd06/env/bin/python
local=$W/add19/fixed-attempt2
mkdir "$local"
cp "$SH/fixed-input/"{fixed_density.py,launch_fixed.py,SHA256SUMS} "$local/"
cp -a "$W/add19/cases" "$local/"
cp "$W/add19/"{bse_inputs.py,dft_stream.py} "$local/"
(cd "$local" && grep -E ' (fixed_density|launch_fixed)\.py$' SHA256SUMS | sha256sum --check) > "$SH/receipts/fixed-input-check-attempt2.txt"
start=$(date -u +%FT%TZ)
status=0
"$python" -I -B -u "$local/launch_fixed.py" "$P" "$SH" "$W" > "$SH/receipts/fixed-attempt2.log" 2>&1 || status=$?
printf '%s\t%s\tqb-prod-gpu404\ts2r1-round2-add19-fixed-density-attempt2\t%s\n' "$start" "$(date -u +%FT%TZ)" "$status" | tee -a "$P/wb97x-20261203/windows.txt" > "$SH/receipts/fixed-attempt2.window"
echo "$status" > "$SH/receipts/fixed-attempt2.exit"
