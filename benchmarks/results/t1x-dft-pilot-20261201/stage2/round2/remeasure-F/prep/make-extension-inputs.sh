#!/bin/bash
# Addendum 22: write the 48-stream extension inputs with the registered exporter, then check them.
set -euo pipefail
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
K=$R/stage2/round2/remeasure-F
P=$K/prep
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
H5=/inspire/hdd/global_user/czxs25220150/datasets/transition1x/figshare-19614657-v4/Transition1x.h5
OUT=$R/inputs/t1x-v3-extension
test ! -e "$OUT"
{
  date -u +%FT%TZ; hostname
  sha256sum "$P/make_inputs.py" "$K/frozen/manifest-v3.json"
  ls -l "$H5"
} > "$P/extension-inputs-context.txt"
"$PY" -I -B "$P/make_inputs.py" "$H5" "$K/frozen/manifest-v3.json" "$OUT" extension > "$P/extension-inputs-export.log" 2>&1
"$PY" -I -B "$K/frozen/verify-block-inputs.py" "$K/frozen/manifest-v3.json" "$OUT" extension > "$P/extension-inputs-check.json"
(cd "$OUT" && find . -type f | sort | xargs sha256sum) > "$P/extension-inputs.sha256"
chmod -R a-w "$OUT"
date -u +%FT%TZ >> "$P/extension-inputs-context.txt"
echo 0 > "$P/extension-inputs.exit"
