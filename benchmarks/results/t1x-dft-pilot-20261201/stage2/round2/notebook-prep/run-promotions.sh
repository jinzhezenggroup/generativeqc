#!/bin/bash
set -euo pipefail
project=$1
shared=$2
bundle=$3
work=$4
node=$5
base=$6
candidate=$7
kind=$8
cutoff=$9
python=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
end=$(date -u -d "$cutoff" +%s)
(( end - $(date -u +%s) >= 2700 ))
mkdir "$work" "$shared"
cp -a "$bundle/." "$work/drivers"
cd "$work/drivers"
sha256sum -c SHA256SUMS
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader > "$shared/placement.txt"
start=$(date -u +%FT%TZ)
finish() {
    rc=$?
    trap - EXIT
    printf '%s\n' "$rc" > "$shared/exit"
    printf '%s\t%s\t%s\ts2r1-round2-qualification-%s\t%s\n' "$start" "$(date -u +%FT%TZ)" \
      "$node" "$kind" "$rc" | tee -a "$project/wb97x-20261203/windows.txt" > "$shared/window"
    if [[ -d "$work/qualification" ]]; then
      (cd "$work/qualification" && find . -type f ! -path '*/cold-cache/*' -print0 |
        tar --null -T - -czf "$shared/raw-qualification.tar.gz")
      sha256sum "$shared/raw-qualification.tar.gz" > "$shared/raw-qualification.sha256"
      if [[ -f "$work/qualification/qualification.json" ]]; then
        cp "$work/qualification/qualification.json" "$shared/"
      fi
    fi
    exit "$rc"
}
trap finish EXIT
cat > "$work/pytest_one.py" <<'PY'
import sys
import pytest
raise SystemExit(pytest.main(sys.argv[1:]))
PY
source_root=$("$python" -B -c 'import sys,json; print(json.load(open(sys.argv[1]))["source"])' "$candidate")
case "$kind" in
  direct-xc)
    test_file=tests/python/test_ks_tile_policy.py
    ;;
  df-exact-lr)
    test_file=tests/python/test_wb97x_lr_response_fallback.py
    ;;
  *) exit 2 ;;
esac
(
    cd "$source_root"
    THREADS=1 GENERATIVEQC_LIBXC_RANGE_FORCE_CUDA=1 \
      "$python" -I -B "$work/drivers/arm_exec.py" "$candidate" gqc "$work/test-cache" \
      "$work/pytest_one.py" -p no:cacheprovider -q -rs "$test_file"
) > "$shared/pytest.log" 2>&1
"$python" -I -B "$work/drivers/qualify-promotions.py" "$project" "$base" "$candidate" "$kind" "$work/qualification" \
    > "$shared/controller.log" 2>&1
