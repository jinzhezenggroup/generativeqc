#!/bin/sh
# H100 notebook diag 12: diag 10 repeated on #3461 candidate 2 (small nonlocal SCF tile, build 5088c78)
# to count XC tile launches with the automatic 1024-point tile; same stream, settings and trace as diag 10.
# Stream C6H12O/rxn5941 from t1x-v3-short (warm-up + 3 structures),
# energy-only, one thread, empty caches, VV10 grid level 3, XC level 3 and 5, DF and Direct.
# GENERATIVEQC_DF_TRACE writes JSONL component records (ks_begin / ks_iteration / cuda_ks_xc_shared /
# ks_finish). Attribution only: traced runs are not clean endpoint timings.
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
B=$R/build-5088c78; C=$R/runs/ab3461/config-C.json
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
W=$R/work-v7/stream; IN=$R/inputs/t1x-v3-short; BS=$R/inputs/basis
O=$R/runs/diag12
S=C6H12O/rxn5941; N=C6H12O__rxn5941
mkdir "$O" || exit 3
cd "$B/source" || exit 1
date -u +%FT%TZ > "$O/started"
unset GENERATIVEQC_DF_PROGRESS_TRACE GENERATIVEQC_DF_HOST_TRACE GENERATIVEQC_VV10_FROZEN_POTENTIAL_SEED GENERATIVEQC_VV10_NATIVE_SEED
for jk in df direct; do
  for L in 3 5; do
    label=gqc-$jk-L$L
    "$PY" -I - "$C" "$O/$label.config.json" "$O/$label.trace.jsonl" <<'EOF'
import json, sys
config = json.load(open(sys.argv[1]))
config["arm_environment"]["gqc"]["GENERATIVEQC_PROFILE"] = "off"
config["arm_environment"]["gqc"]["GENERATIVEQC_DF_TRACE"] = sys.argv[3]
json.dump(config, open(sys.argv[2], "x"), indent=1)
EOF
    env THREADS=1 "$PY" -I "$W/arm_exec.py" "$O/$label.config.json" gqc "$O/$label-cache" "$W/dft_stream.py" \
      --engine gqc --jk "$jk" --method wb97mv --stream "$S" --geometries "$IN/geometries.json" \
      --ids "$IN/ids/$N.txt" --orbital-basis "$BS/bse-6-31g_st_-v1.json.xz" \
      --aux-basis "$BS/bse-def2-universal-jkfit-v1.json.xz" --grid-level "$L" --nlc-grid-level 3 \
      --gates "$W/gates-tune.json" --out "$O/$label" --energy-only --warmup > "$O/$label.log" 2>&1
    echo $? > "$O/$label.exit"
  done
done
date -u +%FT%TZ > "$O/finished"
