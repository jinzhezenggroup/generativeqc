#!/bin/bash
# tune-v2: achieved-convergence evidence on the tune block (residuals recorded after each timed call).
set -u
W=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/rmd17-pilot-20261129
B=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/gqc-build-854f
IN=/inspire/hdd/global_user/czxs25220150/datasets/rmd17/materialscloud-2020.82/inputs-v1
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
cd $W/stream
RESIDUALS=1 $PY -I run_streams.py $B/campaign-config.json $IN $W/inputs/basis tune 5 $W/stream/gates-tune.json $W/tune-v2-main 1e-12:1e-8 > $W/tune-v2-main.log 2>&1
RESIDUALS=1 ENGINES=gpu4pyscf $PY -I run_streams.py $B/campaign-config.json $IN $W/inputs/basis tune 5 $W/stream/gates-tune.json $W/tune-v2-g4pdefault default > $W/tune-v2-g4pdefault.log 2>&1
RESIDUALS=1 ENGINES=gpu4pyscf $PY -I run_streams.py $B/campaign-config.json $W/inputs-tuneref $W/inputs/basis tuneref 5 $W/stream/gates-tune.json $W/tune-v2-ref 1e-13:1e-9 > $W/tune-v2-ref.log 2>&1
echo done > $W/tune-v2.done
