#!/bin/bash
# measure-v1 (pre-registered, README b74d91c9b): primary arm (both engines, GPU4PySCF aligned with the
# labels' VeryTightSCF) then the GPU4PySCF default arm. No post-call residual diagnostics (clean timing).
set -u
W=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/rmd17-pilot-20261129
B=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/gqc-build-854f
IN=/inspire/hdd/global_user/czxs25220150/datasets/rmd17/materialscloud-2020.82/inputs-v1
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
cd $W/stream
sha256sum dft_stream.py run_streams.py gates-measure.json > $W/measure-v1.scripts.sha256
$PY -I run_streams.py $B/campaign-config.json $IN $W/inputs/basis measure 5 $W/stream/gates-measure.json $W/measure-v1-main 1e-12:1e-8 > $W/measure-v1-main.log 2>&1
ENGINES=gpu4pyscf $PY -I run_streams.py $B/campaign-config.json $IN $W/inputs/basis measure 5 $W/stream/gates-measure.json $W/measure-v1-g4pdefault default > $W/measure-v1-g4pdefault.log 2>&1
echo done > $W/measure-v1.done
