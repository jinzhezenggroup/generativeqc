#!/bin/sh
# usage: sh run_protocol_analyze.sh OUTPUT_NAME   (core + extra GPU4PySCF wB97X variants against labels and against sph-direct-l3)
set -eu
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
cd "$R"
exec "$HOME/.local/bin/python3.11" -I -c "
import sys, runpy
sys.path.insert(0, '$R/pytools')
sys.argv = ['protocol_analyze.py', 'inputs/t1x-v3/labels.json', 'runs/protocol2/protocol-g4p-core.jsonl,runs/protocol3/protocol-g4p-extra.jsonl', 'analysis/$1', 'sph-direct-l3', 'inputs/t1x-v3/geometries.json']
runpy.run_path('$R/work-v3/protocol/protocol_analyze.py', run_name='__main__')
"
