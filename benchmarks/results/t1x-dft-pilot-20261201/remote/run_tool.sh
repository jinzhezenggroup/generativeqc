#!/bin/sh
# usage: sh run_tool.sh SCRIPT_NAME ARG...   (analysis scripts under work-v4/stream, paths relative to the project root)
set -eu
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
cd "$R"
script=$1; shift
exec "$HOME/.local/bin/python3.11" -I -c "
import sys, runpy
sys.path.insert(0, '$R/pytools')
sys.path.insert(0, '$R/work-v4/stream')
sys.argv = sys.argv[1:]
runpy.run_path('$R/work-v4/stream/' + sys.argv[0], run_name='__main__')
" "$script" "$@"
