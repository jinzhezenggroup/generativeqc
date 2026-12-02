#!/bin/sh
set -eu
B=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
socket_dir=$(mktemp -d /tmp/t1x-sccache.XXXXXXXX)
trap 'rm -f "$socket_dir/s"; rmdir "$socket_dir"' 0
export SCCACHE_SERVER_UDS=$socket_dir/s
code=0
"$PY" -I -B -u "$B/build_task.py" || code=$?
printf '%s\n' "$code" > "$B/build-notebook.exit"
exit "$code"
