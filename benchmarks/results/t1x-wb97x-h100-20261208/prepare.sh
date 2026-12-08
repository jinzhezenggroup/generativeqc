#!/bin/sh
# Rebuild from the pinned pilot checkouts and a local copy of the run archives (see README.md).
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
exec "${PYTHON:-python3}" -I -B "$here/tools/prepare_bundle.py" "$@"
