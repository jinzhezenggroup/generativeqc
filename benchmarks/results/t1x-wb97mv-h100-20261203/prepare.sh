#!/bin/sh
# Rebuild from the pinned pilot checkout and a local mirror of named qz outputs.
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
exec "${PYTHON:-python3}" -I -B "$here/tools/prepare_bundle.py" "$@"
