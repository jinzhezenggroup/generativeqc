#!/usr/bin/env bash
# Build the CPU test wheel at the same CMake path in the seed and CI producer.
set -euo pipefail

out_dir="${1:?wheel output directory}"
ccache --version
requirements="$(.venv/bin/python - <<'PY'
import tomllib

with open("pyproject.toml", "rb") as handle:
    config = tomllib.load(handle)
print(*config["build-system"]["requires"], sep="\n")
PY
)"
mapfile -t build_requirements <<< "$requirements"
uv pip install --python .venv/bin/python "${build_requirements[@]}"
GENERATIVEQC_ENABLE_CUDA=OFF uv build --wheel --no-build-isolation \
  --python .venv/bin/python --out-dir "$out_dir" -Cbuild-dir=build \
  -Ccmake.define.GENERATIVEQC_COMPILER_CACHE=ccache
