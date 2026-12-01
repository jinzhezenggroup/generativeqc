#!/usr/bin/env bash
# Install a same-run CPU test package. Keep the build paths used by native probes.
set -euo pipefail
shopt -s nullglob

artifact="${1:?same-run package directory}"
wheels=("$artifact"/generativeqc-*.whl)
if (( ${#wheels[@]} != 1 )); then
  echo "::error::Expected one GenerativeQC CPU test wheel in $artifact" >&2
  exit 1
fi
python=.venv/bin/python
uv pip install --python "$python" --no-deps "${wheels[0]}"
mkdir -p build
tar -xzf "$artifact/generated.tar.gz" -C build
# Fail rather than allowing a probe to skip on a truncated artifact.
test -f build/generated/generated_df_exchange_schedule.hpp
test -f build/generated/libxc_semilocal_cpu/generated_libxc_semilocal_registry.hpp
derivative_sources=(build/generated/stationary_cpu_derivatives/*.cpp)
if (( ${#derivative_sources[@]} == 0 )); then
  echo '::error::No generated stationary CPU derivative sources in the test package' >&2
  exit 1
fi

library="$("$python" - <<'PY'
from importlib.metadata import distribution

library = distribution("generativeqc").locate_file("generativeqc/lib/libgenerativeqc.so")
print(library.resolve(strict=True))
PY
)"
test -r "${library%/*}/libgenerativeqc_xtb_openblas_lp64_shim.so"
ln -s "$library" build/libgenerativeqc.so
# The unrepaired CI wheel uses the pinned wheel provider's SONAME. Resolve it
# from this shard's environment, not the producer's absolute build RUNPATH.
provider="$("$python" -c 'import scipy_openblas32; print(scipy_openblas32.get_lib_dir())')"
test -r "$provider/libscipy_openblas.so"
export LD_LIBRARY_PATH="${provider}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cli="$PWD/.venv/bin/generativeqc"
env -u GENERATIVEQC_LIBRARY "$python" -I -c 'from generativeqc import _native; _native.load_library(device="cpu")'
env -u GENERATIVEQC_LIBRARY "$cli" --version
# The LP64 loader finds its isolated shim beside the loaded library's path,
# not the build-directory link (which only supplies the probe layout).
printf 'LD_LIBRARY_PATH=%s\nGENERATIVEQC_LIBRARY=%s\nGENERATIVEQC_CLI=%s\n' \
  "$LD_LIBRARY_PATH" "$library" "$cli" >> "${GITHUB_ENV:?}"
