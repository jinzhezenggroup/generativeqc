set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)

export CCACHE_DIR="${CCACHE_DIR:-$project_dir/build/ccache}"
bash "$project_dir/python/ci/install-ccache.sh"
ccache --show-stats --verbose

# Optional trusted snapshot provenance. Record the tools actually selected by
# the container; an incompatible/missing receipt only disables publication.
if [[ -n "${GQC_WHEEL_SNAPSHOT_ID:-}" ]]; then
  python "$project_dir/tools/ci_cpu_ccache_snapshot.py" record_wheel_toolchain \
    --profile wheel || echo "::notice::Wheel snapshot toolchain receipt unavailable"
fi

# ZIP validation/hashing is native runtime work; wheel repair retains its DSOs.
# These host libraries come from AlmaLinux. CUDA is already in the pinned
# manylinux image; refreshing its separate repository can fail on stale NVIDIA
# metadata even though this transaction needs no CUDA packages. Keep this
# exclusion local to the install so subsequent toolkit operations are unchanged.
dnf --disablerepo='cuda*' install -y openssl-devel libarchive-devel

# Optional binary-size optimization: install nvprune so CMake prunes resolved
# relocatable device ELF images from device-linked static archives. Skip this
# completely on CPU-only wheel builds, and never let transient NVIDIA
# repository metadata failures block a CUDA wheel build.
enable_cuda="${GENERATIVEQC_ENABLE_CUDA:-ON}"
if [[ "${enable_cuda,,}" != "off" && "${enable_cuda,,}" != "0" && "${enable_cuda,,}" != "false" && "${enable_cuda,,}" != "no" ]]; then
  if ! command -v nvprune >/dev/null 2>&1 && [[ ! -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvprune" ]]; then
    dnf install -y cuda-nvprune-12-9 || \
      echo "::notice::Optional cuda-nvprune-12-9 unavailable; retaining unpruned CUDA archives"
  fi
fi

# Keep the reviewed LP64 provider alive beyond PEP 517's temporary build
# environment. auditwheel must resolve the shim's DT_NEEDED edge during repair.
provider_env="$project_dir/build/wheel-openblas-provider"
rm -rf "$provider_env"
python -m venv "$provider_env"
"$provider_env/bin/python" -m pip install --disable-pip-version-check --no-deps   "scipy-openblas32==0.3.34.0.0"

"$provider_env/bin/python"   "$project_dir/tools/xtb/resolve-openblas-wheel.py"   --manifest   "$project_dir/tools/xtb/scipy_openblas32_manifest.json"   >/dev/null
