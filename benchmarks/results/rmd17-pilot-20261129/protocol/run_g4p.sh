#!/bin/bash
# Run protocol_g4p.py in the paper reference environment (GPU4PySCF 1.9.0, CuPy 13.4.1).
# Usage: bash run_g4p.sh INPUT_DIR OUTPUT.jsonl N
set -euo pipefail
BASE=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06
REF_SITE=$BASE/../20261030-h100-production-15ab-2241/reference-site
CUDA=/opt/generativeqc-reuse/cuda-12.9
PROVIDER=$BASE/env/lib/python3.11/site-packages/scipy_openblas32/lib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$REF_SITE
export LD_LIBRARY_PATH=$REF_SITE/cutensor/lib:$REF_SITE/gpu4pyscf/lib:$REF_SITE/gpu4pyscf/lib/deps/lib:$PROVIDER:$CUDA/lib64:$CUDA/targets/x86_64-linux/lib
exec "$BASE/env/bin/python" -u "$(dirname "$0")/protocol_g4p.py" "$@"
