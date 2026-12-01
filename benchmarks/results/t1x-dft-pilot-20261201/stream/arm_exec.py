"""Run one script under an engine arm's interpreter and environment.

Usage: python -I arm_exec.py CAMPAIGN_CONFIG.json {gqc,gpu4pyscf} CACHE_DIR SCRIPT [ARG ...]

The environment is the build's campaign-config.json (shared settings plus the
arm's library paths). CACHE_DIR receives the CuPy kernel cache and, for
GenerativeQC, the runtime and JIT caches; give a fresh directory for a cold
process. THREADS=<n> overrides the single math thread for CPU-only arms.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main() -> None:
    config_path, arm, cache, script, *args = sys.argv[1:]
    config = json.loads(Path(config_path).read_text())
    env = {**os.environ, **config["environment"], **config["arm_environment"][arm]}
    cache_dir = Path(cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    env["CUPY_CACHE_DIR"] = str(cache_dir / "cupy")
    if arm == "gqc":
        env["GENERATIVEQC_STATIONARY_CACHE"] = str(cache_dir / "runtime")
        env["GENERATIVEQC_JIT_SCCACHE_ROOT"] = str(cache_dir / "jit-owners")
    threads = os.environ.get("THREADS")
    if threads:
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[key] = threads
    interpreter = config["interpreters"][arm]
    os.execve(interpreter, [interpreter, "-B", "-u", script, *args], env)


if __name__ == "__main__":
    main()
