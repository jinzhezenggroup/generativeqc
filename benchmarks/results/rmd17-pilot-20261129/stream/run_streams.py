"""Run dft_stream.py for every molecule and both engines on one GPU, sequentially.

One fresh process per (molecule, engine). Engine order alternates by molecule
index so neither engine always runs first. Each GenerativeQC process gets fresh
empty runtime and JIT cache directories under its output directory, so its end-to-end
time includes any runtime compilation. The verified build is reused read-only.

Usage: python -I run_streams.py CAMPAIGN_CONFIG.json INPUT_DIR BASIS_DIR BLOCK GRID_LEVEL GATES.json OUT_ROOT G4P_CONV [MOLECULE ...]

G4P_CONV is 'default' or 'CONV_TOL:CONV_TOL_GRAD' for the GPU4PySCF arm.
ENGINES may restrict the arms, e.g. ENGINES=gpu4pyscf.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MOLECULES = ("aspirin", "azobenzene", "benzene", "ethanol", "malonaldehyde",
             "naphthalene", "paracetamol", "salicylic", "toluene", "uracil")


def main() -> int:
    config_path, inputs, basis, block, grid, gates, out_root, g4p_conv, *selected = sys.argv[1:]
    arms = tuple(os.environ.get("ENGINES", "gqc,gpu4pyscf").split(","))
    config = json.loads(Path(config_path).read_text())
    inputs, basis, out_root = Path(inputs), Path(basis), Path(out_root)
    out_root.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, molecule in enumerate(selected or MOLECULES):
        engines = ("gqc", "gpu4pyscf") if index % 2 == 0 else ("gpu4pyscf", "gqc")
        engines = tuple(e for e in engines if e in arms)
        for engine in engines:
            out = out_root / f"{molecule}-{engine}"
            env = {**os.environ, **config["environment"], **config["arm_environment"][engine]}
            # Both engines start from cold, empty per-process kernel caches.
            env["CUPY_CACHE_DIR"] = str(out) + "-cupy-cache"
            if engine == "gqc":
                env["GENERATIVEQC_STATIONARY_CACHE"] = str(out) + "-runtime-cache"
                env["GENERATIVEQC_JIT_SCCACHE_ROOT"] = str(out) + "-jit-owners"
            argv = [config["interpreters"][engine], "-B", "-u", str(HERE / "dft_stream.py"),
                    "--engine", engine, "--geometries", str(inputs / "geometries.json"),
                    "--molecule", molecule, "--ids", str(inputs / f"{molecule}-{block}.txt"),
                    "--orbital-basis", str(basis / "bse-def2-svp-v1.json.xz"),
                    "--aux-basis", str(basis / "bse-def2-universal-jfit-v1.json.xz"),
                    "--grid-level", grid, "--gates", gates, "--out", str(out), "--repeat-first"]
            if engine == "gpu4pyscf" and g4p_conv != "default":
                tol, grad = g4p_conv.split(":")
                argv += ["--g4p-conv-tol", tol, "--g4p-conv-tol-grad", grad]
            if os.environ.get("RESIDUALS") == "1":
                argv.append("--residuals")
            tick = time.time()
            with open(str(out) + ".log", "x") as log:
                code = subprocess.call(argv, env=env, cwd=config["source"], stdout=log,
                                       stderr=subprocess.STDOUT)
            rows.append({"molecule": molecule, "engine": engine, "returncode": code,
                         "wall_seconds": time.time() - tick, "start_unix": tick})
            (out_root / "runs.json").write_text(json.dumps(rows, indent=1) + "\n")
            print("RUN", json.dumps(rows[-1]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
