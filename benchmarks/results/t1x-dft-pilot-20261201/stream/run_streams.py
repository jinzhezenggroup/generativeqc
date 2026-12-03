"""Run dft_stream.py for every stream of a block and every requested arm on one GPU, sequentially.

Adapted from benchmarks/results/rmd17-pilot-20261129/stream/run_streams.py
(042126b5f). One fresh process per (stream, arm). An arm is
``ENGINE:JK[:energy]``, for example ``gqc:direct`` or ``gpu4pyscf:df:energy``.
The arm order rotates with the stream index so no arm always runs first.
Every process gets fresh empty CuPy, runtime and JIT cache directories under
its output directory, so its end-to-end time includes any runtime
compilation. The verified build is reused read-only.

Usage: python -I run_streams.py CAMPAIGN_CONFIG.json INPUT_DIR BASIS_DIR BLOCK METHOD GRID_LEVEL \
           GATES.json OUT_ROOT G4P_CONV ARM[,ARM...] [STREAM ...]

G4P_CONV is 'default' or 'CONV_TOL:CONV_TOL_GRAD' for the GPU4PySCF arms.
GQC_CONV=<energy_tolerance>:<density_tolerance> tightens the GenerativeQC arms (tune reference only).
RESIDUALS=1 adds the post-call GPU4PySCF residual diagnostics (tune only).
NLC_GRID=<level> sets an explicit VV10 grid level for methods with VV10.
WARMUP=1 computes each stream's uncounted warm-up structure first (measure).
THREADS=<n> replaces the single math thread for every arm (thread check only).
STEP_SAMPLER=1 admits an output root already containing the chain's nvidia-smi.csv.
CACHE_ROOT=<dir> keeps one persistent cache directory per arm across streams,
so every process after the first of an arm starts with warm kernel caches.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORBITAL = "bse-6-31g_st_-v1.json.xz"
AUXILIARY = "bse-def2-universal-jkfit-v1.json.xz"


def main() -> int:
    (config_path, inputs, basis, block, method, grid, gates, out_root, g4p_conv, arm_list,
     *selected) = sys.argv[1:]
    arms = arm_list.split(",")
    config = json.loads(Path(config_path).read_text())
    inputs, basis, out_root = Path(inputs), Path(basis), Path(out_root)
    if os.environ.get("STEP_SAMPLER") == "1":
        if not out_root.is_dir() or {path.name for path in out_root.iterdir()} != {"nvidia-smi.csv"}:
            raise ValueError(f"expected a new step output directory with only nvidia-smi.csv: {out_root}")
    else:
        out_root.mkdir(parents=True, exist_ok=False)
    streams = selected or (inputs / f"{block}-streams.txt").read_text().split()
    rows = []
    for index, stream in enumerate(streams):
        shift = index % len(arms)
        for arm in arms[shift:] + arms[:shift]:
            engine, jk, *flags = arm.split(":")
            name = stream.replace("/", "__")
            out = out_root / f"{name}--{arm.replace(':', '-')}"
            env = {**os.environ, **config["environment"], **config["arm_environment"][engine]}
            if os.environ.get("THREADS"):
                for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                    env[key] = os.environ["THREADS"]
            # Every arm starts from cold, empty per-process kernel caches, unless
            # CACHE_ROOT asks for one persistent cache per arm (warm-cache start-up runs).
            cache = (str(Path(os.environ["CACHE_ROOT"]) / arm.replace(":", "-")) if os.environ.get("CACHE_ROOT")
                     else str(out))
            env["CUPY_CACHE_DIR"] = cache + "-cupy-cache"
            if engine == "gqc":
                env["GENERATIVEQC_STATIONARY_CACHE"] = cache + "-runtime-cache"
                env["GENERATIVEQC_JIT_SCCACHE_ROOT"] = cache + "-jit-owners"
            argv = [config["interpreters"][engine], "-B", "-u", str(HERE / "dft_stream.py"),
                    "--engine", engine, "--method", method, "--jk", jk,
                    "--geometries", str(inputs / "geometries.json"), "--stream", stream,
                    "--ids", str(inputs / "ids" / f"{name}.txt"),
                    "--orbital-basis", str(basis / ORBITAL), "--aux-basis", str(basis / AUXILIARY),
                    "--grid-level", grid, "--gates", gates, "--out", str(out), "--repeat-first"]
            if method == "wb97mv" and os.environ.get("NLC_GRID"):
                argv += ["--nlc-grid-level", os.environ["NLC_GRID"]]
            if "energy" in flags:
                argv.append("--energy-only")
            if engine == "gpu4pyscf" and g4p_conv != "default":
                tol, grad = g4p_conv.split(":")
                argv += ["--g4p-conv-tol", tol, "--g4p-conv-tol-grad", grad]
            if engine == "gqc" and os.environ.get("GQC_CONV"):
                tol, density = os.environ["GQC_CONV"].split(":")
                argv += ["--gqc-energy-tolerance", tol, "--gqc-density-tolerance", density]
            if os.environ.get("RESIDUALS") == "1":
                argv.append("--residuals")
            if os.environ.get("WARMUP") == "1":
                argv.append("--warmup")
            tick = time.time()
            with open(str(out) + ".log", "x") as log:
                code = subprocess.call(argv, env=env, cwd=config["source"], stdout=log,
                                       stderr=subprocess.STDOUT)
            rows.append({"stream": stream, "arm": arm, "returncode": code,
                         "wall_seconds": time.time() - tick, "start_unix": tick,
                         "cache": "persistent" if os.environ.get("CACHE_ROOT") else "empty",
                         "arm_process_index": sum(1 for r in rows if r["arm"] == arm)})
            (out_root / "runs.json").write_text(json.dumps(rows, indent=1) + "\n")
            print("RUN", json.dumps(rows[-1]), flush=True)
    return int(any(row["returncode"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
