"""Measure TensorIR capture, native JIT and materializing Array API replay."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar
from unittest.mock import patch

import numpy as np
from generativeqc.experimental import array_api as xp
from generativeqc_compiler.common.cpp_adapter import CppCompilerAdapter
from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter
from generativeqc_compiler.common.cuda_target import cuda_target_info
from generativeqc_compiler.tensor import cpu, cuda_plan

if TYPE_CHECKING:
    from collections.abc import Callable

try:
    from benchmarks._retention import raw_output_path
except ModuleNotFoundError:
    from _retention import raw_output_path


_Parameters = ParamSpec("_Parameters")
_Result = TypeVar("_Result")


def _observable(left: Any, right: Any) -> dict[str, Any]:
    joined = xp.concat((left, right), axis=-1)
    return {"norm2": xp.sum(xp.square(joined), axis=-1), "trace": xp.linalg.trace(left)}


def _time_phase(
    function: Callable[_Parameters, _Result], samples: list[int]
) -> Callable[_Parameters, _Result]:
    """Observe the real backend call without adding timers to production replay."""

    def timed(*args: _Parameters.args, **kwargs: _Parameters.kwargs) -> _Result:
        start = time.perf_counter_ns()
        result = function(*args, **kwargs)
        samples.append(time.perf_counter_ns() - start)
        return result

    return timed


def _run(backend: str, arch: str | None, repeats: int) -> dict[str, Any]:
    """Check an independent NumPy value oracle and return raw phase samples."""
    rng = np.random.default_rng(2111)
    left, right = rng.normal(size=(2, 2, 32, 32))
    expected = {
        "norm2": np.sum(left * left, axis=-1) + np.sum(right * right, axis=-1),
        "trace": np.trace(left, axis1=-2, axis2=-1),
    }
    optimizer, adapter = (
        (cpu, CppCompilerAdapter)
        if backend == "cpu"
        else (cuda_plan, CudaCompilerAdapter)
    )
    phases = {
        name: []
        for name in (
            "trace_and_bind",
            "backend_optimize",
            "jit_compile_link",
            "cold_endpoint",
            "prepared_endpoint",
        )
    }
    options = {"cuda_arch": arch} if backend == "cuda" else {}
    with tempfile.TemporaryDirectory(prefix="gqc-array-api-timing-") as cache:
        # Trace in a different owner so the cold endpoint still includes tracing.
        probe = xp.compile(_observable, backend=backend, **options)
        try:
            program = _time_phase(probe.lower, phases["trace_and_bind"])(left, right)
        finally:
            probe.close()
        compiled = xp.compile(_observable, backend=backend, cache=cache, **options)
        try:
            with (
                patch.object(
                    optimizer,
                    "prepare_for_backend",
                    _time_phase(
                        optimizer.prepare_for_backend, phases["backend_optimize"]
                    ),
                ),
                patch.object(
                    adapter,
                    "compile_shared",
                    _time_phase(adapter.compile_shared, phases["jit_compile_link"]),
                ),
            ):
                cold = _time_phase(compiled, phases["cold_endpoint"])(left, right)
            if not phases["jit_compile_link"] or not phases["backend_optimize"]:
                raise RuntimeError(
                    "cold run did not observe native optimization and JIT"
                )
            replay = _time_phase(compiled, phases["prepared_endpoint"])
            for _ in range(repeats):
                prepared = replay(left, right)
                for name, value in expected.items():
                    np.testing.assert_allclose(
                        prepared[name], value, rtol=1e-13, atol=1e-13
                    )
            for name, value in expected.items():
                np.testing.assert_allclose(cold[name], value, rtol=1e-13, atol=1e-13)
            info = compiled.compilation_info()
            if info["specializations"] != 1 or info["native_executables"] != 1:
                raise RuntimeError(
                    "prepared replay did not retain one native specialization"
                )
        finally:
            compiled.close()

    if backend == "cpu":
        _, _, resources, _ = cpu.describe_cpu_compilation(program)
        work = {"cpu_scalar_work": resources["scalar_work"]}
    else:
        plan = cuda_plan.plan_cuda(program, cuda_target_info(arch))
        work = {
            "cuda_estimated_flops": plan.estimated_flops,
            "cuda_step_output_elements": sum(
                step.node.spec.size for step in plan.steps
            ),
        }
    return {
        "backend": backend,
        "cuda_arch": arch,
        "input_shape": list(left.shape),
        "dtype": str(left.dtype),
        "logical_hash": program.logical_hash,
        "work": work,
        "samples_ns": phases,
    }


def main() -> None:
    """Run a single artifact-cold endpoint and repeated in-owner executions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cuda-arch", help="required explicit target for CUDA")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=raw_output_path)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 100:
        parser.error("--repeats must lie in [1, 100]")
    if args.backend == "cuda" and (
        not args.cuda_arch
        or not os.environ.get("SLURM_JOB_ID")
        or os.environ.get("SLURMD_NODENAME")
        not in {
            f"{prefix}{number}" for prefix in ("n", "node") for number in range(1, 6)
        }
    ):
        parser.error(
            "CUDA requires an explicit target and a finite srun GPU allocation"
        )
    root = Path(__file__).resolve().parents[1]

    def git(*git_args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(root), *git_args], text=True, timeout=10
        ).strip()

    result = {
        "schema": "generativeqc.array-api.tensor-endpoint.v1",
        "source_revision": git("rev-parse", "HEAD"),
        "source_dirty": bool(git("status", "--porcelain")),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "host": platform.node(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "cold_scope": "empty TensorIR artifact cache; configured compiler cache retained",
        "aot_scope": "not applicable: this endpoint only builds by JIT",
        **_run(args.backend, args.cuda_arch, args.repeats),
    }
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.write_text(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
