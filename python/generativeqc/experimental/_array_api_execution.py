"""Explicit native executors for public Array API TensorIR programs.

This is runtime orchestration, not a second IR or code generator. Native
programs and derivative programs use the same compiler-owned lowering paths.
CUDA's host staging is explicit in the selected backend; it never falls back
to reference execution when a device, compiler, or resource budget is missing.
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from threading import RLock
from typing import Any


class _Executor:
    def __init__(self, backend: str, options: dict[str, Any]) -> None:
        from generativeqc_compiler.tensor.types import checked_size

        allowed = {
            "cache",
            "max_bytes",
            "max_work",
            "max_nodes",
            "compile_timeout",
            "cuda_arch",
            "device",
        }
        if set(options) - allowed:
            raise TypeError("unknown native compilation options")
        options = {
            "cache": None,
            "max_bytes": 64 * 1024 * 1024,
            "max_work": 100_000_000,
            "max_nodes": 4096,
            "compile_timeout": 300.0,
            "cuda_arch": None,
            "device": 0,
            **options,
        }
        for name in ("max_bytes", "max_work", "max_nodes", "device"):
            checked_size(options[name], name)
        if options["max_nodes"] == 0:
            raise ValueError("max_nodes must be positive")
        timeout = options["compile_timeout"]
        if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("compile_timeout must be finite and positive")
        self.backend = backend
        self.options = options
        self.executables: dict[str, Any] = {}
        self.lock = RLock()
        self.closed = False
        from ._array_api_molecular import _MolecularRuntime

        self.molecular = _MolecularRuntime()

    def _build(self, program: Any) -> Any:
        cache = self.options["cache"]
        if cache is None:
            # Follow the XDG Base Directory Specification: ignore empty or
            # relative XDG_CACHE_HOME rather than caching inside cwd.
            xdg = os.environ.get("XDG_CACHE_HOME", "")
            xdg_path = Path(xdg)
            base = (
                xdg_path if xdg and xdg_path.is_absolute() else Path.home() / ".cache"
            )
            cache = base / "generativeqc" / "array-api"
        cache = Path(cache) / self.backend
        if self.backend == "cpu":
            from generativeqc_compiler.common.cpp_adapter import CppCompilerAdapter
            from generativeqc_compiler.tensor.cpu import NativeTensorProgram

            return NativeTensorProgram(
                program,
                compiler=lambda: CppCompilerAdapter(
                    Path(os.environ.get("CXX", "c++")),
                    compile_timeout=self.options["compile_timeout"],
                ),
                cache=cache,
                max_bytes=self.options["max_bytes"],
                max_work=self.options["max_work"],
                max_nodes=self.options["max_nodes"],
            )
        from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter
        from generativeqc_compiler.common.cuda_target import cuda_target_info
        from generativeqc_compiler.tensor.cuda_execute import PreparedCuda, compile_cuda
        from generativeqc_compiler.tensor.cuda_plan import plan_cuda

        from generativeqc.profiles import find_nvcc

        architecture = self.options["cuda_arch"]
        if architecture is None:
            from generativeqc_compiler.tensor.cuda_dtype import program_precision
            from generativeqc_compiler.tensor.optimize import prepare_for_backend

            from generativeqc._cuda_device import device_architecture

            # Reject architecture-independent unsupported IR before touching a
            # driver. Keep the original program for the authoritative plan below
            # so discovery does not change optimization or precision semantics.
            has_boolean = any(
                node.spec.dtype == "bool" or node.op == "where"
                for node in program.live_nodes
            )
            prepared = prepare_for_backend(
                program,
                "cuda",
                allow_cuda_boolean=has_boolean,
                allow_cuda_where=has_boolean,
            )
            program_precision(prepared)
            if len(prepared.live_nodes) > self.options["max_nodes"]:
                raise ValueError("CUDA program exceeds node budget")
            architecture = device_architecture(self.options["device"])
        # An explicit target keeps planning independent of a device. Automatic
        # selection queries only device identity, without creating a context or
        # allocating buffers; preparation still checks the executing device.
        target = cuda_target_info(architecture)
        plan = plan_cuda(program, target, max_bytes=self.options["max_bytes"])
        if len(plan.program.live_nodes) > self.options["max_nodes"]:
            raise ValueError("CUDA program exceeds node budget")
        # CUDA's planner owns semantic work counts, including contractions.
        work = plan.estimated_flops + sum(step.node.spec.size for step in plan.steps)
        if work > self.options["max_work"]:
            raise ValueError("CUDA program exceeds work budget")
        nvcc = find_nvcc()
        if nvcc is None:
            raise RuntimeError("backend='cuda' requires an available NVCC toolchain")
        compiler = CudaCompilerAdapter(
            nvcc, target, compile_timeout=self.options["compile_timeout"]
        )
        # Tensor-only execution does not load the chemistry library, whose
        # loader normally preloads optional CUDA providers. Apply the same
        # configured-prefix discovery before dlopen of this independent JIT DSO.
        from generativeqc._cuda_runtime import preload_cuda_runtime_libraries

        preload_cuda_runtime_libraries()
        return PreparedCuda(
            plan, compile_cuda(plan, compiler, cache), device=self.options["device"]
        )

    def execute(self, program: Any, feeds: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.closed:
                raise RuntimeError("compiled function is closed")
            profiling = self.molecular.profile_enabled and bool(self.molecular.sources)
            mark = time.perf_counter_ns() if profiling else 0
            program = self.molecular.bind_snapshots(program)
            if profiling:
                self.molecular.record_profile(
                    "tensor_snapshot_binding", time.perf_counter_ns() - mark
                )
            if self.backend == "reference":
                from generativeqc_compiler.tensor.interpreter import execute

                return execute(
                    program, feeds, max_bytes=self.options["max_bytes"]
                ).outputs
            mark = time.perf_counter_ns() if profiling else 0
            executable = self.executables.get(program.logical_hash)
            if executable is None:
                executable = self._build(program)
                self.executables[program.logical_hash] = executable
                if profiling:
                    self.molecular.record_profile(
                        "tensor_build_cold", time.perf_counter_ns() - mark
                    )
            mark = time.perf_counter_ns() if profiling else 0
            self.molecular.materialize(self, program, feeds)
            if profiling:
                self.molecular.record_profile(
                    "molecular_dispatch", time.perf_counter_ns() - mark
                )
            mark = time.perf_counter_ns() if profiling else 0
            result = executable.execute(feeds)
            if profiling:
                self.molecular.record_profile(
                    "tensor_execute", time.perf_counter_ns() - mark
                )
            return result if self.backend == "cpu" else result.outputs

    def close(self) -> None:
        with self.lock:
            self.molecular.close()
            for executable in self.executables.values():
                if self.backend == "cuda":
                    executable.close()
            self.executables.clear()
            self.closed = True
