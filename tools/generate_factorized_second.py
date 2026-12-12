"""Build-only CPU factorized ERI value, first, mixed and matrix libraries."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT)]

from generativeqc_compiler.integral.factorized_matrix import emit_factorized_matrix_cpu
from generativeqc_compiler.integral.factorized_second import emit_factorized_second

from tools.generate_df_kernels import write_if_changed


def emit_first_cpu_source() -> str:
    """Bind canonical value/gradient lowering without selecting by numeric motion.

    The consumer requests this operation only when it needs no mixed integral
    field. It still receives every independent mathematical-center gradient.
    Keep this specialization in its own translation unit, not a second algebra.
    """
    return (
        emit_factorized_second(backend="cpu", output="first")
        + r"""
#include "integrals/host_factorized_primitives.hpp"

namespace generativeqc::integrals {
bool full_range_primitive_first_cpu(const unsigned* angular, unsigned component,
                                    const double* record, double* output) {
  const double direction[12]{};
  return scf::factorized_second::primitive(0, 0, angular, component, record, direction, output);
}
}  // namespace generativeqc::integrals
"""
    )


def emit_value_cpu_source() -> str:
    """Expose canonical primal algebra without calculating independent partials."""
    return (
        emit_factorized_second(backend="cpu", output="value")
        + r"""
#include "integrals/host_factorized_primitives.hpp"

namespace generativeqc::integrals {
bool full_range_primitive_value_cpu(const unsigned* angular, unsigned component,
                                    const double* record, double* output) {
  const double direction[12]{};
  return scf::factorized_second::primitive(0, 0, angular, component, record, direction, output);
}
}  // namespace generativeqc::integrals
"""
    )


def _emit_factorized_task(kind: str) -> str:
    """Top-level picklable emitter for parallel factorized CPU codegen."""
    if kind == "full":
        return emit_factorized_second(backend="cpu", output="full")
    if kind == "first":
        return emit_first_cpu_source()
    if kind == "matrix":
        return emit_factorized_matrix_cpu()
    raise ValueError(f"unknown factorized emission task {kind!r}")


def _worker_count(task_count: int) -> int:
    override = os.environ.get("GENERATIVEQC_CODEGEN_WORKERS")
    if override is not None:
        try:
            requested = int(override)
        except ValueError:
            requested = 1
        return max(1, min(requested, task_count))
    return max(1, min(os.cpu_count() or 1, task_count))


def main() -> None:
    """Lower canonical factor mathematics without a runtime or reference load."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--first-output", required=True, type=Path)
    parser.add_argument("--value-output", required=True, type=Path)
    parser.add_argument("--matrix-output", required=True, type=Path)
    arguments = parser.parse_args()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.first_output.parent.mkdir(parents=True, exist_ok=True)
    arguments.value_output.parent.mkdir(parents=True, exist_ok=True)
    arguments.matrix_output.parent.mkdir(parents=True, exist_ok=True)

    # Run the lightweight value emitter in-process first so parent sys.modules
    # captures any transitive dependencies for Ninja depfile tracking.
    value_source = emit_value_cpu_source()
    parallel_tasks = ("full", "first", "matrix")
    workers = _worker_count(len(parallel_tasks))
    if workers > 1:
        try:
            start_method = (
                "forkserver"
                if "forkserver" in multiprocessing.get_all_start_methods()
                else "spawn"
            )
            mp_ctx = multiprocessing.get_context(start_method)
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
                full_source, first_source, matrix_source = pool.map(
                    _emit_factorized_task, parallel_tasks
                )
        except (OSError, PermissionError):
            full_source, first_source, matrix_source = (
                _emit_factorized_task(kind) for kind in parallel_tasks
            )
    else:
        full_source, first_source, matrix_source = (
            _emit_factorized_task(kind) for kind in parallel_tasks
        )
    write_if_changed(arguments.output, full_source)
    write_if_changed(arguments.first_output, first_source)
    write_if_changed(arguments.value_output, value_source)
    write_if_changed(arguments.matrix_output, matrix_source)


if __name__ == "__main__":
    main()
