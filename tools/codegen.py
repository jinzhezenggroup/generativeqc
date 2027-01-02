"""Unified build-time codegen dispatcher for compiler-owned native sources.

Consolidates thin single-target emitter scripts under ``tools/`` into a single
deterministic CLI while preserving narrow Ninja/CMake depfile tracking via lazy
per-target imports. Works in isolated Python mode (``python -I -S``) from any
working directory without importing runtime packages, PySCF, Torch, or CuPy.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

ROOT = Path(__file__).resolve().parents[1]
_PYTHON_ROOT = str(ROOT / "python")
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

import generativeqc_compiler  # noqa: F401


def _write_if_changed(path: Path, content: str) -> None:
    """Write UTF-8 text only when missing or changed to preserve build caching."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return
    path.write_text(content, encoding="utf-8")


def _load_attr(module_name: str, attr_path: str) -> Callable[[], object]:
    """Lazily resolve ``module:attr[.subattr]`` so depfiles stay target-scoped."""
    obj: object = importlib.import_module(module_name)
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"{module_name}:{attr_path} is not callable")
    return obj


# Single-file targets: target -> (module_path, callable_attr, optional_prefix)
SINGLE_FILE_TARGETS: dict[str, tuple[str, str, str]] = {
    "basis_transform_cuda": (
        "generative_compiler.tensor.basis_transform",
        "emit_basis_transform_cuda",
        "",
    ),
    "chg_dispersion": (
        "generativeqc_compiler.geometry.chg_dispersion",
        "emit_chg_dispersion_header",
        "",
    ),
    "cosx_contractions": (
        "generativeqc_compiler.dft.cosx_contraction",
        "emit_cosx_contractions",
        "",
    ),
    "cpu_force_reduction": (
        "generativeqc_compiler.method.stationary_cpu_reduction",
        "emit_cpu_force_reduction",
        "",
    ),
    "cuda_gmres": (
        "generative_compiler.tensor.cuda_gmres",
        "emit_cuda_gmres",
        "",
    ),
    "d4_derivative": (
        "generativeqc_compiler.method.d4_derivative",
        "PRODUCTION_D4_EEQ_DERIVATIVE.emit_cpp",
        "",
    ),
    "df_exchange_schedule": (
        "generativeqc_compiler.method.df_exchange_schedule",
        "native_header",
        "",
    ),
    "df_md_j": (
        "generativeqc_compiler.integral.df_md_j_cuda",
        "emit_df_md_j_header",
        "",
    ),
    "df_mo_source": (
        "generativeqc_compiler.method.df_mo_source",
        "native_header",
        "",
    ),
    "direct_order2_shell": (
        "generativeqc_compiler.integral.direct_order2_shell_cuda",
        "emit_direct_order2_shell_header",
        "",
    ),
    "direct_pair_cache": (
        "generativeqc_compiler.integral.direct_pair_cache_cuda",
        "emit_direct_pair_cache_header",
        "",
    ),
    "direct_pair_gradient": (
        "generativeqc_compiler.integral.direct_pair_gradient_cuda",
        "emit_direct_high_order_pair_gradient_header",
        "",
    ),
    "direct_resident_schedule": (
        "generativeqc_compiler.integral.direct_resident_schedule",
        "emit_direct_resident_psss_schedule_header",
        "",
    ),
    "direct_source_contraction": (
        "generativeqc_compiler.integral.direct_source_contraction_cuda",
        "emit_direct_source_contraction_header",
        "",
    ),
    "dispersion_scalar": (
        "generativeqc_compiler.geometry.dispersion_scalar",
        "emit_dispersion_scalar_header",
        "",
    ),
    "gcp_scalar": (
        "generativeqc_compiler.geometry.gcp_scalar",
        "emit_gcp_scalar_header",
        "",
    ),
    "integral_ad": (
        "generativeqc_compiler.method.rhf_integral_ad",
        "emit_dense_hf_terms",
        "#pragma once\n#include <cmath>\n#include <cstddef>\n",
    ),
    "matrix_function_cuda": (
        "generativeqc_compiler.method.matrix_function_cuda",
        "emit_symmetric_matrix_function_vjp_cuda",
        "",
    ),
    "matrix_product_cuda": (
        "generative_compiler.tensor.matrix_product",
        "emit_matrix_product_cuda",
        "",
    ),
    "md_j_engine": (
        "generativeqc_compiler.integral.md_j_engine_cuda",
        "emit_md_j_engine_header",
        "",
    ),
    "md_j_reciprocal": (
        "generativeqc_compiler.integral.md_j_reciprocal_cuda",
        "emit_md_j_reciprocal_header",
        "",
    ),
    "one_electron_mixed": (
        "generativeqc_compiler.integral.one_electron_mixed",
        "emit_one_electron_mixed_cpu",
        "",
    ),
    "scf_density_cuda": (
        "generativeqc_compiler.tensor.scf_cuda",
        "emit_density_cuda",
        "",
    ),
}

# Multi-file directory targets: target -> (module_path, callable_attr)
DIRECTORY_TARGETS: dict[str, tuple[str, str]] = {
    "direct_cartesian_contraction": (
        "generativeqc_compiler.integral.direct_cartesian_contraction_cuda",
        "emit_direct_cartesian_contraction_headers",
    ),
    "direct_pair_support": (
        "generativeqc_compiler.integral.direct_pair_support_cuda",
        "emit_direct_pair_support_headers",
    ),
    "direct_recurrence": (
        "generativeqc_compiler.integral.direct_recurrence_cuda",
        "emit_direct_recurrence_headers",
    ),
}

ALL_TARGETS: tuple[str, ...] = tuple(sorted((*SINGLE_FILE_TARGETS, *DIRECTORY_TARGETS)))


def main(argv: list[str] | None = None) -> None:
    """Emit one registered compiler target to ``--output`` or ``--output-directory``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print all registered codegen targets and exit.",
    )
    parser.add_argument(
        "target",
        nargs="?",
        choices=ALL_TARGETS,
        help="Registered codegen target name.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output file path for single-file targets.",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        help="Output directory path for multi-file directory targets.",
    )
    args = parser.parse_args(argv)

    if args.list:
        for name in ALL_TARGETS:
            print(name)
        return

    if args.target is None:
        parser.error("a target name is required unless --list is specified")

    if args.target in SINGLE_FILE_TARGETS:
        if args.output is None:
            parser.error(f"target {args.target!r} requires --output")
        module_name, attr_path, prefix = SINGLE_FILE_TARGETS[args.target]
        emitter = _load_attr(module_name, attr_path)
        source = emitter()
        if not isinstance(source, str):
            raise TypeError(f"{args.target} emitter returned {type(source).__name__}")
        _write_if_changed(args.output, prefix + source)
        return

    if args.output_directory is None:
        parser.error(f"target {args.target!r} requires --output-directory")
    module_name, attr_path = DIRECTORY_TARGETS[args.target]
    emitter = _load_attr(module_name, attr_path)
    files = emitter()
    if not isinstance(files, dict):
        raise TypeError(f"{args.target} emitter returned {type(files).__name__}")
    for filename, source in files.items():
        _write_if_changed(args.output_directory / str(filename), str(source))


if __name__ == "__main__":
    main()
