"""AOT physical Fock maps and explicit semantic-work admission bounds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT)]

import generativeqc_compiler  # noqa: F401
from generative_compiler.tensor.affine_passes import AFFINE_STANDARD_CUDA_POLICY
from generative_compiler.tensor.cuda_affine import emit_affine_cuda, emit_affine_work
from generativeqc_compiler.method.spec import resolve_method
from generativeqc_compiler.method.wb97mv_fock_response import fock_maps

from tools.generate_df_kernels import write_if_changed


def generate() -> str:
    """Emit maps, method constants and a checked count of scheduled scalar terms.

    The affine schedule executes primal validation dependencies too. Count all
    nodes, including those dependencies, rather than advertising only the size
    of its output or the contraction one might implement in a future schedule.
    Count scalar visits and padded matrix product slots separately. Neither
    count is a measured FLOP rate or an endpoint benchmark.
    """
    programs = fock_maps()
    extents = {"orbital": "nao", "auxiliary": "naux", "spin": "spins"}
    text = [
        emit_affine_cuda(
            programs,
            namespace="generativeqc_wb97mv_fock_maps",
            extents=extents,
            schedule=AFFINE_STANDARD_CUDA_POLICY,
        ),
        "namespace generativeqc_wb97mv_fock_maps {",
    ]
    short, long, nonlocal_primitive = resolve_method("WB97M-V").primitives[1:]
    for name, value in (
        ("short_exchange", short.coefficient),
        ("range_correction", long.coefficient - short.coefficient),
        ("omega", short.omega),
        ("nonlocal_b", nonlocal_primitive.spec.b),
        ("nonlocal_c", nonlocal_primitive.spec.c),
        ("nonlocal_coefficient", nonlocal_primitive.coefficient),
    ):
        text.append(f"inline constexpr double {name} = {float(value):.17g};")
    text.append("}")
    text.append(
        emit_affine_work(
            programs,
            namespace="generativeqc_wb97mv_fock_maps",
            extents=extents,
            schedule=AFFINE_STANDARD_CUDA_POLICY,
        )
    )
    return "\n".join(text) + "\n"


def main() -> None:
    """Generation runs during compilation, never inside the native endpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    write_if_changed(arguments.output, generate())


if __name__ == "__main__":
    main()
