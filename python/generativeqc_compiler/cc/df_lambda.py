"""Retained DF RCCSD Lambda and parameter actions from the audited residual.

The native owner composes these with every auxiliary slice of df_equations.
Virtual residual inputs are independent corrections, so their amplitude and
factor derivatives must be supplied by that separate chain exactly once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from generativeqc_compiler.tensor import (
    Program,
    optimize,
    reassociate_einsums,
    transpose_program,
)

from .df_equations import build_df_virtual_response_programs
from .doubles import build_ccsd_program
from .lambda_equations import AMPLITUDES, PARAMETERS, RESIDUALS, build_parameter_vjp

if TYPE_CHECKING:
    from generativeqc_compiler.tensor.runtime_aot import (
        RuntimeAotFunction,
        RuntimeShapeSpec,
    )

RETAINED_PARAMETERS = tuple(name for name in PARAMETERS if name not in ("ovvv", "vvvv"))


def retained_response_programs(occupied: int, virtuals: int) -> dict[str, Program]:
    """Differentiate unpreconditioned equations, keeping shared/expanded audits.

    Neither solver iterates nor numerical denominators participate in AD.
    Outputs use the dense Frobenius metric and the original input symmetries.
    No action reconstructs the omitted three-/four-virtual integral blocks.
    """
    result = {}
    for form, prefix in (("shared", ""), ("expanded", "independent_")):
        primal = build_ccsd_program(
            occupied,
            virtuals,
            form=form,
            diagnostics=False,
            external_virtual_correction=True,
        )
        actions = {
            prefix + "rhs": transpose_program(
                primal, ("correlation_energy",), inputs=AMPLITUDES
            ).program,
            prefix + "transpose": transpose_program(
                primal, RESIDUALS, inputs=AMPLITUDES
            ).program,
        }
        if form == "shared":
            actions.update(
                {
                    "parameter_" + name: build_parameter_vjp(primal, name).program
                    for name in RETAINED_PARAMETERS
                }
            )
        for name, program in actions.items():
            prepared = optimize(
                reassociate_einsums(program, max_intermediate_axes={"virtual": 2}),
                allow_algebraic_contraction_rewrites=True,
            )
            if any(
                sum(i.space.kind == "virtual" for i in n.spec.indices) > 2
                for n in prepared.live_nodes
            ):
                raise ValueError("DF response reconstructed an omitted virtual block")
            result[name] = Program(
                prepared.outputs,
                provenance={
                    **prepared.provenance,
                    "native_execution_order": "dependencies",
                    "df_response_domain": "retained core; caller composes all virtual auxiliary actions",
                },
            )
    return result


def _df_rccsd_core_aot_functions(
    backend: str,
) -> tuple[tuple[RuntimeAotFunction, ...], RuntimeShapeSpec]:
    """Build dynamic-dimension DF-RCCSD core + virtual + Lambda/param VJP AOT specs."""
    from generativeqc_compiler.tensor.runtime_aot import (
        RuntimeAotFunction,
        RuntimeShapeSpec,
        prepare_runtime_program,
    )

    rep_occ, rep_vir = 2, 3
    primal = build_ccsd_program(
        rep_occ,
        rep_vir,
        form="shared",
        diagnostics=False,
        external_virtual_correction=True,
    )
    retained = retained_response_programs(rep_occ, rep_vir)
    virtual_bundle = build_df_virtual_response_programs(rep_occ, rep_vir)
    shape_spec = RuntimeShapeSpec.from_spaces(
        dimensions=("nocc", "nvir"),
        simple_spaces={"occupied": "nocc", "virtual": "nvir"},
    )
    functions: list[RuntimeAotFunction] = [
        RuntimeAotFunction(
            "df_rccsd_core_primal",
            prepare_runtime_program(
                primal, backend=backend, preserve_reduction_order=False
            ),
        ),
        RuntimeAotFunction(
            "df_rccsd_virtual_primal",
            prepare_runtime_program(
                virtual_bundle.primal, backend=backend, preserve_reduction_order=False
            ),
        ),
        RuntimeAotFunction(
            "df_rccsd_virtual_amplitude_vjp",
            prepare_runtime_program(
                virtual_bundle.amplitude_vjp.program,
                backend=backend,
                preserve_reduction_order=False,
            ),
        ),
        RuntimeAotFunction(
            "df_rccsd_virtual_factor_vjp",
            prepare_runtime_program(
                virtual_bundle.factor_vjp.program,
                backend=backend,
                preserve_reduction_order=False,
            ),
        ),
    ]
    for key in (
        "rhs",
        "transpose",
        *(f"parameter_{name}" for name in RETAINED_PARAMETERS),
    ):
        functions.append(
            RuntimeAotFunction(
                f"df_rccsd_core_{key}",
                prepare_runtime_program(
                    retained[key], backend=backend, preserve_reduction_order=False
                ),
            )
        )
    return tuple(functions), shape_spec


def emit_df_rccsd_core_aot_cpu(
    *, namespace: str = "generativeqc::cc::df_rccsd_core_aot"
) -> str:
    """Emit dynamic-dimension BLAS-backed CPU AOT kernels for DF-RCCSD core + Lambda/param VJPs."""
    from generativeqc_compiler.tensor.runtime_aot import emit_runtime_aot_cpu

    functions, shape_spec = _df_rccsd_core_aot_functions("cpu")
    return emit_runtime_aot_cpu(
        functions,
        shape_spec,
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.df_lambda; do not edit.",
    )


def emit_df_rccsd_core_aot_cuda(
    *, namespace: str = "generativeqc::cc::df_rccsd_core_aot"
) -> str:
    """Emit dynamic-dimension cuBLAS-backed CUDA AOT kernels for DF-RCCSD core + Lambda/param VJPs."""
    from generativeqc_compiler.tensor.runtime_aot import emit_runtime_aot_cuda

    functions, shape_spec = _df_rccsd_core_aot_functions("cuda")
    return emit_runtime_aot_cuda(
        functions,
        shape_spec,
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.df_lambda; do not edit.",
    )


def emit_df_rccsd_core_aot_cpu_split(
    *,
    header_include: str,
    shard_count: int = 3,
    namespace: str = "generativeqc::cc::df_rccsd_core_aot",
) -> tuple[str, tuple[str, ...]]:
    """Emit compact declaration header + parallel CPU `.cpp` shards for DF-RCCSD core."""
    from generativeqc_compiler.tensor.runtime_aot import emit_runtime_aot_cpu_split

    functions, shape_spec = _df_rccsd_core_aot_functions("cpu")
    return emit_runtime_aot_cpu_split(
        functions,
        shape_spec,
        namespace=namespace,
        header_include=header_include,
        shard_count=shard_count,
        banner="Generated by generativeqc_compiler.cc.df_lambda; do not edit.",
    )


def emit_df_rccsd_core_aot_cuda_split(
    *,
    header_include: str,
    shard_count: int = 3,
    namespace: str = "generativeqc::cc::df_rccsd_core_aot",
) -> tuple[str, tuple[str, ...]]:
    """Emit compact declaration header + parallel CUDA `.cu` shards for DF-RCCSD core."""
    from generativeqc_compiler.tensor.runtime_aot import emit_runtime_aot_cuda_split

    functions, shape_spec = _df_rccsd_core_aot_functions("cuda")
    return emit_runtime_aot_cuda_split(
        functions,
        shape_spec,
        namespace=namespace,
        header_include=header_include,
        shard_count=shard_count,
        banner="Generated by generativeqc_compiler.cc.df_lambda; do not edit.",
    )
