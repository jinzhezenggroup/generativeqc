"""Deterministic per-class compilation of the existing DF shell mathematics.

Policy stays in the light host dispatcher. Each CUDA unit includes only its own
class specializations, so adding an auxiliary-f implementation cannot invalidate
all numerical objects. The registry retains the two logical orbital orders
but they name one canonical CUDA unit. The native launcher handles the ordered
adjoint and basis views; the compiler never folds or transposes the weights.
"""

import typing

from .df_derivatives_cuda import emit_df_derivatives_cuda
from .df_rys_shell import emit_df_rys_policy_cpp, emit_df_rys_shell_cuda
from .df_shell_derivatives import (
    SUPPORTED_SHELL_CLASSES,
    emit_df_shell_derivatives_cuda,
)

_FP32_DERIVATIVES_HEADER = "generated_df_fp32_derivatives.cuh"
_FP32_AUXILIARY_G_DERIVATIVES_HEADER = "generated_df_fp32_auxiliary_g_derivatives.cuh"

_UNIT_CLASSES = tuple(
    angular for angular in SUPPORTED_SHELL_CLASSES if angular[0] >= angular[1]
)


def emit_df_shell_units() -> typing.Any:
    """Yield stable relative paths and contents, without runtime or GPU imports."""
    registry = [
        "// Generated class registry; independent of mathematical and tuning policy bytes.",
        "#pragma once",
        '#include "scf/cuda/df_shell_dispatch.cuh"',
        "namespace generativeqc::scf {",
    ]
    for angular in _UNIT_CLASSES:
        name = "".join(map(str, angular))
        registry.append(f"extern const DfShellDispatch df_shell_{name};")
    registry += [
        "namespace generated_df_dispatch {",
        "template<class Function> void for_each_class(Function function) {",
    ]
    for angular in SUPPORTED_SHELL_CLASSES:
        first, second, aux = angular
        name = f"{max(first, second)}{min(first, second)}{aux}"
        parameters = ",".join(map(str, angular))
        registry.append(
            f"  function.template operator()<{parameters}>(df_shell_{name});"
        )
    registry += ["}", "}", "} // namespace generativeqc::scf", ""]
    yield "generated_df_shell_dispatch.hpp", "\n".join(registry)
    # Emit the shared FP32 axis-polynomial headers once instead of duplicating
    # ~35k lines into every per-class df_shell_polynomial_*.cuh file.
    yield _FP32_DERIVATIVES_HEADER, emit_df_derivatives_cuda(scalar_type="float")
    yield (
        _FP32_AUXILIARY_G_DERIVATIVES_HEADER,
        emit_df_derivatives_cuda(auxiliary_g=True, scalar_type="float"),
    )
    for angular in _UNIT_CLASSES:
        name = "".join(map(str, angular))
        parameters = ",".join(map(str, angular))
        polynomial = f"df_shell_polynomial_{name}.cuh"
        policy = f"df_shell_policy_{name}.hpp"
        math = f"df_shell_math_{name}.cuh"
        fp32_header = (
            _FP32_AUXILIARY_G_DERIVATIVES_HEADER
            if angular[2] == 4
            else _FP32_DERIVATIVES_HEADER
        )
        yield (
            polynomial,
            "\n".join(
                (
                    emit_df_shell_derivatives_cuda(
                        classes=(angular,), scalar_type="double"
                    ),
                    emit_df_shell_derivatives_cuda(
                        classes=(angular,),
                        scalar_type="float",
                        fp32_derivatives_header=fp32_header,
                    ),
                )
            ),
        )
        yield policy, emit_df_rys_policy_cpp(classes=(angular,))
        yield (
            math,
            "\n".join(
                emit_df_rys_shell_cuda(
                    classes=(angular,),
                    shell_header=polynomial,
                    policy_header=policy,
                    scalar_type=scalar_type,
                )
                for scalar_type in ("double", "float")
            ),
        )
        yield (
            f"df_shell_{name}.cu",
            f'''// Generated instantiation; equations and native launch bodies are shared.
#define GENERATIVEQC_DF_SHELL_MATH_HEADER "{math}"
#include "scf/cuda/df_shell_launch.cuh"
namespace generativeqc::scf {{
extern const DfShellDispatch df_shell_{name}{{
  launch_panel_class<{parameters}>,
  launch_group_class<{parameters}>,
  launch_packets_class<{parameters}>
}};
}} // namespace generativeqc::scf
''',
        )
