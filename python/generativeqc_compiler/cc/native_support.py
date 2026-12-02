"""Shared CC-domain equation wrappers for native CPU/CUDA generators.

Keeps RCCSD/DF-CCSD iteration composition, Jacobi update attachment, and
conventional reuse-plan construction owned by ``generativeqc_compiler.cc``
rather than scattered across ``tools/generate_*.py`` scripts.
"""

from __future__ import annotations

from fractions import Fraction

from generativeqc_compiler.tensor.ir import add, divide, input_tensor
from generativeqc_compiler.tensor.iteration_reuse import (
    IterationReusePlan,
    analyze_iteration_reuse,
)
from generativeqc_compiler.tensor.program import Program

from .doubles import build_ccsd_program
from .pair_coordinates import cpp_coordinates

INPUT_NAMES = (
    "foo",
    "fov",
    "fvv",
    "ovov",
    "ovvo",
    "oovv",
    "ovvv",
    "ovoo",
    "oooo",
    "vvvv",
    "d1",
    "d2",
    "t1",
    "t2",
)


def with_jacobi_update(physical: Program) -> Program:
    """Attach the common undamped update to an already-derived physical graph.

    Factorized consumers change the residual schedule, while this shared owner
    preserves exactly the same Jacobi and runtime-damping contract.
    """
    inputs = {n.attrs["name"]: n for n in physical.live_nodes if n.op == "input"}
    outputs = dict(physical.outputs)
    for index, residual in enumerate(("singles_residual", "doubles_residual"), 1):
        t = inputs[f"t{index}"]
        d = input_tensor(f"d{index}", t.spec)
        outputs[f"next_t{index}"] = add(
            t,
            divide(physical.outputs[residual], d),
            coefficients=(1, Fraction(1)),
        )
    return Program(
        outputs,
        provenance={
            "physical_equation": physical.logical_hash,
            "iteration": "undamped Jacobi; runtime damping is a control",
        },
    )


def iteration_program(
    nocc: int, nvir: int, *, external_virtual_correction: bool = False
) -> Program:
    """Generated physical R plus the undamped Jacobi trial.

    Damping is a runtime solver control applied outside this TensorIR so one
    AOT program serves every legal damping value without changing R itself.
    """
    physical = build_ccsd_program(
        nocc,
        nvir,
        form="shared",
        diagnostics=False,
        external_virtual_correction=external_virtual_correction,
    )
    return with_jacobi_update(physical)


def iteration_reuse_plan(program: Program) -> IterationReusePlan:
    """Declare the conventional solver's immutable reference inputs explicitly.

    This adapter is only for the dense iteration graph. DF external corrections
    change with amplitudes and must not acquire this lifetime by implication.
    The generic proof knows neither RCCSD nor its amplitude names.
    """
    input_names = {
        node.attrs["name"] for node in program.live_nodes if node.op == "input"
    }
    if input_names - set(INPUT_NAMES):
        raise ValueError("iteration reuse requires conventional RCCSD inputs")
    return analyze_iteration_reuse(
        program, invariant_inputs=tuple(sorted(input_names - {"t1", "t2"}))
    )


def restricted_pairs_cpp() -> str:
    """Shared storage-only permutation/metric contract, separate from CC equations."""
    return cpp_coordinates()
