"""Bounded auxiliary slices of the bare DF virtual ladder in UCCSD + AOT lowering."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    JVPProgram,
    Node,
    Program,
    TensorSpec,
    VJPProgram,
    add,
    einsum,
    input_tensor,
    linearize,
    transpose,
    transpose_program,
)
from generativeqc_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)

from .f12_residual import assert_virtual_bounded
from .uccsd_equations import _SpinLowering
from .uccsd_layout import BLOCK_NAMES, UCCSDLayout

TAU_INPUTS = ("tau_aa", "tau_ab", "tau_bb")
FACTOR_INPUTS = (
    "fit_left_alpha",
    "fit_left_beta",
    "raw_right_alpha",
    "raw_right_beta",
)


def _canonical_tau(layout: UCCSDLayout) -> tuple[Node, ...]:
    """Build physical disconnected-singles tau in canonical aa, ab, bb sectors."""
    lowering = _SpinLowering(layout)
    lowering.amplitudes(layout)
    lowering.define(
        "tau",
        "oovv",
        (
            (1, "ijab->ijab", ("t2",)),
            (1, "ia,jb->ijab", ("t1", "t1")),
            (-1, "ib,ja->ijab", ("t1", "t1")),
        ),
    )
    return tuple(
        lowering.tensors["tau"][tuple(spins)] for spins in ("aaaa", "abab", "bbbb")
    )


@dataclass(frozen=True)
class UCCDFVirtualLadderPrograms:
    """One auxiliary slice and its dense Frobenius tangent and transpose actions."""

    primal: Program
    tau_jvp: JVPProgram
    tau_vjp: VJPProgram
    factor_jvp: JVPProgram
    factor_vjp: VJPProgram


def _factor(name: str, auxiliary: IndexSpace, virtual: IndexSpace) -> Node:
    spec = TensorSpec(
        (Index("P", auxiliary), Index("a", virtual), Index("e", virtual)),
        representation="spin_orbital",
        role="parameter",
        differentiable=True,
    )
    return input_tensor(name, spec)


def _ladder(tau: Node, fit: Node, raw: Node) -> Node:
    projected = einsum("Pae,ijef->Pijaf", fit, tau)
    return einsum("Pijaf,Pbf->ijab", projected, raw)


def build_uccsd_df_virtual_ladder(layout: UCCSDLayout, auxiliary_slice: int) -> Program:
    """Return the bare term 1/2 sum_ef tau_ijef <ab||ef> for one DF slice.

    Never forms any intermediate tensor with three or four virtual axes.
    """
    if not isinstance(layout, UCCSDLayout):
        raise TypeError("DF virtual ladder requires UCCSDLayout")
    tau = tuple(
        input_tensor(
            name,
            replace(
                block.spec,
                symmetries=(),
                role="parameter",
                differentiable=True,
            ),
        )
        for name, block in zip(TAU_INPUTS, layout.blocks[2:], strict=True)
    )
    return _virtual_ladder_program(tau, auxiliary_slice, "tau")


def _virtual_ladder_program(
    tau: tuple[Node, ...], auxiliary_slice: int, inputs: str
) -> Program:
    auxiliary = IndexSpace("df_ladder_auxiliary", "auxiliary", auxiliary_slice)
    if auxiliary.size == 0:
        raise ValueError("DF virtual ladder requires a nonempty auxiliary slice")
    tau_aa, tau_ab, tau_bb = tau
    va, vb = (index.space for index in tau_ab.spec.indices[2:])
    fit_a, fit_b, raw_a, raw_b = (
        _factor(name, auxiliary, space)
        for name, space in zip(FACTOR_INPUTS, (va, vb, va, vb), strict=True)
    )

    def same_spin(tau_block: Node, fit: Node, raw: Node) -> Node:
        half = Fraction(1, 2)
        antisymmetric = add(
            tau_block, transpose(tau_block, (0, 1, 3, 2)), coefficients=(half, -half)
        )
        return _ladder(antisymmetric, fit, raw)

    return Program(
        {
            "r2aa": same_spin(tau_aa, fit_a, raw_a),
            "r2ab": _ladder(tau_ab, fit_a, raw_b),
            "r2bb": same_spin(tau_bb, fit_b, raw_b),
        },
        provenance={
            "method": "UCCSD",
            "term": "bare_df_virtual_ladder",
            "version": 1,
            **(
                {"input_domain": "physical_amplitudes"}
                if inputs == "amplitudes"
                else {}
            ),
        },
    )


def build_uccsd_df_virtual_ladder_response(
    layout: UCCSDLayout, auxiliary_slice: int
) -> UCCDFVirtualLadderPrograms:
    """Differentiate the same physical term with respect to tau and DF factors."""
    primal = build_uccsd_df_virtual_ladder(layout, auxiliary_slice)
    outputs = tuple(primal.outputs)
    return UCCDFVirtualLadderPrograms(
        primal,
        linearize(primal, TAU_INPUTS, outputs=outputs),
        transpose_program(primal, outputs, inputs=TAU_INPUTS),
        linearize(primal, FACTOR_INPUTS, outputs=outputs),
        transpose_program(primal, outputs, inputs=FACTOR_INPUTS),
    )


@dataclass(frozen=True)
class UCCDFVirtualLadderAmplitudePrograms:
    """A bare slice in the full residual convention and its physical input actions."""

    primal: Program
    residual_jvp: JVPProgram
    residual_vjp: VJPProgram
    factor_vjp: VJPProgram


def build_uccsd_df_virtual_ladder_amplitude_programs(
    layout: UCCSDLayout, auxiliary_slice: int, *, max_elements: int = 1_000_000
) -> UCCDFVirtualLadderAmplitudePrograms:
    """Link each slice to physical T1/T2, including the disconnected singles derivative."""
    if not isinstance(layout, UCCSDLayout):
        raise TypeError("DF virtual ladder requires UCCSDLayout")
    primal = _virtual_ladder_program(
        _canonical_tau(layout), auxiliary_slice, "amplitudes"
    )
    outputs = tuple(primal.outputs)
    return UCCDFVirtualLadderAmplitudePrograms(
        primal,
        linearize(primal, BLOCK_NAMES, outputs=outputs, max_elements=max_elements),
        transpose_program(
            primal, outputs, inputs=BLOCK_NAMES, max_elements=max_elements
        ),
        transpose_program(
            primal, outputs, inputs=FACTOR_INPUTS, max_elements=max_elements
        ),
    )


def _df_ladder_shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        ("oa", "ob", "va", "vb", "aux_slice"),
        simple_spaces={
            "oa": "oa",
            "ob": "ob",
            "va": "va",
            "vb": "vb",
            "df_ladder_auxiliary": "aux_slice",
        },
    )


def _df_ladder_aot_functions(backend: str) -> tuple[RuntimeAotFunction, ...]:
    layout = UCCSDLayout(2, 3, 4, 5)
    bundle = build_uccsd_df_virtual_ladder_response(layout, 6)
    fns = []
    for name, prog in (
        ("ucc_df_ladder_primal", bundle.primal),
        ("ucc_df_ladder_tau_vjp", bundle.tau_vjp.program),
        ("ucc_df_ladder_factor_vjp", bundle.factor_vjp.program),
    ):
        prep = prepare_runtime_program(prog, backend=backend)
        assert_virtual_bounded(prep, max_virtual_rank=2)
        fns.append(RuntimeAotFunction(name, prep))
    return tuple(fns)


def emit_uccsd_df_virtual_ladder_aot_cpu(
    *, namespace: str = "generativeqc::cc::ucc_df_ladder_aot"
) -> str:
    """Emit dynamic-dimension FP64 C++/BLAS AOT kernels for virtual-bounded DF ladder."""
    return emit_runtime_aot_cpu(
        _df_ladder_aot_functions("cpu"),
        _df_ladder_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.uccsd_df_virtual_ladder; do not edit.",
    )


def emit_uccsd_df_virtual_ladder_aot_cuda(
    *, namespace: str = "generativeqc::cc::ucc_df_ladder_cuda_aot"
) -> str:
    """Emit dynamic-dimension FP64 CUDA/cuBLAS AOT kernels for virtual-bounded DF ladder."""
    return emit_runtime_aot_cuda(
        _df_ladder_aot_functions("cuda"),
        _df_ladder_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.uccsd_df_virtual_ladder; do not edit.",
    )
