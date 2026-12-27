"""Analytic spin-resolved DF-UMP2 / DF-RMP2 ΔCV response and runtime AOT lowering."""

from __future__ import annotations

from generative_compiler.tensor.ir import (
    Node,
    add,
    broadcast,
    constant,
    divide,
    einsum,
    input_tensor,
    multiply,
    reduce_sum,
    transpose,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

_REP_AUX = 6
_REP_LOCC = 2
_REP_LVIR = 4
_REP_ROCC = 3
_REP_RVIR = 5


def df_ump2_pair_response(
    channel: str,
    auxiliaries: int,
    left_occupied: int,
    left_virtuals: int,
    right_occupied: int,
    right_virtuals: int,
    directions: int,
    *,
    source_weights: bool = False,
    occupied_partition: bool = False,
) -> Program:
    """Return energy and separate factor-/Fock-response forces for one spin pair.

    Supply the whitened MP2Fit factors B[Q,occupied,virtual] and their total
    derivatives in a consistent auxiliary gauge, plus the physical canonical
    spectrum and the full occupied/virtual Fock derivatives in the moving
    orbital frame. For nuclear coordinates in Bohr the outputs are forces in
    Eh/Bohr. A complete unrestricted correlation term sums alpha_alpha,
    alpha_beta and beta_beta once each. Empty channels contribute zero and
    do not require a graph. With source_weights=True, use one direction and
    bar_force=[-1] to get energy derivatives of B, F_oo and F_vv.
    """
    if channel not in ("alpha_alpha", "alpha_beta", "beta_beta"):
        raise ValueError("expected alpha_alpha, alpha_beta or beta_beta")
    dimensions = (
        auxiliaries,
        left_occupied,
        left_virtuals,
        right_occupied,
        right_virtuals,
        directions,
    )
    if any(type(n) is not int or n < 1 for n in dimensions):
        raise ValueError("a DF-UMP2 response graph requires positive dimensions")
    if source_weights and directions != 1:
        raise ValueError("a source cotangent requires a single force seed")
    if occupied_partition and source_weights:
        raise ValueError("an occupied partition takes its own pair-energy cotangent")
    left_spin, right_spin = channel.split("_")
    same = left_spin == right_spin
    if same and (left_occupied, left_virtuals) != (right_occupied, right_virtuals):
        raise ValueError("a same-spin pair must use the same physical orbital space")
    q = Index("Q", IndexSpace("mp2fit", "auxiliary", auxiliaries))
    x = Index("x", IndexSpace("coordinate", "batch", directions))

    def input_(name: str, *indices: Index) -> Node:
        live = (source_weights and name.startswith(("dB_", "dFo_", "dFv_"))) or (
            occupied_partition and name.startswith(("B_", "eo_", "ev_"))
        )
        return input_tensor(
            name, TensorSpec(indices, role="input", differentiable=live)
        )

    def spin_inputs(
        spin: str, nocc: int, nvir: int, olab: str, vlab: str
    ) -> dict[str, Node]:
        o = Index(olab, IndexSpace(spin + "_occupied", "occupied", nocc, spin=spin))
        v = Index(vlab, IndexSpace(spin + "_virtual", "virtual", nvir, spin=spin))
        return {
            "B": input_("B_" + spin, q, o, v),
            "dB": input_("dB_" + spin, x, q, o, v),
            "eo": input_("eo_" + spin, o),
            "ev": input_("ev_" + spin, v),
            "dFo": input_("dFo_" + spin, x, o, Index("k", o.space)),
            "dFv": input_("dFv_" + spin, x, v, Index("c", v.space)),
        }

    left = spin_inputs(left_spin, left_occupied, left_virtuals, "i", "a")
    right = (
        left
        if same
        else spin_inputs(right_spin, right_occupied, right_virtuals, "j", "b")
    )
    direct = einsum("Qia,Qjb->ijab", left["B"], right["B"])
    spectra = (left["eo"], right["eo"], left["ev"], right["ev"])
    denominator = add(
        *(broadcast(e, direct.spec.indices, (axis,)) for axis, e in enumerate(spectra)),
        coefficients=(1, 1, -1, -1),
    )
    numerator = (
        add(direct, transpose(direct, (0, 1, 3, 2)), coefficients=(1, -1))
        if same
        else direct
    )
    if same:
        # Exclude Pauli-forbidden repeated same-spin indices (i == j or a == b)
        # before dividing so 0 / 0 on degenerate repeated entries evaluates to
        # 0.0 without masking zero denominators on allowed excitations.
        i_idx, j_idx, a_idx, b_idx = direct.spec.indices
        nocc, nvir = i_idx.extent, a_idx.extent
        delta_o = constant(
            tuple(1 if p == q else 0 for p in range(nocc) for q in range(nocc)),
            TensorSpec((i_idx, j_idx), role="constant"),
            structure="identity",
        )
        delta_v = constant(
            tuple(1 if p == q else 0 for p in range(nvir) for q in range(nvir)),
            TensorSpec((a_idx, b_idx), role="constant"),
            structure="identity",
        )
        allowed_o = add(
            broadcast(constant(1), (i_idx, j_idx), ()),
            delta_o,
            coefficients=(1, -1),
        )
        allowed_v = add(
            broadcast(constant(1), (a_idx, b_idx), ()),
            delta_v,
            coefficients=(1, -1),
        )
        allowed = multiply(
            broadcast(allowed_o, direct.spec.indices, (0, 1)),
            broadcast(allowed_v, direct.spec.indices, (2, 3)),
        )
        forbidden = add(
            broadcast(constant(1), direct.spec.indices, ()),
            allowed,
            coefficients=(1, -1),
        )
        numerator = multiply(numerator, allowed)
        denominator = add(multiply(denominator, allowed), forbidden)
    amplitude = divide(numerator, denominator)
    weight = "1/4" if same else 1
    if occupied_partition:
        return Program(
            {
                "pair_energies": add(
                    reduce_sum(multiply(amplitude, numerator), (2, 3)),
                    coefficients=(weight,),
                )
            },
            provenance={
                "method": "canonical occupied-partition DF-MP2",
                "spin_pair": channel,
                "ordered_occupied_sum": True,
            },
        )
    energy = add(
        reduce_sum(multiply(amplitude, numerator), (0, 1, 2, 3)),
        coefficients=(weight,),
    )

    # In the full ordered same-spin sum, applying the exchange permutation to
    # the antisymmetric amplitude gives a second identical factor derivative.
    factor_weight = -1 if same else -2
    factor_force = add(
        einsum(
            "xQia,Qia->x", left["dB"], einsum("ijab,Qjb->Qia", amplitude, right["B"])
        ),
        einsum(
            "xQjb,Qjb->x", right["dB"], einsum("ijab,Qia->Qjb", amplitude, left["B"])
        ),
        coefficients=(factor_weight, factor_weight),
    )
    # -dE/dR of the denominator contains the full fitted Fock derivative.
    # Retaining the off-diagonal OO and VV terms makes it frame covariant.
    virtual_weight = "-1/4" if same else -1
    fock_force = add(
        einsum("xik,ik->x", left["dFo"], einsum("ijab,kjab->ik", amplitude, amplitude)),
        einsum(
            "xjk,jk->x", right["dFo"], einsum("ijab,ikab->jk", amplitude, amplitude)
        ),
        einsum("xac,ac->x", left["dFv"], einsum("ijab,ijcb->ac", amplitude, amplitude)),
        einsum(
            "xbc,bc->x", right["dFv"], einsum("ijab,ijac->bc", amplitude, amplitude)
        ),
        coefficients=(weight, weight, virtual_weight, virtual_weight),
    )
    force = add(factor_force, fock_force)
    if source_weights:
        from generative_compiler.tensor import reshape, transpose_program

        reverse = transpose_program(Program({"force": force}), ("force",)).program
        result = {"energy": energy}
        for name, bar in reverse.outputs.items():
            result["bar_" + name.removeprefix("bar_d")] = reshape(
                bar, bar.spec.indices[1:]
            )
        return Program(
            result,
            provenance={"method": "ordinary unrestricted DF-MP2", "spin_pair": channel},
        )
    return Program(
        {
            "energy": energy,
            "factor_force": factor_force,
            "fock_force": fock_force,
            "force": force,
        },
        provenance={
            "method": "ordinary unrestricted DF-MP2",
            "spin_pair": channel,
            "response": "negative complete moving-frame energy derivative",
        },
    )


def _ump2_same_spin_shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        ("aux", "nocc", "nvir"),
        derived=(("n_dir", "1"),),
        simple_spaces={
            "mp2fit": "aux",
            "alpha_occupied": "nocc",
            "alpha_virtual": "nvir",
            "coordinate": "n_dir",
        },
    )


def _ump2_opp_spin_shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        ("aux", "nocc_a", "nvir_a", "nocc_b", "nvir_b"),
        derived=(("n_dir", "1"),),
        simple_spaces={
            "mp2fit": "aux",
            "alpha_occupied": "nocc_a",
            "alpha_virtual": "nvir_a",
            "beta_occupied": "nocc_b",
            "beta_virtual": "nvir_b",
            "coordinate": "n_dir",
        },
    )


def _ump2_same_spin_functions(backend: str) -> tuple[RuntimeAotFunction, ...]:
    sw = df_ump2_pair_response(
        "alpha_alpha",
        _REP_AUX,
        _REP_LOCC,
        _REP_LVIR,
        _REP_LOCC,
        _REP_LVIR,
        1,
        source_weights=True,
    )
    part = df_ump2_pair_response(
        "alpha_alpha",
        _REP_AUX,
        _REP_LOCC,
        _REP_LVIR,
        _REP_LOCC,
        _REP_LVIR,
        1,
        occupied_partition=True,
    )
    return (
        RuntimeAotFunction(
            "df_ump2_same_spin_weights", prepare_runtime_program(sw, backend=backend)
        ),
        RuntimeAotFunction(
            "df_ump2_same_spin_partition",
            prepare_runtime_program(part, backend=backend),
        ),
    )


def _ump2_opp_spin_functions(backend: str) -> tuple[RuntimeAotFunction, ...]:
    sw = df_ump2_pair_response(
        "alpha_beta",
        _REP_AUX,
        _REP_LOCC,
        _REP_LVIR,
        _REP_ROCC,
        _REP_RVIR,
        1,
        source_weights=True,
    )
    part = df_ump2_pair_response(
        "alpha_beta",
        _REP_AUX,
        _REP_LOCC,
        _REP_LVIR,
        _REP_ROCC,
        _REP_RVIR,
        1,
        occupied_partition=True,
    )
    return (
        RuntimeAotFunction(
            "df_ump2_opp_spin_weights", prepare_runtime_program(sw, backend=backend)
        ),
        RuntimeAotFunction(
            "df_ump2_opp_spin_partition",
            prepare_runtime_program(part, backend=backend),
        ),
    )


def emit_df_ump2_same_spin_aot_cpu(
    *, namespace: str = "generativeqc::mp2::df_ump2_same_aot"
) -> str:
    """Emit dynamic-dimension FP64 C++/BLAS AOT kernels for same-spin DF-UMP2 response."""
    return emit_runtime_aot_cpu(
        _ump2_same_spin_functions("cpu"),
        _ump2_same_spin_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.unrestricted_df_response; do not edit.",
    )


def emit_df_ump2_same_spin_aot_cuda(
    *, namespace: str = "generativeqc::mp2::df_ump2_same_cuda_aot"
) -> str:
    """Emit dynamic-dimension FP64 CUDA/cuBLAS AOT kernels for same-spin DF-UMP2 response."""
    return emit_runtime_aot_cuda(
        _ump2_same_spin_functions("cuda"),
        _ump2_same_spin_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.unrestricted_df_response; do not edit.",
    )


def emit_df_ump2_opp_spin_aot_cpu(
    *, namespace: str = "generativeqc::mp2::df_ump2_opp_aot"
) -> str:
    """Emit dynamic-dimension FP64 C++/BLAS AOT kernels for opposite-spin DF-UMP2 response."""
    return emit_runtime_aot_cpu(
        _ump2_opp_spin_functions("cpu"),
        _ump2_opp_spin_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.unrestricted_df_response; do not edit.",
    )


def emit_df_ump2_opp_spin_aot_cuda(
    *, namespace: str = "generativeqc::mp2::df_ump2_opp_cuda_aot"
) -> str:
    """Emit dynamic-dimension FP64 CUDA/cuBLAS AOT kernels for opposite-spin DF-UMP2 response."""
    return emit_runtime_aot_cuda(
        _ump2_opp_spin_functions("cuda"),
        _ump2_opp_spin_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.unrestricted_df_response; do not edit.",
    )
