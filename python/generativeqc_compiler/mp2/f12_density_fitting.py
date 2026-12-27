"""Coulomb-metric robust fitting, AO->MO F12 transforms, and runtime AOT lowering."""

from __future__ import annotations

from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.ir import (
    Node,
    add,
    einsum,
    input_tensor,
    slice_tensor,
    transpose,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.robust_density_fit import robust_fitted_operator
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeAotSpecialization,
    RuntimeShapeSpec,
    SpacePartition,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

_REP_AO = 7
_REP_MO = 5
_REP_OCC = 2
_REP_AUX = 4
_REP_LEFT = 3
_REP_RIGHT = 6


def symmetric_coulomb_pairs(raw: Node) -> Node:
    """Project a three-center Coulomb tensor onto symmetric orbital pairs."""
    return add(raw, transpose(raw, (0, 2, 1)), coefficients=("1/2", "1/2"))


def coulomb_pair_projection(auxiliaries: int, orbitals: int) -> Program:
    aux = Index("a", IndexSpace("fitting_basis", "auxiliary", auxiliaries))
    mo = IndexSpace("ordinary_orbital", "orbital", orbitals)
    axes = (aux, Index("p", mo), Index("q", mo))
    raw = input_tensor("raw_coulomb", TensorSpec(axes, role="input"))
    return Program({"raw_coulomb": symmetric_coulomb_pairs(raw)})


def molecular_orbital_sources(
    atomic: int, orbitals: int, occupied: int, auxiliaries: int
) -> Program:
    """Transform AO sources to one shared occupied/OBS/CABS orbital frame.

    The frame coefficients include the ordinary MOs and complementary virtuals
    in that order. Their AO rows use the same combined basis as each integral.
    Coulomb transforms retain the full frame for the extended Fock. The other
    four operators need an occupied index on the left. All inputs are live in
    the reverse program, including both appearances of the shared coefficients.
    A separate metric solve supplies the fitted Coulomb coefficients.
    """
    if (
        any(type(n) is not int or n <= 0 for n in (atomic, orbitals, auxiliaries))
        or type(occupied) is not int
        or not 0 <= occupied < orbitals
        or orbitals > atomic
    ):
        raise ValueError(
            "Expected positive AO/auxiliary sizes and 0 <= occupied < orbitals <= AO"
        )
    ao = IndexSpace("combined_atomic", "ao", atomic)
    mo = IndexSpace("extended_orbital", "orbital", orbitals)
    u, v = Index("u", ao), Index("v", ao)
    p = Index("p", mo)
    a = Index("a", IndexSpace("fitting_basis", "auxiliary", auxiliaries))

    def source(name: str, axes: tuple[Index, ...]) -> Node:
        return input_tensor(name, TensorSpec(axes, role="input", differentiable=True))

    coefficients = source("coefficients", (u, p))
    occupied_coefficients = (
        slice_tensor(coefficients, ((0, atomic), (0, occupied))) if occupied else None
    )
    hcore = source("hcore_ao", (u, v))
    h_right = einsum("uv,vq->uq", hcore, coefficients)
    result = {"hcore": einsum("up,uq->pq", coefficients, h_right)}
    for operator in (
        "coulomb",
        "f12",
        "f12_squared",
        "f12_over_coulomb",
        "double_commutator",
    ):
        if not occupied and operator != "coulomb":
            continue
        raw = source("ao_" + operator, (a, u, v))
        if operator == "coulomb":
            right = einsum("auv,vq->auq", raw, coefficients)
            result["raw_" + operator] = einsum("up,auq->apq", coefficients, right)
        else:
            assert occupied_coefficients is not None
            # Contract the narrow left slice (occ/obs << ext) first: cuts forward
            # and VJP reverse FLOPs and intermediate memory by ~(ext / occ).
            left = einsum("up,auv->apv", occupied_coefficients, raw)
            result["raw_" + operator] = einsum("apv,vq->apq", left, coefficients)
    return Program(
        result,
        provenance={
            "operation": "AO to shared OBS/CABS frame with full source and frame adjoints"
        },
    )


def fitted_integral_block(
    auxiliaries: int, left_pairs: int, right_pairs: int, *, coulomb: bool = False
) -> Program:
    """Map three-center inputs to a real orbital-pair by orbital-pair block.

    Each fitted density D solves J D = G, with the Coulomb metric J and
    bare three-center Coulomb integrals G in the declared auxiliary space.
    For a general operator take O_L, O_R and K from that same operator.
    The robust block is D_L^T (O_R - K D_R) + O_L^T D_R. For Coulomb the
    right parenthesis vanishes and either cross term is the fitted block;
    the implementation uses D_L^T G_R. Each column retains the caller's
    orbital-pair ordering, including when the two tiles have different sizes.

    The program's transpose acts on all live factors. Propagate derivatives
    of D through its defining Coulomb-metric solve separately.
    """
    if type(coulomb) is not bool or any(
        type(size) is not int or size <= 0
        for size in (auxiliaries, left_pairs, right_pairs)
    ):
        raise ValueError(
            "Fitted integral blocks require positive dimensions and a boolean Coulomb flag"
        )
    aux = IndexSpace("fitting_basis", "auxiliary", auxiliaries)
    aux_left = Index("a", aux)
    aux_right = Index("b", aux)
    left_axis = Index("l", IndexSpace("left_density_pairs", "pair", left_pairs))
    right_axis = Index("r", IndexSpace("right_density_pairs", "pair", right_pairs))

    def factor(name: str, axes: tuple[Index, Index]) -> Node:
        return input_tensor(name, TensorSpec(axes, role="input", differentiable=True))

    dl = factor("fit_left", (aux_left, left_axis))
    right = factor("raw_right", (aux_left, right_axis))
    if coulomb:
        block = einsum("al,ar->lr", dl, right)
    else:
        dr = factor("fit_right", (aux_right, right_axis))
        left = factor("raw_left", (aux_right, left_axis))
        metric = factor("operator_metric", (aux_left, aux_right))
        block = robust_fitted_operator(dl, left, dr, right, metric)
    return Program(
        {"block": block},
        provenance={
            "method": "Coulomb DF" if coulomb else "robust F12 density fitting",
            "columns": "ordered orbital pairs on each side",
            "coefficients": "full Coulomb-metric solve",
        },
    )


def coulomb_fit_response(auxiliaries: int, pairs: int) -> Program:
    """Propagate one pair tile through the full-rank metric solve J D = G.

    The caller supplies a full-rank whitening factor W with W.T W = J^{-1}
    for the same metric and three-center integrals. An adjoint seed on D yields an
    adjoint on those integrals and the symmetric full-Frobenius weight on J.
    Sum the latter over all tiles sharing J. Rank truncation requires its own
    spectral derivative and must be handled before selecting this graph.
    """
    if any(type(n) is not int or n < 1 for n in (auxiliaries, pairs)):
        raise ValueError("Coulomb fit response requires positive dimensions")
    aux = IndexSpace("fitting_basis", "auxiliary", auxiliaries)
    a, b = Index("a", aux), Index("b", aux)
    p = Index("p", IndexSpace("orbital_pairs", "pair", pairs))
    whitener = input_tensor("metric_whitener", TensorSpec((a, b), role="input"))
    raw = input_tensor("three_center", TensorSpec((b, p), role="input"))
    seed = input_tensor("fit_bar", TensorSpec((a, p), role="input"))

    def solve(rhs: Node) -> Node:
        whitened = einsum("ab,bp->ap", whitener, rhs)
        return einsum("ab,ap->bp", whitener, whitened)

    fit = solve(raw)
    raw_bar = solve(seed)
    # dD = J^{-1}(dG - dJ D). Both triangles describe the same metric.
    weight = einsum("ap,bp->ab", fit, raw_bar)
    metric_bar = add(weight, transpose(weight, (1, 0)), coefficients=("-1/2", "-1/2"))
    return Program(
        {"fit": fit, "three_center_bar": raw_bar, "metric_bar": metric_bar},
        provenance={"operation": "full-rank Coulomb-fit implicit response"},
    )


def _mo_sources_shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        ("atomic", "orbitals", "occupied", "auxiliaries"),
        simple_spaces={
            "combined_atomic": "atomic",
            "fitting_basis": "auxiliaries",
        },
        partitions={
            "extended_orbital": SpacePartition(
                boundaries={0: "0", _REP_OCC: "occupied", _REP_MO: "orbitals"},
                extents={(0, _REP_OCC): "occupied", (0, _REP_MO): "orbitals"},
            )
        },
        runtime_checks=(
            (
                "atomic > 0 && orbitals > 0 && auxiliaries > 0 && occupied < orbitals && orbitals <= atomic",
                "invalid F12 MO sources dimensions: require atomic > 0, auxiliaries > 0, and 0 <= occupied < orbitals <= atomic",
            ),
        ),
    )


def _mo_sources_functions(backend: str) -> tuple[RuntimeAotFunction, ...]:
    primal = molecular_orbital_sources(_REP_AO, _REP_MO, _REP_OCC, _REP_AUX)
    vjp = transpose_program(primal, tuple(primal.outputs)).program
    primal_zero = molecular_orbital_sources(_REP_AO, _REP_MO, 0, _REP_AUX)
    vjp_zero = transpose_program(primal_zero, tuple(primal_zero.outputs)).program
    return (
        RuntimeAotFunction(
            "f12_mo_sources",
            prepare_runtime_program(primal, backend=backend),
            specializations=(
                RuntimeAotSpecialization(
                    "zero_occupied",
                    "occupied == 0",
                    prepare_runtime_program(primal_zero, backend=backend),
                ),
            ),
        ),
        RuntimeAotFunction(
            "f12_mo_sources_vjp",
            prepare_runtime_program(vjp, backend=backend),
            specializations=(
                RuntimeAotSpecialization(
                    "zero_occupied",
                    "occupied == 0",
                    prepare_runtime_program(vjp_zero, backend=backend),
                ),
            ),
        ),
    )


def emit_f12_mo_sources_aot_cpu(
    *, namespace: str = "generativeqc::f12::mo_sources_aot"
) -> str:
    """Emit dynamic-dimension FP64 C++/BLAS AOT kernels for AO->MO F12 transforms + VJP."""
    return emit_runtime_aot_cpu(
        _mo_sources_functions("cpu"),
        _mo_sources_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.f12_density_fitting; do not edit.",
    )


def emit_f12_mo_sources_aot_cuda(
    *, namespace: str = "generativeqc::f12::mo_sources_cuda_aot"
) -> str:
    """Emit dynamic-dimension FP64 CUDA/cuBLAS AOT kernels for AO->MO F12 transforms + VJP."""
    return emit_runtime_aot_cuda(
        _mo_sources_functions("cuda"),
        _mo_sources_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.f12_density_fitting; do not edit.",
    )


def _fit_response_shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        ("auxiliaries", "pairs"),
        simple_spaces={
            "fitting_basis": "auxiliaries",
            "orbital_pairs": "pairs",
        },
    )


def emit_coulomb_fit_response_aot_cpu(
    *, namespace: str = "generativeqc::f12::coulomb_fit_aot"
) -> str:
    """Emit dynamic-dimension FP64 C++/BLAS AOT kernel for Coulomb-metric fit response."""
    prog = prepare_runtime_program(
        coulomb_fit_response(_REP_AUX, _REP_LEFT), backend="cpu"
    )
    return emit_runtime_aot_cpu(
        (RuntimeAotFunction("coulomb_fit_response", prog),),
        _fit_response_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.f12_density_fitting; do not edit.",
    )


def emit_coulomb_fit_response_aot_cuda(
    *, namespace: str = "generativeqc::f12::coulomb_fit_cuda_aot"
) -> str:
    """Emit dynamic-dimension FP64 CUDA/cuBLAS AOT kernel for Coulomb-metric fit response."""
    prog = prepare_runtime_program(
        coulomb_fit_response(_REP_AUX, _REP_LEFT), backend="cuda"
    )
    return emit_runtime_aot_cuda(
        (RuntimeAotFunction("coulomb_fit_response", prog),),
        _fit_response_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.f12_density_fitting; do not edit.",
    )
