"""Common B and occupied-Fock/X sources of a fixed-cusp UCCSD-F12 pair + AOT lowering.

Uses symbolic contiguous ``slice_tensor`` + ``scatter_add`` for the strong-orthogonality
complement projector ``Q = (1 - O1)(1 - O2) - V1 V2`` instead of compile-time constant
masks, allowing both primal and reverse-mode VJP programs to lower to arbitrary
runtime orbital, virtual, CABS, and auxiliary dimensions on CPU/BLAS and CUDA/cuBLAS.
"""

from __future__ import annotations

from fractions import Fraction

from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.ir import (
    Node,
    add,
    einsum,
    input_tensor,
    scatter_add,
    slice_tensor,
    transpose,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.robust_density_fit import robust_fitted_operator
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    SpacePartition,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

from ..common.f12_spin import pair_frame_spins


def _symbolic_strong_projector(
    matrix: Node,
    p: Index,
    q: Index,
    no: int,
    nr: int,
    obs: int,
    ext: int,
) -> Node:
    """Apply Q12 = [no:ext)x[nr:ext) \\ ([no:obs)x[nr:obs)) via symbolic slices.

    Decomposes the exterior complement into two disjoint contiguous blocks:
    1. ``[obs, ext) x [nr, ext)`` (CABS x exterior_right)
    2. ``[no, obs) x [obs, ext)`` (vir_left x CABS)
    """
    b1 = slice_tensor(matrix, ((obs, ext), (nr, ext)))
    b1_full = scatter_add(scatter_add(b1, 0, range(obs, ext), p), 1, range(nr, ext), q)
    b2 = slice_tensor(matrix, ((no, obs), (obs, ext)))
    b2_full = scatter_add(scatter_add(b2, 0, range(no, obs), p), 1, range(obs, ext), q)
    return add(b1_full, b2_full)


def unrestricted_fixed_geminal_quadratic_pair(
    left: tuple[int, int, int],
    right: tuple[int, int, int],
    auxiliaries: int,
    *,
    channel: str,
    frozen_occupied: tuple[int, int] = (0, 0),
) -> Program:
    """Evaluate B and the complete occupied-Fock contraction of X for one pair."""
    sl, sr = pair_frame_spins(left, right, channel)
    no, nv, nc = left
    nr, vr, cr = right
    obs, ext = no + nv, no + nv + nc
    fl, fr = frozen_occupied
    same_spin = sl == sr
    if type(auxiliaries) is not int or auxiliaries < 1:
        raise ValueError("A positive common auxiliary size is required")
    if obs != nr + vr or nc != cr:
        raise ValueError("Both spins must span the same OBS and CABS")
    if not (type(fl) is type(fr) is int and 0 <= fl < no and 0 <= fr < nr):
        raise ValueError("Both legs need active occupied orbitals")
    if same_spin and (fl != fr or no - fl < 2):
        raise ValueError(
            "A same-spin pair needs two active orbitals in one frozen space"
        )

    aux = IndexSpace("f12_fitting_basis", "auxiliary", auxiliaries)
    ls = IndexSpace("extended_" + sl, "orbital", ext, spin=sl)
    rs = IndexSpace("extended_" + sr, "orbital", ext, spin=sr)
    p, q = Index("P", ls), Index("Q", rs)
    a, b = Index("A", aux), Index("B", aux)

    def field(name: str, *axes: Index, differentiable: bool = True) -> Node:
        return input_tensor(
            name, TensorSpec(axes, role="input", differentiable=differentiable)
        )

    def leg(
        suffix: str, frame: IndexSpace, first: int, count: int
    ) -> tuple[Index, Node, Node, dict[str, Node]]:
        active = Index("I", frame, first, count)
        col = Index("R", frame)
        row = Index("S", frame)
        fock = field("fock_" + suffix, col, row)
        exchange = field("exchange_" + suffix, col, row)
        factors = {
            k: field(k + "_" + suffix, a, active, col)
            for k in (
                "fit",
                "raw_geminal",
                "raw_squared_geminal",
                "raw_double_commutator",
            )
        }
        return active, fock, exchange, factors

    l, fock_l, exchange_l, factors_l = leg("left", ls, fl, no)
    r, fock_r, exchange_r, factors_r = (
        (l, fock_l, exchange_l, factors_l) if same_spin else leg("right", rs, fr, nr)
    )
    il = field("select_i", l, differentiable=False)
    ir = field("select_j", r, differentiable=False)
    s = None if same_spin else field("cross_overlap", p, q)

    def dress(matrix: Node) -> Node:
        if s is None:
            return add(matrix, transpose(matrix, (1, 0)), coefficients=("1/4", "-1/4"))
        transposed_spin = einsum("PV,UV->PU", s, matrix)
        return add(
            matrix,
            einsum("PU,UQ->PQ", transposed_spin, s),
            coefficients=(Fraction(3, 8), Fraction(1, 8)),
        )

    def columns(factors: dict[str, Node], selection: Node) -> dict[str, Node]:
        return {k: einsum("AIP,I->AP", node, selection) for k, node in factors.items()}

    cl, cr = columns(factors_l, il), columns(factors_r, ir)
    mid = {
        op: field("metric_" + op, a, b)
        for op in ("geminal", "squared_geminal", "double_commutator")
    }

    def fitted(k: str, tile_l: dict[str, Node], tile_r: dict[str, Node]) -> Node:
        return robust_fitted_operator(
            tile_l["fit"],
            tile_l["raw_" + k],
            tile_r["fit"],
            tile_r["raw_" + k],
            mid[k],
        )

    def action(a_l: Node, a_r: Node, matrix: Node) -> Node:
        return add(einsum("PU,UQ->PQ", a_l, matrix), einsum("PV,QV->PQ", matrix, a_r))

    def dot(x: Node, y: Node) -> Node:
        return einsum("PQ,PQ->", x, y)

    il_full = scatter_add(il, 0, range(fl, no), p)
    ir_full = scatter_add(ir, 0, range(fr, nr), q)
    chi = dress(einsum("P,Q->PQ", il_full, ir_full))
    f = dress(fitted("geminal", cl, cr))
    ff = dress(fitted("squared_geminal", cl, cr))
    uf = dress(fitted("double_commutator", cl, cr))
    qf = _symbolic_strong_projector(f, p, q, no, nr, obs, ext)
    b_energy = add(
        dot(chi, uf),
        dot(ff, action(add(fock_l, exchange_l), add(fock_r, exchange_r), chi)),
        dot(f, action(exchange_l, exchange_r, f)),
        dot(qf, action(fock_l, fock_r, qf)),
        dot(f, action(fock_l, fock_r, f)),
        coefficients=(1, 1, -1, 1, -1),
    )

    fl_selected = einsum("IJ,J->I", slice_tensor(fock_l, ((fl, no), (fl, no))), il)
    fr_selected = einsum("IJ,J->I", slice_tensor(fock_r, ((fr, nr), (fr, nr))), ir)
    xl, xr = columns(factors_l, fl_selected), columns(factors_r, fr_selected)

    def fock_dressed(k: str) -> Node:
        return dress(add(fitted(k, xl, cr), fitted(k, cl, xr)))

    x = add(
        dot(chi, fock_dressed("squared_geminal")),
        dot(add(f, qf, coefficients=(1, -1)), fock_dressed("geminal")),
        coefficients=(1, -1),
    )

    normalization = Fraction(1, 2) if same_spin else 1
    return Program(
        {
            "b_energy": add(b_energy, coefficients=(normalization,)),
            "x_fock_energy": add(x, coefficients=(normalization,)),
        },
        provenance={
            "operation": "fixed-cusp UCCSD-F12b common B and occupied-Fock/X",
            "channel": channel,
            "frozen_occupied": frozen_occupied,
        },
    )


def unrestricted_fixed_geminal_quadratic_pair_sliced(
    left: tuple[int, int, int],
    right: tuple[int, int, int],
    auxiliaries: int,
    *,
    channel: str,
) -> Program:
    """Evaluate B and F_oo-contracted X for one pair from 2D [aux, ext] pair slices."""
    sl, sr = pair_frame_spins(left, right, channel)
    no, nv, nc = left
    nr, vr, cr = right
    obs, ext = no + nv, no + nv + nc
    same_spin = sl == sr
    if type(auxiliaries) is not int or auxiliaries < 1:
        raise ValueError("A positive common auxiliary size is required")
    if obs != nr + vr or nc != cr:
        raise ValueError("Both spins must span the same OBS and CABS")
    if same_spin and no < 2:
        raise ValueError("A same-spin pair needs at least two occupied orbitals")

    aux = IndexSpace("f12_fitting_basis", "auxiliary", auxiliaries)
    ls = IndexSpace("extended_" + sl, "orbital", ext, spin=sl)
    rs = IndexSpace("extended_" + sr, "orbital", ext, spin=sr)
    p, q = Index("P", ls), Index("Q", rs)
    u, v = Index("U", ls), Index("V", rs)
    a, b = Index("A", aux), Index("B", aux)

    def field(name: str, *axes: Index, differentiable: bool = True) -> Node:
        return input_tensor(
            name, TensorSpec(axes, role="input", differentiable=differentiable)
        )

    fock_l = field("fock_left", p, u)
    exchange_l = field("exchange_left", p, u)
    fock_r = fock_l if same_spin else field("fock_right", q, v)
    exchange_r = exchange_l if same_spin else field("exchange_right", q, v)
    il_full = field("select_i_full", p, differentiable=False)
    ir_full = field("select_j_full", q, differentiable=False)
    s = None if same_spin else field("cross_overlap", p, q)

    cl = {
        k: field(f"{k}_left", a, p)
        for k in (
            "fit",
            "raw_geminal",
            "raw_squared_geminal",
            "raw_double_commutator",
        )
    }
    cr = {
        k: field(f"{k}_right", a, q)
        for k in (
            "fit",
            "raw_geminal",
            "raw_squared_geminal",
            "raw_double_commutator",
        )
    }
    xl = {
        k: field(f"fock_{k}_left", a, p)
        for k in ("fit", "raw_geminal", "raw_squared_geminal")
    }
    xr = {
        k: field(f"fock_{k}_right", a, q)
        for k in ("fit", "raw_geminal", "raw_squared_geminal")
    }
    mid = {
        op: field("metric_" + op, a, b)
        for op in ("geminal", "squared_geminal", "double_commutator")
    }

    def dress(matrix: Node) -> Node:
        if s is None:
            return add(matrix, transpose(matrix, (1, 0)), coefficients=("1/4", "-1/4"))
        transposed_spin = einsum("PV,UV->PU", s, matrix)
        return add(
            matrix,
            einsum("PU,UQ->PQ", transposed_spin, s),
            coefficients=(Fraction(3, 8), Fraction(1, 8)),
        )

    def fitted(k: str, tile_l: dict[str, Node], tile_r: dict[str, Node]) -> Node:
        return robust_fitted_operator(
            tile_l["fit"],
            tile_l["raw_" + k],
            tile_r["fit"],
            tile_r["raw_" + k],
            mid[k],
        )

    def action(a_l: Node, a_r: Node, matrix: Node) -> Node:
        return add(einsum("PU,UQ->PQ", a_l, matrix), einsum("PV,QV->PQ", matrix, a_r))

    def dot(x: Node, y: Node) -> Node:
        return einsum("PQ,PQ->", x, y)

    chi = dress(einsum("P,Q->PQ", il_full, ir_full))
    f = dress(fitted("geminal", cl, cr))
    ff = dress(fitted("squared_geminal", cl, cr))
    uf = dress(fitted("double_commutator", cl, cr))
    qf = _symbolic_strong_projector(f, p, q, no, nr, obs, ext)
    b_energy = add(
        dot(chi, uf),
        dot(ff, action(add(fock_l, exchange_l), add(fock_r, exchange_r), chi)),
        dot(f, action(exchange_l, exchange_r, f)),
        dot(qf, action(fock_l, fock_r, qf)),
        dot(f, action(fock_l, fock_r, f)),
        coefficients=(1, 1, -1, 1, -1),
    )

    def fock_dressed(k: str) -> Node:
        return dress(add(fitted(k, xl, cr), fitted(k, cl, xr)))

    x = add(
        dot(chi, fock_dressed("squared_geminal")),
        dot(add(f, qf, coefficients=(1, -1)), fock_dressed("geminal")),
        coefficients=(1, -1),
    )

    normalization = Fraction(1, 2) if same_spin else 1
    return Program(
        {
            "b_energy": add(b_energy, coefficients=(normalization,)),
            "x_fock_energy": add(x, coefficients=(normalization,)),
        },
        provenance={
            "operation": "fixed-cusp UCCSD-F12b common B and occupied-Fock/X (2D pair-sliced)",
            "channel": channel,
        },
    )


_REP_NA = 2
_REP_NB = 3
_REP_OBS = 7
_REP_CABS = 4
_REP_AUX = 5


def _quadratic_shape_spec(channel: str) -> RuntimeShapeSpec:
    ext = _REP_OBS + _REP_CABS
    if channel in ("alpha_alpha", "beta_beta"):
        spin = "alpha" if channel == "alpha_alpha" else "beta"
        part = SpacePartition(
            boundaries={0: "0", _REP_NA: "nocc", _REP_OBS: "obs", ext: "ri"},
            extents={
                (0, _REP_NA): "nocc",
                (_REP_NA, _REP_OBS): "nvir",
                (_REP_NA, ext): "ext_l",
                (_REP_OBS, ext): "cabs",
                (0, _REP_OBS): "obs",
                (0, ext): "ri",
            },
        )
        return RuntimeShapeSpec.from_spaces(
            ("nocc", "nvir", "cabs", "aux"),
            derived=(
                ("obs", "checked_add(nocc, nvir)"),
                ("ri", "checked_add(obs, cabs)"),
                ("ext_l", "checked_add(nvir, cabs)"),
            ),
            simple_spaces={"f12_fitting_basis": "aux"},
            partitions={f"extended_{spin}": part},
        )
    pa = SpacePartition(
        boundaries={0: "0", _REP_NA: "na", _REP_OBS: "obs", ext: "ri"},
        extents={
            (0, _REP_NA): "na",
            (_REP_NA, _REP_OBS): "va",
            (_REP_NA, ext): "ext_a",
            (_REP_OBS, ext): "cabs",
            (0, _REP_OBS): "obs",
            (0, ext): "ri",
        },
    )
    pb = SpacePartition(
        boundaries={0: "0", _REP_NB: "nb", _REP_OBS: "obs", ext: "ri"},
        extents={
            (0, _REP_NB): "nb",
            (_REP_NB, _REP_OBS): "vb",
            (_REP_NB, ext): "ext_b",
            (_REP_OBS, ext): "cabs",
            (0, _REP_OBS): "obs",
            (0, ext): "ri",
        },
    )
    return RuntimeShapeSpec.from_spaces(
        ("na", "nb", "obs", "cabs", "aux"),
        derived=(
            ("va", "obs - na"),
            ("vb", "obs - nb"),
            ("ri", "checked_add(obs, cabs)"),
            ("ext_a", "ri - na"),
            ("ext_b", "ri - nb"),
        ),
        simple_spaces={"f12_fitting_basis": "aux"},
        partitions={"extended_alpha": pa, "extended_beta": pb},
    )


def _quadratic_sliced_functions(
    channel: str, backend: str
) -> tuple[RuntimeAotFunction, ...]:
    left = (_REP_NA, _REP_OBS - _REP_NA, _REP_CABS)
    right = (
        left
        if channel in ("alpha_alpha", "beta_beta")
        else (_REP_NB, _REP_OBS - _REP_NB, _REP_CABS)
    )
    primal = unrestricted_fixed_geminal_quadratic_pair_sliced(
        left, right, _REP_AUX, channel=channel
    )
    vjp = transpose_program(primal, ("b_energy", "x_fock_energy")).program
    return (
        RuntimeAotFunction(
            f"ucc_f12_quad_{channel}",
            prepare_runtime_program(primal, backend=backend),
        ),
        RuntimeAotFunction(
            f"ucc_f12_quad_{channel}_vjp",
            prepare_runtime_program(vjp, backend=backend),
        ),
    )


def emit_uccsd_f12_quadratic_aot_cpu(
    *,
    channel: str = "alpha_beta",
    namespace: str = "generativeqc::cc::ucc_f12_quad_aot",
) -> str:
    """Emit dynamic-dimension FP64 C++/BLAS AOT kernels for 2D-sliced UCCSD-F12b B/X + VJP."""
    return emit_runtime_aot_cpu(
        _quadratic_sliced_functions(channel, "cpu"),
        _quadratic_shape_spec(channel),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.uccsd_f12_quadratic; do not edit.",
    )


def emit_uccsd_f12_quadratic_aot_cuda(
    *,
    channel: str = "alpha_beta",
    namespace: str = "generativeqc::cc::ucc_f12_quad_cuda_aot",
) -> str:
    """Emit dynamic-dimension FP64 CUDA/cuBLAS AOT kernels for 2D-sliced UCCSD-F12b B/X + VJP."""
    return emit_runtime_aot_cuda(
        _quadratic_sliced_functions(channel, "cuda"),
        _quadratic_shape_spec(channel),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.uccsd_f12_quadratic; do not edit.",
    )
