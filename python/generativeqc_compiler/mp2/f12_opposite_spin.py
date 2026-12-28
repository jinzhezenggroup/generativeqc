"""UHF opposite-spin SP 3C(FIX) geminal projection, AD, and runtime-shape AOT (#3200).

Uses symbolic ``slice_tensor`` + ``scatter_add`` subspace projections instead
of static-length indicator masks so both primal and reverse-mode VJP compile
directly to dynamic runtime dimensions on CPU/BLAS and CUDA/cuBLAS.
"""

from __future__ import annotations

from fractions import Fraction

from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.ir import (
    Node,
    add,
    broadcast,
    einsum,
    input_tensor,
    multiply,
    power,
    scatter_add,
    slice_tensor,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.robust_density_fit import robust_fitted_operator
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    SpacePartition,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cpu_split,
    emit_runtime_aot_cuda,
    emit_runtime_aot_cuda_split,
    prepare_runtime_program,
)
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

# Distinct representative boundaries so every alpha/beta slice offset is unique.
OPP_REP_NA = 2
OPP_REP_NB = 3
OPP_REP_OBS = 6
OPP_REP_EXT = 10
OPP_REP_AUX = 5


def _embed_subblock(
    matrix: Node,
    row_range: tuple[int, int],
    col_range: tuple[int, int],
    row_target: Index,
    col_target: Index,
) -> Node:
    """Project a matrix onto ``row_range x col_range`` inside ``row_target x col_target``."""
    sub = slice_tensor(matrix, (row_range, col_range))
    r_embedded = scatter_add(sub, 0, tuple(range(*row_range)), row_target)
    return scatter_add(r_embedded, 1, tuple(range(*col_range)), col_target)


def opposite_spin_projected_pair(
    na: int,
    nb: int,
    obs: int,
    extended: int,
    *,
    auxiliaries: int | None = None,
    prefactored_metric: bool = False,
) -> Program:
    """Unordered alpha-i/beta-j 3C(FIX) pair in separate spin frames spanning the same RI space."""
    if any(type(n) is not int for n in (na, nb, obs, extended)) or not (
        0 < na < obs and 0 < nb < obs < extended
    ):
        raise ValueError("Both spins need occupied and virtual OBS and a common CABS")
    ls = IndexSpace("extended_alpha", "orbital", extended, spin="alpha")
    rs = IndexSpace("extended_beta", "orbital", extended, spin="beta")
    p, u = Index("p", ls), Index("u", ls)
    q, v = Index("q", rs), Index("v", rs)

    def field(name: str, *axes: Index) -> Node:
        return input_tensor(name, TensorSpec(axes, role="input", differentiable=True))

    i = input_tensor("select_i", TensorSpec((p,), role="input", differentiable=False))
    j = input_tensor("select_j", TensorSpec((q,), role="input", differentiable=False))
    sab = field("cross_overlap", p, q)
    fa, fb = field("fock_alpha", p, u), field("fock_beta", q, v)
    ka, kb = field("exchange_alpha", p, u), field("exchange_beta", q, v)

    def weight(column: Node) -> Node:
        flipped = einsum("pv,uv->pu", sab, column)
        flipped = einsum("pu,uq->pq", flipped, sab)
        return add(column, flipped, coefficients=(Fraction(3, 8), Fraction(1, 8)))

    def dot(a: Node, b: Node) -> Node:
        return einsum("pq,pq->", a, b)

    def action(a: Node, b: Node, t: Node) -> Node:
        return add(einsum("pu,uq->pq", a, t), einsum("pv,qv->pq", t, b))

    if auxiliaries is not None and (type(auxiliaries) is not int or auxiliaries < 1):
        raise ValueError(
            "A density-fitted opposite-spin pair needs a positive fit space"
        )
    if auxiliaries is not None:
        fit_space = IndexSpace("fitting_basis", "auxiliary", auxiliaries)
        aux_a, aux_b = Index("a", fit_space), Index("b", fit_space)
        dl, dr = field("fit_i_alpha", aux_a, p), field("fit_j_beta", aux_a, q)

    def block(name: str) -> Node:
        if auxiliaries is None:
            return field(name, p, q)
        if name == "coulomb":
            raw_right = field("raw_" + name + "_j_beta", aux_a, q)
            return einsum("ap,aq->pq", dl, raw_right)
        if prefactored_metric:
            res_right = field("res_" + name + "_j_beta", aux_a, q)
            raw_left = field("raw_" + name + "_i_alpha", aux_a, p)
            return add(
                einsum("ap,aq->pq", dl, res_right),
                einsum("bp,bq->pq", raw_left, dr),
            )
        raw_right = field("raw_" + name + "_j_beta", aux_a, q)
        return robust_fitted_operator(
            dl,
            field("raw_" + name + "_i_alpha", aux_a, p),
            dr,
            raw_right,
            field("metric_" + name, aux_a, aux_b),
        )

    w = weight(einsum("p,q->pq", i, j))
    g = block("coulomb")
    f = weight(block("geminal"))
    ff = weight(block("squared_geminal"))
    uf = weight(block("double_commutator"))
    # Strong-orthogonality projection Q = (1 - O1)(1 - O2) - V1 V2 using symbolic
    # slice + scatter_add (no fixed-length indicator mask constant).
    qf = add(
        _embed_subblock(f, (na, extended), (nb, extended), p, q),
        _embed_subblock(f, (na, obs), (nb, obs), p, q),
        coefficients=(1, -1),
    )
    pf = add(f, qf, coefficients=(1, -1))
    linear = add(dot(block("geminal_coulomb"), w), dot(g, pf), coefficients=(1, -1))
    norm = add(dot(w, ff), dot(f, pf), coefficients=(1, -1))
    b = add(
        dot(w, uf),
        dot(ff, action(add(fa, ka), add(fb, kb), w)),
        dot(f, action(ka, kb, f)),
        dot(qf, action(fa, fb, qf)),
        dot(f, action(fa, fb, f)),
        coefficients=(1, 1, -1, 1, -1),
    )
    ranges = ((na, obs), (nb, obs))
    coupling = slice_tensor(action(fa, fb, qf), ranges)
    gvv = slice_tensor(g, ranges)
    sum_occupied = add(einsum("p,pu,u->", i, fa, i), einsum("q,qv,v->", j, fb, j))
    a_e = einsum("aa->a", slice_tensor(fa, ((na, obs), (na, obs))))
    b_e = einsum("bb->b", slice_tensor(fb, ((nb, obs), (nb, obs))))
    ab = coupling.spec.indices
    gap = add(
        broadcast(a_e, ab, (0,)),
        broadcast(b_e, ab, (1,)),
        broadcast(sum_occupied, ab, ()),
        coefficients=(1, 1, -1),
    )
    d = power(gap, -1)
    energy = add(
        linear,
        b,
        multiply(sum_occupied, norm),
        dot(multiply(coupling, d), add(gvv, coupling, coefficients=(2, 1))),
        coefficients=(2, 1, -1, -1),
    )
    conventional = add(dot(multiply(gvv, d), gvv), coefficients=(-1,))
    return Program(
        {"pair_energy": energy, "ordinary_pair_energy": conventional},
        provenance={
            "method": "UHF opposite-spin SP 3C(FIX), explicit spin-flipped geminal",
            "source_frame": "equal extended subspace, spin-dependent occupied/virtual partitions",
            "units": "Hartree; one ordered alpha/beta pair",
            "integrals": "three-center density fitted"
            if auxiliaries is not None
            else "supplied pair matrices",
        },
    )


def opposite_spin_shape_spec(
    rep_na: int = OPP_REP_NA,
    rep_nb: int = OPP_REP_NB,
    rep_obs: int = OPP_REP_OBS,
    rep_ext: int = OPP_REP_EXT,
) -> RuntimeShapeSpec:
    """Symbolic runtime shape spec for UHF opposite-spin 3C(FIX) AOT."""
    return RuntimeShapeSpec.from_spaces(
        dimensions=("na", "nb", "obs", "ri", "aux"),
        derived=(
            ("va", "obs - na"),
            ("vb", "obs - nb"),
            ("ext_a", "ri - na"),
            ("ext_b", "ri - nb"),
        ),
        simple_spaces={"fitting_basis": "aux"},
        partitions={
            "extended_alpha": SpacePartition(
                boundaries={0: "0", rep_na: "na", rep_obs: "obs", rep_ext: "ri"},
                extents={
                    (0, rep_na): "na",
                    (rep_na, rep_obs): "va",
                    (rep_na, rep_ext): "ext_a",
                    (0, rep_obs): "obs",
                    (0, rep_ext): "ri",
                },
            ),
            "extended_beta": SpacePartition(
                boundaries={0: "0", rep_nb: "nb", rep_obs: "obs", rep_ext: "ri"},
                extents={
                    (0, rep_nb): "nb",
                    (rep_nb, rep_obs): "vb",
                    (rep_nb, rep_ext): "ext_b",
                    (0, rep_obs): "obs",
                    (0, rep_ext): "ri",
                },
            ),
        },
        runtime_checks=(
            (
                "na > 0 && na < obs && nb > 0 && nb < obs && obs < ri",
                "invalid opposite-spin F12 dimensions: require 0 < na < obs, 0 < nb < obs, and obs < ri",
            ),
        ),
    )


def _opposite_spin_aot_functions(
    backend: str, *, with_df: bool = False, prefactored_metric: bool = False
) -> tuple[RuntimeAotFunction, ...]:
    aux = OPP_REP_AUX if with_df else None
    primal = opposite_spin_projected_pair(
        OPP_REP_NA,
        OPP_REP_NB,
        OPP_REP_OBS,
        OPP_REP_EXT,
        auxiliaries=aux,
        prefactored_metric=prefactored_metric,
    )
    vjp = transpose_program(primal, ("pair_energy", "ordinary_pair_energy")).program
    extra_checks = (
        (("aux > 0", "density-fitted opposite-spin F12 requires aux > 0"),)
        if with_df
        else ()
    )
    functions = (
        RuntimeAotFunction(
            "mp2_f12_opp_spin",
            prepare_runtime_program(primal, backend=backend),
            runtime_checks=extra_checks,
        ),
        RuntimeAotFunction(
            "mp2_f12_opp_spin_vjp",
            prepare_runtime_program(vjp, backend=backend),
            runtime_checks=extra_checks,
        ),
    )
    if backend != "cpu" or not with_df:
        return functions

    ordinary = Program(
        {"ordinary_pair_energy": primal.outputs["ordinary_pair_energy"]},
        provenance=primal.provenance,
    )
    ordinary_vjp = transpose_program(ordinary, ("ordinary_pair_energy",)).program
    return (
        *functions,
        RuntimeAotFunction(
            "mp2_f12_opp_spin_ordinary_vjp",
            prepare_runtime_program(ordinary_vjp, backend=backend),
            runtime_checks=extra_checks,
        ),
    )


def emit_opposite_spin_pair_aot_cpu(
    *,
    with_df: bool = False,
    prefactored_metric: bool = False,
    namespace: str = "generativeqc::f12::opp_spin_generated",
) -> str:
    """Emit dynamic-dimension C++/BLAS AOT kernels for UHF opposite-spin 3C(FIX) + VJP."""
    return emit_runtime_aot_cpu(
        _opposite_spin_aot_functions(
            "cpu", with_df=with_df, prefactored_metric=prefactored_metric
        ),
        opposite_spin_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.f12_opposite_spin (#3200); do not edit.",
    )


def emit_opposite_spin_pair_aot_cuda(
    *,
    with_df: bool = False,
    prefactored_metric: bool = False,
    namespace: str = "generativeqc::f12::opp_spin_cuda_generated",
) -> str:
    """Emit dynamic-dimension CUDA/cuBLAS AOT kernels for UHF opposite-spin 3C(FIX) + VJP."""
    return emit_runtime_aot_cuda(
        _opposite_spin_aot_functions(
            "cuda", with_df=with_df, prefactored_metric=prefactored_metric
        ),
        opposite_spin_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.f12_opposite_spin (#3200); do not edit.",
    )


def emit_opposite_spin_pair_aot_cpu_split(
    *,
    header_include: str,
    shard_count: int = 1,
    with_df: bool = False,
    prefactored_metric: bool = False,
    namespace: str = "generativeqc::f12::opp_spin_generated",
) -> tuple[str, tuple[str, ...]]:
    """Emit compact declaration header + compiled CPU `.cpp` shard(s) for UHF opposite-spin MP2-F12."""
    return emit_runtime_aot_cpu_split(
        _opposite_spin_aot_functions(
            "cpu", with_df=with_df, prefactored_metric=prefactored_metric
        ),
        opposite_spin_shape_spec(),
        namespace=namespace,
        header_include=header_include,
        shard_count=shard_count,
        banner="Generated by generativeqc_compiler.mp2.f12_opposite_spin (#3200); do not edit.",
    )


def emit_opposite_spin_pair_aot_cuda_split(
    *,
    header_include: str,
    shard_count: int = 1,
    with_df: bool = False,
    prefactored_metric: bool = False,
    namespace: str = "generativeqc::f12::opp_spin_cuda_generated",
) -> tuple[str, tuple[str, ...]]:
    """Emit compact declaration header + compiled CUDA `.cu` shard(s) for UHF opposite-spin MP2-F12."""
    return emit_runtime_aot_cuda_split(
        _opposite_spin_aot_functions(
            "cuda", with_df=with_df, prefactored_metric=prefactored_metric
        ),
        opposite_spin_shape_spec(),
        namespace=namespace,
        header_include=header_include,
        shard_count=shard_count,
        banner="Generated by generativeqc_compiler.mp2.f12_opposite_spin (#3200); do not edit.",
    )
