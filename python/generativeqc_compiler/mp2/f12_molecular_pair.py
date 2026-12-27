"""Restricted 3C(FIX) molecular DF pair contraction, AD, and AOT lowering (#3200)."""

from __future__ import annotations

from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.ir import (
    Node,
    add,
    broadcast,
    einsum,
    input_tensor,
    power,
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
    emit_runtime_aot_cpu_split,
    emit_runtime_aot_cuda,
    emit_runtime_aot_cuda_split,
    prepare_runtime_program,
)
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

from .f12_pairs import restricted_pair_functional

# Distinct representative extents so every slice boundary maps uniquely.
PAIR_REP_OCC = 2
PAIR_REP_VIR = 3
PAIR_REP_CABS = 4
PAIR_REP_AUX = 5


def _dot(left: Node, right: Node) -> Node:
    return einsum("xy,xy->", left, right)


def _fitted_blocks(
    orbital: IndexSpace,
    auxiliaries: int,
    occupied: int,
    obs: int,
    diagonal: bool,
    *,
    pair_prefix: str = "",
    prefactored_metric: bool = False,
) -> dict[str, Node]:
    ri = orbital.size
    aux = Index("aux_p", IndexSpace("fitting_basis", "auxiliary", auxiliaries))
    orb = Index("orb_p", orbital)
    inputs: dict[str, Node] = {}

    def source(name: str, axes: tuple[Index, ...]) -> Node:
        if name not in inputs:
            inputs[name] = input_tensor(
                name, TensorSpec(axes, role="input", differentiable=True)
            )
        return inputs[name]

    def sides(name: str) -> tuple[Node, Node]:
        name = pair_prefix + name
        left = source(name + "_i", (aux, orb))
        return left, left if diagonal else source(name + "_j", (aux, orb))

    def columns(value: Node, lo: int, hi: int) -> Node:
        if (lo, hi) == (0, ri):
            return value
        return slice_tensor(value, ((0, auxiliaries), (lo, hi)))

    dl, dr = sides("fit")
    result = {}
    for name, operator, (a, b), (c, d) in (
        ("geminal", "f12", (0, ri), (0, ri)),
        ("squared_occ_ri", "f12_squared", (0, occupied), (0, ri)),
        ("squared_ri_occ", "f12_squared", (0, ri), (0, occupied)),
        ("geminal_coulomb", "f12_over_coulomb", (0, occupied), (0, occupied)),
        ("double_commutator", "double_commutator", (0, occupied), (0, occupied)),
        ("coulomb_obs", "coulomb", (0, obs), (0, obs)),
        ("coulomb_oc", "coulomb", (0, occupied), (obs, ri)),
        ("coulomb_co", "coulomb", (obs, ri), (0, occupied)),
    ):
        if operator == "coulomb":
            _, ro = sides("raw_" + operator)
            left, right = columns(dl, a, b), columns(ro, c, d)
            result[name] = einsum("al,ar->lr", left, right)
        elif prefactored_metric:
            lo = source(pair_prefix + "raw_" + operator + "_i", (aux, orb))
            res_r = source(
                pair_prefix + "res_" + operator + ("_i" if diagonal else "_j"),
                (aux, orb),
            )
            result[name] = add(
                einsum("al,ar->lr", columns(dl, a, b), columns(res_r, c, d)),
                einsum("bl,br->lr", columns(lo, a, b), columns(dr, c, d)),
            )
        else:
            lo, ro = sides("raw_" + operator)
            left, right = columns(dl, a, b), columns(ro, c, d)
            metric = source("metric_" + operator, (aux, Index("aux_q", aux.space)))
            result[name] = robust_fitted_operator(
                left, columns(lo, a, b), columns(dr, c, d), right, metric
            )
    return result


def projected_f12_pair(
    occupied: int,
    virtuals: int,
    cabs: int,
    *,
    diagonal: bool,
    auxiliaries: int | None = None,
    prefactored_metric: bool = False,
) -> Program:
    """Assemble V, X, B, C and the spin-adapted 3C(FIX) increment from MO/DF blocks."""
    if type(diagonal) is not bool or any(
        type(n) is not int or n < 1 for n in (occupied, virtuals, cabs)
    ):
        raise ValueError(
            "Positive orbital spaces and a boolean diagonal flag are required"
        )
    obs = occupied + virtuals
    ri = obs + cabs
    orbital = IndexSpace("extended_orbital", "orbital", ri)
    occ, vir, orb, comp, full = (
        (0, occupied),
        (occupied, obs),
        (0, obs),
        (obs, ri),
        (0, ri),
    )

    if auxiliaries is not None and (type(auxiliaries) is not int or auxiliaries < 1):
        raise ValueError("Positive auxiliary dimension is required")
    projected = (
        {}
        if auxiliaries is None
        else _fitted_blocks(
            orbital,
            auxiliaries,
            occupied,
            obs,
            diagonal,
            prefactored_metric=prefactored_metric,
        )
    )

    def feed(name: str, *bounds: tuple[int, int], control: bool = False) -> Node:
        if name in projected:
            return projected[name]
        axes = tuple(
            Index(label, orbital, start, stop)
            for label, (start, stop) in zip("xy", bounds, strict=False)
        )
        return input_tensor(
            name, TensorSpec(axes, role="input", differentiable=not control)
        )

    def view(value: Node, rows: tuple[int, int], columns: tuple[int, int]) -> Node:
        x, y = value.spec.indices
        return slice_tensor(
            value,
            (
                (rows[0] - x.start, rows[1] - x.start),
                (columns[0] - y.start, columns[1] - y.start),
            ),
        )

    def swapped(value: Node) -> Node:
        return transpose(value, (1, 0))

    def selected(matrix: Node, left: Node, right: Node) -> Node:
        return einsum("x,x->", einsum("xy,y->x", matrix, right), left)

    i = feed("select_i", occ, control=True)
    j = i if diagonal else feed("select_j", occ, control=True)
    fock, exchange = feed("fock", full, full), feed("exchange", full, full)
    gem = feed("geminal", full, full)
    gem_t = swapped(gem)
    f2_left = feed("squared_occ_ri", occ, full)
    f2_right = feed("squared_ri_occ", full, occ)
    fg, uf = feed("geminal_coulomb", occ, occ), feed("double_commutator", occ, occ)
    g_obs = feed("coulomb_obs", orb, orb)
    g_oc, g_co = feed("coulomb_oc", occ, comp), feed("coulomb_co", comp, occ)
    f_orb, f_oc, f_co = view(gem, orb, orb), view(gem, occ, comp), view(gem, comp, occ)
    fk = add(view(fock, occ, full), view(exchange, occ, full))
    f_vc = view(fock, vir, comp)
    coupling = add(
        einsum("aq,bq->ab", view(gem, vir, comp), f_vc),
        einsum("aq,qb->ab", f_vc, view(gem, comp, vir)),
    )
    f_oo, f_pp = view(fock, occ, occ), view(fock, orb, orb)
    occupied_sum = add(selected(f_oo, i, i), selected(f_oo, j, j))
    eps = einsum("aa->a", view(fock, vir, vir))
    vv = coupling.spec.indices
    gap = add(
        broadcast(eps, vv, (0,)),
        broadcast(eps, vv, (1,)),
        broadcast(occupied_sum, vv, ()),
        coefficients=(1, 1, -1),
    )
    terms = {
        "c_direct": coupling,
        "occupied_fock_sum": occupied_sum,
        "inverse_gap": power(gap, -1),
        "g": view(g_obs, vir, vir),
    }

    def b_left(f: Node) -> tuple[Node, ...]:
        f_vo = view(f, vir, orb)
        return (
            einsum("xs,sy->xy", f, exchange),
            einsum("xs,sy->xy", view(f, occ, full), fock),
            einsum("xs,sy->xy", view(f, comp, occ), f_oo),
            einsum("xs,sy->xy", f_vo, f_pp),
            einsum("xs,ys->xy", view(f, comp, full), view(fock, occ, full)),
            einsum("xs,sy->xy", f_vo, view(fock, orb, comp)),
        )

    def b_overlap(actions: tuple[Node, ...], other: Node) -> Node:
        blocks = (
            other,
            view(other, occ, full),
            view(other, comp, occ),
            view(other, vir, orb),
            view(other, comp, occ),
            view(other, vir, comp),
        )
        return add(
            *(_dot(x, y) for x, y in zip(actions, blocks, strict=True)),
            coefficients=(-1, -1, 1, -1, -2, -2),
        )

    left, left_t = b_left(gem), b_left(gem_t)
    targets = [("direct", i, j, gem, gem_t)]
    if not diagonal:
        terms["c_exchange"] = swapped(coupling)
        targets.append(("exchange", j, i, gem_t, gem))
    for suffix, m, n, rhs, rhs_t in targets:
        ro = view(rhs, orb, orb)
        roc, rco = view(rhs, occ, comp), view(rhs, comp, occ)
        terms["v_" + suffix] = add(
            selected(fg, m, n),
            _dot(g_obs, ro),
            _dot(g_oc, roc),
            _dot(g_co, rco),
            coefficients=(1, -1, -1, -1),
        )
        terms["x_" + suffix] = add(
            selected(view(f2_left, occ, occ), m, n),
            _dot(f_orb, ro),
            _dot(f_oc, roc),
            _dot(f_co, rco),
            coefficients=(1, -1, -1, -1),
        )
        squared_m = einsum("x,xy->y", m, f2_left)
        squared_n = einsum("xy,y->x", f2_right, n)
        fk_m = einsum("x,xy->y", m, fk)
        fk_n = einsum("x,xy->y", n, fk)
        terms["b_" + suffix] = add(
            selected(uf, m, n),
            einsum("a,a->", squared_m, fk_n),
            einsum("a,a->", squared_n, fk_m),
            b_overlap(left, rhs),
            b_overlap(left_t, rhs_t),
        )
    return Program(
        {**terms, "pair_energy": restricted_pair_functional(terms, diagonal=diagonal)},
        provenance={
            "method": "restricted DF-MP2-F12/3C(FIX) ordered-pair projection",
            "basis": "orthonormal OBS plus CABS",
            "units": "Hartree for pair_energy",
        },
    )


def molecular_pair_shape_spec(
    rep_occ: int = PAIR_REP_OCC,
    rep_vir: int = PAIR_REP_VIR,
    rep_cabs: int = PAIR_REP_CABS,
) -> RuntimeShapeSpec:
    """Symbolic runtime shape spec for RHF molecular DF 3C(FIX) pair AOT."""
    rep_obs = rep_occ + rep_vir
    rep_ri = rep_obs + rep_cabs
    return RuntimeShapeSpec.from_spaces(
        dimensions=("occ", "vir", "cabs", "aux"),
        derived=(
            ("obs", "checked_add(occ, vir)"),
            ("ri", "checked_add(obs, cabs)"),
        ),
        simple_spaces={"fitting_basis": "aux"},
        partitions={
            "extended_orbital": SpacePartition(
                boundaries={0: "0", rep_occ: "occ", rep_obs: "obs", rep_ri: "ri"},
                extents={
                    (0, rep_occ): "occ",
                    (rep_occ, rep_obs): "vir",
                    (0, rep_obs): "obs",
                    (rep_obs, rep_ri): "cabs",
                    (0, rep_ri): "ri",
                },
            )
        },
    )


def _molecular_pair_aot_functions(
    backend: str, *, prefactored_metric: bool = False
) -> tuple[RuntimeAotFunction, ...]:
    occ, vir, cabs, aux = PAIR_REP_OCC, PAIR_REP_VIR, PAIR_REP_CABS, PAIR_REP_AUX
    diag = projected_f12_pair(
        occ,
        vir,
        cabs,
        diagonal=True,
        auxiliaries=aux,
        prefactored_metric=prefactored_metric,
    )
    diag_vjp = transpose_program(diag, ("pair_energy",)).program
    off = projected_f12_pair(
        occ,
        vir,
        cabs,
        diagonal=False,
        auxiliaries=aux,
        prefactored_metric=prefactored_metric,
    )
    off_vjp = transpose_program(off, ("pair_energy",)).program
    return (
        RuntimeAotFunction(
            "mp2_f12_diag", prepare_runtime_program(diag, backend=backend)
        ),
        RuntimeAotFunction(
            "mp2_f12_diag_vjp", prepare_runtime_program(diag_vjp, backend=backend)
        ),
        RuntimeAotFunction(
            "mp2_f12_offdiag", prepare_runtime_program(off, backend=backend)
        ),
        RuntimeAotFunction(
            "mp2_f12_offdiag_vjp", prepare_runtime_program(off_vjp, backend=backend)
        ),
    )


def emit_molecular_pair_aot_cpu(
    *,
    prefactored_metric: bool = False,
    namespace: str = "generativeqc::f12::mp2_pair_generated",
) -> str:
    """Emit dynamic-dimension C++/BLAS AOT kernels for RHF molecular DF MP2-F12/3C(FIX) + VJP."""
    return emit_runtime_aot_cpu(
        _molecular_pair_aot_functions("cpu", prefactored_metric=prefactored_metric),
        molecular_pair_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.f12_molecular_pair (#3200); do not edit.",
    )


def emit_molecular_pair_aot_cuda(
    *,
    prefactored_metric: bool = False,
    namespace: str = "generativeqc::f12::mp2_pair_cuda_generated",
) -> str:
    """Emit dynamic-dimension CUDA/cuBLAS AOT kernels for RHF molecular DF MP2-F12/3C(FIX) + VJP."""
    return emit_runtime_aot_cuda(
        _molecular_pair_aot_functions("cuda", prefactored_metric=prefactored_metric),
        molecular_pair_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.f12_molecular_pair (#3200); do not edit.",
    )


def emit_molecular_pair_aot_cpu_split(
    *,
    header_include: str,
    shard_count: int = 2,
    prefactored_metric: bool = False,
    namespace: str = "generativeqc::f12::mp2_pair_generated",
) -> tuple[str, tuple[str, ...]]:
    """Emit compact declaration header + parallel CPU `.cpp` shards for RHF MP2-F12."""
    return emit_runtime_aot_cpu_split(
        _molecular_pair_aot_functions("cpu", prefactored_metric=prefactored_metric),
        molecular_pair_shape_spec(),
        namespace=namespace,
        header_include=header_include,
        shard_count=shard_count,
        banner="Generated by generativeqc_compiler.mp2.f12_molecular_pair (#3200); do not edit.",
    )


def emit_molecular_pair_aot_cuda_split(
    *,
    header_include: str,
    shard_count: int = 2,
    prefactored_metric: bool = False,
    namespace: str = "generativeqc::f12::mp2_pair_cuda_generated",
) -> tuple[str, tuple[str, ...]]:
    """Emit compact declaration header + parallel CUDA `.cu` shards for RHF MP2-F12."""
    return emit_runtime_aot_cuda_split(
        _molecular_pair_aot_functions("cuda", prefactored_metric=prefactored_metric),
        molecular_pair_shape_spec(),
        namespace=namespace,
        header_include=header_include,
        shard_count=shard_count,
        banner="Generated by generativeqc_compiler.mp2.f12_molecular_pair (#3200); do not edit.",
    )
