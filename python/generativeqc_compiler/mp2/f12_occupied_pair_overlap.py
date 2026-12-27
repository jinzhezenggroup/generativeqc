"""Strong-orthogonality projected geminal rows linking distinct restricted occupied pairs."""

from __future__ import annotations

from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.ir import (
    Node,
    add,
    einsum,
    input_tensor,
    reshape,
    slice_tensor,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    SpacePartition,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

from .f12_molecular_pair import _fitted_blocks

_REP_OCC = 2
_REP_VIR = 3
_REP_CABS = 4
_REP_AUX = 5


def occupied_pair_vx(
    occupied: int,
    virtual: int,
    cabs: int,
    auxiliary: int,
    *,
    bra_diagonal: bool,
    ket_diagonal: bool,
) -> Program:
    """Compute V_mn,kl and X_mn,kl, including independent bra and ket pairs.

    V inserts Coulomb on the bra and the geminal on the ket. X inserts the
    geminal on both sides. Resolve the identity in OBS plus CABS; Q12 removes
    OBS×OBS and the two occupied×CABS exchange-related sectors. The projector
    uses all occupied orbitals, including inactive orbitals if present.
    Separate bra and ket factors share physical operator metrics. When one MO
    appears on both sides, accumulate all returned weights on that orbital.
    """
    if any(type(n) is not int or n < 1 for n in (occupied, virtual, cabs, auxiliary)):
        raise ValueError(
            "positive occupied, virtual, complementary and auxiliary sizes required"
        )
    if any(type(k) is not bool for k in (bra_diagonal, ket_diagonal)):
        raise ValueError("both pair selection flags must be booleans")
    obs = occupied + virtual
    extended = obs + cabs
    space = IndexSpace("extended_orbital", "orbital", extended)
    bra = _fitted_blocks(
        space, auxiliary, occupied, obs, bra_diagonal, pair_prefix="bra_"
    )
    ket = _fitted_blocks(
        space, auxiliary, occupied, obs, ket_diagonal, pair_prefix="ket_"
    )
    i = Index("x", space, 0, occupied)
    control = TensorSpec((i,), role="input", differentiable=False)
    k = input_tensor("select_k", control)
    l = k if ket_diagonal else input_tensor("select_l", control)

    def select(matrix: Node) -> Node:
        return einsum("x,x->", einsum("xy,y->x", matrix, l), k)

    def block(g: Node, first: tuple[int, int], second: tuple[int, int]) -> Node:
        return slice_tensor(g, (first, second))

    sectors = (
        ((0, obs), (0, obs)),
        ((0, occupied), (obs, extended)),
        ((obs, extended), (0, occupied)),
    )
    right = tuple(block(ket["geminal"], *s) for s in sectors)
    f = tuple(block(bra["geminal"], *s) for s in sectors)
    g = (bra["coulomb_obs"], bra["coulomb_oc"], bra["coulomb_co"])

    def project(direct: Node, left: tuple[Node, ...]) -> Node:
        products = tuple(
            einsum("xy,xy->", a, b) for a, b in zip(left, right, strict=True)
        )
        return add(select(direct), *products, coefficients=(1, -1, -1, -1))

    direct_square = block(bra["squared_occ_ri"], (0, occupied), (0, occupied))
    return Program(
        {"v": project(bra["geminal_coulomb"], g), "x": project(direct_square, f)},
        provenance={
            "operation": "off-diagonal occupied-pair projected V and X",
            "density_fitting": "robust real spatial geminal and operator product; Coulomb metric for all coefficient fits",
        },
    )


def all_occupied_vx(occupied: int, virtual: int, cabs: int, auxiliary: int) -> Program:
    """Complete small-molecule occupied V/X tables on shared DF sources.

    Reuse the geminal pair panels for all bra and ket pairs. The largest
    intermediate contains (occupied,occupied,extended,extended) entries.
    For larger systems the per-pair constructor limits working memory.
    """
    if any(type(n) is not int or n < 1 for n in (occupied, virtual, cabs, auxiliary)):
        raise ValueError(
            "positive occupied, virtual, complementary and auxiliary sizes required"
        )
    o = occupied
    n = o + virtual
    r = n + cabs
    aux = IndexSpace("auxiliary", "auxiliary", auxiliary)
    occ = IndexSpace("occupied", "occupied", o)
    ext = IndexSpace("extended", "orbital", r)
    p, q = Index("p", aux), Index("q", aux)
    i, j = Index("i", occ), Index("j", ext)

    def source(name: str, *axes: Index) -> Node:
        return input_tensor(name, TensorSpec(axes, role="input", differentiable=True))

    d = source("fit", p, i, j)
    cn = source("raw_coulomb", p, i, j)

    def robust(name: str, end: int) -> Node:
        a = source("raw_" + name, p, i, j)
        k = source("metric_" + name, p, q)
        ds = d
        if end < r:
            ds = slice_tensor(ds, ((0, auxiliary), (0, o), (0, end)))
            a = slice_tensor(a, ((0, auxiliary), (0, o), (0, end)))
        kd = einsum("PQ,Qjs->Pjs", k, ds)
        return add(
            einsum("Pir,Pjs->ijrs", ds, a),
            einsum("Pir,Pjs->ijrs", a, ds),
            einsum("Pir,Pjs->ijrs", ds, kd),
            coefficients=(1, 1, -1),
        )

    gf = robust("f12_over_coulomb", o)
    f2 = robust("f12_squared", o)
    g = einsum("Pir,Pjs->ijrs", d, cn)
    f = robust("f12", r)
    sectors = (((0, n), (0, n)), ((0, o), (n, r)), ((n, r), (0, o)))

    def corr(x: Node, y: Node) -> Node:
        return einsum("ijab,klab->ijkl", x, y)

    def project(direct: Node, left: Node) -> Node:
        sums = []
        for x, y in sectors:
            bounds = ((0, o), (0, o), x, y)
            sums.append(corr(slice_tensor(left, bounds), slice_tensor(f, bounds)))
        # The occupied segment of the extended-frame index is the active
        # occupied index in the full-pair product at this closed-shell endpoint.
        direct = reshape(direct, sums[0].spec.indices)
        return add(direct, *sums, coefficients=(1, -1, -1, -1))

    return Program(
        {"v": project(gf, g), "x": project(f2, f)},
        provenance={
            "operation": "full multi-occupied projected geminal V/X tables; shared robust fitting and occupied pair panels"
        },
    )


def _all_vx_shape_spec() -> RuntimeShapeSpec:
    obs = _REP_OCC + _REP_VIR
    ri = obs + _REP_CABS
    return RuntimeShapeSpec.from_spaces(
        ("occ", "vir", "cabs", "aux"),
        derived=(("obs", "checked_add(occ, vir)"), ("ri", "checked_add(obs, cabs)")),
        simple_spaces={"occupied": "occ", "auxiliary": "aux"},
        partitions={
            "extended": SpacePartition(
                boundaries={0: "0", _REP_OCC: "occ", obs: "obs", ri: "ri"},
                extents={
                    (0, _REP_OCC): "occ",
                    (0, obs): "obs",
                    (obs, ri): "cabs",
                    (0, ri): "ri",
                },
            )
        },
    )


def _all_vx_functions(backend: str) -> tuple[RuntimeAotFunction, ...]:
    primal = all_occupied_vx(_REP_OCC, _REP_VIR, _REP_CABS, _REP_AUX)
    vjp = transpose_program(primal, ("v", "x")).program
    return (
        RuntimeAotFunction(
            "all_occupied_vx", prepare_runtime_program(primal, backend=backend)
        ),
        RuntimeAotFunction(
            "all_occupied_vx_vjp", prepare_runtime_program(vjp, backend=backend)
        ),
    )


def emit_all_occupied_vx_aot_cpu(
    *, namespace: str = "generativeqc::f12::all_vx_aot"
) -> str:
    """Emit dynamic-dimension FP64 C++/BLAS AOT kernels for full occupied V/X + VJP."""
    return emit_runtime_aot_cpu(
        _all_vx_functions("cpu"),
        _all_vx_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.f12_occupied_pair_overlap; do not edit.",
    )


def emit_all_occupied_vx_aot_cuda(
    *, namespace: str = "generativeqc::f12::all_vx_cuda_aot"
) -> str:
    """Emit dynamic-dimension FP64 CUDA/cuBLAS AOT kernels for full occupied V/X + VJP."""
    return emit_runtime_aot_cuda(
        _all_vx_functions("cuda"),
        _all_vx_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.f12_occupied_pair_overlap; do not edit.",
    )
