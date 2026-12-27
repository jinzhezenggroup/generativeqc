"""Compiler-owned pair-tiled CCSD-F12b matrix elements, residual, AD, and AOT (#3201).

Implements Knizia, Adler & Werner (J. Chem. Phys. 130, 054104 (2009),
Eqs. (4.123)-(4.127)) pair-tiled fixed-cusp CCSD-F12b contractions in TensorIR,
derives their exact Lambda-transpose and source-pullback VJPs automatically
via :func:`transpose_program`, and lowers both primal and adjoint programs to
dynamic-dimension CPU/BLAS and CUDA/cuBLAS AOT kernels.

Memory-bounded invariant: every prepared primal and VJP node is audited to
carry at most two virtual indices (never materializing a four-virtual tensor).
"""

from __future__ import annotations

from fractions import Fraction

from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.ir import Node, add, einsum, input_tensor, transpose
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

# Distinct representative extents for symbolic runtime-shape AOT lowering.
CC_F12_REP_OCC = 2
CC_F12_REP_VIR = 3
CC_F12_REP_OBS = 5
CC_F12_REP_AUX = 4
CC_F12_REP_LEFT = 2
CC_F12_REP_RIGHT = 3


def _source(name: str, *axes: Index) -> Node:
    return input_tensor(
        name,
        TensorSpec(
            axes, role="input", differentiable=True, representation="restricted_spatial"
        ),
    )


def _projected_v(direct: Node, geminal: Node, fit: Node, raw: Node) -> Node:
    right_action = einsum("rs,pvs->prv", geminal, raw)
    return add(direct, einsum("pur,prv->uv", fit, right_action), coefficients=(1, -1))


def standard_v_tile(obs: int, auxiliary: int, left: int, right: int) -> Program:
    """Return V_uv^mn for a fixed ordered geminal pair mn and two free orbital tiles.

    Uses the standard approximation ``1 - P_OBS(1) P_OBS(2)`` with DF Coulomb
    factors, never forming a four-virtual tensor.
    """
    if any(type(n) is not int or n < 1 for n in (obs, auxiliary, left, right)):
        raise ValueError(
            "positive OBS, auxiliary and free orbital tile dimensions required"
        )
    basis = IndexSpace("observable_orbitals", "orbital", obs)
    r, s = Index("r", basis), Index("s", basis)
    p = Index("p", IndexSpace("fitting_basis", "auxiliary", auxiliary))
    u = Index("u", IndexSpace("left_orbital_tile", "orbital", left))
    v = Index("v", IndexSpace("right_orbital_tile", "orbital", right))
    direct = _source("geminal_coulomb", u, v)
    f = _source("geminal_obs", r, s)
    fit = _source("fit_left", p, u, r)
    raw = _source("raw_coulomb_right", p, v, s)
    return Program(
        {"v": _projected_v(direct, f, fit, raw)},
        provenance={
            "operation": "standard projected CC-F12 V tile",
            "geminal_pairs": "one ordered pair; no fixed amplitude or spin weights applied",
        },
    )


def f12b_geminal_back_coupling(occupied: int, virtual: int) -> Program:
    """Extra F12b minus F12a geminal residual R_mn^ij for one fixed ordered pair mn.

    Knizia Eq. (4.127): ``V_ab^mn (t_ij^ab + t_i^a t_j^b) + V_ib^mn t_j^b + t_i^a V_aj^mn``,
    factored so no four-index disconnected ``t1 * t1`` intermediate is materialized.
    """
    if any(type(n) is not int or n < 1 for n in (occupied, virtual)):
        raise ValueError("positive occupied and virtual amplitude spaces required")
    occ = IndexSpace("occupied", "occupied", occupied)
    vir = IndexSpace("virtual", "virtual", virtual)
    i, j, a, b = Index("i", occ), Index("j", occ), Index("a", vir), Index("b", vir)
    vv, ov, vo = _source("v_vv", a, b), _source("v_ov", i, b), _source("v_vo", a, j)
    t1, t2 = _source("t1", i, a), _source("t2", i, j, a, b)
    connected = einsum("ab,ijab->ij", vv, t2)
    occupied_virtual = add(ov, einsum("ia,ab->ib", t1, vv))
    residual = add(
        connected,
        einsum("ib,jb->ij", occupied_virtual, t1),
        einsum("ia,aj->ij", t1, vo),
    )
    return Program(
        {"back_coupling": residual},
        provenance={
            "operation": "restricted CCSD-F12b extra geminal residual",
            "reference": "Knizia Eq. (4.127)",
        },
    )


def fixed_pair_cc_residual(occupied: int, virtual: int, *, diagonal: bool) -> Program:
    """Fixed-cusp correction to spatial CC singles/doubles for one unordered pair."""
    if type(diagonal) is not bool or any(
        type(n) is not int or n < 1 for n in (occupied, virtual)
    ):
        raise ValueError("positive active spaces and a boolean diagonal flag required")
    occ = IndexSpace("occupied", "occupied", occupied)
    vir = IndexSpace("virtual", "virtual", virtual)
    k, a, b = Index("k", occ), Index("a", vir), Index("b", vir)
    t1 = _source("t1", k, a)
    vv, ov, vo = _source("v_vv", a, b), _source("v_ov", k, b), _source("v_vo", a, k)
    c = _source("fock_coupling_vv", a, b)
    source = add(
        vv,
        c,
        einsum("ak,kb->ab", vo, t1),
        einsum("ka,kb->ab", t1, ov),
        coefficients=(1, 1, -1, -1),
    )
    selector_spec = TensorSpec(
        (k,), role="input", differentiable=False, representation="restricted_spatial"
    )
    m = input_tensor("select_m", selector_spec)
    if diagonal:
        outputs = {
            "doubles_mn": add(source, coefficients=(Fraction(1, 2),)),
            "singles_m": add(einsum("ak,k->a", vo, m), coefficients=(Fraction(1, 2),)),
        }
    else:
        n = input_tensor("select_n", selector_spec)
        outputs = {
            "doubles_mn": add(
                source,
                transpose(source, (1, 0)),
                coefficients=(Fraction(3, 8), Fraction(1, 8)),
            ),
            "singles_m": add(
                einsum("ak,k->a", vo, n),
                einsum("ka,k->a", ov, n),
                coefficients=(Fraction(5, 8), Fraction(-1, 8)),
            ),
            "singles_n": add(
                einsum("ak,k->a", vo, m),
                einsum("ka,k->a", ov, m),
                coefficients=(Fraction(-1, 8), Fraction(5, 8)),
            ),
        }
    return Program(
        outputs,
        provenance={
            "operation": "CCSD-F12a/b ordinary residual additions",
            "reference": "Knizia Eqs. (3.23), (4.123),(4.124)",
            "ordered_pair_sum": "folded into one unordered spatial pair",
        },
    )


def fixed_pair_geminal_energy(occupied: int, virtual: int) -> Program:
    """Geminal terms in restricted F12a and F12b energies for one ordered pair mn."""
    if any(type(n) is not int or n < 1 for n in (occupied, virtual)):
        raise ValueError("positive occupied and virtual active spaces required")
    occ = IndexSpace("occupied", "occupied", occupied)
    vir = IndexSpace("virtual", "virtual", virtual)
    i, j = Index("i", occ), Index("j", occ)
    a, b = Index("a", vir), Index("b", vir)
    v = _source("v_occupied", i, j)
    x = _source("x_row", i, j)
    b_row = _source("b_row", i, j)
    g = _source("fock_occupied", i, j)
    c = _source("fock_coupling_vv", a, b)
    t2 = _source("t2", i, j, a, b)
    rb = _source("back_coupling", i, j)
    sel = TensorSpec(
        (i,), role="input", differentiable=False, representation="restricted_spatial"
    )
    m = input_tensor("select_m", sel)
    n = input_tensor("select_n", sel)

    def fixed_action(matrix: Node) -> Node:
        return add(
            matrix,
            transpose(matrix, (1, 0)),
            coefficients=(Fraction(3, 8), Fraction(1, 8)),
        )

    bx = fixed_action(x)
    common = add(
        v,
        fixed_action(b_row),
        einsum("ik,kj->ij", g, bx),
        einsum("ik,jk->ij", bx, g),
        einsum("ab,ijab->ij", c, t2),
        coefficients=(2, 1, -1, -1, 1),
    )

    def spin_contract(values: Node) -> Node:
        weighted = add(
            values,
            transpose(values, (1, 0)),
            coefficients=(Fraction(5, 8), Fraction(-1, 8)),
        )
        return einsum("i,i->", m, einsum("ij,j->i", weighted, n))

    return Program(
        {
            "f12a_geminal_energy": spin_contract(common),
            "f12b_extra_energy": spin_contract(rb),
        },
        provenance={
            "operation": "restricted ordered CC-F12 geminal energy terms",
            "reference": "Knizia Eqs. (4.125)-(4.127)",
            "pair_enumeration": "ordered; diagonal visited once",
        },
    )


def assert_virtual_bounded(program: Program, *, max_virtual_rank: int = 2) -> None:
    """Enforce memory-bounded CC-F12 invariant: no node carries >2 virtual axes."""
    for node in program.live_nodes:
        vir_rank = sum(idx.space.kind == "virtual" for idx in node.spec.indices)
        if vir_rank > max_virtual_rank:
            raise ValueError(
                f"CCSD-F12b program materialized a {vir_rank}-virtual tensor ({node.op})"
            )


def _v_tile_shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        dimensions=("obs", "aux", "left", "right"),
        simple_spaces={
            "observable_orbitals": "obs",
            "fitting_basis": "aux",
            "left_orbital_tile": "left",
            "right_orbital_tile": "right",
        },
    )


def _pair_cc_shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        dimensions=("occ", "vir"),
        simple_spaces={"occupied": "occ", "virtual": "vir"},
    )


def _v_tile_functions(backend: str) -> tuple[RuntimeAotFunction, ...]:
    primal = standard_v_tile(
        CC_F12_REP_OBS, CC_F12_REP_AUX, CC_F12_REP_LEFT, CC_F12_REP_RIGHT
    )
    vjp = transpose_program(primal, ("v",)).program
    out = []
    for name, prog in (("cc_f12_v_tile", primal), ("cc_f12_v_tile_vjp", vjp)):
        prep = prepare_runtime_program(prog, backend=backend)
        assert_virtual_bounded(prep)
        out.append(RuntimeAotFunction(name, prep))
    return tuple(out)


def _pair_cc_functions(backend: str) -> tuple[RuntimeAotFunction, ...]:
    occ, vir = CC_F12_REP_OCC, CC_F12_REP_VIR
    bc = f12b_geminal_back_coupling(occ, vir)
    bc_vjp = transpose_program(bc, ("back_coupling",)).program
    res_d = fixed_pair_cc_residual(occ, vir, diagonal=True)
    res_d_vjp = transpose_program(res_d, ("doubles_mn", "singles_m")).program
    res_o = fixed_pair_cc_residual(occ, vir, diagonal=False)
    res_o_vjp = transpose_program(
        res_o, ("doubles_mn", "singles_m", "singles_n")
    ).program
    ene = fixed_pair_geminal_energy(occ, vir)
    ene_vjp = transpose_program(
        ene, ("f12a_geminal_energy", "f12b_extra_energy")
    ).program
    out = []
    for name, prog in (
        ("f12b_back_coupling", bc),
        ("f12b_back_coupling_vjp", bc_vjp),
        ("f12_pair_res_diag", res_d),
        ("f12_pair_res_diag_vjp", res_d_vjp),
        ("f12_pair_res_offdiag", res_o),
        ("f12_pair_res_offdiag_vjp", res_o_vjp),
        ("f12_pair_energy", ene),
        ("f12_pair_energy_vjp", ene_vjp),
    ):
        prep = prepare_runtime_program(prog, backend=backend)
        assert_virtual_bounded(prep)
        out.append(RuntimeAotFunction(name, prep))
    return tuple(out)


def emit_ccsd_f12_v_tile_aot_cpu(
    *, namespace: str = "generativeqc::f12::cc_v_tile_generated"
) -> str:
    """Emit dynamic-dimension C++/BLAS AOT kernels for projected CCSD-F12 V tiles + VJP."""
    return emit_runtime_aot_cpu(
        _v_tile_functions("cpu"),
        _v_tile_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.f12_residual (#3201); do not edit.",
    )


def emit_ccsd_f12_v_tile_aot_cuda(
    *, namespace: str = "generativeqc::f12::cc_v_tile_cuda_generated"
) -> str:
    """Emit dynamic-dimension CUDA/cuBLAS AOT kernels for projected CCSD-F12 V tiles + VJP."""
    return emit_runtime_aot_cuda(
        _v_tile_functions("cuda"),
        _v_tile_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.f12_residual (#3201); do not edit.",
    )


def emit_ccsd_f12_pair_aot_cpu(
    *, namespace: str = "generativeqc::f12::cc_pair_generated"
) -> str:
    """Emit dynamic-dimension C++/BLAS AOT kernels for CCSD-F12b pair residual/energy + VJP."""
    return emit_runtime_aot_cpu(
        _pair_cc_functions("cpu"),
        _pair_cc_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.f12_residual (#3201); do not edit.",
    )


def emit_ccsd_f12_pair_aot_cuda(
    *, namespace: str = "generativeqc::f12::cc_pair_cuda_generated"
) -> str:
    """Emit dynamic-dimension CUDA/cuBLAS AOT kernels for CCSD-F12b pair residual/energy + VJP."""
    return emit_runtime_aot_cuda(
        _pair_cc_functions("cuda"),
        _pair_cc_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.f12_residual (#3201); do not edit.",
    )
