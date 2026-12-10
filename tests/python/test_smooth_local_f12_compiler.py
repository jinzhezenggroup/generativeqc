"""Unit tests for compiler-owned pair-local F12 / CCSD-F12b TensorIR & AOT (#3605 §6.6-§6.7)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from generativeqc_compiler.tensor.program import Program
from generativeqc_compiler.cc.f12_residual import (
    f12b_geminal_back_coupling,
    fixed_pair_cc_residual,
)
from generativeqc_compiler.cc.smooth_local_f12 import (
    build_pair_local_cabs_project_program,
    build_pair_local_cabs_project_vjp_program,
    build_pair_local_f12_anchored_singles_program,
    build_pair_local_f12_anchored_singles_vjp_program,
    build_pair_local_f12_c_energy_program,
    build_pair_local_f12_c_energy_vjp_program,
    build_pair_local_f12_fit_apply_program,
    build_pair_local_f12_fit_apply_vjp_program,
    build_pair_local_f12_offdiag_fx_program,
    build_pair_local_f12_offdiag_fx_vjp_program,
    build_pair_local_f12_res_program,
    build_pair_local_f12_res_vjp_program,
    build_pair_local_f12b_back_coupling_program,
    build_pair_local_f12b_back_coupling_vjp_program,
    emit_smooth_local_f12_aot_cpu,
    emit_smooth_local_f12_aot_cuda,
)
from generativeqc_compiler.tensor import execute as eval_program


def _eval(program: Program, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return eval_program(program, inputs).outputs


def _fd_check_vjp(
    primal: Program,
    vjp: Program,
    inputs: dict[str, np.ndarray],
    output_cotangents: dict[str, np.ndarray],
    diff_keys: tuple[str, ...],
    eps: float = 1e-6,
) -> None:
    vjp_in = {**inputs, **{f"bar_{k}": v for k, v in output_cotangents.items()}}
    vjp_out = _eval(vjp, vjp_in)

    def scalar_loss(inp: dict[str, np.ndarray]) -> float:
        res = _eval(primal, inp)
        return sum(float(np.sum(res[k] * v)) for k, v in output_cotangents.items())

    rng = np.random.default_rng(12345)
    for key in diff_keys:
        val = np.asarray(inputs[key], dtype=float)
        direction = rng.standard_normal(val.shape)
        inp_p = dict(inputs)
        inp_m = dict(inputs)
        inp_p[key] = val + eps * direction
        inp_m[key] = val - eps * direction
        fd = (scalar_loss(inp_p) - scalar_loss(inp_m)) / (2.0 * eps)
        ad = float(np.sum(np.asarray(vjp_out[f"bar_{key}"]) * direction))
        assert abs(fd - ad) < 1e-8 * (1.0 + abs(ad)), f"{key}: fd={fd} ad={ad}"


def test_smooth_local_f12_canonical_recovery_and_vjp() -> None:
    rng = np.random.default_rng(7)
    n_aux, n_ri, n_cabs, n_occ, n_vir = 5, 6, 3, 2, 4

    # 1. Fit apply + VJP
    fit_p = build_pair_local_f12_fit_apply_program(n_aux, n_ri)
    fit_v = build_pair_local_f12_fit_apply_vjp_program(n_aux, n_ri)
    k_fit = rng.standard_normal((n_aux, n_aux))
    raw = rng.standard_normal((n_aux, n_ri))
    _fd_check_vjp(
        fit_p,
        fit_v,
        {"k_fit": k_fit, "raw_coul": raw},
        {"fit_loc": rng.standard_normal((n_aux, n_ri))},
        ("k_fit", "raw_coul"),
    )

    # 2. CABS projector + VJP
    cabs_p = build_pair_local_cabs_project_program(n_aux, n_cabs)
    cabs_v = build_pair_local_cabs_project_vjp_program(n_aux, n_cabs)
    x_cabs = rng.standard_normal((n_aux, n_cabs))
    m_cabs = rng.standard_normal((n_cabs, n_cabs))
    m_cabs = 0.5 * (m_cabs + m_cabs.T)
    _fd_check_vjp(
        cabs_p,
        cabs_v,
        {"x_cabs": x_cabs, "m_cabs": m_cabs},
        {"y_cabs": rng.standard_normal((n_aux, n_cabs))},
        ("x_cabs", "m_cabs"),
    )

    # 3. Diagonal & off-diagonal CCSD-F12b residuals: unit-weight canonical parity + VJP
    t1 = rng.standard_normal((n_occ, n_vir))
    t2 = rng.standard_normal((n_occ, n_occ, n_vir, n_vir))
    v_vv = rng.standard_normal((n_vir, n_vir))
    v_ov = rng.standard_normal((n_occ, n_vir))
    v_vo = rng.standard_normal((n_vir, n_occ))
    c_vv = rng.standard_normal((n_vir, n_vir))
    sel_m = np.array([1.0, 0.0])
    sel_n = np.array([0.0, 1.0])
    p_id = np.eye(n_vir)
    p_sym = rng.standard_normal((n_vir, n_vir))
    p_sym = 0.5 * (p_sym + p_sym.T)

    for diag in (True, False):
        rp = build_pair_local_f12_res_program(n_occ, n_vir, diagonal=diag)
        rv = build_pair_local_f12_res_vjp_program(n_occ, n_vir, diagonal=diag)
        canon = fixed_pair_cc_residual(n_occ, n_vir, diagonal=diag)
        base_in = {
            "t1": t1,
            "v_vv": v_vv,
            "v_ov": v_ov,
            "v_vo": v_vo,
            "fock_coupling_vv": c_vv,
            "select_m": sel_m,
        }
        if not diag:
            base_in["select_n"] = sel_n
        c_out = _eval(canon, base_in)
        l_out = _eval(rp, {**base_in, "w_pair": np.array(1.0), "p_vir": p_id})
        for key in c_out:
            assert np.allclose(l_out[key], c_out[key], atol=1e-13, rtol=1e-13)

        cots = {
            "doubles_mn": rng.standard_normal((n_vir, n_vir)),
            "singles_m": rng.standard_normal((n_vir,)),
        }
        if not diag:
            cots["singles_n"] = rng.standard_normal((n_vir,))
        _fd_check_vjp(
            rp,
            rv,
            {**base_in, "w_pair": np.array(0.63), "p_vir": p_sym},
            cots,
            ("w_pair", "p_vir", "t1", "v_vv", "v_ov", "v_vo", "fock_coupling_vv"),
        )

    # 4. Back-coupling canonical recovery + VJP
    bcp = build_pair_local_f12b_back_coupling_program(n_occ, n_vir)
    bcv = build_pair_local_f12b_back_coupling_vjp_program(n_occ, n_vir)
    canon_bc = f12b_geminal_back_coupling(n_occ, n_vir)
    bc_in = {"t1": t1, "t2": t2, "v_vv": v_vv, "v_ov": v_ov, "v_vo": v_vo}
    assert np.allclose(
        _eval(bcp, {**bc_in, "w_pair": np.array(1.0), "p_vir": p_id})["back_coupling"],
        _eval(canon_bc, bc_in)["back_coupling"],
        atol=1e-13,
    )
    _fd_check_vjp(
        bcp,
        bcv,
        {**bc_in, "w_pair": np.array(0.47), "p_vir": p_sym},
        {"back_coupling": rng.standard_normal((n_occ, n_occ))},
        ("w_pair", "p_vir", "t1", "t2", "v_vv", "v_ov", "v_vo"),
    )

    # 5. C*t2 coupling energy VJP
    t2_ij = rng.standard_normal((n_vir, n_vir))
    for diag in (True, False):
        ep = build_pair_local_f12_c_energy_program(n_vir, diagonal=diag)
        ev = build_pair_local_f12_c_energy_vjp_program(n_vir, diagonal=diag)
        _fd_check_vjp(
            ep,
            ev,
            {"w_pair": np.array(0.71), "p_vir": p_sym, "c_vv": c_vv, "t2_ij": t2_ij},
            {"energy": np.array(1.0)},
            ("w_pair", "p_vir", "c_vv", "t2_ij"),
        )

    # 6. Off-diagonal occupied Fock-X coupling VJP (#3621 §2a)
    n_obs = n_occ + n_vir
    fx_p = build_pair_local_f12_offdiag_fx_program(n_obs, n_occ, n_cabs)
    fx_v = build_pair_local_f12_offdiag_fx_vjp_program(n_obs, n_occ, n_cabs)
    fx_in = {
        "f_ik": np.array(-0.17),
        "w_ij": np.array(0.82),
        "w_kj": np.array(0.59),
        "f2_dir": np.array(0.41),
        "f2_exch": np.array(0.19),
        "gem_kj_obs": rng.standard_normal((n_obs, n_obs)),
        "gem_kj_oc": rng.standard_normal((n_occ, n_cabs)),
        "gem_kj_co": rng.standard_normal((n_cabs, n_occ)),
        "gem_ij_obs": rng.standard_normal((n_obs, n_obs)),
        "gem_ij_oc": rng.standard_normal((n_occ, n_cabs)),
        "gem_ij_co": rng.standard_normal((n_cabs, n_occ)),
    }
    _fd_check_vjp(
        fx_p,
        fx_v,
        fx_in,
        {"energy": np.array(1.0)},
        tuple(fx_in.keys()),
    )

    # 7. Dimensionally consistent anchored singles residual: limits + VJP (#3621 §2b)
    as_p = build_pair_local_f12_anchored_singles_program(n_vir)
    as_v = build_pair_local_f12_anchored_singles_vjp_program(n_vir)
    t1_i = rng.standard_normal((n_vir,))
    r1_tot_i = rng.standard_normal((n_vir,))
    kappa = np.array(1.35)
    assert np.allclose(
        _eval(
            as_p, {"kappa": kappa, "p_vir": p_id, "t1_i": t1_i, "r1_tot_i": r1_tot_i}
        )["r1_loc"],
        r1_tot_i,
        atol=1e-13,
    )
    assert np.allclose(
        _eval(
            as_p,
            {
                "kappa": kappa,
                "p_vir": np.zeros((n_vir, n_vir)),
                "t1_i": t1_i,
                "r1_tot_i": r1_tot_i,
            },
        )["r1_loc"],
        kappa * t1_i,
        atol=1e-13,
    )
    _fd_check_vjp(
        as_p,
        as_v,
        {"kappa": kappa, "p_vir": p_sym, "t1_i": t1_i, "r1_tot_i": r1_tot_i},
        {"r1_loc": rng.standard_normal((n_vir,))},
        ("p_vir", "t1_i", "r1_tot_i"),
    )


def test_smooth_local_f12_aot_emission_cpu_and_cuda() -> None:
    cpu_hdr = emit_smooth_local_f12_aot_cpu()
    cuda_hdr = emit_smooth_local_f12_aot_cuda()
    for fn in (
        "run_pair_local_f12_fit_apply",
        "run_pair_local_cabs_project",
        "run_pair_local_f12_res_diag",
        "run_pair_local_f12_res_offdiag",
        "run_pair_local_f12b_back_coupling",
        "run_pair_local_f12_c_energy_diag",
        "run_pair_local_f12_c_energy_offdiag",
        "run_pair_local_f12_offdiag_fx",
        "run_pair_local_f12_anchored_singles",
    ):
        assert f"{fn}_cpu" in cpu_hdr
        assert f"{fn}_vjp_cpu" in cpu_hdr
        assert f"{fn}_cuda" in cuda_hdr
        assert f"{fn}_vjp_cuda" in cuda_hdr
