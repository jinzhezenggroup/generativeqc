"""Compiled CPU/FD and nvcc CUDA tests for Phase A F12 frame, DF, overlap & UHF AOT kernels."""

from __future__ import annotations

import ctypes
import shutil
from pathlib import Path

import numpy as np
import pytest
from generativeqc_compiler.common.compiler_cache import (
    resolve_compiler_cache,
    run_cached_compiler,
)
from generativeqc_compiler.method.canonical_frame_response import (
    emit_canonical_frame_aot_cpu,
    emit_canonical_frame_aot_cuda,
    emit_canonical_frame_cuda,
    orbital_metric_cotangent,
    orbital_rotation_cotangent,
)
from generativeqc_compiler.mp2.f12_density_fitting import (
    emit_coulomb_fit_response_aot_cpu,
    emit_coulomb_fit_response_aot_cuda,
    emit_f12_mo_sources_aot_cpu,
    emit_f12_mo_sources_aot_cuda,
)
from generativeqc_compiler.mp2.f12_frame_response import (
    emit_f12_frame_response_aot_cpu,
    emit_f12_frame_response_aot_cuda,
)
from generativeqc_compiler.mp2.f12_occupied_pair_overlap import (
    emit_all_occupied_vx_aot_cpu,
    emit_all_occupied_vx_aot_cuda,
    occupied_pair_vx,
)
from generativeqc_compiler.mp2.f12_unrestricted_force import (
    emit_unrestricted_f12_source_action_aot_cpu,
    emit_unrestricted_f12_source_action_aot_cuda,
)
from generativeqc_compiler.mp2.f12_unrestricted_reference import (
    emit_unrestricted_df_reference_aot_cpu,
    emit_unrestricted_df_reference_aot_cuda,
)
from generativeqc_compiler.tensor import execute


def _dptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    return np.ascontiguousarray(arr, dtype=np.float64).ctypes.data_as(
        ctypes.POINTER(ctypes.c_double)
    )


def _compile(
    tmp_path: Path, stem: str, source_text: str, *, cuda: bool = False
) -> ctypes.CDLL | Path:
    compiler = shutil.which("nvcc" if cuda else "c++")
    if compiler is None and cuda:
        cand = Path("/usr/local/cuda-12.4/bin/nvcc")
        if cand.is_file():
            compiler = str(cand)
    if compiler is None:
        pytest.skip("required compiler unavailable")
    launcher = resolve_compiler_cache()
    src = tmp_path / (f"{stem}.cu" if cuda else f"{stem}.cpp")
    obj = tmp_path / f"{stem}.o"
    src.write_text(source_text, encoding="utf-8")
    flags = ["-arch=sm_89", "-Xcompiler=-fPIC"] if cuda else ["-fPIC"]
    res = run_cached_compiler(
        [
            compiler,
            "-std=c++20",
            "-O2",
            *flags,
            "-I",
            str(tmp_path),
            "-c",
            str(src),
            "-o",
            str(obj),
        ],
        600.0,
        label=f"{stem} compile",
        launcher=launcher,
    )
    assert res.returncode == 0 and not res.timed_out, res.stderr or res.stdout
    if cuda:
        return obj
    so = tmp_path / f"lib{stem}.so"
    link = run_cached_compiler(
        [compiler, "-shared", str(obj), "-o", str(so)],
        300.0,
        label=f"{stem} link",
        launcher=launcher,
    )
    assert link.returncode == 0 and not link.timed_out, link.stderr or link.stdout
    return ctypes.CDLL(str(so))


def test_canonical_and_cabs_frame_response_aot_cpu(tmp_path: Path) -> None:
    """Verify canonical frame and CABS projector metric pullbacks at dynamic shapes."""
    (tmp_path / "canon.hpp").write_text(emit_canonical_frame_aot_cpu())
    (tmp_path / "cabs_frame.hpp").write_text(emit_f12_frame_response_aot_cpu())
    lib = _compile(
        tmp_path,
        "frame_driver",
        r"""
#include "canon.hpp"
#include "cabs_frame.hpp"
#include <cstring>
#include <vector>

namespace cf = generativeqc::method::canonical_frame_aot;
namespace fr = generativeqc::f12::frame_response_aot;

extern "C" int eval_canon_frame(
    std::size_t ao, std::size_t ret,
    const double* coeff, const double* fbar, const double* mblocks,
    double* rot_out, double* ovlp_bar_out) {
  try {
    cf::orbital_rotation_cotangent_Inputs rin{};
    rin.coefficients = coeff; rin.frame_bar = fbar;
    std::vector<double> r_arena(cf::orbital_rotation_cotangent_arena_elements(ao, ret));
    auto rout = cf::run_orbital_rotation_cotangent_cpu(ao, ret, rin, r_arena.data(), r_arena.size());
    std::memcpy(rot_out, rout.rotation_gradient, ret * ret * sizeof(double));

    cf::orbital_metric_cotangent_Inputs min{};
    min.coefficients = coeff; min.frame_bar = fbar; min.metric_blocks = mblocks;
    std::vector<double> m_arena(cf::orbital_metric_cotangent_arena_elements(ao, ret));
    auto mout = cf::run_orbital_metric_cotangent_cpu(ao, ret, min, m_arena.data(), m_arena.size());
    std::memcpy(ovlp_bar_out, mout.overlap_bar, ao * ao * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}

extern "C" int eval_cabs_frame(
    std::size_t ao, std::size_t obs, std::size_t cabs,
    const double* ovlp, const double* frame, const double* fbar, const double* orb_frame,
    double* ovlp_bar_out, double* skew_out,
    double* kbar_out, double* dgram_out, double* rec_res_out) {
  try {
    fr::full_rank_cabs_cotangent_Inputs fin{};
    fin.frame = frame; fin.frame_bar = fbar; fin.orbital_frame = orb_frame;
    std::vector<double> f_arena(fr::full_rank_cabs_cotangent_arena_elements(ao, obs, cabs));
    auto fout = fr::run_full_rank_cabs_cotangent_cpu(ao, obs, cabs, fin, f_arena.data(), f_arena.size());
    std::memcpy(ovlp_bar_out, fout.overlap_bar, ao * ao * sizeof(double));
    std::memcpy(skew_out, fout.gauge_skew, cabs * cabs * sizeof(double));

    fr::frame_kernel_cotangent_Inputs kin{};
    kin.overlap = ovlp; kin.frame = frame; kin.frame_bar = fbar;
    std::vector<double> k_arena(fr::frame_kernel_cotangent_arena_elements(ao, obs, cabs));
    auto kout = fr::run_frame_kernel_cotangent_cpu(ao, obs, cabs, kin, k_arena.data(), k_arena.size());
    std::memcpy(kbar_out, kout.kernel_bar, ao * ao * sizeof(double));
    std::memcpy(dgram_out, kout.dual_gram, cabs * cabs * sizeof(double));
    std::memcpy(rec_res_out, kout.reconstruction_residual, ao * cabs * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}
""",
    )
    assert isinstance(lib, ctypes.CDLL)
    dp = ctypes.POINTER(ctypes.c_double)
    lib.eval_canon_frame.argtypes = [ctypes.c_size_t] * 2 + [dp] * 5
    lib.eval_cabs_frame.argtypes = [ctypes.c_size_t] * 3 + [dp] * 9

    rng = np.random.default_rng(31990)
    ao, ret = 11, 7
    coeff = rng.standard_normal((ao, ret))
    fbar = rng.standard_normal((ao, ret))
    mblocks = rng.standard_normal((ret, ret))
    rot_out = np.zeros((ret, ret))
    ovlp_bar = np.zeros((ao, ao))
    assert (
        lib.eval_canon_frame(
            ao,
            ret,
            _dptr(coeff),
            _dptr(fbar),
            _dptr(mblocks),
            _dptr(rot_out),
            _dptr(ovlp_bar),
        )
        == 0
    )
    ref_rot = execute(
        orbital_rotation_cotangent(ao, ret),
        {"coefficients": coeff, "frame_bar": fbar},
    ).outputs["rotation_gradient"]
    ref_met = execute(
        orbital_metric_cotangent(ao, ret),
        {"coefficients": coeff, "frame_bar": fbar, "metric_blocks": mblocks},
    ).outputs["overlap_bar"]
    assert np.allclose(rot_out, ref_rot, rtol=1e-13, atol=1e-13)
    assert np.allclose(ovlp_bar, ref_met, rtol=1e-13, atol=1e-13)

    # Full-rank CABS metric differentiation check on an S-orthonormal frame:
    # E(S) = Tr(C(S)^T A C(S)) is O(cabs)-invariant, so dE/dS = overlap_bar!
    ao_c, obs_c = 11, 5
    cabs_c = ao_c - obs_c
    tmp_m = rng.standard_normal((ao_c, ao_c))
    S = tmp_m @ tmp_m.T + 2.0 * np.eye(ao_c)
    A_sym = rng.standard_normal((ao_c, ao_c))
    A_sym = 0.5 * (A_sym + A_sym.T)

    # Fixed orbital AO span (first obs_c columns of AO space).
    def build_frames(S_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        evals, evecs = np.linalg.eigh(S_mat[:obs_c, :obs_c])
        R = np.zeros((ao_c, obs_c))
        R[:obs_c, :] = evecs @ np.diag(evals**-0.5) @ evecs.T
        # Complement projector P = S^{-1} - R R^T -> eigendecompose in S-metric!
        S_inv = np.linalg.inv(S_mat)
        P_cabs = S_inv - R @ R.T
        # Solve S^{1/2} P_cabs S^{1/2} v = lambda v -> eigenvalues are 1 (cabs) and 0 (obs)
        se, sv = np.linalg.eigh(S_mat)
        s_half = sv @ np.diag(se**0.5) @ sv.T
        s_mhalf = sv @ np.diag(se**-0.5) @ sv.T
        _pe, pv = np.linalg.eigh(s_half @ P_cabs @ s_half)
        C = s_mhalf @ pv[:, obs_c:]
        return np.ascontiguousarray(R), np.ascontiguousarray(C)

    R0, C0 = build_frames(S)
    # Gradient of E = Tr(C^T A C) wrt C is 2 A C -> gauge-invariant (C^T (2 A C) is symmetric!)
    bar_C = np.ascontiguousarray(2.0 * A_sym @ C0)
    ovlp_bar_c = np.zeros((ao_c, ao_c))
    skew = np.zeros((cabs_c, cabs_c))
    kbar = np.zeros((ao_c, ao_c))
    dgram = np.zeros((cabs_c, cabs_c))
    rec_res = np.zeros((ao_c, cabs_c))
    assert (
        lib.eval_cabs_frame(
            ao_c,
            obs_c,
            cabs_c,
            _dptr(S),
            _dptr(C0),
            _dptr(bar_C),
            _dptr(R0),
            _dptr(ovlp_bar_c),
            _dptr(skew),
            _dptr(kbar),
            _dptr(dgram),
            _dptr(rec_res),
        )
        == 0
    )
    assert np.allclose(dgram, np.eye(cabs_c), atol=1e-12)
    assert np.max(np.abs(skew)) < 1e-12
    assert np.max(np.abs(rec_res)) < 1e-12

    dS = rng.standard_normal((ao_c, ao_c))
    dS = 0.5 * (dS + dS.T)
    dS /= np.linalg.norm(dS)
    analytic = float(np.sum(ovlp_bar_c * dS))
    errs = []
    for h in (1e-3, 5e-4):
        _, Cp = build_frames(S + h * dS)
        _, Cm = build_frames(S - h * dS)
        ep = float(np.trace(Cp.T @ A_sym @ Cp))
        em = float(np.trace(Cm.T @ A_sym @ Cm))
        errs.append(abs((ep - em) / (2.0 * h) - analytic))
    assert errs[1] < 1e-8
    assert errs[0] / max(errs[1], 1e-15) > 3.5


def test_phase_a_dimension_guards_and_empty_spin_specializations_aot_cpu(
    tmp_path: Path,
) -> None:
    """Verify full-rank CABS, zero-occupied MO sources, empty-spin UHF, and canonical-seed guards."""
    from generativeqc_compiler.mp2.f12_density_fitting import molecular_orbital_sources
    from generativeqc_compiler.mp2.f12_unrestricted_reference import (
        unrestricted_df_canonical_driver,
        unrestricted_df_orbital_action,
    )
    from generativeqc_compiler.tensor.ad_program import transpose_program

    seed_cuda = emit_canonical_frame_cuda()
    assert "if (overlap && unresolved_torque_squared && p<q)" in seed_cuda

    (tmp_path / "frame.hpp").write_text(emit_f12_frame_response_aot_cpu())
    (tmp_path / "mo_src.hpp").write_text(emit_f12_mo_sources_aot_cpu())
    (tmp_path / "uhf_ref.hpp").write_text(emit_unrestricted_df_reference_aot_cpu())
    lib = _compile(
        tmp_path,
        "phase_a_contracts_driver",
        r"""
#include "frame.hpp"
#include "mo_src.hpp"
#include "uhf_ref.hpp"
#include <cstring>
#include <stdexcept>
#include <vector>

namespace fr = generativeqc::f12::frame_response_aot;
namespace ms = generativeqc::f12::mo_sources_aot;
namespace ur = generativeqc::f12::uhf_ref_aot;

extern "C" int check_cabs_truncated(std::size_t ao, std::size_t obs, std::size_t cabs) {
  int mask = 0;
  try {
    (void)fr::full_rank_cabs_cotangent_arena_elements(ao, obs, cabs);
  } catch (const std::invalid_argument&) {
    mask |= 1;
  }
  try {
    (void)fr::frame_kernel_cotangent_arena_elements(ao, obs, cabs);
    mask |= 2;
  } catch (...) {}
  return mask;
}

extern "C" int check_mo_invalid(std::size_t ao, std::size_t mo, std::size_t occ, std::size_t aux) {
  try {
    (void)ms::f12_mo_sources_arena_elements(ao, mo, occ, aux);
    return 0;
  } catch (const std::invalid_argument&) {
    return 2;
  }
}

extern "C" int eval_mo_zero_occ(
    std::size_t ao, std::size_t mo, std::size_t aux,
    const double* coeff, const double* hcore_ao, const double* ao_coul,
    const double* bh, const double* bc,
    double* h_out, double* rc_out,
    double* bcoeff, double* bh_ao, double* bac) {
  try {
    // Omit all 4 F12 AO inputs and their VJP seeds (nullptr).
    ms::f12_mo_sources_Inputs in{};
    in.coefficients = coeff; in.hcore_ao = hcore_ao; in.ao_coulomb = ao_coul;
    std::vector<double> a(ms::f12_mo_sources_arena_elements(ao, mo, 0, aux));
    auto out = ms::run_f12_mo_sources_cpu(ao, mo, 0, aux, in, a.data(), a.size());
    if (out.raw_f12 != nullptr) return 3;
    std::memcpy(h_out, out.hcore, mo * mo * sizeof(double));
    std::memcpy(rc_out, out.raw_coulomb, aux * mo * mo * sizeof(double));

    ms::f12_mo_sources_vjp_Inputs vin{};
    vin.coefficients = coeff; vin.hcore_ao = hcore_ao; vin.ao_coulomb = ao_coul;
    vin.bar_hcore = bh; vin.bar_raw_coulomb = bc;
    std::vector<double> va(ms::f12_mo_sources_vjp_arena_elements(ao, mo, 0, aux));
    auto vout = ms::run_f12_mo_sources_vjp_cpu(ao, mo, 0, aux, vin, va.data(), va.size());
    if (vout.bar_ao_f12 != nullptr) return 4;
    std::memcpy(bcoeff, vout.bar_coefficients, ao * mo * sizeof(double));
    std::memcpy(bh_ao, vout.bar_hcore_ao, ao * ao * sizeof(double));
    std::memcpy(bac, vout.bar_ao_coulomb, aux * ao * ao * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}

extern "C" int eval_uhf_alpha_only(
    std::size_t na, std::size_t orb, std::size_t aux, std::size_t ao,
    const double* vv_a, const double* oo_a, const double* vo_a, const double* tr_a, const double* gap_a,
    const double* df_a, const double* seed_a,
    double* act_a_out, double* drv_a_out) {
  try {
    const std::size_t va = orb - na;
    // All beta inputs omitted (nullptr)!
    ur::uhf_df_orbital_action_Inputs ain{};
    ain.vv_alpha = vv_a; ain.oo_alpha = oo_a; ain.vo_alpha = vo_a;
    ain.trial_alpha = tr_a; ain.gap_alpha = gap_a;
    std::vector<double> aa(ur::uhf_df_orbital_action_arena_elements(na, 0, orb, aux, ao));
    auto aout = ur::run_uhf_df_orbital_action_cpu(na, 0, orb, aux, ao, ain, aa.data(), aa.size());
    if (aout.beta != nullptr) return 3;
    std::memcpy(act_a_out, aout.alpha, va * na * sizeof(double));

    ur::uhf_df_canonical_driver_Inputs din{};
    din.df_alpha = df_a; din.fock_seed_alpha = seed_a;
    std::vector<double> da(ur::uhf_df_canonical_driver_arena_elements(na, 0, orb, aux, ao));
    auto dout = ur::run_uhf_df_canonical_driver_cpu(na, 0, orb, aux, ao, din, da.data(), da.size());
    if (dout.beta != nullptr) return 4;
    std::memcpy(drv_a_out, dout.alpha, va * na * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}
""",
    )
    assert isinstance(lib, ctypes.CDLL)
    dp = ctypes.POINTER(ctypes.c_double)
    lib.check_cabs_truncated.argtypes = [ctypes.c_size_t] * 3
    lib.check_mo_invalid.argtypes = [ctypes.c_size_t] * 4
    lib.eval_mo_zero_occ.argtypes = [ctypes.c_size_t] * 3 + [dp] * 10
    lib.eval_uhf_alpha_only.argtypes = [ctypes.c_size_t] * 4 + [dp] * 9

    # Truncated CABS rejected by full_rank_cabs_cotangent (bit 1), accepted by frame_kernel_cotangent (bit 2).
    assert lib.check_cabs_truncated(3, 1, 1) == 3
    # Invalid MO sources partition rejected (atomic=2, orbitals=2, occupied=3).
    assert lib.check_mo_invalid(2, 2, 3, 2) == 2
    assert lib.check_mo_invalid(2, 3, 1, 2) == 2

    # Zero-occupied MO sources primal & VJP parity with omitted F12 AO inputs.
    rng = np.random.default_rng(32101)
    ao, mo, aux = 4, 3, 2
    coeff = rng.standard_normal((ao, mo))
    h_ao = rng.standard_normal((ao, ao))
    ao_c = rng.standard_normal((aux, ao, ao))
    bh = rng.standard_normal((mo, mo))
    bc = rng.standard_normal((aux, mo, mo))
    h_out, rc_out = np.zeros((mo, mo)), np.zeros((aux, mo, mo))
    bcoeff, bh_ao, bac = np.zeros((ao, mo)), np.zeros((ao, ao)), np.zeros((aux, ao, ao))
    assert (
        lib.eval_mo_zero_occ(
            ao,
            mo,
            aux,
            _dptr(coeff),
            _dptr(h_ao),
            _dptr(ao_c),
            _dptr(bh),
            _dptr(bc),
            _dptr(h_out),
            _dptr(rc_out),
            _dptr(bcoeff),
            _dptr(bh_ao),
            _dptr(bac),
        )
        == 0
    )
    primal0 = molecular_orbital_sources(ao, mo, 0, aux)
    ref_p = execute(
        primal0, {"coefficients": coeff, "hcore_ao": h_ao, "ao_coulomb": ao_c}
    ).outputs
    vjp0 = transpose_program(primal0, tuple(primal0.outputs)).program
    ref_v = execute(
        vjp0,
        {
            "coefficients": coeff,
            "hcore_ao": h_ao,
            "ao_coulomb": ao_c,
            "bar_hcore": bh,
            "bar_raw_coulomb": bc,
        },
    ).outputs
    assert np.allclose(h_out, ref_p["hcore"], rtol=1e-13, atol=1e-13)
    assert np.allclose(rc_out, ref_p["raw_coulomb"], rtol=1e-13, atol=1e-13)
    assert np.allclose(bcoeff, ref_v["bar_coefficients"], rtol=1e-13, atol=1e-13)
    assert np.allclose(bh_ao, ref_v["bar_hcore_ao"], rtol=1e-13, atol=1e-13)
    assert np.allclose(bac, ref_v["bar_ao_coulomb"], rtol=1e-13, atol=1e-13)

    # Empty-beta UHF action & canonical driver (nalpha=1, nbeta=0, orbitals=2) with null beta inputs.
    na, orb, aux_u, ao_u = 1, 2, 3, 4
    va = orb - na
    df_a = rng.standard_normal((aux_u, orb, orb))
    df_a = 0.5 * (df_a + np.swapaxes(df_a, 1, 2))
    vv_a = np.ascontiguousarray(df_a[:, na:, na:])
    oo_a = np.ascontiguousarray(df_a[:, :na, :na])
    vo_a = np.ascontiguousarray(df_a[:, na:, :na])
    tr_a = rng.standard_normal((va, na))
    gap_a = 1.0 + rng.random((va, na))
    seed_a = rng.standard_normal((orb, orb))
    act_out = np.zeros((va, na))
    drv_out = np.zeros((va, na))
    assert (
        lib.eval_uhf_alpha_only(
            na,
            orb,
            aux_u,
            ao_u,
            _dptr(vv_a),
            _dptr(oo_a),
            _dptr(vo_a),
            _dptr(tr_a),
            _dptr(gap_a),
            _dptr(df_a),
            _dptr(seed_a),
            _dptr(act_out),
            _dptr(drv_out),
        )
        == 0
    )
    ref_act = execute(
        unrestricted_df_orbital_action(na, 0, orb, aux_u),
        {
            "vv_alpha": vv_a,
            "oo_alpha": oo_a,
            "vo_alpha": vo_a,
            "trial_alpha": tr_a,
            "gap_alpha": gap_a,
        },
    ).outputs["alpha"]
    ref_drv = execute(
        unrestricted_df_canonical_driver(na, 0, orb, aux_u),
        {"df_alpha": df_a, "fock_seed_alpha": seed_a},
    ).outputs["alpha"]
    assert np.allclose(act_out, ref_act, rtol=1e-13, atol=1e-13)
    assert np.allclose(drv_out, ref_drv, rtol=1e-13, atol=1e-13)


def test_mo_sources_coulomb_fit_and_all_vx_aot_cpu(tmp_path: Path) -> None:
    """Verify AO->MO F12 transforms + VJP, Coulomb fit implicit response, and all_occupied_vx."""
    (tmp_path / "mo_src.hpp").write_text(emit_f12_mo_sources_aot_cpu())
    (tmp_path / "cfit.hpp").write_text(emit_coulomb_fit_response_aot_cpu())
    (tmp_path / "all_vx.hpp").write_text(emit_all_occupied_vx_aot_cpu())
    lib = _compile(
        tmp_path,
        "df_vx_driver",
        r"""
#include "mo_src.hpp"
#include "cfit.hpp"
#include "all_vx.hpp"
#include <cstring>
#include <vector>

namespace ms = generativeqc::f12::mo_sources_aot;
namespace cf = generativeqc::f12::coulomb_fit_aot;
namespace vx = generativeqc::f12::all_vx_aot;

extern "C" int eval_mo_src(
    std::size_t ao, std::size_t mo, std::size_t occ, std::size_t aux,
    const double* coeff, const double* hcore_ao,
    const double* ao_c, const double* ao_f, const double* ao_f2,
    const double* ao_fg, const double* ao_dc,
    const double* bh, const double* bc, const double* bf, const double* bf2,
    const double* bfg, const double* bdc,
    double* h_out, double* rc_out, double* rf_out, double* rf2_out,
    double* rfg_out, double* rdc_out,
    double* bcoeff, double* bh_ao, double* bac, double* baf,
    double* baf2, double* bafg, double* badc) {
  try {
    ms::f12_mo_sources_Inputs in{};
    in.coefficients = coeff; in.hcore_ao = hcore_ao;
    in.ao_coulomb = ao_c; in.ao_f12 = ao_f; in.ao_f12_squared = ao_f2;
    in.ao_f12_over_coulomb = ao_fg; in.ao_double_commutator = ao_dc;
    std::vector<double> arena(ms::f12_mo_sources_arena_elements(ao, mo, occ, aux));
    auto out = ms::run_f12_mo_sources_cpu(ao, mo, occ, aux, in, arena.data(), arena.size());
    std::memcpy(h_out, out.hcore, mo * mo * sizeof(double));
    std::memcpy(rc_out, out.raw_coulomb, aux * mo * mo * sizeof(double));
    std::memcpy(rf_out, out.raw_f12, aux * occ * mo * sizeof(double));
    std::memcpy(rf2_out, out.raw_f12_squared, aux * occ * mo * sizeof(double));
    std::memcpy(rfg_out, out.raw_f12_over_coulomb, aux * occ * mo * sizeof(double));
    std::memcpy(rdc_out, out.raw_double_commutator, aux * occ * mo * sizeof(double));

    ms::f12_mo_sources_vjp_Inputs vin{};
    vin.coefficients = coeff; vin.hcore_ao = hcore_ao;
    vin.ao_coulomb = ao_c; vin.ao_f12 = ao_f; vin.ao_f12_squared = ao_f2;
    vin.ao_f12_over_coulomb = ao_fg; vin.ao_double_commutator = ao_dc;
    vin.bar_hcore = bh; vin.bar_raw_coulomb = bc; vin.bar_raw_f12 = bf;
    vin.bar_raw_f12_squared = bf2; vin.bar_raw_f12_over_coulomb = bfg;
    vin.bar_raw_double_commutator = bdc;
    std::vector<double> varena(ms::f12_mo_sources_vjp_arena_elements(ao, mo, occ, aux));
    auto vout = ms::run_f12_mo_sources_vjp_cpu(ao, mo, occ, aux, vin, varena.data(), varena.size());
    std::memcpy(bcoeff, vout.bar_coefficients, ao * mo * sizeof(double));
    std::memcpy(bh_ao, vout.bar_hcore_ao, ao * ao * sizeof(double));
    std::memcpy(bac, vout.bar_ao_coulomb, aux * ao * ao * sizeof(double));
    std::memcpy(baf, vout.bar_ao_f12, aux * ao * ao * sizeof(double));
    std::memcpy(baf2, vout.bar_ao_f12_squared, aux * ao * ao * sizeof(double));
    std::memcpy(bafg, vout.bar_ao_f12_over_coulomb, aux * ao * ao * sizeof(double));
    std::memcpy(badc, vout.bar_ao_double_commutator, aux * ao * ao * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}

extern "C" int eval_cfit(
    std::size_t aux, std::size_t pairs,
    const double* whitener, const double* raw, const double* seed,
    double* fit_out, double* raw_bar_out, double* met_bar_out) {
  try {
    cf::coulomb_fit_response_Inputs in{};
    in.metric_whitener = whitener; in.three_center = raw; in.fit_bar = seed;
    std::vector<double> arena(cf::coulomb_fit_response_arena_elements(aux, pairs));
    auto out = cf::run_coulomb_fit_response_cpu(aux, pairs, in, arena.data(), arena.size());
    std::memcpy(fit_out, out.fit, aux * pairs * sizeof(double));
    std::memcpy(raw_bar_out, out.three_center_bar, aux * pairs * sizeof(double));
    std::memcpy(met_bar_out, out.metric_bar, aux * aux * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}

extern "C" int eval_all_vx(
    std::size_t occ, std::size_t vir, std::size_t cabs, std::size_t aux,
    const double* fit, const double* rc, const double* rf, const double* mf,
    const double* rf2, const double* mf2, const double* rfg, const double* mfg,
    const double* bv, const double* bx,
    double* v_out, double* x_out, double* bfit_out) {
  try {
    const std::size_t ri = occ + vir + cabs;
    const std::size_t o4 = occ * occ * occ * occ;
    vx::all_occupied_vx_Inputs in{};
    in.fit = fit; in.raw_coulomb = rc; in.raw_f12 = rf; in.metric_f12 = mf;
    in.raw_f12_squared = rf2; in.metric_f12_squared = mf2;
    in.raw_f12_over_coulomb = rfg; in.metric_f12_over_coulomb = mfg;
    std::vector<double> arena(vx::all_occupied_vx_arena_elements(occ, vir, cabs, aux));
    auto out = vx::run_all_occupied_vx_cpu(occ, vir, cabs, aux, in, arena.data(), arena.size());
    std::memcpy(v_out, out.v, o4 * sizeof(double));
    std::memcpy(x_out, out.x, o4 * sizeof(double));

    vx::all_occupied_vx_vjp_Inputs vin{};
    vin.fit = fit; vin.raw_coulomb = rc; vin.raw_f12 = rf; vin.metric_f12 = mf;
    vin.raw_f12_squared = rf2; vin.metric_f12_squared = mf2;
    vin.raw_f12_over_coulomb = rfg; vin.metric_f12_over_coulomb = mfg;
    vin.bar_v = bv; vin.bar_x = bx;
    std::vector<double> varena(vx::all_occupied_vx_vjp_arena_elements(occ, vir, cabs, aux));
    auto vout = vx::run_all_occupied_vx_vjp_cpu(occ, vir, cabs, aux, vin, varena.data(), varena.size());
    std::memcpy(bfit_out, vout.bar_fit, aux * occ * ri * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}
""",
    )
    assert isinstance(lib, ctypes.CDLL)
    dp = ctypes.POINTER(ctypes.c_double)
    lib.eval_mo_src.argtypes = [ctypes.c_size_t] * 4 + [dp] * 26
    lib.eval_cfit.argtypes = [ctypes.c_size_t] * 2 + [dp] * 6
    lib.eval_all_vx.argtypes = [ctypes.c_size_t] * 4 + [dp] * 13

    rng = np.random.default_rng(32005)
    # 1. AO -> MO transform + full 7-source VJP FD at dynamic (9, 6, 3, 7)
    ao, mo, occ, aux = 9, 6, 3, 7
    inputs = [
        rng.standard_normal((ao, mo)),
        rng.standard_normal((ao, ao)),
        *(rng.standard_normal((aux, ao, ao)) for _ in range(5)),
    ]
    seeds = [
        rng.standard_normal((mo, mo)),
        rng.standard_normal((aux, mo, mo)),
        *(rng.standard_normal((aux, occ, mo)) for _ in range(4)),
    ]

    def run_ms(arrs: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
        outs = [np.zeros_like(s) for s in seeds]
        grads = [np.zeros_like(a) for a in arrs]
        assert (
            lib.eval_mo_src(
                ao,
                mo,
                occ,
                aux,
                *(_dptr(a) for a in arrs),
                *(_dptr(s) for s in seeds),
                *(_dptr(o) for o in outs),
                *(_dptr(g) for g in grads),
            )
            == 0
        )
        return outs, grads

    _, grads = run_ms(inputs)
    raw_d = [rng.standard_normal(a.shape) for a in inputs]
    dnorm = np.sqrt(sum(float(np.sum(d * d)) for d in raw_d))
    dirs = [d / dnorm for d in raw_d]
    analytic = sum(float(np.sum(g * d)) for g, d in zip(grads, dirs, strict=True))
    errs = []
    for h in (2e-2, 1e-2):
        op, _ = run_ms([a + h * d for a, d in zip(inputs, dirs, strict=True)])
        om, _ = run_ms([a - h * d for a, d in zip(inputs, dirs, strict=True)])
        ep = sum(float(np.sum(s * o)) for s, o in zip(seeds, op, strict=True))
        em = sum(float(np.sum(s * o)) for s, o in zip(seeds, om, strict=True))
        errs.append(abs((ep - em) / (2.0 * h) - analytic))
    assert errs[1] < 1e-7 * max(1.0, abs(analytic))
    assert errs[0] / max(errs[1], 1e-15) > 3.9

    # 2. Coulomb fit implicit response d(J^{-1} G) = J^{-1}(dG - dJ D) FD check
    aux_c, pairs_c = 8, 11
    m_tmp = rng.standard_normal((aux_c, aux_c))
    J = m_tmp @ m_tmp.T + 2.0 * np.eye(aux_c)
    je, jv = np.linalg.eigh(J)
    W = np.ascontiguousarray(jv @ np.diag(je**-0.5) @ jv.T)
    G = rng.standard_normal((aux_c, pairs_c))
    seed_d = rng.standard_normal((aux_c, pairs_c))
    fit_o = np.zeros_like(G)
    raw_b = np.zeros_like(G)
    met_b = np.zeros_like(J)
    assert (
        lib.eval_cfit(
            aux_c,
            pairs_c,
            _dptr(W),
            _dptr(G),
            _dptr(seed_d),
            _dptr(fit_o),
            _dptr(raw_b),
            _dptr(met_b),
        )
        == 0
    )
    assert np.allclose(fit_o, np.linalg.solve(J, G), rtol=1e-12, atol=1e-12)
    dJ = rng.standard_normal((aux_c, aux_c))
    dJ = 0.5 * (dJ + dJ.T)
    dG = rng.standard_normal((aux_c, pairs_c))
    dn = np.sqrt(float(np.sum(dJ * dJ) + np.sum(dG * dG)))
    dJ, dG = dJ / dn, dG / dn
    an_cf = float(np.sum(met_b * dJ) + np.sum(raw_b * dG))
    errs_cf = []
    for h in (1e-3, 5e-4):
        ep = float(np.sum(seed_d * np.linalg.solve(J + h * dJ, G + h * dG)))
        em = float(np.sum(seed_d * np.linalg.solve(J - h * dJ, G - h * dG)))
        errs_cf.append(abs((ep - em) / (2.0 * h) - an_cf))
    assert errs_cf[1] < 1e-8
    assert errs_cf[0] / max(errs_cf[1], 1e-15) > 3.5

    # 3. all_occupied_vx primal vs per-pair occupied_pair_vx + VJP FD on fit
    ov, vv, cv, av = 3, 4, 5, 7
    riv = ov + vv + cv
    fit = rng.standard_normal((av, ov, riv))
    rc = rng.standard_normal((av, ov, riv))
    rf = rng.standard_normal((av, ov, riv))
    mf = rng.standard_normal((av, av))
    mf = 0.5 * (mf + mf.T)
    rf2 = rng.standard_normal((av, ov, riv))
    mf2 = rng.standard_normal((av, av))
    mf2 = 0.5 * (mf2 + mf2.T)
    rfg = rng.standard_normal((av, ov, riv))
    mfg = rng.standard_normal((av, av))
    mfg = 0.5 * (mfg + mfg.T)
    bv = rng.standard_normal((ov, ov, ov, ov))
    bx = rng.standard_normal((ov, ov, ov, ov))

    def run_vx(fit_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        vo = np.zeros((ov, ov, ov, ov))
        xo = np.zeros((ov, ov, ov, ov))
        bf = np.zeros_like(fit_arr)
        assert (
            lib.eval_all_vx(
                ov,
                vv,
                cv,
                av,
                _dptr(fit_arr),
                _dptr(rc),
                _dptr(rf),
                _dptr(mf),
                _dptr(rf2),
                _dptr(mf2),
                _dptr(rfg),
                _dptr(mfg),
                _dptr(bv),
                _dptr(bx),
                _dptr(vo),
                _dptr(xo),
                _dptr(bf),
            )
            == 0
        )
        return vo, xo, bf

    v_all, x_all, bfit = run_vx(fit)
    # Check an off-diagonal pair (bra=(0,1), ket=(2,0)) against occupied_pair_vx!
    pair_prog = occupied_pair_vx(ov, vv, cv, av, bra_diagonal=False, ket_diagonal=False)
    sk = np.zeros(ov)
    sl = np.zeros(ov)
    sk[2] = 1.0
    sl[0] = 1.0
    pout = execute(
        pair_prog,
        {
            "bra_fit_i": fit[:, 0, :],
            "bra_fit_j": fit[:, 1, :],
            "bra_raw_coulomb_i": rc[:, 0, :],
            "bra_raw_coulomb_j": rc[:, 1, :],
            "bra_raw_f12_i": rf[:, 0, :],
            "bra_raw_f12_j": rf[:, 1, :],
            "bra_raw_f12_squared_i": rf2[:, 0, :],
            "bra_raw_f12_squared_j": rf2[:, 1, :],
            "bra_raw_f12_over_coulomb_i": rfg[:, 0, :],
            "bra_raw_f12_over_coulomb_j": rfg[:, 1, :],
            "bra_raw_double_commutator_i": np.zeros((av, riv)),
            "bra_raw_double_commutator_j": np.zeros((av, riv)),
            "ket_fit_i": fit[:, 2, :],
            "ket_fit_j": fit[:, 0, :],
            "ket_raw_coulomb_i": rc[:, 2, :],
            "ket_raw_coulomb_j": rc[:, 0, :],
            "ket_raw_f12_i": rf[:, 2, :],
            "ket_raw_f12_j": rf[:, 0, :],
            "ket_raw_f12_squared_i": rf2[:, 2, :],
            "ket_raw_f12_squared_j": rf2[:, 0, :],
            "ket_raw_f12_over_coulomb_i": rfg[:, 2, :],
            "ket_raw_f12_over_coulomb_j": rfg[:, 0, :],
            "ket_raw_double_commutator_i": np.zeros((av, riv)),
            "ket_raw_double_commutator_j": np.zeros((av, riv)),
            "metric_f12": mf,
            "metric_f12_squared": mf2,
            "metric_f12_over_coulomb": mfg,
            "metric_double_commutator": np.zeros((av, av)),
            "select_k": sk,
            "select_l": sl,
        },
    ).outputs
    assert np.isclose(v_all[0, 1, 2, 0], float(pout["v"]), rtol=1e-12, atol=1e-12)
    assert np.isclose(x_all[0, 1, 2, 0], float(pout["x"]), rtol=1e-12, atol=1e-12)

    dfit = rng.standard_normal(fit.shape)
    dfit /= np.linalg.norm(dfit)
    an_vx = float(np.sum(bfit * dfit))
    errs_vx = []
    for h in (2e-3, 1e-3):
        vp, xp, _ = run_vx(fit + h * dfit)
        vm, xm, _ = run_vx(fit - h * dfit)
        ep = float(np.sum(bv * vp) + np.sum(bx * xp))
        em = float(np.sum(bv * vm) + np.sum(bx * xm))
        errs_vx.append(abs((ep - em) / (2.0 * h) - an_vx))
    assert errs_vx[1] < 1e-7 * max(1.0, abs(an_vx))
    assert errs_vx[0] / max(errs_vx[1], 1e-15) > 3.5


def test_uhf_df_reference_hessian_symmetry_and_nuclear_adjoint_aot(
    tmp_path: Path,
) -> None:
    """Verify coupled DF-UHF orbital Hessian symmetry and exact nuclear transpose identity."""
    (tmp_path / "uhf_ref.hpp").write_text(emit_unrestricted_df_reference_aot_cpu())
    (tmp_path / "uhf_force.hpp").write_text(
        emit_unrestricted_f12_source_action_aot_cpu()
    )
    lib = _compile(
        tmp_path,
        "uhf_ref_driver",
        r"""
#include "uhf_ref.hpp"
#include "uhf_force.hpp"
#include <cstring>
#include <vector>

namespace ur = generativeqc::f12::uhf_ref_aot;
namespace uf = generativeqc::f12::uhf_force_aot;

extern "C" int eval_uhf_action(
    std::size_t na, std::size_t nb, std::size_t orb, std::size_t aux, std::size_t ao,
    const double* vv_a, const double* oo_a, const double* vo_a, const double* tr_a, const double* gap_a,
    const double* vv_b, const double* oo_b, const double* vo_b, const double* tr_b, const double* gap_b,
    double* out_a, double* out_b) {
  try {
    const std::size_t va = orb - na, vb = orb - nb;
    ur::uhf_df_orbital_action_Inputs in{};
    in.vv_alpha = vv_a; in.oo_alpha = oo_a; in.vo_alpha = vo_a; in.trial_alpha = tr_a; in.gap_alpha = gap_a;
    in.vv_beta = vv_b; in.oo_beta = oo_b; in.vo_beta = vo_b; in.trial_beta = tr_b; in.gap_beta = gap_b;
    std::vector<double> arena(ur::uhf_df_orbital_action_arena_elements(na, nb, orb, aux, ao));
    auto out = ur::run_uhf_df_orbital_action_cpu(na, nb, orb, aux, ao, in, arena.data(), arena.size());
    std::memcpy(out_a, out.alpha, va * na * sizeof(double));
    std::memcpy(out_b, out.beta, vb * nb * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}

extern "C" int eval_uhf_nuclear_adjoint(
    std::size_t na, std::size_t nb, std::size_t orb, std::size_t aux, std::size_t ao,
    const double* W, const double* dJ, const double* dR, const double* dS, const double* dH,
    const double* ca, const double* ba, const double* fsa, const double* ssa, const double* ea,
    const double* cb, const double* bb, const double* fsb, const double* ssb, const double* eb,
    const double* z_a, const double* z_b,
    double* dir_scalars_out, double* rhs_a_out, double* rhs_b_out,
    double* w_ovlp, double* w_hcore, double* w_met, double* w_3c) {
  try {
    const std::size_t va = orb - na, vb = orb - nb;
    ur::uhf_df_nuclear_direction_Inputs din{};
    din.whitener = W; din.dmetric = dJ; din.dthree_center = dR; din.doverlap = dS; din.dhcore = dH;
    din.coefficients_alpha = ca; din.df_alpha = ba; din.fock_seed_alpha = fsa; din.overlap_seed_alpha = ssa; din.occupied_energies_alpha = ea;
    din.coefficients_beta = cb; din.df_beta = bb; din.fock_seed_beta = fsb; din.overlap_seed_beta = ssb; din.occupied_energies_beta = eb;
    std::vector<double> d_arena(ur::uhf_df_nuclear_direction_arena_elements(na, nb, orb, aux, ao));
    auto dout = ur::run_uhf_df_nuclear_direction_cpu(na, nb, orb, aux, ao, din, d_arena.data(), d_arena.size());
    dir_scalars_out[0] = *dout.fixed_fock_alpha;
    dir_scalars_out[1] = *dout.metric_density_alpha;
    dir_scalars_out[2] = *dout.fixed_overlap_alpha;
    dir_scalars_out[3] = *dout.fixed_fock_beta;
    dir_scalars_out[4] = *dout.metric_density_beta;
    dir_scalars_out[5] = *dout.fixed_overlap_beta;
    std::memcpy(rhs_a_out, dout.rhs_alpha, va * na * sizeof(double));
    std::memcpy(rhs_b_out, dout.rhs_beta, vb * nb * sizeof(double));

    const double one = 1.0;
    ur::uhf_df_nuclear_weights_Inputs win{};
    win.whitener = W;
    win.coefficients_alpha = ca; win.df_alpha = ba; win.fock_seed_alpha = fsa; win.overlap_seed_alpha = ssa; win.occupied_energies_alpha = ea;
    win.coefficients_beta = cb; win.df_beta = bb; win.fock_seed_beta = fsb; win.overlap_seed_beta = ssb; win.occupied_energies_beta = eb;
    win.bar_fixed_fock_alpha = &one; win.bar_metric_density_alpha = &one; win.bar_fixed_overlap_alpha = &one;
    win.bar_fixed_fock_beta = &one; win.bar_metric_density_beta = &one; win.bar_fixed_overlap_beta = &one;
    win.bar_rhs_alpha = z_a; win.bar_rhs_beta = z_b;
    std::vector<double> w_arena(ur::uhf_df_nuclear_weights_arena_elements(na, nb, orb, aux, ao));
    auto wout = ur::run_uhf_df_nuclear_weights_cpu(na, nb, orb, aux, ao, win, w_arena.data(), w_arena.size());
    std::memcpy(w_ovlp, wout.overlap_ao, ao * ao * sizeof(double));
    std::memcpy(w_hcore, wout.hcore_ao, ao * ao * sizeof(double));
    std::memcpy(w_met, wout.coulomb_metric, aux * aux * sizeof(double));
    std::memcpy(w_3c, wout.ao_coulomb, aux * ao * ao * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}

extern "C" int eval_uhf_force(
    std::size_t n, const double* w, const double* t, const double* dref, double* force_out) {
  try {
    uf::uhf_f12_source_force_Inputs in{};
    in.weights = w; in.tangents = t; in.reference_gradient = dref;
    std::vector<double> arena(uf::uhf_f12_source_force_arena_elements(n));
    auto out = uf::run_uhf_f12_source_force_cpu(n, in, arena.data(), arena.size());
    *force_out = *out.force;
    return 0;
  } catch (...) { return 1; }
}
""",
    )
    assert isinstance(lib, ctypes.CDLL)
    dp = ctypes.POINTER(ctypes.c_double)
    lib.eval_uhf_action.argtypes = [ctypes.c_size_t] * 5 + [dp] * 12
    lib.eval_uhf_nuclear_adjoint.argtypes = [ctypes.c_size_t] * 5 + [dp] * 24
    lib.eval_uhf_force.argtypes = [ctypes.c_size_t] + [dp] * 4

    rng = np.random.default_rng(32008)
    na, nb, orb, aux, ao = 4, 2, 8, 6, 10
    va, vb = orb - na, orb - nb

    # 1. Verify DF-UHF orbital Hessian symmetry <u, H v> == <H u, v>
    ba_full = rng.standard_normal((aux, orb, orb))
    ba_full = 0.5 * (ba_full + np.swapaxes(ba_full, 1, 2))
    bb_full = rng.standard_normal((aux, orb, orb))
    bb_full = 0.5 * (bb_full + np.swapaxes(bb_full, 1, 2))
    gap_a, gap_b = 1.0 + rng.random((va, na)), 1.0 + rng.random((vb, nb))
    ua, ub = rng.standard_normal((va, na)), rng.standard_normal((vb, nb))
    wa, wb = rng.standard_normal((va, na)), rng.standard_normal((vb, nb))

    def apply_h(ta: np.ndarray, tb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        oa, ob = np.zeros_like(ta), np.zeros_like(tb)
        assert (
            lib.eval_uhf_action(
                na,
                nb,
                orb,
                aux,
                ao,
                _dptr(ba_full[:, na:, na:]),
                _dptr(ba_full[:, :na, :na]),
                _dptr(ba_full[:, na:, :na]),
                _dptr(ta),
                _dptr(gap_a),
                _dptr(bb_full[:, nb:, nb:]),
                _dptr(bb_full[:, :nb, :nb]),
                _dptr(bb_full[:, nb:, :nb]),
                _dptr(tb),
                _dptr(gap_b),
                _dptr(oa),
                _dptr(ob),
            )
            == 0
        )
        return oa, ob

    hua, hub = apply_h(ua, ub)
    hwa, hwb = apply_h(wa, wb)
    lhs = float(np.sum(wa * hua) + np.sum(wb * hub))
    rhs = float(np.sum(ua * hwa) + np.sum(ub * hwb))
    assert np.isclose(lhs, rhs, rtol=1e-13, atol=1e-13)

    # 2. Verify exact adjoint identity between nuclear_direction and nuclear_weights!
    W = rng.standard_normal((aux, aux))
    dJ = rng.standard_normal((aux, aux))
    dJ = 0.5 * (dJ + dJ.T)
    dR = rng.standard_normal((aux, ao, ao))
    dR = 0.5 * (dR + np.swapaxes(dR, 1, 2))
    dS = rng.standard_normal((ao, ao))
    dS = 0.5 * (dS + dS.T)
    dH = rng.standard_normal((ao, ao))
    dH = 0.5 * (dH + dH.T)
    ca, cb = rng.standard_normal((ao, orb)), rng.standard_normal((ao, orb))
    fsa, ssa = rng.standard_normal((orb, orb)), rng.standard_normal((orb, orb))
    fsb, ssb = rng.standard_normal((orb, orb)), rng.standard_normal((orb, orb))
    ea, eb = rng.standard_normal(na), rng.standard_normal(nb)
    za, zb = rng.standard_normal((va, na)), rng.standard_normal((vb, nb))

    scalars = np.zeros(6)
    rhs_a, rhs_b = np.zeros((va, na)), np.zeros((vb, nb))
    w_ovlp, w_hcore = np.zeros((ao, ao)), np.zeros((ao, ao))
    w_met, w_3c = np.zeros((aux, aux)), np.zeros((aux, ao, ao))
    assert (
        lib.eval_uhf_nuclear_adjoint(
            na,
            nb,
            orb,
            aux,
            ao,
            _dptr(W),
            _dptr(dJ),
            _dptr(dR),
            _dptr(dS),
            _dptr(dH),
            _dptr(ca),
            _dptr(ba_full),
            _dptr(fsa),
            _dptr(ssa),
            _dptr(ea),
            _dptr(cb),
            _dptr(bb_full),
            _dptr(fsb),
            _dptr(ssb),
            _dptr(eb),
            _dptr(za),
            _dptr(zb),
            _dptr(scalars),
            _dptr(rhs_a),
            _dptr(rhs_b),
            _dptr(w_ovlp),
            _dptr(w_hcore),
            _dptr(w_met),
            _dptr(w_3c),
        )
        == 0
    )
    fwd_dot = float(np.sum(scalars) + np.sum(za * rhs_a) + np.sum(zb * rhs_b))
    rev_dot = float(
        np.sum(w_ovlp * dS)
        + np.sum(w_hcore * dH)
        + np.sum(w_met * dJ)
        + np.sum(w_3c * dR)
    )
    assert np.isclose(fwd_dot, rev_dot, rtol=1e-12, atol=1e-12)

    # 3. Flattened force contraction at dynamic size 19
    vec_w = rng.standard_normal(19)
    vec_t = rng.standard_normal(19)
    dref = np.array(0.42, dtype=np.float64)
    f_out = ctypes.c_double(0.0)
    assert (
        lib.eval_uhf_force(
            19, _dptr(vec_w), _dptr(vec_t), _dptr(dref), ctypes.byref(f_out)
        )
        == 0
    )
    assert np.isclose(f_out.value, -(0.42 + float(np.dot(vec_w, vec_t))), rtol=1e-14)


def test_phase_a_cuda_headers_compile_with_nvcc(tmp_path: Path) -> None:
    """Compile all Phase A generated CUDA/cuBLAS headers with nvcc."""
    (tmp_path / "canon_cu.cuh").write_text(emit_canonical_frame_aot_cuda())
    (tmp_path / "canon_seed.cuh").write_text(emit_canonical_frame_cuda())
    (tmp_path / "frame_cu.cuh").write_text(emit_f12_frame_response_aot_cuda())
    (tmp_path / "mo_src_cu.cuh").write_text(emit_f12_mo_sources_aot_cuda())
    (tmp_path / "cfit_cu.cuh").write_text(emit_coulomb_fit_response_aot_cuda())
    (tmp_path / "all_vx_cu.cuh").write_text(emit_all_occupied_vx_aot_cuda())
    (tmp_path / "uhf_ref_cu.cuh").write_text(emit_unrestricted_df_reference_aot_cuda())
    (tmp_path / "uhf_force_cu.cuh").write_text(
        emit_unrestricted_f12_source_action_aot_cuda()
    )
    _compile(
        tmp_path,
        "phase_a_cuda_smoke",
        r"""
#include "canon_cu.cuh"
#include "canon_seed.cuh"
#include "frame_cu.cuh"
#include "mo_src_cu.cuh"
#include "cfit_cu.cuh"
#include "all_vx_cu.cuh"
#include "uhf_ref_cu.cuh"
#include "uhf_force_cu.cuh"

void instantiate_phase_a(cublasHandle_t h, double* arena, std::size_t n) {
  generativeqc::method::canonical_frame_cuda_aot::orbital_metric_cotangent_Inputs c_in{};
  (void)generativeqc::method::canonical_frame_cuda_aot::run_orbital_metric_cotangent_cuda(8, 5, c_in, arena, n, h);
  generativeqc::f12::frame_response_cuda_aot::frame_kernel_cotangent_Inputs f_in{};
  (void)generativeqc::f12::frame_response_cuda_aot::run_frame_kernel_cotangent_cuda(8, 3, 5, f_in, arena, n, h);
  generativeqc::f12::mo_sources_cuda_aot::f12_mo_sources_vjp_Inputs m_in{};
  (void)generativeqc::f12::mo_sources_cuda_aot::run_f12_mo_sources_vjp_cuda(8, 6, 2, 5, m_in, arena, n, h);
  generativeqc::f12::coulomb_fit_cuda_aot::coulomb_fit_response_Inputs cf_in{};
  (void)generativeqc::f12::coulomb_fit_cuda_aot::run_coulomb_fit_response_cuda(5, 7, cf_in, arena, n, h);
  generativeqc::f12::all_vx_cuda_aot::all_occupied_vx_vjp_Inputs vx_in{};
  (void)generativeqc::f12::all_vx_cuda_aot::run_all_occupied_vx_vjp_cuda(2, 3, 4, 5, vx_in, arena, n, h);
  generativeqc::f12::uhf_ref_cuda_aot::uhf_df_nuclear_weights_Inputs ur_in{};
  (void)generativeqc::f12::uhf_ref_cuda_aot::run_uhf_df_nuclear_weights_cuda(2, 3, 7, 5, 9, ur_in, arena, n, h);
  generativeqc::f12::uhf_force_cuda_aot::uhf_f12_source_force_Inputs uf_in{};
  (void)generativeqc::f12::uhf_force_cuda_aot::run_uhf_f12_source_force_cuda(10, uf_in, arena, n, h);
}
""",
        cuda=True,
    )
