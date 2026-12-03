"""Compiled CPU/FD and nvcc CUDA tests for Phase C RHF/UHF CCSD-F12b & virtual-bounded ladders."""

from __future__ import annotations

import ctypes
import shutil
from pathlib import Path

import numpy as np
import pytest
from generativeqc_compiler.cc.f12_factor_response import (
    emit_coulomb_gram_factor_response_aot_cpu,
    emit_coulomb_gram_factor_response_aot_cuda,
)
from generativeqc_compiler.cc.f12_geminal_energy import (
    all_pair_geminal_energy,
    emit_all_pair_geminal_energy_aot_cpu,
    emit_all_pair_geminal_energy_aot_cuda,
)
from generativeqc_compiler.cc.uccsd_coulomb_blocks import (
    antisymmetrized_integral_requests,
)
from generativeqc_compiler.cc.uccsd_df_virtual_ladder import (
    emit_uccsd_df_virtual_ladder_aot_cpu,
    emit_uccsd_df_virtual_ladder_aot_cuda,
)
from generativeqc_compiler.cc.uccsd_f12_quadratic import (
    emit_uccsd_f12_quadratic_aot_cpu,
    emit_uccsd_f12_quadratic_aot_cuda,
    unrestricted_fixed_geminal_quadratic_pair,
)
from generativeqc_compiler.cc.uccsd_f12_sources import (
    build_uccsd_f12_correction_program,
    emit_batched_obs_w_projection_aot_cuda,
    emit_uccsd_f12_pair_sources_aot_cuda,
)
from generativeqc_compiler.cc.uccsd_layout import UCCSDLayout
from generativeqc_compiler.cc.uccsd_uhf_virtual_panels import (
    emit_uhf_mixed_virtual_panel_aot_cpu,
    emit_uhf_mixed_virtual_panel_aot_cuda,
)
from generativeqc_compiler.common.compiler_cache import (
    resolve_compiler_cache,
    run_cached_compiler,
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


def test_geminal_energy_gram_response_and_ucc_f12_quadratic_aot_cpu(
    tmp_path: Path,
) -> None:
    """Verify CC-F12 geminal energy, Gram response, and symbolic-slice UCCSD-F12b B/X."""
    (tmp_path / "gem_e.hpp").write_text(emit_all_pair_geminal_energy_aot_cpu())
    (tmp_path / "gram.hpp").write_text(emit_coulomb_gram_factor_response_aot_cpu())
    (tmp_path / "quad_ab.hpp").write_text(
        emit_uccsd_f12_quadratic_aot_cpu(channel="alpha_beta")
    )
    lib = _compile(
        tmp_path,
        "cc_f12_energy_quad_driver",
        r"""
#include "gem_e.hpp"
#include "gram.hpp"
#include "quad_ab.hpp"
#include <cstring>
#include <vector>

namespace ge = generativeqc::cc::f12_geminal_energy_aot;
namespace gr = generativeqc::cc::f12_factor_response_aot;
namespace qd = generativeqc::cc::ucc_f12_quad_aot;

extern "C" int eval_gem_energy(
    std::size_t occ, std::size_t vir,
    const double* b, const double* c, const double* foo,
    const double* t1, const double* t2, const double* v,
    const double* v_ov, const double* v_vo, const double* v_vv, const double* x,
    double* e_a_out, double* e_b_out, double* bt1_out, double* bt2_out) {
  try {
    ge::all_pair_geminal_energy_Inputs in{};
    in.b = b; in.c = c; in.foo = foo; in.t1 = t1; in.t2 = t2;
    in.v = v; in.v_ov = v_ov; in.v_vo = v_vo; in.v_vv = v_vv; in.x = x;
    std::vector<double> arena(ge::all_pair_geminal_energy_arena_elements(occ, vir));
    auto out = ge::run_all_pair_geminal_energy_cpu(occ, vir, in, arena.data(), arena.size());
    *e_a_out = *out.f12a_geminal_energy;
    *e_b_out = *out.f12b_extra_energy;

    const double one = 1.0;
    ge::all_pair_geminal_energy_vjp_Inputs vin{};
    vin.bar_f12a_geminal_energy = &one; vin.bar_f12b_extra_energy = &one;
    vin.c = c; vin.foo = foo; vin.t1 = t1; vin.t2 = t2; vin.v_ov = v_ov; vin.v_vo = v_vo; vin.v_vv = v_vv; vin.x = x;
    std::vector<double> varena(ge::all_pair_geminal_energy_vjp_arena_elements(occ, vir));
    auto vout = ge::run_all_pair_geminal_energy_vjp_cpu(occ, vir, vin, varena.data(), varena.size());
    std::memcpy(bt1_out, vout.bar_t1, occ * vir * sizeof(double));
    std::memcpy(bt2_out, vout.bar_t2, occ * occ * vir * vir * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}

extern "C" int eval_gram(
    std::size_t aux, std::size_t pairs,
    const double* W, const double* raw, const double* abar, const double* fit,
    double* white_out, double* rbar_out, double* mbar_out) {
  try {
    gr::coulomb_gram_factor_response_Inputs in{};
    in.whitener = W; in.raw = raw; in.whitened_bar = abar; in.fitted = fit;
    std::vector<double> arena(gr::coulomb_gram_factor_response_arena_elements(aux, pairs));
    auto out = gr::run_coulomb_gram_factor_response_cpu(aux, pairs, in, arena.data(), arena.size());
    std::memcpy(white_out, out.whitened, aux * pairs * sizeof(double));
    std::memcpy(rbar_out, out.raw_bar, aux * pairs * sizeof(double));
    std::memcpy(mbar_out, out.metric_bar, aux * aux * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}

extern "C" int eval_quad_ab(
    std::size_t na, std::size_t nb, std::size_t obs, std::size_t cabs, std::size_t aux,
    const double* s_ab, const double* ex_l, const double* ex_r,
    const double* fit_l, const double* fit_r,
    const double* f_fit_l, const double* f_fit_r,
    const double* f_rg_l, const double* f_rg_r,
    const double* f_rf2_l, const double* f_rf2_r,
    const double* fock_l, const double* fock_r,
    const double* m_dc, const double* m_g, const double* m_f2,
    const double* rdc_l, const double* rdc_r,
    const double* rg_l, const double* rg_r,
    const double* rf2_l, const double* rf2_r,
    const double* si, const double* sj,
    double* b_out, double* x_out, double* bar_s_out, double* bar_fl_out) {
  try {
    const std::size_t ri = obs + cabs;
    qd::ucc_f12_quad_alpha_beta_Inputs in{};
    in.cross_overlap = s_ab; in.exchange_left = ex_l; in.exchange_right = ex_r;
    in.fit_left = fit_l; in.fit_right = fit_r;
    in.fock_fit_left = f_fit_l; in.fock_fit_right = f_fit_r;
    in.fock_raw_geminal_left = f_rg_l; in.fock_raw_geminal_right = f_rg_r;
    in.fock_raw_squared_geminal_left = f_rf2_l; in.fock_raw_squared_geminal_right = f_rf2_r;
    in.fock_left = fock_l; in.fock_right = fock_r;
    in.metric_double_commutator = m_dc; in.metric_geminal = m_g; in.metric_squared_geminal = m_f2;
    in.raw_double_commutator_left = rdc_l; in.raw_double_commutator_right = rdc_r;
    in.raw_geminal_left = rg_l; in.raw_geminal_right = rg_r;
    in.raw_squared_geminal_left = rf2_l; in.raw_squared_geminal_right = rf2_r;
    in.select_i_full = si; in.select_j_full = sj;
    std::vector<double> arena(qd::ucc_f12_quad_alpha_beta_arena_elements(na, nb, obs, cabs, aux));
    auto out = qd::run_ucc_f12_quad_alpha_beta_cpu(na, nb, obs, cabs, aux, in, arena.data(), arena.size());
    *b_out = *out.b_energy;
    *x_out = *out.x_fock_energy;

    const double one = 1.0, neg_one = -1.0;
    qd::ucc_f12_quad_alpha_beta_vjp_Inputs vin{};
    vin.bar_b_energy = &one; vin.bar_x_fock_energy = &neg_one;
    vin.cross_overlap = s_ab; vin.exchange_left = ex_l; vin.exchange_right = ex_r;
    vin.fit_left = fit_l; vin.fit_right = fit_r;
    vin.fock_fit_left = f_fit_l; vin.fock_fit_right = f_fit_r;
    vin.fock_raw_geminal_left = f_rg_l; vin.fock_raw_geminal_right = f_rg_r;
    vin.fock_raw_squared_geminal_left = f_rf2_l; vin.fock_raw_squared_geminal_right = f_rf2_r;
    vin.fock_left = fock_l; vin.fock_right = fock_r;
    vin.metric_double_commutator = m_dc; vin.metric_geminal = m_g; vin.metric_squared_geminal = m_f2;
    vin.raw_double_commutator_left = rdc_l; vin.raw_double_commutator_right = rdc_r;
    vin.raw_geminal_left = rg_l; vin.raw_geminal_right = rg_r;
    vin.raw_squared_geminal_left = rf2_l; vin.raw_squared_geminal_right = rf2_r;
    vin.select_i_full = si; vin.select_j_full = sj;
    std::vector<double> varena(qd::ucc_f12_quad_alpha_beta_vjp_arena_elements(na, nb, obs, cabs, aux));
    auto vout = qd::run_ucc_f12_quad_alpha_beta_vjp_cpu(na, nb, obs, cabs, aux, vin, varena.data(), varena.size());
    std::memcpy(bar_s_out, vout.bar_cross_overlap, ri * ri * sizeof(double));
    std::memcpy(bar_fl_out, vout.bar_fock_left, ri * ri * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}
""",
    )
    assert isinstance(lib, ctypes.CDLL)
    dp = ctypes.POINTER(ctypes.c_double)
    lib.eval_gem_energy.argtypes = [ctypes.c_size_t] * 2 + [dp] * 14
    lib.eval_gram.argtypes = [ctypes.c_size_t] * 2 + [dp] * 7
    lib.eval_quad_ab.argtypes = [ctypes.c_size_t] * 5 + [dp] * 28

    rng = np.random.default_rng(32011)
    # 1. All-pair geminal energy + VJP at dynamic (occ=4, vir=6)
    occ, vir = 4, 6
    b = rng.standard_normal((occ, occ, occ, occ))
    c = rng.standard_normal((occ, occ, vir, vir))
    foo = rng.standard_normal((occ, occ))
    t1 = rng.standard_normal((occ, vir))
    t2 = rng.standard_normal((occ, occ, vir, vir))
    v = rng.standard_normal((occ, occ, occ, occ))
    v_ov = rng.standard_normal((occ, occ, occ, vir))
    v_vo = rng.standard_normal((occ, occ, vir, occ))
    v_vv = rng.standard_normal((occ, occ, vir, vir))
    x_mat = rng.standard_normal((occ, occ, occ, occ))

    def run_ge(
        t1_i: np.ndarray, t2_i: np.ndarray
    ) -> tuple[float, float, np.ndarray, np.ndarray]:
        ea, eb = ctypes.c_double(0.0), ctypes.c_double(0.0)
        bt1, bt2 = np.zeros_like(t1_i), np.zeros_like(t2_i)
        assert (
            lib.eval_gem_energy(
                occ,
                vir,
                _dptr(b),
                _dptr(c),
                _dptr(foo),
                _dptr(t1_i),
                _dptr(t2_i),
                _dptr(v),
                _dptr(v_ov),
                _dptr(v_vo),
                _dptr(v_vv),
                _dptr(x_mat),
                ctypes.byref(ea),
                ctypes.byref(eb),
                _dptr(bt1),
                _dptr(bt2),
            )
            == 0
        )
        return float(ea.value), float(eb.value), bt1, bt2

    ea0, eb0, bt1, bt2 = run_ge(t1, t2)
    ref_ge = execute(
        all_pair_geminal_energy(occ, vir),
        {
            "b": b,
            "c": c,
            "foo": foo,
            "t1": t1,
            "t2": t2,
            "v": v,
            "v_ov": v_ov,
            "v_vo": v_vo,
            "v_vv": v_vv,
            "x": x_mat,
        },
    ).outputs
    assert np.isclose(ea0, float(ref_ge["f12a_geminal_energy"]), rtol=1e-13)
    assert np.isclose(eb0, float(ref_ge["f12b_extra_energy"]), rtol=1e-13)

    dt1, dt2 = rng.standard_normal(t1.shape), rng.standard_normal(t2.shape)
    dn = np.sqrt(float(np.sum(dt1 * dt1) + np.sum(dt2 * dt2)))
    dt1, dt2 = dt1 / dn, dt2 / dn
    an_ge = float(np.sum(bt1 * dt1) + np.sum(bt2 * dt2))
    ep = sum(run_ge(t1 + 1e-4 * dt1, t2 + 1e-4 * dt2)[:2])
    em = sum(run_ge(t1 - 1e-4 * dt1, t2 - 1e-4 * dt2)[:2])
    assert abs((ep - em) / 2e-4 - an_ge) < 1e-9 * max(1.0, abs(an_ge))

    # 2. Coulomb Gram factor response at dynamic (aux=9, pairs=13)
    aux_g, pairs_g = 9, 13
    tmp = rng.standard_normal((aux_g, aux_g))
    J = tmp @ tmp.T + 2.0 * np.eye(aux_g)
    je, jv = np.linalg.eigh(J)
    W = np.ascontiguousarray(jv @ np.diag(je**-0.5) @ jv.T)
    G = rng.standard_normal((aux_g, pairs_g))
    D = np.linalg.solve(J, G)
    A0 = W @ G
    H_sym = rng.standard_normal((pairs_g, pairs_g))
    H_sym = 0.5 * (H_sym + H_sym.T)
    # Functional phi(A) = Tr(A^T A H) -> dphi/dA = 2 A H (depends on A only via A^T A!)
    abar = 2.0 * A0 @ H_sym
    wh_o, rb_o, mb_o = np.zeros_like(A0), np.zeros_like(G), np.zeros_like(J)
    assert (
        lib.eval_gram(
            aux_g,
            pairs_g,
            _dptr(W),
            _dptr(G),
            _dptr(abar),
            _dptr(D),
            _dptr(wh_o),
            _dptr(rb_o),
            _dptr(mb_o),
        )
        == 0
    )
    assert np.allclose(wh_o, A0, rtol=1e-12, atol=1e-12)
    dJ = rng.standard_normal((aux_g, aux_g))
    dJ = 0.5 * (dJ + dJ.T)
    dG = rng.standard_normal((aux_g, pairs_g))
    dng = np.sqrt(float(np.sum(dJ * dJ) + np.sum(dG * dG)))
    dJ, dG = dJ / dng, dG / dng
    an_gr = float(np.sum(mb_o * dJ) + np.sum(rb_o * dG))

    def gram_phi(j_mat: np.ndarray, g_mat: np.ndarray) -> float:
        return float(np.trace(g_mat.T @ np.linalg.solve(j_mat, g_mat) @ H_sym))

    errs_gr = []
    for h in (2e-3, 1e-3):
        errs_gr.append(
            abs(
                (gram_phi(J + h * dJ, G + h * dG) - gram_phi(J - h * dJ, G - h * dG))
                / (2.0 * h)
                - an_gr
            )
        )
    assert errs_gr[1] < 1e-7 * max(1.0, abs(an_gr))
    assert errs_gr[0] / max(errs_gr[1], 1e-15) > 3.5

    # 3. Symbolic-slice UCCSD-F12b quadratic B/X (alpha_beta) vs 3D full-occupied reference + VJP FD!
    na, nb, obs, cabs, aux = 3, 2, 8, 5, 7
    ri = obs + cabs
    s_ab = rng.standard_normal((ri, ri))
    ex_l = rng.standard_normal((ri, ri))
    ex_r = rng.standard_normal((ri, ri))
    fock_l = rng.standard_normal((ri, ri))
    fock_r = rng.standard_normal((ri, ri))
    m_dc, m_g, m_f2 = (rng.standard_normal((aux, aux)) for _ in range(3))
    fit_l3 = rng.standard_normal((aux, na, ri))
    fit_r3 = rng.standard_normal((aux, nb, ri))
    rg_l3 = rng.standard_normal((aux, na, ri))
    rg_r3 = rng.standard_normal((aux, nb, ri))
    rf2_l3 = rng.standard_normal((aux, na, ri))
    rf2_r3 = rng.standard_normal((aux, nb, ri))
    rdc_l3 = rng.standard_normal((aux, na, ri))
    rdc_r3 = rng.standard_normal((aux, nb, ri))
    si_occ, sj_occ = np.zeros(na), np.zeros(nb)
    si_occ[1], sj_occ[0] = 1.0, 1.0
    si_full, sj_full = np.zeros(ri), np.zeros(ri)
    si_full[1], sj_full[0] = 1.0, 1.0

    fl_sel = fock_l[:na, :na] @ si_occ
    fr_sel = fock_r[:nb, :nb] @ sj_occ

    def run_q(
        sab_i: np.ndarray, fl_i: np.ndarray
    ) -> tuple[float, float, np.ndarray, np.ndarray]:
        bo, xo = ctypes.c_double(0.0), ctypes.c_double(0.0)
        bs, bfl = np.zeros((ri, ri)), np.zeros((ri, ri))
        assert (
            lib.eval_quad_ab(
                na,
                nb,
                obs,
                cabs,
                aux,
                _dptr(sab_i),
                _dptr(ex_l),
                _dptr(ex_r),
                _dptr(fit_l3[:, 1, :]),
                _dptr(fit_r3[:, 0, :]),
                _dptr(np.einsum("aip,i->ap", fit_l3, fl_sel)),
                _dptr(np.einsum("aip,i->ap", fit_r3, fr_sel)),
                _dptr(np.einsum("aip,i->ap", rg_l3, fl_sel)),
                _dptr(np.einsum("aip,i->ap", rg_r3, fr_sel)),
                _dptr(np.einsum("aip,i->ap", rf2_l3, fl_sel)),
                _dptr(np.einsum("aip,i->ap", rf2_r3, fr_sel)),
                _dptr(fl_i),
                _dptr(fock_r),
                _dptr(m_dc),
                _dptr(m_g),
                _dptr(m_f2),
                _dptr(rdc_l3[:, 1, :]),
                _dptr(rdc_r3[:, 0, :]),
                _dptr(rg_l3[:, 1, :]),
                _dptr(rg_r3[:, 0, :]),
                _dptr(rf2_l3[:, 1, :]),
                _dptr(rf2_r3[:, 0, :]),
                _dptr(si_full),
                _dptr(sj_full),
                ctypes.byref(bo),
                ctypes.byref(xo),
                _dptr(bs),
                _dptr(bfl),
            )
            == 0
        )
        return float(bo.value), float(xo.value), bs, bfl

    bq, xq, bs, bfl = run_q(s_ab, fock_l)
    ref_3d = execute(
        unrestricted_fixed_geminal_quadratic_pair(
            (na, obs - na, cabs), (nb, obs - nb, cabs), aux, channel="alpha_beta"
        ),
        {
            "cross_overlap": s_ab,
            "exchange_left": ex_l,
            "exchange_right": ex_r,
            "fock_left": fock_l,
            "fock_right": fock_r,
            "fit_left": fit_l3,
            "fit_right": fit_r3,
            "raw_geminal_left": rg_l3,
            "raw_geminal_right": rg_r3,
            "raw_squared_geminal_left": rf2_l3,
            "raw_squared_geminal_right": rf2_r3,
            "raw_double_commutator_left": rdc_l3,
            "raw_double_commutator_right": rdc_r3,
            "metric_double_commutator": m_dc,
            "metric_geminal": m_g,
            "metric_squared_geminal": m_f2,
            "select_i": si_occ,
            "select_j": sj_occ,
        },
    ).outputs
    assert np.isclose(bq, float(ref_3d["b_energy"]), rtol=1e-12, atol=1e-12)
    assert np.isclose(xq, float(ref_3d["x_fock_energy"]), rtol=1e-12, atol=1e-12)

    ds, dfl = rng.standard_normal((ri, ri)), rng.standard_normal((ri, ri))
    dnq = np.sqrt(float(np.sum(ds * ds) + np.sum(dfl * dfl)))
    ds, dfl = ds / dnq, dfl / dnq
    an_q = float(np.sum(bs * ds) + np.sum(bfl * dfl))
    errs_q = []
    for h in (2e-3, 1e-3):
        bp, xp, _, _ = run_q(s_ab + h * ds, fock_l + h * dfl)
        bm, xm, _, _ = run_q(s_ab - h * ds, fock_l - h * dfl)
        errs_q.append(abs(((bp - xp) - (bm - xm)) / (2.0 * h) - an_q))
    assert errs_q[1] < 1e-7 * max(1.0, abs(an_q))
    assert errs_q[0] / max(errs_q[1], 1e-15) > 3.5


def test_virtual_bounded_df_ladder_uhf_panels_and_coulomb_blocks(
    tmp_path: Path,
) -> None:
    """Verify virtual-bounded DF ladder AOT against explicit 4-virtual ERI + adjoint checks."""
    (tmp_path / "df_ladder.hpp").write_text(emit_uccsd_df_virtual_ladder_aot_cpu())
    (tmp_path / "mix_panel.hpp").write_text(emit_uhf_mixed_virtual_panel_aot_cpu())
    lib = _compile(
        tmp_path,
        "ucc_ladder_driver",
        r"""
#include "df_ladder.hpp"
#include "mix_panel.hpp"
#include <cstring>
#include <vector>

namespace dl = generativeqc::cc::ucc_df_ladder_aot;
namespace mp = generativeqc::cc::uhf_mixed_panel_aot;

extern "C" int eval_df_ladder(
    std::size_t oa, std::size_t ob, std::size_t va, std::size_t vb, std::size_t aux,
    const double* tau_aa, const double* tau_ab, const double* tau_bb,
    const double* fa, const double* fb, const double* ra, const double* rb,
    const double* br_aa, const double* br_ab, const double* br_bb,
    double* r2aa_o, double* r2ab_o, double* r2bb_o,
    double* btaa_o, double* btab_o, double* btbb_o,
    double* bfa_o, double* bfb_o, double* bra_o, double* brb_o) {
  try {
    dl::ucc_df_ladder_primal_Inputs in{};
    in.tau_aa = tau_aa; in.tau_ab = tau_ab; in.tau_bb = tau_bb;
    in.fit_left_alpha = fa; in.fit_left_beta = fb;
    in.raw_right_alpha = ra; in.raw_right_beta = rb;
    std::vector<double> arena(dl::ucc_df_ladder_primal_arena_elements(oa, ob, va, vb, aux));
    auto out = dl::run_ucc_df_ladder_primal_cpu(oa, ob, va, vb, aux, in, arena.data(), arena.size());
    std::memcpy(r2aa_o, out.r2aa, oa * oa * va * va * sizeof(double));
    std::memcpy(r2ab_o, out.r2ab, oa * ob * va * vb * sizeof(double));
    std::memcpy(r2bb_o, out.r2bb, ob * ob * vb * vb * sizeof(double));

    dl::ucc_df_ladder_tau_vjp_Inputs tin{};
    tin.bar_r2aa = br_aa; tin.bar_r2ab = br_ab; tin.bar_r2bb = br_bb;
    tin.fit_left_alpha = fa; tin.fit_left_beta = fb;
    tin.raw_right_alpha = ra; tin.raw_right_beta = rb;
    std::vector<double> tarena(dl::ucc_df_ladder_tau_vjp_arena_elements(oa, ob, va, vb, aux));
    auto tout = dl::run_ucc_df_ladder_tau_vjp_cpu(oa, ob, va, vb, aux, tin, tarena.data(), tarena.size());
    std::memcpy(btaa_o, tout.bar_tau_aa, oa * oa * va * va * sizeof(double));
    std::memcpy(btab_o, tout.bar_tau_ab, oa * ob * va * vb * sizeof(double));
    std::memcpy(btbb_o, tout.bar_tau_bb, ob * ob * vb * vb * sizeof(double));

    dl::ucc_df_ladder_factor_vjp_Inputs fin{};
    fin.bar_r2aa = br_aa; fin.bar_r2ab = br_ab; fin.bar_r2bb = br_bb;
    fin.tau_aa = tau_aa; fin.tau_ab = tau_ab; fin.tau_bb = tau_bb;
    fin.fit_left_alpha = fa; fin.fit_left_beta = fb;
    fin.raw_right_alpha = ra; fin.raw_right_beta = rb;
    std::vector<double> farena(dl::ucc_df_ladder_factor_vjp_arena_elements(oa, ob, va, vb, aux));
    auto fout = dl::run_ucc_df_ladder_factor_vjp_cpu(oa, ob, va, vb, aux, fin, farena.data(), farena.size());
    std::memcpy(bfa_o, fout.bar_fit_left_alpha, aux * va * va * sizeof(double));
    std::memcpy(bfb_o, fout.bar_fit_left_beta, aux * vb * vb * sizeof(double));
    std::memcpy(bra_o, fout.bar_raw_right_alpha, aux * va * va * sizeof(double));
    std::memcpy(brb_o, fout.bar_raw_right_beta, aux * vb * vb * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}
""",
    )
    assert isinstance(lib, ctypes.CDLL)
    dp = ctypes.POINTER(ctypes.c_double)
    lib.eval_df_ladder.argtypes = [ctypes.c_size_t] * 5 + [dp] * 20

    rng = np.random.default_rng(32012)
    oa, ob, va, vb, aux = 3, 2, 5, 4, 7
    tau_aa = rng.standard_normal((oa, oa, va, va))
    tau_aa = 0.5 * (tau_aa - np.swapaxes(tau_aa, 2, 3))
    tau_ab = rng.standard_normal((oa, ob, va, vb))
    tau_bb = rng.standard_normal((ob, ob, vb, vb))
    tau_bb = 0.5 * (tau_bb - np.swapaxes(tau_bb, 2, 3))
    fa, fb = rng.standard_normal((aux, va, va)), rng.standard_normal((aux, vb, vb))
    ra, rb = rng.standard_normal((aux, va, va)), rng.standard_normal((aux, vb, vb))
    br_aa = rng.standard_normal((oa, oa, va, va))
    br_ab = rng.standard_normal((oa, ob, va, vb))
    br_bb = rng.standard_normal((ob, ob, vb, vb))

    r2aa, r2ab, r2bb = (
        np.zeros_like(tau_aa),
        np.zeros_like(tau_ab),
        np.zeros_like(tau_bb),
    )
    btaa, btab, btbb = (
        np.zeros_like(tau_aa),
        np.zeros_like(tau_ab),
        np.zeros_like(tau_bb),
    )
    bfa, bfb, bra, brb = (np.zeros_like(x) for x in (fa, fb, ra, rb))
    assert (
        lib.eval_df_ladder(
            oa,
            ob,
            va,
            vb,
            aux,
            _dptr(tau_aa),
            _dptr(tau_ab),
            _dptr(tau_bb),
            _dptr(fa),
            _dptr(fb),
            _dptr(ra),
            _dptr(rb),
            _dptr(br_aa),
            _dptr(br_ab),
            _dptr(br_bb),
            _dptr(r2aa),
            _dptr(r2ab),
            _dptr(r2bb),
            _dptr(btaa),
            _dptr(btab),
            _dptr(btbb),
            _dptr(bfa),
            _dptr(bfb),
            _dptr(bra),
            _dptr(brb),
        )
        == 0
    )

    # Compare against explicit 4-virtual ERI contraction (proves virtual-bounded exactness!)
    eri_aa = np.einsum("Pae,Pbf->abef", fa, ra)
    eri_aa_anti = eri_aa - np.swapaxes(eri_aa, 2, 3)
    eri_ab = np.einsum("Pae,Pbf->abef", fa, rb)
    eri_bb = np.einsum("Pae,Pbf->abef", fb, rb)
    eri_bb_anti = eri_bb - np.swapaxes(eri_bb, 2, 3)
    assert np.allclose(
        r2aa,
        0.5 * np.einsum("ijef,abef->ijab", tau_aa, eri_aa_anti),
        rtol=1e-12,
        atol=1e-12,
    )
    assert np.allclose(
        r2ab, np.einsum("ijef,abef->ijab", tau_ab, eri_ab), rtol=1e-12, atol=1e-12
    )
    assert np.allclose(
        r2bb,
        0.5 * np.einsum("ijef,abef->ijab", tau_bb, eri_bb_anti),
        rtol=1e-12,
        atol=1e-12,
    )

    # Exact linear adjoint identity: <bar_r, R(tau)> == <bar_tau, tau>
    lhs = float(np.sum(br_aa * r2aa) + np.sum(br_ab * r2ab) + np.sum(br_bb * r2bb))
    rhs = float(np.sum(btaa * tau_aa) + np.sum(btab * tau_ab) + np.sum(btbb * tau_bb))
    assert np.isclose(lhs, rhs, rtol=1e-12, atol=1e-12)

    # Verify antisymmetrized_integral_requests and build_uccsd_f12_correction_program
    reqs_aa = antisymmetrized_integral_requests(
        ((0, 1), (0, 1), (2, 3), (2, 3)), ("alpha", "alpha", "alpha", "alpha")
    )
    reqs_ab = antisymmetrized_integral_requests(
        ((0, 1), (0, 1), (2, 3), (2, 3)), ("alpha", "beta", "alpha", "beta")
    )
    assert len(reqs_aa) == 2 and len(reqs_ab) == 1
    corr = build_uccsd_f12_correction_program(UCCSDLayout(2, 2, 3, 3))
    assert "correlation_energy" in corr.outputs and "r2ab" in corr.outputs


def test_phase_c_uccsd_f12_cuda_headers_compile_with_nvcc(tmp_path: Path) -> None:
    """Compile all Phase C UCCSD-F12b and virtual-bounded ladder CUDA/cuBLAS headers."""
    (tmp_path / "gem_e.cuh").write_text(emit_all_pair_geminal_energy_aot_cuda())
    (tmp_path / "gram.cuh").write_text(emit_coulomb_gram_factor_response_aot_cuda())
    (tmp_path / "ucc_src.cuh").write_text(
        emit_uccsd_f12_pair_sources_aot_cuda(channel="alpha_beta")
    )
    (tmp_path / "batch_w.cuh").write_text(emit_batched_obs_w_projection_aot_cuda())
    (tmp_path / "quad_ab.cuh").write_text(
        emit_uccsd_f12_quadratic_aot_cuda(channel="alpha_beta")
    )
    (tmp_path / "df_lad.cuh").write_text(emit_uccsd_df_virtual_ladder_aot_cuda())
    (tmp_path / "mix_pan.cuh").write_text(emit_uhf_mixed_virtual_panel_aot_cuda())
    _compile(
        tmp_path,
        "phase_c_cuda_smoke",
        r"""
#include "gem_e.cuh"
#include "gram.cuh"
#include "ucc_src.cuh"
#include "batch_w.cuh"
#include "quad_ab.cuh"
#include "df_lad.cuh"
#include "mix_pan.cuh"

void instantiate_phase_c(cublasHandle_t h, double* arena, std::size_t n) {
  generativeqc::cc::f12_geminal_energy_cuda_aot::all_pair_geminal_energy_vjp_Inputs ge_in{};
  (void)generativeqc::cc::f12_geminal_energy_cuda_aot::run_all_pair_geminal_energy_vjp_cuda(3, 5, ge_in, arena, n, h);
  generativeqc::cc::f12_factor_response_cuda_aot::coulomb_gram_factor_response_Inputs gr_in{};
  (void)generativeqc::cc::f12_factor_response_cuda_aot::run_coulomb_gram_factor_response_cuda(6, 8, gr_in, arena, n, h);
  generativeqc::cc::ucc_f12_sources_cuda_aot::ucc_f12_pair_sources_alpha_beta_vjp_Inputs us_in{};
  (void)generativeqc::cc::ucc_f12_sources_cuda_aot::run_ucc_f12_pair_sources_alpha_beta_vjp_cuda(2, 3, 7, 4, 5, us_in, arena, n, h);
  generativeqc::cc::batched_w_proj_cuda_aot::batched_obs_w_projection_vjp_Inputs bw_in{};
  (void)generativeqc::cc::batched_w_proj_cuda_aot::run_batched_obs_w_projection_vjp_cuda(7, 5, 4, bw_in, arena, n, h);
  generativeqc::cc::ucc_f12_quad_cuda_aot::ucc_f12_quad_alpha_beta_vjp_Inputs q_in{};
  (void)generativeqc::cc::ucc_f12_quad_cuda_aot::run_ucc_f12_quad_alpha_beta_vjp_cuda(2, 3, 7, 4, 5, q_in, arena, n, h);
  generativeqc::cc::ucc_df_ladder_cuda_aot::ucc_df_ladder_factor_vjp_Inputs dl_in{};
  (void)generativeqc::cc::ucc_df_ladder_cuda_aot::run_ucc_df_ladder_factor_vjp_cuda(2, 3, 4, 5, 6, dl_in, arena, n, h);
  generativeqc::cc::uhf_mixed_panel_cuda_aot::uhf_mixed_panel_vjp_Inputs mp_in{};
  (void)generativeqc::cc::uhf_mixed_panel_cuda_aot::run_uhf_mixed_panel_vjp_cuda(2, 3, 5, 4, 2, mp_in, arena, n, h);
}
""",
        cuda=True,
    )
