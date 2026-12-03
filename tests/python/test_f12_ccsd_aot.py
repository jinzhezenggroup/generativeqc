"""Compiled CPU/FD and nvcc CUDA tests for compiler-generated #3201 CCSD-F12b AOT kernels."""

from __future__ import annotations

import ctypes
import shutil
from pathlib import Path

import numpy as np
import pytest
from generativeqc_compiler.cc.f12_residual import (
    emit_ccsd_f12_pair_aot_cpu,
    emit_ccsd_f12_pair_aot_cuda,
    emit_ccsd_f12_v_tile_aot_cpu,
    emit_ccsd_f12_v_tile_aot_cuda,
    f12b_geminal_back_coupling,
    fixed_pair_cc_residual,
    fixed_pair_geminal_energy,
    standard_v_tile,
)
from generativeqc_compiler.common.compiler_cache import (
    resolve_compiler_cache,
    run_cached_compiler,
)
from generativeqc_compiler.tensor import execute


def _compile(source: Path, lib: Path, *, cuda: bool = False) -> None:
    compiler = shutil.which("nvcc" if cuda else "c++")
    if compiler is None and cuda:
        candidate = Path("/usr/local/cuda-12.4/bin/nvcc")
        if candidate.is_file():
            compiler = str(candidate)
    if compiler is None:
        pytest.skip("required compiler unavailable")
    launcher = resolve_compiler_cache()
    obj = source.with_suffix(".o")
    flags = ["-arch=sm_89", "-Xcompiler=-fPIC"] if cuda else ["-fPIC"]
    res = run_cached_compiler(
        [compiler, "-std=c++17", "-O2", *flags, "-c", str(source), "-o", str(obj)],
        600.0,
        label="CCSD-F12b AOT",
        launcher=launcher,
    )
    if res.returncode or res.timed_out:
        raise RuntimeError(res.stderr or res.stdout or "compile failed")
    if not cuda:
        link = run_cached_compiler(
            [compiler, "-shared", str(obj), "-o", str(lib)],
            300.0,
            label="CCSD-F12b AOT link",
            launcher=launcher,
        )
        if link.returncode or link.timed_out:
            raise RuntimeError(link.stderr or link.stdout or "link failed")


def test_ccsd_f12_aot_cpu_dynamic_shapes_oracle_and_fd(tmp_path: Path) -> None:
    (tmp_path / "cc_v_tile.hpp").write_text(emit_ccsd_f12_v_tile_aot_cpu())
    (tmp_path / "cc_pair.hpp").write_text(emit_ccsd_f12_pair_aot_cpu())
    harness = r"""
#include "cc_v_tile.hpp"
#include "cc_pair.hpp"
#include <cstring>
#include <vector>

namespace vt = generativeqc::f12::cc_v_tile_generated;
namespace cp = generativeqc::f12::cc_pair_generated;

extern "C" int run_v_tile(
    std::size_t obs, std::size_t aux, std::size_t left, std::size_t right,
    const double* fit_left, const double* gc, const double* f_obs, const double* raw_r,
    const double* bar_v,
    double* v_out, double* bar_fit_l, double* bar_gc, double* bar_f_obs, double* bar_raw_r) {
  try {
    vt::cc_f12_v_tile_Inputs in{};
    in.fit_left = fit_left; in.geminal_coulomb = gc;
    in.geminal_obs = f_obs; in.raw_coulomb_right = raw_r;
    std::vector<double> arena(vt::cc_f12_v_tile_arena_elements(obs, aux, left, right));
    auto out = vt::run_cc_f12_v_tile_cpu(obs, aux, left, right, in, arena.data(), arena.size());
    std::memcpy(v_out, out.v, left * right * sizeof(double));

    vt::cc_f12_v_tile_vjp_Inputs vin{};
    vin.bar_v = bar_v; vin.fit_left = fit_left;
    vin.geminal_obs = f_obs; vin.raw_coulomb_right = raw_r;
    std::vector<double> varena(vt::cc_f12_v_tile_vjp_arena_elements(obs, aux, left, right));
    auto vout = vt::run_cc_f12_v_tile_vjp_cpu(obs, aux, left, right, vin, varena.data(), varena.size());
    std::memcpy(bar_fit_l, vout.bar_fit_left, aux * left * obs * sizeof(double));
    std::memcpy(bar_gc, vout.bar_geminal_coulomb, left * right * sizeof(double));
    std::memcpy(bar_f_obs, vout.bar_geminal_obs, obs * obs * sizeof(double));
    std::memcpy(bar_raw_r, vout.bar_raw_coulomb_right, aux * right * obs * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}

extern "C" int run_back_coupling(
    std::size_t occ, std::size_t vir,
    const double* t1, const double* t2, const double* v_ov, const double* v_vo, const double* v_vv,
    const double* bar_bc,
    double* bc_out, double* bar_t1, double* bar_t2, double* bar_v_vv) {
  try {
    cp::f12b_back_coupling_Inputs in{};
    in.t1 = t1; in.t2 = t2; in.v_ov = v_ov; in.v_vo = v_vo; in.v_vv = v_vv;
    std::vector<double> arena(cp::f12b_back_coupling_arena_elements(occ, vir));
    auto out = cp::run_f12b_back_coupling_cpu(occ, vir, in, arena.data(), arena.size());
    std::memcpy(bc_out, out.back_coupling, occ * occ * sizeof(double));

    cp::f12b_back_coupling_vjp_Inputs vin{};
    vin.bar_back_coupling = bar_bc;
    vin.t1 = t1; vin.t2 = t2; vin.v_ov = v_ov; vin.v_vo = v_vo; vin.v_vv = v_vv;
    std::vector<double> varena(cp::f12b_back_coupling_vjp_arena_elements(occ, vir));
    auto vout = cp::run_f12b_back_coupling_vjp_cpu(occ, vir, vin, varena.data(), varena.size());
    std::memcpy(bar_t1, vout.bar_t1, occ * vir * sizeof(double));
    std::memcpy(bar_t2, vout.bar_t2, occ * occ * vir * vir * sizeof(double));
    std::memcpy(bar_v_vv, vout.bar_v_vv, vir * vir * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}

extern "C" int run_pair_res_and_energy(
    std::size_t occ, std::size_t vir,
    const double* c, const double* t1, const double* v_ov, const double* v_vo, const double* v_vv,
    const double* sel_m, const double* sel_n,
    const double* v_occ, const double* x_row, const double* b_row, const double* f_occ,
    const double* t2, const double* bc,
    double* doubles_mn_out, double* singles_m_out, double* singles_n_out,
    double* f12a_e_out, double* f12b_e_out, double* bar_t2_out) {
  try {
    cp::f12_pair_res_offdiag_Inputs rin{};
    rin.fock_coupling_vv = c; rin.select_m = sel_m; rin.select_n = sel_n;
    rin.t1 = t1; rin.v_ov = v_ov; rin.v_vo = v_vo; rin.v_vv = v_vv;
    std::vector<double> rarena(cp::f12_pair_res_offdiag_arena_elements(occ, vir));
    auto rout = cp::run_f12_pair_res_offdiag_cpu(occ, vir, rin, rarena.data(), rarena.size());
    std::memcpy(doubles_mn_out, rout.doubles_mn, vir * vir * sizeof(double));
    std::memcpy(singles_m_out, rout.singles_m, vir * sizeof(double));
    std::memcpy(singles_n_out, rout.singles_n, vir * sizeof(double));

    cp::f12_pair_energy_Inputs ein{};
    ein.b_row = b_row; ein.back_coupling = bc; ein.fock_coupling_vv = c;
    ein.fock_occupied = f_occ; ein.select_m = sel_m; ein.select_n = sel_n;
    ein.t2 = t2; ein.v_occupied = v_occ; ein.x_row = x_row;
    std::vector<double> earena(cp::f12_pair_energy_arena_elements(occ, vir));
    auto eout = cp::run_f12_pair_energy_cpu(occ, vir, ein, earena.data(), earena.size());
    *f12a_e_out = eout.f12a_geminal_energy[0];
    *f12b_e_out = eout.f12b_extra_energy[0];

    const double one = 1.0;
    cp::f12_pair_energy_vjp_Inputs vin{};
    vin.bar_f12a_geminal_energy = &one; vin.bar_f12b_extra_energy = &one;
    vin.fock_coupling_vv = c; vin.fock_occupied = f_occ;
    vin.select_m = sel_m; vin.select_n = sel_n;
    vin.t2 = t2; vin.x_row = x_row;
    std::vector<double> varena(cp::f12_pair_energy_vjp_arena_elements(occ, vir));
    auto vout = cp::run_f12_pair_energy_vjp_cpu(occ, vir, vin, varena.data(), varena.size());
    std::memcpy(bar_t2_out, vout.bar_t2, occ * occ * vir * vir * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}
"""
    src = tmp_path / "cc_harness.cpp"
    lib_path = tmp_path / "cc_harness.so"
    src.write_text(harness)
    _compile(src, lib_path, cuda=False)
    lib = ctypes.CDLL(str(lib_path))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.run_v_tile.argtypes = (*([ctypes.c_size_t] * 4), *([dp] * 10))
    lib.run_v_tile.restype = ctypes.c_int
    lib.run_back_coupling.argtypes = (*([ctypes.c_size_t] * 2), *([dp] * 10))
    lib.run_back_coupling.restype = ctypes.c_int
    lib.run_pair_res_and_energy.argtypes = (*([ctypes.c_size_t] * 2), *([dp] * 19))
    lib.run_pair_res_and_energy.restype = ctypes.c_int

    rng = np.random.default_rng(3201)

    # 1. Standard V tile at dynamic shape (obs=7, aux=9, left=4, right=5) != representative
    obs, aux, left, right = 7, 9, 4, 5
    fit_l = rng.standard_normal((aux, left, obs))
    gc = rng.standard_normal((left, right))
    f_obs = rng.standard_normal((obs, obs))
    raw_r = rng.standard_normal((aux, right, obs))
    bar_v = rng.standard_normal((left, right))
    v_out = np.zeros((left, right))
    bfit = np.zeros_like(fit_l)
    bgc = np.zeros_like(gc)
    bfobs = np.zeros_like(f_obs)
    braw = np.zeros_like(raw_r)
    assert (
        lib.run_v_tile(
            obs,
            aux,
            left,
            right,
            fit_l.ctypes.data_as(dp),
            gc.ctypes.data_as(dp),
            f_obs.ctypes.data_as(dp),
            raw_r.ctypes.data_as(dp),
            bar_v.ctypes.data_as(dp),
            v_out.ctypes.data_as(dp),
            bfit.ctypes.data_as(dp),
            bgc.ctypes.data_as(dp),
            bfobs.ctypes.data_as(dp),
            braw.ctypes.data_as(dp),
        )
        == 0
    )
    ref_v = execute(
        standard_v_tile(obs, aux, left, right),
        {
            "fit_left": fit_l,
            "geminal_coulomb": gc,
            "geminal_obs": f_obs,
            "raw_coulomb_right": raw_r,
        },
    ).outputs["v"]
    np.testing.assert_allclose(v_out, ref_v, rtol=1e-12, atol=1e-12)

    # Finite-difference check on V tile VJP
    dfit, dgc, dfobs, draw = (
        rng.standard_normal(a.shape) / float(np.linalg.norm(a))
        for a in (fit_l, gc, f_obs, raw_r)
    )
    analytic = float(
        np.sum(bfit * dfit)
        + np.sum(bgc * dgc)
        + np.sum(bfobs * dfobs)
        + np.sum(braw * draw)
    )
    step = 1e-5
    vals = []
    for sign in (-1.0, 1.0):
        vo = np.zeros((left, right))
        fl = np.ascontiguousarray(fit_l + sign * step * dfit)
        g_ = np.ascontiguousarray(gc + sign * step * dgc)
        fo = np.ascontiguousarray(f_obs + sign * step * dfobs)
        rr = np.ascontiguousarray(raw_r + sign * step * draw)
        assert (
            lib.run_v_tile(
                obs,
                aux,
                left,
                right,
                fl.ctypes.data_as(dp),
                g_.ctypes.data_as(dp),
                fo.ctypes.data_as(dp),
                rr.ctypes.data_as(dp),
                bar_v.ctypes.data_as(dp),
                vo.ctypes.data_as(dp),
                np.zeros_like(fit_l).ctypes.data_as(dp),
                np.zeros_like(gc).ctypes.data_as(dp),
                np.zeros_like(f_obs).ctypes.data_as(dp),
                np.zeros_like(raw_r).ctypes.data_as(dp),
            )
            == 0
        )
        vals.append(float(np.sum(bar_v * vo)))
    assert abs((vals[1] - vals[0]) / (2.0 * step) - analytic) < 1e-8 * max(
        1.0, abs(analytic)
    )

    # 2. Back-coupling, fixed-pair residual, and geminal energy at dynamic shape (occ=4, vir=6)
    occ, vir = 4, 6
    t1 = rng.standard_normal((occ, vir))
    t2 = rng.standard_normal((occ, occ, vir, vir))
    v_ov = rng.standard_normal((occ, vir))
    v_vo = rng.standard_normal((vir, occ))
    v_vv = rng.standard_normal((vir, vir))
    bar_bc = rng.standard_normal((occ, occ))
    bc_out = np.zeros((occ, occ))
    bt1 = np.zeros_like(t1)
    bt2 = np.zeros_like(t2)
    bvv = np.zeros_like(v_vv)
    assert (
        lib.run_back_coupling(
            occ,
            vir,
            t1.ctypes.data_as(dp),
            t2.ctypes.data_as(dp),
            v_ov.ctypes.data_as(dp),
            v_vo.ctypes.data_as(dp),
            v_vv.ctypes.data_as(dp),
            bar_bc.ctypes.data_as(dp),
            bc_out.ctypes.data_as(dp),
            bt1.ctypes.data_as(dp),
            bt2.ctypes.data_as(dp),
            bvv.ctypes.data_as(dp),
        )
        == 0
    )
    ref_bc = execute(
        f12b_geminal_back_coupling(occ, vir),
        {"t1": t1, "t2": t2, "v_ov": v_ov, "v_vo": v_vo, "v_vv": v_vv},
    ).outputs["back_coupling"]
    np.testing.assert_allclose(bc_out, ref_bc, rtol=1e-12, atol=1e-12)

    dt1, dt2, dvv = (
        rng.standard_normal(a.shape) / float(np.linalg.norm(a)) for a in (t1, t2, v_vv)
    )
    analytic_bc = float(np.sum(bt1 * dt1) + np.sum(bt2 * dt2) + np.sum(bvv * dvv))
    bc_pm = []
    for sign in (-1.0, 1.0):
        bo = np.zeros((occ, occ))
        t1p = np.ascontiguousarray(t1 + sign * step * dt1)
        t2p = np.ascontiguousarray(t2 + sign * step * dt2)
        vvp = np.ascontiguousarray(v_vv + sign * step * dvv)
        assert (
            lib.run_back_coupling(
                occ,
                vir,
                t1p.ctypes.data_as(dp),
                t2p.ctypes.data_as(dp),
                v_ov.ctypes.data_as(dp),
                v_vo.ctypes.data_as(dp),
                vvp.ctypes.data_as(dp),
                bar_bc.ctypes.data_as(dp),
                bo.ctypes.data_as(dp),
                np.zeros_like(t1).ctypes.data_as(dp),
                np.zeros_like(t2).ctypes.data_as(dp),
                np.zeros_like(v_vv).ctypes.data_as(dp),
            )
            == 0
        )
        bc_pm.append(float(np.sum(bar_bc * bo)))
    assert abs((bc_pm[1] - bc_pm[0]) / (2.0 * step) - analytic_bc) < 1e-8 * max(
        1.0, abs(analytic_bc)
    )

    # 3. Pair residual & F12a/F12b geminal energy vs TensorIR oracle
    c = rng.standard_normal((vir, vir))
    sel_m = np.eye(occ)[1]
    sel_n = np.eye(occ)[3]
    v_occ = rng.standard_normal((occ, occ))
    x_row = rng.standard_normal((occ, occ))
    b_row = rng.standard_normal((occ, occ))
    f_occ = rng.standard_normal((occ, occ))
    f_occ = 0.5 * (f_occ + f_occ.T)
    d_mn = np.zeros((vir, vir))
    s_m = np.zeros((vir,))
    s_n = np.zeros((vir,))
    e_a = ctypes.c_double(0.0)
    e_b = ctypes.c_double(0.0)
    bt2_e = np.zeros_like(t2)
    assert (
        lib.run_pair_res_and_energy(
            occ,
            vir,
            c.ctypes.data_as(dp),
            t1.ctypes.data_as(dp),
            v_ov.ctypes.data_as(dp),
            v_vo.ctypes.data_as(dp),
            v_vv.ctypes.data_as(dp),
            sel_m.ctypes.data_as(dp),
            sel_n.ctypes.data_as(dp),
            v_occ.ctypes.data_as(dp),
            x_row.ctypes.data_as(dp),
            b_row.ctypes.data_as(dp),
            f_occ.ctypes.data_as(dp),
            t2.ctypes.data_as(dp),
            bc_out.ctypes.data_as(dp),
            d_mn.ctypes.data_as(dp),
            s_m.ctypes.data_as(dp),
            s_n.ctypes.data_as(dp),
            ctypes.byref(e_a),
            ctypes.byref(e_b),
            bt2_e.ctypes.data_as(dp),
        )
        == 0
    )
    ref_res = execute(
        fixed_pair_cc_residual(occ, vir, diagonal=False),
        {
            "fock_coupling_vv": c,
            "select_m": sel_m,
            "select_n": sel_n,
            "t1": t1,
            "v_ov": v_ov,
            "v_vo": v_vo,
            "v_vv": v_vv,
        },
    ).outputs
    np.testing.assert_allclose(d_mn, ref_res["doubles_mn"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(s_m, ref_res["singles_m"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(s_n, ref_res["singles_n"], rtol=1e-12, atol=1e-12)

    ref_en = execute(
        fixed_pair_geminal_energy(occ, vir),
        {
            "b_row": b_row,
            "back_coupling": bc_out,
            "fock_coupling_vv": c,
            "fock_occupied": f_occ,
            "select_m": sel_m,
            "select_n": sel_n,
            "t2": t2,
            "v_occupied": v_occ,
            "x_row": x_row,
        },
    ).outputs
    assert abs(e_a.value - float(ref_en["f12a_geminal_energy"])) < 1e-12
    assert abs(e_b.value - float(ref_en["f12b_extra_energy"])) < 1e-12


def test_ccsd_f12_aot_cuda_compiles_with_nvcc(tmp_path: Path) -> None:
    (tmp_path / "cc_v_tile.cuh").write_text(emit_ccsd_f12_v_tile_aot_cuda())
    (tmp_path / "cc_pair.cuh").write_text(emit_ccsd_f12_pair_aot_cuda())
    src = tmp_path / "cc_f12_cuda_smoke.cu"
    src.write_text(
        '#include "cc_v_tile.cuh"\n'
        '#include "cc_pair.cuh"\n'
        "void smoke(cublasHandle_t h, double* arena, std::size_t n) {\n"
        "  generativeqc::f12::cc_v_tile_cuda_generated::cc_f12_v_tile_vjp_Inputs vi{};\n"
        "  (void)generativeqc::f12::cc_v_tile_cuda_generated::run_cc_f12_v_tile_vjp_cuda(8, 12, 4, 4, vi, arena, n, h);\n"
        "  generativeqc::f12::cc_pair_cuda_generated::f12b_back_coupling_vjp_Inputs bi{};\n"
        "  (void)generativeqc::f12::cc_pair_cuda_generated::run_f12b_back_coupling_vjp_cuda(4, 10, bi, arena, n, h);\n"
        "  generativeqc::f12::cc_pair_cuda_generated::f12_pair_res_offdiag_vjp_Inputs ri{};\n"
        "  (void)generativeqc::f12::cc_pair_cuda_generated::run_f12_pair_res_offdiag_vjp_cuda(4, 10, ri, arena, n, h);\n"
        "  generativeqc::f12::cc_pair_cuda_generated::f12_pair_energy_vjp_Inputs ei{};\n"
        "  (void)generativeqc::f12::cc_pair_cuda_generated::run_f12_pair_energy_vjp_cuda(4, 10, ei, arena, n, h);\n"
        "}\n"
    )
    _compile(src, tmp_path / "smoke.so", cuda=True)
