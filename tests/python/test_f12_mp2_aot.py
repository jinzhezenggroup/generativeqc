"""Independent Psi4 1.11 and FD verification of compiler-generated #3200 MP2-F12/3C(FIX) AOT kernels."""

from __future__ import annotations

import ctypes
import shutil
from pathlib import Path

import numpy as np
import pytest
from generative_compiler.common.compiler_cache import (
    resolve_compiler_cache,
    run_cached_compiler,
)
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    input_tensor,
    transpose_program,
)
from generative_compiler.tensor.robust_density_fit import robust_fitted_operator
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    emit_runtime_aot_cpu,
    prepare_runtime_program,
)
from generativeqc_compiler.mp2.f12_molecular_pair import (
    emit_molecular_pair_aot_cpu,
    emit_molecular_pair_aot_cuda,
)
from generativeqc_compiler.mp2.f12_opposite_spin import (
    emit_opposite_spin_pair_aot_cpu,
    emit_opposite_spin_pair_aot_cuda,
)
from generativeqc_compiler.mp2.f12_pairs import (
    emit_restricted_f12_pairs_aot_cpu,
    emit_restricted_f12_pairs_aot_cuda,
)
from generativeqc_compiler.mp2.f12_unrestricted import (
    emit_same_spin_pair_aot_cpu,
    emit_same_spin_pair_aot_cuda,
)

ROOT = Path(__file__).resolve().parents[2]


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
        label="MP2-F12 AOT",
        launcher=launcher,
    )
    if res.returncode or res.timed_out:
        raise RuntimeError(res.stderr or res.stdout or "compile failed")
    if not cuda:
        link = run_cached_compiler(
            [compiler, "-shared", str(obj), "-o", str(lib)],
            300.0,
            label="MP2-F12 AOT link",
            launcher=launcher,
        )
        if link.returncode or link.timed_out:
            raise RuntimeError(link.stderr or link.stdout or "link failed")


def test_restricted_pair_tiles_aot_matches_psi4(tmp_path: Path) -> None:
    (tmp_path / "pairs_aot.hpp").write_text(emit_restricted_f12_pairs_aot_cpu())
    harness = r"""
#include "pairs_aot.hpp"
#include <cstring>
#include <vector>

namespace p = generativeqc::f12::pairs_generated;

extern "C" int eval_diag(
    std::size_t pairs, std::size_t vir,
    const double* b_d, const double* c_d, const double* g, const double* inv_gap,
    const double* occ_sum, const double* v_d, const double* x_d,
    double* pair_e_out, double* total_e_out,
    double* bar_b_d, double* bar_c_d, double* bar_g, double* bar_inv_gap,
    double* bar_occ_sum, double* bar_v_d, double* bar_x_d) {
  try {
    p::f12_pairs_diag_Inputs in{};
    in.b_direct = b_d; in.c_direct = c_d; in.g = g; in.inverse_gap = inv_gap;
    in.occupied_fock_sum = occ_sum; in.v_direct = v_d; in.x_direct = x_d;
    std::vector<double> arena(p::f12_pairs_diag_arena_elements(pairs, vir));
    auto out = p::run_f12_pairs_diag_cpu(pairs, vir, in, arena.data(), arena.size());
    std::memcpy(pair_e_out, out.pair_energies, pairs * sizeof(double));
    *total_e_out = out.energy[0];

    const double seed = 1.0;
    p::f12_pairs_diag_vjp_Inputs vin{};
    vin.bar_energy = &seed;
    vin.c_direct = c_d; vin.g = g; vin.inverse_gap = inv_gap;
    vin.occupied_fock_sum = occ_sum; vin.x_direct = x_d;
    std::vector<double> varena(p::f12_pairs_diag_vjp_arena_elements(pairs, vir));
    auto vout = p::run_f12_pairs_diag_vjp_cpu(pairs, vir, vin, varena.data(), varena.size());
    const std::size_t pv2 = pairs * vir * vir;
    std::memcpy(bar_b_d, vout.bar_b_direct, pairs * sizeof(double));
    std::memcpy(bar_c_d, vout.bar_c_direct, pv2 * sizeof(double));
    std::memcpy(bar_g, vout.bar_g, pv2 * sizeof(double));
    std::memcpy(bar_inv_gap, vout.bar_inverse_gap, pv2 * sizeof(double));
    std::memcpy(bar_occ_sum, vout.bar_occupied_fock_sum, pairs * sizeof(double));
    std::memcpy(bar_v_d, vout.bar_v_direct, pairs * sizeof(double));
    std::memcpy(bar_x_d, vout.bar_x_direct, pairs * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}

extern "C" int eval_offdiag(
    std::size_t pairs, std::size_t vir,
    const double* b_d, const double* b_x, const double* c_d, const double* c_x,
    const double* g, const double* inv_gap, const double* occ_sum,
    const double* v_d, const double* v_x, const double* x_d, const double* x_x,
    double* pair_e_out, double* total_e_out) {
  try {
    p::f12_pairs_offdiag_Inputs in{};
    in.b_direct = b_d; in.b_exchange = b_x; in.c_direct = c_d; in.c_exchange = c_x;
    in.g = g; in.inverse_gap = inv_gap; in.occupied_fock_sum = occ_sum;
    in.v_direct = v_d; in.v_exchange = v_x; in.x_direct = x_d; in.x_exchange = x_x;
    std::vector<double> arena(p::f12_pairs_offdiag_arena_elements(pairs, vir));
    auto out = p::run_f12_pairs_offdiag_cpu(pairs, vir, in, arena.data(), arena.size());
    std::memcpy(pair_e_out, out.pair_energies, pairs * sizeof(double));
    *total_e_out = out.energy[0];
    return 0;
  } catch (...) { return 1; }
}
"""
    src = tmp_path / "harness.cpp"
    lib_path = tmp_path / "harness.so"
    src.write_text(harness)
    _compile(src, lib_path, cuda=False)
    lib = ctypes.CDLL(str(lib_path))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.eval_diag.argtypes = (ctypes.c_size_t, ctypes.c_size_t, *([dp] * 16))
    lib.eval_diag.restype = ctypes.c_int
    lib.eval_offdiag.argtypes = (ctypes.c_size_t, ctypes.c_size_t, *([dp] * 13))
    lib.eval_offdiag.restype = ctypes.c_int

    fixture = ROOT / "tests/reference_data/f12/psi4_restricted_pairs.npz"
    rng = np.random.default_rng(3200)
    with np.load(fixture, allow_pickle=False) as d:
        for mol in ("he", "h2", "h2_df", "water_df"):
            vir = int(d[f"{mol}/virtuals"])
            arrs = {
                k: np.ascontiguousarray(d[f"{mol}/diagonal/in/{k}"], dtype=np.float64)
                for k in (
                    "b_direct",
                    "c_direct",
                    "g",
                    "inverse_gap",
                    "occupied_fock_sum",
                    "v_direct",
                    "x_direct",
                )
            }
            npairs = len(arrs["v_direct"])
            pair_e = np.zeros(npairs)
            tot_diag = ctypes.c_double(0.0)
            bars = {k: np.zeros_like(v) for k, v in arrs.items()}
            rc = lib.eval_diag(
                npairs,
                vir,
                *(
                    arrs[k].ctypes.data_as(dp)
                    for k in (
                        "b_direct",
                        "c_direct",
                        "g",
                        "inverse_gap",
                        "occupied_fock_sum",
                        "v_direct",
                        "x_direct",
                    )
                ),
                pair_e.ctypes.data_as(dp),
                ctypes.byref(tot_diag),
                *(
                    bars[k].ctypes.data_as(dp)
                    for k in (
                        "b_direct",
                        "c_direct",
                        "g",
                        "inverse_gap",
                        "occupied_fock_sum",
                        "v_direct",
                        "x_direct",
                    )
                ),
            )
            assert rc == 0
            np.testing.assert_allclose(
                pair_e, d[f"{mol}/diagonal/psi4_pairs"], atol=1e-11, rtol=1e-11
            )

            total = tot_diag.value
            if f"{mol}/offdiag/psi4_pairs" in d:
                oarrs = {
                    k: np.ascontiguousarray(
                        d[f"{mol}/offdiag/in/{k}"], dtype=np.float64
                    )
                    for k in (
                        "b_direct",
                        "b_exchange",
                        "c_direct",
                        "c_exchange",
                        "g",
                        "inverse_gap",
                        "occupied_fock_sum",
                        "v_direct",
                        "v_exchange",
                        "x_direct",
                        "x_exchange",
                    )
                }
                nop = len(oarrs["v_direct"])
                opair_e = np.zeros(nop)
                tot_off = ctypes.c_double(0.0)
                rc = lib.eval_offdiag(
                    nop,
                    vir,
                    *(
                        oarrs[k].ctypes.data_as(dp)
                        for k in (
                            "b_direct",
                            "b_exchange",
                            "c_direct",
                            "c_exchange",
                            "g",
                            "inverse_gap",
                            "occupied_fock_sum",
                            "v_direct",
                            "v_exchange",
                            "x_direct",
                            "x_exchange",
                        )
                    ),
                    opair_e.ctypes.data_as(dp),
                    ctypes.byref(tot_off),
                )
                assert rc == 0
                np.testing.assert_allclose(
                    opair_e, d[f"{mol}/offdiag/psi4_pairs"], atol=1e-11, rtol=1e-11
                )
                total += tot_off.value
            assert abs(total - float(d[f"{mol}/energy"])) < 1e-12

            # Finite-difference check on diagonal AOT VJP
            dirs = {k: rng.standard_normal(v.shape) for k, v in arrs.items()}
            analytic = sum(float(np.sum(bars[k] * dirs[k])) for k in arrs)
            step = 1e-5
            e_pm = []
            for sign in (-1.0, 1.0):
                pert = {
                    k: np.ascontiguousarray(arrs[k] + sign * step * dirs[k])
                    for k in arrs
                }
                pe_tmp = np.zeros(npairs)
                te_tmp = ctypes.c_double(0.0)
                b_tmp = {k: np.zeros_like(v) for k, v in arrs.items()}
                assert (
                    lib.eval_diag(
                        npairs,
                        vir,
                        *(
                            pert[k].ctypes.data_as(dp)
                            for k in (
                                "b_direct",
                                "c_direct",
                                "g",
                                "inverse_gap",
                                "occupied_fock_sum",
                                "v_direct",
                                "x_direct",
                            )
                        ),
                        pe_tmp.ctypes.data_as(dp),
                        ctypes.byref(te_tmp),
                        *(
                            b_tmp[k].ctypes.data_as(dp)
                            for k in (
                                "b_direct",
                                "c_direct",
                                "g",
                                "inverse_gap",
                                "occupied_fock_sum",
                                "v_direct",
                                "x_direct",
                            )
                        ),
                    )
                    == 0
                )
                e_pm.append(te_tmp.value)
            fd = (e_pm[1] - e_pm[0]) / (2.0 * step)
            assert abs(fd - analytic) < 1e-8 * max(1.0, abs(analytic))


def test_molecular_df_pair_aot_matches_psi4_h2_and_fd(tmp_path: Path) -> None:
    (tmp_path / "mol_pair_aot.hpp").write_text(
        emit_molecular_pair_aot_cpu(prefactored_metric=False)
    )
    harness = r"""
#include "mol_pair_aot.hpp"
#include <cstdio>
#include <cstring>
#include <vector>

namespace mp = generativeqc::f12::mp2_pair_generated;

extern "C" int eval_h2_mol_pair(
    std::size_t occ, std::size_t vir, std::size_t cabs, std::size_t aux,
    const double* exchange, const double* fit_i, const double* fock,
    const double* m_dc, const double* m_f12, const double* m_fg, const double* m_f2,
    const double* raw_g_i, const double* raw_dc_i, const double* raw_f12_i,
    const double* raw_fg_i, const double* raw_f2_i, const double* select_i,
    double* v_out, double* x_out, double* b_out, double* energy_out,
    double* bar_fit_i, double* bar_fock, double* bar_raw_f12_i, double* bar_m_f12) {
  try {
    const std::size_t ri = occ + vir + cabs;
    mp::mp2_f12_diag_Inputs in{};
    in.exchange = exchange; in.fit_i = fit_i; in.fock = fock;
    in.metric_double_commutator = m_dc; in.metric_f12 = m_f12;
    in.metric_f12_over_coulomb = m_fg; in.metric_f12_squared = m_f2;
    in.raw_coulomb_i = raw_g_i; in.raw_double_commutator_i = raw_dc_i;
    in.raw_f12_i = raw_f12_i; in.raw_f12_over_coulomb_i = raw_fg_i;
    in.raw_f12_squared_i = raw_f2_i; in.select_i = select_i;
    std::vector<double> arena(mp::mp2_f12_diag_arena_elements(occ, vir, cabs, aux));
    auto out = mp::run_mp2_f12_diag_cpu(occ, vir, cabs, aux, in, arena.data(), arena.size());
    *v_out = out.v_direct[0];
    *x_out = out.x_direct[0];
    *b_out = out.b_direct[0];
    *energy_out = out.pair_energy[0];

    const double seed = 1.0;
    mp::mp2_f12_diag_vjp_Inputs vin{};
    vin.bar_pair_energy = &seed;
    vin.exchange = exchange; vin.fit_i = fit_i; vin.fock = fock;
    vin.metric_double_commutator = m_dc; vin.metric_f12 = m_f12;
    vin.metric_f12_over_coulomb = m_fg; vin.metric_f12_squared = m_f2;
    vin.raw_coulomb_i = raw_g_i; vin.raw_double_commutator_i = raw_dc_i;
    vin.raw_f12_i = raw_f12_i; vin.raw_f12_over_coulomb_i = raw_fg_i;
    vin.raw_f12_squared_i = raw_f2_i; vin.select_i = select_i;
    std::vector<double> varena(mp::mp2_f12_diag_vjp_arena_elements(occ, vir, cabs, aux));
    auto vout = mp::run_mp2_f12_diag_vjp_cpu(occ, vir, cabs, aux, vin, varena.data(), varena.size());
    std::memcpy(bar_fit_i, vout.bar_fit_i, aux * ri * sizeof(double));
    std::memcpy(bar_fock, vout.bar_fock, ri * ri * sizeof(double));
    std::memcpy(bar_raw_f12_i, vout.bar_raw_f12_i, aux * ri * sizeof(double));
    std::memcpy(bar_m_f12, vout.bar_metric_f12, aux * aux * sizeof(double));
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "eval_h2_mol_pair exception: %s\n", e.what());
    return 1;
  }
}
"""
    src = tmp_path / "mol_harness.cpp"
    lib_path = tmp_path / "mol_harness.so"
    src.write_text(harness)
    _compile(src, lib_path, cuda=False)
    lib = ctypes.CDLL(str(lib_path))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.eval_h2_mol_pair.argtypes = (
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        *([dp] * 21),
    )
    lib.eval_h2_mol_pair.restype = ctypes.c_int

    with np.load(
        ROOT / "tests/reference_data/f12/psi4_h2_molecular_pair.npz", allow_pickle=False
    ) as d:
        occ, obs, ri = (int(x) for x in d["space"])
        vir, cabs = obs - occ, ri - obs
        aux = int(d["fit_i"].shape[0])
        keys = (
            "exchange",
            "fit_i",
            "fock",
            "metric_double_commutator",
            "metric_f12",
            "metric_f12_over_coulomb",
            "metric_f12_squared",
            "raw_coulomb_i",
            "raw_double_commutator_i",
            "raw_f12_i",
            "raw_f12_over_coulomb_i",
            "raw_f12_squared_i",
            "select_i",
        )
        arrs = {k: np.ascontiguousarray(d[k], dtype=np.float64) for k in keys}

        def run_one(
            feed: dict[str, np.ndarray],
        ) -> tuple[
            float, float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray
        ]:
            v, x, b, e = (ctypes.c_double(0.0) for _ in range(4))
            bfit = np.zeros_like(feed["fit_i"])
            bfock = np.zeros_like(feed["fock"])
            braw = np.zeros_like(feed["raw_f12_i"])
            bm = np.zeros_like(feed["metric_f12"])
            rc = lib.eval_h2_mol_pair(
                occ,
                vir,
                cabs,
                aux,
                *(feed[k].ctypes.data_as(dp) for k in keys),
                ctypes.byref(v),
                ctypes.byref(x),
                ctypes.byref(b),
                ctypes.byref(e),
                bfit.ctypes.data_as(dp),
                bfock.ctypes.data_as(dp),
                braw.ctypes.data_as(dp),
                bm.ctypes.data_as(dp),
            )
            assert rc == 0
            return v.value, x.value, b.value, e.value, bfit, bfock, braw, bm

        v, x, b, e, bfit, bfock, braw, bm = run_one(arrs)
        assert abs(v - float(d["v"])) < 1e-12
        assert abs(x - float(d["x"])) < 1e-12
        assert abs(b - float(d["b"])) < 1e-12
        assert abs(e - float(d["pair_energy"])) < 1e-12

        # Simultaneous 4-source two-step finite-difference verification of the compiler-derived VJP!
        rng = np.random.default_rng(32001)
        dirs = {}
        for k in ("fit_i", "fock", "raw_f12_i", "metric_f12"):
            raw_d = rng.standard_normal(arrs[k].shape)
            dirs[k] = raw_d / max(1.0, float(np.linalg.norm(raw_d)))
        analytic = float(
            np.sum(bfit * dirs["fit_i"])
            + np.sum(bfock * dirs["fock"])
            + np.sum(braw * dirs["raw_f12_i"])
            + np.sum(bm * dirs["metric_f12"])
        )
        errs = []
        for step in (2e-4, 1e-4):
            plus_feed = {
                k: np.ascontiguousarray(
                    arrs[k] + (step * dirs[k] if k in dirs else 0.0)
                )
                for k in keys
            }
            minus_feed = {
                k: np.ascontiguousarray(
                    arrs[k] - (step * dirs[k] if k in dirs else 0.0)
                )
                for k in keys
            }
            ep = run_one(plus_feed)[3]
            em = run_one(minus_feed)[3]
            fd = (ep - em) / (2.0 * step)
            err = abs(fd - analytic)
            errs.append(err)
            assert err < 5e-7 * max(1.0, abs(analytic))
        # Confirm O(h^2) central-difference convergence (ratio ~ 4x).
        assert errs[1] < 0.3 * errs[0] + 1e-11


def test_unrestricted_same_and_opposite_spin_aot_matches_psi4_and_fd(
    tmp_path: Path,
) -> None:
    (tmp_path / "same_spin_aot.hpp").write_text(
        emit_same_spin_pair_aot_cpu(with_df=False)
    )
    (tmp_path / "opp_spin_aot.hpp").write_text(
        emit_opposite_spin_pair_aot_cpu(with_df=False)
    )
    harness = r"""
#include "same_spin_aot.hpp"
#include "opp_spin_aot.hpp"
#include <cstdio>
#include <cstring>
#include <vector>

namespace ss = generativeqc::f12::same_spin_generated;
namespace os = generativeqc::f12::opp_spin_generated;

extern "C" int eval_triplet(
    std::size_t occ, std::size_t vir, std::size_t cabs,
    const double* c_co, const double* c_obs, const double* c_oc,
    const double* dc, const double* exch, const double* fock,
    const double* gem, const double* fg, const double* sel_i, const double* sel_j,
    const double* f2_or, const double* f2_ro,
    double* pair_e_out, double* bar_gem_out, double* bar_fock_out) {
  try {
    const std::size_t ri = occ + vir + cabs;
    ss::mp2_f12_same_spin_Inputs in{};
    in.coulomb_co = c_co; in.coulomb_obs = c_obs; in.coulomb_oc = c_oc;
    in.double_commutator = dc; in.exchange = exch; in.fock = fock;
    in.geminal = gem; in.geminal_coulomb = fg; in.select_i = sel_i; in.select_j = sel_j;
    in.squared_occ_ri = f2_or; in.squared_ri_occ = f2_ro;
    std::vector<double> arena(ss::mp2_f12_same_spin_arena_elements(occ, vir, cabs, 1));
    auto out = ss::run_mp2_f12_same_spin_cpu(occ, vir, cabs, 1, in, arena.data(), arena.size());
    *pair_e_out = out.pair_energy[0];

    const double seed = 1.0;
    const double zero = 0.0;
    ss::mp2_f12_same_spin_vjp_Inputs vin{};
    vin.bar_pair_energy = &seed;
    vin.bar_ordinary_pair_energy = &zero;
    vin.coulomb_co = c_co; vin.coulomb_obs = c_obs; vin.coulomb_oc = c_oc;
    vin.exchange = exch; vin.fock = fock;
    vin.geminal = gem; vin.select_i = sel_i; vin.select_j = sel_j;
    vin.squared_occ_ri = f2_or; vin.squared_ri_occ = f2_ro;
    std::vector<double> varena(ss::mp2_f12_same_spin_vjp_arena_elements(occ, vir, cabs, 1));
    auto vout = ss::run_mp2_f12_same_spin_vjp_cpu(occ, vir, cabs, 1, vin, varena.data(), varena.size());
    std::memcpy(bar_gem_out, vout.bar_geminal, ri * ri * sizeof(double));
    std::memcpy(bar_fock_out, vout.bar_fock, ri * ri * sizeof(double));
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "eval_triplet exception: %s\n", e.what());
    return 1;
  }
}

extern "C" int eval_opp_spin(
    std::size_t na, std::size_t nb, std::size_t obs, std::size_t ri,
    const double* coul, const double* sab, const double* dc,
    const double* ka, const double* kb, const double* fa, const double* fb,
    const double* gem, const double* fg, const double* sel_i, const double* sel_j,
    const double* f2,
    double* pair_e_out, double* ord_e_out, double* bar_sab_out, double* bar_gem_out) {
  try {
    os::mp2_f12_opp_spin_Inputs in{};
    in.coulomb = coul; in.cross_overlap = sab; in.double_commutator = dc;
    in.exchange_alpha = ka; in.exchange_beta = kb; in.fock_alpha = fa; in.fock_beta = fb;
    in.geminal = gem; in.geminal_coulomb = fg; in.select_i = sel_i; in.select_j = sel_j;
    in.squared_geminal = f2;
    std::vector<double> arena(os::mp2_f12_opp_spin_arena_elements(na, nb, obs, ri, 1));
    auto out = os::run_mp2_f12_opp_spin_cpu(na, nb, obs, ri, 1, in, arena.data(), arena.size());
    *pair_e_out = out.pair_energy[0];
    *ord_e_out = out.ordinary_pair_energy[0];

    const double seed = 1.0;
    const double zero = 0.0;
    os::mp2_f12_opp_spin_vjp_Inputs vin{};
    vin.bar_pair_energy = &seed;
    vin.bar_ordinary_pair_energy = &zero;
    vin.coulomb = coul; vin.cross_overlap = sab; vin.double_commutator = dc;
    vin.exchange_alpha = ka; vin.exchange_beta = kb; vin.fock_alpha = fa; vin.fock_beta = fb;
    vin.geminal = gem; vin.geminal_coulomb = fg; vin.select_i = sel_i; vin.select_j = sel_j;
    vin.squared_geminal = f2;
    std::vector<double> varena(os::mp2_f12_opp_spin_vjp_arena_elements(na, nb, obs, ri, 1));
    auto vout = os::run_mp2_f12_opp_spin_vjp_cpu(na, nb, obs, ri, 1, vin, varena.data(), varena.size());
    std::memcpy(bar_sab_out, vout.bar_cross_overlap, ri * ri * sizeof(double));
    std::memcpy(bar_gem_out, vout.bar_geminal, ri * ri * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}
"""
    src = tmp_path / "uhf_harness.cpp"
    lib_path = tmp_path / "uhf_harness.so"
    src.write_text(harness)
    _compile(src, lib_path, cuda=False)
    lib = ctypes.CDLL(str(lib_path))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.eval_triplet.argtypes = (
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        *([dp] * 15),
    )
    lib.eval_triplet.restype = ctypes.c_int
    lib.eval_opp_spin.argtypes = (
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        *([dp] * 16),
    )
    lib.eval_opp_spin.restype = ctypes.c_int

    rng = np.random.default_rng(32002)

    # 1. H2 triplet same-spin pair vs Psi4 + FD
    with np.load(
        ROOT / "tests/reference_data/f12/psi4_h2_triplet_projected.npz",
        allow_pickle=False,
    ) as d:
        occ, vir, cabs = (int(x) for x in d["space"])
        tkeys = (
            "coulomb_co",
            "coulomb_obs",
            "coulomb_oc",
            "double_commutator",
            "exchange",
            "fock",
            "geminal",
            "geminal_coulomb",
            "select_i",
            "select_j",
            "squared_occ_ri",
            "squared_ri_occ",
        )
        tarr = {k: np.ascontiguousarray(d[k], dtype=np.float64) for k in tkeys}

        def run_trip(
            feed: dict[str, np.ndarray],
        ) -> tuple[float, np.ndarray, np.ndarray]:
            pe = ctypes.c_double(0.0)
            bg = np.zeros_like(feed["geminal"])
            bf = np.zeros_like(feed["fock"])
            assert (
                lib.eval_triplet(
                    occ,
                    vir,
                    cabs,
                    *(feed[k].ctypes.data_as(dp) for k in tkeys),
                    ctypes.byref(pe),
                    bg.ctypes.data_as(dp),
                    bf.ctypes.data_as(dp),
                )
                == 0
            )
            return pe.value, bg, bf

        pe, bg, bf = run_trip(tarr)
        assert abs(pe - float(d["reference_pair_energy"])) < 1e-12
        dg = rng.standard_normal(tarr["geminal"].shape)
        df = rng.standard_normal(tarr["fock"].shape)
        analytic = float(np.sum(bg * dg) + np.sum(bf * df))
        step = 1e-5
        ep = run_trip(
            {
                **tarr,
                "geminal": np.ascontiguousarray(tarr["geminal"] + step * dg),
                "fock": np.ascontiguousarray(tarr["fock"] + step * df),
            }
        )[0]
        em = run_trip(
            {
                **tarr,
                "geminal": np.ascontiguousarray(tarr["geminal"] - step * dg),
                "fock": np.ascontiguousarray(tarr["fock"] - step * df),
            }
        )[0]
        assert abs((ep - em) / (2.0 * step) - analytic) < 1e-8 * max(1.0, abs(analytic))

    # 2. NH2 UHF opposite-spin alpha-beta pair vs Psi4 + FD (through cross_overlap S_ab!)
    with np.load(
        ROOT / "tests/reference_data/f12/psi4_nh2_uhf_mixed_pair.npz",
        allow_pickle=False,
    ) as d:
        na, nb, obs, ri = (int(x) for x in d["space"])
        okeys = (
            "coulomb",
            "cross_overlap",
            "double_commutator",
            "exchange_alpha",
            "exchange_beta",
            "fock_alpha",
            "fock_beta",
            "geminal",
            "geminal_coulomb",
            "select_i",
            "select_j",
            "squared_geminal",
        )
        oarr = {k: np.ascontiguousarray(d[k], dtype=np.float64) for k in okeys}

        def run_opp(
            feed: dict[str, np.ndarray],
        ) -> tuple[float, float, np.ndarray, np.ndarray]:
            pe, oe = ctypes.c_double(0.0), ctypes.c_double(0.0)
            bs = np.zeros_like(feed["cross_overlap"])
            bg = np.zeros_like(feed["geminal"])
            assert (
                lib.eval_opp_spin(
                    na,
                    nb,
                    obs,
                    ri,
                    *(feed[k].ctypes.data_as(dp) for k in okeys),
                    ctypes.byref(pe),
                    ctypes.byref(oe),
                    bs.ctypes.data_as(dp),
                    bg.ctypes.data_as(dp),
                )
                == 0
            )
            return pe.value, oe.value, bs, bg

        pe, oe, bs, bg = run_opp(oarr)
        assert abs(pe - float(d["expected_pair"])) < 1e-12
        assert abs(oe - float(d["expected_ump2"])) < 1e-12
        ds = rng.standard_normal(oarr["cross_overlap"].shape)
        dg = rng.standard_normal(oarr["geminal"].shape)
        analytic = float(np.sum(bs * ds) + np.sum(bg * dg))
        step = 1e-5
        ep = run_opp(
            {
                **oarr,
                "cross_overlap": np.ascontiguousarray(
                    oarr["cross_overlap"] + step * ds
                ),
                "geminal": np.ascontiguousarray(oarr["geminal"] + step * dg),
            }
        )[0]
        em = run_opp(
            {
                **oarr,
                "cross_overlap": np.ascontiguousarray(
                    oarr["cross_overlap"] - step * ds
                ),
                "geminal": np.ascontiguousarray(oarr["geminal"] - step * dg),
            }
        )[0]
        assert abs((ep - em) / (2.0 * step) - analytic) < 1e-8 * max(1.0, abs(analytic))


def test_mp2_f12_cuda_headers_compile_with_nvcc(tmp_path: Path) -> None:
    (tmp_path / "pairs.cuh").write_text(emit_restricted_f12_pairs_aot_cuda())
    (tmp_path / "mol_pair.cuh").write_text(
        emit_molecular_pair_aot_cuda(prefactored_metric=True)
    )
    (tmp_path / "same_spin.cuh").write_text(
        emit_same_spin_pair_aot_cuda(with_df=True, prefactored_metric=True)
    )
    (tmp_path / "opp_spin.cuh").write_text(
        emit_opposite_spin_pair_aot_cuda(with_df=True, prefactored_metric=True)
    )
    src = tmp_path / "mp2_f12_cuda_smoke.cu"
    src.write_text(
        '#include "pairs.cuh"\n'
        '#include "mol_pair.cuh"\n'
        '#include "same_spin.cuh"\n'
        '#include "opp_spin.cuh"\n'
        "void smoke(cublasHandle_t h, double* arena, std::size_t n) {\n"
        "  generativeqc::f12::pairs_cuda_generated::f12_pairs_diag_vjp_Inputs p_in{};\n"
        "  (void)generativeqc::f12::pairs_cuda_generated::run_f12_pairs_diag_vjp_cuda(4, 10, p_in, arena, n, h);\n"
        "  generativeqc::f12::mp2_pair_cuda_generated::mp2_f12_diag_vjp_Inputs m_in{};\n"
        "  (void)generativeqc::f12::mp2_pair_cuda_generated::run_mp2_f12_diag_vjp_cuda(2, 4, 6, 8, m_in, arena, n, h);\n"
        "  generativeqc::f12::same_spin_cuda_generated::mp2_f12_same_spin_vjp_Inputs s_in{};\n"
        "  (void)generativeqc::f12::same_spin_cuda_generated::run_mp2_f12_same_spin_vjp_cuda(2, 4, 6, 8, s_in, arena, n, h);\n"
        "  generativeqc::f12::opp_spin_cuda_generated::mp2_f12_opp_spin_vjp_Inputs o_in{};\n"
        "  (void)generativeqc::f12::opp_spin_cuda_generated::run_mp2_f12_opp_spin_vjp_cuda(2, 3, 6, 10, 8, o_in, arena, n, h);\n"
        "}\n"
    )
    _compile(src, tmp_path / "smoke.so", cuda=True)


def test_robust_density_fit_aot_matches_psi4_h2_and_water(tmp_path: Path) -> None:
    """Verify compiled dynamic-shape robust_fitted_operator & VJP on Psi4 H2 and H2O."""
    sp_aux = IndexSpace("aux", "auxiliary", 4)
    sp_l = IndexSpace("left", "orbital", 2)
    sp_r = IndexSpace("right", "virtual", 3)
    a0, a1 = Index("a", sp_aux), Index("b", sp_aux)
    li, ri = Index("l", sp_l), Index("r", sp_r)
    fit_l = input_tensor(
        "fit_left", TensorSpec((a0, li), role="input", differentiable=True)
    )
    raw_l = input_tensor(
        "raw_left", TensorSpec((a0, li), role="input", differentiable=True)
    )
    fit_r = input_tensor(
        "fit_right", TensorSpec((a0, ri), role="input", differentiable=True)
    )
    raw_r = input_tensor(
        "raw_right", TensorSpec((a0, ri), role="input", differentiable=True)
    )
    met = input_tensor(
        "metric", TensorSpec((a0, a1), role="input", differentiable=True)
    )
    primal = Program({"op": robust_fitted_operator(fit_l, raw_l, fit_r, raw_r, met)})
    vjp = transpose_program(
        primal,
        ("op",),
        inputs=("fit_left", "raw_left", "fit_right", "raw_right", "metric"),
    )
    shape_spec = RuntimeShapeSpec.from_spaces(
        ("aux", "left", "right"),
        simple_spaces={"aux": "aux", "left": "left", "right": "right"},
    )
    hdr = emit_runtime_aot_cpu(
        (
            RuntimeAotFunction("robust_df", prepare_runtime_program(primal)),
            RuntimeAotFunction("robust_df_vjp", prepare_runtime_program(vjp.program)),
        ),
        shape_spec,
        namespace="robust_df_aot",
    )
    (tmp_path / "robust_df.hpp").write_text(hdr)
    src = tmp_path / "robust_df.cpp"
    src.write_text(
        r"""
#include "robust_df.hpp"
#include <cstring>
#include <vector>

extern "C" int eval_robust_df(
    std::size_t aux, std::size_t left, std::size_t right,
    const double* fit_l, const double* raw_l,
    const double* fit_r, const double* raw_r,
    const double* metric,
    double* out_op) {
  try {
    robust_df_aot::robust_df_Inputs in{};
    in.fit_left = fit_l; in.raw_left = raw_l;
    in.fit_right = fit_r; in.raw_right = raw_r;
    in.metric = metric;
    std::vector<double> arena(robust_df_aot::robust_df_arena_elements(aux, left, right));
    auto out = robust_df_aot::run_robust_df_cpu(aux, left, right, in, arena.data(), arena.size());
    std::memcpy(out_op, out.op, left * right * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}

extern "C" int eval_robust_df_vjp(
    std::size_t aux, std::size_t left, std::size_t right,
    const double* fit_l, const double* raw_l,
    const double* fit_r, const double* raw_r,
    const double* metric, const double* bar_op,
    double* b_fit_l, double* b_raw_l, double* b_fit_r, double* b_raw_r, double* b_metric) {
  try {
    robust_df_aot::robust_df_vjp_Inputs in{};
    in.fit_left = fit_l; in.raw_left = raw_l;
    in.fit_right = fit_r; in.raw_right = raw_r;
    in.metric = metric; in.bar_op = bar_op;
    std::vector<double> arena(robust_df_aot::robust_df_vjp_arena_elements(aux, left, right));
    auto out = robust_df_aot::run_robust_df_vjp_cpu(aux, left, right, in, arena.data(), arena.size());
    std::memcpy(b_fit_l, out.bar_fit_left, aux * left * sizeof(double));
    std::memcpy(b_raw_l, out.bar_raw_left, aux * left * sizeof(double));
    std::memcpy(b_fit_r, out.bar_fit_right, aux * right * sizeof(double));
    std::memcpy(b_raw_r, out.bar_raw_right, aux * right * sizeof(double));
    std::memcpy(b_metric, out.bar_metric, aux * aux * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}
"""
    )
    lib_path = tmp_path / "librobust_df.so"
    _compile(src, lib_path, cuda=False)
    lib = ctypes.CDLL(str(lib_path))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.eval_robust_df.argtypes = [ctypes.c_size_t] * 3 + [dp] * 6
    lib.eval_robust_df_vjp.argtypes = [ctypes.c_size_t] * 3 + [dp] * 11

    def run_rob(
        fl: np.ndarray, rl: np.ndarray, fr: np.ndarray, rr: np.ndarray, m: np.ndarray
    ) -> np.ndarray:
        fl, rl, fr, rr, m = (
            np.ascontiguousarray(x, dtype=np.float64) for x in (fl, rl, fr, rr, m)
        )
        out = np.zeros((fl.shape[1], fr.shape[1]), dtype=np.float64)
        rc = lib.eval_robust_df(
            fl.shape[0],
            fl.shape[1],
            fr.shape[1],
            fl.ctypes.data_as(dp),
            rl.ctypes.data_as(dp),
            fr.ctypes.data_as(dp),
            rr.ctypes.data_as(dp),
            m.ctypes.data_as(dp),
            out.ctypes.data_as(dp),
        )
        assert rc == 0
        return out

    # Evaluate ONE compiled dynamic-shape AOT binary on BOTH H2 (92x62) and Water (198x158)!
    for fname in ("psi4_h2_robust_df.npz", "psi4_water_robust_df.npz"):
        d = np.load(
            ROOT / "tests" / "reference_data" / "f12" / fname, allow_pickle=True
        )
        occ, obs, ri, orb = map(int, d["space"])
        fit = d["fit"]
        fit_orb = np.ascontiguousarray(fit[:, orb : orb + 1])
        f_pq = run_rob(fit, d["f12/raw"], fit, d["f12/raw"], d["f12/metric"])
        f2_00 = float(
            run_rob(
                fit_orb,
                d["f12_squared/raw"],
                fit_orb,
                d["f12_squared/raw"],
                d["f12_squared/metric"],
            )[0, 0]
        )
        fg_00 = float(
            run_rob(
                fit_orb,
                d["f12_over_coulomb/raw"],
                fit_orb,
                d["f12_over_coulomb/raw"],
                d["f12_over_coulomb/metric"],
            )[0, 0]
        )
        g_pq = fit.T @ d["coulomb/raw"]

        f_obs, f_oc = f_pq[:obs, :obs], f_pq[:occ, obs:ri]
        g_obs, g_oc = g_pq[:obs, :obs], g_pq[:occ, obs:ri]
        v_val = fg_00 - float(np.sum(f_obs * g_obs)) - 2.0 * float(np.sum(f_oc * g_oc))
        x_val = f2_00 - float(np.sum(f_obs * f_obs)) - 2.0 * float(np.sum(f_oc * f_oc))
        assert abs(v_val - float(d["v"])) < 1e-13
        assert abs(x_val - float(d["x"])) < 1e-13
        assert np.max(np.abs(g_pq[occ:obs, occ:obs] - d["g"])) < 1e-14

    # Verify compiled robust_fitted_operator VJP via two-step O(h^2) FD on distinct shape (7, 3, 5).
    rng = np.random.default_rng(32009)
    aux, left, right = 7, 3, 5
    fl = rng.standard_normal((aux, left))
    rl = rng.standard_normal((aux, left))
    fr = rng.standard_normal((aux, right))
    rr = rng.standard_normal((aux, right))
    met = rng.standard_normal((aux, aux))
    bar_op = rng.standard_normal((left, right))
    bfl, brl, bfr, brr, bmet = (np.zeros_like(a) for a in (fl, rl, fr, rr, met))
    rc = lib.eval_robust_df_vjp(
        aux,
        left,
        right,
        fl.ctypes.data_as(dp),
        rl.ctypes.data_as(dp),
        fr.ctypes.data_as(dp),
        rr.ctypes.data_as(dp),
        met.ctypes.data_as(dp),
        bar_op.ctypes.data_as(dp),
        bfl.ctypes.data_as(dp),
        brl.ctypes.data_as(dp),
        bfr.ctypes.data_as(dp),
        brr.ctypes.data_as(dp),
        bmet.ctypes.data_as(dp),
    )
    assert rc == 0
    dirs = [rng.standard_normal(a.shape) for a in (fl, rl, fr, rr, met)]
    dnorm = np.sqrt(sum(float(np.sum(x * x)) for x in dirs))
    dirs = [x / dnorm for x in dirs]
    analytic = sum(
        float(np.sum(g * dx))
        for g, dx in zip((bfl, brl, bfr, brr, bmet), dirs, strict=True)
    )
    errs = []
    for h in (2e-4, 1e-4):
        ep = float(
            np.sum(
                bar_op
                * run_rob(
                    *(
                        a + h * dx
                        for a, dx in zip((fl, rl, fr, rr, met), dirs, strict=True)
                    )
                )
            )
        )
        em = float(
            np.sum(
                bar_op
                * run_rob(
                    *(
                        a - h * dx
                        for a, dx in zip((fl, rl, fr, rr, met), dirs, strict=True)
                    )
                )
            )
        )
        errs.append(abs((ep - em) / (2.0 * h) - analytic))
    assert errs[1] < 1e-10
    assert errs[0] / max(errs[1], 1e-15) > 3.5


@pytest.mark.parametrize("same_spin", [True, False], ids=["same-spin", "opposite-spin"])
def test_uhf_ordinary_df_pair_aot_vjp(tmp_path: Path, same_spin: bool) -> None:
    rng = np.random.default_rng(211)
    oa, ob = (3, 3) if same_spin else (2, 3)
    obs, ri, aux = 7, 11, 9
    i, j = 0, ob - 1
    fit = 0.2 * rng.standard_normal((aux, ri))
    raw = 0.2 * rng.standard_normal((aux, ri))
    fock_a = np.diag(np.linspace(-1.8, -0.9, oa).tolist() + [0.3] * (ri - oa))
    fock_b = (
        fock_a
        if same_spin
        else np.diag(np.linspace(-2.0, -0.7, ob).tolist() + [0.5] * (ri - ob))
    )
    feeds = {
        "bar_ordinary_pair_energy": np.array([1.0]),
        "select_i": np.eye(oa if same_spin else ri)[i],
        "select_j": np.eye(ob if same_spin else ri)[j],
    }
    factors = 0.2 * rng.standard_normal((aux, ri))
    metric = np.eye(aux) + 0.1 * rng.standard_normal((aux, aux))
    common_extra = {
        "bar_pair_energy": np.array([0.0]),
        "metric_double_commutator": metric,
    }
    if same_spin:
        spin = "same"
        emitter = emit_same_spin_pair_aot_cpu
        args = (oa, obs - oa, ri - obs, aux)
        ordinary = {"fit_i": fit, "fock": fock_a, "raw_coulomb_j": raw}
        extra = {
            "exchange": fock_a,
            "fit_j": factors,
            "metric_f12": metric,
            "metric_f12_over_coulomb": metric,
            "metric_f12_squared": metric,
            **{
                f"raw_{operator}_{occ}": factors
                for operator in (
                    "double_commutator",
                    "f12",
                    "f12_over_coulomb",
                    "f12_squared",
                )
                for occ in ("i", "j")
            },
        }
    else:
        spin = "opp"
        emitter = emit_opposite_spin_pair_aot_cpu
        args = (oa, ob, obs, ri, aux)
        ordinary = {
            "fit_i_alpha": fit,
            "fock_alpha": fock_a,
            "fock_beta": fock_b,
            "raw_coulomb_j_beta": raw,
        }
        extra = {
            "cross_overlap": np.eye(ri),
            "exchange_alpha": fock_a,
            "exchange_beta": fock_b,
            "fit_j_beta": factors,
            "metric_geminal": metric,
            "metric_geminal_coulomb": metric,
            "metric_squared_geminal": metric,
            **{
                f"raw_{operator}_{occ}": factors
                for operator in (
                    "double_commutator",
                    "geminal",
                    "geminal_coulomb",
                    "squared_geminal",
                )
                for occ in ("i_alpha", "j_beta")
            },
        }

    all_feeds = {**feeds, **ordinary, **common_extra, **extra}
    arguments = ", ".join(map(str, args))
    code = ['#include "pair.hpp"', "#include <algorithm>", "#include <vector>"]
    code.append(f"using namespace generativeqc::f12::{spin}_spin_generated;")
    for symbol, qualifier, inputs in (
        ("full", "", all_feeds),
        ("ordinary", "_ordinary", {**feeds, **ordinary}),
    ):
        function = f"mp2_f12_{spin}_spin{qualifier}_vjp"
        code.extend(
            [
                f'extern "C" void {symbol}(const double* const* feed, double* const* bars) {{',
                f"  {function}_Inputs inputs{{}};",
                *(
                    f"  inputs.{key} = feed[{index}];"
                    for index, key in enumerate(all_feeds)
                    if key in inputs
                ),
                f"  std::vector<double> arena({function}_arena_elements({arguments}));",
                (
                    f"  const auto out = run_{function}_cpu("
                    f"{arguments}, inputs, arena.data(), arena.size());"
                ),
                *(
                    f"  std::copy_n(out.bar_{key}, {array.size}, bars[{index}]);"
                    for index, (key, array) in enumerate(ordinary.items())
                ),
                "}",
            ]
        )

    (tmp_path / "pair.hpp").write_text(emitter(with_df=True))
    source = tmp_path / "ordinary.cpp"
    library = tmp_path / "ordinary.so"
    source.write_text("\n".join(code) + "\n")
    _compile(source, library)
    lib = ctypes.CDLL(str(library))
    pointer = ctypes.POINTER(ctypes.c_double)
    in_ptrs = (pointer * len(all_feeds))(
        *(a.ctypes.data_as(pointer) for a in all_feeds.values())
    )

    def evaluate(symbol: str) -> list[np.ndarray]:
        bars = [np.zeros_like(a) for a in ordinary.values()]
        out_ptrs = (pointer * len(bars))(*(bar.ctypes.data_as(pointer) for bar in bars))
        evaluate_vjp = getattr(lib, symbol)
        evaluate_vjp.argtypes = (ctypes.POINTER(pointer), ctypes.POINTER(pointer))
        evaluate_vjp.restype = None
        evaluate_vjp(in_ptrs, out_ptrs)
        return bars

    bars = evaluate("ordinary")
    for bar, reference in zip(bars, evaluate("full"), strict=True):
        np.testing.assert_allclose(bar, reference, rtol=1e-12, atol=2e-13)

    directions = [0.2 * rng.standard_normal(a.shape) for a in ordinary.values()]

    def independent_energy(step: float) -> float:
        shifted = [
            a + step * d for a, d in zip(ordinary.values(), directions, strict=True)
        ]
        if same_spin:
            d_fit, d_fock_a, d_raw = shifted
            d_fock_b = d_fock_a
        else:
            d_fit, d_fock_a, d_fock_b, d_raw = shifted
        g = d_fit[:, oa:obs].T @ d_raw[:, ob:obs]
        gap = (
            np.diag(d_fock_a)[oa:obs, None]
            + np.diag(d_fock_b)[None, ob:obs]
            - d_fock_a[i, i]
            - d_fock_b[j, j]
        )
        if same_spin:
            return float(-0.5 * np.sum((g - g.T) ** 2 / gap))
        return float(-np.sum(g**2 / gap))

    h = 2e-5
    directional_fd = (independent_energy(h) - independent_energy(-h)) / (2 * h)
    directional_vjp = sum(
        np.vdot(bar, d) for bar, d in zip(bars, directions, strict=True)
    )
    np.testing.assert_allclose(directional_vjp, directional_fd, rtol=3e-8, atol=3e-10)


def test_same_spin_ordinary_force_and_opposite_spin_bounds_aot_cpu(
    tmp_path: Path,
) -> None:
    """Verify full same-spin force parity (ordinary + F12) and opposite-spin dim guards."""
    from generative_compiler.tensor.interpreter import execute
    from generativeqc_compiler.mp2.f12_unrestricted_force import polarized_pair_forces

    (tmp_path / "same_spin_aot.hpp").write_text(
        emit_same_spin_pair_aot_cpu(with_df=False)
    )
    (tmp_path / "opp_spin_aot.hpp").write_text(
        emit_opposite_spin_pair_aot_cpu(with_df=False)
    )
    src = tmp_path / "ordinary_and_bounds.cpp"
    lib_path = tmp_path / "ordinary_and_bounds.so"
    src.write_text(
        r"""
#include "same_spin_aot.hpp"
#include "opp_spin_aot.hpp"
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ss = generativeqc::f12::same_spin_generated;
namespace os = generativeqc::f12::opp_spin_generated;

extern "C" int eval_same_spin_full(
    std::size_t occ, std::size_t vir, std::size_t cabs,
    const double* c_co, const double* c_obs, const double* c_oc,
    const double* dc, const double* exch, const double* fock,
    const double* gem, const double* fg, const double* sel_i, const double* sel_j,
    const double* f2_or, const double* f2_ro,
    double seed_f12, double seed_ord,
    double* total_e_out, double* ord_e_out,
    double* bar_c_co, double* bar_c_obs, double* bar_c_oc,
    double* bar_dc, double* bar_exch, double* bar_fock,
    double* bar_gem, double* bar_fg, double* bar_f2_or, double* bar_f2_ro) {
  try {
    const std::size_t obs = occ + vir, ri = obs + cabs;
    ss::mp2_f12_same_spin_Inputs in{};
    in.coulomb_co = c_co; in.coulomb_obs = c_obs; in.coulomb_oc = c_oc;
    in.double_commutator = dc; in.exchange = exch; in.fock = fock;
    in.geminal = gem; in.geminal_coulomb = fg; in.select_i = sel_i; in.select_j = sel_j;
    in.squared_occ_ri = f2_or; in.squared_ri_occ = f2_ro;
    std::vector<double> arena(ss::mp2_f12_same_spin_arena_elements(occ, vir, cabs, 1));
    auto out = ss::run_mp2_f12_same_spin_cpu(occ, vir, cabs, 1, in, arena.data(), arena.size());
    *total_e_out = out.pair_energy[0] + out.ordinary_pair_energy[0];
    *ord_e_out = out.ordinary_pair_energy[0];

    ss::mp2_f12_same_spin_vjp_Inputs vin{};
    vin.bar_pair_energy = &seed_f12;
    vin.bar_ordinary_pair_energy = &seed_ord;
    vin.coulomb_co = c_co; vin.coulomb_obs = c_obs; vin.coulomb_oc = c_oc;
    vin.exchange = exch; vin.fock = fock;
    vin.geminal = gem; vin.select_i = sel_i; vin.select_j = sel_j;
    vin.squared_occ_ri = f2_or; vin.squared_ri_occ = f2_ro;
    std::vector<double> varena(ss::mp2_f12_same_spin_vjp_arena_elements(occ, vir, cabs, 1));
    auto vout = ss::run_mp2_f12_same_spin_vjp_cpu(occ, vir, cabs, 1, vin, varena.data(), varena.size());
    std::memcpy(bar_c_co, vout.bar_coulomb_co, cabs * occ * sizeof(double));
    std::memcpy(bar_c_obs, vout.bar_coulomb_obs, obs * obs * sizeof(double));
    std::memcpy(bar_c_oc, vout.bar_coulomb_oc, occ * cabs * sizeof(double));
    std::memcpy(bar_dc, vout.bar_double_commutator, occ * occ * sizeof(double));
    std::memcpy(bar_exch, vout.bar_exchange, ri * ri * sizeof(double));
    std::memcpy(bar_fock, vout.bar_fock, ri * ri * sizeof(double));
    std::memcpy(bar_gem, vout.bar_geminal, ri * ri * sizeof(double));
    std::memcpy(bar_fg, vout.bar_geminal_coulomb, occ * occ * sizeof(double));
    std::memcpy(bar_f2_or, vout.bar_squared_occ_ri, occ * ri * sizeof(double));
    std::memcpy(bar_f2_ro, vout.bar_squared_ri_occ, ri * occ * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}

extern "C" int check_opp_invalid(std::size_t na, std::size_t nb, std::size_t obs, std::size_t ri) {
  try {
    (void)os::mp2_f12_opp_spin_arena_elements(na, nb, obs, ri, 1);
    return 0;
  } catch (const std::invalid_argument&) {
    return 2;
  } catch (...) {
    return 1;
  }
}
"""
    )
    _compile(src, lib_path, cuda=False)
    lib = ctypes.CDLL(str(lib_path))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.eval_same_spin_full.argtypes = (
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        *([dp] * 12),
        ctypes.c_double,
        ctypes.c_double,
        *([dp] * 12),
    )
    lib.eval_same_spin_full.restype = ctypes.c_int
    lib.check_opp_invalid.argtypes = [ctypes.c_size_t] * 4
    lib.check_opp_invalid.restype = ctypes.c_int

    # Opposite-spin dimension guard rejects obs > ri, obs == ri, na >= obs, na == 0
    assert lib.check_opp_invalid(1, 2, 5, 4) == 2
    assert lib.check_opp_invalid(1, 2, 4, 4) == 2
    assert lib.check_opp_invalid(0, 2, 4, 6) == 2
    assert lib.check_opp_invalid(4, 2, 4, 6) == 2

    # Same-spin full force parity with a genuinely nonzero antisymmetric Coulomb block!
    rng = np.random.default_rng(32099)
    occ, vir, cabs = 2, 3, 2
    obs, ri = occ + vir, occ + vir + cabs
    tkeys = (
        "coulomb_co",
        "coulomb_obs",
        "coulomb_oc",
        "double_commutator",
        "exchange",
        "fock",
        "geminal",
        "geminal_coulomb",
        "select_i",
        "select_j",
        "squared_occ_ri",
        "squared_ri_occ",
    )
    diff_keys = (
        "coulomb_co",
        "coulomb_obs",
        "coulomb_oc",
        "double_commutator",
        "exchange",
        "fock",
        "geminal",
        "geminal_coulomb",
        "squared_occ_ri",
        "squared_ri_occ",
    )
    fock = np.diag(np.array([-1.4, -0.9, 0.4, 0.8, 1.3, 2.0, 2.5]))
    fock = fock + 0.03 * rng.standard_normal((ri, ri))
    fock = 0.5 * (fock + fock.T)
    sel_i = np.zeros(occ)
    sel_i[0] = 1.0
    sel_j = np.zeros(occ)
    sel_j[1] = 1.0
    base = {
        "coulomb_co": rng.standard_normal((cabs, occ)),
        # Intentionally asymmetric OBS block so antisym_g = g - g^T != 0!
        "coulomb_obs": rng.standard_normal((obs, obs)),
        "coulomb_oc": rng.standard_normal((occ, cabs)),
        "double_commutator": rng.standard_normal((occ, occ)),
        "exchange": rng.standard_normal((ri, ri)),
        "fock": fock,
        "geminal": rng.standard_normal((ri, ri)),
        "geminal_coulomb": rng.standard_normal((occ, occ)),
        "select_i": sel_i,
        "select_j": sel_j,
        "squared_occ_ri": rng.standard_normal((occ, ri)),
        "squared_ri_occ": rng.standard_normal((ri, occ)),
    }

    def run_same(
        feed: dict[str, np.ndarray], *, seed_f12: float = 1.0, seed_ord: float = 1.0
    ) -> tuple[float, float, dict[str, np.ndarray]]:
        tot = ctypes.c_double(0.0)
        ord_e = ctypes.c_double(0.0)
        bars = {k: np.zeros_like(feed[k]) for k in diff_keys}
        assert (
            lib.eval_same_spin_full(
                occ,
                vir,
                cabs,
                *(np.ascontiguousarray(feed[k]).ctypes.data_as(dp) for k in tkeys),
                seed_f12,
                seed_ord,
                ctypes.byref(tot),
                ctypes.byref(ord_e),
                *(bars[k].ctypes.data_as(dp) for k in diff_keys),
            )
            == 0
        )
        return tot.value, ord_e.value, bars

    _tot0, ord0, bars_full = run_same(base, seed_f12=1.0, seed_ord=1.0)
    _, _, bars_f12_only = run_same(base, seed_f12=1.0, seed_ord=0.0)
    assert abs(ord0) > 1e-2
    assert not np.allclose(bars_full["coulomb_obs"], bars_f12_only["coulomb_obs"])

    # Contract bars_full through polarized_pair_forces with synthetic nuclear tangents!
    atoms = 1
    tangents = {k: rng.standard_normal((atoms, 3, *base[k].shape)) for k in diff_keys}
    ref_grad = rng.standard_normal((atoms, 3))
    force_prog = polarized_pair_forces(occ, vir, cabs, atoms)
    force_inputs = {
        "reference_gradient": ref_grad,
        "singles_fock_bar": np.zeros_like(base["fock"]),
        **{"bar_" + k: bars_full[k] for k in diff_keys},
        **{"tangent_" + k: tangents[k] for k in diff_keys},
    }
    analytic_force = execute(force_prog, force_inputs).outputs["force"]
    for axis in range(3):
        h = 1e-5
        fp = {
            k: (base[k] + h * tangents[k][0, axis] if k in diff_keys else base[k])
            for k in tkeys
        }
        fm = {
            k: (base[k] - h * tangents[k][0, axis] if k in diff_keys else base[k])
            for k in tkeys
        }
        ep = run_same(fp)[0]
        em = run_same(fm)[0]
        fd_force = -(ref_grad[0, axis] + (ep - em) / (2.0 * h))
        assert np.isclose(analytic_force[0, axis], fd_force, rtol=1e-9, atol=1e-9)
