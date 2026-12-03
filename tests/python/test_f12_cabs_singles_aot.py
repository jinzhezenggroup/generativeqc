"""Independent Psi4 1.11 and FD verification of compiler-generated #3199 HF+CABS AOT kernels."""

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
from generativeqc_compiler.mp2.f12_cabs_singles import (
    emit_cabs_singles_aot_cpu,
    emit_cabs_singles_aot_cuda,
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
        300.0,
        label="CABS singles AOT",
        launcher=launcher,
    )
    if res.returncode or res.timed_out:
        raise RuntimeError(res.stderr or res.stdout or "compile failed")
    if not cuda:
        link = run_cached_compiler(
            [compiler, "-shared", str(obj), "-o", str(lib)],
            300.0,
            label="CABS singles AOT link",
            launcher=launcher,
        )
        if link.returncode or link.timed_out:
            raise RuntimeError(link.stderr or link.stdout or "link failed")


def test_cabs_singles_aot_cpu_matches_psi4_and_fd(tmp_path: Path) -> None:
    header = emit_cabs_singles_aot_cpu(spin_weight=2, restricted=True)
    (tmp_path / "cabs_aot.hpp").write_text(header)
    harness = r"""
#include "cabs_aot.hpp"
#include <cstring>
#include <vector>

namespace cabs = generativeqc::f12::cabs_generated;

extern "C" int cabs_solve_and_vjp(
    std::size_t occ, std::size_t ext,
    const double* fock, const double* u_occ, const double* u_ext,
    const double* eps_occ, const double* eps_ext,
    double* energy_out, double* amplitudes_out, double* max_residual_out,
    double* bar_fock_sym_out) {
  try {
    const std::size_t ri = occ + ext;
    cabs::cabs_singles_solve_Inputs sin{eps_ext, eps_occ, fock, u_ext, u_occ};
    std::vector<double> s_arena(cabs::cabs_singles_solve_arena_elements(occ, ext, 1));
    auto sout = cabs::run_cabs_singles_solve_cpu(occ, ext, 1, sin, s_arena.data(), s_arena.size());
    *energy_out = sout.energy[0];
    std::memcpy(amplitudes_out, sout.amplitudes, occ * ext * sizeof(double));

    cabs::cabs_singles_eval_Inputs ein{amplitudes_out, fock};
    std::vector<double> e_arena(cabs::cabs_singles_eval_arena_elements(occ, ext, 1));
    auto eout = cabs::run_cabs_singles_eval_cpu(occ, ext, 1, ein, e_arena.data(), e_arena.size());
    double max_res = 0.0;
    for (std::size_t k = 0; k < occ * ext; ++k) {
      max_res = std::max(max_res, std::abs(eout.residual[k]));
    }
    *max_residual_out = max_res;

    const double seed = 1.0;
    cabs::cabs_singles_fock_vjp_Inputs vin{};
    vin.amplitudes = amplitudes_out;
    vin.bar_energy = &seed;
    std::vector<double> v_arena(cabs::cabs_singles_fock_vjp_arena_elements(occ, ext, 1));
    auto vout = cabs::run_cabs_singles_fock_vjp_cpu(occ, ext, 1, vin, v_arena.data(), v_arena.size());
    std::memcpy(bar_fock_sym_out, vout.bar_fock_sym, ri * ri * sizeof(double));
    return 0;
  } catch (...) {
    return 1;
  }
}

extern "C" int extended_fock_and_vjp(
    std::size_t occ, std::size_t ext, std::size_t aux,
    const double* hcore, const double* fit, const double* raw,
    const double* bar_fock,
    double* fock_out, double* bar_hcore_out, double* bar_fit_out, double* bar_raw_out) {
  try {
    const std::size_t ri = occ + ext;
    cabs::extended_df_fock_Inputs fin{fit, hcore, raw};
    std::vector<double> f_arena(cabs::extended_df_fock_arena_elements(occ, ext, aux));
    auto fout = cabs::run_extended_df_fock_cpu(occ, ext, aux, fin, f_arena.data(), f_arena.size());
    std::memcpy(fock_out, fout.fock, ri * ri * sizeof(double));

    cabs::extended_df_fock_vjp_Inputs vin{};
    vin.bar_fock = bar_fock;
    vin.fit = fit;
    vin.raw_coulomb_all = raw;
    std::vector<double> v_arena(cabs::extended_df_fock_vjp_arena_elements(occ, ext, aux));
    auto vout = cabs::run_extended_df_fock_vjp_cpu(occ, ext, aux, vin, v_arena.data(), v_arena.size());
    std::memcpy(bar_hcore_out, vout.bar_hcore, ri * ri * sizeof(double));
    std::memcpy(bar_fit_out, vout.bar_fit, aux * occ * ri * sizeof(double));
    std::memcpy(bar_raw_out, vout.bar_raw_coulomb_all, aux * ri * ri * sizeof(double));
    return 0;
  } catch (...) {
    return 1;
  }
}
"""
    src = tmp_path / "harness.cpp"
    lib_path = tmp_path / "harness.so"
    src.write_text(harness)
    _compile(src, lib_path, cuda=False)

    lib = ctypes.CDLL(str(lib_path))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.cabs_solve_and_vjp.argtypes = (
        ctypes.c_size_t,
        ctypes.c_size_t,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
    )
    lib.cabs_solve_and_vjp.restype = ctypes.c_int
    lib.extended_fock_and_vjp.argtypes = (
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
    )
    lib.extended_fock_and_vjp.restype = ctypes.c_int

    def solve_case(
        fock: np.ndarray, nocc: int
    ) -> tuple[float, np.ndarray, float, np.ndarray]:
        f = np.ascontiguousarray(fock, dtype=np.float64)
        ext = len(f) - nocc
        eps_o, u_o = np.linalg.eigh(f[:nocc, :nocc])
        eps_e, u_e = np.linalg.eigh(f[nocc:, nocc:])
        eps_o = np.ascontiguousarray(eps_o)
        u_o = np.ascontiguousarray(u_o)
        eps_e = np.ascontiguousarray(eps_e)
        u_e = np.ascontiguousarray(u_e)
        energy = ctypes.c_double(0.0)
        max_res = ctypes.c_double(0.0)
        amps = np.zeros((nocc, ext), dtype=np.float64)
        bar_f = np.zeros_like(f)
        rc = lib.cabs_solve_and_vjp(
            nocc,
            ext,
            f.ctypes.data_as(dp),
            u_o.ctypes.data_as(dp),
            u_e.ctypes.data_as(dp),
            eps_o.ctypes.data_as(dp),
            eps_e.ctypes.data_as(dp),
            ctypes.byref(energy),
            amps.ctypes.data_as(dp),
            ctypes.byref(max_res),
            bar_f.ctypes.data_as(dp),
        )
        assert rc == 0
        return energy.value, amps, max_res.value, bar_f

    # 1. Verify ALL four Psi4 1.11 CABS singles reference molecules (He, H2, DF-H2, DF-H2O)!
    fixture = ROOT / "tests/reference_data/f12/psi4_cabs_singles.npz"
    rng = np.random.default_rng(3199)
    with np.load(fixture, allow_pickle=False) as data:
        for name in ("he", "h2", "h2_df", "water_df"):
            fock = np.asarray(data[name + "_fock"], dtype=np.float64)
            nocc = int(data[name + "_occupied"])
            ref_e = float(data[name + "_energy"])

            e_val, _amps, max_res, bar_f = solve_case(fock, nocc)
            assert abs(e_val - ref_e) < 1e-12, f"{name}: {e_val} vs Psi4 {ref_e}"
            fock_scale = max(1.0, float(np.max(np.abs(fock))))
            assert max_res < 1e-13 * fock_scale, f"{name}: residual {max_res}"

            # Two-step finite-difference verification of compiler-derived stationary dE/dF!
            direction = rng.standard_normal(fock.shape)
            direction = 0.5 * (direction + direction.T)
            direction /= max(1.0, float(np.linalg.norm(direction)))
            analytic_slope = float(np.sum(bar_f * direction))
            for step in (2e-4, 1e-4):
                e_plus, *_ = solve_case(fock + step * direction, nocc)
                e_minus, *_ = solve_case(fock - step * direction, nocc)
                fd_slope = (e_plus - e_minus) / (2.0 * step)
                assert abs(fd_slope - analytic_slope) < 5e-8 * max(
                    1.0, abs(analytic_slope)
                )

    # 2. Verify AOT extended_df_fock primal + VJP against finite differences at dynamic shape!
    occ, ext, aux = 3, 5, 6
    ri = occ + ext
    hcore = rng.standard_normal((ri, ri))
    hcore = 0.5 * (hcore + hcore.T)
    fit = rng.standard_normal((aux, occ, ri))
    raw = rng.standard_normal((aux, ri, ri))
    raw = 0.5 * (raw + raw.transpose(0, 2, 1))
    seed = rng.standard_normal((ri, ri))
    seed = 0.5 * (seed + seed.T)

    def eval_fock(
        h_in: np.ndarray, f_in: np.ndarray, r_in: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        h_c = np.ascontiguousarray(h_in)
        f_c = np.ascontiguousarray(f_in)
        r_c = np.ascontiguousarray(r_in)
        fock_o = np.zeros((ri, ri))
        bh = np.zeros_like(h_c)
        bf = np.zeros_like(f_c)
        br = np.zeros_like(r_c)
        rc = lib.extended_fock_and_vjp(
            occ,
            ext,
            aux,
            h_c.ctypes.data_as(dp),
            f_c.ctypes.data_as(dp),
            r_c.ctypes.data_as(dp),
            seed.ctypes.data_as(dp),
            fock_o.ctypes.data_as(dp),
            bh.ctypes.data_as(dp),
            bf.ctypes.data_as(dp),
            br.ctypes.data_as(dp),
        )
        assert rc == 0
        return fock_o, bh, bf, br

    fock_out, bar_h, bar_fit, bar_raw = eval_fock(hcore, fit, raw)
    # Direct NumPy oracle check
    tr = np.einsum("aii->a", fit[:, :, :occ])
    expected_fock = (
        hcore
        + 2.0 * np.einsum("apq,a->pq", raw, tr)
        - np.einsum("aip,aiq->pq", fit, raw[:, :occ, :])
    )
    np.testing.assert_allclose(fock_out, expected_fock, rtol=1e-12, atol=1e-12)

    dh = rng.standard_normal(hcore.shape)
    df = rng.standard_normal(fit.shape)
    dr = rng.standard_normal(raw.shape)
    analytic = float(np.sum(bar_h * dh) + np.sum(bar_fit * df) + np.sum(bar_raw * dr))
    step = 1e-5
    fp, *_ = eval_fock(hcore + step * dh, fit + step * df, raw + step * dr)
    fm, *_ = eval_fock(hcore - step * dh, fit - step * df, raw - step * dr)
    fd = float(np.sum(seed * (fp - fm))) / (2.0 * step)
    assert abs(fd - analytic) < 1e-8 * max(1.0, abs(analytic))


def test_cabs_singles_aot_cuda_compiles_with_nvcc(tmp_path: Path) -> None:
    header = emit_cabs_singles_aot_cuda(spin_weight=2, restricted=True)
    assert "cublasDgemm" in header
    (tmp_path / "cabs_aot.cuh").write_text(header)
    src = tmp_path / "smoke.cu"
    src.write_text(
        '#include "cabs_aot.cuh"\n'
        "void smoke(cublasHandle_t h, double* arena, std::size_t n) {\n"
        "  using namespace generativeqc::f12::cabs_cuda_generated;\n"
        "  cabs_singles_solve_Inputs sin{};\n"
        "  (void)run_cabs_singles_solve_cuda(2, 5, 8, sin, arena, n, h);\n"
        "  cabs_singles_fock_vjp_Inputs vin{};\n"
        "  (void)run_cabs_singles_fock_vjp_cuda(2, 5, 8, vin, arena, n, h);\n"
        "  extended_df_fock_vjp_Inputs fvin{};\n"
        "  (void)run_extended_df_fock_vjp_cuda(2, 5, 8, fvin, arena, n, h);\n"
        "}\n"
    )
    _compile(src, tmp_path / "smoke.so", cuda=True)
