"""Compiled CPU/FD and nvcc CUDA tests for #3205 ordinary DF-RMP2/UMP2 ΔCV AOT kernels."""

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
from generativeqc_compiler.mp2.ordinary_df_factors import (
    emit_ordinary_df_factors_aot_cpu,
    emit_ordinary_df_factors_aot_cuda,
)
from generativeqc_compiler.mp2.unrestricted_df_response import (
    emit_df_ump2_opp_spin_aot_cpu,
    emit_df_ump2_opp_spin_aot_cuda,
    emit_df_ump2_same_spin_aot_cpu,
    emit_df_ump2_same_spin_aot_cuda,
)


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


def test_ordinary_df_factors_and_ump2_cv_response_aot_cpu(tmp_path: Path) -> None:
    """Verify ordinary DF factors (frozen=0 and frozen>0) & DF-UMP2 same/opp-spin response."""
    (tmp_path / "ord_df.hpp").write_text(emit_ordinary_df_factors_aot_cpu())
    (tmp_path / "ump2_same.hpp").write_text(emit_df_ump2_same_spin_aot_cpu())
    (tmp_path / "ump2_opp.hpp").write_text(emit_df_ump2_opp_spin_aot_cpu())
    lib = _compile(
        tmp_path,
        "df_ump2_cv_driver",
        r"""
#include "ord_df.hpp"
#include "ump2_same.hpp"
#include "ump2_opp.hpp"
#include <cstring>
#include <vector>

namespace od = generativeqc::mp2::ordinary_df_aot;
namespace us = generativeqc::mp2::df_ump2_same_aot;
namespace uo = generativeqc::mp2::df_ump2_opp_aot;

extern "C" int eval_ord_df(
    std::size_t ao, std::size_t frz, std::size_t occ, std::size_t aux,
    const double* coeff, const double* ao_coul, const double* W, const double* fbar,
    double* B_out, double* met_bar_out, double* bcoeff_out, double* baoc_out) {
  try {
    const std::size_t aocc = occ - frz, vir = ao - occ;
    od::ordinary_df_factors_Inputs in{};
    in.coefficients = coeff; in.ao_coulomb = ao_coul; in.whitener = W; in.factor_bar = fbar;
    std::vector<double> arena(od::ordinary_df_factors_arena_elements(ao, frz, occ, aux));
    auto out = od::run_ordinary_df_factors_cpu(ao, frz, occ, aux, in, arena.data(), arena.size());
    std::memcpy(B_out, out.B, aux * aocc * vir * sizeof(double));
    std::memcpy(met_bar_out, out.metric_bar, aux * aux * sizeof(double));

    od::ordinary_df_factors_vjp_Inputs vin{};
    vin.coefficients = coeff; vin.ao_coulomb = ao_coul; vin.whitener = W; vin.bar_B = fbar;
    std::vector<double> varena(od::ordinary_df_factors_vjp_arena_elements(ao, frz, occ, aux));
    auto vout = od::run_ordinary_df_factors_vjp_cpu(ao, frz, occ, aux, vin, varena.data(), varena.size());
    std::memcpy(bcoeff_out, vout.bar_coefficients, ao * ao * sizeof(double));
    std::memcpy(baoc_out, vout.bar_ao_coulomb, aux * ao * ao * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}

extern "C" int eval_ump2_same(
    std::size_t aux, std::size_t nocc, std::size_t nvir,
    const double* B, const double* eo, const double* ev,
    double* e_out, double* pe_out, double* bB_out, double* bFo_out, double* bFv_out) {
  try {
    const double neg_one = -1.0;
    us::df_ump2_same_spin_weights_Inputs in{};
    in.B_alpha = B; in.eo_alpha = eo; in.ev_alpha = ev; in.bar_force = &neg_one;
    std::vector<double> arena(us::df_ump2_same_spin_weights_arena_elements(aux, nocc, nvir));
    auto out = us::run_df_ump2_same_spin_weights_cpu(aux, nocc, nvir, in, arena.data(), arena.size());
    *e_out = *out.energy;
    std::memcpy(bB_out, out.bar_B_alpha, aux * nocc * nvir * sizeof(double));
    std::memcpy(bFo_out, out.bar_Fo_alpha, nocc * nocc * sizeof(double));
    std::memcpy(bFv_out, out.bar_Fv_alpha, nvir * nvir * sizeof(double));

    us::df_ump2_same_spin_partition_Inputs pin{};
    pin.B_alpha = B; pin.eo_alpha = eo; pin.ev_alpha = ev;
    std::vector<double> parena(us::df_ump2_same_spin_partition_arena_elements(aux, nocc, nvir));
    auto pout = us::run_df_ump2_same_spin_partition_cpu(aux, nocc, nvir, pin, parena.data(), parena.size());
    std::memcpy(pe_out, pout.pair_energies, nocc * nocc * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}

extern "C" int eval_ump2_opp(
    std::size_t aux, std::size_t na, std::size_t va, std::size_t nb, std::size_t vb,
    const double* Ba, const double* eoa, const double* eva,
    const double* Bb, const double* eob, const double* evb,
    double* e_out, double* pe_out,
    double* bBa_out, double* bFoa_out, double* bFva_out,
    double* bBb_out, double* bFob_out, double* bFvb_out) {
  try {
    const double neg_one = -1.0;
    uo::df_ump2_opp_spin_weights_Inputs in{};
    in.B_alpha = Ba; in.eo_alpha = eoa; in.ev_alpha = eva;
    in.B_beta = Bb; in.eo_beta = eob; in.ev_beta = evb;
    in.bar_force = &neg_one;
    std::vector<double> arena(uo::df_ump2_opp_spin_weights_arena_elements(aux, na, va, nb, vb));
    auto out = uo::run_df_ump2_opp_spin_weights_cpu(aux, na, va, nb, vb, in, arena.data(), arena.size());
    *e_out = *out.energy;
    std::memcpy(bBa_out, out.bar_B_alpha, aux * na * va * sizeof(double));
    std::memcpy(bFoa_out, out.bar_Fo_alpha, na * na * sizeof(double));
    std::memcpy(bFva_out, out.bar_Fv_alpha, va * va * sizeof(double));
    std::memcpy(bBb_out, out.bar_B_beta, aux * nb * vb * sizeof(double));
    std::memcpy(bFob_out, out.bar_Fo_beta, nb * nb * sizeof(double));
    std::memcpy(bFvb_out, out.bar_Fv_beta, vb * vb * sizeof(double));

    uo::df_ump2_opp_spin_partition_Inputs pin{};
    pin.B_alpha = Ba; pin.eo_alpha = eoa; pin.ev_alpha = eva;
    pin.B_beta = Bb; pin.eo_beta = eob; pin.ev_beta = evb;
    std::vector<double> parena(uo::df_ump2_opp_spin_partition_arena_elements(aux, na, va, nb, vb));
    auto pout = uo::run_df_ump2_opp_spin_partition_cpu(aux, na, va, nb, vb, pin, parena.data(), parena.size());
    std::memcpy(pe_out, pout.pair_energies, na * nb * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}
""",
    )
    assert isinstance(lib, ctypes.CDLL)
    dp = ctypes.POINTER(ctypes.c_double)
    lib.eval_ord_df.argtypes = [ctypes.c_size_t] * 4 + [dp] * 8
    lib.eval_ump2_same.argtypes = [ctypes.c_size_t] * 3 + [dp] * 8
    lib.eval_ump2_opp.argtypes = [ctypes.c_size_t] * 5 + [dp] * 14

    rng = np.random.default_rng(32050)
    # 1. Ordinary DF factors at BOTH frozen=0 (CV-active) and frozen=2 (valence)
    ao, occ, aux = 12, 5, 9
    C = rng.standard_normal((ao, ao))
    ao_coul = rng.standard_normal((aux, ao, ao))
    ao_coul = 0.5 * (ao_coul + np.swapaxes(ao_coul, 1, 2))
    m_tmp = rng.standard_normal((aux, aux))
    M = m_tmp @ m_tmp.T + 2.0 * np.eye(aux)
    me, mv = np.linalg.eigh(M)
    W = np.ascontiguousarray(mv @ np.diag(me**-0.5) @ mv.T)

    for frz in (0, 2):
        aocc, vir = occ - frz, ao - occ
        fbar = rng.standard_normal((aux, aocc, vir))

        def run_od(
            c_mat: np.ndarray,
            a_ten: np.ndarray,
            *,
            frz_i: int = frz,
            aocc_i: int = aocc,
            vir_i: int = vir,
            fbar_i: np.ndarray = fbar,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            B_o = np.zeros((aux, aocc_i, vir_i))
            mb = np.zeros((aux, aux))
            bc = np.zeros((ao, ao))
            ba = np.zeros((aux, ao, ao))
            assert (
                lib.eval_ord_df(
                    ao,
                    frz_i,
                    occ,
                    aux,
                    _dptr(c_mat),
                    _dptr(a_ten),
                    _dptr(W),
                    _dptr(fbar_i),
                    _dptr(B_o),
                    _dptr(mb),
                    _dptr(bc),
                    _dptr(ba),
                )
                == 0
            )
            return B_o, mb, bc, ba

        B0, _mb, bc0, ba0 = run_od(C, ao_coul)
        B_ref = np.einsum("AB,Buv,ui,va->Aia", W, ao_coul, C[:, frz:occ], C[:, occ:ao])
        assert np.allclose(B0, B_ref, rtol=1e-12, atol=1e-12)
        dC = rng.standard_normal(C.shape)
        dA = rng.standard_normal(ao_coul.shape)
        dn = np.sqrt(float(np.sum(dC * dC) + np.sum(dA * dA)))
        dC, dA = dC / dn, dA / dn
        an_od = float(np.sum(bc0 * dC) + np.sum(ba0 * dA))
        errs = []
        for h in (2e-2, 1e-2):
            Bp = run_od(C + h * dC, ao_coul + h * dA)[0]
            Bm = run_od(C - h * dC, ao_coul - h * dA)[0]
            errs.append(abs(float(np.sum(fbar * (Bp - Bm))) / (2.0 * h) - an_od))
        assert errs[1] < 1e-7 * max(1.0, abs(an_od))
        assert errs[0] / max(errs[1], 1e-15) > 3.9

    # 2. Same-spin DF-UMP2 energy, pair partition sum, and moving-frame response FD
    aux_u, na, va, nb, vb = 9, 4, 6, 3, 7
    Ba = rng.standard_normal((aux_u, na, va))
    Bb = rng.standard_normal((aux_u, nb, vb))
    eoa = -2.0 - rng.random(na)
    eva = 0.5 + rng.random(va)
    eob = -1.8 - rng.random(nb)
    evb = 0.6 + rng.random(vb)

    def run_same(
        b_arr: np.ndarray, eo_arr: np.ndarray, ev_arr: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        e = ctypes.c_double(0.0)
        pe = np.zeros((na, na))
        bB = np.zeros_like(b_arr)
        bFo = np.zeros((na, na))
        bFv = np.zeros((va, va))
        assert (
            lib.eval_ump2_same(
                aux_u,
                na,
                va,
                _dptr(b_arr),
                _dptr(eo_arr),
                _dptr(ev_arr),
                ctypes.byref(e),
                _dptr(pe),
                _dptr(bB),
                _dptr(bFo),
                _dptr(bFv),
            )
            == 0
        )
        return float(e.value), pe, bB, bFo, bFv

    e_s, pe_s, bB_s, bFo_s, bFv_s = run_same(Ba, eoa, eva)
    assert np.isclose(np.sum(pe_s), e_s, rtol=1e-13, atol=1e-13)
    dB = rng.standard_normal(Ba.shape)
    deo = rng.standard_normal(na)
    dev = rng.standard_normal(va)
    dn_s = np.sqrt(float(np.sum(dB * dB) + np.sum(deo * deo) + np.sum(dev * dev)))
    dB, deo, dev = dB / dn_s, deo / dn_s, dev / dn_s
    an_s = float(
        np.sum(bB_s * dB) + np.sum(np.diag(bFo_s) * deo) + np.sum(np.diag(bFv_s) * dev)
    )
    errs_s = []
    for h in (2e-4, 1e-4):
        ep = run_same(Ba + h * dB, eoa + h * deo, eva + h * dev)[0]
        em = run_same(Ba - h * dB, eoa - h * deo, eva - h * dev)[0]
        errs_s.append(abs((ep - em) / (2.0 * h) - an_s))
    assert errs_s[1] < 1e-9 * max(1.0, abs(an_s))
    assert errs_s[0] / max(errs_s[1], 1e-15) > 3.5

    # 3. Opposite-spin DF-UMP2 energy, pair partition sum, and 6-source FD
    def run_opp(
        ba_i: np.ndarray,
        eoa_i: np.ndarray,
        eva_i: np.ndarray,
        bb_i: np.ndarray,
        eob_i: np.ndarray,
        evb_i: np.ndarray,
    ) -> tuple[
        float,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        e = ctypes.c_double(0.0)
        pe = np.zeros((na, nb))
        bBa, bFoa, bFva = np.zeros_like(ba_i), np.zeros((na, na)), np.zeros((va, va))
        bBb, bFob, bFvb = np.zeros_like(bb_i), np.zeros((nb, nb)), np.zeros((vb, vb))
        assert (
            lib.eval_ump2_opp(
                aux_u,
                na,
                va,
                nb,
                vb,
                _dptr(ba_i),
                _dptr(eoa_i),
                _dptr(eva_i),
                _dptr(bb_i),
                _dptr(eob_i),
                _dptr(evb_i),
                ctypes.byref(e),
                _dptr(pe),
                _dptr(bBa),
                _dptr(bFoa),
                _dptr(bFva),
                _dptr(bBb),
                _dptr(bFob),
                _dptr(bFvb),
            )
            == 0
        )
        return float(e.value), pe, bBa, bFoa, bFva, bBb, bFob, bFvb

    e_o, pe_o, bBa, bFoa, bFva, bBb, bFob, bFvb = run_opp(Ba, eoa, eva, Bb, eob, evb)
    assert np.isclose(np.sum(pe_o), e_o, rtol=1e-13, atol=1e-13)
    d_all = [rng.standard_normal(x.shape) for x in (Ba, eoa, eva, Bb, eob, evb)]
    dn_o = np.sqrt(sum(float(np.sum(d * d)) for d in d_all))
    dBa, deoa, deva, dBb, deob, devb = (d / dn_o for d in d_all)
    an_o = float(
        np.sum(bBa * dBa)
        + np.sum(np.diag(bFoa) * deoa)
        + np.sum(np.diag(bFva) * deva)
        + np.sum(bBb * dBb)
        + np.sum(np.diag(bFob) * deob)
        + np.sum(np.diag(bFvb) * devb)
    )
    errs_o = []
    for h in (2e-3, 1e-3):
        ep = run_opp(
            Ba + h * dBa,
            eoa + h * deoa,
            eva + h * deva,
            Bb + h * dBb,
            eob + h * deob,
            evb + h * devb,
        )[0]
        em = run_opp(
            Ba - h * dBa,
            eoa - h * deoa,
            eva - h * deva,
            Bb - h * dBb,
            eob - h * deob,
            evb - h * devb,
        )[0]
        errs_o.append(abs((ep - em) / (2.0 * h) - an_o))
    assert errs_o[1] < 1e-7 * max(1.0, abs(an_o))
    assert errs_o[0] / max(errs_o[1], 1e-15) > 3.5

    # 3. Degenerate repeated same-spin index (eo=[0,-1], ev=[0,1] -> denom[0,0,0,0]=0)
    # must evaluate cleanly to exact distinct-pair energy, while an allowed zero denom still fails!
    eo_deg = np.array([0.0, -1.0], dtype=np.float64)
    ev_deg = np.array([0.0, 1.0], dtype=np.float64)
    B_deg = rng.standard_normal((aux_u, 2, 2))
    e_deg_c = ctypes.c_double(0.0)
    pe_deg = np.zeros((2, 2))
    bB_deg = np.zeros_like(B_deg)
    bFo_deg = np.zeros((2, 2))
    bFv_deg = np.zeros((2, 2))
    assert (
        lib.eval_ump2_same(
            aux_u,
            2,
            2,
            _dptr(B_deg),
            _dptr(eo_deg),
            _dptr(ev_deg),
            ctypes.byref(e_deg_c),
            _dptr(pe_deg),
            _dptr(bB_deg),
            _dptr(bFo_deg),
            _dptr(bFv_deg),
        )
        == 0
    )
    e_deg = e_deg_c.value
    g01 = float(
        np.dot(B_deg[:, 0, 0], B_deg[:, 1, 1]) - np.dot(B_deg[:, 0, 1], B_deg[:, 1, 0])
    )
    expected_e = (g01 * g01) / (0.0 + (-1.0) - 0.0 - 1.0)
    assert np.isfinite(e_deg) and np.all(np.isfinite(pe_deg))
    assert (
        np.all(np.isfinite(bB_deg))
        and np.all(np.isfinite(bFo_deg))
        and np.all(np.isfinite(bFv_deg))
    )
    assert np.isclose(e_deg, expected_e, rtol=1e-13, atol=1e-13)
    assert np.isclose(np.sum(pe_deg), expected_e, rtol=1e-13, atol=1e-13)

    # Allowed excitation (i=0,j=1,a=0,b=1) with zero denominator eo[0]+eo[1]-ev[0]-ev[1]=0 must still reject!
    eo_bad = np.array([0.5, -0.5], dtype=np.float64)
    ev_bad = np.array([0.5, -0.5], dtype=np.float64)
    e_bad = ctypes.c_double(0.0)
    assert (
        lib.eval_ump2_same(
            aux_u,
            2,
            2,
            _dptr(B_deg),
            _dptr(eo_bad),
            _dptr(ev_bad),
            ctypes.byref(e_bad),
            _dptr(np.zeros((2, 2))),
            _dptr(np.zeros_like(B_deg)),
            _dptr(np.zeros((2, 2))),
            _dptr(np.zeros((2, 2))),
        )
        != 0
    )


def test_phase_b_df_ump2_cuda_headers_compile_with_nvcc(tmp_path: Path) -> None:
    """Compile all Phase B ordinary DF and DF-UMP2 CUDA/cuBLAS headers with nvcc."""
    (tmp_path / "ord_df.cuh").write_text(emit_ordinary_df_factors_aot_cuda())
    (tmp_path / "ump2_same.cuh").write_text(emit_df_ump2_same_spin_aot_cuda())
    (tmp_path / "ump2_opp.cuh").write_text(emit_df_ump2_opp_spin_aot_cuda())
    _compile(
        tmp_path,
        "phase_b_cuda_smoke",
        r"""
#include "ord_df.cuh"
#include "ump2_same.cuh"
#include "ump2_opp.cuh"

void instantiate_phase_b(cublasHandle_t h, double* arena, std::size_t n) {
  generativeqc::mp2::ordinary_df_cuda_aot::ordinary_df_factors_vjp_Inputs od_in{};
  (void)generativeqc::mp2::ordinary_df_cuda_aot::run_ordinary_df_factors_vjp_cuda(10, 2, 5, 7, od_in, arena, n, h);
  generativeqc::mp2::df_ump2_same_cuda_aot::df_ump2_same_spin_weights_Inputs s_in{};
  (void)generativeqc::mp2::df_ump2_same_cuda_aot::run_df_ump2_same_spin_weights_cuda(7, 3, 5, s_in, arena, n, h);
  generativeqc::mp2::df_ump2_opp_cuda_aot::df_ump2_opp_spin_weights_Inputs o_in{};
  (void)generativeqc::mp2::df_ump2_opp_cuda_aot::run_df_ump2_opp_spin_weights_cuda(7, 3, 5, 2, 6, o_in, arena, n, h);
}
""",
        cuda=True,
    )
