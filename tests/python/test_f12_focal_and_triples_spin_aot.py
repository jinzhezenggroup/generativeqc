"""Tests for #3202 explicit-triples spin coordinates and #3206 F12 focal extrapolation AOT."""

from __future__ import annotations

import ctypes
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
from generativeqc_compiler.cc.explicit_triples_spin import ExplicitTriplesSpinLayout
from generativeqc_compiler.cc.uccsd_layout import UCCSDLayout
from generativeqc_compiler.common.compiler_cache import (
    resolve_compiler_cache,
    run_cached_compiler,
)
from generativeqc_compiler.method.f12_focal_extrapolation import (
    emit_focal_linear_combine_aot_cpu,
    emit_focal_linear_combine_aot_cuda,
    exponential_extrapolation_weights,
    plan_f12_focal_weights,
    power_law_extrapolation_weights,
    richardson_central_force,
    verify_same_root_displacement,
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


def test_explicit_triples_spin_coordinates_and_antisymmetry() -> None:
    """Verify spin-conserving triples sectors, Pauli zeros, and exchange phases."""
    layout = ExplicitTriplesSpinLayout(UCCSDLayout(4, 3, 6, 5), complement=(7, 7))
    # Zero CABS legs: 4 canonical spin channels (aaa, aab, abb, bbb)
    vvv_blocks = layout.blocks(0)
    assert [b.channel for b in vvv_blocks] == ["aaa", "aab", "abb", "bbb"]
    assert all(b.particle_domains == "vvv" for b in vvv_blocks)
    # One CABS leg: aaa->vvc, aab->(vcv, vvc), abb->(cvv, vvc), bbb->vvc (6 blocks)
    c1_blocks = layout.blocks(1)
    assert len(c1_blocks) == 6
    assert all(b.spec.differentiable for b in c1_blocks)

    # Canonical coordinate sorting & parity sign
    c1 = layout.coordinate("aaa", (3, 1, 2), "aaa", (5, 0, 2), "vvv")
    c2 = layout.coordinate("aaa", (1, 2, 3), "aaa", (0, 2, 5), "vvv")
    assert c1 is not None and c2 is not None
    assert c1.occupied == (1, 2, 3) and c1.particles == (0, 2, 5)
    # (3,1,2)->(1,2,3) is 2 inversions (+1); (5,0,2)->(0,2,5) is 2 inversions (+1)
    assert c1.sign == 1 and c2.sign == 1
    c_odd = layout.coordinate("aaa", (2, 1, 3), "aaa", (0, 2, 5), "vvv")
    assert c_odd is not None and c_odd.sign == -1

    # Pauli exclusion & spin non-conservation return None
    assert layout.coordinate("aaa", (1, 1, 2), "aaa", (0, 2, 5), "vvv") is None
    assert layout.coordinate("aaa", (0, 1, 2), "aab", (0, 2, 4), "vvv") is None
    # Same spatial index across v and c (or across alpha and beta) IS allowed!
    c_vc = layout.coordinate("aab", (0, 1, 0), "aab", (2, 2, 2), "vcv")
    assert c_vc is not None and c_vc.block.particle_domains == "vcv"


def test_f12_focal_extrapolation_laws_richardson_and_aot(tmp_path: Path) -> None:
    """Verify exponential/power-law extrapolation, Richardson force, same-root guards, and AOT."""
    # 1. Exact recovery of asymptotic limit for both laws
    e_inf, amp_hf, amp_corr = -76.06725, 0.42, -0.31
    for low, high in ((2, 3), (3, 4)):
        w_hf = exponential_extrapolation_weights(low, high, exponent=1.63)
        assert math.isclose(w_hf.weight_low + w_hf.weight_high, 1.0, abs_tol=1e-15)
        e_low = e_inf + amp_hf * math.exp(-1.63 * low)
        e_high = e_inf + amp_hf * math.exp(-1.63 * high)
        assert math.isclose(w_hf.combine(e_low, e_high), e_inf, abs_tol=1e-14)

        w_c = power_law_extrapolation_weights(low, high, power=3.0)
        assert math.isclose(w_c.weight_low + w_c.weight_high, 1.0, abs_tol=1e-15)
        ec_low = e_inf + amp_corr * (low**-3.0)
        ec_high = e_inf + amp_corr * (high**-3.0)
        assert math.isclose(w_c.combine(ec_low, ec_high), e_inf, abs_tol=1e-14)

    # 2. Full composite focal plan
    plan = plan_f12_focal_weights(
        hf_cabs=(3, 4),
        mp2_f12=(3, 4),
        cc_increment=2,
        triples=2,
        include_delta_cv=True,
        include_delta_sr=True,
    )
    assert len(plan) == 8
    assert math.isclose(
        sum(t.weight for t in plan if t.name == "hf_cabs"), 1.0, abs_tol=1e-15
    )
    assert math.isclose(
        sum(t.weight for t in plan if t.name == "mp2_f12_corr"), 1.0, abs_tol=1e-15
    )

    # 3. 4th-order Richardson force & same-root displacement guards
    f_pot = lambda r: math.exp(-0.7 * r) + 0.15 * (r**4)
    df_pot = lambda r: -0.7 * math.exp(-0.7 * r) + 0.60 * (r**3)
    r0, h = 1.35, 1e-3
    f_rich = richardson_central_force(
        f_pot(r0 + h), f_pot(r0 - h), f_pot(r0 + 2 * h), f_pot(r0 - 2 * h), h
    )
    assert abs(f_rich - (-df_pot(r0))) < 1e-12
    verify_same_root_displacement(64, 64, 0.9999)
    with pytest.raises(ValueError, match="CABS rank changed"):
        verify_same_root_displacement(64, 63, 0.9999)
    with pytest.raises(ValueError, match="occupied subspace overlap"):
        verify_same_root_displacement(64, 64, 0.85)

    # 4. Compiled dynamic-dimension CPU AOT combiner + CUDA nvcc compile
    (tmp_path / "focal.hpp").write_text(emit_focal_linear_combine_aot_cpu())
    lib = _compile(
        tmp_path,
        "focal_driver",
        r"""
#include "focal.hpp"
#include <cstring>
#include <vector>

namespace fl = generativeqc::method::f12_focal_aot;

extern "C" int eval_focal(
    std::size_t n_comp, std::size_t n_coords,
    const double* weights, const double* energies, const double* forces,
    double* tot_e_out, double* tot_f_out) {
  try {
    fl::f12_focal_combine_Inputs in{};
    in.weights = weights; in.component_energies = energies; in.component_forces = forces;
    std::vector<double> arena(fl::f12_focal_combine_arena_elements(n_comp, n_coords));
    auto out = fl::run_f12_focal_combine_cpu(n_comp, n_coords, in, arena.data(), arena.size());
    *tot_e_out = *out.total_energy;
    std::memcpy(tot_f_out, out.total_force, n_coords * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}
""",
    )
    assert isinstance(lib, ctypes.CDLL)
    dp = ctypes.POINTER(ctypes.c_double)
    lib.eval_focal.argtypes = [ctypes.c_size_t] * 2 + [dp] * 5

    rng = np.random.default_rng(3206)
    weights = np.array([t.weight for t in plan], dtype=np.float64)
    n_comp, n_coords = weights.size, 27
    energies = rng.standard_normal(n_comp)
    forces = rng.standard_normal((n_comp, n_coords))
    tot_e = ctypes.c_double(0.0)
    tot_f = np.zeros(n_coords)
    assert (
        lib.eval_focal(
            n_comp,
            n_coords,
            _dptr(weights),
            _dptr(energies),
            _dptr(forces),
            ctypes.byref(tot_e),
            _dptr(tot_f),
        )
        == 0
    )
    assert math.isclose(tot_e.value, float(np.dot(weights, energies)), rel_tol=1e-14)
    assert np.allclose(tot_f, weights @ forces, rtol=1e-14, atol=1e-14)

    (tmp_path / "focal.cuh").write_text(emit_focal_linear_combine_aot_cuda())
    _compile(
        tmp_path,
        "focal_cuda_smoke",
        r"""
#include "focal.cuh"
void instantiate_focal(cublasHandle_t h, double* arena, std::size_t n) {
  generativeqc::method::f12_focal_cuda_aot::f12_focal_combine_Inputs in{};
  (void)generativeqc::method::f12_focal_cuda_aot::run_f12_focal_combine_cuda(8, 27, in, arena, n, h);
}
""",
        cuda=True,
    )
