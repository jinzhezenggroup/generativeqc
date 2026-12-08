"""Tests for (T+) and explicit-triples stationary runtime-shape AOT kernels."""

from __future__ import annotations

import ctypes
import shutil
from pathlib import Path

import numpy as np
import pytest
from generativeqc_compiler.cc.explicit_triples_stationary import (
    ExplicitTriplesStationaryPrograms,
    build_explicit_triples_stationary_programs,
    emit_explicit_triples_stationary_aot_cpu,
    emit_explicit_triples_stationary_aot_cuda,
)
from generativeqc_compiler.cc.tplus import (
    build_tplus_program,
    emit_tplus_aot_cpu,
    emit_tplus_aot_cuda,
    evaluate_tplus,
)
from generativeqc_compiler.common.compiler_cache import (
    resolve_compiler_cache,
    run_cached_compiler,
)
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    einsum,
    execute,
    input_tensor,
    transpose_program,
)
from generativeqc_compiler.tensor.runtime_aot import RuntimeShapeSpec

_HOST_GEMM_CPP = r"""
#include <cstddef>
#include <cmath>
#include <stdexcept>

static void ref_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                     std::size_t k, double alpha, const double* a, std::size_t lda,
                     const double* b, std::size_t ldb, double beta, double* c,
                     std::size_t ldc) {
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      double acc = 0.0;
      for (std::size_t p = 0; p < k; ++p) {
        const double av = trans_a ? a[p * lda + i] : a[i * lda + p];
        const double bv = trans_b ? b[j * ldb + p] : b[p * ldb + j];
        acc += av * bv;
      }
      c[i * ldc + j] = alpha * acc + (beta == 0.0 ? 0.0 : beta * c[i * ldc + j]);
    }
  }
}
"""


def _compile_shared_lib(
    tmp_path: Path, stem: str, header: str, driver: str
) -> ctypes.CDLL:
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("C++ compiler unavailable")
    launcher = resolve_compiler_cache()
    hdr_path = tmp_path / f"{stem}.hpp"
    cpp_path = tmp_path / f"{stem}.cpp"
    obj_path = tmp_path / f"{stem}.o"
    so_path = tmp_path / f"lib{stem}.so"
    hdr_path.write_text(header, encoding="utf-8")
    cpp_path.write_text(driver, encoding="utf-8")
    res = run_cached_compiler(
        [
            cxx,
            "-O2",
            "-std=c++20",
            "-fPIC",
            "-I",
            str(tmp_path),
            "-c",
            str(cpp_path),
            "-o",
            str(obj_path),
        ],
        600.0,
        label=f"{stem} AOT compile",
        launcher=launcher,
    )
    assert res.returncode == 0 and not res.timed_out, (
        f"C++ compile failed:\n{res.stderr or res.stdout}"
    )
    link = run_cached_compiler(
        [cxx, "-shared", str(obj_path), "-o", str(so_path)],
        300.0,
        label=f"{stem} AOT link",
        launcher=launcher,
    )
    assert link.returncode == 0 and not link.timed_out, (
        f"C++ link failed:\n{link.stderr or link.stdout}"
    )
    return ctypes.CDLL(str(so_path))


def _dptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def test_tplus_aot_cpu_dynamic_shapes_ad_and_extreme_scaling(tmp_path: Path) -> None:
    """Verify (T+) CPU AOT at dynamic sizes, against AD, FD, and extreme scales."""
    header = emit_tplus_aot_cpu(namespace="tplus_test")
    driver = (
        _HOST_GEMM_CPP
        + r"""
#include "tplus_aot.hpp"
#include <cstring>
#include <vector>

extern "C" int eval_tplus_aot(
    std::size_t n_active,
    const double* mp2,
    const double* f12_increment,
    const double* triples,
    double* energy_out,
    double* mp2_cot_out,
    double* f12_cot_out,
    double* triples_cot_out) {
  try {
    const std::size_t need = tplus_test::tplus_arena_elements(n_active);
    std::vector<double> arena(need, 0.0);
    tplus_test::tplus_Inputs in{};
    in.mp2 = mp2;
    in.f12_increment = f12_increment;
    in.triples = triples;
    const auto out = tplus_test::run_tplus_cpu(
        n_active, in, arena.data(), arena.size(), ref_gemm);
    *energy_out = *out.energy;
    std::memcpy(mp2_cot_out, out.mp2_cotangent, n_active * sizeof(double));
    std::memcpy(f12_cot_out, out.f12_cotangent, n_active * sizeof(double));
    std::memcpy(triples_cot_out, out.triples_cotangent, n_active * sizeof(double));
    return 0;
  } catch (...) {
    return 1;
  }
}
"""
    )
    lib = _compile_shared_lib(tmp_path, "tplus_aot", header, driver)
    fn = lib.eval_tplus_aot
    fn.argtypes = [
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    fn.restype = ctypes.c_int

    def run_aot(
        mp2: np.ndarray, f12: np.ndarray, tri: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        n = mp2.size
        e = ctypes.c_double(0.0)
        cm = np.zeros(n, dtype=np.float64)
        cf = np.zeros(n, dtype=np.float64)
        ct = np.zeros(n, dtype=np.float64)
        rc = fn(
            n,
            _dptr(mp2),
            _dptr(f12),
            _dptr(tri),
            ctypes.byref(e),
            _dptr(cm),
            _dptr(cf),
            _dptr(ct),
        )
        assert rc == 0
        return float(e.value), cm, cf, ct

    rng = np.random.default_rng(3202)
    for n_active in (1, 7, 13):
        mp2 = -0.05 - 0.1 * rng.random(n_active)
        f12 = -0.02 - 0.04 * rng.random(n_active)
        tri = -0.005 - 0.01 * rng.random(n_active)
        e, cm, cf, ct = run_aot(mp2, f12, tri)

        # Match reference interpreter + evaluate_tplus + compiler reverse AD.
        ref = evaluate_tplus(mp2, f12, tri)
        assert np.isclose(e, ref.energy, rtol=1e-14, atol=1e-14)
        assert np.allclose(cm, ref.mp2_cotangent, rtol=1e-14, atol=1e-14)
        assert np.allclose(cf, ref.f12_cotangent, rtol=1e-14, atol=1e-14)
        assert np.allclose(ct, ref.triples_cotangent, rtol=1e-14, atol=1e-14)

        prog = build_tplus_program(n_active)
        vjp = transpose_program(
            prog, ("energy",), inputs=("mp2", "f12_increment", "triples")
        )
        ad_out = execute(
            vjp.program,
            {
                "mp2": mp2,
                "f12_increment": f12,
                "triples": tri,
                "bar_energy": np.array(1.0, dtype=np.float64),
            },
        ).outputs
        assert np.allclose(cm, ad_out["bar_mp2"], rtol=1e-14, atol=1e-14)
        assert np.allclose(cf, ad_out["bar_f12_increment"], rtol=1e-14, atol=1e-14)
        assert np.allclose(ct, ad_out["bar_triples"], rtol=1e-14, atol=1e-14)

    # Two-step O(h^2) central finite difference check across all three inputs.
    mp2 = np.array([-0.14, -0.09, -0.22, -0.07, -0.18], dtype=np.float64)
    f12 = np.array([-0.03, -0.04, -0.05, -0.02, -0.06], dtype=np.float64)
    tri = np.array([-0.004, -0.007, -0.009, -0.002, -0.005], dtype=np.float64)
    _, cm, cf, ct = run_aot(mp2, f12, tri)
    dm = rng.standard_normal(mp2.size)
    df = rng.standard_normal(f12.size)
    dt = rng.standard_normal(tri.size)
    norm = np.sqrt(np.dot(dm, dm) + np.dot(df, df) + np.dot(dt, dt))
    dm, df, dt = dm / norm, df / norm, dt / norm
    analytic = float(np.dot(cm, dm) + np.dot(cf, df) + np.dot(ct, dt))

    errs = []
    for h in (2e-5, 1e-5):
        ep, *_ = run_aot(mp2 + h * dm, f12 + h * df, tri + h * dt)
        em, *_ = run_aot(mp2 - h * dm, f12 - h * df, tri - h * dt)
        errs.append(abs((ep - em) / (2.0 * h) - analytic))
    assert errs[1] < 1e-10
    assert errs[0] / max(errs[1], 1e-15) > 3.5

    # Extreme underflow/overflow stress: M_i = 1e-180 where naive M_i**2 == 0.0!
    mp2_ext = np.array([-1e-180, 1e180], dtype=np.float64)
    f12_ext = np.array([-3e-180, 2e180], dtype=np.float64)
    tri_ext = np.array([-2e-180, -5e180], dtype=np.float64)
    e_ext, cm_ext, cf_ext, ct_ext = run_aot(mp2_ext, f12_ext, tri_ext)
    # q = (M + F)/M = [4.0, 3.0]; dE/dM = -F*T/M^2 = [-6.0, 10.0]; dE/dF = T/M = [2.0, -5.0]
    assert np.allclose(ct_ext, [4.0, 3.0], rtol=1e-14, atol=1e-14)
    assert np.allclose(cf_ext, [2.0, -5.0], rtol=1e-14, atol=1e-14)
    assert np.allclose(cm_ext, [-6.0, 10.0], rtol=1e-14, atol=1e-14)
    assert np.isfinite(e_ext)

    # Structural inactivity & singular denominator contract in evaluate_tplus.
    resp_inactive = evaluate_tplus(
        [0.0, -0.2, 0.0],
        [0.0, -0.05, 0.0],
        [0.0, -0.01, 0.0],
        inactive=[True, False, True],
    )
    assert resp_inactive.mp2_cotangent[0] == 0.0
    assert resp_inactive.mp2_cotangent[2] == 0.0
    assert np.isclose(resp_inactive.energy, 1.25 * (-0.01), rtol=1e-14)
    with pytest.raises(ValueError, match="singular"):
        evaluate_tplus([0.0], [0.0], [0.0])
    with pytest.raises(ValueError, match="nonzero"):
        evaluate_tplus([0.0], [1e-6], [0.0], inactive=[True])


def _coupled_explicit_triples_model(
    n_a: int = 2, n_b: int = 3
) -> tuple[ExplicitTriplesStationaryPrograms, RuntimeShapeSpec, tuple[str, ...]]:
    """Build a non-symmetric two-block explicit-triples stationary model."""
    sp_a = IndexSpace("triples_a", "occupied", n_a)
    sp_b = IndexSpace("triples_b", "virtual", n_b)
    a0, a1 = Index("i", sp_a), Index("j", sp_a)
    b0, b1 = Index("p", sp_b), Index("q", sp_b)

    t_a = input_tensor("t_a", TensorSpec((a0,), role="input", differentiable=True))
    t_b = input_tensor("t_b", TensorSpec((b0,), role="input", differentiable=True))
    A_aa = input_tensor("A_aa", TensorSpec((a0, a1), role="input", differentiable=True))
    A_ab = input_tensor("A_ab", TensorSpec((a0, b0), role="input", differentiable=True))
    A_ba = input_tensor("A_ba", TensorSpec((b0, a0), role="input", differentiable=True))
    A_bb = input_tensor("A_bb", TensorSpec((b0, b1), role="input", differentiable=True))
    rhs_a = input_tensor("rhs_a", TensorSpec((a0,), role="input", differentiable=True))
    rhs_b = input_tensor("rhs_b", TensorSpec((b0,), role="input", differentiable=True))
    w_a = input_tensor("w_a", TensorSpec((a0,), role="input", differentiable=True))
    w_b = input_tensor("w_b", TensorSpec((b0,), role="input", differentiable=True))

    # Non-symmetric coupled linear residual R(t, x) = A t + rhs = 0
    r_a = add(
        einsum("ij,j->i", A_aa, t_a),
        einsum("ip,p->i", A_ab, t_b),
        rhs_a,
        coefficients=(1, 1, 1),
    )
    r_b = add(
        einsum("pi,i->p", A_ba, t_a),
        einsum("pq,q->p", A_bb, t_b),
        rhs_b,
        coefficients=(1, 1, 1),
    )
    # Scalar energy with both linear amplitude terms and direct parameter term.
    energy = add(
        einsum("i,i->", w_a, t_a),
        einsum("p,p->", w_b, t_b),
        einsum("i,i->", w_a, rhs_a),
        coefficients=(1, 1, 1),
    )
    primal = Program(
        {"triples_energy": energy, "r_a": r_a, "r_b": r_b},
        provenance={"method": "explicit_triples_test_model"},
    )
    stationary = build_explicit_triples_stationary_programs(
        primal, {"t_a": "r_a", "t_b": "r_b"}
    )
    shape_spec = RuntimeShapeSpec.from_spaces(
        ("n_a", "n_b"),
        simple_spaces={"triples_a": "n_a", "triples_b": "n_b"},
    )
    params = ("A_aa", "A_ab", "A_ba", "A_bb", "rhs_a", "rhs_b", "w_a", "w_b")
    return stationary, shape_spec, params


def test_explicit_triples_stationary_aot_cpu_end_to_end(tmp_path: Path) -> None:
    """Compile all 5 stationary actions to C++ AOT and verify total derivatives."""
    stationary, shape_spec, params = _coupled_explicit_triples_model(2, 3)
    header = emit_explicit_triples_stationary_aot_cpu(
        stationary, shape_spec, params, prefix="et", namespace="et_test"
    )
    driver = (
        _HOST_GEMM_CPP
        + r"""
#include "et_aot.hpp"
#include <cstring>
#include <vector>

extern "C" int eval_et_primal(
    std::size_t na, std::size_t nb,
    const double* t_a, const double* t_b,
    const double* A_aa, const double* A_ab, const double* A_ba, const double* A_bb,
    const double* rhs_a, const double* rhs_b, const double* w_a, const double* w_b,
    double* energy_out, double* ra_out, double* rb_out) {
  try {
    std::vector<double> arena(et_test::et_primal_arena_elements(na, nb), 0.0);
    et_test::et_primal_Inputs in{};
    in.t_a = t_a; in.t_b = t_b;
    in.A_aa = A_aa; in.A_ab = A_ab; in.A_ba = A_ba; in.A_bb = A_bb;
    in.rhs_a = rhs_a; in.rhs_b = rhs_b; in.w_a = w_a; in.w_b = w_b;
    const auto out = et_test::run_et_primal_cpu(na, nb, in, arena.data(), arena.size(), ref_gemm);
    *energy_out = *out.triples_energy;
    std::memcpy(ra_out, out.r_a, na * sizeof(double));
    std::memcpy(rb_out, out.r_b, nb * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}

extern "C" int eval_et_jvp(
    std::size_t na, std::size_t nb,
    const double* A_aa, const double* A_ab, const double* A_ba, const double* A_bb,
    const double* d_t_a, const double* d_t_b,
    double* dra_out, double* drb_out) {
  try {
    std::vector<double> arena(et_test::et_residual_jvp_arena_elements(na, nb), 0.0);
    et_test::et_residual_jvp_Inputs in{};
    in.A_aa = A_aa; in.A_ab = A_ab; in.A_ba = A_ba; in.A_bb = A_bb;
    in.d_t_a = d_t_a; in.d_t_b = d_t_b;
    const auto out = et_test::run_et_residual_jvp_cpu(na, nb, in, arena.data(), arena.size(), ref_gemm);
    std::memcpy(dra_out, out.d_r_a, na * sizeof(double));
    std::memcpy(drb_out, out.d_r_b, nb * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}

extern "C" int eval_et_vjp(
    std::size_t na, std::size_t nb,
    const double* A_aa, const double* A_ab, const double* A_ba, const double* A_bb,
    const double* bar_ra, const double* bar_rb,
    double* bar_ta_out, double* bar_tb_out) {
  try {
    std::vector<double> arena(et_test::et_residual_vjp_arena_elements(na, nb), 0.0);
    et_test::et_residual_vjp_Inputs in{};
    in.A_aa = A_aa; in.A_ab = A_ab; in.A_ba = A_ba; in.A_bb = A_bb;
    in.bar_r_a = bar_ra; in.bar_r_b = bar_rb;
    const auto out = et_test::run_et_residual_vjp_cpu(na, nb, in, arena.data(), arena.size(), ref_gemm);
    std::memcpy(bar_ta_out, out.bar_t_a, na * sizeof(double));
    std::memcpy(bar_tb_out, out.bar_t_b, nb * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}

extern "C" int eval_et_lambda_rhs(
    std::size_t na, std::size_t nb,
    const double* w_a, const double* w_b, const double* bar_e,
    double* bar_ta_out, double* bar_tb_out) {
  try {
    std::vector<double> arena(et_test::et_lambda_rhs_arena_elements(na, nb), 0.0);
    et_test::et_lambda_rhs_Inputs in{};
    in.w_a = w_a; in.w_b = w_b; in.bar_triples_energy = bar_e;
    const auto out = et_test::run_et_lambda_rhs_cpu(na, nb, in, arena.data(), arena.size(), ref_gemm);
    std::memcpy(bar_ta_out, out.bar_t_a, na * sizeof(double));
    std::memcpy(bar_tb_out, out.bar_t_b, nb * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}

extern "C" int eval_et_param_vjp(
    std::size_t na, std::size_t nb,
    const double* t_a, const double* t_b,
    const double* rhs_a, const double* w_a,
    const double* bar_e, const double* lam_a, const double* lam_b,
    double* b_A_aa, double* b_A_ab, double* b_A_ba, double* b_A_bb,
    double* b_rhs_a, double* b_rhs_b, double* b_w_a, double* b_w_b) {
  try {
    std::vector<double> arena(et_test::et_parameter_vjp_arena_elements(na, nb), 0.0);
    et_test::et_parameter_vjp_Inputs in{};
    in.t_a = t_a; in.t_b = t_b;
    in.rhs_a = rhs_a; in.w_a = w_a;
    in.bar_triples_energy = bar_e;
    in.bar_r_a = lam_a; in.bar_r_b = lam_b;
    const auto out = et_test::run_et_parameter_vjp_cpu(na, nb, in, arena.data(), arena.size(), ref_gemm);
    std::memcpy(b_A_aa, out.bar_A_aa, na * na * sizeof(double));
    std::memcpy(b_A_ab, out.bar_A_ab, na * nb * sizeof(double));
    std::memcpy(b_A_ba, out.bar_A_ba, nb * na * sizeof(double));
    std::memcpy(b_A_bb, out.bar_A_bb, nb * nb * sizeof(double));
    std::memcpy(b_rhs_a, out.bar_rhs_a, na * sizeof(double));
    std::memcpy(b_rhs_b, out.bar_rhs_b, nb * sizeof(double));
    std::memcpy(b_w_a, out.bar_w_a, na * sizeof(double));
    std::memcpy(b_w_b, out.bar_w_b, nb * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}
"""
    )
    lib = _compile_shared_lib(tmp_path, "et_aot", header, driver)
    dp = ctypes.POINTER(ctypes.c_double)
    lib.eval_et_primal.argtypes = [ctypes.c_size_t, ctypes.c_size_t] + [dp] * 13
    lib.eval_et_jvp.argtypes = [ctypes.c_size_t, ctypes.c_size_t] + [dp] * 8
    lib.eval_et_vjp.argtypes = [ctypes.c_size_t, ctypes.c_size_t] + [dp] * 8
    lib.eval_et_lambda_rhs.argtypes = [ctypes.c_size_t, ctypes.c_size_t] + [dp] * 5
    lib.eval_et_param_vjp.argtypes = [ctypes.c_size_t, ctypes.c_size_t] + [dp] * 15

    # Execute at dynamic runtime shapes (5, 7) != representative (2, 3).
    na, nb = 5, 7
    rng = np.random.default_rng(73202)
    x = {
        "A_aa": 3.0 * np.eye(na) + 0.25 * rng.standard_normal((na, na)),
        "A_ab": 0.2 * rng.standard_normal((na, nb)),
        "A_ba": 0.2 * rng.standard_normal((nb, na)),
        "A_bb": 2.5 * np.eye(nb) + 0.25 * rng.standard_normal((nb, nb)),
        "rhs_a": rng.standard_normal(na),
        "rhs_b": rng.standard_normal(nb),
        "w_a": rng.standard_normal(na),
        "w_b": rng.standard_normal(nb),
    }

    def run_jvp(
        state: dict[str, np.ndarray], da: np.ndarray, db: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        dra, drb = np.zeros(na), np.zeros(nb)
        rc = lib.eval_et_jvp(
            na,
            nb,
            _dptr(state["A_aa"]),
            _dptr(state["A_ab"]),
            _dptr(state["A_ba"]),
            _dptr(state["A_bb"]),
            _dptr(da),
            _dptr(db),
            _dptr(dra),
            _dptr(drb),
        )
        assert rc == 0
        return dra, drb

    def run_vjp(
        state: dict[str, np.ndarray], ba: np.ndarray, bb: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        bta, btb = np.zeros(na), np.zeros(nb)
        rc = lib.eval_et_vjp(
            na,
            nb,
            _dptr(state["A_aa"]),
            _dptr(state["A_ab"]),
            _dptr(state["A_ba"]),
            _dptr(state["A_bb"]),
            _dptr(ba),
            _dptr(bb),
            _dptr(bta),
            _dptr(btb),
        )
        assert rc == 0
        return bta, btb

    def solve_primal(
        state: dict[str, np.ndarray],
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        # Assemble Jacobian strictly via compiled residual_jvp action.
        n = na + nb
        J = np.zeros((n, n), dtype=np.float64)
        for k in range(n):
            v = np.zeros(n)
            v[k] = 1.0
            dra, drb = run_jvp(state, v[:na], v[na:])
            J[:, k] = np.concatenate([dra, drb])
        z_a, z_b = np.zeros(na), np.zeros(nb)
        e0 = ctypes.c_double(0.0)
        r0a, r0b = np.zeros(na), np.zeros(nb)
        rc = lib.eval_et_primal(
            na,
            nb,
            _dptr(z_a),
            _dptr(z_b),
            _dptr(state["A_aa"]),
            _dptr(state["A_ab"]),
            _dptr(state["A_ba"]),
            _dptr(state["A_bb"]),
            _dptr(state["rhs_a"]),
            _dptr(state["rhs_b"]),
            _dptr(state["w_a"]),
            _dptr(state["w_b"]),
            ctypes.byref(e0),
            _dptr(r0a),
            _dptr(r0b),
        )
        assert rc == 0
        t_sol = np.linalg.solve(J, -np.concatenate([r0a, r0b]))
        ta, tb = np.ascontiguousarray(t_sol[:na]), np.ascontiguousarray(t_sol[na:])
        e_star = ctypes.c_double(0.0)
        ra, rb = np.zeros(na), np.zeros(nb)
        rc = lib.eval_et_primal(
            na,
            nb,
            _dptr(ta),
            _dptr(tb),
            _dptr(state["A_aa"]),
            _dptr(state["A_ab"]),
            _dptr(state["A_ba"]),
            _dptr(state["A_bb"]),
            _dptr(state["rhs_a"]),
            _dptr(state["rhs_b"]),
            _dptr(state["w_a"]),
            _dptr(state["w_b"]),
            ctypes.byref(e_star),
            _dptr(ra),
            _dptr(rb),
        )
        assert rc == 0
        assert max(np.max(np.abs(ra)), np.max(np.abs(rb))) < 1e-13
        return float(e_star.value), ta, tb, J

    # Adjoint identity check: <y, J v> == <J^T y, v> using compiled AOT actions.
    va, vb = rng.standard_normal(na), rng.standard_normal(nb)
    ya, yb = rng.standard_normal(na), rng.standard_normal(nb)
    jva, jvb = run_jvp(x, va, vb)
    jtya, jtyb = run_vjp(x, ya, yb)
    assert np.isclose(
        np.dot(ya, jva) + np.dot(yb, jvb),
        np.dot(jtya, va) + np.dot(jtyb, vb),
        rtol=1e-13,
        atol=1e-13,
    )

    _, ta, tb, J = solve_primal(x)

    # Assemble J^T via compiled residual_vjp and solve J^T lambda = lambda_rhs(1).
    n = na + nb
    JT = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        y = np.zeros(n)
        y[k] = 1.0
        bta, btb = run_vjp(x, y[:na], y[na:])
        JT[:, k] = np.concatenate([bta, btb])
    assert np.allclose(JT, J.T, rtol=1e-13, atol=1e-13)

    one = np.array(1.0, dtype=np.float64)
    lra, lrb = np.zeros(na), np.zeros(nb)
    rc = lib.eval_et_lambda_rhs(
        na, nb, _dptr(x["w_a"]), _dptr(x["w_b"]), _dptr(one), _dptr(lra), _dptr(lrb)
    )
    assert rc == 0
    lam = np.linalg.solve(JT, np.concatenate([lra, lrb]))
    lam_a, lam_b = np.ascontiguousarray(lam[:na]), np.ascontiguousarray(lam[na:])

    grads = {k: np.zeros_like(v) for k, v in x.items()}
    rc = lib.eval_et_param_vjp(
        na,
        nb,
        _dptr(ta),
        _dptr(tb),
        _dptr(x["rhs_a"]),
        _dptr(x["w_a"]),
        _dptr(one),
        _dptr(lam_a),
        _dptr(lam_b),
        _dptr(grads["A_aa"]),
        _dptr(grads["A_ab"]),
        _dptr(grads["A_ba"]),
        _dptr(grads["A_bb"]),
        _dptr(grads["rhs_a"]),
        _dptr(grads["rhs_b"]),
        _dptr(grads["w_a"]),
        _dptr(grads["w_b"]),
    )
    assert rc == 0

    # Total derivative verification via simultaneous 8-parameter O(h^2) FD
    # (re-solving t*(x +/- h dx) at every perturbed point!).
    raw_dx = {k: rng.standard_normal(v.shape) for k, v in x.items()}
    dnorm = np.sqrt(sum(float(np.sum(d * d)) for d in raw_dx.values()))
    dx = {k: d / dnorm for k, d in raw_dx.items()}
    analytic = sum(float(np.sum(grads[k] * dx[k])) for k in x)

    errs = []
    for h in (2e-4, 1e-4):
        ep, *_ = solve_primal({k: x[k] + h * dx[k] for k in x})
        em, *_ = solve_primal({k: x[k] - h * dx[k] for k in x})
        errs.append(abs((ep - em) / (2.0 * h) - analytic))
    assert errs[1] < 1e-10
    assert errs[0] / max(errs[1], 1e-15) > 3.5


def test_tplus_and_explicit_triples_cuda_aot_compile(tmp_path: Path) -> None:
    """Compile both (T+) and explicit-triples stationary CUDA/cuBLAS headers."""
    nvcc = shutil.which("nvcc") or "/usr/local/cuda-12.4/bin/nvcc"
    if not Path(nvcc).exists():
        pytest.skip("nvcc unavailable")
    launcher = resolve_compiler_cache()

    stationary, shape_spec, params = _coupled_explicit_triples_model(2, 3)
    tplus_hdr = tmp_path / "tplus_cuda.cuh"
    et_hdr = tmp_path / "et_cuda.cuh"
    tplus_hdr.write_text(emit_tplus_aot_cuda(namespace="tp_cu"), encoding="utf-8")
    et_hdr.write_text(
        emit_explicit_triples_stationary_aot_cuda(
            stationary, shape_spec, params, prefix="et", namespace="et_cu"
        ),
        encoding="utf-8",
    )

    cu_src = tmp_path / "compile_check.cu"
    obj_out = tmp_path / "compile_check.o"
    cu_src.write_text(
        r"""
#include "tplus_cuda.cuh"
#include "et_cuda.cuh"

void instantiate_triples_cuda(
    std::size_t n_active,
    std::size_t na,
    std::size_t nb,
    const tp_cu::tplus_Inputs& tp_in,
    const et_cu::et_primal_Inputs& p_in,
    const et_cu::et_residual_jvp_Inputs& j_in,
    const et_cu::et_residual_vjp_Inputs& v_in,
    const et_cu::et_lambda_rhs_Inputs& l_in,
    const et_cu::et_parameter_vjp_Inputs& g_in,
    double* arena,
    std::size_t arena_len,
    cublasHandle_t handle) {
  (void)tp_cu::run_tplus_cuda(n_active, tp_in, arena, arena_len, handle);
  (void)et_cu::run_et_primal_cuda(na, nb, p_in, arena, arena_len, handle);
  (void)et_cu::run_et_residual_jvp_cuda(na, nb, j_in, arena, arena_len, handle);
  (void)et_cu::run_et_residual_vjp_cuda(na, nb, v_in, arena, arena_len, handle);
  (void)et_cu::run_et_lambda_rhs_cuda(na, nb, l_in, arena, arena_len, handle);
  (void)et_cu::run_et_parameter_vjp_cuda(na, nb, g_in, arena, arena_len, handle);
}
""",
        encoding="utf-8",
    )
    res = run_cached_compiler(
        [
            str(nvcc),
            "-c",
            "-std=c++20",
            "-arch=sm_89",
            "-Xcompiler=-fPIC",
            "-I",
            str(tmp_path),
            str(cu_src),
            "-o",
            str(obj_out),
        ],
        600.0,
        label="triples CUDA AOT",
        launcher=launcher,
    )
    assert res.returncode == 0 and not res.timed_out, (
        f"nvcc compile failed:\n{res.stderr or res.stdout}"
    )
    assert obj_out.exists()


def test_robust_df_pair_and_rhf_uhf_triples_aot_oracles_and_vjp(tmp_path: Path) -> None:
    """Verify robust-DF pair and RHF/UHF (T) AOT kernels vs oracles, FD VJP, and CPU compile."""
    from generativeqc_compiler.cc.f12_triples_aot import (
        build_rhf_triple_ijk_program,
        build_uhf_triple_aab_program,
        build_uhf_triple_same_spin_program,
        emit_rhf_triples_aot_cpu,
        emit_rhf_triples_aot_cuda,
        emit_uhf_triples_aab_aot_cpu,
        emit_uhf_triples_aab_aot_cuda,
        emit_uhf_triples_ss_aot_cpu,
        emit_uhf_triples_ss_aot_cuda,
    )
    from generativeqc_compiler.cc.uccsd_layout import UCCSDLayout
    from generativeqc_compiler.cc.uccsd_triples import build_tile_program
    from generativeqc_compiler.tensor.robust_density_fit import (
        build_robust_df_pair_program,
        emit_robust_df_pair_aot_cpu,
        emit_robust_df_pair_aot_cuda,
    )

    rng = np.random.default_rng(3604)
    eps = 1.0e-6

    # 1. Dunlap robust-DF pair matrix + VJP FD + compiled C++ execution at dynamic shape.
    rdf_prog = build_robust_df_pair_program(5, 3, 4)
    rdf_vjp = transpose_program(rdf_prog, ("matrix",)).program
    fl = rng.normal(size=(5, 3))
    rl = rng.normal(size=(5, 3))
    fr = rng.normal(size=(5, 4))
    rr = rng.normal(size=(5, 4))
    met = rng.normal(size=(5, 5))
    met = 0.5 * (met + met.T)
    bar_m = rng.normal(size=(3, 4))
    ref_m = fl.T @ (rr - met @ fr) + rl.T @ fr
    rdf_feed = {
        "fit_left": fl,
        "raw_left": rl,
        "fit_right": fr,
        "raw_right": rr,
        "metric": met,
    }
    got_m = execute(rdf_prog, rdf_feed).outputs["matrix"]
    np.testing.assert_allclose(got_m, ref_m, rtol=1e-13, atol=1e-13)
    rdf_bars = execute(rdf_vjp, {**rdf_feed, "bar_matrix": bar_m}).outputs
    for key, arr in rdf_feed.items():
        d = rng.normal(size=arr.shape)
        fp = float(
            np.sum(
                bar_m
                * execute(rdf_prog, {**rdf_feed, key: arr + eps * d}).outputs["matrix"]
            )
        )
        fm = float(
            np.sum(
                bar_m
                * execute(rdf_prog, {**rdf_feed, key: arr - eps * d}).outputs["matrix"]
            )
        )
        fd = (fp - fm) / (2.0 * eps)
        ana = float(np.sum(rdf_bars["bar_" + key] * d))
        assert abs(fd - ana) < 1.0e-9 * (1.0 + abs(fd))

    # Compile and execute emitted CPU robust_df_pair header at a distinct runtime shape (6, 4, 5).
    rdf_hdr = emit_robust_df_pair_aot_cpu(namespace="rdf_test")
    assert "run_row_major_gemm(" in rdf_hdr and "flat %" not in rdf_hdr
    assert "cublasDgemm" in emit_robust_df_pair_aot_cuda(namespace="rdf_cu")
    rdf_driver = (
        _HOST_GEMM_CPP
        + r"""
#include "rdf_aot.hpp"
#include <cstring>
#include <vector>

extern "C" int eval_rdf(
    std::size_t n_aux, std::size_t n_rows, std::size_t n_cols,
    const double* fl, const double* rl, const double* fr, const double* rr, const double* met,
    const double* bar_m, double* m_out, double* bar_fl, double* bar_met) {
  try {
    rdf_test::robust_df_pair_primal_Inputs pin{};
    pin.fit_left = fl; pin.raw_left = rl; pin.fit_right = fr; pin.raw_right = rr; pin.metric = met;
    std::vector<double> pa(rdf_test::robust_df_pair_primal_arena_elements(n_aux, n_rows, n_cols));
    auto pout = rdf_test::run_robust_df_pair_primal_cpu(n_aux, n_rows, n_cols, pin, pa.data(), pa.size(), ref_gemm);
    std::memcpy(m_out, pout.matrix, n_rows * n_cols * sizeof(double));
    rdf_test::robust_df_pair_vjp_Inputs vin{};
    vin.bar_matrix = bar_m; vin.fit_left = fl; vin.raw_left = rl; vin.fit_right = fr; vin.raw_right = rr; vin.metric = met;
    std::vector<double> va(rdf_test::robust_df_pair_vjp_arena_elements(n_aux, n_rows, n_cols));
    auto vout = rdf_test::run_robust_df_pair_vjp_cpu(n_aux, n_rows, n_cols, vin, va.data(), va.size(), ref_gemm);
    std::memcpy(bar_fl, vout.bar_fit_left, n_aux * n_rows * sizeof(double));
    std::memcpy(bar_met, vout.bar_metric, n_aux * n_aux * sizeof(double));
    return 0;
  } catch (...) {
    return 1;
  }
}
"""
    )
    lib = _compile_shared_lib(tmp_path, "rdf_aot", rdf_hdr, rdf_driver)
    dp = ctypes.POINTER(ctypes.c_double)
    lib.eval_rdf.argtypes = [ctypes.c_size_t] * 3 + [dp] * 9
    lib.eval_rdf.restype = ctypes.c_int
    fl2 = rng.normal(size=(6, 4))
    rl2 = rng.normal(size=(6, 4))
    fr2 = rng.normal(size=(6, 5))
    rr2 = rng.normal(size=(6, 5))
    met2 = rng.normal(size=(6, 6))
    met2 = 0.5 * (met2 + met2.T)
    bm2 = rng.normal(size=(4, 5))
    m_out = np.zeros((4, 5))
    bfl_out = np.zeros((6, 4))
    bmet_out = np.zeros((6, 6))
    assert (
        lib.eval_rdf(
            6,
            4,
            5,
            _dptr(fl2),
            _dptr(rl2),
            _dptr(fr2),
            _dptr(rr2),
            _dptr(met2),
            _dptr(bm2),
            _dptr(m_out),
            _dptr(bfl_out),
            _dptr(bmet_out),
        )
        == 0
    )
    np.testing.assert_allclose(
        m_out, fl2.T @ (rr2 - met2 @ fr2) + rl2.T @ fr2, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        bfl_out, (rr2 - met2 @ fr2) @ bm2.T, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(bmet_out, -(fl2 @ bm2) @ fr2.T, rtol=1e-13, atol=1e-13)

    # 2. S3-symmetric RHF (T) per-triple primal + VJP FD & ordered-triangle invariance.
    o, v = 3, 3
    v_ovvv = rng.normal(size=(o, v, v, v)) * 0.2
    vo_oov = rng.normal(size=(o, o, o, v)) * 0.2
    t2 = rng.normal(size=(o, o, v, v)) * 0.1
    t2 = 0.5 * (t2 + t2.transpose(1, 0, 3, 2))
    t1 = rng.normal(size=(o, v)) * 0.1
    ovov_oo = rng.normal(size=(o, o, v, v)) * 0.2
    ovov_oo = 0.5 * (ovov_oo + ovov_oo.transpose(1, 0, 3, 2))
    eps_o = np.array([-0.9, -0.5, -0.25])
    eps_v = np.array([0.2, 0.6, 1.1])
    rhf_prog = build_rhf_triple_ijk_program(o, v)
    rhf_vjp = transpose_program(rhf_prog, ("e_triple",)).program

    def rhf_feed_for(i: int, j: int, k: int) -> dict[str, np.ndarray]:
        return {
            "v_i": v_ovvv[i],
            "v_j": v_ovvv[j],
            "v_k": v_ovvv[k],
            "t2_i": t2[i],
            "t2_j": t2[j],
            "t2_k": t2[k],
            "t2_ij": t2[i, j],
            "t2_ik": t2[i, k],
            "t2_ji": t2[j, i],
            "t2_jk": t2[j, k],
            "t2_ki": t2[k, i],
            "t2_kj": t2[k, j],
            "vo_ij": vo_oov[i, j],
            "vo_ik": vo_oov[i, k],
            "vo_ji": vo_oov[j, i],
            "vo_jk": vo_oov[j, k],
            "vo_ki": vo_oov[k, i],
            "vo_kj": vo_oov[k, j],
            "ovov_ij": ovov_oo[i, j],
            "ovov_ik": ovov_oo[i, k],
            "ovov_jk": ovov_oo[j, k],
            "t1_i": t1[i],
            "t1_j": t1[j],
            "t1_k": t1[k],
            "eps_v": eps_v,
            "e_ijk": np.array(eps_o[i] + eps_o[j] + eps_o[k]),
        }

    e_012 = float(execute(rhf_prog, rhf_feed_for(0, 1, 2)).outputs["e_triple"])
    e_120 = float(execute(rhf_prog, rhf_feed_for(1, 2, 0)).outputs["e_triple"])
    e_210 = float(execute(rhf_prog, rhf_feed_for(2, 1, 0)).outputs["e_triple"])
    assert abs(e_012 - e_120) < 1e-14 and abs(e_012 - e_210) < 1e-14
    f012 = rhf_feed_for(0, 1, 2)
    r_bars = execute(rhf_vjp, {**f012, "bar_e_triple": np.array(1.0)}).outputs
    for key in ("v_i", "t2_jk", "t2_i", "vo_jk", "ovov_ij", "t1_k", "eps_v", "e_ijk"):
        d = rng.normal(size=f012[key].shape)
        fp = float(
            execute(rhf_prog, {**f012, key: f012[key] + eps * d}).outputs["e_triple"]
        )
        fm = float(
            execute(rhf_prog, {**f012, key: f012[key] - eps * d}).outputs["e_triple"]
        )
        fd = (fp - fm) / (2.0 * eps)
        ana = float(np.sum(r_bars["bar_" + key] * d))
        assert abs(fd - ana) < 1.0e-9 * (1.0 + abs(fd))

    # 3. UHF same-spin (aaa) & mixed-spin (aab, abb) vs uccsd_triples.py oracle.
    def asym_oovv(x: np.ndarray) -> np.ndarray:
        x = 0.5 * (x - x.transpose(1, 0, 2, 3))
        return 0.5 * (x - x.transpose(0, 1, 3, 2))

    oa, ob, va, vb = 3, 2, 4, 3
    layout = UCCSDLayout(oa, ob, va, vb)
    t1a = rng.normal(size=(oa, va)) * 0.1
    t1b = rng.normal(size=(ob, vb)) * 0.1
    fov_a = rng.normal(size=(oa, va)) * 0.1
    fov_b = rng.normal(size=(ob, vb)) * 0.1
    t2aa = asym_oovv(rng.normal(size=(oa, oa, va, va)) * 0.1)
    t2bb = asym_oovv(rng.normal(size=(ob, ob, vb, vb)) * 0.1)
    t2ab = rng.normal(size=(oa, ob, va, vb)) * 0.1
    goovv_aa = asym_oovv(rng.normal(size=(oa, oa, va, va)) * 0.2)
    goovv_bb = asym_oovv(rng.normal(size=(ob, ob, vb, vb)) * 0.2)
    goovv_ab = rng.normal(size=(oa, ob, va, vb)) * 0.2

    def asym_oo(x: np.ndarray) -> np.ndarray:
        return 0.5 * (x - x.transpose(1, 0, 2, 3))

    def asym_vv(x: np.ndarray) -> np.ndarray:
        return 0.5 * (x - x.transpose(0, 1, 3, 2))

    gooov_aa = asym_oo(rng.normal(size=(oa, oa, oa, va)) * 0.2)
    gooov_bb = asym_oo(rng.normal(size=(ob, ob, ob, vb)) * 0.2)
    gooov_ab = rng.normal(size=(oa, ob, oa, vb)) * 0.2
    gooov_ba = rng.normal(size=(ob, oa, ob, va)) * 0.2
    govvv_aa = asym_vv(rng.normal(size=(oa, va, va, va)) * 0.2)
    govvv_bb = asym_vv(rng.normal(size=(ob, vb, vb, vb)) * 0.2)
    govvv_ab = rng.normal(size=(oa, vb, va, vb)) * 0.2
    govvv_ba = rng.normal(size=(ob, va, vb, va)) * 0.2
    eps_oa = np.array([-0.9, -0.6, -0.3])
    eps_ob = np.array([-0.8, -0.4])
    eps_va = np.array([0.2, 0.5, 0.9, 1.4])
    eps_vb = np.array([0.3, 0.7, 1.2])
    full_feeds = {
        "t1a": t1a,
        "t1b": t1b,
        "fov_aa": fov_a,
        "fov_bb": fov_b,
        "t2aa": t2aa,
        "t2bb": t2bb,
        "t2ab": t2ab,
        "goovv_aaaa": goovv_aa,
        "goovv_bbbb": goovv_bb,
        "goovv_abab": goovv_ab,
        "goovv_abba": -goovv_ab.transpose(0, 1, 3, 2),
        "goovv_baab": -goovv_ab.transpose(1, 0, 2, 3),
        "goovv_baba": goovv_ab.transpose(1, 0, 3, 2),
        "gooov_aaaa": gooov_aa,
        "gooov_bbbb": gooov_bb,
        "gooov_abab": gooov_ab,
        "gooov_baab": -gooov_ab.transpose(1, 0, 2, 3),
        "gooov_baba": gooov_ba,
        "gooov_abba": -gooov_ba.transpose(1, 0, 2, 3),
        "govvv_aaaa": govvv_aa,
        "govvv_bbbb": govvv_bb,
        "govvv_abab": govvv_ab,
        "govvv_abba": -govvv_ab.transpose(0, 1, 3, 2),
        "govvv_baba": govvv_ba,
        "govvv_baab": -govvv_ba.transpose(0, 1, 3, 2),
        "eps_o_a": eps_oa,
        "eps_o_b": eps_ob,
        "eps_v_a": eps_va,
        "eps_v_b": eps_vb,
    }

    def oracle(ch: str) -> float:
        shape = tuple((oa if s == "a" else ob) for s in ch) + tuple(
            (va if s == "a" else vb) for s in ch
        )
        tile = build_tile_program(layout, ch, shape)
        tf = {op.name: full_feeds[op.source].transpose(op.axes) for op in tile.operands}
        return float(execute(tile.program, tf).outputs["triples_energy"])

    p_ss = build_uhf_triple_same_spin_program(oa, va)
    e_aaa = float(
        execute(
            p_ss,
            {
                "t2_jk": t2aa[1, 2],
                "t2_ki": t2aa[2, 0],
                "t2_ij": t2aa[0, 1],
                "govvv_i": govvv_aa[0],
                "govvv_j": govvv_aa[1],
                "govvv_k": govvv_aa[2],
                "gooov_jk": gooov_aa[1, 2],
                "gooov_ki": gooov_aa[2, 0],
                "gooov_ij": gooov_aa[0, 1],
                "t2_i": t2aa[0],
                "t2_j": t2aa[1],
                "t2_k": t2aa[2],
                "goovv_jk": goovv_aa[1, 2],
                "goovv_ki": goovv_aa[2, 0],
                "goovv_ij": goovv_aa[0, 1],
                "t1_i": t1a[0],
                "t1_j": t1a[1],
                "t1_k": t1a[2],
                "fov_i": fov_a[0],
                "fov_j": fov_a[1],
                "fov_k": fov_a[2],
                "eps_v": eps_va,
                "e_o_sum": np.array(eps_oa[0] + eps_oa[1] + eps_oa[2]),
            },
        ).outputs["e_triple"]
    )
    assert abs(e_aaa - oracle("aaa")) < 1e-14

    p_aab = build_uhf_triple_aab_program(oa, ob, va, vb)
    t2ab_k = t2ab.transpose(1, 0, 2, 3).copy()
    e_aab = sum(
        float(
            execute(
                p_aab,
                {
                    "t2aa_ij": t2aa[ii, jj],
                    "t2ab_ik": t2ab[ii, kk],
                    "t2ab_jk": t2ab[jj, kk],
                    "t2aa_i": t2aa[ii],
                    "t2aa_j": t2aa[jj],
                    "t2ab_i": t2ab[ii],
                    "t2ab_j": t2ab[jj],
                    "t2ab_k": t2ab_k[kk],
                    "govvv_aa_i": govvv_aa[ii],
                    "govvv_aa_j": govvv_aa[jj],
                    "govvv_ab_i": govvv_ab[ii],
                    "govvv_ab_j": govvv_ab[jj],
                    "govvv_ba_k": govvv_ba[kk],
                    "gooov_aa_ij": gooov_aa[ii, jj],
                    "gooov_ab_ik": gooov_ab[ii, kk],
                    "gooov_ab_jk": gooov_ab[jj, kk],
                    "gooov_ba_ki": gooov_ba[kk, ii],
                    "gooov_ba_kj": gooov_ba[kk, jj],
                    "goovv_aa_ij": goovv_aa[ii, jj],
                    "goovv_ab_ik": goovv_ab[ii, kk],
                    "goovv_ab_jk": goovv_ab[jj, kk],
                    "t1a_i": t1a[ii],
                    "t1a_j": t1a[jj],
                    "t1b_k": t1b[kk],
                    "fov_a_i": fov_a[ii],
                    "fov_a_j": fov_a[jj],
                    "fov_b_k": fov_b[kk],
                    "eps_va": eps_va,
                    "eps_vb": eps_vb,
                    "e_o_sum": np.array(eps_oa[ii] + eps_oa[jj] + eps_ob[kk]),
                },
            ).outputs["e_triple"]
        )
        for ii in range(oa)
        for jj in range(ii + 1, oa)
        for kk in range(ob)
    )
    assert abs(e_aab - oracle("aab")) < 1e-14

    # 4. Verify CPU/CUDA AOT emission invariants (BLAS/cuBLAS lowering, zero flat %).
    for emit_cpu, emit_cuda in (
        (emit_rhf_triples_aot_cpu, emit_rhf_triples_aot_cuda),
        (emit_uhf_triples_ss_aot_cpu, emit_uhf_triples_ss_aot_cuda),
        (emit_uhf_triples_aab_aot_cpu, emit_uhf_triples_aab_aot_cuda),
    ):
        cpu_h = emit_cpu()
        cuda_h = emit_cuda()
        assert "run_row_major_gemm(" in cpu_h and "flat %" not in cpu_h
        assert "cublasDgemm" in cuda_h
