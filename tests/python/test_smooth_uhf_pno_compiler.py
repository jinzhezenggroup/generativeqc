"""Verify compiler-owned open-shell UHF smooth PNO TensorIR & AOT kernels."""

from __future__ import annotations

import numpy as np
from generativeqc_compiler.cc.smooth_uhf_pno import (
    build_smooth_uhf_ab_filter_program,
    build_smooth_uhf_ab_filter_vjp_program,
    build_smooth_uhf_ab_pair_densities_program,
    build_smooth_uhf_ab_pair_densities_vjp_program,
    build_smooth_uhf_ab_weighted_residual_program,
    build_smooth_uhf_ab_weighted_residual_vjp_program,
    emit_smooth_uhf_pno_aot_cpu,
    emit_smooth_uhf_pno_aot_cuda,
)
from generativeqc_compiler.tensor import execute


def _rng_mat(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    return rng.standard_normal((rows, cols))


def _rng_sym(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.standard_normal((n, n))
    return 0.5 * (a + a.T)


def test_smooth_uhf_ab_filter_and_vjp_finite_difference() -> None:
    rng = np.random.default_rng(20261204)
    n_va, n_vb = 4, 5
    w_a = _rng_sym(rng, n_va)
    w_b = _rng_sym(rng, n_vb)
    x = _rng_mat(rng, n_va, n_vb)
    cot_y = _rng_mat(rng, n_va, n_vb)

    primal = build_smooth_uhf_ab_filter_program(n_va, n_vb)
    vjp = build_smooth_uhf_ab_filter_vjp_program(n_va, n_vb)

    y = execute(primal, {"w_a": w_a, "w_b": w_b, "x": x}).outputs["y"]
    np.testing.assert_allclose(y, w_a @ x @ w_b.T, rtol=1e-13, atol=1e-13)

    vout = execute(vjp, {"bar_y": cot_y, "w_a": w_a, "w_b": w_b, "x": x}).outputs
    eps = 1e-6
    for name, arr, cot in (
        ("w_a", w_a, vout["bar_w_a"]),
        ("w_b", w_b, vout["bar_w_b"]),
        ("x", x, vout["bar_x"]),
    ):
        d = rng.standard_normal(arr.shape)
        inp_p = {"w_a": w_a, "w_b": w_b, "x": x}
        inp_m = {"w_a": w_a, "w_b": w_b, "x": x}
        inp_p[name] = arr + eps * d
        inp_m[name] = arr - eps * d
        fp = float(np.sum(cot_y * execute(primal, inp_p).outputs["y"]))
        fm = float(np.sum(cot_y * execute(primal, inp_m).outputs["y"]))
        fd = (fp - fm) / (2.0 * eps)
        ad = float(np.sum(cot * d))
        np.testing.assert_allclose(ad, fd, rtol=1e-8, atol=1e-10)


def test_smooth_uhf_ab_weighted_residual_and_pair_densities_vjp() -> None:
    rng = np.random.default_rng(7711)
    n_va, n_vb = 4, 3
    w_a = _rng_sym(rng, n_va)
    w_b = _rng_sym(rng, n_vb)
    kappa = np.array(1.25)
    r_ccsd = _rng_mat(rng, n_va, n_vb)
    t = _rng_mat(rng, n_va, n_vb)
    t0 = _rng_mat(rng, n_va, n_vb)
    cot_res = _rng_mat(rng, n_va, n_vb)

    res_prog = build_smooth_uhf_ab_weighted_residual_program(n_va, n_vb)
    res_vjp = build_smooth_uhf_ab_weighted_residual_vjp_program(n_va, n_vb)
    base_in = {
        "w_a": w_a,
        "w_b": w_b,
        "kappa": kappa,
        "r_ccsd": r_ccsd,
        "t": t,
        "t0": t0,
    }
    res = execute(res_prog, base_in).outputs["residual"]
    ref = float(kappa) * ((t - t0) - w_a @ (t - t0) @ w_b.T) + w_a @ r_ccsd @ w_b.T
    np.testing.assert_allclose(res, ref, rtol=1e-13, atol=1e-13)

    vout = execute(res_vjp, {**base_in, "bar_residual": cot_res}).outputs
    eps = 1e-6
    for name in ("w_a", "w_b", "r_ccsd", "t", "t0"):
        arr = base_in[name]
        d = rng.standard_normal(arr.shape)
        fp = float(
            np.sum(
                cot_res
                * execute(res_prog, {**base_in, name: arr + eps * d}).outputs[
                    "residual"
                ]
            )
        )
        fm = float(
            np.sum(
                cot_res
                * execute(res_prog, {**base_in, name: arr - eps * d}).outputs[
                    "residual"
                ]
            )
        )
        np.testing.assert_allclose(
            float(np.sum(vout[f"bar_{name}"] * d)),
            (fp - fm) / (2.0 * eps),
            rtol=1e-8,
            atol=1e-10,
        )

    # Opposite-spin pair densities D_a = T T^T, D_b = T^T T and VJP:
    dp_prog = build_smooth_uhf_ab_pair_densities_program(n_va, n_vb)
    dp_vjp = build_smooth_uhf_ab_pair_densities_vjp_program(n_va, n_vb)
    dout = execute(dp_prog, {"t_ab": t0}).outputs
    np.testing.assert_allclose(dout["d_a"], t0 @ t0.T, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(dout["d_b"], t0.T @ t0, rtol=1e-13, atol=1e-13)
    cot_da = _rng_sym(rng, n_va)
    cot_db = _rng_sym(rng, n_vb)
    bar_t = execute(dp_vjp, {"t_ab": t0, "bar_d_a": cot_da, "bar_d_b": cot_db}).outputs[
        "bar_t_ab"
    ]
    d = rng.standard_normal(t0.shape)
    dp = execute(dp_prog, {"t_ab": t0 + eps * d}).outputs
    dm = execute(dp_prog, {"t_ab": t0 - eps * d}).outputs
    fd = (
        float(np.sum(cot_da * dp["d_a"]) + np.sum(cot_db * dp["d_b"]))
        - float(np.sum(cot_da * dm["d_a"]) + np.sum(cot_db * dm["d_b"]))
    ) / (2.0 * eps)
    np.testing.assert_allclose(float(np.sum(bar_t * d)), fd, rtol=1e-8, atol=1e-10)


def test_smooth_uhf_pno_aot_emit_cpu_and_cuda() -> None:
    cpu_code = emit_smooth_uhf_pno_aot_cpu()
    cuda_code = emit_smooth_uhf_pno_aot_cuda()
    for fn in (
        "smooth_uhf_ab_filter",
        "smooth_uhf_ab_filter_vjp",
        "smooth_uhf_ab_weighted_residual",
        "smooth_uhf_ab_weighted_residual_vjp",
        "smooth_uhf_ab_pair_densities",
        "smooth_uhf_ab_pair_densities_vjp",
    ):
        assert f"run_{fn}_cpu" in cpu_code
        assert f"run_{fn}_cuda" in cuda_code
