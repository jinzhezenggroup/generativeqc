"""Verify smooth DLPNO spectral PNO filter TensorIR, VJP, and CPU/CUDA AOT emission."""

from __future__ import annotations

import numpy as np
from generativeqc_compiler.cc.smooth_pno import (
    build_smooth_pno_pair_density_program,
    build_smooth_pno_pair_density_vjp_program,
    build_smooth_pno_weighted_residual_program,
    build_smooth_pno_weighted_residual_vjp_program,
    emit_smooth_pno_aot_cpu,
    emit_smooth_pno_aot_cuda,
)
from generativeqc_compiler.tensor import execute


def test_smooth_pno_pair_density_and_vjp_fd() -> None:
    rng = np.random.default_rng(7)
    n_vir = 5
    t = rng.normal(scale=0.1, size=(n_vir, n_vir))
    bar_density = rng.normal(size=(n_vir, n_vir))
    bar_density = 0.5 * (bar_density + bar_density.T)

    primal = build_smooth_pno_pair_density_program(n_vir)
    vjp = build_smooth_pno_pair_density_vjp_program(n_vir)

    for inv_sym in (0.5, 1.0):
        out = execute(primal, {"t": t, "inv_sym": np.array(inv_sym)}).outputs
        t_tilde = 2.0 * t - t.T
        ref = inv_sym * (t_tilde.T @ t + t_tilde @ t.T)
        np.testing.assert_allclose(out["density"], ref, atol=1e-14, rtol=1e-14)

        adj = execute(
            vjp,
            {"t": t, "inv_sym": np.array(inv_sym), "bar_density": bar_density},
        ).outputs["bar_t"]
        h = 1e-6
        fd = np.zeros_like(t)
        for a in range(n_vir):
            for b in range(n_vir):
                tp, tm = t.copy(), t.copy()
                tp[a, b] += h
                tm[a, b] -= h
                dp = execute(primal, {"t": tp, "inv_sym": np.array(inv_sym)}).outputs[
                    "density"
                ]
                dm = execute(primal, {"t": tm, "inv_sym": np.array(inv_sym)}).outputs[
                    "density"
                ]
                fd[a, b] = float(np.sum(bar_density * (dp - dm))) / (2.0 * h)
        np.testing.assert_allclose(adj, fd, atol=1e-9, rtol=1e-9)


def test_smooth_pno_weighted_residual_and_vjp_fd() -> None:
    rng = np.random.default_rng(11)
    n_vir = 5
    w_raw = rng.normal(size=(n_vir, n_vir))
    filt = 0.5 * (w_raw + w_raw.T)
    t = rng.normal(scale=0.1, size=(n_vir, n_vir))
    t0 = rng.normal(scale=0.1, size=(n_vir, n_vir))
    r_ccsd = rng.normal(scale=0.1, size=(n_vir, n_vir))
    bar_res = rng.normal(size=(n_vir, n_vir))
    kappa = np.array(1.25)

    primal = build_smooth_pno_weighted_residual_program(n_vir)
    vjp = build_smooth_pno_weighted_residual_vjp_program(n_vir)

    inputs = {"filter": filt, "t": t, "t0": t0, "r_ccsd": r_ccsd, "kappa": kappa}
    res = execute(primal, inputs).outputs["residual"]
    dt = t - t0
    ref = float(kappa) * (dt - filt @ dt @ filt.T) + filt @ r_ccsd @ filt.T
    np.testing.assert_allclose(res, ref, atol=1e-14, rtol=1e-14)

    vjp_out = execute(vjp, {**inputs, "bar_residual": bar_res}).outputs
    h = 1e-6
    for key in ("filter", "t", "t0", "r_ccsd"):
        base = inputs[key]
        fd = np.zeros_like(base)
        for a in range(n_vir):
            for b in range(n_vir):
                xp, xm = base.copy(), base.copy()
                xp[a, b] += h
                xm[a, b] -= h
                rp = execute(primal, {**inputs, key: xp}).outputs["residual"]
                rm = execute(primal, {**inputs, key: xm}).outputs["residual"]
                fd[a, b] = float(np.sum(bar_res * (rp - rm))) / (2.0 * h)
        np.testing.assert_allclose(vjp_out[f"bar_{key}"], fd, atol=1e-9, rtol=1e-9)


def test_smooth_pno_aot_cpu_and_cuda_emission() -> None:
    cpu_src = emit_smooth_pno_aot_cpu()
    cuda_src = emit_smooth_pno_aot_cuda()
    for fn in (
        "run_smooth_pno_pair_density_cpu",
        "run_smooth_pno_pair_density_vjp_cpu",
        "run_smooth_pno_weighted_residual_cpu",
        "run_smooth_pno_weighted_residual_vjp_cpu",
    ):
        assert fn in cpu_src
    for fn in (
        "run_smooth_pno_pair_density_cuda",
        "run_smooth_pno_pair_density_vjp_cuda",
        "run_smooth_pno_weighted_residual_cuda",
        "run_smooth_pno_weighted_residual_vjp_cuda",
    ):
        assert fn in cuda_src
