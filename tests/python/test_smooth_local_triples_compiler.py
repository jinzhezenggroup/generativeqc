"""Compiler AD & AOT emission tests for smooth DLPNO local triples kernels."""

from __future__ import annotations

import numpy as np
from generativeqc_compiler.cc.smooth_local_triples import (
    build_smooth_triples_apply_q_program,
    build_smooth_triples_apply_q_vjp_program,
    build_smooth_triples_spin_energy_program,
    build_smooth_triples_spin_energy_vjp_program,
    emit_smooth_local_triples_aot_cpu,
    emit_smooth_local_triples_aot_cuda,
)
from generativeqc_compiler.tensor import execute


def test_smooth_triples_apply_q_and_vjp_fd() -> None:
    rng = np.random.default_rng(20261206)
    n_vir = 4
    q_raw = rng.standard_normal((n_vir, n_vir)) * 0.35
    q = 0.5 * (q_raw + q_raw.T)
    x = rng.standard_normal((n_vir, n_vir, n_vir)) * 0.25
    bar_y = rng.standard_normal((n_vir, n_vir, n_vir)) * 0.4

    primal = build_smooth_triples_apply_q_program(n_vir)
    vjp = build_smooth_triples_apply_q_vjp_program(n_vir)
    y = execute(primal, {"q": q, "x": x}).outputs["y"]
    expected = np.einsum("ap,bq,cr,pqr->abc", q, q, q, x)
    assert np.max(np.abs(y - expected)) < 1e-13

    out = execute(vjp, {"q": q, "x": x, "bar_y": bar_y}).outputs
    eps = 1e-5
    for name, arr in (("q", q), ("x", x)):
        fd = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            p = arr.copy()
            m = arr.copy()
            p[idx] += eps
            m[idx] -= eps
            inp_p = {"q": q, "x": x}
            inp_m = {"q": q, "x": x}
            inp_p[name] = p
            inp_m[name] = m
            ep = float(np.sum(execute(primal, inp_p).outputs["y"] * bar_y))
            em = float(np.sum(execute(primal, inp_m).outputs["y"] * bar_y))
            fd[idx] = (ep - em) / (2.0 * eps)
        assert np.max(np.abs(out[f"bar_{name}"] - fd)) < 1e-9


def test_smooth_triples_spin_energy_and_vjp_fd() -> None:
    rng = np.random.default_rng(20261207)
    n_vir = 4
    t = rng.standard_normal((n_vir, n_vir, n_vir)) * 0.2
    v = rng.standard_normal((n_vir, n_vir, n_vir)) * 0.3
    bar_e = np.array(1.3)

    primal = build_smooth_triples_spin_energy_program(n_vir)
    vjp = build_smooth_triples_spin_energy_vjp_program(n_vir)
    e = execute(primal, {"t": t, "v": v}).outputs["energy"]
    z = (
        4.0 * t
        - 2.0 * (t.transpose(0, 2, 1) + t.transpose(1, 0, 2) + t.transpose(2, 1, 0))
        + (t.transpose(1, 2, 0) + t.transpose(2, 0, 1))
    ) / 3.0
    assert abs(float(e) - float(np.sum(z * v))) < 1e-13

    out = execute(vjp, {"t": t, "v": v, "bar_energy": bar_e}).outputs
    eps = 1e-5
    for name, arr in (("t", t), ("v", v)):
        fd = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            p = arr.copy()
            m = arr.copy()
            p[idx] += eps
            m[idx] -= eps
            inp_p = {"t": t, "v": v}
            inp_m = {"t": t, "v": v}
            inp_p[name] = p
            inp_m[name] = m
            ep = float(execute(primal, inp_p).outputs["energy"]) * float(bar_e)
            em = float(execute(primal, inp_m).outputs["energy"]) * float(bar_e)
            fd[idx] = (ep - em) / (2.0 * eps)
        assert np.max(np.abs(out[f"bar_{name}"] - fd)) < 1e-9


def test_smooth_local_triples_aot_cpu_and_cuda_emission() -> None:
    cpu_hdr = emit_smooth_local_triples_aot_cpu()
    cuda_hdr = emit_smooth_local_triples_aot_cuda()
    for sym in (
        "run_smooth_triples_apply_q_cpu",
        "run_smooth_triples_apply_q_vjp_cpu",
        "run_smooth_triples_spin_energy_cpu",
        "run_smooth_triples_spin_energy_vjp_cpu",
    ):
        assert sym in cpu_hdr
    for sym in (
        "run_smooth_triples_apply_q_cuda",
        "run_smooth_triples_apply_q_vjp_cuda",
        "run_smooth_triples_spin_energy_cuda",
        "run_smooth_triples_spin_energy_vjp_cuda",
    ):
        assert sym in cuda_hdr
