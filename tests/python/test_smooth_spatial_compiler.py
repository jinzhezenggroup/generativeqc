"""Compiler AD & AOT emission tests for smooth DLPNO spatial-domain kernels."""

from __future__ import annotations

import numpy as np
from generativeqc_compiler.cc.smooth_spatial import (
    build_smooth_spatial_combine_filter_program,
    build_smooth_spatial_combine_filter_vjp_program,
    build_smooth_spatial_pao_gram_program,
    build_smooth_spatial_pao_gram_vjp_program,
    emit_smooth_spatial_aot_cpu,
    emit_smooth_spatial_aot_cuda,
)
from generativeqc_compiler.tensor import execute


def test_smooth_spatial_pao_gram_and_vjp_fd() -> None:
    rng = np.random.default_rng(20261204)
    n_ao, n_vir = 6, 4
    u_v = rng.standard_normal((n_ao, n_vir))
    w_pao = rng.uniform(0.0, 1.0, size=(n_ao,))
    bar_gram = rng.standard_normal((n_vir, n_vir))

    primal = build_smooth_spatial_pao_gram_program(n_ao, n_vir)
    vjp = build_smooth_spatial_pao_gram_vjp_program(n_ao, n_vir)
    gram = execute(primal, {"u_v": u_v, "w_pao": w_pao}).outputs["gram"]
    expected = (u_v * w_pao[:, None]).T @ u_v
    assert np.max(np.abs(gram - expected)) < 1e-13

    out = execute(vjp, {"u_v": u_v, "w_pao": w_pao, "bar_gram": bar_gram}).outputs
    eps = 1e-5
    for name, arr in (("u_v", u_v), ("w_pao", w_pao)):
        fd = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            p = arr.copy()
            m = arr.copy()
            p[idx] += eps
            m[idx] -= eps
            inp_p = {"u_v": u_v, "w_pao": w_pao}
            inp_m = {"u_v": u_v, "w_pao": w_pao}
            inp_p[name] = p
            inp_m[name] = m
            ep = float(np.sum(execute(primal, inp_p).outputs["gram"] * bar_gram))
            em = float(np.sum(execute(primal, inp_m).outputs["gram"] * bar_gram))
            fd[idx] = (ep - em) / (2.0 * eps)
        assert np.max(np.abs(out[f"bar_{name}"] - fd)) < 1e-9


def test_smooth_spatial_combine_filter_and_vjp_fd() -> None:
    rng = np.random.default_rng(20261205)
    n_vir = 4
    f_raw = rng.standard_normal((n_vir, n_vir)) * 0.3
    f_sp = 0.5 * (f_raw + f_raw.T)
    w_raw = rng.standard_normal((n_vir, n_vir)) * 0.3
    w_pno = 0.5 * (w_raw + w_raw.T)
    w_pair = np.array(0.65)
    bar_w_eff = rng.standard_normal((n_vir, n_vir))

    primal = build_smooth_spatial_combine_filter_program(n_vir)
    vjp = build_smooth_spatial_combine_filter_vjp_program(n_vir)
    w_eff = execute(primal, {"f_sp": f_sp, "w_pno": w_pno, "w_pair": w_pair}).outputs[
        "w_eff"
    ]
    expected = float(w_pair) * (f_sp @ w_pno @ f_sp.T)
    assert np.max(np.abs(w_eff - expected)) < 1e-13

    out = execute(
        vjp,
        {
            "f_sp": f_sp,
            "w_pno": w_pno,
            "w_pair": w_pair,
            "bar_w_eff": bar_w_eff,
        },
    ).outputs
    eps = 1e-5
    for name, arr in (("f_sp", f_sp), ("w_pno", w_pno), ("w_pair", w_pair)):
        fd = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            p = arr.copy()
            m = arr.copy()
            p[idx] += eps
            m[idx] -= eps
            inp_p = {"f_sp": f_sp, "w_pno": w_pno, "w_pair": w_pair}
            inp_m = {"f_sp": f_sp, "w_pno": w_pno, "w_pair": w_pair}
            inp_p[name] = p
            inp_m[name] = m
            ep = float(np.sum(execute(primal, inp_p).outputs["w_eff"] * bar_w_eff))
            em = float(np.sum(execute(primal, inp_m).outputs["w_eff"] * bar_w_eff))
            fd[idx] = (ep - em) / (2.0 * eps)
        assert np.max(np.abs(out[f"bar_{name}"] - fd)) < 1e-9


def test_smooth_spatial_aot_cpu_and_cuda_emission() -> None:
    cpu_hdr = emit_smooth_spatial_aot_cpu()
    cuda_hdr = emit_smooth_spatial_aot_cuda()
    for sym in (
        "run_smooth_spatial_pao_gram_cpu",
        "run_smooth_spatial_pao_gram_vjp_cpu",
        "run_smooth_spatial_combine_filter_cpu",
        "run_smooth_spatial_combine_filter_vjp_cpu",
    ):
        assert sym in cpu_hdr
    for sym in (
        "run_smooth_spatial_pao_gram_cuda",
        "run_smooth_spatial_pao_gram_vjp_cuda",
        "run_smooth_spatial_combine_filter_cuda",
        "run_smooth_spatial_combine_filter_vjp_cuda",
    ):
        assert sym in cuda_hdr
