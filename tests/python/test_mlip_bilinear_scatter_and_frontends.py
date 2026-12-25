"""Tests for BilinearSplineScatter (BSS) CUDA fusion, transitive SMEM remat, and MACE/SeA frontends."""

from __future__ import annotations

import typing

import numpy as np
import pytest

if typing.TYPE_CHECKING:
    from pathlib import Path
from generativeqc.mlip.frontends.deepmd_sea import LoadedSeaModel, trace_sea_model
from generativeqc.mlip.frontends.mace import load_mace_model, trace_mace_model
from generativeqc.mlip.frontends.nep import load_nep_model, trace_nep_model
from generativeqc.mlip.spec import (
    EdgeGraphInputs,
    list_mlip_frontends,
    load_and_trace_mlip,
    trace_edge_mlip,
)
from generativeqc_compiler.tensor import execute
from generativeqc_compiler.tensor.cuda_resident_dynamic_emit import (
    CudaResidentDynamicBundle,
)
from generativeqc_compiler.tensor.dynamic_compile import compile_dynamic_program


def _make_synthetic_mace_npz(path: Path, *, channels: int = 16, lmax: int = 2) -> Path:
    """Create a tiny valid pure-NumPy MACE .npz archive (no PyTorch dependency)."""
    rng = np.random.default_rng(7)
    n_elem = 2
    n_l = lmax + 1
    n_lm = (lmax + 1) ** 2
    n_int = 20
    u1 = np.zeros((n_lm, 1), dtype=np.float64)
    u1[0, 0] = 1.0
    u2 = np.zeros((n_lm, n_lm, 2), dtype=np.float64)
    u2[0, 0, 0] = 1.0
    u2[1, 1, 1] = 1.0
    u2[2, 2, 1] = 1.0
    u2[3, 3, 1] = 1.0
    u3 = np.zeros((n_lm, n_lm, n_lm, 2), dtype=np.float64)
    u3[0, 0, 0, 0] = 1.0
    u3[0, 1, 1, 1] = 1.0
    u3[0, 2, 2, 1] = 1.0
    u3[0, 3, 3, 1] = 1.0

    data = {
        "r_max": np.array(4.0, dtype=np.float64),
        "spline_step": np.array(0.2, dtype=np.float64),
        "z_table": np.array([8, 1], dtype=np.int64),
        "lmax": np.array(lmax, dtype=np.int64),
        "atomic_energies": np.array([-2.0, -0.5], dtype=np.float64),
        "scale": np.array(1.0, dtype=np.float64),
        "shift": np.array(0.0, dtype=np.float64),
        "h0_up_table": rng.standard_normal((n_elem, channels)) * 0.2,
        "W_mix0": rng.standard_normal((n_elem, n_l, channels, channels)) * 0.1,
        "W_prod0": rng.standard_normal((channels, channels)) * 0.1,
        "W_up1": rng.standard_normal((channels, channels)) * 0.1,
        "W_lin1": rng.standard_normal((n_l, channels, channels)) * 0.1,
        "W_skip1": rng.standard_normal((n_elem, channels, channels)) * 0.1,
        "W_prod1": rng.standard_normal((channels, channels)) * 0.1,
        "W_ro0": rng.standard_normal((channels,)) * 0.1,
        "W_ro1_1": rng.standard_normal((channels, 8)) * 0.1,
        "W_ro1_2": rng.standard_normal((8,)) * 0.1,
        "ro1_act_cst": np.array(1.6791767923989418, dtype=np.float64),
        "spline_r0": rng.standard_normal((n_int, n_l * channels, 4)) * 0.05,
        "spline_r1": rng.standard_normal((n_int, n_l * channels, 4)) * 0.05,
        "u1_0": u1,
        "u2_0": u2,
        "u3_0": u3,
        "u1_1": u1,
        "u2_1": u2,
        "u3_1": u3,
        "w1_0": rng.standard_normal((n_elem, 1, channels)) * 0.1,
        "w2_0": rng.standard_normal((n_elem, 2, channels)) * 0.1,
        "w3_0": rng.standard_normal((n_elem, 2, channels)) * 0.1,
        "w1_1": rng.standard_normal((n_elem, 1, channels)) * 0.1,
        "w2_1": rng.standard_normal((n_elem, 2, channels)) * 0.1,
        "w3_1": rng.standard_normal((n_elem, 2, channels)) * 0.1,
    }
    np.savez(str(path), **typing.cast("dict[str, typing.Any]", data))
    return path


def test_mlip_frontend_registry_includes_mace_and_sea() -> None:
    """Builtin frontend registry exposes MACE, SeA, and DPA architectures."""
    frontends = set(list_mlip_frontends())
    for expected in ("dpa3", "dpa4", "dpa4c", "mace", "nep", "nep4", "sea", "se_e2_a"):
        assert expected in frontends


@pytest.mark.parametrize("edge_dtype", ["float32", "float64"])
def test_bss_fusion_matches_two_layer_mace_pattern(edge_dtype: str) -> None:
    """Generic BilinearSplineScatter pass matches both layers of a 2-layer GNN."""
    rng = np.random.default_rng(11)
    spline_c0 = rng.standard_normal((12, 4 * 32, 4)).astype(edge_dtype)
    spline_c1 = rng.standard_normal((12, 4 * 32, 4)).astype(edge_dtype)
    h0_tab = rng.standard_normal((2, 32)).astype(edge_dtype)
    w_up1 = rng.standard_normal((32, 32)).astype(edge_dtype)
    l_idx = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3], dtype=np.int64)

    def _two_layer_gnn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr: typing.Any = g.tracer
        n_a, n_e = g.n_atoms, g.n_edges
        r = tr.sqrt(tr.sum(g.edge_vec * g.edge_vec, axis=-1) + 1e-12)
        sh = tr.concat([tr.reshape(tr.pow(r, 0), (n_e, 1))] + [g.edge_vec] * 5, axis=-1)
        r0 = tr.reshape(
            tr.cubic_spline_1d(
                r, tr.asarray(spline_c0, dtype=edge_dtype), lower=0, inv_step=2
            ),
            (n_e, 4, 32),
        )
        h0 = tr.take(tr.asarray(h0_tab, dtype=edge_dtype), g.src_type_e, axis=0)
        msg0 = (
            tr.take(r0, tr.asarray(l_idx, dtype="int64"), axis=1)
            * tr.reshape(h0, (n_e, 1, 32))
            * tr.reshape(sh, (n_e, 16, 1))
        )
        acc0 = tr.scatter_add(
            tr.zeros((n_a, 16, 32), dtype=edge_dtype), g.dst_idx, msg0, axis=0
        )
        h1 = tr.sum(acc0, axis=1)
        h1_up = tr.matmul(h1, tr.asarray(w_up1, dtype=edge_dtype))
        assert g.src_idx is not None
        h1_src = tr.take(h1_up, g.src_idx, axis=0)
        r1 = tr.reshape(
            tr.cubic_spline_1d(
                r, tr.asarray(spline_c1, dtype=edge_dtype), lower=0, inv_step=2
            ),
            (n_e, 4, 32),
        )
        msg1 = (
            tr.take(r1, tr.asarray(l_idx, dtype="int64"), axis=1)
            * tr.reshape(h1_src, (n_e, 1, 32))
            * tr.reshape(sh, (n_e, 16, 1))
        )
        acc1 = tr.scatter_add(
            tr.zeros((n_a, 16, 32), dtype=edge_dtype), g.dst_idx, msg1, axis=0
        )
        e_atom = tr.sum(tr.sum(acc1 * acc1, axis=-1), axis=-1)
        return tr.sum(e_atom), e_atom

    traced, _ = trace_edge_mlip(
        _two_layer_gnn,
        rcut=4.5,
        species=("O", "H"),
        architecture="test_gnn",
        edge_dtype=edge_dtype,
        include_src_idx=True,
    )
    bundle = compile_dynamic_program(
        traced.program,
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_80",
        enable_node_local_fusion=False,
    )
    assert isinstance(bundle, CudaResidentDynamicBundle)
    assert bundle.manifest["bilinear_spline_scatter_count"] == 2
    assert "bss_0_fwd_csr" in bundle.cuda_source
    assert "bss_0_bwd_csr" in bundle.cuda_source
    assert "bss_1_fwd_csr" in bundle.cuda_source
    assert "bss_1_bwd_csr" in bundle.cuda_source
    assert "bss_0_fwd_edge" in bundle.cuda_source
    assert "bss_1_bwd_edge" in bundle.cuda_source


def test_sea_frontend_and_transitive_smem_remat_compile_and_fd_parity() -> None:
    """Synthetic SeA model traces cleanly, triggers BSS=1 + NodeLocal remat, and matches FD."""
    rng = np.random.default_rng(19)
    ntypes, m_ch, m_lt = 2, 32, 8
    r_stride = 4.2
    n_int_pair = 42
    sp_packed = rng.standard_normal((ntypes * ntypes * n_int_pair, 2 * m_ch, 4)) * 0.05
    gr_base = rng.standard_normal((ntypes, m_ch)) * 0.1
    fit_nets = tuple(
        (
            (
                rng.standard_normal((m_ch * m_lt, 64)) * 0.05,
                rng.standard_normal((64,)) * 0.05,
                None,
            ),
            (
                rng.standard_normal((64, 64)) * 0.05,
                rng.standard_normal((64,)) * 0.05,
                rng.standard_normal((64,)) * 0.1,
            ),
            (
                rng.standard_normal((64, 1)) * 0.05,
                rng.standard_normal((1,)) * 0.05,
                None,
            ),
        )
        for _ in range(ntypes)
    )
    loaded = LoadedSeaModel(
        architecture="deepmd_se_e2_a",
        type_map=("O", "H"),
        rcut=4.0,
        spline_packed=sp_packed,
        gr_base=gr_base,
        fit_nets=fit_nets,
        bias_atom_e=np.array([-1.0, -0.5]),
        out_bias=np.array([0.0, 0.0]),
        out_std=np.array([1.0, 1.0]),
        m_channels=m_ch,
        axis_neuron=m_lt,
        spline_step=0.1,
        r_stride=r_stride,
    )

    traced_f32, spec_f32 = trace_sea_model(loaded, edge_dtype="float32")
    assert spec_f32.architecture == "deepmd_se_e2_a"
    bundle = compile_dynamic_program(
        traced_f32.program,
        dynamic_axes=traced_f32.dynamic_axes,
        symbol_order=traced_f32.symbol_order,
        weight_feeds=traced_f32.weight_feeds,
        index_target_symbols=traced_f32.index_target_symbols,
        target="sm_80",
        enable_node_local_fusion=True,
    )
    assert isinstance(bundle, CudaResidentDynamicBundle)
    assert bundle.manifest["bilinear_spline_scatter_count"] == 1
    assert bundle.manifest["bss_inline_edge_fused"] is True
    assert bundle.manifest["csr_edge_fused"] is True
    assert "smem_dacc[" in bundle.cuda_source
    assert bundle.manifest["cublas_gemm_count"] >= 4

    # Exact FP64 analytical vs central finite-difference gradient check via TensorIR interpreter.
    traced_f64, _ = trace_sea_model(
        loaded, edge_dtype="float64", trace_n_atoms=4, trace_n_edges=12
    )
    evec = rng.uniform(0.6, 1.4, size=(12, 3)).astype(np.float64)
    dst_idx = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=np.int64)
    dst_type = np.array([0, 1, 0, 1], dtype=np.int64)
    dst_type_e = dst_type[dst_idx]
    src_type_e = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0], dtype=np.int64)
    feeds = {
        **traced_f64.weight_feeds,
        "edge_vec": evec,
        "dst_idx": dst_idx,
        "dst_type": dst_type,
        "dst_type_e": dst_type_e,
        "src_type_e": src_type_e,
        "bar_energy": np.array(1.0, dtype=np.float64),
    }
    out = execute(traced_f64.program, feeds)
    e_grad = np.asarray(out.outputs["edge_grad"])
    eps = 1e-6
    for e_i in (0, 5, 11):
        for ax in range(3):
            ev_p = evec.copy()
            ev_p[e_i, ax] += eps
            ev_m = evec.copy()
            ev_m[e_i, ax] -= eps
            ep = float(
                execute(traced_f64.program, {**feeds, "edge_vec": ev_p}).outputs[
                    "energy"
                ]
            )
            em = float(
                execute(traced_f64.program, {**feeds, "edge_vec": ev_m}).outputs[
                    "energy"
                ]
            )
            fd = (ep - em) / (2.0 * eps)
            assert abs(e_grad[e_i, ax] - fd) < 1e-6 * max(1.0, abs(fd))


def test_mace_frontend_npz_load_trace_compile_and_fd_parity(tmp_path: Path) -> None:
    """Synthetic MACE .npz loads via registry, compiles with BSS=2, and matches FD."""
    npz_path = _make_synthetic_mace_npz(tmp_path / "tiny_mace.npz")
    loaded = load_mace_model(npz_path, species=("O", "H"))
    assert loaded.type_map == ("O", "H")
    assert loaded.lmax == 2
    assert loaded.channels == 16

    traced_f32, spec = load_and_trace_mlip(
        npz_path, frontend="auto", species=("O", "H"), edge_dtype="float32"
    )
    assert spec.architecture == "mace_l2_c16"
    bundle = compile_dynamic_program(
        traced_f32.program,
        dynamic_axes=traced_f32.dynamic_axes,
        symbol_order=traced_f32.symbol_order,
        weight_feeds=traced_f32.weight_feeds,
        index_target_symbols=traced_f32.index_target_symbols,
        target="sm_80",
        enable_node_local_fusion=False,
    )
    assert isinstance(bundle, CudaResidentDynamicBundle)
    assert bundle.manifest["bilinear_spline_scatter_count"] == 2

    # Exact FP64 analytical vs central finite-difference gradient check via TensorIR interpreter.
    traced_f64, _ = trace_mace_model(
        loaded, edge_dtype="float64", trace_n_atoms=4, trace_n_edges=12
    )
    rng = np.random.default_rng(23)
    evec = rng.uniform(0.7, 1.5, size=(12, 3)).astype(np.float64)
    dst_idx = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=np.int64)
    src_idx = np.array([1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2], dtype=np.int64)
    dst_type = np.array([0, 1, 0, 1], dtype=np.int64)
    feeds = {
        **traced_f64.weight_feeds,
        "edge_vec": evec,
        "dst_idx": dst_idx,
        "src_idx": src_idx,
        "dst_type": dst_type,
        "dst_type_e": dst_type[dst_idx],
        "src_type_e": dst_type[src_idx],
        "bar_energy": np.array(1.0, dtype=np.float64),
    }
    out = execute(traced_f64.program, feeds)
    e_grad = np.asarray(out.outputs["edge_grad"])
    eps = 1e-6
    for e_i in (0, 4, 10):
        for ax in range(3):
            ev_p = evec.copy()
            ev_p[e_i, ax] += eps
            ev_m = evec.copy()
            ev_m[e_i, ax] -= eps
            ep = float(
                execute(traced_f64.program, {**feeds, "edge_vec": ev_p}).outputs[
                    "energy"
                ]
            )
            em = float(
                execute(traced_f64.program, {**feeds, "edge_vec": ev_m}).outputs[
                    "energy"
                ]
            )
            fd = (ep - em) / (2.0 * eps)
            assert abs(e_grad[e_i, ax] - fd) < 1e-6 * max(1.0, abs(fd))


def test_nep_frontend_v1_load_trace_compile_and_fd_parity(tmp_path: Path) -> None:
    """Synthetic NEP4 (3-body + 4-body q_222 + 5-body q_1111 + ZBL) compiles with BSS=1 and matches FD."""
    rng = np.random.default_rng(31)
    nr, na, br, ba, h_neu = 2, 2, 3, 3, 12
    dim = (nr + 1) + (na + 1) * (4 + 2)  # 3 + 3*6 = 21
    n_types = 2
    n_ann = n_types * (h_neu * dim + h_neu + h_neu) + 1
    n_rad = n_types * n_types * (nr + 1) * (br + 1)
    n_ang = n_types * n_types * (na + 1) * (ba + 1)
    params = rng.standard_normal(n_ann + n_rad + n_ang) * 0.1
    q_scaler = np.full(dim, 0.25, dtype=np.float64)

    nep_txt = tmp_path / "tiny_nep4.txt"
    lines = [
        "nep 2 O H",
        "format_version 1",
        "model nep",
        "zbl 1 2",
        "cutoff 5 4 50 40",
        f"n_max {nr} {na}",
        f"basis_size {br} {ba}",
        "l_max 4 2 1",
        f"ann {h_neu} 0",
        "energy_reference -1.5 -0.5",
        f"@ parameters {len(params)}",
        *[f"{v:.9e}" for v in params],
        f"@ q_scaler {len(q_scaler)}",
        *[f"{v:.9e}" for v in q_scaler],
    ]
    nep_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    loaded = load_nep_model(nep_txt, spline_step=0.05)
    assert loaded.type_map == ("O", "H")
    assert loaded.has_zbl and loaded.has_q_222 and loaded.has_q_1111

    traced_f32, spec = load_and_trace_mlip(
        nep_txt, frontend="auto", edge_dtype="float32", spline_step=0.05
    )
    assert spec.architecture == "nep4"
    bundle = compile_dynamic_program(
        traced_f32.program,
        dynamic_axes=traced_f32.dynamic_axes,
        symbol_order=traced_f32.symbol_order,
        weight_feeds=traced_f32.weight_feeds,
        index_target_symbols=traced_f32.index_target_symbols,
        target="sm_80",
        enable_node_local_fusion=True,
    )
    assert isinstance(bundle, CudaResidentDynamicBundle)
    assert bundle.manifest["bilinear_spline_scatter_count"] == 1
    assert bundle.manifest["bss_inline_edge_fused"] is True
    assert bundle.manifest["csr_edge_fused"] is True
    assert "bss_inline_fwd_csr" in bundle.cuda_source
    assert "bss_inline_bwd_csr" in bundle.cuda_source
    assert "smem_dacc[" in bundle.cuda_source
    assert "bss_inline_edge_x_only" in bundle.cuda_source
    assert "rsqrtf(" in bundle.cuda_source

    # Exact FP64 analytical vs central finite-difference gradient check via TensorIR interpreter.
    traced_f64, _ = trace_nep_model(
        loaded, edge_dtype="float64", trace_n_atoms=4, trace_n_edges=12
    )
    evec = rng.uniform(0.7, 1.5, size=(12, 3)).astype(np.float64)
    dst_idx = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=np.int64)
    dst_type = np.array([0, 1, 0, 1], dtype=np.int64)
    feeds = {
        **traced_f64.weight_feeds,
        "edge_vec": evec,
        "dst_idx": dst_idx,
        "dst_type": dst_type,
        "dst_type_e": dst_type[dst_idx],
        "src_type_e": np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0], dtype=np.int64),
        "bar_energy": np.array(1.0, dtype=np.float64),
    }
    out = execute(traced_f64.program, feeds)
    e_grad = np.asarray(out.outputs["edge_grad"])
    eps = 1e-6
    for e_i in (0, 5, 11):
        for ax in range(3):
            ev_p = evec.copy()
            ev_p[e_i, ax] += eps
            ev_m = evec.copy()
            ev_m[e_i, ax] -= eps
            ep = float(
                execute(traced_f64.program, {**feeds, "edge_vec": ev_p}).outputs[
                    "energy"
                ]
            )
            em = float(
                execute(traced_f64.program, {**feeds, "edge_vec": ev_m}).outputs[
                    "energy"
                ]
            )
            fd = (ep - em) / (2.0 * eps)
            assert abs(e_grad[e_i, ax] - fd) < 1e-6 * max(1.0, abs(fd))


@pytest.mark.parametrize("edge_dtype", ["float32", "float64"])
def test_uniform_gather_and_runtime_indexed_max_cuda_and_cpu(edge_dtype: str) -> None:
    """Uniform-position gather promotion and runtime_indexed_max emit valid CPU & CUDA code."""
    from generativeqc_compiler.tensor.cpu_resident_emit import CpuResidentBundle

    def _softmax_edge_model(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr: typing.Any = g.tracer
        n_a, n_e = g.n_atoms, g.n_edges
        # Simulate broadcast-via-uniform-gather (e.g. global charge/spin embedding repeated to N atoms).
        global_feat = tr.asarray(
            np.array([[0.25, -0.5]], dtype=edge_dtype), dtype=edge_dtype
        )
        atom_bias = tr.take(
            global_feat,
            tr.asarray(np.zeros((n_a,), dtype=np.int64), dtype="int64"),
            axis=0,
        )
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        scores = tr.reshape(r2, (n_e, 1))
        init_max = tr.full((n_a, 1), -1e9, dtype=edge_dtype)
        m_atom = tr.stop_gradient(tr.scatter_max(init_max, g.dst_idx, scores, axis=0))
        m_edge = tr.take(m_atom, g.dst_idx, axis=0)
        w = tr.exp(scores - m_edge)
        w_sum = tr.scatter_add(
            tr.zeros((n_a, 1), dtype=edge_dtype), g.dst_idx, w, axis=0
        )
        e_atom = tr.sum(atom_bias * w_sum, axis=-1)
        return tr.sum(e_atom), e_atom

    traced, _ = trace_edge_mlip(
        _softmax_edge_model,
        rcut=4.5,
        species=("O", "H"),
        architecture="test_softmax_rmax",
        edge_dtype=edge_dtype,
    )
    cuda_bundle = compile_dynamic_program(
        traced.program,
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_80",
        enable_node_local_fusion=False,
    )
    assert isinstance(cuda_bundle, CudaResidentDynamicBundle)
    assert "gqc_atomic_max(" in cuda_bundle.cuda_source
    assert "_rmax_init" in cuda_bundle.cuda_source

    cpu_bundle = compile_dynamic_program(
        traced.program,
        backend="cpu",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
    )
    assert isinstance(cpu_bundle, CpuResidentBundle)
    assert "runtime_indexed_max" not in cpu_bundle.cpp_source
