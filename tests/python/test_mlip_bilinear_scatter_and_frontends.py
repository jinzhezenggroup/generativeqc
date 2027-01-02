"""Model-agnostic tests for BilinearSplineScatter (BSS), InlineEdgeBSS, and MLIP plugin registry."""

from __future__ import annotations

import typing

import numpy as np
import pytest
from generative_compiler.mlip.spec import (
    EdgeGraphInputs,
    list_mlip_frontends,
    load_and_trace_mlip,
    register_mlip_frontend,
    trace_edge_mlip,
)
from generative_compiler.tensor import execute
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    CudaResidentDynamicBundle,
)
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program


def test_mlip_frontend_registry_is_model_agnostic_and_supports_plugins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Builtin registry keeps only native Array-API DeePMD and supports pluggable frontends."""
    import importlib.metadata
    import sys

    import generative_compiler.mlip.spec as spec_mod

    # Isolate from any externally installed `generativeqc.mlip.frontends` entry-point
    # packages (e.g. `generativemd`) in the developer environment.
    monkeypatch.setattr(spec_mod, "_MLIP_FRONTENDS", {})
    monkeypatch.setattr(spec_mod, "_BUILTINS_REGISTERED", False)
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda **_kw: ())
    sys.modules.pop("generativeqc.mlip.frontends.deepmd", None)

    frontends = set(list_mlip_frontends())
    # Standalone generative-compiler is model-agnostic: third-party model frontends
    # live in external plugin packages (e.g. `generativemd`) discovered via entry points.
    for decoupled in ("mace", "nep", "nep4", "sea", "se_e2_a"):
        assert decoupled not in frontends

    def _custom_plugin(
        _source: object, **kwargs: typing.Any
    ) -> tuple[typing.Any, typing.Any]:
        def _fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
            tr: typing.Any = g.tracer
            r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
            e_atom = tr.scatter_add(
                tr.zeros((g.n_atoms,), dtype="float32"), g.dst_idx, r2, axis=0
            )
            return tr.sum(e_atom), e_atom

        return trace_edge_mlip(
            _fn,
            rcut=4.0,
            species=kwargs.get("species", ("O", "H")),
            architecture="custom_plugin_test",
        )

    register_mlip_frontend("_test_custom_plugin", _custom_plugin)
    traced, spec = load_and_trace_mlip(
        "dummy.bin", frontend="_test_custom_plugin", species=("O", "H")
    )
    assert spec.architecture == "custom_plugin_test"
    assert "edge_grad" in dict(traced.program.outputs)


@pytest.mark.parametrize("edge_dtype", ["float32", "float64"])
def test_bss_fusion_matches_two_layer_gnn_pattern(edge_dtype: str) -> None:
    """Generic BilinearSplineScatter pass matches both layers of a 2-layer equivariant GNN."""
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


def test_inline_edge_bss_and_smem_dacc_pure_array_api() -> None:
    """Pure Array-API pair-spline descriptor triggers InlineEdgeBSS + SMEM dacc and matches FD."""
    rng = np.random.default_rng(19)
    n_types, m_rad, m_ang = 2, 8, 8
    n_int_pair = 42
    r_stride = 4.2
    sp_packed = (
        rng.standard_normal((n_types * n_types * n_int_pair, m_rad + m_ang, 4)) * 0.05
    )
    # Make final interval strictly zero (finite cutoff) for radial-only x_only specialization.
    for p_i in range(n_types * n_types):
        sp_packed[(p_i + 1) * n_int_pair - 1, :m_rad, :] = 0.0
        sp_packed[(p_i + 1) * n_int_pair - 10 :, m_rad:, :] = 0.0
    w1 = rng.standard_normal((m_rad + 3 * m_ang, 32)) * 0.1
    b1 = rng.standard_normal((32,)) * 0.05
    w2 = rng.standard_normal((32, 1)) * 0.1

    def _pair_spline_model(edge_dtype: str) -> tuple[typing.Any, typing.Any]:
        def _fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
            tr: typing.Any = g.tracer
            n_a, n_e = g.n_atoms, g.n_edges
            r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
            r = tr.sqrt(r2 + 1e-12)
            inv_r = tr.divide(1.0, r)
            u = g.edge_vec * tr.reshape(inv_r, (n_e, 1))
            dst_off_tab = np.arange(n_types, dtype=edge_dtype) * (n_types * r_stride)
            src_off_tab = np.arange(n_types, dtype=edge_dtype) * r_stride
            r_off = (
                r
                + tr.take(
                    tr.asarray(dst_off_tab, dtype=edge_dtype), g.dst_type_e, axis=0
                )
                + tr.take(
                    tr.asarray(src_off_tab, dtype=edge_dtype), g.src_type_e, axis=0
                )
            )
            sp = tr.reshape(
                tr.cubic_spline_1d(
                    r_off,
                    tr.asarray(sp_packed.astype(edge_dtype), dtype=edge_dtype),
                    lower=0,
                    inv_step=10,
                ),
                (n_e, 2, m_rad),
            )
            l_map = tr.asarray(np.array([0, 1, 1, 1], dtype=np.int64), dtype="int64")
            sp4 = tr.take(sp, l_map, axis=1)
            ones_e = tr.reshape(tr.pow(r, 0), (n_e, 1))
            b_ang = tr.concat([ones_e, u], axis=-1)  # (E, 4)
            msg = sp4 * tr.reshape(b_ang, (n_e, 4, 1))
            acc = tr.scatter_add(
                tr.zeros((n_a, 4, m_rad), dtype=edge_dtype),
                g.dst_idx,
                msg,
                axis=0,
            )
            q_rad = acc[:, 0, :]
            q_ang = tr.reshape(acc[:, 1:, :], (n_a, 3 * m_rad))
            desc = tr.concat([q_rad, q_ang], axis=-1)
            h1 = tr.tanh(
                tr.matmul(desc, tr.asarray(w1.astype(edge_dtype), dtype=edge_dtype))
                + tr.asarray(b1.astype(edge_dtype), dtype=edge_dtype)
            )
            e_atom = tr.reshape(
                tr.matmul(h1, tr.asarray(w2.astype(edge_dtype), dtype=edge_dtype)),
                (n_a,),
            )
            return tr.sum(e_atom), e_atom

        return trace_edge_mlip(
            _fn,
            rcut=4.0,
            species=("O", "H"),
            architecture="test_inline_bss",
            edge_dtype=edge_dtype,
        )

    traced_f32, _ = _pair_spline_model("float32")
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
    assert "rsqrtf(" in bundle.cuda_source

    # Exact FP64 analytical vs central finite-difference gradient check via TensorIR interpreter.
    traced_f64, _ = _pair_spline_model("float64")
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
    from generative_compiler.tensor.cpu_resident_emit import CpuResidentBundle

    def _softmax_edge_model(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr: typing.Any = g.tracer
        n_a, n_e = g.n_atoms, g.n_edges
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
