"""Regression tests for CUDA dynamic TensorIR compiler memory/sync safety."""

from __future__ import annotations

import numpy as np


def test_csr_edge_slotted_scalar_fold_keeps_red4_convergent() -> None:
    """Slotted scalar-only fold with C0 % EDGE_W != 0 must not branch around red4()."""
    from generative_compiler.tensor.cuda_dynamic_edge_fusion import (
        FactorizedCsrEdgeMatch,
        emit_factorized_csr_edge_kernels,
    )

    # P=2 <= 4, C0=12 > C1=8, C1 % EDGE_W == 0 (EDGE_W=8), C2=4 <= C1,
    # and C0 % EDGE_W == 4 != 0 so the final k iteration has inactive lanes.
    match = FactorizedCsrEdgeMatch(
        fwd_scatter_step=10,
        bwd_select_step=20,
        bwd_grad_output_step=25,
        edge_vec_step=0,
        dst_idx_step=1,
        dst_type_e_step=2,
        src_type_e_step=3,
        spline_coeffs_step=4,
        scale_table_step=5,
        shift_table_step=6,
        mix_table_step=None,
        n_intervals=4,
        spline_width=24,
        lower=0.0,
        inv_step=1.0,
        eps_sq=1.0e-12,
        n_types=2,
        channels=12,
        radial_modes=0,
        lmax=2,
        degree_channels=(12, 8, 4),
        out_width=2 + 12 + 3 * 8 + 5 * 4,
        absorbed_steps=frozenset(),
    )
    kernels, *_ = emit_factorized_csr_edge_kernels(
        match,
        prefix="t_",
        spline_off=0,
        scale_off=1024,
        shift_off=2048,
        mix_off=None,
        fwd_out_dyn_slot=0,
        bwd_in_dyn_slot=1,
    )
    assert "kUseSlotted = (kActP > 0)" in kernels
    fold_idx = kernels.index("Fold hoisted scalar-only channels")
    fold_block = kernels[fold_idx : fold_idx + 1100]
    assert "if (c >= kC0) continue;" not in fold_block
    assert "if (c < kC0)" in fold_block
    assert "sum_c = red4(sum_c);" in fold_block
    assert "if (sub_id == 0 && c < kC0) emit(kOffC0 + c, sum_c);" in fold_block


def test_direct_swap_fp16_gemm_sizes_dynamic_fp16_scratch() -> None:
    """direct-swap-* FP16 GEMMs must size fp16_scratch by the dynamic row extent M_g."""
    from generative_compiler.tensor import (
        Index,
        IndexSpace,
        Program,
        TensorSpec,
        compile_dynamic_program,
    )
    from generative_compiler.tensor import ir as tensor_ir

    n_ax = Index("n", IndexSpace("atoms", "batch", 8))
    k_ax = Index("k", IndexSpace("in", "batch", 256))
    j_ax = Index("j", IndexSpace("out", "batch", 64))

    w_node = tensor_ir.input_tensor(
        "W", TensorSpec((j_ax, k_ax), dtype="float32", role="parameter")
    )
    x_node = tensor_ir.input_tensor(
        "X", TensorSpec((n_ax, k_ax), dtype="float32", role="input")
    )
    # Static weight as operand 0, dynamic (N, K) as operand 1 -> direct-swap-NT.
    y_node = tensor_ir.einsum("jk,nk->nj", w_node, x_node)
    prog = Program({"y": y_node})
    weights = {"W": np.ones((64, 256), dtype=np.float32) * 1.0e-2}
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={"X": {0: "N"}},
        symbol_order=("N",),
        weight_feeds=weights,
        gemm_precision="fp16",
        target="sm_120",
    )
    src = bundle.cuda_source
    # Verify cuBLAS FP16 scratch is sized proportionally to sym_extents[0] (N * 256 * sizeof(__half)),
    # not only static N_out * K * sizeof(__half) (which would overflow whenever N > 64).
    assert (
        "next_fp16_scratch_offset = peak;" in src
        or "ctx->fp16_scratch_offset = peak;" in src
    )
    assert "ctx->fp16_scratch_offset =" in src
    assert (
        "static_cast<size_t>(ctx->sym_extents[0]) * static_cast<size_t>(256ULL)" in src
        or (
            "const size_t _ext_m = static_cast<size_t>(next_extents[0]);" in src
            and "const size_t _fac_m = static_cast<size_t>(256ULL);" in src
        )
    )
    assert (
        "std::max<size_t>(fp16_need," in src or "fp16_need = std::max(fp16_need," in src
    )


def test_smem_inlined_transpose_read_emits_syncwarp() -> None:
    """A step writing directly to HBM while reading an SMEM-inlined transpose must sync."""
    from generative_compiler.mlip.array_api_trace import ArrayApiTracer
    from generative_compiler.tensor import Program, compile_dynamic_program

    tr = ArrayApiTracer(weight_min_elements=1)
    x = tr.register_input("x", (8, 4, 4), dtype="float32")
    with tr.activate():
        # src is materialized in smem_offsets; t is non-virtual transpose -> smem_inlines.
        src = tr.matmul(x, x)
        t = tr.permute_dims(src, (0, 2, 1))
        # u1 and u2 write directly to HBM (external outputs, not in smem_offsets)
        # while reading SMEM exclusively through the inlined transpose `t`.
        u1 = tr.matmul(t, x)
        u2 = tr.multiply(t, 2.0)
        # s2 reuses src's freed SMEM slot immediately after u1/u2 finish.
        s2 = tr.matmul(tr.add(x, 1.0), x)
        ext2 = tr.add(tr.sum(s2, axis=2, keepdims=True), s2)

    prog = Program({"u1": u1.node, "u2": u2.node, "ext2": ext2.node})
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        target="sm_120",
    )
    src_code = bundle.cuda_source
    region_start = src_code.index("gqc_nodelocal_r0(")
    region_end = src_code.index("struct ", region_start)
    region_body = src_code[region_start:region_end]
    # Verify __syncwarp(node_mask) appears between the last HBM write reading `t`
    # (`dyn_off_2`) and `s2`'s reuse of `sm_node[0 + j]`.
    u1_write_pos = region_body.index("dyn_off_2)[")
    s2_reuse_pos = region_body.index("sm_node[0 + j] =", u1_write_pos)
    assert "__syncwarp(node_mask);" in region_body[u1_write_pos:s2_reuse_pos]


def test_cross_region_remat_blocks_gemm_beta1_clobber() -> None:
    """Pass 3b-ii rematerialization must register external reads in all_consumers
    so Pass 3e gemm_beta1_alias cannot overwrite a still-live dynamic tensor."""
    from generative_compiler.mlip.array_api_trace import ArrayApiTracer
    from generative_compiler.tensor import Program, compile_dynamic_program

    tr = ArrayApiTracer(weight_min_elements=1)
    x = tr.register_input("x", (8, 128), dtype="float32")
    w1 = np.eye(128, dtype=np.float32) * 0.5
    w2 = np.eye(128, dtype=np.float32) * 0.25
    w3 = np.eye(128, dtype=np.float32) * 0.3
    w4 = np.eye(128, dtype=np.float32) * 0.2
    with tr.activate():
        # 1. Standalone dynamic (N, 128) tensor `res_s`.
        res_s = tr.matmul(x, tr.asarray(w1, dtype="float32"))
        # 2. Earlier SMEM region `r0` computing interm1..interm3 from res_s.
        r_sum = tr.sum(res_s, axis=1, keepdims=True)
        interm1 = tr.add(res_s, r_sum)
        interm2 = tr.multiply(res_s, r_sum)
        interm3 = tr.subtract(res_s, r_sum)
        h_mid = tr.matmul(interm1, tr.asarray(w3, dtype="float32"))
        # 3. GEMM `g` (after r0) followed by vec_ew `r1` computing (g + res_s) * 2
        #    (Pass 3e candidate to overwrite `res_s` in place via beta = 1.0f).
        g = tr.matmul(h_mid, tr.asarray(w2, dtype="float32"))
        vec_out = tr.multiply(tr.add(g, res_s), 2.0)
        h_vec = tr.matmul(vec_out, tr.asarray(w4, dtype="float32"))
        # 4. Later SMEM region `r2` consuming interm2, interm3, h_vec: Pass 3b-ii
        #    rematerializes interm2 & interm3 from `res_s` directly inside `r2`.
        comb = tr.add(tr.add(interm2, interm3), h_vec)
        later_out = tr.add(comb, tr.sum(comb, axis=1, keepdims=True))

    prog = Program({"out": later_out.node})
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        weight_feeds=tr.weights,
        gemm_precision="fp32",
        target="sm_120",
    )
    src = bundle.cuda_source
    # Confirm Pass 3b-ii actually rematerialized `res_s` (dyn_offsets[1]) into r2,
    # AND Pass 3e did NOT emit `beta = 1.0f` to clobber `res_s` before r2 executes.
    r2_launch = [line for line in src.splitlines() if "gqc_nodelocal_r2<" in line]
    assert r2_launch and "ctx->dyn_offsets[1]" in r2_launch[0]
    assert "beta = 1.0f" not in src


def test_csr_edge_fp16_uint4_dual_channel_and_fallback() -> None:
    """Verify FP16 spline channel packing emits 128-bit uint4 pairs + kActP==0 fallback."""
    from generative_compiler.tensor.cuda_dynamic_edge_fusion import (
        FactorizedCsrEdgeMatch,
        emit_factorized_csr_edge_kernels,
    )

    match = FactorizedCsrEdgeMatch(
        fwd_scatter_step=10,
        bwd_select_step=20,
        bwd_grad_output_step=25,
        edge_vec_step=0,
        dst_idx_step=1,
        dst_type_e_step=2,
        src_type_e_step=3,
        spline_coeffs_step=4,
        scale_table_step=5,
        shift_table_step=6,
        mix_table_step=7,
        n_intervals=64,
        spline_width=69,
        lower=0.0,
        inv_step=10.0,
        eps_sq=1.0e-12,
        n_types=8,
        channels=64,
        radial_modes=4,
        lmax=3,
        degree_channels=(64, 8, 4, 1),
        out_width=117,
        absorbed_steps=frozenset(),
    )
    kernels, *_ = emit_factorized_csr_edge_kernels(
        match,
        prefix="gqc_",
        spline_off=0,
        scale_off=1024,
        shift_off=2048,
        mix_off=3072,
        fwd_out_dyn_slot=0,
        bwd_in_dyn_slot=1,
        fp16_channels=True,
    )
    assert "static constexpr int kScalarPairs = 3;" in kernels
    assert "eval_cubic_pair2_h(" in kernels
    assert "eval_cubic_vd_pair2_h(" in kernels
    assert "load_ch_u2(row_ch, c)" in kernels
    assert "const float s2 = 1.0f;" in kernels


def test_sparse_static_einsum_and_fp16_fast_mlp_codegen() -> None:
    """Verify sparse constexpr CSR einsum lowering and fp16_fast / BM=80 MLP emission."""
    from generative_compiler.mlip.array_api_trace import ArrayApiTracer
    from generative_compiler.tensor import Program, compile_dynamic_program

    # 1. Sparse static matrix contraction (e.g. Clebsch-Gordan / Wigner-3j tensor)
    #    inside a NodeLocal SMEM region must emit constexpr sp_ptr/sp_r/sp_v tables.
    tr_sp = ArrayApiTracer(weight_min_elements=1)
    x_sp = tr_sp.register_input("x", (8, 12), dtype="float32")
    cg = np.zeros((12, 16), dtype=np.float32)
    for k in range(12):
        cg[k, (k * 3) % 16] = 0.5 + 0.1 * k
    with tr_sp.activate():
        y0 = tr_sp.add(x_sp, tr_sp.sum(x_sp, axis=1, keepdims=True))
        y1 = tr_sp.matmul(y0, tr_sp.asarray(cg, dtype="float32"))
        y2 = tr_sp.add(y1, tr_sp.sum(y1, axis=1, keepdims=True))
    bundle_sp = compile_dynamic_program(
        Program({"out": y2.node}),
        backend="cuda",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        weight_feeds=tr_sp.weights,
        gemm_precision="fp32",
        target="sm_120",
    )
    assert "static constexpr uint16_t sp_ptr[" in bundle_sp.cuda_source
    assert "static constexpr float sp_v[" in bundle_sp.cuda_source

    # 2. Fused residual MLP under gemm_precision="fp16_fast" must emit f16-acc MMA
    #    with BM=80 wave-balanced launch and convergent ((BM + 31) & ~31) reduction.
    from generative_compiler.mlip.array_api_trace import (
        build_energy_and_forces_program,
    )

    rng = np.random.default_rng(11)
    tr_m = ArrayApiTracer(weight_min_elements=1)
    xm = tr_m.register_input("x", (8, 128), dtype="float32", differentiable=True)
    w0 = rng.normal(0.0, 0.05, size=(128, 256)).astype(np.float32)
    b0 = np.zeros((256,), dtype=np.float32)
    w1 = rng.normal(0.0, 0.05, size=(256, 256)).astype(np.float32)
    b1 = np.zeros((256,), dtype=np.float32)
    wo = rng.normal(0.0, 0.05, size=(256, 1)).astype(np.float32)
    with tr_m.activate():
        h_in = tr_m.add(xm, tr_m.sum(xm, axis=1, keepdims=True))
        z0 = tr_m.add(
            tr_m.matmul(h_in, tr_m.asarray(w0, dtype="float32")),
            tr_m.asarray(b0, dtype="float32"),
        )
        h0 = tr_m.multiply(
            z0, tr_m.divide(1.0, tr_m.add(1.0, tr_m.exp(tr_m.multiply(z0, -1.0))))
        )
        z1 = tr_m.add(
            tr_m.matmul(h0, tr_m.asarray(w1, dtype="float32")),
            tr_m.asarray(b1, dtype="float32"),
        )
        h1 = tr_m.add(
            h0,
            tr_m.multiply(
                z1, tr_m.divide(1.0, tr_m.add(1.0, tr_m.exp(tr_m.multiply(z1, -1.0))))
            ),
        )
        e_atom = tr_m.reshape(tr_m.matmul(h1, tr_m.asarray(wo, dtype="float32")), (8,))
        e_tot = tr_m.sum(tr_m.astype(e_atom, "float64"), axis=0)

    traced_m = build_energy_and_forces_program(
        e_tot,
        coords_name="x",
        weight_feeds=tr_m.weights,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    bundle_fast = compile_dynamic_program(
        traced_m.program,
        backend="cuda",
        dynamic_axes=traced_m.dynamic_axes,
        symbol_order=traced_m.symbol_order,
        weight_feeds=traced_m.weight_feeds,
        gemm_precision="fp16_fast",
        target="sm_120",
    )
    src_fast = bundle_fast.cuda_source
    assert "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16" in src_fast
    assert "gqc_fused_mlp_fp16_mma<80, 5, 32, 1>" in src_fast
    assert "if (tid < ((BM + 31) & ~31))" in src_fast
    assert "const __half* __restrict__ x_in" in src_fast
