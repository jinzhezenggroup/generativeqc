"""Verify localized sparse DLPNO-CCSD TensorIR, compiler-derived VJPs, and CPU/CUDA AOT emission."""

from __future__ import annotations

import numpy as np
from generativeqc_compiler.cc.smooth_sparse_cc import (
    build_sparse_cc_pair_coulomb_ring_program,
    build_sparse_cc_pair_coulomb_ring_vjp_program,
    build_sparse_cc_pair_dress_bvv_program,
    build_sparse_cc_pair_dress_bvv_vjp_program,
    build_sparse_cc_pair_exchange_ring_program,
    build_sparse_cc_pair_exchange_ring_vjp_program,
    build_sparse_cc_pair_fvv_update_program,
    build_sparse_cc_pair_fvv_update_vjp_program,
    build_sparse_cc_pair_pp_ladder_program,
    build_sparse_cc_pair_pp_ladder_vjp_program,
    build_sparse_cc_pair_r1_dress_program,
    build_sparse_cc_pair_r1_dress_vjp_program,
    build_sparse_cc_pair_transfer_contract_program,
    build_sparse_cc_pair_transfer_contract_vjp_program,
    build_sparse_cc_pair_x_block_program,
    build_sparse_cc_pair_x_block_vjp_program,
    emit_smooth_sparse_cc_aot_cpu,
    emit_smooth_sparse_cc_aot_cuda,
)
from generativeqc_compiler.tensor import Program, execute


def _check_vjp_fd(
    primal: Program,
    vjp: Program,
    inputs: dict[str, np.ndarray],
    cotangents: dict[str, np.ndarray],
    h: float = 1e-6,
) -> None:
    adj = execute(vjp, {**inputs, **cotangents}).outputs
    for key, base in inputs.items():
        fd = np.zeros_like(base)
        it = np.nditer(base, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            xp = base.copy()
            xm = base.copy()
            xp[idx] += h
            xm[idx] -= h
            out_p = execute(primal, {**inputs, key: xp}).outputs
            out_m = execute(primal, {**inputs, key: xm}).outputs
            val = 0.0
            for out_name, bar_arr in cotangents.items():
                name = out_name.removeprefix("bar_")
                val += float(np.sum(bar_arr * (out_p[name] - out_m[name])))
            fd[idx] = val / (2.0 * h)
            it.iternext()
        np.testing.assert_allclose(adj[f"bar_{key}"], fd, atol=1e-8, rtol=1e-8)


def test_sparse_cc_pair_kernels_and_vjps_fd() -> None:
    rng = np.random.default_rng(3605)
    n_aux, n_occ, n_p, n_q = 6, 3, 5, 4

    # 1. pair_x_block
    b_ov_q = rng.normal(size=(n_aux, n_p))
    t_c = rng.normal(scale=0.1, size=(n_p, n_p))
    p1 = build_sparse_cc_pair_x_block_program(n_aux, n_p)
    v1 = build_sparse_cc_pair_x_block_vjp_program(n_aux, n_p)
    o1 = execute(p1, {"b_ov_q": b_ov_q, "t_c": t_c}).outputs
    u_c = 2.0 * t_c - t_c.T
    np.testing.assert_allclose(o1["x_dir"], b_ov_q @ u_c.T, atol=1e-13)
    np.testing.assert_allclose(o1["x_rev"], b_ov_q @ u_c, atol=1e-13)
    _check_vjp_fd(
        p1,
        v1,
        {"b_ov_q": b_ov_q, "t_c": t_c},
        {
            "bar_x_dir": rng.normal(size=(n_aux, n_p)),
            "bar_x_rev": rng.normal(size=(n_aux, n_p)),
        },
    )

    # 2. pair_dress_bvv
    b_vv0 = rng.normal(size=(n_aux, n_p, n_p))
    t1_q = rng.normal(scale=0.1, size=(n_occ, n_p))
    b_ov_kq = rng.normal(size=(n_aux, n_occ, n_p))
    p2 = build_sparse_cc_pair_dress_bvv_program(n_aux, n_occ, n_p)
    v2 = build_sparse_cc_pair_dress_bvv_vjp_program(n_aux, n_occ, n_p)
    o2 = execute(p2, {"b_vv0": b_vv0, "t1_q": t1_q, "b_ov_q": b_ov_kq}).outputs
    np.testing.assert_allclose(
        o2["bt_vv"], b_vv0 - np.einsum("ka,pkb->pab", t1_q, b_ov_kq), atol=1e-13
    )
    _check_vjp_fd(
        p2,
        v2,
        {"b_vv0": b_vv0, "t1_q": t1_q, "b_ov_q": b_ov_kq},
        {"bar_bt_vv": rng.normal(size=(n_aux, n_p, n_p))},
    )

    # 3. pair_pp_ladder
    p3 = build_sparse_cc_pair_pp_ladder_program(n_aux, n_p)
    v3 = build_sparse_cc_pair_pp_ladder_vjp_program(n_aux, n_p)
    o3 = execute(p3, {"bt_vv": b_vv0, "t2": t_c}).outputs
    np.testing.assert_allclose(
        o3["r_pp"], np.einsum("pac,cd,pbd->ab", b_vv0, t_c, b_vv0), atol=1e-13
    )
    _check_vjp_fd(
        p3,
        v3,
        {"bt_vv": b_vv0, "t2": t_c},
        {"bar_r_pp": rng.normal(size=(n_p, n_p))},
    )

    # 4. pair_r1_dress
    bt_vv_pi = rng.normal(size=(n_aux, n_p, n_q))
    p4 = build_sparse_cc_pair_r1_dress_program(n_aux, n_p, n_q)
    v4 = build_sparse_cc_pair_r1_dress_vjp_program(n_aux, n_p, n_q)
    o4 = execute(p4, {"x_pno": b_ov_q, "bt_vv_pi": bt_vv_pi}).outputs
    np.testing.assert_allclose(
        o4["r1_i"], np.einsum("pb,pbu->u", b_ov_q, bt_vv_pi), atol=1e-13
    )
    _check_vjp_fd(
        p4,
        v4,
        {"x_pno": b_ov_q, "bt_vv_pi": bt_vv_pi},
        {"bar_r1_i": rng.normal(size=(n_q,))},
    )

    # 5. pair_coulomb_ring
    xa_q = rng.normal(size=(n_aux, n_p))
    xb_q = rng.normal(size=(n_aux, n_p))
    bvo_q = rng.normal(size=(n_aux, n_p))
    p5 = build_sparse_cc_pair_coulomb_ring_program(n_aux, n_p)
    v5 = build_sparse_cc_pair_coulomb_ring_vjp_program(n_aux, n_p)
    o5 = execute(p5, {"xa_q": xa_q, "xb_q": xb_q, "bvo_q": bvo_q}).outputs
    np.testing.assert_allclose(o5["h_coul"], xa_q.T @ (bvo_q + 0.5 * xb_q), atol=1e-13)
    _check_vjp_fd(
        p5,
        v5,
        {"xa_q": xa_q, "xb_q": xb_q, "bvo_q": bvo_q},
        {"bar_h_coul": rng.normal(size=(n_p, n_p))},
    )

    # 6. pair_transfer_contract
    s_pq = rng.normal(size=(n_p, n_q))
    m_q = rng.normal(size=(n_q, n_q))
    p6 = build_sparse_cc_pair_transfer_contract_program(n_p, n_q)
    v6 = build_sparse_cc_pair_transfer_contract_vjp_program(n_p, n_q)
    o6 = execute(p6, {"s_pq": s_pq, "m_q": m_q}).outputs
    np.testing.assert_allclose(o6["y_p"], s_pq @ m_q @ s_pq.T, atol=1e-13)
    _check_vjp_fd(
        p6,
        v6,
        {"s_pq": s_pq, "m_q": m_q},
        {"bar_y_p": rng.normal(size=(n_p, n_p))},
    )

    # 7. pair_fvv_update
    x_q = rng.normal(size=(n_aux, n_q))
    s_qp = rng.normal(size=(n_q, n_p))
    b_ov_kp = rng.normal(size=(n_aux, n_p))
    p7 = build_sparse_cc_pair_fvv_update_program(n_aux, n_p, n_q)
    v7 = build_sparse_cc_pair_fvv_update_vjp_program(n_aux, n_p, n_q)
    o7 = execute(p7, {"x_q": x_q, "s_qp": s_qp, "b_ov_kp": b_ov_kp}).outputs
    np.testing.assert_allclose(o7["dfvv_p"], -(x_q @ s_qp).T @ b_ov_kp, atol=1e-13)
    _check_vjp_fd(
        p7,
        v7,
        {"x_q": x_q, "s_qp": s_qp, "b_ov_kp": b_ov_kp},
        {"bar_dfvv_p": rng.normal(size=(n_p, n_p))},
    )

    # 8. pair_exchange_ring
    t_q = rng.normal(scale=0.1, size=(n_q, n_q))
    w1_qp = rng.normal(size=(n_q, n_p))
    w2_qp = rng.normal(size=(n_q, n_p))
    p8 = build_sparse_cc_pair_exchange_ring_program(n_p, n_q)
    v8 = build_sparse_cc_pair_exchange_ring_vjp_program(n_p, n_q)
    o8 = execute(p8, {"s_pq": s_pq, "t_q": t_q, "w1_qp": w1_qp, "w2_qp": w2_qp}).outputs
    u_q = 2.0 * t_q - t_q.T
    np.testing.assert_allclose(
        o8["h_ij"], s_pq @ (u_q @ w1_qp - t_q @ w2_qp), atol=1e-13
    )
    np.testing.assert_allclose(o8["h_ji"], -(s_pq @ (t_q.T @ w2_qp)), atol=1e-13)
    _check_vjp_fd(
        p8,
        v8,
        {"s_pq": s_pq, "t_q": t_q, "w1_qp": w1_qp, "w2_qp": w2_qp},
        {
            "bar_h_ij": rng.normal(size=(n_p, n_p)),
            "bar_h_ji": rng.normal(size=(n_p, n_p)),
        },
    )


def test_smooth_sparse_cc_aot_cpu_and_cuda_emission() -> None:
    cpu_src = emit_smooth_sparse_cc_aot_cpu()
    cuda_src = emit_smooth_sparse_cc_aot_cuda()
    for base in (
        "sparse_cc_pair_x_block",
        "sparse_cc_pair_dress_bvv",
        "sparse_cc_pair_pp_ladder",
        "sparse_cc_pair_r1_dress",
        "sparse_cc_pair_coulomb_ring",
        "sparse_cc_pair_transfer_contract",
        "sparse_cc_pair_fvv_update",
        "sparse_cc_pair_exchange_ring",
    ):
        assert f"run_{base}_cpu" in cpu_src
        assert f"run_{base}_vjp_cpu" in cpu_src
        assert f"run_{base}_cuda" in cuda_src
        assert f"run_{base}_vjp_cuda" in cuda_src
