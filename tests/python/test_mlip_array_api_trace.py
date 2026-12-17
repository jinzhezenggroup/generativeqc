"""End-to-end tests for the Array API -> TensorIR -> Dynamic CPU/WASM MLIP pipeline."""

from __future__ import annotations

import ctypes
import hashlib
import typing
from pathlib import Path

import numpy as np
import pytest
from generativeqc.mlip.array_api_trace import (
    ArrayApiTracer,
    build_energy_and_forces_program,
)
from generativeqc.mlip.dpa4_wasm import (
    LoadedDpa4Model,
    _build_molecular_bridge_cpp,
    _write_weight_shards,
)
from generativeqc_compiler.common.cuda_target import cuda_target_info
from generativeqc_compiler.tensor import execute
from generativeqc_compiler.tensor.cpu_resident_dynamic_emit import (
    pack_cpu_resident_dynamic_bundle,
)
from generativeqc_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda

ROOT = Path(__file__).resolve().parents[2]
TARGET = cuda_target_info("sm_80")
SCHED = TensorSchedule(views=True, fuse=True, direct_gemm=True)


def _trace_toy_pair_gnn(
    *,
    rcut: float = 5.0,
    n_tr: int = 7,
    e_tr: int = 13,
) -> tuple[typing.Any, dict[str, np.ndarray]]:
    """Trace a charge/spin-conditioned Array-API pair potential through ArrayApiTracer."""
    rng = np.random.default_rng(12345)
    type_emb_np = (rng.standard_normal((4, 6)) * 0.4).astype(np.float32)
    chg_emb_np = (rng.standard_normal((20, 6)) * 0.25).astype(np.float32)
    spin_emb_np = (rng.standard_normal((10, 6)) * 0.25).astype(np.float32)
    w_edge_np = (rng.standard_normal((13, 8)) * 0.35).astype(np.float32)
    w_node_np = (rng.standard_normal((14, 1)) * 0.4).astype(np.float32)
    bias_e_np = np.array([-13.6, -1029.0, -1480.0, -2040.0], dtype=np.float64)

    tracer = ArrayApiTracer(weight_min_elements=1)
    coords = tracer.register_input(
        "coords", (n_tr, 3), dtype="float32", differentiable=True
    )
    atype = tracer.register_input("atype", (n_tr,), dtype="int64")
    src_idx = tracer.register_input("src_idx", (e_tr,), dtype="int64")
    dst_idx = tracer.register_input("dst_idx", (e_tr,), dtype="int64")
    edge_mask = tracer.register_input("edge_mask", (e_tr,), dtype="bool")
    charge_idx = tracer.register_input("charge_idx", (1,), dtype="int64")
    spin_idx = tracer.register_input("spin_idx", (1,), dtype="int64")

    with tracer.activate():
        # Verify __array_namespace__ returns the active ArrayApiTracer.
        assert coords.__array_namespace__() is tracer
        assert coords.device == "cpu"

        type_emb = tracer.asarray(type_emb_np, dtype="float32")
        chg_emb = tracer.asarray(chg_emb_np, dtype="float32")
        spin_emb = tracer.asarray(spin_emb_np, dtype="float32")
        w_edge = tracer.asarray(w_edge_np, dtype="float32")
        w_node = tracer.asarray(w_node_np, dtype="float32")
        bias_e = tracer.asarray(bias_e_np, dtype="float64")

        # Node embeddings conditioned on (charge, spin)
        cond = tracer.add(
            tracer.take(chg_emb, charge_idx, axis=0),
            tracer.take(spin_emb, spin_idx, axis=0),
        )  # (1, 6)
        h0 = tracer.add(tracer.take(type_emb, atype, axis=0), cond)  # (N, 6)

        # Edge geometry + C2 smooth cutoff envelope
        edge_vec = tracer.subtract(
            tracer.take(coords, src_idx, axis=0),
            tracer.take(coords, dst_idx, axis=0),
        )  # (E, 3)
        r2 = tracer.sum(tracer.multiply(edge_vec, edge_vec), axis=-1)
        r = tracer.sqrt(tracer.add(r2, 1.0e-8))  # (E,)
        u = tracer.clip(tracer.divide(r, float(rcut)), 0.0, 1.0)
        one_minus_u = tracer.subtract(1.0, u)
        env = tracer.multiply(
            tracer.multiply(one_minus_u, one_minus_u),
            one_minus_u,
        )  # (E,)
        env = tracer.multiply(env, tracer.astype(edge_mask, "float32"))

        # Deferred int64 gather composition: type_emb[atype[src_idx]]
        src_atype = tracer.take(atype, src_idx, axis=0)
        src_t = tracer.take(type_emb, src_atype, axis=0)  # (E, 6)
        dst_t = tracer.take(h0, dst_idx, axis=0)  # (E, 6)
        edge_in = tracer.concat(
            (tracer.reshape(r, (e_tr, 1)), src_t, dst_t), axis=-1
        )  # (E, 13)
        msg = tracer.multiply(
            tracer.tanh(tracer.matmul(edge_in, w_edge)),
            tracer.reshape(env, (e_tr, 1)),
        )  # (E, 8)
        agg = tracer.scatter_add(
            tracer.zeros((n_tr, 8), dtype="float32"), dst_idx, msg, axis=0
        )  # (N, 8)
        node_feat = tracer.concat((h0, agg), axis=-1)  # (N, 14)
        e_atom = tracer.reshape(tracer.matmul(node_feat, w_node), (n_tr,))
        e_bias = tracer.take(bias_e, atype, axis=0)
        total_energy = tracer.sum(
            tracer.add(tracer.astype(e_atom, "float64"), e_bias), axis=0
        )

    traced = build_energy_and_forces_program(
        total_energy,
        coords_name="coords",
        weight_feeds=tracer.weights,
        dynamic_axes={
            "coords": {0: "N"},
            "atype": {0: "N"},
            "src_idx": {0: "E"},
            "dst_idx": {0: "E"},
            "edge_mask": {0: "E"},
        },
        symbol_order=("N", "E"),
    )
    return traced, {
        "type_emb": type_emb_np,
        "chg_emb": chg_emb_np,
        "spin_emb": spin_emb_np,
        "w_edge": w_edge_np,
        "w_node": w_node_np,
        "bias_e": bias_e_np,
    }


@pytest.mark.parametrize("weight_storage_dtype", ("float32", "float16"))
def test_array_api_mlip_bridge_forces_and_charge_spin_states(
    tmp_path: Path, required_native_cxx: typing.Any, weight_storage_dtype: str
) -> None:
    """Compile a traced Array-API MLIP + mlip_eval bridge and check FD force & charge/spin parity."""
    traced, _ = _trace_toy_pair_gnn(rcut=5.0)
    plan = plan_cuda(traced.program, TARGET, schedule=SCHED)
    bundle = pack_cpu_resident_dynamic_bundle(
        plan,
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        weight_storage_dtype=weight_storage_dtype,
        prefix="gqc_",
    )
    loaded = LoadedDpa4Model(
        architecture="dpa4",
        dp_model=None,
        type_map=("H", "C", "N", "O"),
        rcut=5.0,
        charge_offset=10,
        max_charge_bin=19,
        max_spin_bin=9,
    )
    bridge_cpp = _build_molecular_bridge_cpp(loaded, bundle.manifest, prefix="gqc_")
    cpp_path = tmp_path / f"toy_mlip_{weight_storage_dtype}.cpp"
    cpp_path.write_text(bundle.cpp_source + "\n" + bridge_cpp, encoding="utf-8")

    so = required_native_cxx.build_shared(
        [cpp_path],
        tmp_path / f"toy_mlip_{weight_storage_dtype}.so",
        compile_args=["-std=c++17", "-O2", "-I", str(ROOT / "src" / "tensor")],
    )
    lib = ctypes.CDLL(str(so))
    lib.mlip_create.restype = ctypes.c_void_p
    lib.mlip_destroy.argtypes = [ctypes.c_void_p]
    lib.mlip_weights_bytes.restype = ctypes.c_size_t
    lib.mlip_load_weights.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.mlip_load_weights.restype = ctypes.c_int
    lib.mlip_rcut_angstrom.restype = ctypes.c_double
    lib.mlip_supports_atomic_number.argtypes = [ctypes.c_int]
    lib.mlip_supports_atomic_number.restype = ctypes.c_int
    lib.mlip_eval.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.mlip_eval.restype = ctypes.c_int

    assert lib.mlip_rcut_angstrom() == pytest.approx(5.0)
    assert lib.mlip_supports_atomic_number(8) == 1
    assert lib.mlip_supports_atomic_number(26) == 0  # Fe not in toy type_map

    ctx = lib.mlip_create()
    try:
        blob = bundle.weights_blob
        assert lib.mlip_weights_bytes() == len(blob)
        buf = (ctypes.c_ubyte * len(blob)).from_buffer_copy(blob)
        assert lib.mlip_load_weights(ctx, buf, len(blob)) == 0

        def run_eval(
            coords: np.ndarray, zs: list[int], charge: float, mult: float
        ) -> tuple[float, np.ndarray]:
            c_arr = np.ascontiguousarray(coords, dtype=np.float64)
            z_arr = np.ascontiguousarray(zs, dtype=np.int32)
            e_out = ctypes.c_double(0.0)
            f_out = np.zeros_like(c_arr)
            rc = lib.mlip_eval(
                ctx,
                len(zs),
                c_arr.ctypes.data,
                z_arr.ctypes.data,
                float(charge),
                float(mult),
                ctypes.byref(e_out),
                f_out.ctypes.data,
            )
            assert rc == 0
            return float(e_out.value), f_out

        # 1. Isolated atom (N=1, E=0) succeeds with zero forces.
        e_o, f_o = run_eval(np.array([[0.0, 0.0, 0.0]]), [8], 0.0, 3.0)
        assert np.isfinite(e_o)
        np.testing.assert_array_equal(f_o, np.zeros((1, 3)))

        # 2. Unsupported element returns error -10 cleanly.
        c_fe = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        z_fe = np.array([26], dtype=np.int32)
        e_tmp = ctypes.c_double(0.0)
        assert (
            lib.mlip_eval(
                ctx,
                1,
                c_fe.ctypes.data,
                z_fe.ctypes.data,
                0.0,
                1.0,
                ctypes.byref(e_tmp),
                None,
            )
            == -10
        )

        # 3. H2O conservative analytic forces match central finite differences.
        h2o = np.array([[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.76, 0.59, 0.0]])
        e_singlet, f_ad = run_eval(h2o, [8, 1, 1], 0.0, 1.0)
        # Charge/spin conditioning changes energy cleanly.
        e_cation, _ = run_eval(h2o, [8, 1, 1], 1.0, 2.0)
        assert abs(e_singlet - e_cation) > 1e-3

        h = 1e-3
        f_fd = np.zeros_like(h2o)
        for i in range(3):
            for k in range(3):
                p = h2o.copy()
                m = h2o.copy()
                p[i, k] += h
                m[i, k] -= h
                ep, _ = run_eval(p, [8, 1, 1], 0.0, 1.0)
                em, _ = run_eval(m, [8, 1, 1], 0.0, 1.0)
                f_fd[i, k] = -(ep - em) / (2.0 * h)
        np.testing.assert_allclose(f_ad, f_fd, rtol=2e-3, atol=2e-3)
        # Force sum (translational invariance) vanishes to float32 precision.
        np.testing.assert_allclose(f_ad.sum(axis=0), np.zeros(3), atol=1e-5)
    finally:
        lib.mlip_destroy(ctx)


def test_weight_sharding_preserves_bytes_and_sha256(tmp_path: Path) -> None:
    """Verify multi-shard binary splitting preserves exact bytes and per-shard SHA-256."""
    payload = bytes((i * 37) % 256 for i in range(2500))
    shards_meta, paths = _write_weight_shards(tmp_path, payload, shard_bytes=1000)
    assert len(shards_meta) == 3
    assert [m["file"] for m in shards_meta] == [
        "weights-000.bin",
        "weights-001.bin",
        "weights-002.bin",
    ]
    reassembled = b"".join(p.read_bytes() for p in paths)
    assert reassembled == payload
    for meta, path in zip(shards_meta, paths, strict=True):
        data = path.read_bytes()
        assert len(data) == meta["bytes"]
        assert hashlib.sha256(data).hexdigest() == meta["sha256"]


def test_const_int64_wigner_monomial_take_along_axis() -> None:
    """Verify constant int64 shape/indexing ops and 1-varying-axis take_along_axis (Wigner-D l>=3)."""
    from generativeqc_compiler.array_api import SymbolicArray

    e_tr = 5
    # Exponents table mimicking Wigner-D l=3 monomials: shape (M=4, 4) with powers in {0, 1, 2, 3}.
    exponents_np = np.array(
        [
            [3, 0, 0, 0],
            [2, 1, 0, 0],
            [1, 0, 2, 0],
            [0, 1, 1, 1],
        ],
        dtype=np.int64,
    )
    coeffs_np = np.array([0.7, -0.4, 0.25, 0.9], dtype=np.float32)

    orig_getitem = SymbolicArray.__getitem__
    tracer = ArrayApiTracer(weight_min_elements=1)
    coords = tracer.register_input(
        "coords", (e_tr, 4), dtype="float32", differentiable=True
    )

    with tracer.activate():
        exp_t = tracer.asarray(exponents_np, dtype="int64")
        # Exercise constant int64 permute_dims, __getitem__ with None, expand_dims, squeeze, broadcast_to.
        exp_t = tracer.permute_dims(exp_t, (1, 0))  # (4, M)
        exp_t = tracer.squeeze(tracer.expand_dims(exp_t, axis=0), axis=0)  # (4, M)
        gather_idx = tracer.broadcast_to(exp_t[:, :, None], (4, 4, e_tr))

        # Powers tensor (4, 4, E): [1, x, x^2, x^3] along axis=1 for each of the 4 components.
        x = tracer.permute_dims(coords, (1, 0))  # (4, E)
        ones = tracer.ones((4, e_tr), dtype="float32")
        x2 = tracer.multiply(x, x)
        x3 = tracer.multiply(x2, x)
        powers = tracer.stack((ones, x, x2, x3), axis=1)  # (4, 4, E)

        picked = tracer.take_along_axis(powers, gather_idx, axis=1)  # (4, M, E)
        monomials = tracer.multiply(
            tracer.multiply(picked[0], picked[1]),
            tracer.multiply(picked[2], picked[3]),
        )  # (M, E)
        coeffs = tracer.reshape(tracer.asarray(coeffs_np, dtype="float32"), (4, 1))
        energy = tracer.sum(
            tracer.astype(tracer.multiply(monomials, coeffs), "float64")
        )

    assert SymbolicArray.__getitem__ is orig_getitem

    traced = build_energy_and_forces_program(
        energy,
        coords_name="coords",
        weight_feeds=tracer.weights,
        dynamic_axes={"coords": {0: "E"}},
        symbol_order=("E",),
    )

    rng = np.random.default_rng(2026)
    coords_np = rng.uniform(-0.8, 0.8, size=(e_tr, 4)).astype(np.float32)
    feeds: dict[str, np.ndarray] = {"coords": coords_np, **traced.weight_feeds}
    out = execute(traced.program, feeds).outputs

    def _ref_energy(c: np.ndarray) -> float:
        x_np = c.T.astype(np.float64)
        p_np = np.stack([np.ones_like(x_np), x_np, x_np**2, x_np**3], axis=1)
        idx_np = np.broadcast_to(exponents_np.T[:, :, None], (4, 4, e_tr))
        picked_np = np.take_along_axis(p_np, idx_np, axis=1)
        mono_np = np.prod(picked_np, axis=0)
        return float(np.sum(mono_np * coeffs_np[:, None].astype(np.float64)))

    ref_e = _ref_energy(coords_np)
    assert float(out["energy"]) == pytest.approx(ref_e, rel=1e-5, abs=1e-6)

    # Verify analytic conservative forces F = -dE/dR against central finite differences.
    h = 1e-4
    ref_f = np.zeros_like(coords_np, dtype=np.float64)
    for i in range(e_tr):
        for j in range(4):
            p = coords_np.astype(np.float64)
            m = coords_np.astype(np.float64)
            p[i, j] += h
            m[i, j] -= h
            ref_f[i, j] = -(_ref_energy(p) - _ref_energy(m)) / (2.0 * h)
    np.testing.assert_allclose(out["forces"], ref_f, rtol=1e-4, atol=1e-5)


def test_const_int64_rank0_and_take_along_axis_broadcast() -> None:
    """Verify rank-0 constant int64 shapes and non-target broadcasting in take_along_axis."""
    tracer = ArrayApiTracer(weight_min_elements=1)
    arr = tracer.register_input("arr", (3, 4, 1), dtype="float32", differentiable=False)

    with tracer.activate():
        # Rank-0 preservation across squeeze and scalar integer indexing.
        one_el = tracer.asarray([2], dtype="int64")
        sq = tracer.squeeze(one_el, axis=0)
        assert sq.shape == ()
        assert tracer.expand_dims(sq, axis=0).shape == (1,)
        indexed = one_el[0]
        assert indexed.shape == ()
        assert tracer.expand_dims(indexed, axis=0).shape == (1,)

        # Non-target broadcast: arr (3, 4, 1) with indices (3, 2, 5) along axis=1 -> (3, 2, 5).
        idx_base = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
        idx_np = np.broadcast_to(idx_base[:, :, None], (3, 2, 5))
        gathered = tracer.take_along_axis(
            arr, tracer.asarray(idx_np, dtype="int64"), axis=1
        )
        assert gathered.shape == (3, 2, 5)
        total = tracer.sum(tracer.astype(gathered, "float64"))

    from generativeqc_compiler.tensor import Program

    prog = Program({"total": total.node})
    arr_np = np.arange(12, dtype=np.float32).reshape(3, 4, 1)
    out = execute(prog, {"arr": arr_np, **tracer.weights}).outputs["total"]
    expected = float(
        np.sum(np.take_along_axis(arr_np, idx_np, axis=1).astype(np.float64))
    )
    assert float(out) == pytest.approx(expected, rel=1e-6, abs=1e-6)
