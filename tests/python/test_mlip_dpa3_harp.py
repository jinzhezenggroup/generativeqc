"""Tests for DPA3 (se_repflow / HARP) Array API -> TensorIR -> C++/WebGPU MLIP export."""

from __future__ import annotations

import ctypes
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from generative_compiler.common.paths import asset_path as compiler_asset_path
from generative_compiler.mlip.wasm_export import export_traced_mlip_bundle
from generativeqc.mlip import (
    load_dpa3_dpmodel,
    trace_dpa3_model,
)

ROOT = Path(__file__).resolve().parents[2]


def _make_tiny_dpa3_config() -> dict:
    """Build a compact 2-layer DPA3 config matching HARP's exact architectural features."""
    return {
        "type_map": ["H", "C", "N", "O"],
        "descriptor": {
            "type": "dpa3",
            "repflow": {
                "n_dim": 16,
                "e_dim": 16,
                "a_dim": 16,
                "nlayers": 2,
                "e_rcut": 6.0,
                "e_rcut_smth": 5.3,
                "e_sel": 6,
                "a_rcut": 4.5,
                "a_rcut_smth": 4.0,
                "a_sel": 4,
                "axis_neuron": 4,
                "fix_stat_std": 0.3,
                "a_compress_rate": 1,
                "a_compress_e_rate": 2,
                "a_compress_use_split": True,
                "update_angle": True,
                "smooth_edge_update": True,
                "edge_init_use_dist": True,
                "use_dynamic_sel": False,
                "sel_reduce_factor": 10.0,
                "use_exp_switch": True,
                "update_style": "res_residual",
                "update_residual": 0.1,
                "update_residual_init": "const",
            },
            "activation_function": "silut:10.0",
            "use_tebd_bias": False,
            "add_chg_spin_ebd": True,
            "precision": "float32",
            "concat_output_tebd": False,
        },
        "fitting_net": {
            "neuron": [16, 16],
            "numb_fparam": 2,
            "default_fparam": [0.0, 1.0],
            "resnet_dt": True,
            "seed": 1,
            "precision": "float32",
            "activation_function": "silut:10.0",
        },
    }


def test_dpa3_harp_trace_export_and_native_parity(tmp_path: Path) -> None:
    """Trace a DPA3 (HARP-style) model, emit C++17 + WebGPU WGSL, and verify E/F parity."""
    dpmodel_model = pytest.importorskip("deepmd.dpmodel.model.model")
    dpmodel_ser = pytest.importorskip("deepmd.dpmodel.utils.serialization")
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("C++ compiler unavailable")

    model = dpmodel_model.get_model(_make_tiny_dpa3_config())
    # Populate realistic non-zero out_bias and non-unit out_std (matching HARP)
    # to ensure apply_out_stat adds out_bias without scaling by out_std.
    model.atomic_model.out_bias = np.array(
        [[[-15.0], [-1033.0], [-1487.0], [-2044.0]]], dtype=np.float64
    )
    model.atomic_model.out_std = np.full((1, 4, 1), 1.89, dtype=np.float64)
    dp_path = tmp_path / "tiny_harp.dp"
    dpmodel_ser.save_dp_model(str(dp_path), {"model": model.serialize()})

    loaded = load_dpa3_dpmodel(dp_path)
    assert loaded.architecture == "dpa3"
    assert loaded.e_sel == 6
    assert loaded.a_sel == 4
    assert loaded.numb_fparam == 2

    traced = trace_dpa3_model(loaded, trace_n_atoms=7)
    assert traced.symbol_order == ("N", "E", "A")
    assert traced.dynamic_axes["edge_i"] == {0: "E"}
    assert traced.dynamic_axes["angle_n"] == {0: "A"}

    out_dir = tmp_path / "bundle"
    artifact = export_traced_mlip_bundle(
        traced,
        loaded,
        out_dir,
        model_id="tiny_harp",
        display_name="Tiny HARP",
        weight_storage_dtype="float32",
        export_webgpu=True,
        export_hvp=True,
        source_repo="jinzhezenggroup/HARP",
        license_id="LGPL-3.0-or-later",
    )

    manifest = artifact.manifest
    assert manifest["architecture"] == "dpa3"
    assert manifest["neighbor_layout"] == "dpa3_sparse_nea"
    assert manifest["checkpointed"] is True
    assert manifest["e_sel"] == 6
    assert manifest["a_sel"] == 4
    assert manifest["numb_fparam"] == 2
    assert artifact.webgpu_plan_path is not None and artifact.webgpu_plan_path.is_file()
    assert artifact.webgpu_wgsl_path is not None and artifact.webgpu_wgsl_path.is_file()
    assert artifact.hvp_cpp_path is not None and artifact.hvp_cpp_path.is_file()
    assert (
        artifact.hvp_webgpu_plan_path is not None
        and artifact.hvp_webgpu_plan_path.is_file()
    )
    assert (
        artifact.hvp_webgpu_wgsl_path is not None
        and artifact.hvp_webgpu_wgsl_path.is_file()
    )
    assert manifest["hvp"]["format"] == "gqc-mlip-hvp-v1"
    assert manifest["hvp"]["webgpu"]["plan_file"] == "hvp_webgpu_plan.json"

    plan = json.loads(artifact.webgpu_plan_path.read_text(encoding="utf-8"))
    assert plan["symbols"] == ["N", "E", "A"]
    assert "edge_i" in plan["inputs"]
    assert "edge_j" in plan["inputs"]
    assert "edge_mask" in plan["inputs"]
    assert "angle_n" in plan["inputs"]
    assert "angle_eij" in plan["inputs"]
    assert "angle_eik" in plan["inputs"]
    assert "angle_mask" in plan["inputs"]
    assert "fparam" in plan["inputs"]
    assert "charge_idx" in plan["inputs"]
    assert "spin_idx" in plan["inputs"]

    hvp_plan = json.loads(artifact.hvp_webgpu_plan_path.read_text(encoding="utf-8"))
    assert hvp_plan["symbols"] == ["N", "E", "A"]
    assert "d_coords" in hvp_plan["inputs"]
    assert "hvp" in hvp_plan["outputs"]
    assert hvp_plan["weights_blob_bytes"] == plan["weights_blob_bytes"]

    # Compile BOTH E/F and HVP dynamic C++17 bundles into one shared library (verifying
    # zero symbol collisions and exact shared weights.bin compatibility).
    so_path = tmp_path / "tiny_harp.so"
    subprocess.run(
        [
            cxx,
            "-O2",
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{compiler_asset_path('src/tensor/cpu_resident_runtime.hpp').parent}",
            str(artifact.cpp_path),
            str(artifact.hvp_cpp_path),
            "-o",
            str(so_path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.mlip_create.restype = ctypes.c_void_p
    lib.mlip_destroy.argtypes = [ctypes.c_void_p]
    lib.mlip_load_weights.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.mlip_load_weights.restype = ctypes.c_int
    lib.mlip_eval.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.mlip_eval.restype = ctypes.c_int
    lib.mlip_hvp_create.restype = ctypes.c_void_p
    lib.mlip_hvp_destroy.argtypes = [ctypes.c_void_p]
    lib.mlip_hvp_weights_bytes.restype = ctypes.c_size_t
    lib.mlip_hvp_load_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.mlip_hvp_load_weights.restype = ctypes.c_int
    lib.mlip_hvp_eval.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.mlip_hvp_eval.restype = ctypes.c_int

    ctx = lib.mlip_create()
    hvp_ctx = lib.mlip_hvp_create()
    try:
        blob = b"".join(p.read_bytes() for p in artifact.weight_shard_paths)
        assert lib.mlip_load_weights(ctx, blob, len(blob)) == 0
        assert lib.mlip_hvp_weights_bytes() == len(blob)
        assert lib.mlip_hvp_load_weights(hvp_ctx, blob, len(blob)) == 0

        zmap = {"H": 1, "C": 6, "N": 7, "O": 8}
        tmap = ["H", "C", "N", "O"]
        cases = [
            (
                ["C", "H", "H", "H", "H"],
                np.array(
                    [
                        [0.0, 0.0, 0.0],
                        [0.63, 0.63, 0.63],
                        [-0.63, -0.63, 0.63],
                        [-0.63, 0.63, -0.63],
                        [0.63, -0.63, -0.63],
                    ],
                    dtype=np.float64,
                ),
                0.0,
                1.0,
            ),
            (
                ["C", "H", "H", "H", "H"],
                np.array(
                    [
                        [0.0, 0.0, 0.0],
                        [0.63, 0.63, 0.63],
                        [-0.63, -0.63, 0.63],
                        [-0.63, 0.63, -0.63],
                        [0.63, -0.63, -0.63],
                    ],
                    dtype=np.float64,
                ),
                1.0,
                2.0,
            ),
            (
                ["C", "C", "O", "N", "H", "H", "H", "H", "H"],
                np.array(
                    [
                        [0.0, 0.0, 0.0],
                        [1.4, 0.1, 0.0],
                        [2.5, -0.5, 0.2],
                        [-1.3, 0.4, 0.1],
                        [0.2, 1.1, 0.3],
                        [-0.3, -1.0, 0.4],
                        [1.5, 0.8, -0.8],
                        [2.9, 0.2, -0.5],
                        [-1.8, -0.4, -0.3],
                    ],
                    dtype=np.float64,
                ),
                0.0,
                1.0,
            ),
        ]
        for syms, coords, chg, mult in cases:
            n = len(syms)
            z_arr = np.array([zmap[s] for s in syms], dtype=np.int32)
            t_arr = np.array([[tmap.index(s) for s in syms]], dtype=np.int64)
            fp = np.array([[chg, mult]], dtype=np.float64)
            e_ref = float(
                model.call(
                    coords.reshape(1, n, 3),
                    t_arr,
                    box=None,
                    fparam=fp,
                    charge_spin=fp,
                )["energy"][0, 0]
            )
            e_out = ctypes.c_double()
            f_out = np.zeros((n, 3), dtype=np.float64)
            rc = lib.mlip_eval(
                ctx,
                n,
                coords.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                chg,
                mult,
                ctypes.byref(e_out),
                f_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            assert rc == 0
            assert abs(e_out.value - e_ref) < 1e-5
            assert np.all(np.isfinite(f_out))
            assert np.max(np.abs(f_out.sum(axis=0))) < 1e-5

        # Verify analytic HVP Hessian parity vs central FD of analytic forces on the 5-atom CH4 case.
        syms_h, coords_h, chg_h, mult_h = cases[0]
        n_h = len(syms_h)
        dof = n_h * 3
        z_h = np.array([zmap[s] for s in syms_h], dtype=np.int32)
        h_hvp = np.zeros((dof, dof), dtype=np.float64)
        for col in range(dof):
            v = np.zeros(dof, dtype=np.float64)
            v[col] = 1.0
            hv = np.zeros(dof, dtype=np.float64)
            rc = lib.mlip_hvp_eval(
                hvp_ctx,
                n_h,
                coords_h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                z_h.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                chg_h,
                mult_h,
                v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                hv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            assert rc == 0
            h_hvp[:, col] = hv
        eps = 2e-3
        h_fd = np.zeros((dof, dof), dtype=np.float64)
        e_tmp = ctypes.c_double()
        fp_arr = np.zeros(dof, dtype=np.float64)
        fm_arr = np.zeros(dof, dtype=np.float64)
        for col in range(dof):
            cp = coords_h.copy()
            cp.reshape(-1)[col] += eps
            cm = coords_h.copy()
            cm.reshape(-1)[col] -= eps
            assert (
                lib.mlip_eval(
                    ctx,
                    n_h,
                    cp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    z_h.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    chg_h,
                    mult_h,
                    ctypes.byref(e_tmp),
                    fp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
                == 0
            )
            assert (
                lib.mlip_eval(
                    ctx,
                    n_h,
                    cm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    z_h.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    chg_h,
                    mult_h,
                    ctypes.byref(e_tmp),
                    fm_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
                == 0
            )
            h_fd[:, col] = -(fp_arr - fm_arr) / (2.0 * eps)
        assert np.max(np.abs(h_hvp - h_hvp.T)) < 1e-6
        assert np.max(np.abs(h_hvp.reshape(n_h, 3, n_h, 3).sum(axis=2))) < 1e-6
        assert np.max(np.abs(h_hvp - h_fd)) < 5e-5
    finally:
        lib.mlip_hvp_destroy(hvp_ctx)
        lib.mlip_destroy(ctx)


def test_dpa3_sparse_checkpoint_matches_dense_and_reduces_arena(
    tmp_path: Path,
) -> None:
    """Verify sparse+checkpointed DPA3 matches legacy dense mode and shrinks peak arena."""
    dpmodel_model = pytest.importorskip("deepmd.dpmodel.model.model")
    dpmodel_ser = pytest.importorskip("deepmd.dpmodel.utils.serialization")
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("C++ compiler unavailable")

    model = dpmodel_model.get_model(_make_tiny_dpa3_config())
    dp_path = tmp_path / "tiny_compare.dp"
    dpmodel_ser.save_dp_model(str(dp_path), {"model": model.serialize()})
    loaded = load_dpa3_dpmodel(dp_path)

    tr_dense = trace_dpa3_model(loaded, trace_n_atoms=7, sparse_checkpoint=False)
    tr_sparse = trace_dpa3_model(loaded, trace_n_atoms=7, sparse_checkpoint=True)
    assert tr_dense.symbol_order == ("N",)
    assert tr_sparse.symbol_order == ("N", "E", "A")

    art_dense = export_traced_mlip_bundle(
        tr_dense,
        loaded,
        tmp_path / "dense",
        model_id="tiny_dense",
        weight_storage_dtype="float32",
        export_webgpu=True,
        export_hvp=False,
    )
    art_sparse = export_traced_mlip_bundle(
        tr_sparse,
        loaded,
        tmp_path / "sparse",
        model_id="tiny_sparse",
        weight_storage_dtype="float32",
        export_webgpu=True,
        export_hvp=False,
    )
    assert art_dense.manifest["neighbor_layout"] == "dpa3_nlist"
    assert art_dense.manifest["checkpointed"] is False
    assert art_sparse.manifest["neighbor_layout"] == "dpa3_sparse_nea"
    assert art_sparse.manifest["checkpointed"] is True

    # Compare peak packed work_arena bytes for a 20-atom molecule (E=40, A=60).
    assert art_dense.webgpu_plan_path is not None
    assert art_sparse.webgpu_plan_path is not None
    p_dense = json.loads(art_dense.webgpu_plan_path.read_text(encoding="utf-8"))
    p_sparse = json.loads(art_sparse.webgpu_plan_path.read_text(encoding="utf-8"))

    def _peak_words(plan: dict, sym_extents: tuple[int, ...]) -> int:
        live: list[tuple[int, int, int]] = []
        peak = 0
        for sp in plan["work_slots"]:
            ext = 1 if sp["sym_id"] < 0 else sym_extents[sp["sym_id"]]
            raw = ext * sp["words_per_unit"]
            if raw == 0:
                continue
            aligned = (raw + 3) & ~3
            live = [iv for iv in live if iv[2] >= sp["first_step"]]
            live.sort()
            cur = 0
            for b, e, _ in live:
                if b >= cur and b - cur >= aligned:
                    break
                cur = max(cur, e)
            end = cur + aligned
            peak = max(peak, end)
            live.append((cur, end, sp["last_step"]))
        return peak

    dense_words = _peak_words(p_dense, (20,))
    sparse_words = _peak_words(p_sparse, (20, 40, 60))
    assert sparse_words < dense_words, (
        f"Expected sparse+checkpointed arena ({sparse_words} words) < dense ({dense_words} words)"
    )

    # Verify exact E/F parity between compiled dense and sparse C++ shared libraries
    # including an isolated-atom (E=0, A=0) geometry to exercise zero-edge sentinels.
    def _eval_so(
        art: object, coords: np.ndarray, z_arr: np.ndarray
    ) -> tuple[float, np.ndarray]:
        so_path = art.cpp_path.with_suffix(".so")  # type: ignore[attr-defined]
        subprocess.run(
            [
                cxx,
                "-O2",
                "-std=c++17",
                "-shared",
                "-fPIC",
                f"-I{compiler_asset_path('src/tensor/cpu_resident_runtime.hpp').parent}",
                str(art.cpp_path),  # type: ignore[attr-defined]
                "-o",
                str(so_path),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(so_path))
        lib.mlip_create.restype = ctypes.c_void_p
        lib.mlip_destroy.argtypes = [ctypes.c_void_p]
        lib.mlip_load_weights.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.mlip_load_weights.restype = ctypes.c_int
        lib.mlip_eval.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.mlip_eval.restype = ctypes.c_int
        ctx = lib.mlip_create()
        try:
            blob = b"".join(p.read_bytes() for p in art.weight_shard_paths)  # type: ignore[attr-defined]
            assert lib.mlip_load_weights(ctx, blob, len(blob)) == 0
            e_out = ctypes.c_double()
            f_out = np.zeros_like(coords)
            rc = lib.mlip_eval(
                ctx,
                len(z_arr),
                coords.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                0.0,
                1.0,
                ctypes.byref(e_out),
                f_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            assert rc == 0
            return float(e_out.value), f_out
        finally:
            lib.mlip_destroy(ctx)

    for coords, z_arr in (
        (
            np.array(
                [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
                dtype=np.float64,
            ),
            np.array([8, 1, 1], dtype=np.int32),
        ),
        (
            np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float64),
            np.array([6, 8], dtype=np.int32),
        ),
    ):
        ed, fd = _eval_so(art_dense, coords, z_arr)
        es, fs = _eval_so(art_sparse, coords, z_arr)
        assert abs(es - ed) < 1e-5
        assert np.max(np.abs(fs - fd)) < 1e-5


def test_dpa3_sparse_trace_handles_nonuniform_3d_davg_and_dstd(
    tmp_path: Path,
) -> None:
    """Sparse DPA3 tracing must collapse 3D (ntypes, e_sel, 4) davg/dstd and match dense E/F."""
    dpmodel_model = pytest.importorskip("deepmd.dpmodel.model.model")
    dpmodel_ser = pytest.importorskip("deepmd.dpmodel.utils.serialization")
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("C++ compiler unavailable")

    model = dpmodel_model.get_model(_make_tiny_dpa3_config())
    repflows = model.atomic_model.descriptor.repflows
    ntypes = len(repflows["davg"])
    e_sel = int(repflows["davg"].shape[1])
    # Populate per-type, per-channel non-uniform davg/dstd repeated across e_sel slots.
    per_type_avg = np.linspace(0.05, 0.35, ntypes * 4, dtype=np.float64).reshape(
        ntypes, 1, 4
    )
    per_type_std = np.linspace(0.7, 1.5, ntypes * 4, dtype=np.float64).reshape(
        ntypes, 1, 4
    )
    repflows["davg"] = np.broadcast_to(per_type_avg, (ntypes, e_sel, 4)).copy()
    repflows["dstd"] = np.broadcast_to(per_type_std, (ntypes, e_sel, 4)).copy()

    dp_path = tmp_path / "tiny_nonuniform_stats.dp"
    dpmodel_ser.save_dp_model(str(dp_path), {"model": model.serialize()})
    loaded = load_dpa3_dpmodel(dp_path)

    tr_dense = trace_dpa3_model(loaded, trace_n_atoms=5, sparse_checkpoint=False)
    tr_sparse = trace_dpa3_model(loaded, trace_n_atoms=5, sparse_checkpoint=True)
    art_dense = export_traced_mlip_bundle(
        tr_dense,
        loaded,
        tmp_path / "dense_stats",
        model_id="tiny_dense_stats",
        weight_storage_dtype="float32",
        export_webgpu=False,
        export_hvp=False,
    )
    art_sparse = export_traced_mlip_bundle(
        tr_sparse,
        loaded,
        tmp_path / "sparse_stats",
        model_id="tiny_sparse_stats",
        weight_storage_dtype="float32",
        export_webgpu=False,
        export_hvp=False,
    )

    def _eval(
        art: object, coords: np.ndarray, z_arr: np.ndarray
    ) -> tuple[float, np.ndarray]:
        so_path = art.cpp_path.with_suffix(".so")  # type: ignore[attr-defined]
        subprocess.run(
            [
                cxx,
                "-O2",
                "-std=c++17",
                "-shared",
                "-fPIC",
                f"-I{compiler_asset_path('src/tensor/cpu_resident_runtime.hpp').parent}",
                str(art.cpp_path),  # type: ignore[attr-defined]
                "-o",
                str(so_path),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(so_path))
        lib.mlip_create.restype = ctypes.c_void_p
        lib.mlip_destroy.argtypes = [ctypes.c_void_p]
        lib.mlip_load_weights.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.mlip_load_weights.restype = ctypes.c_int
        lib.mlip_eval.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.mlip_eval.restype = ctypes.c_int
        ctx = lib.mlip_create()
        try:
            blob = b"".join(p.read_bytes() for p in art.weight_shard_paths)  # type: ignore[attr-defined]
            assert lib.mlip_load_weights(ctx, blob, len(blob)) == 0
            e_out = ctypes.c_double()
            f_out = np.zeros_like(coords)
            rc = lib.mlip_eval(
                ctx,
                len(z_arr),
                coords.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                0.0,
                1.0,
                ctypes.byref(e_out),
                f_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            assert rc == 0
            return float(e_out.value), f_out
        finally:
            lib.mlip_destroy(ctx)

    coords = np.array(
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        dtype=np.float64,
    )
    z_arr = np.array([8, 1, 1], dtype=np.int32)
    ed, fd = _eval(art_dense, coords, z_arr)
    es, fs = _eval(art_sparse, coords, z_arr)
    assert abs(es - ed) < 1e-5
    assert np.max(np.abs(fs - fd)) < 1e-5

    # Slot-varying davg must fail closed in sparse mode instead of silently slicing [:, 0, :].
    loaded.dp_model.atomic_model.descriptor.repflows["davg"][0, 1, 0] += 1.0
    with pytest.raises(ValueError, match="neighbor-slot-invariant"):
        trace_dpa3_model(loaded, trace_n_atoms=5, sparse_checkpoint=True)
