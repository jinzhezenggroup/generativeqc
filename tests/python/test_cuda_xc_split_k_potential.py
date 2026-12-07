"""Schedule contract and independent CUDA parity oracle for split-K tiled Vxc."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from generativeqc_compiler.dft.xc_contraction_cuda import (
    XcMatrixSchedule,
    emit_native_xc_matrix_schedule,
    emit_xc_potential_core,
    tiled_potential_split_k,
)

ROOT = Path(__file__).resolve().parents[2]


def test_split_k_schedule_matches_emitted_native_gate(
    tmp_path: Path, required_native_cxx: Any
) -> None:
    """Python and emitted C++ split-K policies agree across all boundary cases."""
    header = emit_native_xc_matrix_schedule(XcMatrixSchedule(16))
    start = header.index("inline I tiled_potential_split_k(")
    end = header.index("}", start) + 1
    gate_fn = header[start:end]
    unit = tmp_path / "split_k_gate.cpp"
    unit.write_text(
        "#include <cstdint>\n#include <iostream>\nusing I = long long;\n"
        + gate_fn
        + "\nint main() {\n"
        "  I pairs, count; int acc;\n"
        "  while (std::cin >> pairs >> count >> acc)\n"
        "    std::cout << tiled_potential_split_k(pairs, count, acc != 0) << '\\n';\n"
        "}\n"
    )
    exe = required_native_cxx.build_executable(
        [unit], tmp_path / "split_k_gate", compile_args=("-std=c++20",)
    )
    cases = [
        (0, 1024, 1),
        (1, 63, 1),
        (1, 64, 1),
        (1, 16384, 1),
        (10, 1024, 1),
        (10, 1024, 0),
        (28, 1024, 1),
        (28, 16384, 1),
        (255, 16384, 1),
        (256, 16384, 1),
        (512, 16384, 1),
    ]
    res = subprocess.run(
        [str(exe)],
        input="".join(f"{p} {c} {a}\n" for p, c, a in cases),
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    actual = list(map(int, res.stdout.split()))
    expected = [
        tiled_potential_split_k(p, c, tile=16, accumulate=bool(a)) for p, c, a in cases
    ]
    assert actual == expected
    assert tiled_potential_split_k(28, 1024, accumulate=True) == 14
    assert tiled_potential_split_k(28, 1024, accumulate=False) == 1
    assert tiled_potential_split_k(256, 16384, accumulate=True) == 1
    assert tiled_potential_split_k(1, 16384, accumulate=True) == 32


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_DFT_CUDA_TEST") != "1",
    reason="requires an explicitly Slurm-allocated GPU",
)
@pytest.mark.parametrize("spins", (1, 2))
@pytest.mark.parametrize("n,count", ((37, 129), (122, 1025), (60, 4097)))
def test_split_k_tiled_potential_matches_numpy_einsum_oracle(
    tmp_path: Path, spins: int, n: int, count: int
) -> None:
    """Split-K tiled_potential<double> matches independent FP64 AO^T W + W^T AO."""
    assert os.environ.get("SLURM_JOB_ID")
    cupy = pytest.importorskip("cupy")
    compiler = shutil.which("nvcc")
    cache = shutil.which("sccache") or shutil.which("ccache")
    assert compiler and cache
    subprocess.run([cache, "--version"], check=True, capture_output=True)

    probe = tmp_path / "split_k_probe.cu"
    probe.write_text(
        "#include <cuda_runtime.h>\n"
        "#include <cmath>\n"
        "#include <cstddef>\n"
        "#include <type_traits>\n"
        "using I = long long;\n"
        "__device__ double finite(double value, int* error, int code) {\n"
        "  if (!isfinite(value)) atomicExch(error, code);\n"
        "  return value;\n"
        "}\n"
        + emit_xc_potential_core(XcMatrixSchedule(16))
        + r"""
extern "C" int run_split_k_potential(
    const double* ao, const double* work, long long n, long long count,
    long long spins, long long split_k, double* potential, int* error,
    const size_t* ao_ids, long long full_n, cudaStream_t stream) {
  const long long tiles = (n + 15) / 16;
  const long long tile_pairs = tiles * (tiles + 1) / 2;
  tiled_potential<double>
      <<<dim3(tile_pairs, split_k, spins), dim3(16, 16), 0, stream>>>(
          ao, work, n, count, 1, nullptr, potential, nullptr, true, error,
          ao_ids, full_n);
  auto err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  if (split_k > 1) {
    const long long total = spins * n * n;
    mirror_symmetric_potential<<<(total + 255) / 256, 256, 0, stream>>>(
        potential, n, full_n, spins, ao_ids);
    err = cudaGetLastError();
  }
  return err;
}
"""
    )
    props = cupy.cuda.runtime.getDeviceProperties(0)
    arch = f"sm_{props['major']}{props['minor']}"
    lib_path = tmp_path / "split_k_probe.so"
    subprocess.run(
        [
            cache,
            compiler,
            "-O3",
            "-std=c++20",
            f"-arch={arch}",
            "-shared",
            "-Xcompiler=-fPIC",
            f"-I{ROOT / 'src'}",
            str(probe),
            "-o",
            str(lib_path),
        ],
        check=True,
        capture_output=True,
        timeout=180,
    )
    lib = ctypes.CDLL(str(lib_path))
    lib.run_split_k_potential.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_longlong,
        ctypes.c_longlong,
        ctypes.c_longlong,
        ctypes.c_longlong,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_longlong,
        ctypes.c_void_p,
    ]
    lib.run_split_k_potential.restype = ctypes.c_int

    rng = np.random.default_rng(20261207 + n + count + spins)
    ao = rng.standard_normal((count, n), dtype=np.float64)
    work = rng.standard_normal((spins, count, n), dtype=np.float64)
    prior = rng.standard_normal((spins, n, n), dtype=np.float64)
    prior = 0.5 * (prior + np.swapaxes(prior, -1, -2))

    # Independent FP64 oracle: prior + AO^T @ W + W^T @ AO (symmetric cross product).
    cross = np.einsum("pm,spn->smn", ao, work)
    expected = prior + cross + np.swapaxes(cross, -1, -2)

    d_ao = cupy.asarray(ao)
    d_work = cupy.asarray(work)
    for split_k in (1, 4, 14):
        d_pot = cupy.asarray(prior.copy())
        d_err = cupy.zeros(1, dtype=cupy.int32)
        rc = lib.run_split_k_potential(
            d_ao.data.ptr,
            d_work.data.ptr,
            n,
            count,
            spins,
            split_k,
            d_pot.data.ptr,
            d_err.data.ptr,
            0,
            n,
            cupy.cuda.Stream.null.ptr,
        )
        assert rc == 0
        cupy.cuda.Stream.null.synchronize()
        assert int(d_err.get()[0]) == 0
        actual = d_pot.get()
        np.testing.assert_array_equal(actual, np.swapaxes(actual, -1, -2))
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    # Also test an indexed active-AO subset mapped into a larger full_n matrix:
    # keep inactive transpose entries distinct (only the active submatrix is
    # symmetric) so any unintended full-matrix mirror fails immediately.
    full_n = n + 19
    ao_ids = rng.permutation(full_n)[:n].astype(np.uintp)
    full_prior = rng.standard_normal((spins, full_n, full_n), dtype=np.float64)
    idx = np.ix_(ao_ids, ao_ids)
    mapped_mask = np.zeros((full_n, full_n), dtype=bool)
    mapped_mask[idx] = True
    for s in range(spins):
        sub = full_prior[s][idx]
        full_prior[s][idx] = 0.5 * (sub + sub.T)
    full_expected = full_prior.copy()
    for s in range(spins):
        full_expected[s][idx] += cross[s] + cross[s].T
    d_ids = cupy.asarray(ao_ids)
    d_full_pot = cupy.asarray(full_prior.copy())
    d_err = cupy.zeros(1, dtype=cupy.int32)
    rc = lib.run_split_k_potential(
        d_ao.data.ptr,
        d_work.data.ptr,
        n,
        count,
        spins,
        8,
        d_full_pot.data.ptr,
        d_err.data.ptr,
        d_ids.data.ptr,
        full_n,
        cupy.cuda.Stream.null.ptr,
    )
    assert rc == 0
    cupy.cuda.Stream.null.synchronize()
    assert int(d_err.get()[0]) == 0
    full_actual = d_full_pot.get()
    for s in range(spins):
        active_actual = full_actual[s][idx]
        np.testing.assert_array_equal(active_actual, active_actual.T)
        np.testing.assert_array_equal(
            full_actual[s][~mapped_mask], full_prior[s][~mapped_mask]
        )
    np.testing.assert_allclose(full_actual, full_expected, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_DFT_CUDA_TEST") != "1",
    reason="requires an explicitly Slurm-allocated GPU",
)
@pytest.mark.parametrize("spins", (1, 2))
def test_generated_potential_meta_gga_indexed_split_k_matches_dense_oracle(
    tmp_path: Path, spins: int
) -> None:
    """Production generated_potential (work_jets=4, ao_ids, full_n>n) matches NumPy."""
    assert os.environ.get("SLURM_JOB_ID")
    cupy = pytest.importorskip("cupy")
    compiler = shutil.which("nvcc")
    cache = shutil.which("sccache") or shutil.which("ccache")
    assert compiler and cache
    subprocess.run([cache, "--version"], check=True, capture_output=True)

    # Extract the exact emitted panels + tiled kernels + production generated_potential
    # launcher from emit_native_xc_matrix_schedule so split selection, panel
    # preparation, tiled_diagonal_potential<double>, and mirror_symmetric_potential
    # are all exercised end-to-end.
    full_header = emit_native_xc_matrix_schedule(XcMatrixSchedule(16))
    panels_start = full_header.index("__device__ void compact_potential_panels_body(")
    tiled_start = full_header.index("template <bool Mixed, bool ActiveRowsOnly")
    pot_end = full_header.index("// This adapter only supplies semantic operands")
    # Slice the panel helpers + tiled potential core + generated_potential launcher
    # (omitting density-only kernels that are not called here).
    panels_code = full_header[
        panels_start : full_header.index(
            "template <bool Mixed, bool ActiveRowsOnly", panels_start
        )
    ]
    pot_core_start = full_header.index(
        "// One triangle is authoritative, including on diagonal and partial blocks.",
        tiled_start,
    )
    split_k_start = full_header.index(
        "inline I tiled_potential_split_k(", pot_core_start
    )
    pot_core_code = full_header[
        pot_core_start : full_header.index(
            "template <bool Mixed, bool Tiled", pot_core_start
        )
    ]
    launcher_code = full_header[split_k_start:pot_end]

    probe = tmp_path / "generated_potential_mgga_probe.cu"
    probe.write_text(
        "#include <cuda_runtime.h>\n"
        "#include <cmath>\n"
        "#include <cstddef>\n"
        "#include <stdexcept>\n"
        "#include <type_traits>\n"
        "#include <vector>\n"
        "using I = long long;\n"
        "namespace generativeqc_tensor {\n"
        "inline unsigned blocks(I n, unsigned threads) {\n"
        "  return static_cast<unsigned>((n + threads - 1) / threads);\n"
        "}\n"
        "inline void cuda_check(cudaError_t err) {\n"
        "  if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));\n"
        "}\n"
        "}  // namespace generativeqc_tensor\n"
        "__device__ double finite(double value, int* error, int code) {\n"
        "  if (!isfinite(value)) atomicExch(error, code);\n"
        "  return value;\n"
        "}\n"
        "__global__ void assemble_potential(const double*, const double*, const double*,\n"
        "    I, I, I, I, double*, int*, const size_t*, I) {}\n"
        "__global__ void accumulate_totals(const double*, I, double*, int*) {}\n"
        + panels_code
        + pot_core_code
        + launcher_code
        + r"""
extern "C" int run_generated_mgga_potential(
    const double* ao, const double* coefficients, const double* weights,
    long long n, long long count, long long spins, double* work,
    double* potential, int* error, const size_t* ao_ids, long long full_n,
    cudaStream_t stream) {
  try {
    generated_potential<double>(
        stream, ao, coefficients, weights, n, count, spins, 5, 4, work,
        nullptr, potential, nullptr, true, error, ao_ids, full_n);
    return cudaGetLastError();
  } catch (...) {
    return static_cast<int>(cudaErrorUnknown);
  }
}

extern "C" int capture_generated_mgga_max_grid_y(
    const double* ao, const double* coefficients, const double* weights,
    long long n, long long count, long long spins, double* work,
    double* potential, int* error, const size_t* ao_ids, long long full_n,
    unsigned* max_grid_y_out) {
  cudaStream_t capture_stream = nullptr;
  cudaGraph_t graph = nullptr;
  try {
    if (cudaStreamCreateWithFlags(&capture_stream, cudaStreamNonBlocking) != cudaSuccess)
      return static_cast<int>(cudaGetLastError());
    if (cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
      cudaStreamDestroy(capture_stream);
      return static_cast<int>(cudaGetLastError());
    }
    generated_potential<double>(
        capture_stream, ao, coefficients, weights, n, count, spins, 5, 4, work,
        nullptr, potential, nullptr, true, error, ao_ids, full_n);
    if (cudaStreamEndCapture(capture_stream, &graph) != cudaSuccess) {
      cudaStreamDestroy(capture_stream);
      return static_cast<int>(cudaGetLastError());
    }
    size_t node_count = 0;
    if (cudaGraphGetNodes(graph, nullptr, &node_count) != cudaSuccess) {
      cudaGraphDestroy(graph);
      cudaStreamDestroy(capture_stream);
      return static_cast<int>(cudaGetLastError());
    }
    std::vector<cudaGraphNode_t> nodes(node_count);
    if (node_count && cudaGraphGetNodes(graph, nodes.data(), &node_count) != cudaSuccess) {
      cudaGraphDestroy(graph);
      cudaStreamDestroy(capture_stream);
      return static_cast<int>(cudaGetLastError());
    }
    unsigned max_y = 0;
    for (cudaGraphNode_t node : nodes) {
      cudaGraphNodeType type{};
      if (cudaGraphNodeGetType(node, &type) == cudaSuccess &&
          type == cudaGraphNodeTypeKernel) {
        cudaKernelNodeParams params{};
        if (cudaGraphKernelNodeGetParams(node, &params) == cudaSuccess &&
            params.gridDim.y > max_y) {
          max_y = params.gridDim.y;
        }
      }
    }
    *max_grid_y_out = max_y;
    cudaGraphDestroy(graph);
    cudaStreamDestroy(capture_stream);
    return static_cast<int>(cudaSuccess);
  } catch (...) {
    if (graph) cudaGraphDestroy(graph);
    if (capture_stream) cudaStreamDestroy(capture_stream);
    return static_cast<int>(cudaErrorUnknown);
  }
}
"""
    )
    props = cupy.cuda.runtime.getDeviceProperties(0)
    arch = f"sm_{props['major']}{props['minor']}"
    lib_path = tmp_path / "generated_potential_mgga_probe.so"
    subprocess.run(
        [
            cache,
            compiler,
            "-O3",
            "-std=c++20",
            f"-arch={arch}",
            "-shared",
            "-Xcompiler=-fPIC",
            f"-I{ROOT / 'src'}",
            str(probe),
            "-o",
            str(lib_path),
        ],
        check=True,
        capture_output=True,
        timeout=180,
    )
    lib = ctypes.CDLL(str(lib_path))
    lib.run_generated_mgga_potential.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_longlong,
        ctypes.c_longlong,
        ctypes.c_longlong,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_longlong,
        ctypes.c_void_p,
    ]
    lib.run_generated_mgga_potential.restype = ctypes.c_int
    lib.capture_generated_mgga_max_grid_y.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_longlong,
        ctypes.c_longlong,
        ctypes.c_longlong,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_longlong,
        ctypes.POINTER(ctypes.c_uint),
    ]
    lib.capture_generated_mgga_max_grid_y.restype = ctypes.c_int

    n, full_n, count = 60, 83, 1025
    tiles = (n + 15) // 16
    tile_pairs = tiles * (tiles + 1) // 2
    expected_splits = tiled_potential_split_k(
        tile_pairs, count, tile=16, accumulate=True
    )
    assert expected_splits > 1

    rng = np.random.default_rng(20261208 + spins)
    ao = rng.standard_normal((4, count, n), dtype=np.float64)
    coefficients = rng.standard_normal((spins, 5, count), dtype=np.float64)
    weights = rng.uniform(0.1, 1.5, size=(count,)).astype(np.float64)
    ao_ids = rng.permutation(full_n)[:n].astype(np.uintp)
    # Keep inactive transpose entries distinct (only the active submatrix is
    # symmetric) so any out-of-subset mirror would corrupt unmapped pairs.
    full_prior = rng.standard_normal((spins, full_n, full_n), dtype=np.float64)
    mapped_mask = np.zeros((full_n, full_n), dtype=bool)
    idx = np.ix_(ao_ids, ao_ids)
    mapped_mask[idx] = True
    for s in range(spins):
        sub = full_prior[s][idx]
        full_prior[s][idx] = 0.5 * (sub + sub.T)

    # Independent dense FP64 meta-GGA bilinear oracle:
    # V[s, mu, nu] = sum_p w[p] * (c0*phi_mu*phi_nu
    #   + sum_{j=1..3} c_j*(d_j phi_mu * phi_nu + phi_mu * d_j phi_nu)
    #   + c4 * sum_{j=1..3} d_j phi_mu * d_j phi_nu).
    w = weights
    phi = ao[0]
    grad = ao[1:4]
    local_delta = np.zeros((spins, n, n), dtype=np.float64)
    for s in range(spins):
        wc0 = w * coefficients[s, 0]
        local_delta[s] += np.einsum("p,pm,pn->mn", wc0, phi, phi)
        for j in range(3):
            wcj = w * coefficients[s, 1 + j]
            cross_j = np.einsum("p,pm,pn->mn", wcj, grad[j], phi)
            local_delta[s] += cross_j + cross_j.T
        wc4 = w * coefficients[s, 4]
        for j in range(3):
            local_delta[s] += np.einsum("p,pm,pn->mn", wc4, grad[j], grad[j])

    full_expected = full_prior.copy()
    for s in range(spins):
        full_expected[s][idx] += local_delta[s]

    d_ao = cupy.asarray(ao)
    d_coeff = cupy.asarray(coefficients)
    d_weights = cupy.asarray(weights)
    d_work = cupy.zeros((spins, 4, count, n), dtype=cupy.float64)
    d_ids = cupy.asarray(ao_ids)
    d_pot = cupy.asarray(full_prior.copy())
    d_err = cupy.zeros(1, dtype=cupy.int32)

    # Verify via stream capture that generated_potential actually launches
    # tiled_diagonal_potential with gridDim.y == expected_splits (> 1).
    captured_grid_y = ctypes.c_uint(0)
    cap_rc = lib.capture_generated_mgga_max_grid_y(
        d_ao.data.ptr,
        d_coeff.data.ptr,
        d_weights.data.ptr,
        n,
        count,
        spins,
        d_work.data.ptr,
        d_pot.data.ptr,
        d_err.data.ptr,
        d_ids.data.ptr,
        full_n,
        ctypes.byref(captured_grid_y),
    )
    assert cap_rc == 0
    assert captured_grid_y.value == expected_splits

    rc = lib.run_generated_mgga_potential(
        d_ao.data.ptr,
        d_coeff.data.ptr,
        d_weights.data.ptr,
        n,
        count,
        spins,
        d_work.data.ptr,
        d_pot.data.ptr,
        d_err.data.ptr,
        d_ids.data.ptr,
        full_n,
        cupy.cuda.Stream.null.ptr,
    )
    assert rc == 0
    cupy.cuda.Stream.null.synchronize()
    assert int(d_err.get()[0]) == 0
    full_actual = d_pot.get()
    for s in range(spins):
        active_actual = full_actual[s][idx]
        np.testing.assert_array_equal(active_actual, active_actual.T)
        np.testing.assert_array_equal(
            full_actual[s][~mapped_mask], full_prior[s][~mapped_mask]
        )
    np.testing.assert_allclose(full_actual, full_expected, rtol=1e-12, atol=1e-12)
