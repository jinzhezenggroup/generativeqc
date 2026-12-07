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
    # mapped pairs must match the oracle bit-exactly symmetrically while
    # unmapped entries remain untouched.
    full_n = n + 19
    ao_ids = rng.permutation(full_n)[:n].astype(np.uintp)
    full_prior = rng.standard_normal((spins, full_n, full_n), dtype=np.float64)
    full_prior = 0.5 * (full_prior + np.swapaxes(full_prior, -1, -2))
    full_expected = full_prior.copy()
    idx = np.ix_(ao_ids, ao_ids)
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
    np.testing.assert_array_equal(full_actual, np.swapaxes(full_actual, -1, -2))
    np.testing.assert_allclose(full_actual, full_expected, rtol=1e-12, atol=1e-12)
    unmapped = np.setdiff1d(np.arange(full_n), ao_ids)
    for s in range(spins):
        np.testing.assert_array_equal(
            full_actual[s][np.ix_(unmapped, unmapped)],
            full_prior[s][np.ix_(unmapped, unmapped)],
        )
