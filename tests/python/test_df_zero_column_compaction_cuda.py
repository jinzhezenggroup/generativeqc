"""GPU correctness tests for exact DF zero-column whitening compaction kernels."""

from __future__ import annotations

import os
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    not (os.environ.get("SLURM_JOB_ID") or os.environ.get("LSB_JOBID"))
    or not os.environ.get("CUDA_PATH"),
    reason="requires a Slurm/LSF GPU allocation with CUDA_PATH set",
)


@pytest.fixture(scope="module")
def compaction_probe(tmp_path_factory: Any, required_native_cxx: NativeCxx) -> Path:
    """Compile production df_metric_kernels.cu with a standalone GPU driver."""
    folder = tmp_path_factory.mktemp("df-zero-col-compact")
    driver = folder / "probe.cu"
    driver.write_text(_DRIVER)
    compiler = replace(
        required_native_cxx,
        compiler=str((Path(os.environ["CUDA_PATH"]) / "bin/nvcc").resolve()),
    )
    return compiler.build_executable(
        [driver, ROOT / "src/scf/cuda/df_metric_kernels.cu"],
        folder / "probe",
        compile_args=(
            "-std=c++20",
            "-O2",
            "-arch=" + os.environ.get("GENERATIVEQC_TEST_CUDA_ARCH", "sm_120"),
            "-I" + str(Path(os.environ["CUDA_PATH"]) / "include"),
            "-I" + str(ROOT / "src"),
            "-I" + str(ROOT / "include"),
        ),
        compile_timeout=180,
        link_timeout=60,
    )


@pytest.mark.parametrize(
    "rows,cols,active_fraction",
    (
        (64, 300, 0.0),
        (131, 512, 0.25),
        (257, 400, 0.80),
        (96, 300, 1.0),
    ),
)
def test_exact_zero_column_find_gather_scatter(
    compaction_probe: Path,
    tmp_path: Path,
    rows: int,
    cols: int,
    active_fraction: float,
) -> None:
    """Verify exact zero-column detection, gather, linear transform, and scatter."""
    rng = np.random.default_rng(12345 + rows * 31 + cols)
    # Column-major [rows, cols] stored as contiguous [cols, rows] in NumPy.
    panel = np.zeros((cols, rows), dtype=np.float64)
    n_active = round(cols * active_fraction)
    active_cols = np.sort(rng.choice(cols, size=n_active, replace=False))
    for col in active_cols:
        panel[col] = rng.standard_normal(rows)
    # Test subtle exact-zero vs nonzero boundary cases on sparse panels:
    # -0.0 must still count as exact zero, while a single subnormal 1e-320 or
    # a single NaN in an otherwise zero column must be preserved as active.
    expected_active = {int(c) for c in active_cols}
    inactive_cols = [c for c in range(cols) if c not in expected_active]
    if len(inactive_cols) >= 3:
        panel[inactive_cols[0], :] = -0.0
        panel[inactive_cols[1], rows // 2] = np.float64(1e-320)
        expected_active.add(inactive_cols[1])
        panel[inactive_cols[2], rows - 1] = np.nan
        expected_active.add(inactive_cols[2])

    in_path = tmp_path / "in.bin"
    out_path = tmp_path / "out.bin"
    panel.tofile(in_path)
    run = subprocess.run(
        [str(compaction_probe), str(rows), str(cols), str(in_path), str(out_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert run.returncode == 0, run.stderr
    reported_active = int(run.stdout.strip().split("=")[1])
    assert reported_active == len(expected_active)
    actual = np.fromfile(out_path, dtype=np.float64).reshape(cols, rows)
    # Driver scales every gathered element by 2.5 and scatters back into zeroed dst.
    expected = panel * 2.5
    for col in range(cols):
        if col not in expected_active:
            assert np.all(actual[col] == 0.0)
        else:
            np.testing.assert_array_equal(actual[col], expected[col])


_DRIVER = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "scf/cuda/df_metric_kernels.hpp"

namespace {
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
__global__ void scale_active(std::size_t count, double* data) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) data[idx] *= 2.5;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) return 2;
  const std::size_t rows = std::stoull(argv[1]);
  const std::size_t cols = std::stoull(argv[2]);
  std::vector<double> host_in(rows * cols);
  std::ifstream in(argv[3], std::ios::binary);
  in.read(reinterpret_cast<char*>(host_in.data()), host_in.size() * sizeof(double));
  if (!in) return 3;

  cudaStream_t stream{};
  check(cudaStreamCreate(&stream));
  double *d_in{}, *d_compact{}, *d_out{};
  std::uint32_t *d_indices{}, *d_count{};
  check(cudaMalloc(&d_in, host_in.size() * sizeof(double)));
  check(cudaMalloc(&d_compact, host_in.size() * sizeof(double)));
  check(cudaMalloc(&d_out, host_in.size() * sizeof(double)));
  check(cudaMalloc(&d_indices, cols * sizeof(std::uint32_t)));
  check(cudaMalloc(&d_count, sizeof(std::uint32_t)));
  check(cudaMemcpyAsync(d_in, host_in.data(), host_in.size() * sizeof(double),
                        cudaMemcpyHostToDevice, stream));
  check(cudaMemsetAsync(d_count, 0, sizeof(std::uint32_t), stream));
  generativeqc::scf::cuda_df::launch_find_nonzero_columns(stream, rows, cols, d_in, d_indices,
                                                          d_count);
  check(cudaPeekAtLastError());
  std::uint32_t active_count = 0;
  check(cudaMemcpyAsync(&active_count, d_count, sizeof(std::uint32_t), cudaMemcpyDeviceToHost,
                        stream));
  check(cudaStreamSynchronize(stream));
  check(cudaMemsetAsync(d_out, 0, host_in.size() * sizeof(double), stream));
  if (active_count > 0) {
    generativeqc::scf::cuda_df::launch_gather_columns(stream, rows, active_count, d_indices, d_in,
                                                      d_compact);
    check(cudaPeekAtLastError());
    const std::size_t elems = rows * active_count;
    scale_active<<<static_cast<unsigned>((elems + 127) / 128), 128, 0, stream>>>(elems, d_compact);
    check(cudaPeekAtLastError());
    generativeqc::scf::cuda_df::launch_scatter_columns(stream, rows, active_count, d_indices,
                                                       d_compact, d_out);
    check(cudaPeekAtLastError());
  }
  std::vector<double> host_out(rows * cols);
  check(cudaMemcpyAsync(host_out.data(), d_out, host_out.size() * sizeof(double),
                        cudaMemcpyDeviceToHost, stream));
  check(cudaStreamSynchronize(stream));
  std::ofstream out(argv[4], std::ios::binary);
  out.write(reinterpret_cast<const char*>(host_out.data()), host_out.size() * sizeof(double));
  std::cout << "active_count=" << active_count << '\n';
  cudaFree(d_in);
  cudaFree(d_compact);
  cudaFree(d_out);
  cudaFree(d_indices);
  cudaFree(d_count);
  cudaStreamDestroy(stream);
  return 0;
}
"""
