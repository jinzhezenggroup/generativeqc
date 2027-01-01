"""CUDA setup lowering for shared symmetric overlap and occupied densities.

Both reconstructions instantiate the existing SCF weighted-projector TensorIR:
inverse-square-root spectral weights for X and occupation weights for D. The
matrix-function compiler remains the inverse-square-root scalar owner. Runtime
code supplies eigenframes, borrowed storage and execution ordering.
"""

from generativeqc_compiler.tensor.scf import density_program


def emit_mean_field_setup_cuda() -> str:
    """Lower the admitted weighted-projector topology to dynamic column storage."""
    program = density_program(1, 2)
    root = program.outputs["density"]
    if (
        root.op != "einsum"
        or root.attrs["labels"] != ((0, 1, 2, 3), (0, 1, 3), (0, 1, 4, 3))
        or root.attrs["output"] != (0, 1, 2, 4)
        or root.attrs["coefficient"] != (1, 1)
        or root.inputs[0] is not root.inputs[2]
    ):
        raise ValueError(
            "CUDA setup requires the shared SCF weighted-projector topology"
        )
    return (
        "// SCF weighted-projector prototype: "
        + program.logical_hash
        + "\n"
        + r"""
#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include "generated_symmetric_matrix_function.cuh"

namespace generativeqc::scf::generated {
// Overlap uses the historical absolute cutoff: equality at 1e-10 is allowed.
// The full symmetric representation is retained; no rank truncation occurs.
__global__ void overlap_spectral_weights(size_t n, double* values, int* invalid) {
  for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < n;
       i += size_t(blockDim.x)*gridDim.x) {
    const double value = values[i];
    if (!isfinite(value) || value < 1e-10) {
      atomicExch(invalid, 1);
      values[i] = 0.0;
    } else {
      values[i] = generativeqc::tensor::detail::matrix_function_value(value, true, 0);
    }
  }
}

// One output cell reduces the TensorIR orbital index in canonical order.
// Column-major eigenframes match cuSOLVER; symmetric outputs also satisfy the
// public row-major density convention without a transposition/staging pass.
// Compact O(1) upper-triangle indexing keeps all warp lanes active while
// halving O(n^3) work and mirroring each off-diagonal entry symmetrically.
__global__ void weighted_projector(size_t n, unsigned spins,
                                    const double* __restrict__ vectors,
                                    const double* __restrict__ weights,
                                    double* __restrict__ output) {
  const size_t nn = n * n;
  const size_t tri = n * (n + 1) / 2;
  const size_t total = size_t(spins) * tri;
  for (size_t idx = size_t(blockIdx.x)*blockDim.x + threadIdx.x; idx < total;
       idx += size_t(blockDim.x)*gridDim.x) {
    const size_t spin = (spins == 1U) ? 0 : (idx / tri);
    const size_t pair = (spins == 1U) ? idx : (idx - spin * tri);
    size_t column = static_cast<size_t>((sqrt(8.0 * static_cast<double>(pair) + 1.0) - 1.0) * 0.5);
    while ((column + 1) * (column + 2) / 2 <= pair) ++column;
    while (column * (column + 1) / 2 > pair) --column;
    const size_t row = pair - column * (column + 1) / 2;
    const double* __restrict__ c = vectors + spin * nn;
    const double* __restrict__ w = weights + spin * n;
    double value = 0.0;
#pragma unroll 4
    for (size_t k = 0; k < n; ++k)
      value += w[k] * (c[row + k * n] * c[column + k * n]);
    double* __restrict__ out_spin = output + spin * nn;
    out_spin[column * n + row] = value;
    if (row != column) out_spin[row * n + column] = value;
  }
}

__global__ void occupation_weights(size_t n, unsigned spins, int alpha, int beta,
                                    double* __restrict__ weights) {
  const double occ_weight = spins == 1U ? 2.0 : 1.0;
  for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < spins*n;
       i += size_t(blockDim.x)*gridDim.x) {
    const size_t spin = (spins == 1U) ? 0 : (i / n);
    const size_t orb = (spins == 1U) ? i : (i - spin * n);
    const int count = spin == 0 ? alpha : beta;
    weights[i] = orb < size_t(count) ? occ_weight : 0.0;
  }
}

__global__ void check_overlap_identity(size_t n, const double* __restrict__ metric,
                                        int* invalid) {
  for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < n*n;
       i += size_t(blockDim.x)*gridDim.x) {
    const size_t col = i / n;
    const size_t row = i - col * n;
    const double value = metric[i];
    if (!isfinite(value) || fabs(value - (row == col ? 1.0 : 0.0)) > 1e-8)
      atomicExch(invalid, 1);
  }
}
} // namespace generativeqc::scf::generated
"""
    )
