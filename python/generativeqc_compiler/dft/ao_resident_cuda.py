"""Resident AO-jet traversal over the authoritative normalized packed basis."""

from .ao import jet_indices
from .ao_cuda import emit_grid_policy


def emit_resident_ao() -> str:
    """Bind the existing through-f/order-three Gaussian AD factors to device IO."""
    jet_table = ",".join("{" + ",".join(map(str, d)) + "}" for d in jet_indices(3))
    return (
        emit_grid_policy()
        + r"""
#include <cuda_runtime.h>
template <size_t Jets, int MaxOrder>
static __global__ void resident_ao_fused(const double* __restrict__ basis, size_t natom,
    size_t nprimitive, size_t nao, const double* __restrict__ points, size_t npoint,
    double* __restrict__ output, int* __restrict__ status) {
  static_assert(Jets >= 1 && Jets <= 20 && MaxOrder >= 0 && MaxOrder <= 3);
  constexpr int kJetOrders[20][3] = {@JET_TABLE@};
  const double* __restrict__ primitives = basis + 3 * natom;
  const double* __restrict__ records = primitives + 2 * nprimitive;
  const size_t plane = npoint * nao;
  const size_t stride = size_t(blockDim.x) * gridDim.x;
  for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < plane;
       idx += stride) {
    const size_t point = idx / nao;
    const size_t orbital = idx - point * nao;
    const double* __restrict__ record = records + 16 * orbital;
    const size_t atom = static_cast<size_t>(record[0]);
    const double* __restrict__ pt = points + 3 * point;
    const double* __restrict__ ctr = basis + 3 * atom;
    const double x = pt[0] - ctr[0];
    const double y = pt[1] - ctr[1];
    const double z = pt[2] - ctr[2];
    const double radius = x * x + y * y + z * z;
    const size_t first = static_cast<size_t>(record[1]);
    const size_t end = first + static_cast<size_t>(record[2]);
    const int nterms = static_cast<int>(record[3]);
    double acc[Jets];
#pragma unroll
    for (size_t j = 0; j < Jets; ++j) acc[j] = 0.0;
    for (size_t radial = first; radial < end; ++radial) {
      const double alpha = primitives[2 * radial];
      const double weight = primitives[2 * radial + 1] * exp(-alpha * radius);
      if (weight == 0.0) continue;
      for (int term = 0; term < nterms; ++term) {
        const int lx = static_cast<int>(record[4 + 4 * term]);
        const int ly = static_cast<int>(record[5 + 4 * term]);
        const int lz = static_cast<int>(record[6 + 4 * term]);
        const double wc = weight * record[7 + 4 * term];
        double ax[MaxOrder + 1], ay[MaxOrder + 1], az[MaxOrder + 1];
#pragma unroll
        for (int d = 0; d <= MaxOrder; ++d) {
          ax[d] = generativeqc_grid_policy::axis_jet(lx, d, alpha, x);
          ay[d] = generativeqc_grid_policy::axis_jet(ly, d, alpha, y);
          az[d] = generativeqc_grid_policy::axis_jet(lz, d, alpha, z);
        }
#pragma unroll
        for (size_t j = 0; j < Jets; ++j) {
          acc[j] += wc * ax[kJetOrders[j][0]] * ay[kJetOrders[j][1]] * az[kJetOrders[j][2]];
        }
      }
    }
    bool all_finite = true;
#pragma unroll
    for (size_t j = 0; j < Jets; ++j) {
      all_finite = all_finite && isfinite(acc[j]);
      output[j * plane + idx] = acc[j];
    }
    if (!all_finite) atomicExch(status, 1);
  }
}
__global__ void resident_ao(const double* __restrict__ basis, size_t natom, size_t nprimitive,
    size_t nao, const double* __restrict__ points, size_t npoint, size_t jets,
    double* __restrict__ output, int* __restrict__ status) {
  const double* __restrict__ primitives = basis + 3 * natom;
  const double* __restrict__ records = primitives + 2 * nprimitive;
  const size_t total = jets * npoint * nao;
  const size_t stride = size_t(blockDim.x) * gridDim.x;
  for (size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x; index < total;
       index += stride) {
    const size_t q0 = index / nao;
    const size_t orbital = index - q0 * nao;
    const size_t jet = q0 / npoint;
    const size_t point = q0 - jet * npoint;
    const double* __restrict__ record = records + 16 * orbital;
    const size_t atom = static_cast<size_t>(record[0]);
    const double* __restrict__ pt = points + 3 * point;
    const double* __restrict__ ctr = basis + 3 * atom;
    const double x = pt[0] - ctr[0];
    const double y = pt[1] - ctr[1];
    const double z = pt[2] - ctr[2];
    const double radius = x * x + y * y + z * z;
    const size_t first = static_cast<size_t>(record[1]);
    const size_t end = first + static_cast<size_t>(record[2]);
    const int nterms = static_cast<int>(record[3]);
    const int dx = generativeqc_grid_policy::derivatives[jet][0];
    const int dy = generativeqc_grid_policy::derivatives[jet][1];
    const int dz = generativeqc_grid_policy::derivatives[jet][2];
    double value = 0.0;
    for (size_t radial = first; radial < end; ++radial) {
      const double alpha = primitives[2 * radial];
      const double weight = primitives[2 * radial + 1] * exp(-alpha * radius);
      if (weight == 0.0) continue;
      for (int term = 0; term < nterms; ++term) {
        value += weight * record[7 + 4 * term] *
            generativeqc_grid_policy::axis_jet(static_cast<int>(record[4 + 4 * term]), dx, alpha, x) *
            generativeqc_grid_policy::axis_jet(static_cast<int>(record[5 + 4 * term]), dy, alpha, y) *
            generativeqc_grid_policy::axis_jet(static_cast<int>(record[6 + 4 * term]), dz, alpha, z);
      }
    }
    if (!isfinite(value)) atomicExch(status, 1);
    output[index] = value;
  }
}
extern "C" int generativeqc_resident_ao(const double* basis, size_t natom,
    size_t nprimitive, size_t nao, const double* points, size_t npoint,
    size_t jets, double* output, int* status, cudaStream_t stream) {
  const size_t plane = npoint * nao;
  if (!plane || !jets) return static_cast<int>(cudaSuccess);
  const size_t plane_blocks = (plane + 127) / 128;
  if (jets == 1) {
    resident_ao_fused<1, 0><<<plane_blocks, 128, 0, stream>>>(
        basis, natom, nprimitive, nao, points, npoint, output, status);
  } else if (jets == 4) {
    resident_ao_fused<4, 1><<<plane_blocks, 128, 0, stream>>>(
        basis, natom, nprimitive, nao, points, npoint, output, status);
  } else if (jets == 10) {
    resident_ao_fused<10, 2><<<plane_blocks, 128, 0, stream>>>(
        basis, natom, nprimitive, nao, points, npoint, output, status);
  } else if (jets == 20) {
    resident_ao_fused<20, 3><<<plane_blocks, 128, 0, stream>>>(
        basis, natom, nprimitive, nao, points, npoint, output, status);
  } else {
    const size_t size = jets * plane;
    resident_ao<<<(size + 127) / 128, 128, 0, stream>>>(
        basis, natom, nprimitive, nao, points, npoint, jets, output, status);
  }
  return static_cast<int>(cudaGetLastError());
}
""".replace("@JET_TABLE@", jet_table)
    )
