"""Compiler-owned AO jets and density-invariant arithmetic for grid schedules.

The normalized native basis remains the only source of primitive and public AO
coefficients. Scalar DAGs own Gaussian factors and feature algebra; bounded AO/
feature traversal and local XC contractions are emitted here. Maps, buffers,
matrix calls and host/runtime orchestration remain native.

Rationale: .agents/notes/implemented/architecture/2026-09-20-cuda-grid-emitted-traversal.md
"""

import typing

from generativeqc_compiler.common.paths import asset_path
from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.integral.cuda import CudaEmitter
from generativeqc_compiler.integral.expr import AlgebraForm

from ._generated_native_semilocal import SEMILOCAL_FAMILIES, SEMILOCAL_FAMILY_BY_CODE
from ._generated_split_hybrid_consumers import SPLIT_HYBRID_POINT_CONSUMERS
from .ao import jet_indices
from .ao_axis import axis_expression
from .feature_policy import emit_feature_policy
from .grid_contraction import emit_grid_contraction
from .spatial_xc_cuda import emit_spatial_xc_assembly, emit_spatial_xc_batches
from .xc_contraction_cuda import (
    DEFAULT_XC_MATRIX_SCHEDULE,
    XcMatrixSchedule,
    emit_native_xc_matrix_schedule,
)
from .xc_kernel import grid_xc_extension
from .xc_point_cuda import (
    emit_device_point_value,
    emit_equal_spin_point_selector,
    emit_point_traversal,
)
from .xc_totals_cuda import emit_compensated_xc_totals

_GRID_SCIENTIFIC_KERNELS = r"""#include "../tensor/cuda_runtime.cuh"
#include "xc_point.hpp"
#include "semilocal_family.hpp"
#include "cuda_xc_tile.hpp"
#include <type_traits>

namespace {
using namespace generativeqc_tensor;
using generativeqc::dft::CudaXcCompactTile;
// AO and density arithmetic is emitted by dft/ao_cuda.py.
using generativeqc_grid_policy::axis_jet;
using generativeqc_grid_policy::derivatives;

__global__ void ao_kernel(const double* basis, I natom, I nprimitive, I nao, const double* points,
                          I npoint, I jets, double* output, int* error, const size_t* ao_ids) {
  const double* primitives = basis + 3 * natom;
  const double* records = primitives + 2 * nprimitive;
  for (I index = I(blockIdx.x) * blockDim.x + threadIdx.x; index < jets * npoint * nao;
       index += I(blockDim.x) * gridDim.x) {
    const I q = index / nao;
    const I ao = index - q * nao;
    const I jet = q / npoint;
    const I point = q - jet * npoint;
    const double* record = records + 16 * (ao_ids ? ao_ids[ao] : ao);
    const I atom = static_cast<I>(record[0]);
    const double x = points[3 * point] - basis[3 * atom];
    const double y = points[3 * point + 1] - basis[3 * atom + 1];
    const double z = points[3 * point + 2] - basis[3 * atom + 2];
    const double r2 = x * x + y * y + z * z;
    const I first = static_cast<I>(record[1]), end = first + static_cast<I>(record[2]);
    const int nterms = static_cast<int>(record[3]);
    const int dx = derivatives[jet][0], dy = derivatives[jet][1], dz = derivatives[jet][2];
    double value = 0;
    for (I p = first; p < end; ++p) {
      const double alpha = primitives[2 * p];
      const double radial = primitives[2 * p + 1] * exp(-alpha * r2);
      if (radial == 0) continue;
      for (int term = 0; term < nterms; ++term) {
        value += radial * record[7 + 4 * term] *
                 axis_jet(static_cast<int>(record[4 + 4 * term]), dx, alpha, x) *
                 axis_jet(static_cast<int>(record[5 + 4 * term]), dy, alpha, y) *
                 axis_jet(static_cast<int>(record[6 + 4 * term]), dz, alpha, z);
      }
    }
    output[index] = finite(value, error, 0);
  }
}

__global__ void ao_kernel_fp32(const double* basis, I natom, I nprimitive, I nao,
                               const double* points, I npoint, I jets, double* output,
                               int* error, const size_t* ao_ids) {
  const double* primitives = basis + 3 * natom;
  const double* records = primitives + 2 * nprimitive;
  for (I index = I(blockIdx.x) * blockDim.x + threadIdx.x; index < jets * npoint * nao;
       index += I(blockDim.x) * gridDim.x) {
    const I q = index / nao;
    const I ao = index - q * nao;
    const I jet = q / npoint;
    const I point = q - jet * npoint;
    const double* record = records + 16 * (ao_ids ? ao_ids[ao] : ao);
    const I atom = static_cast<I>(record[0]);
    // Preserve local displacements before entering the FP32 arithmetic domain.
    // Rounding absolute coordinates first makes AO values depend on translation.
    const float x = static_cast<float>(points[3 * point] - basis[3 * atom]);
    const float y = static_cast<float>(points[3 * point + 1] - basis[3 * atom + 1]);
    const float z = static_cast<float>(points[3 * point + 2] - basis[3 * atom + 2]);
    const float r2 = x * x + y * y + z * z;
    const I first = static_cast<I>(record[1]), end = first + static_cast<I>(record[2]);
    const int nterms = static_cast<int>(record[3]);
    const int dx = derivatives[jet][0], dy = derivatives[jet][1], dz = derivatives[jet][2];
    float value = 0.0f;
    for (I p = first; p < end; ++p) {
      const float alpha = static_cast<float>(primitives[2 * p]);
      const float radial = static_cast<float>(primitives[2 * p + 1]) * exp(-alpha * r2);
      if (radial == 0.0f) continue;
      for (int term = 0; term < nterms; ++term) {
        value +=
            radial * static_cast<float>(record[7 + 4 * term]) *
            axis_jet(static_cast<int>(record[4 + 4 * term]), dx, alpha, x) *
            axis_jet(static_cast<int>(record[5 + 4 * term]), dy, alpha, y) *
            axis_jet(static_cast<int>(record[6 + 4 * term]), dz, alpha, z);
      }
    }
    output[index] = finite(static_cast<double>(value), error, 0);
  }
}

@AO_RADIAL_KERNELS@

template <class Arithmetic = double>
__global__ void feature_kernel(const double* ao, const double* work, I npoint, I nao,
                               double* output, int* error, unsigned mask, bool repair_only = false) {
  for (I point = I(blockIdx.x) * blockDim.x + threadIdx.x; point < npoint;
       point += I(blockDim.x) * gridDim.x) {
    if (repair_only) {
      bool repair = false;
      for (unsigned spin = 0; spin < 2; ++spin) {
        const double rho = output[5 * spin * npoint + point];
        // A narrowed rho may underflow before its Cartesian derivative. Do
        // not pass an artificial vacuum with a nonzero gradient to XC, nor
        // clip it: recompute the same bilinears in their wider range instead.
        repair = repair || rho < 0;
        if (rho == 0)
          for (unsigned axis = 1; axis < 4; ++axis)
            repair = repair || output[(5 * spin + axis) * npoint + point] != 0;
      }
      if (!repair) continue;
    }
    Arithmetic gradients[2][3]{};
    const I stride = npoint * nao;
    for (int spin = 0; spin < 2; ++spin) {
      const double* w = work + 4 * spin * stride;
      Arithmetic accum[5]{};
      for (I mu = 0; mu < nao; ++mu) {
        const I i = point * nao + mu;
        Arithmetic derivative[3]{}, panel[4]{};
        if (mask & 7) panel[0] = w[i];
        if (mask & 8)
          for (int k = 1; k < 4; ++k) panel[k] = w[k * stride + i];
        if (mask & 14)
          for (int k = 0; k < 3; ++k) derivative[k] = ao[(k + 1) * stride + i];
        generativeqc_grid_policy::add_features(Arithmetic(ao[i]), derivative, panel, accum, mask);
      }
      for (int k = 0; k < 5; ++k)
        output[(5 * spin + k) * npoint + point] = finite(accum[k], error, 1);
      for (int k = 0; k < 3; ++k) gradients[spin][k] = accum[k + 1];
    }
    if (mask & 4) {
      Arithmetic sigma[3];
      generativeqc_grid_policy::sigma(gradients, sigma);
      for (int k = 0; k < 3; ++k) output[(10 + k) * npoint + point] = finite(sigma[k], error, 1);
    }
  }
}

// One full warp owns a point, including point and AO tails. Only lane zero
// publishes; sigma uses the two completely reduced spin gradients. The
// bilinears stay in the shared feature policy, while AO summation is a tree.
template <class Arithmetic = double>
__global__ void cooperative_feature_kernel(const double* ao, const double* work,
                                           I npoint, I nao, double* output,
                                           int* error, unsigned mask) {
  const I lane = threadIdx.x % 32;
  const I stride = npoint * nao;
  for (I point = (I(blockIdx.x) * blockDim.x + threadIdx.x) / 32; point < npoint;
       point += I(blockDim.x) * gridDim.x / 32) {
    Arithmetic gradients[2][3]{};
    for (int spin = 0; spin < 2; ++spin) {
      const double* spin_work = work + 4 * spin * stride;
      Arithmetic accum[5]{};
      for (I ao_index = lane; ao_index < nao; ao_index += 32) {
        const I index = point * nao + ao_index;
        Arithmetic derivative[3]{}, panel[4]{};
        if (mask & 7) panel[0] = spin_work[index];
        if (mask & 8)
          for (int axis = 1; axis < 4; ++axis)
            panel[axis] = spin_work[axis * stride + index];
        if (mask & 14)
          for (int axis = 0; axis < 3; ++axis)
            derivative[axis] = ao[(axis + 1) * stride + index];
        generativeqc_grid_policy::add_features(Arithmetic(ao[index]), derivative, panel, accum, mask);
      }
      for (int feature = 0; feature < 5; ++feature) {
        for (int offset = 16; offset > 0; offset >>= 1)
          accum[feature] += __shfl_down_sync(0xffffffffu, accum[feature], offset);
        if (lane == 0)
          output[(5 * spin + feature) * npoint + point] = finite(accum[feature], error, 1);
      }
      for (int axis = 0; axis < 3; ++axis) gradients[spin][axis] = accum[axis + 1];
    }
    if (lane == 0 && (mask & 4)) {
      Arithmetic sigma[3];
      generativeqc_grid_policy::sigma(gradients, sigma);
      for (int component = 0; component < 3; ++component)
        output[(10 + component) * npoint + point] = finite(sigma[component], error, 1);
    }
  }
}

// Match the native SCF density-feature schedule without allocating scratch.
// Keep the ordered scalar path for small active spaces and empty maps.
template <class Arithmetic = double>
inline void scheduled_grid_features(cudaStream_t stream, const double* ao,
    const double* work, I npoint, I nao, double* output, int* error, unsigned mask) {
  if (nao >= 32) {
    cooperative_feature_kernel<Arithmetic><<<blocks(npoint * 32, 128), 128, 0, stream>>>(
        ao, work, npoint, nao, output, error, mask);
  } else {
    feature_kernel<Arithmetic><<<blocks(npoint, 128), 128, 0, stream>>>(
        ao, work, npoint, nao, output, error, mask);
  }
  if constexpr (std::is_same_v<Arithmetic, float>)
    feature_kernel<double><<<blocks(npoint, 128), 128, 0, stream>>>(
        ao, work, npoint, nao, output, error, mask, true);
}

// Reduce one occupied tile on the owner's stream. Partial sums remain per
// spin/point; sigma is formed only after ALL occupied tiles in BOTH spins.
__global__ void orbital_feature_kernel(const double* psi, I npoint, I width, int spin,
                                       double* output, int* error, unsigned mask) {
  const I stride = npoint * width;
  for (I point = I(blockIdx.x) * blockDim.x + threadIdx.x; point < npoint;
       point += I(blockDim.x) * gridDim.x) {
    double accum[5]{};
    for (I orbital = 0; orbital < width; ++orbital) {
      const I i = point * width + orbital;
      double panel[4]{}, derivative[3]{};
      if (mask & 7) panel[0] = psi[i];
      if (mask & 14)
        for (int k = 0; k < 3; ++k) derivative[k] = panel[k + 1] = psi[(k + 1) * stride + i];
      generativeqc_grid_policy::add_features(panel[0], derivative, panel, accum, mask);
    }
    for (int k = 0; k < 5; ++k) {
      const I destination = (5 * spin + k) * npoint + point;
      output[destination] = finite(output[destination] + accum[k], error, 1);
    }
  }
}

__global__ void finish_orbital_sigma(double* output, I npoint, int* error) {
  for (I point = I(blockIdx.x) * blockDim.x + threadIdx.x; point < npoint;
       point += I(blockDim.x) * gridDim.x) {
    double gradients[2][3], sigma[3];
    for (int s = 0; s < 2; ++s)
      for (int k = 0; k < 3; ++k) gradients[s][k] = output[(5 * s + k + 1) * npoint + point];
    generativeqc_grid_policy::sigma(gradients, sigma);
    for (int k = 0; k < 3; ++k) output[(10 + k) * npoint + point] = finite(sigma[k], error, 1);
  }
}

@SPATIAL_XC@

__device__ GridXcPoint evaluate_xc_point(int evaluator, bool restricted,
                                                       const double* features, I npoint, I point) {
  if (evaluator >= 2) return grid_custom_xc_point(evaluator-2, restricted, features, npoint, point);
  const bool pbe = evaluator == 1;
  const double rho[2]{features[point], features[5 * npoint + point]};
  double gradient[2][3]{};
  if (pbe)
    for (int spin = 0; spin < 2; ++spin)
      for (int axis = 0; axis < 3; ++axis)
        gradient[spin][axis] = features[(5 * spin + axis + 1) * npoint + point];
  // This spatial consumer implements the compiler's interior-v1 contract.
  // Native KS uses its own resident consumer of the same point algebra.
  if (restricted) {
    GridXcPoint invalid;
    if (rho[0] != rho[1]) {
      invalid.valid = false;
      return invalid;
    }
    for (int axis = 0; axis < 3; ++axis)
      if (gradient[0][axis] != gradient[1][axis]) {
        invalid.valid = false;
        return invalid;
      }
  }
  const auto value = generativeqc::dft::point::evaluate_interior(pbe, rho, gradient);
  GridXcPoint out;
  out.valid = value.valid;
  out.energy = value.energy;
  for (int spin = 0; spin < 2; ++spin) {
    out.rho[spin] = value.rho[spin];
    for (int axis = 0; axis < 3; ++axis) out.gradient[spin][axis] = value.gradient[spin][axis];
  }
  return out;
}

// Evaluate the nonlinear expression once per point, independent of the number
// of active AO pairs. Eleven FP64 rows are bounded by the prepared tile size.
__global__ void xc_points_kernel(int evaluator, bool restricted, const double* features,
                                 I npoint, double* values, int* error) {
  for (I point = I(blockIdx.x) * blockDim.x + threadIdx.x; point < npoint;
       point += I(blockDim.x) * gridDim.x) {
    const auto xc = evaluate_xc_point(evaluator, restricted, features, npoint, point);
    if (!xc.valid) atomicCAS(error, 0, 3);
    values[point] = finite(xc.energy, error, 3);
    for (int spin = 0; spin < 2; ++spin) {
      values[(1 + spin) * npoint + point] = finite(xc.rho[spin], error, 3);
      for (int axis = 0; axis < 3; ++axis)
        values[(3 + 3 * spin + axis) * npoint + point] = finite(xc.gradient[spin][axis], error, 3);
      values[(9 + spin) * npoint + point] = finite(xc.kinetic[spin], error, 3);
    }
  }
}

@SPATIAL_XC_ASSEMBLY@

__global__ void xc_local_potential_kernel(unsigned ingredients, const double* values,
                                          const double* ao, const double* weights, I npoint,
                                          I active, double* potential, int* error) {
  for (I index = I(blockIdx.x) * blockDim.x + threadIdx.x; index < 2 * active * active;
       index += I(blockDim.x) * gridDim.x) {
    const I spin = index / (active * active), row = index / active % active, col = index % active;
    double value = 0.0;
    for (I point = 0; point < npoint; ++point) {
      const I base = point * active;
      const double phi_row = ao[base + row], phi_col = ao[base + col];
      double contribution = values[(1 + spin) * npoint + point] * phi_row * phi_col;
      if (ingredients & 2U) {
        const I stride = npoint * active;
        for (int axis = 0; axis < 3; ++axis) {
          const double derivative_row = ao[(axis + 1) * stride + base + row];
          const double derivative_col = ao[(axis + 1) * stride + base + col];
          contribution +=
              values[(3 + 3 * spin + axis) * npoint + point] *
              (derivative_row * phi_col + phi_row * derivative_col);
          if (ingredients & 8U)
            contribution += values[(9 + spin) * npoint + point] * derivative_row * derivative_col;
        }
      }
      value += weights[point] * contribution;
    }
    potential[index] = finite(value, error, 3);
  }
}
@SPATIAL_XC_BATCHES@
@AO_SCHEDULE@
}  // namespace
"""

_NATIVE_XC_CONTRACTION_KERNELS = r"""// Generated by generativeqc_compiler.dft.ao_cuda; do not edit.
#include <cstdlib>
#include "dft/cuda_xc.hpp"
#include "dft/xc_point_response.hpp"
#include "dft/xc_point_mixed.hpp"
#include "generated_b3lyp_device.cuh"
#include "generated_split_hybrid_registry.cuh"
#include "generated_libxc_semilocal_cuda_registry.hpp"
#include "generated_r2scan_device.cuh"
#if defined(GENERATIVEQC_M062X_VARIATIONAL_VALUE) || defined(GENERATIVEQC_MN15_VARIATIONAL_VALUE)
#include "dft/split_hybrid_cuda_domain.hpp"
#endif
#if defined(GENERATIVEQC_M062X_VARIATIONAL_VALUE)
#include "generated_m06_2x_stationary_value.cuh"
#endif
#if defined(GENERATIVEQC_MN15_VARIATIONAL_VALUE)
#include "generated_mn15_stationary_value.cuh"
#endif
#include "generated_wb97mv_device.cuh"
#include "generated_gqc_rxn3c_device.cuh"
#include <cstdlib>
#include <cstring>
namespace generativeqc::dft::cuda_xc_detail {
namespace {
using generativeqc_tensor::finite;
using generativeqc_tensor::I;

// r2SCAN additionally keeps D*grad(phi) so tau is formed from the same
// density matrix as rho/gradient; LDA/GGA retain the one-panel fast path.
template <bool Mixed>
__global__ void density_product(const double* density, const double* ao, I n, I count, I spins,
                                I work_jets, double* work, int* error, const size_t* ao_ids, I full_n) {
  const I panel = count * n;
  for (I i = I(blockIdx.x) * blockDim.x + threadIdx.x; i < spins * work_jets * panel;
       i += I(blockDim.x) * gridDim.x) {
    const I spin = i / (work_jets * panel), jet = i / panel % work_jets;
    const I point = i / n % count, mu = i % n;
    const double* d = density + spin * full_n * full_n;
    const I row = ao_ids ? ao_ids[mu] : mu;
    const double* source = ao + jet * panel;
    double value = 0.0;
    for (I nu = 0; nu < n; ++nu) {
      const I col = ao_ids ? ao_ids[nu] : nu;
      if constexpr (Mixed) {
        // AUTO uses binary32 products while retaining the long AO reduction in binary64.
        const float left = __double2float_rn(d[row * full_n + col]);
        const float right = __double2float_rn(d[col * full_n + row]);
        const float symmetric = __fadd_rn(__fmul_rn(0.5f, left), __fmul_rn(0.5f, right));
        const float orbital = __double2float_rn(source[point * n + nu]);
        value = __dadd_rn(value, static_cast<double>(__fmul_rn(symmetric, orbital)));
      } else {
        value += (0.5 * d[row * full_n + col] + 0.5 * d[col * full_n + row]) * source[point * n + nu];
      }
    }
    work[i] = finite(value, error, 1);
  }
}

template<bool Cooperative>
__device__ void density_features_body(const double* ao, const double* work, I n, I count, I spins,
                                 I ao_jets, I work_jets, I feature_terms, I functional,
                                 double* features, int* error) {
  const I stride = count * n;
  // A warp owns one point so adjacent lanes read adjacent AO components.
  // Every lane follows the same point loop, including a partial final warp.
  constexpr I width = Cooperative ? 32 : 1;
  const I lane = threadIdx.x % width;
  const unsigned ingredient_mask =
      feature_terms == 1 ? 1U : (feature_terms == 5 ? 15U : 7U);
  for (I i = (I(blockIdx.x) * blockDim.x + threadIdx.x) / width; i < spins * count;
       i += I(blockDim.x) * gridDim.x / width) {
    const I spin = i / count, point = i % count;
    double accum[5]{};
    for (I mu = lane; mu < n; mu += width) {
      const I index = point * n + mu;
      double derivatives[3]{};
      double panel[4]{work[(spin * work_jets) * stride + index], 0.0, 0.0, 0.0};
      if (ao_jets == 4)
        for (unsigned k = 0; k < 3; ++k) derivatives[k] = ao[(k + 1) * stride + index];
      if (work_jets == 4)
        for (unsigned k = 0; k < 3; ++k)
          panel[k + 1] = work[(spin * work_jets + k + 1) * stride + index];
      generativeqc_grid_policy::add_features(ao[index], derivatives, panel, accum, ingredient_mask);
    }
    for (I k = 0; k < feature_terms; ++k) {
      if constexpr (Cooperative)
        for (int offset = 16; offset > 0; offset >>= 1)
          accum[k] += __shfl_down_sync(0xffffffffu, accum[k], offset);
      if (lane == 0)
        features[(spin * feature_terms + k) * count + point] = finite(accum[k], error, 1);
    }
  }
}

template<bool Cooperative>
__global__ void density_features(const double* ao, const double* work, I n, I count, I spins,
                                 I ao_jets, I work_jets, I feature_terms, I functional,
                                 double* features, int* error) {
  density_features_body<Cooperative>(ao, work, n, count, spins, ao_jets, work_jets,
                                     feature_terms, functional, features, error);
}

// Native binds buffers; this compiler owner selects the bounded reduction.
// Preserve scalar order for small AO spaces, with no additional storage.
inline void scheduled_density_features(cudaStream_t stream, const double* ao, const double* work,
    I n, I count, I spins, I ao_jets, I work_jets, I feature_terms, I functional,
    double* features, int* error) {
  if (n >= 32) {
    density_features<true><<<generativeqc_tensor::blocks(spins*count*32,128),128,0,stream>>>(
        ao,work,n,count,spins,ao_jets,work_jets,feature_terms,functional,features,error);
  } else {
    density_features<false><<<generativeqc_tensor::blocks(spins*count,128),128,0,stream>>>(
        ao,work,n,count,spins,ao_jets,work_jets,feature_terms,functional,features,error);
  }
}

__global__ void capture_total_density_features(const double* features, I count, I spins,
                                               I feature_terms, I begin, double* total_density,
                                               double* total_gradient, int* error) {
  for (I p = I(blockIdx.x) * blockDim.x + threadIdx.x; p < count;
       p += I(blockDim.x) * gridDim.x) {
    double rho = 0.0, gradient[3]{};
    for (I spin = 0; spin < spins; ++spin) {
      rho += features[(spin * feature_terms) * count + p];
      for (I k = 0; k < 3; ++k)
        gradient[k] += features[(spin * feature_terms + k + 1) * count + p];
    }
    const I target = begin + p;
    total_density[target] = finite(rho, error, 1);
    for (I k = 0; k < 3; ++k)
      total_gradient[3 * target + k] = finite(gradient[k], error, 1);
  }
}

inline void scheduled_total_density_features(cudaStream_t stream, const double* features,
                                             I count, I spins, I feature_terms, I begin,
                                             double* total_density, double* total_gradient,
                                             int* error) {
  capture_total_density_features<<<generativeqc_tensor::blocks(count,128),128,0,stream>>>(
      features,count,spins,feature_terms,begin,total_density,total_gradient,error);
}

__global__ void nonlocal_feature_coefficients(const double* total_gradient, const double* vrho,
                                              const double* vsigma, I begin, I count, I spins,
                                              I feature_terms, double* coefficients, int* error) {
  for (I i = I(blockIdx.x) * blockDim.x + threadIdx.x; i < spins * count;
       i += I(blockDim.x) * gridDim.x) {
    const I spin = i / count, point = i % count, global = begin + point;
    coefficients[(spin * feature_terms) * count + point] = finite(vrho[global], error, 2);
    for (I k = 0; k < 3; ++k)
      coefficients[(spin * feature_terms + k + 1) * count + point] =
          finite(2.0 * vsigma[global] * total_gradient[3 * global + k], error, 2);
    if (feature_terms == 5)
      coefficients[(spin * feature_terms + 4) * count + point] = 0.0;
  }
}

inline void scheduled_nonlocal_feature_coefficients(
    cudaStream_t stream, const double* total_gradient, const double* vrho, const double* vsigma,
    I begin, I count, I spins, I feature_terms, double* coefficients, int* error) {
  nonlocal_feature_coefficients<<<generativeqc_tensor::blocks(spins*count,128),128,0,stream>>>(
      total_gradient,vrho,vsigma,begin,count,spins,feature_terms,coefficients,error);
}

@DEVICE_POINT_VALUE@

__device__ inline DevicePointValue from_point(const point::Value& value) {
  DevicePointValue out;
  out.energy = value.energy;
  out.valid = value.valid;
  for (I s = 0; s < 2; ++s) {
    out.rho[s] = value.rho[s];
    for (I k = 0; k < 3; ++k) out.gradient[s][k] = value.gradient[s][k];
  }
  return out;
}

// Layout adaptation only: response differentiates the same scaled point
// expression as the CPU consumer, including its vacuum/empty-spin policy.
template <I static_family>
__device__ inline DevicePointValue response_point(const double* features, const double* delta, I p,
                                                  I count, I spins, I terms, I functional,
                                                  double exchange_scale, double correlation_scale) {
  double rho[2]{}, gradient[2][3]{}, drho[2]{}, dgradient[2][3]{};
  for (I s = 0; s < spins; ++s) {
    rho[s] = features[s * terms * count + p];
    drho[s] = delta[s * terms * count + p];
    if (terms >= 4)
      for (I k = 0; k < 3; ++k) {
        gradient[s][k] = features[(s * terms + k + 1) * count + p];
        dgradient[s][k] = delta[(s * terms + k + 1) * count + p];
      }
  }
  const bool pbe = static_family == static_cast<I>(SemilocalFamily::Pbe) ||
                   (static_family < 0 && functional == static_cast<I>(SemilocalFamily::Pbe));
  return from_point(
      spins == 1
          ? point::restricted_response(pbe, rho[0], gradient[0], drho[0], dgradient[0],
                                       exchange_scale, correlation_scale)
          : point::unrestricted_response(pbe, rho, gradient, drho, dgradient,
                                         exchange_scale, correlation_scale));
}

template <bool equal_spin = false, I static_family = -1>
__device__ inline DevicePointValue evaluate_semilocal_point(I functional, const double rho[2],
                                                            const double gradient[2][3],
                                                            const double tau[2],
                                                            double exchange_scale,
                                                            double correlation_scale) {
  if constexpr (static_family == static_cast<I>(SemilocalFamily::Pbe)) {
    if constexpr (equal_spin)
      return from_point(point::evaluate_with_channels<4, true>(
          true, rho, gradient, exchange_scale, correlation_scale));
    return from_point(point::evaluate(true, rho, gradient, exchange_scale,
                                      correlation_scale));
  }
  DevicePointValue out;
  if (functional == static_cast<I>(SemilocalFamily::Lda) ||
      functional == static_cast<I>(SemilocalFamily::Pbe)) {
    if constexpr (equal_spin)
      return from_point(point::evaluate_with_channels<4, true>(
          functional == static_cast<I>(SemilocalFamily::Pbe), rho, gradient,
          exchange_scale, correlation_scale));
    return from_point(point::evaluate(
        functional == static_cast<I>(SemilocalFamily::Pbe), rho, gradient,
        exchange_scale, correlation_scale));
  }
  if (exchange_scale != 1.0 || correlation_scale != 1.0) {
    out.valid = false;
    return out;
  }
  // Meta-GGA device consumers share the host physical-domain gate before
  // functional-specific Libxc continuation policies are applied.
  for (I spin = 0; spin < 2; ++spin) {
    if (!isfinite(rho[spin]) || rho[spin] < 0.0 ||
        !isfinite(tau[spin]) || tau[spin] < 0.0) {
      out.valid = false;
      return out;
    }
    for (I k = 0; k < 3; ++k)
      if (!isfinite(gradient[spin][k])) {
        out.valid = false;
        return out;
      }
  }
  const double total = rho[0] + rho[1];
#if defined(GENERATIVEQC_M062X_VARIATIONAL_VALUE) || defined(GENERATIVEQC_MN15_VARIATIONAL_VALUE)
  const double point[] = {rho[0], rho[1], gradient[0][0], gradient[0][1], gradient[0][2],
                          gradient[1][0], gradient[1][1], gradient[1][2], tau[0], tau[1]};
  const auto bind_stationary = [&](const auto& stationary) {
    out.valid = isfinite(stationary.energy);
    for (double partial : stationary.potential) out.valid = out.valid && isfinite(partial);
    if (!out.valid) return out;
    out.energy = stationary.energy;
    for (I spin = 0; spin < 2; ++spin) {
      out.rho[spin] = stationary.potential[spin];
      for (I axis = 0; axis < 3; ++axis)
        out.gradient[spin][axis] = stationary.potential[2 + 3 * spin + axis];
      out.kinetic[spin] = 0.5 * stationary.potential[8 + spin];
    }
    return out;
  };
#if defined(GENERATIVEQC_M062X_VARIATIONAL_VALUE)
  if (functional == kCudaM062XVariationalDomain)
    return bind_stationary(generated::m06_2x_stationary_value(point));
#endif
#if defined(GENERATIVEQC_MN15_VARIATIONAL_VALUE)
  if (functional == kCudaMN15VariationalDomain)
    return bind_stationary(generated::mn15_stationary_value(point));
#endif
#endif
  double sigma[3]{};
  for (I k = 0; k < 3; ++k) {
    sigma[0] += gradient[0][k] * gradient[0][k];
    sigma[1] += gradient[0][k] * gradient[1][k];
    sigma[2] += gradient[1][k] * gradient[1][k];
  }

  if (generated::split_hybrid_registered(functional)) {
    const auto raw = generated::evaluate_split_hybrid(
        functional, rho[0], rho[1], sigma[0], sigma[1], sigma[2], tau[0], tau[1], equal_spin);
    out.valid = raw.matched && isfinite(raw.energy_density);
    for (double derivative : raw.feature_derivative)
      out.valid = out.valid && isfinite(derivative);
    if (!out.valid) return out;
    out.energy = raw.energy_density;
    out.rho[0] = raw.feature_derivative[0];
    out.rho[1] = raw.feature_derivative[1];
    for (I k = 0; k < 3; ++k) {
      out.gradient[0][k] = 2.0 * raw.feature_derivative[2] * gradient[0][k] +
                           raw.feature_derivative[3] * gradient[1][k];
      out.gradient[1][k] = raw.feature_derivative[3] * gradient[0][k] +
                           2.0 * raw.feature_derivative[4] * gradient[1][k];
    }
    out.kinetic[0] = 0.5 * raw.feature_derivative[5];
    out.kinetic[1] = 0.5 * raw.feature_derivative[6];
    return out;
  }

  if (functional == static_cast<I>(SemilocalFamily::B3lyp)) {
    const auto raw = equal_spin
        ? generated::b3lyp_device_equal_spin(rho[0], rho[1], sigma[0], sigma[1], sigma[2])
        : generated::b3lyp_device(rho[0], rho[1], sigma[0], sigma[1], sigma[2]);
    out.valid = isfinite(raw.energy_density);
    for (double derivative : raw.feature_derivative)
      out.valid = out.valid && isfinite(derivative);
    if (!out.valid) return out;
    out.energy = raw.energy_density;
    out.rho[0] = raw.feature_derivative[0];
    out.rho[1] = raw.feature_derivative[1];
    for (I k = 0; k < 3; ++k) {
      out.gradient[0][k] = 2.0 * raw.feature_derivative[2] * gradient[0][k] +
                           raw.feature_derivative[3] * gradient[1][k];
      out.gradient[1][k] = raw.feature_derivative[3] * gradient[0][k] +
                           2.0 * raw.feature_derivative[4] * gradient[1][k];
    }
    return out;
  }

  if (functional == static_cast<I>(SemilocalFamily::Wb97mv)) {
    if (total < generated::kWb97mvDeviceDensityThreshold) return out;
    double work_rho[2]{
        fmax(generated::kWb97mvDeviceDensityThreshold, rho[0]),
        fmax(generated::kWb97mvDeviceDensityThreshold, rho[1]),
    };
    const double sigma_floor =
        generated::kWb97mvDeviceSigmaThreshold * generated::kWb97mvDeviceSigmaThreshold;
    double work_sigma[3]{fmax(sigma_floor, sigma[0]), sigma[1],
                         fmax(sigma_floor, sigma[2])};
    const double sigma_average = 0.5 * (work_sigma[0] + work_sigma[2]);
    work_sigma[1] = fmax(-sigma_average, fmin(sigma_average, work_sigma[1]));
    double work_tau[2]{
        fmax(generated::kWb97mvDeviceTauThreshold, tau[0]),
        fmax(generated::kWb97mvDeviceTauThreshold, tau[1]),
    };
    const auto raw = equal_spin
        ? generated::wb97mv_device_equal_spin(
            work_rho[0], work_rho[1], work_sigma[0], work_sigma[1], work_sigma[2],
            work_tau[0], work_tau[1])
        : generated::wb97mv_device(
            work_rho[0], work_rho[1], work_sigma[0], work_sigma[1], work_sigma[2],
            work_tau[0], work_tau[1]);
    out.valid = isfinite(raw.energy_density);
    for (double derivative : raw.feature_derivative)
      out.valid = out.valid && isfinite(derivative);
    if (!out.valid) return out;
    out.energy = raw.energy_density;
    out.rho[0] = raw.feature_derivative[0];
    out.rho[1] = raw.feature_derivative[1];
    for (I k = 0; k < 3; ++k) {
      out.gradient[0][k] = 2.0 * raw.feature_derivative[2] * gradient[0][k] +
                           raw.feature_derivative[3] * gradient[1][k];
      out.gradient[1][k] = raw.feature_derivative[3] * gradient[0][k] +
                           2.0 * raw.feature_derivative[4] * gradient[1][k];
    }
    out.kinetic[0] = 0.5 * raw.feature_derivative[5];
    out.kinetic[1] = 0.5 * raw.feature_derivative[6];
    return out;
  }

  if (functional == static_cast<I>(SemilocalFamily::GqcRxn3c)) {
    if (total < generated::kGqcRxn3cDeviceDensityThreshold) return out;
    double work_rho[2]{
        fmax(generated::kGqcRxn3cDeviceDensityThreshold, rho[0]),
        fmax(generated::kGqcRxn3cDeviceDensityThreshold, rho[1]),
    };
    const double sigma_floor =
        generated::kGqcRxn3cDeviceSigmaThreshold * generated::kGqcRxn3cDeviceSigmaThreshold;
    double work_sigma[3]{fmax(sigma_floor, sigma[0]), sigma[1],
                         fmax(sigma_floor, sigma[2])};
    const double sigma_average = 0.5 * (work_sigma[0] + work_sigma[2]);
    work_sigma[1] = fmax(-sigma_average, fmin(sigma_average, work_sigma[1]));
    double work_tau[2]{
        fmax(generated::kGqcRxn3cDeviceTauThreshold, tau[0]),
        fmax(generated::kGqcRxn3cDeviceTauThreshold, tau[1]),
    };
    const auto raw = equal_spin
        ? generated::gqc_rxn3c_device_equal_spin(
            work_rho[0], work_rho[1], work_sigma[0], work_sigma[1], work_sigma[2],
            work_tau[0], work_tau[1])
        : generated::gqc_rxn3c_device(
            work_rho[0], work_rho[1], work_sigma[0], work_sigma[1], work_sigma[2],
            work_tau[0], work_tau[1]);
    out.valid = isfinite(raw.energy_density);
    for (double derivative : raw.feature_derivative)
      out.valid = out.valid && isfinite(derivative);
    if (!out.valid) return out;
    out.energy = raw.energy_density;
    out.rho[0] = raw.feature_derivative[0];
    out.rho[1] = raw.feature_derivative[1];
    for (I k = 0; k < 3; ++k) {
      out.gradient[0][k] = 2.0 * raw.feature_derivative[2] * gradient[0][k] +
                           raw.feature_derivative[3] * gradient[1][k];
      out.gradient[1][k] = raw.feature_derivative[3] * gradient[0][k] +
                           2.0 * raw.feature_derivative[4] * gradient[1][k];
    }
    out.kinetic[0] = 0.5 * raw.feature_derivative[5];
    out.kinetic[1] = 0.5 * raw.feature_derivative[6];
    return out;
  }

#if defined(GENERATIVEQC_R2SCAN_VARIATIONAL_VALUE)
  if (functional == kCudaR2scanVariationalDomain) {
  const double point[] = {rho[0], rho[1], gradient[0][0], gradient[0][1], gradient[0][2],
                          gradient[1][0], gradient[1][1], gradient[1][2], tau[0], tau[1]};
  const auto stationary = generated::r2scan_stationary_value(point);
  out.valid = isfinite(stationary.energy);
  for (double partial : stationary.potential) out.valid = out.valid && isfinite(partial);
  if (!out.valid) return out;
  out.energy = stationary.energy;
  for (I spin = 0; spin < 2; ++spin) {
    out.rho[spin] = stationary.potential[spin];
    for (I axis = 0; axis < 3; ++axis)
      out.gradient[spin][axis] = stationary.potential[2 + 3 * spin + axis];
    // This weak form consumes vtau/2, unlike the Hessian feature adjoint.
    out.kinetic[spin] = 0.5 * stationary.potential[8 + spin];
  }
  return out;
  }
#endif
  if (functional != static_cast<I>(SemilocalFamily::R2scan)) {
    out.valid = false;
    return out;
  }
  // Match the host r2SCAN smooth-vacuum continuation.
  constexpr double tail_low = 1.0e-56, tail_high = 1.0e-52;
  if (total <= tail_low) return out;
  auto raw = equal_spin
      ? generated::r2scan_device_equal_spin(rho[0], rho[1], sigma[0], sigma[1], sigma[2], tau[0], tau[1])
      : generated::r2scan_device(rho[0], rho[1], sigma[0], sigma[1], sigma[2], tau[0], tau[1]);
  out.valid = isfinite(raw.energy_density);
  for (double derivative : raw.feature_derivative) out.valid = out.valid && isfinite(derivative);
  if (!out.valid) return out;
  if (total < tail_high) {
    generativeqc::dft::point::detail::apply_r2scan_tail(
        total, raw.energy_density, raw.feature_derivative);
  }
  out.energy = raw.energy_density;
  out.rho[0] = raw.feature_derivative[0];
  out.rho[1] = raw.feature_derivative[1];
  for (I k = 0; k < 3; ++k) {
    out.gradient[0][k] = 2.0 * raw.feature_derivative[2] * gradient[0][k] +
                         raw.feature_derivative[3] * gradient[1][k];
    out.gradient[1][k] = raw.feature_derivative[3] * gradient[0][k] +
                         2.0 * raw.feature_derivative[4] * gradient[1][k];
  }
  out.kinetic[0] = 0.5 * raw.feature_derivative[5];
  out.kinetic[1] = 0.5 * raw.feature_derivative[6];
  return out;
}

// The immutable plan's admitted consumer is a compile-time fact. Keep spin as
// a layout argument to bound AOT growth while pruning unrelated point algebra
// before register allocation. All variants reuse the canonical point source.
template <I static_family>
struct CuratedPointEvaluator {
  __device__ static DevicePointValue physical_point(
      I functional, const double rho[2], const double gradient[2][3], const double tau[2],
      double exchange_scale, double correlation_scale) {
    return evaluate_semilocal_point<false, static_family>(functional, rho, gradient, tau,
                                    exchange_scale, correlation_scale);
  }
  __device__ static DevicePointValue response_point(
      const double* features, const double* delta, I point, I count, I spins,
      I feature_terms, I functional, double exchange_scale, double correlation_scale) {
    return cuda_xc_detail::response_point<static_family>(
        features, delta, point, count, spins, feature_terms, functional,
        exchange_scale, correlation_scale);
  }
};

@POINT_TRAVERSAL@

struct MixedPbePointEvaluator {
  __device__ static DevicePointValue physical_point(
      I, const double rho[2], const double gradient[2][3], const double[2],
      double exchange_scale, double correlation_scale) {
    return from_point(point::evaluate_pbe_full_mixed(
        true, rho, gradient, exchange_scale, correlation_scale).value);
  }
};

template <bool batched>
__global__ void evaluate_mixed_pbe_points(
    const double* features, const double* weights, I count, I spins,
    double* coefficients, double* totals, int* error, I functional,
    double exchange_scale, double correlation_scale, I tile_points) {
  evaluate_point_tiles<4, false, batched, MixedPbePointEvaluator>(
      features, weights, count, spins, coefficients, totals, error, functional,
      exchange_scale, correlation_scale, nullptr, tile_points);
}

void launch_mixed_pbe_points(
    cudaStream_t stream, const double* features, const double* weights,
    std::size_t count, std::size_t spins, double* coefficients, double* totals,
    int* error, std::uint32_t functional, double exchange_scale,
    double correlation_scale, const double* delta) {
  if (spins != 1 || functional != static_cast<I>(SemilocalFamily::Pbe) || delta)
    throw std::invalid_argument("mixed PBE points require physical restricted PBE");
  evaluate_mixed_pbe_points<false><<<generativeqc_tensor::blocks(count, 128), 128, 0, stream>>>(
      features, weights, count, spins, coefficients, totals, error, functional,
      exchange_scale, correlation_scale, 0);
}

void launch_mixed_pbe_point_batches(
    cudaStream_t stream, const double* features, const double* weights,
    std::size_t count, std::size_t spins, double* coefficients, double* totals,
    int* error, std::uint32_t functional, double exchange_scale,
    double correlation_scale, std::size_t tile_points) {
  if (spins != 1 || functional != static_cast<I>(SemilocalFamily::Pbe) || !tile_points)
    throw std::invalid_argument("mixed PBE batches require physical restricted PBE");
  evaluate_mixed_pbe_points<true><<<generativeqc_tensor::blocks(count, 128), 128, 0, stream>>>(
      features, weights, count, spins, coefficients, totals, error, functional,
      exchange_scale, correlation_scale, tile_points);
}

template <I feature_terms, bool response, bool batched = false, I static_family = -1>
__global__ void evaluate_points(const double* input_features, const double* input_weights,
                                I domain_count, I spins, double* output_coefficients,
                                double* output_totals, int* error,
                                I functional, double exchange_scale, double correlation_scale,
                                const double* delta, I tile_points = 0) {
  static_assert(static_family < 0 || static_family == static_cast<I>(SemilocalFamily::Pbe));
  evaluate_point_tiles<feature_terms, response, batched, CuratedPointEvaluator<static_family>>(
      input_features, input_weights, domain_count, spins, output_coefficients,
      output_totals, error, functional, exchange_scale, correlation_scale, delta,
      tile_points);
}

template <I bound_functional>
struct EqualSpinPointEvaluator {
  __device__ static DevicePointValue physical_point(
      I, const double rho[2], const double gradient[2][3], const double tau[2],
      double exchange_scale, double correlation_scale) {
    return evaluate_semilocal_point<true, bound_functional>(bound_functional, rho, gradient, tau,
                                         exchange_scale, correlation_scale);
  }
};

// RKS already binds its family here, so both prepared PBE family policies share
// this equal-spin entry. Response remains on its qualified polarized program.
template <I feature_terms, bool batched, I bound_functional>
__global__ void evaluate_equal_spin_points(
    const double* features, const double* weights, I count, I spins,
    double* coefficients, double* totals, int* error, I functional,
    double exchange_scale, double correlation_scale, const double*, I tile_points) {
  evaluate_point_tiles<feature_terms, false, batched, EqualSpinPointEvaluator<bound_functional>>(
      features, weights, count, spins, coefficients, totals, error, functional,
      exchange_scale, correlation_scale, nullptr, tile_points);
}

@EQUAL_SPIN_POINT_SELECTOR@

@EQUAL_SPIN_POINT_DISPATCH@

@POINT_FEATURE_TERMS@

// Select launch geometry by ingredient shape, never by functional identity.
// Point lanes are independent; changing the block width does not reorder sums.
constexpr I point_threads(I feature_terms, bool response = false) {
  return feature_terms == 4 && !response ? 32 : 128;
}

template <I functional, bool response, bool specialized = false>
void launch_points(cudaStream_t stream, const double* features, const double* weights,
                   std::size_t count, std::size_t spins, double* coefficients,
                   double* point_totals, int* error, std::uint32_t runtime_functional,
                   double exchange_scale, double correlation_scale, const double* delta) {
  if (runtime_functional != functional)
    throw std::invalid_argument("static CUDA XC launcher received a different functional");
  static_assert(!specialized || functional == static_cast<I>(SemilocalFamily::Pbe));
  constexpr I feature_terms = point_feature_terms(functional);
  constexpr I threads = point_threads(feature_terms, response);
  if constexpr (!response) {
    if (use_equal_spin_points(spins)) {
      launch_equal_spin_points<feature_terms, threads, false>(
          stream, features, weights, count, spins, coefficients, point_totals, error,
          runtime_functional, exchange_scale, correlation_scale);
      return;
    }
  }
  evaluate_points<feature_terms, response, false, specialized ? functional : -1>
      <<<generativeqc_tensor::blocks(count, threads), threads, 0, stream>>>(
          features, weights, count, spins, coefficients, point_totals, error, runtime_functional,
          exchange_scale, correlation_scale, delta);
}

template <I feature_terms>
void launch_split_hybrid_points(
    cudaStream_t stream, const double* features, const double* weights, std::size_t count,
    std::size_t spins, double* coefficients, double* point_totals, int* error,
    std::uint32_t functional, double exchange_scale, double correlation_scale,
    const double* delta) {
  static_assert(feature_terms == 4 || feature_terms == 5);
  if (!generated::split_hybrid_registered(functional) ||
      generated::split_hybrid_is_mgga(functional) != (feature_terms == 5))
    throw std::invalid_argument("split-hybrid CUDA launcher received an incompatible code");
  constexpr I threads = point_threads(feature_terms);
  if (use_equal_spin_points(spins)) {
    launch_equal_spin_points<feature_terms, threads, false>(
        stream, features, weights, count, spins, coefficients, point_totals, error,
        functional, exchange_scale, correlation_scale);
    return;
  }
  evaluate_points<feature_terms, false>
      <<<generativeqc_tensor::blocks(count, threads), threads, 0, stream>>>(
          features, weights, count, spins, coefficients, point_totals, error, functional,
          exchange_scale, correlation_scale, delta);
}

template <I feature_terms, I threads, bool specialized = false>
void launch_point_batches(cudaStream_t stream, const double* features, const double* weights,
                          std::size_t count, std::size_t spins, double* coefficients,
                          double* point_totals, int* error, std::uint32_t functional,
                          double exchange_scale, double correlation_scale,
                          std::size_t tile_points) {
  static_assert(!specialized || feature_terms == 4);
  if (specialized && functional != static_cast<I>(SemilocalFamily::Pbe))
    throw std::invalid_argument("specialized CUDA XC batch launcher requires PBE");
  if (use_equal_spin_points(spins)) {
    launch_equal_spin_points<feature_terms, threads, true>(
        stream, features, weights, count, spins, coefficients, point_totals, error,
        functional, exchange_scale, correlation_scale, tile_points);
    return;
  }
  evaluate_points<feature_terms, false, true,
                  specialized ? static_cast<I>(SemilocalFamily::Pbe) : -1>
      <<<generativeqc_tensor::blocks(count, threads), threads, 0, stream>>>(
          features, weights, count, spins, coefficients, point_totals, error, functional,
          exchange_scale, correlation_scale, nullptr, tile_points);
}

__global__ void assemble_potential(const double* ao, const double* coefficients,
                                   const double* weights, I n, I count, I spins, I feature_terms,
                                   double* potential, int* error, const size_t* ao_ids = nullptr,
                                   I full_n = 0) {
  if (!full_n) full_n = n;
  const I stride = count * n;
  for (I i = I(blockIdx.x) * blockDim.x + threadIdx.x; i < spins * n * n;
       i += I(blockDim.x) * gridDim.x) {
    const I spin = i / (n * n), mu = i / n % n, nu = i % n;
    if (mu > nu) continue;
    double value = 0.0;
    for (I p = 0; p < count; ++p) {
      const double a = ao[p * n + mu], b = ao[p * n + nu];
      double integrand = coefficients[spin * feature_terms * count + p] * a * b;
      if (feature_terms >= 4)
        for (I k = 0; k < 3; ++k)
          integrand +=
              coefficients[(spin * feature_terms + k + 1) * count + p] *
              (ao[(k + 1) * stride + p * n + mu] * b + a * ao[(k + 1) * stride + p * n + nu]);
      if (feature_terms == 5)
        for (I k = 0; k < 3; ++k)
          integrand += coefficients[(spin * feature_terms + 4) * count + p] *
                       ao[(k + 1) * stride + p * n + mu] * ao[(k + 1) * stride + p * n + nu];
      value += weights[p] * integrand;
    }
    // Unique local indices make the scatter race-free within a tile; tiles
    // are serialized on the owner's stream. The full matrix is precleared.
    const I row = ao_ids ? ao_ids[mu] : mu, col = ao_ids ? ao_ids[nu] : nu;
    const I index = (spin * full_n + row) * full_n + col;
    value = finite(potential[index] + value, error, 3);
    potential[index] = value;
    potential[(spin * full_n + col) * full_n + row] = value;
  }
}

__global__ void accumulate_totals(const double* point_totals, I count, double* totals, int* error) {
  const I channel = threadIdx.x;
  if (channel >= 3) return;
  double value = 0.0;
  for (I p = 0; p < count; ++p) value += point_totals[channel * count + p];
  totals[channel] = finite(totals[channel] + value, error, 3);
}
@COMPENSATED_TOTALS@
}  // namespace
@POINT_DISPATCH@
}  // namespace generativeqc::dft::cuda_xc_detail
"""


_point_program_start = _NATIVE_XC_CONTRACTION_KERNELS.index("@DEVICE_POINT_VALUE@")
_point_program_end = _NATIVE_XC_CONTRACTION_KERNELS.index(
    "__global__ void assemble_potential("
)
_NATIVE_XC_POINT_PROGRAM = _NATIVE_XC_CONTRACTION_KERNELS[
    _point_program_start:_point_program_end
]
_NATIVE_XC_CONTRACTION_KERNELS = (
    _NATIVE_XC_CONTRACTION_KERNELS[:_point_program_start]
    + "@POINT_PROGRAM@"
    + _NATIVE_XC_CONTRACTION_KERNELS[_point_program_end:]
)
del _point_program_start, _point_program_end


def _curated_cpp_code(code: int) -> str:
    record = SEMILOCAL_FAMILY_BY_CODE[code]
    return f"semilocal_family_code(SemilocalFamily::{record['symbol']})"


def _point_feature_terms(record: typing.Mapping[str, typing.Any]) -> int:
    """Project resident Cartesian feature width from admitted ingredients."""
    return 5 if record["requires_tau"] else 4 if record["requires_gradient"] else 1


def _native_point_consumers() -> tuple[tuple[str, int], ...]:
    """Census every admitted point consumer without importing scientific XC."""
    return tuple(
        (_curated_cpp_code(record["code"]), _point_feature_terms(record))
        for record in SEMILOCAL_FAMILIES
        if record["cuda_ks"]
    ) + tuple(
        (f"0x{code:x}U", feature_terms)
        for code, feature_terms in SPLIT_HYBRID_POINT_CONSUMERS
    )


_VARIATIONAL_SPLIT_HYBRID_DOMAINS = tuple(
    (f"GENERATIVEQC_{tag}_VARIATIONAL_VALUE", f"kCuda{tag}VariationalDomain")
    for tag in ("M062X", "MN15")
)


def emit_native_xc_point_feature_terms() -> str:
    """Emit compile-time shapes from the same census used by bound dispatch."""
    lines = [
        "constexpr I point_feature_terms(std::uint32_t functional) {",
        "  switch (functional) {",
    ]
    for code, terms in _native_point_consumers():
        lines.append(f"    case {code}: return {terms};")
    lines.extend(
        (
            "#if defined(GENERATIVEQC_R2SCAN_VARIATIONAL_VALUE)",
            "    case kCudaR2scanVariationalDomain: return 5;",
            "#endif",
        )
    )
    for macro, domain in _VARIATIONAL_SPLIT_HYBRID_DOMAINS:
        lines.extend(
            (f"#if defined({macro})", f"    case {domain}: return 5;", "#endif")
        )
    lines.extend(
        (
            "    default:",
            '      throw std::invalid_argument("unsupported CUDA XC point features");',
            "  }",
            "}",
        )
    )
    return "\n".join(lines)


def emit_native_equal_spin_point_dispatch() -> str:
    """Bind the admitted functional before device register allocation.

    Feature width alone cannot prune unrelated GGA/MGGA expressions: the
    incumbent kernel receives a runtime functional argument. The equal-spin
    candidate resolves that same registered code on the host and instantiates
    only its canonical point algebra. Width mismatches and non-RKS producers
    fail before launch; there is no changed formula or resource allocation.
    """
    records = _native_point_consumers()
    lines = [
        "// The RKS producer proves equal spin inputs; the registry proves the exact algebra.",
        "template <I feature_terms, I threads, bool batched>",
        "void launch_equal_spin_points(",
        "    cudaStream_t stream, const double* features, const double* weights,",
        "    std::size_t count, std::size_t spins, double* coefficients,",
        "    double* point_totals, int* error, std::uint32_t functional,",
        "    double exchange_scale, double correlation_scale, std::size_t tile_points = 0) {",
        "  if (spins != 1)",
        '    throw std::invalid_argument("equal-spin CUDA XC requires its RKS producer");',
        "  switch (functional) {",
    ]
    for code, feature_terms in records:
        lines.extend(
            (
                f"    case {code}:",
                f"      if constexpr (feature_terms == {feature_terms}) {{",
                f"        evaluate_equal_spin_points<feature_terms, batched, {code}>",
                "            <<<generativeqc_tensor::blocks(count, threads), threads, 0, stream>>>(",
                "                features, weights, count, spins, coefficients, point_totals, error,",
                "                functional, exchange_scale, correlation_scale, nullptr, tile_points);",
                "        return;",
                "      }",
                "      break;",
            )
        )
    lines.extend(
        (
            "#if defined(GENERATIVEQC_R2SCAN_VARIATIONAL_VALUE)",
            "    case kCudaR2scanVariationalDomain:",
            "      if constexpr (feature_terms == 5) {",
            "        evaluate_equal_spin_points<5, batched, kCudaR2scanVariationalDomain>",
            "            <<<generativeqc_tensor::blocks(count, threads), threads, 0, stream>>>(",
            "                features, weights, count, spins, coefficients, point_totals, error,",
            "                functional, exchange_scale, correlation_scale, nullptr, tile_points);",
            "        return;",
            "      }",
            "      break;",
            "#endif",
        )
    )
    for macro, domain in _VARIATIONAL_SPLIT_HYBRID_DOMAINS:
        lines.extend(
            (
                f"#if defined({macro})",
                f"    case {domain}:",
                "      if constexpr (feature_terms == 5) {",
                f"        evaluate_equal_spin_points<5, batched, {domain}>",
                "            <<<generativeqc_tensor::blocks(count, threads), threads, 0, stream>>>(",
                "                features, weights, count, spins, coefficients, point_totals, error,",
                "                functional, exchange_scale, correlation_scale, nullptr, tile_points);",
                "        return;",
                "      }",
                "      break;",
                "#endif",
            )
        )
    lines.extend(
        (
            "    default:",
            "      break;",
            "  }",
            '  throw std::invalid_argument("incompatible equal-spin CUDA XC functional/features");',
            "}",
        )
    )
    return "\n".join(lines)


def emit_native_xc_point_dispatch() -> str:
    """Resolve point entries from the generated semilocal capability census."""
    physical = tuple(
        (
            item["code"],
            False,
            bool(item["cuda_ks"]),
            item["cuda_fast_paths"]["mixed_density_precision"] == "qualified",
        )
        for item in SEMILOCAL_FAMILIES
        if item["cuda_ks"]
    )
    responses = tuple(
        (item["code"], True, False, False)
        for item in SEMILOCAL_FAMILIES
        if item["cuda_fast_paths"]["response"] == "qualified"
    )
    consumers = physical + responses
    lines = [
        "bool pbe_point_specialization_enabled() {",
        '  const char* value = std::getenv("GENERATIVEQC_CUDA_XC_PBE_POINT_SPECIALIZATION");',
        "  if (!value || (value[0] == '0' && value[1] == '\\0')) return false;",
        "  if (value[0] == '1' && value[1] == '\\0') return true;",
        '  throw std::invalid_argument("invalid CUDA XC PBE point specialization switch");',
        "}",
        "",
        "CudaXcPointLauncher mixed_pbe_point_launcher() { return &launch_mixed_pbe_points; }",
        "CudaXcPointBatchLauncher mixed_pbe_point_batch_launcher() { return &launch_mixed_pbe_point_batches; }",
        "CudaXcPointBinding resolve_point_binding(std::uint32_t functional, bool response) {",
        "#if defined(GENERATIVEQC_R2SCAN_VARIATIONAL_VALUE)",
        "  if (!response && functional == kCudaR2scanVariationalDomain)",
        "    return {&launch_points<kCudaR2scanVariationalDomain, false>, &launch_point_batches<5, 128>, nullptr};",
        "#endif",
    ]
    for macro, domain in _VARIATIONAL_SPLIT_HYBRID_DOMAINS:
        lines.extend(
            (
                f"#if defined({macro})",
                f"  if (!response && functional == {domain})",
                f"    return {{&launch_points<{domain}, false>, nullptr, nullptr}};",
                "#endif",
            )
        )
    for functional, response, _, _ in consumers:
        consumer = "true" if response else "false"
        record = SEMILOCAL_FAMILY_BY_CODE[functional]
        code = _curated_cpp_code(functional)
        terms = _point_feature_terms(record)
        threads = 32 if terms == 4 else 128
        launch = f"&launch_points<{code}, {consumer}>"
        batch = "nullptr" if response else f"&launch_point_batches<{terms}, {threads}>"
        lines.append(f"  if (functional == {code} && response == {consumer}) {{")
        if record["symbol"] == "Pbe":
            specialized_batch = (
                "nullptr"
                if response
                else f"&launch_point_batches<{terms}, {threads}, true>"
            )
            lines.extend(
                (
                    "    if (pbe_point_specialization_enabled())",
                    f"      return {{&launch_points<{code}, {consumer}, true>, {specialized_batch}, nullptr}};",
                )
            )
        lines.extend((f"    return {{{launch}, {batch}, nullptr}};", "  }"))
    lines.extend(
        (
            "  if (!response && generated::split_hybrid_registered(functional))",
            "    return generated::split_hybrid_is_mgga(functional)",
            "               ? CudaXcPointBinding{&launch_split_hybrid_points<5>, &launch_point_batches<5, 128>, nullptr}",
            "               : CudaXcPointBinding{&launch_split_hybrid_points<4>, &launch_point_batches<4, 32>, nullptr};",
            "  if (!response)",
            "    if (const auto* program = generated::automatic_cuda_point_entry(functional))",
            "      return {program->launch, nullptr, program};",
            '  throw std::invalid_argument("unsupported CUDA XC point consumer");',
            "}",
            "",
            "CudaXcPointCapabilities resolve_point_capabilities(std::uint32_t functional,",
            "                                                        bool response) {",
            "#if defined(GENERATIVEQC_R2SCAN_VARIATIONAL_VALUE)",
            "  if (!response && functional == kCudaR2scanVariationalDomain) return {true, false};",
            "#endif",
        )
    )
    for macro, domain in _VARIATIONAL_SPLIT_HYBRID_DOMAINS:
        lines.extend(
            (
                f"#if defined({macro})",
                f"  if (!response && functional == {domain}) return {{false, false}};",
                "#endif",
            )
        )
    for functional, response, local_ao, mixed_density in consumers:
        consumer = "true" if response else "false"
        local = "true" if local_ao else "false"
        mixed = "true" if mixed_density else "false"
        code = _curated_cpp_code(functional)
        lines.append(
            f"  if (functional == {code} && response == {consumer}) "
            f"return {{{local}, {mixed}}};"
        )
    lines.extend(
        (
            "  if (!response && generated::split_hybrid_registered(functional))",
            "    return {generated::split_hybrid_fp64_local_ao(functional), false};",
            "  if (!response && generated::automatic_cuda_point_entry(functional))",
            "    // AO selection changes only density/matrix traversal; the registered",
            "    // physical point ABI and its component-local policies are unchanged.",
            "    return {true, false};",
            '  throw std::invalid_argument("unsupported CUDA XC point consumer");',
            "}",
        )
    )
    return "\n".join(lines) + "\n"


def emit_native_xc_point_program() -> str:
    """Emit the production point ABI, canonical adapters and launch contracts.

    Native integration and compiled host qualification consume this same
    program. Emission is independent of runtime policy settings and devices.
    """
    return (
        _NATIVE_XC_POINT_PROGRAM.replace(
            "@DEVICE_POINT_VALUE@", emit_device_point_value()
        )
        .replace("@POINT_TRAVERSAL@", emit_point_traversal())
        .replace("@EQUAL_SPIN_POINT_SELECTOR@", emit_equal_spin_point_selector())
        .replace("@EQUAL_SPIN_POINT_DISPATCH@", emit_native_equal_spin_point_dispatch())
        .replace("@POINT_FEATURE_TERMS@", emit_native_xc_point_feature_terms())
    )


def emit_native_xc_contraction_kernels(
    matrix_schedule: XcMatrixSchedule = DEFAULT_XC_MATRIX_SCHEDULE,
) -> str:
    """Emit resident XC kernels for one explicit compiler matrix schedule."""

    if not isinstance(matrix_schedule, XcMatrixSchedule):
        raise TypeError("native XC contraction emission requires XcMatrixSchedule")
    from .xc_point_batch_cuda import emit_native_xc_point_batch_plan
    from .xc_tile_batch_cuda import emit_native_xc_tile_batches

    return (
        _NATIVE_XC_CONTRACTION_KERNELS.replace(
            "@POINT_PROGRAM@", emit_native_xc_point_program()
        )
        .replace("@COMPENSATED_TOTALS@", emit_compensated_xc_totals())
        .replace(
            "@POINT_DISPATCH@",
            emit_native_xc_point_dispatch()
            + "\n"
            + emit_native_xc_point_batch_plan(matrix_schedule),
        )
        + emit_native_xc_matrix_schedule(
            matrix_schedule, density_source=_NATIVE_XC_CONTRACTION_KERNELS
        )
        + emit_native_xc_tile_batches(matrix_schedule)
    )


def _emit_ao_radial_kernels(*, selection_only: bool = False) -> str:
    """Emit fixed 4/10-jet producers without runtime-indexed accumulators.

    Each output retains the scalar kernel's primitive/Cartesian-term sum and
    multiplication order. Share the radial factor and identical axis DAG calls,
    not products or accumulated contributions. Axis DAGs remain noinline; 1/20
    jets retain the bounded scalar fallback. Selection-only kernels share this
    arithmetic emitter, but publish tile bitmasks rather than an AO panel.
    Every jet is checked even after a column has already been selected.
    """
    kernels = []
    for scalar in ("double",) if selection_only else ("double", "float"):
        narrow = (
            (lambda value: value)
            if scalar == "double"
            else (lambda value: f"static_cast<float>({value})")
        )
        suffix = "" if scalar == "double" else "_fp32"
        zero = "0.0" if scalar == "double" else "0.0f"
        for jets in (1, 4, 10, 20) if selection_only else (4, 10):
            lines = [
                f"__global__ void ao_radial_kernel_{jets}{suffix}(",
                "    const double* basis, I natom, I nprimitive, I nao, const double* points,",
                "    I npoint, double* output, int* error, const size_t* ao_ids) {",
                "  const double* primitives = basis + 3 * natom;",
                "  const double* records = primitives + 2 * nprimitive;",
                "  const I stride = npoint * nao;",
                "  for (I index = I(blockIdx.x) * blockDim.x + threadIdx.x; index < stride;",
                "       index += I(blockDim.x) * gridDim.x) {",
                "    const I ao = index % nao, point = index / nao;",
                "    const double* record = records + 16 * (ao_ids ? ao_ids[ao] : ao);",
                "    const I atom = static_cast<I>(record[0]);",
                "    // Subtract in FP64 before narrowing local coordinates, including FP32.",
            ]
            if selection_only:
                lines = [
                    f"__global__ void ao_exact_mask_kernel_{jets}(",
                    "    const double* basis, I natom, I nprimitive, I nao, const double* points,",
                    "    I npoint, size_t tile_points, double cutoff, unsigned* masks, int* error) {",
                    "  const double* primitives = basis + 3 * natom;",
                    "  const double* records = primitives + 2 * nprimitive;",
                    "  const I words = (nao + 31) / 32, padded_aos = 32 * words;",
                    "  for (I index = I(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "       index < npoint * padded_aos; index += I(blockDim.x) * gridDim.x) {",
                    "    const I ao = index % padded_aos, point = index / padded_aos;",
                    "    if (ao == 0 && (!isfinite(points[3 * point]) ||",
                    "        !isfinite(points[3 * point + 1]) || !isfinite(points[3 * point + 2])))",
                    "      atomicExch(error, 1);",
                    "    bool retained = false;",
                    "    if (ao < nao) {",
                    "    const double* record = records + 16 * ao;",
                    "    const I atom = static_cast<I>(record[0]);",
                ]
            for axis, offset in zip("xyz", range(3), strict=True):
                delta = f"points[3 * point + {offset}] - basis[3 * atom + {offset}]"
                lines.append(f"    const {scalar} {axis} = {narrow(delta)};")
            lines.extend(
                (
                    f"    const {scalar} r2 = x * x + y * y + z * z;",
                    "    const I first = static_cast<I>(record[1]), end = first + static_cast<I>(record[2]);",
                    *(f"    {scalar} value{jet} = {zero};" for jet in range(jets)),
                    "    for (I p = first; p < end; ++p) {",
                    f"      const {scalar} alpha = {narrow('primitives[2 * p]')};",
                    f"      const {scalar} radial = {narrow('primitives[2 * p + 1]')} * exp(-alpha * r2);",
                    f"      if (radial == {zero}) continue;",
                    "      for (int term = 0; term < static_cast<int>(record[3]); ++term) {",
                )
            )
            # Reuse exact scalar DAG results inside each primitive/Cartesian
            # term. Computing them after the radial underflow guard preserves
            # the scalar producer's finite-publication and overflow behavior.
            axis_orders = range({1: 1, 4: 2, 10: 3, 20: 4}[jets])
            for axis_name, offset in zip("xyz", range(4, 7), strict=True):
                for derivative_order in axis_orders:
                    lines.append(
                        f"        const {scalar} axis_{axis_name}{derivative_order} = "
                        f"axis_jet(static_cast<int>(record[{offset} + 4 * term]), "
                        f"{derivative_order}, alpha, {axis_name});"
                    )
            for jet, derivative in enumerate(
                jet_indices(3 if jets == 20 else 2)[:jets]
            ):
                lines.append(
                    f"        value{jet} += radial * {narrow('record[7 + 4 * term]')} *"
                )
                for axis_name, order in zip("xyz", derivative, strict=True):
                    ending = ";" if axis_name == "z" else " *"
                    lines.append(f"            axis_{axis_name}{order}{ending}")
            lines.extend(("      }", "    }"))
            for jet in range(jets):
                value = (
                    f"value{jet}"
                    if scalar == "double"
                    else f"static_cast<double>(value{jet})"
                )
                if selection_only:
                    lines.append(f"    if (!isfinite({value})) atomicExch(error, 1);")
                    lines.append(f"    retained |= fabs({value}) > cutoff;")
                else:
                    lines.append(
                        f"    output[{jet} * stride + index] = finite({value}, error, 0);"
                    )
            if selection_only:
                lines.extend(
                    (
                        "    }",
                        "    const unsigned mask = __ballot_sync(0xffffffff, retained);",
                        "    if (threadIdx.x % 32 == 0 && mask)",
                        "      atomicOr(masks + (point / tile_points) * words + ao / 32, mask);",
                    )
                )
            lines.extend(("  }", "}", ""))
            kernels.append("\n".join(lines))
    return "\n".join(kernels)


def _emit_ao_schedule(*, ao_radial_reuse: bool) -> str:
    lines = [
        "// Compiler-owned radial-reuse schedule; runtime owns buffers and stream.",
        "void scheduled_ao(cudaStream_t stream, const double* basis, I natom, I nprimitive,",
        "                  I nao, const double* points, I npoint, I jets, double* output,",
        "                  int* error, const size_t* ao_ids, bool fp32 = false) {",
        "  if (!npoint || !nao || !jets) return;",
    ]
    for jets in (4, 10) if ao_radial_reuse else ():
        lines.append(f"  if (jets == {jets}) {{")
        for fp32 in (True, False):
            lines.append("    if (fp32)" if fp32 else "    else")
            suffix = "_fp32" if fp32 else ""
            lines.extend(
                (
                    f"      ao_radial_kernel_{jets}{suffix}<<<blocks(npoint * nao, 128), 128, 0, stream>>>(",
                    "          basis, natom, nprimitive, nao, points, npoint, output, error, ao_ids);",
                )
            )
        lines.extend(("    return;", "  }"))
    lines.extend(
        (
            "  // Keep the one-jet path and order-three/other supported fallback bounded.",
            "  if (fp32)",
            "    ao_kernel_fp32<<<blocks(jets * npoint * nao, 128), 128, 0, stream>>>(",
            "        basis, natom, nprimitive, nao, points, npoint, jets, output, error, ao_ids);",
            "  else",
            "    ao_kernel<<<blocks(jets * npoint * nao, 128), 128, 0, stream>>>(",
            "        basis, natom, nprimitive, nao, points, npoint, jets, output, error, ao_ids);",
            "}",
        )
    )
    return "\n".join(lines)


def emit_grid_scientific_kernels(
    *, ao_radial_reuse: bool = False, xc_kernel: typing.Any = None
) -> str:
    """Emit AO/feature kernels; radial reuse requires explicit qualification opt-in."""
    if type(ao_radial_reuse) is not bool:
        raise TypeError("AO radial-reuse selector must be boolean")
    from .envelope_cuda import emit_ao_region_screen_cuda

    return (
        _GRID_SCIENTIFIC_KERNELS.replace(
            "@AO_RADIAL_KERNELS@", _emit_ao_radial_kernels() if ao_radial_reuse else ""
        )
        .replace("@SPATIAL_XC@", grid_xc_extension(xc_kernel))
        .replace("@SPATIAL_XC_ASSEMBLY@", emit_spatial_xc_assembly())
        .replace("@SPATIAL_XC_BATCHES@", emit_spatial_xc_batches())
        .replace("@AO_SCHEDULE@", _emit_ao_schedule(ao_radial_reuse=ao_radial_reuse))
        + emit_ao_region_screen_cuda()
        + "namespace {\n"
        + _emit_ao_radial_kernels(selection_only=True)
        + "}\n"
    )


def emit_grid_policy() -> typing.Any:
    """Emit through-f/order-three AO factors and spin feature contractions.

    The same policy serves dense and selected-column execution. Adding an AO
    domain needs a compiler change rather than another native scientific body.
    """
    lines = [
        "// Generated by generativeqc_compiler.dft.ao_cuda; do not edit.",
        "#include <cmath>",
        "namespace generativeqc_grid_policy {",
    ]
    # Both precision variants lower the same symbolic AO DAG.  The explicit
    # float emitter keeps literals and temporaries in FP32 instead of computing
    # the strict expression in FP64 and truncating only the stored panel.
    for scalar_type in ("double", "float"):
        arguments = (
            "int l, int d, double a, double x"
            if scalar_type == "double"
            else "int l, int d, float a, float x"
        )
        lines.extend(
            (
                # This common order-three evaluator otherwise inlines three
                # copies of its branch temporaries into AO traversal.
                f"__device__ __noinline__ {scalar_type} axis_jet({arguments}) {{",
                "  switch (4*l+d) {",
            )
        )
        for power in range(4):
            for derivative in range(4):
                graph, root = axis_expression(power, derivative)
                graph, (root,) = graph.apply_algebra_form(
                    (root,), AlgebraForm.FACTORED_NARY
                )
                emitter = CudaEmitter(graph, {}, scalar_type=scalar_type)
                emitter.emit((root,))
                lines.append(f"  case {4 * power + derivative}: {{")
                lines.extend(emitter.lines)
                lines.extend((f"    return {emitter.reference(root)};", "  }"))
        lines.extend(("  }", "  return NAN;", "}"))
    domain = ",".join("{" + ",".join(map(str, d)) + "}" for d in jet_indices(3))
    lines.append(f"__constant__ int derivatives[20][3] = {{{domain}}};")
    lines.extend(
        (
            emit_feature_policy(device=True).rstrip("\n"),
            emit_feature_policy(device=True, scalar_type="float").rstrip("\n"),
            "}",
            "",
        )
    )
    return "\n".join(lines)


def emit_grid_source(
    *,
    native_ks: typing.Any = False,
    xc_kernel: typing.Any = None,
    ao_radial_reuse: bool = False,
    xc_matrix_schedule: XcMatrixSchedule = DEFAULT_XC_MATRIX_SCHEDULE,
) -> typing.Any:
    """Compose one AO policy with the grid runtime and optional resident KS glue.

    The native library additionally instantiates its borrowed-buffer XC kernels.
    JIT grid owners retain their own ABI and arena without that native extension.
    The selected matrix and AO schedules are embedded in generated source identity.
    AO radial reuse is an internal opt-in until device/endpoint qualification.
    """
    if not isinstance(xc_matrix_schedule, XcMatrixSchedule):
        raise TypeError("grid source emission requires XcMatrixSchedule")
    if not native_ks and xc_matrix_schedule != DEFAULT_XC_MATRIX_SCHEDULE:
        raise ValueError("non-default XC matrix schedules require native KS emission")
    if native_ks and xc_kernel is not None:
        raise ValueError("custom spatial XC does not change native KS admission")
    policy = emit_grid_policy()
    from .indexed_layout_native import emit_native_ao_grid_binding

    source = (
        policy
        + emit_grid_scientific_kernels(
            ao_radial_reuse=ao_radial_reuse, xc_kernel=xc_kernel
        )
        + emit_grid_contraction()
        + emit_grid_contraction(dtype="float32", suffix="_fp32")
        + emit_native_ao_grid_binding()
        + '#include "cuda_grid.cu"\n'
    )
    if native_ks:
        source += emit_native_xc_contraction_kernels(xc_matrix_schedule)
        source += '#include "cuda_xc_kernels.cuh"\n'
    return (
        source,
        canonical_hash({"schema": "generativeqc.grid-policy.v1", "source": source}),
        (
            asset_path("src/dft/cuda_grid.cu"),
            asset_path("src/dft/cuda_grid_api.hpp"),
            asset_path("src/dft/cuda_grid_storage.hpp"),
            asset_path("src/dft/cuda_grid_xc_batch.cuh"),
            asset_path("src/dft/cuda_xc_tile.hpp"),
            asset_path("src/dft/ao_grid_work.hpp"),
            asset_path("src/tensor/cuda_runtime.cuh"),
            asset_path("src/runtime/bounded_workspace.hpp"),
            asset_path("src/runtime/cuda_resources.cuh"),
            asset_path("src/runtime/cuda_device_scope.hpp"),
            asset_path("src/runtime/resource_cuda.cuh"),
            asset_path("src/runtime/resource_ledger.hpp"),
            asset_path("src/runtime/resource_usage.hpp"),
            asset_path("src/runtime/residency_boundaries.hpp"),
            asset_path("src/runtime/residency_observer.hpp"),
            asset_path("src/dft/grid_task_view.cuh"),
            asset_path("src/dft/xc_point.hpp"),
            asset_path("src/dft/generated_point_ad.hpp"),
            asset_path("src/dft/xc_point_mixed.hpp"),
            asset_path("src/dft/semilocal_family.hpp"),
            asset_path("src/dft/xc_capabilities.hpp"),
            asset_path("src/tensor/cuda_error.hpp"),
            asset_path("src/tensor/cuda_contraction_selection.cuh"),
            asset_path("src/tensor/cuda_contraction.cuh"),
            asset_path("src/tensor/native_contraction.hpp"),
            asset_path("src/runtime/lowering_binding.hpp"),
            asset_path("src/runtime/execution_precision.hpp"),
            asset_path("src/runtime/allocation_measurement.hpp"),
            asset_path("src/tensor/metrics.hpp"),
            asset_path("include/generativeqc/c_api/types.h"),
            asset_path("include/generativeqc/c_api/scf_dft_types.h"),
            asset_path("include/generativeqc/c_api/resources_cbs.h"),
            asset_path("include/generativeqc/c_api/response.h"),
            asset_path("include/generativeqc/c_api/system_hf.h"),
            asset_path("include/generativeqc/c_api/calculation_batch.h"),
            asset_path("include/generativeqc/c_api/dispersion_nonlocal.h"),
            asset_path("include/generativeqc/generativeqc.h"),
        ),
    )
