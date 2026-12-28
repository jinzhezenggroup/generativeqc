#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "api/error.hpp"
#include "generated_ecp_ao.cuh"
#include "integrals/ecp_cuda.hpp"
#include "integrals/ecp_f12_catalog.hpp"
#include "molecule/basis.hpp"
#include "runtime/bounded_workspace.hpp"
#include "runtime/cuda_resources.cuh"
#include "runtime/resource_cuda.cuh"

namespace generativeqc::integrals {
namespace {
static_assert(sizeof(EcpSpherePoint::harmonics) / sizeof(double) == generated::ecp_projector_count);
constexpr int projector_count = generated::ecp_projector_count;
static_assert(projector_count == 16);
struct Primitive {
  double exponent, coefficient;
};
struct Component {
  unsigned x, y, z;
  double coefficient;
};
struct AO {
  int atom, primitive_offset, primitive_count, term_count;
  double x, y, z;
  Component components[molecule::kMaximumF12AoExpansionTerms];
};
struct Four {
  double v[4];
};
__device__ inline double warp_reduce_sum(double val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}
__global__ void evaluate_ao(const AO* aos, const Primitive* primitives,
                            const EcpSpherePoint* sphere, const EcpRadialPoint* radial, int n,
                            int nq, int nr, double cx, double cy, double cz, bool derivatives,
                            Four* values) {
  // Grid is (nr * n, ceil(nq / 128)) so every thread in a block evaluates the
  // same (r, a) pair with coalesced sphere/output accesses and zero warp
  // divergence across AO shell types or primitive counts.
  const int ra = static_cast<int>(blockIdx.x);
  const int q =
      static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (ra >= nr * n || q >= nq) return;
  const int a = ra % n;
  const int r = ra / n;
  values[static_cast<std::size_t>(ra) * nq + q] = generated::ecp_evaluate_ao<Four>(
      aos[a], primitives, sphere[q], radial[r].r, cx, cy, cz, derivatives);
}
template <bool Derivatives>
__global__ void project(const Four* values, const EcpSpherePoint* sphere, int n, int nq, int nr,
                        Four* projections) {
  // One 16x16 block per (r, a) computes all 16 spherical-harmonic projections
  // in a single pass over values[(r*n + a)*nq .. +nq), cutting global memory
  // reads of values by 16x and coalescing sphere[q].harmonics[0..15] across tx.
  constexpr int kComponents = Derivatives ? 4 : 1;
  constexpr int kQTile = 16;
  __shared__ double s_val[kComponents][kQTile];
  __shared__ double s_w[kQTile];
  __shared__ double s_red[kComponents][kQTile][projector_count + 1];

  const int ra = static_cast<int>(blockIdx.x);
  if (ra >= nr * n) return;
  const int m = static_cast<int>(threadIdx.x);
  const int ql = static_cast<int>(threadIdx.y);
  const Four* row = values + static_cast<std::size_t>(ra) * nq;

  double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
  for (int q0 = 0; q0 < nq; q0 += kQTile) {
    if (ql == 0) {
      const int q = q0 + m;
      if (q < nq) {
        s_w[m] = sphere[q].weight;
        const Four v = row[q];
        s_val[0][m] = v.v[0];
        if constexpr (Derivatives) {
          s_val[1][m] = v.v[1];
          s_val[2][m] = v.v[2];
          s_val[3][m] = v.v[3];
        }
      } else {
        s_w[m] = 0.0;
        s_val[0][m] = 0.0;
        if constexpr (Derivatives) {
          s_val[1][m] = 0.0;
          s_val[2][m] = 0.0;
          s_val[3][m] = 0.0;
        }
      }
    }
    __syncthreads();
    const int q = q0 + ql;
    if (q < nq) {
      const double w = s_w[ql];
      const double h = sphere[q].harmonics[m];
      acc0 += generated::ecp_projection_term(w, h, s_val[0][ql]);
      if constexpr (Derivatives) {
        acc1 += generated::ecp_projection_term(w, h, s_val[1][ql]);
        acc2 += generated::ecp_projection_term(w, h, s_val[2][ql]);
        acc3 += generated::ecp_projection_term(w, h, s_val[3][ql]);
      }
    }
    __syncthreads();
  }

  s_red[0][ql][m] = acc0;
  if constexpr (Derivatives) {
    s_red[1][ql][m] = acc1;
    s_red[2][ql][m] = acc2;
    s_red[3][ql][m] = acc3;
  }
  __syncthreads();
  for (int offset = kQTile / 2; offset > 0; offset >>= 1) {
    if (ql < offset) {
      s_red[0][ql][m] += s_red[0][ql + offset][m];
      if constexpr (Derivatives) {
        s_red[1][ql][m] += s_red[1][ql + offset][m];
        s_red[2][ql][m] += s_red[2][ql + offset][m];
        s_red[3][ql][m] += s_red[3][ql + offset][m];
      }
    }
    __syncthreads();
  }
  if (ql == 0) {
    Four out{};
    out.v[0] = s_red[0][0][m];
    if constexpr (Derivatives) {
      out.v[1] = s_red[1][0][m];
      out.v[2] = s_red[2][0][m];
      out.v[3] = s_red[3][0][m];
    }
    projections[static_cast<std::size_t>(ra) * projector_count + m] = out;
  }
}

template <bool Derivatives>
__global__ void contract_tiled(const AO* aos, const core::EcpTerm* terms, int nt,
                               const EcpSpherePoint* sphere, const EcpRadialPoint* radii,
                               const Four* values, const Four* projections, int n, int nq, int nr,
                               int center, int ncoord, int q_splits, bool allow_nonlocal,
                               double* output) {
  constexpr int kTile = 16;
  constexpr int kQChunk = 16;
  constexpr int kComponents = Derivatives ? 4 : 1;
  constexpr int kPotentialChannels = generated::ecp_max_projector_angular + 2;

  // Bank-conflict-free shared tiles [comp][q_local][ao_local] (padded stride 17).
  // Reused for both local angular quadrature chunks (16 points) and nonlocal
  // spherical-harmonic projector contractions (16 projectors), reducing global
  // reads of both values and projections by 16x vs per-pair loads.
  __shared__ double s_wa[kComponents][kQChunk][kTile + 1];
  __shared__ double s_vb[kComponents][kQChunk][kTile + 1];
  __shared__ double s_pot[kPotentialChannels];

  // Decode upper-triangle 16x16 block tile index (a_tile >= b_tile).
  const int tile_idx = static_cast<int>(blockIdx.x);
  int a_tile = static_cast<int>((sqrt(8.0 * static_cast<double>(tile_idx) + 1.0) - 1.0) * 0.5);
  while ((a_tile + 1) * (a_tile + 2) / 2 <= tile_idx) ++a_tile;
  while (a_tile * (a_tile + 1) / 2 > tile_idx) --a_tile;
  const int b_tile = tile_idx - a_tile * (a_tile + 1) / 2;

  const int q_stripe = static_cast<int>(blockIdx.y);
  const int q_begin = (nq * q_stripe) / q_splits;
  const int q_end = (nq * (q_stripe + 1)) / q_splits;

  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int a_base = a_tile * kTile;
  const int b_base = b_tile * kTile;
  const bool diag_tile = (a_base == b_base);
  const int a = a_base + ty;
  const int b = b_base + tx;
  const bool valid_pair = (a < n) && (b < n) && (b <= a);

  const int size = n * n;
  const int stride = size * (1 + ncoord);
  const int atom_a = valid_pair ? aos[a].atom : 0;
  const int atom_b = valid_pair ? aos[b].atom : 0;
  const bool use_atomic = q_splits > 1;

  auto accumulate_out = [&](double* dst, double val) {
    if (use_atomic) {
      atomicAdd(dst, val);
    } else {
      *dst += val;
    }
  };

  // Accumulate both local and nonlocal contributions across all nr radial points
  // in registers before flushing once to global output, cutting global writes
  // and atomicAdd traffic by nr x.
  double acc0 = 0.0;
  double acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
  double acc4 = 0.0, acc5 = 0.0, acc6 = 0.0;
  double nl0 = 0.0;
  double nl1 = 0.0, nl2 = 0.0, nl3 = 0.0;
  double nl4 = 0.0, nl5 = 0.0, nl6 = 0.0;
  bool any_local = false;
  bool any_nonlocal = false;

  const int load_a = a_base + ty;
  const int load_b = b_base + ty;

  for (int r = 0; r < nr; ++r) {
    if (tx == 0 && ty == 0) {
      generated::ecp_potentials(terms, nt, radii[r], center, s_pot);
    }
    __syncthreads();

    const std::size_t r_ao_base = static_cast<std::size_t>(r) * n;

    // 1. Local ECP channel: tiled 16x16 contraction over [q_begin, q_end).
    const double pot0 = s_pot[0];
    if (pot0 != 0.0) {
      any_local = true;
      for (int q0 = q_begin; q0 < q_end; q0 += kQChunk) {
        const int q_len = (q_end - q0 < kQChunk) ? (q_end - q0) : kQChunk;
        const int q = q0 + tx;
        const bool q_valid = tx < q_len;
        const double w = q_valid ? (pot0 * sphere[q].weight) : 0.0;

        if (q_valid && load_a < n) {
          const Four va = values[(r_ao_base + load_a) * nq + q];
          s_wa[0][tx][ty] = w * va.v[0];
          if constexpr (Derivatives) {
            s_wa[1][tx][ty] = w * va.v[1];
            s_wa[2][tx][ty] = w * va.v[2];
            s_wa[3][tx][ty] = w * va.v[3];
          }
          if (diag_tile) {
            s_vb[0][tx][ty] = va.v[0];
            if constexpr (Derivatives) {
              s_vb[1][tx][ty] = va.v[1];
              s_vb[2][tx][ty] = va.v[2];
              s_vb[3][tx][ty] = va.v[3];
            }
          }
        } else {
          s_wa[0][tx][ty] = 0.0;
          if constexpr (Derivatives) {
            s_wa[1][tx][ty] = 0.0;
            s_wa[2][tx][ty] = 0.0;
            s_wa[3][tx][ty] = 0.0;
          }
          if (diag_tile) {
            s_vb[0][tx][ty] = 0.0;
            if constexpr (Derivatives) {
              s_vb[1][tx][ty] = 0.0;
              s_vb[2][tx][ty] = 0.0;
              s_vb[3][tx][ty] = 0.0;
            }
          }
        }

        if (!diag_tile) {
          if (q_valid && load_b < n) {
            const Four vb = values[(r_ao_base + load_b) * nq + q];
            s_vb[0][tx][ty] = vb.v[0];
            if constexpr (Derivatives) {
              s_vb[1][tx][ty] = vb.v[1];
              s_vb[2][tx][ty] = vb.v[2];
              s_vb[3][tx][ty] = vb.v[3];
            }
          } else {
            s_vb[0][tx][ty] = 0.0;
            if constexpr (Derivatives) {
              s_vb[1][tx][ty] = 0.0;
              s_vb[2][tx][ty] = 0.0;
              s_vb[3][tx][ty] = 0.0;
            }
          }
        }
        __syncthreads();

        if (valid_pair) {
          if constexpr (Derivatives) {
#pragma unroll
            for (int ql = 0; ql < kQChunk; ++ql) {
              const double wa0 = s_wa[0][ql][ty];
              const double vb0 = s_vb[0][ql][tx];
              acc0 += wa0 * vb0;
              acc1 += s_wa[1][ql][ty] * vb0;
              acc2 += s_wa[2][ql][ty] * vb0;
              acc3 += s_wa[3][ql][ty] * vb0;
              acc4 += wa0 * s_vb[1][ql][tx];
              acc5 += wa0 * s_vb[2][ql][tx];
              acc6 += wa0 * s_vb[3][ql][tx];
            }
          } else {
#pragma unroll
            for (int ql = 0; ql < kQChunk; ++ql) {
              acc0 += s_wa[0][ql][ty] * s_vb[0][ql][tx];
            }
          }
        }
        __syncthreads();
      }
    }

    // 2. Nonlocal projector channels (16 projectors): tiled in shared memory
    // once per pair by q_stripe == 0 (no q dependence, zero atomic contention).
    if (allow_nonlocal && q_stripe == 0 &&
        (s_pot[1] != 0.0 || s_pot[2] != 0.0 || s_pot[3] != 0.0 || s_pot[4] != 0.0)) {
      any_nonlocal = true;
      // Channel mapping matches generated::ecp_contract_potentials:
      // m=0 -> l=0 (s_pot[1]), m=1..3 -> l=1 (s_pot[2]),
      // m=4..8 -> l=2 (s_pot[3]), m=9..15 -> l=3 (s_pot[4]).
      const double pm = (tx == 0) ? s_pot[1] : (tx < 4) ? s_pot[2] : (tx < 9) ? s_pot[3] : s_pot[4];

      if (load_a < n) {
        const Four pa = projections[(r_ao_base + load_a) * projector_count + tx];
        s_wa[0][tx][ty] = pm * pa.v[0];
        if constexpr (Derivatives) {
          s_wa[1][tx][ty] = pm * pa.v[1];
          s_wa[2][tx][ty] = pm * pa.v[2];
          s_wa[3][tx][ty] = pm * pa.v[3];
        }
        if (diag_tile) {
          s_vb[0][tx][ty] = pa.v[0];
          if constexpr (Derivatives) {
            s_vb[1][tx][ty] = pa.v[1];
            s_vb[2][tx][ty] = pa.v[2];
            s_vb[3][tx][ty] = pa.v[3];
          }
        }
      } else {
        s_wa[0][tx][ty] = 0.0;
        if constexpr (Derivatives) {
          s_wa[1][tx][ty] = 0.0;
          s_wa[2][tx][ty] = 0.0;
          s_wa[3][tx][ty] = 0.0;
        }
        if (diag_tile) {
          s_vb[0][tx][ty] = 0.0;
          if constexpr (Derivatives) {
            s_vb[1][tx][ty] = 0.0;
            s_vb[2][tx][ty] = 0.0;
            s_vb[3][tx][ty] = 0.0;
          }
        }
      }

      if (!diag_tile) {
        if (load_b < n) {
          const Four pb = projections[(r_ao_base + load_b) * projector_count + tx];
          s_vb[0][tx][ty] = pb.v[0];
          if constexpr (Derivatives) {
            s_vb[1][tx][ty] = pb.v[1];
            s_vb[2][tx][ty] = pb.v[2];
            s_vb[3][tx][ty] = pb.v[3];
          }
        } else {
          s_vb[0][tx][ty] = 0.0;
          if constexpr (Derivatives) {
            s_vb[1][tx][ty] = 0.0;
            s_vb[2][tx][ty] = 0.0;
            s_vb[3][tx][ty] = 0.0;
          }
        }
      }
      __syncthreads();

      if (valid_pair) {
        if constexpr (Derivatives) {
#pragma unroll
          for (int m = 0; m < projector_count; ++m) {
            const double wa0 = s_wa[0][m][ty];
            const double vb0 = s_vb[0][m][tx];
            nl0 += wa0 * vb0;
            nl1 += s_wa[1][m][ty] * vb0;
            nl2 += s_wa[2][m][ty] * vb0;
            nl3 += s_wa[3][m][ty] * vb0;
            nl4 += wa0 * s_vb[1][m][tx];
            nl5 += wa0 * s_vb[2][m][tx];
            nl6 += wa0 * s_vb[3][m][tx];
          }
        } else {
#pragma unroll
          for (int m = 0; m < projector_count; ++m) {
            nl0 += s_wa[0][m][ty] * s_vb[0][m][tx];
          }
        }
      }
      __syncthreads();
    }
  }

  if (valid_pair && any_local) {
    double* out = output;
    for (int transpose = 0; transpose < (a == b ? 1 : 2); ++transpose) {
      const int item = transpose ? b * n + a : a * n + b;
      accumulate_out(out + item, acc0);
      if constexpr (Derivatives) {
        accumulate_out(out + (1 + atom_a * 3 + 0) * size + item, acc1);
        accumulate_out(out + (1 + atom_a * 3 + 1) * size + item, acc2);
        accumulate_out(out + (1 + atom_a * 3 + 2) * size + item, acc3);
        accumulate_out(out + (1 + atom_b * 3 + 0) * size + item, acc4);
        accumulate_out(out + (1 + atom_b * 3 + 1) * size + item, acc5);
        accumulate_out(out + (1 + atom_b * 3 + 2) * size + item, acc6);
        accumulate_out(out + (1 + center * 3 + 0) * size + item, -(acc1 + acc4));
        accumulate_out(out + (1 + center * 3 + 1) * size + item, -(acc2 + acc5));
        accumulate_out(out + (1 + center * 3 + 2) * size + item, -(acc3 + acc6));
      }
    }
  }

  if (valid_pair && any_nonlocal) {
    double* out = output + stride;
    for (int transpose = 0; transpose < (a == b ? 1 : 2); ++transpose) {
      const int item = transpose ? b * n + a : a * n + b;
      out[item] += nl0;
      if constexpr (Derivatives) {
        out[(1 + atom_a * 3 + 0) * size + item] += nl1;
        out[(1 + atom_a * 3 + 1) * size + item] += nl2;
        out[(1 + atom_a * 3 + 2) * size + item] += nl3;
        out[(1 + atom_b * 3 + 0) * size + item] += nl4;
        out[(1 + atom_b * 3 + 1) * size + item] += nl5;
        out[(1 + atom_b * 3 + 2) * size + item] += nl6;
        out[(1 + center * 3 + 0) * size + item] += -(nl1 + nl4);
        out[(1 + center * 3 + 1) * size + item] += -(nl2 + nl5);
        out[(1 + center * 3 + 2) * size + item] += -(nl3 + nl6);
      }
    }
  }
}
__global__ void consume_hcore(const double* output, int size, int ncoord, double* hcore) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size) return;
  const int stride = size * (1 + ncoord);
  hcore[i] = generated::ecp_add_operator(hcore[i], output[i], output[stride + i]);
}
__global__ void consume_forces(const double* output, int size, int ncoord, const double* density,
                               double* forces, double derivative_scale) {
  constexpr int kBlockThreads = 256;
  constexpr int kWarps = kBlockThreads / 32;
  __shared__ double s_warp[kWarps];
  const int coord = static_cast<int>(blockIdx.x);
  if (coord >= ncoord) return;
  const int stride = size * (1 + ncoord);
  const double* local = output + (1 + coord) * size;
  const double* nonlocal = output + stride + (1 + coord) * size;
  double sum = 0.0;
  for (int j = static_cast<int>(threadIdx.x); j < size; j += kBlockThreads) {
    sum += generated::ecp_weighted_term(density[j], local[j], nonlocal[j]);
  }
  sum = warp_reduce_sum(sum);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  if (lane == 0) s_warp[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    double block_sum = (lane < kWarps) ? s_warp[lane] : 0.0;
    block_sum = warp_reduce_sum(block_sum);
    if (lane == 0) {
      forces[coord] += derivative_scale * generated::ecp_energy_derivative_to_force(block_sum);
    }
  }
}
__global__ void contract_gradient_parts(const double* panels, int matrix, int coordinates,
                                        const double* alpha, const double* beta, double* output) {
  constexpr int kBlockThreads = 256;
  constexpr int kWarps = kBlockThreads / 32;
  __shared__ double s_warp[kWarps];
  const int slot = static_cast<int>(blockIdx.x);
  if (slot >= 2 * coordinates) return;
  const int part = slot / coordinates;
  const int coordinate = slot % coordinates;
  const auto* derivatives = panels + (part * (1 + coordinates) + 1 + coordinate) * matrix;
  double sum = 0.0;
  for (int pair = static_cast<int>(threadIdx.x); pair < matrix; pair += kBlockThreads) {
    const double weight = alpha[pair] + (beta ? beta[pair] : 0.0);
    sum += generated::ecp_weighted_term(weight, derivatives[pair], 0.0);
  }
  sum = warp_reduce_sum(sum);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  if (lane == 0) s_warp[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    double block_sum = (lane < kWarps) ? s_warp[lane] : 0.0;
    block_sum = warp_reduce_sum(block_sum);
    if (lane == 0) {
      output[slot] = block_sum;
    }
  }
}
struct CudaFailure {
  cudaError_t status;
};
void check(cudaError_t status) {
  if (status != cudaSuccess) throw CudaFailure{status};
}
// ECP callers may own resources on another device. Keep the thread's prior
// selection alive through cleanup, including failures after partial staging.
struct DeviceGuard {
  int previous{};
  DeviceGuard() { check(cudaGetDevice(&previous)); }
  ~DeviceGuard() { (void)cudaSetDevice(previous); }
};
generativeqc_status map_ecp_exception(std::string& detail) {
  try {
    throw;
  } catch (const CudaFailure& error) {
    detail = cudaGetErrorString(error.status);
    return error.status == cudaErrorMemoryAllocation ? GENERATIVEQC_STATUS_OUT_OF_MEMORY
                                                     : GENERATIVEQC_STATUS_CUDA_ERROR;
  } catch (...) {
    return api::map_exception(&detail);
  }
}
__global__ void check_grid(const double* coarse, const double* fine, int size, int stride,
                           int* failed) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 2 * stride) return;
  if (!generated::ecp_grid_pair_accepted(coarse[i], fine[i], (i % stride) >= size))
    atomicExch(failed, 1);
}
struct Arena {
  cudaStream_t stream;
  std::vector<void*> allocations;
  ~Arena() {
    (void)cudaStreamSynchronize(stream);
    for (auto p : allocations) (void)runtime::resource_cuda_free(p);
  }
  template <class T>
  T* allocate(std::size_t n, const T* source = nullptr) {
    void* pointer = nullptr;
    bool host_oom = false;
    const auto status = runtime::resource_cuda_malloc(&pointer, n * sizeof(T), &host_oom);
    // Registry metadata OOM shares CUDA's status but cannot authorize a radial
    // staging retry. The allocator has already released and uncharged storage.
    if (host_oom) throw std::bad_alloc();
    check(status);
    try {
      allocations.push_back(pointer);
    } catch (...) {
      (void)runtime::resource_cuda_free(pointer);
      throw;
    }
    if (source)
      check(cudaMemcpyAsync(pointer, source, n * sizeof(T), cudaMemcpyHostToDevice, stream));
    return static_cast<T*>(pointer);
  }
};
constexpr auto index_limit = static_cast<std::size_t>(std::numeric_limits<int>::max());

std::size_t ecp_panel_stride(const core::System& system, std::size_t aos, bool derivatives) {
  // Generated matrix/coordinate offsets are signed ints. Enforce that actual
  // representability constraint rather than a historical molecular-size cap.
  // The convergence kernel indexes both local/nonlocal panels, including
  // rounded-up launch lanes, with signed int arithmetic.
  constexpr auto panel_limit = (index_limit - 127) / 2;
  const auto atoms = system.atoms.size();
  // Values still pass signed center indices to the contraction kernel, but
  // only derivatives append three matrix panels per atom.
  if (!atoms || atoms - 1 > index_limit || !aos || aos > panel_limit / aos ||
      (derivatives && atoms > (panel_limit / (aos * aos) - 1) / 3) || system.ecp_terms.empty() ||
      system.ecp_terms.size() > index_limit)
    throw std::invalid_argument(
        "ECP CUDA matrix/coordinate offsets exceed the generated index type");
  return aos * aos * (1 + (derivatives ? 3 * atoms : 0));
}

unsigned ecp_radial_tile(std::size_t aos, std::size_t nodes, unsigned radial, unsigned polar) {
  const auto width = std::max<std::size_t>(nodes, projector_count);
  if (!nodes || aos > (index_limit - 127) / width)
    throw std::overflow_error("ECP angular staging exceeds the generated index type");
  return std::min<std::size_t>(std::min(radial, generated::ecp_cuda_radial_tile(aos, polar)),
                               (index_limit - 127) / (aos * width));
}

void run(const core::System& system, unsigned radial, unsigned polar, bool derivatives,
         cudaStream_t stream, EcpData* export_result, double* hcore, const double* density,
         double* forces, bool convergence = false, double derivative_scale = 1.0,
         const double* beta_density = nullptr, std::span<double> gradient = {},
         bool allow_cartesian_g_for_spherical_parent = false) {
  const auto n = molecule::ao_count(system);
  const auto stride = ecp_panel_stride(system, n, derivatives);
  const unsigned max_orbital_angular =
      is_qualified_small_core_mdf_ecp_system(system)
          ? std::min(6U, generated::ecp_max_orbital_angular)
          : (allow_cartesian_g_for_spherical_parent
                 ? std::min(4U, generated::ecp_max_orbital_angular)
                 : std::min(3U, generated::ecp_max_orbital_angular));
  std::vector<AO> aos;
  std::vector<Primitive> primitives;
  for (const auto& shell : system.shells) {
    if (shell.angular_momentum > max_orbital_angular)
      throw std::invalid_argument("ECP AO expansion exceeds validated domain");
    const auto& atom = system.atoms[shell.atom_index];
    const auto offset = primitives.size();
    if (shell.primitives.size() > index_limit || offset > index_limit - shell.primitives.size())
      throw std::overflow_error("ECP primitive offsets exceed the generated index type");
    for (const auto& p : shell.primitives) primitives.push_back({p.exponent, p.coefficient});
    for (const auto& expansion :
         molecule::ao_expansions(shell.angular_momentum, system.basis_representation)) {
      if (expansion.size() > molecule::kMaximumF12AoExpansionTerms)
        throw std::invalid_argument("ECP AO expansion exceeds validated domain");
      AO ao{static_cast<int>(shell.atom_index),
            static_cast<int>(offset),
            static_cast<int>(shell.primitives.size()),
            static_cast<int>(expansion.size()),
            atom.position[0],
            atom.position[1],
            atom.position[2],
            {}};
      for (unsigned t = 0; t < expansion.size(); ++t) {
        const auto& v = expansion[t];
        ao.components[t] = {v.component[0], v.component[1], v.component[2],
                            generated::ecp_component_coefficient(v.component[0], v.component[1],
                                                                 v.component[2], v.coefficient)};
      }
      aos.push_back(ao);
    }
  }
  const int ncoord = derivatives ? static_cast<int>(system.atoms.size() * 3) : 0;
  const std::size_t size = n * n;
  // The compiler schedule bounds staging independently of radial grid length.
  Arena arena{stream, {}};
  auto daos = arena.allocate(aos.size(), aos.data());
  auto dprimitives = arena.allocate(primitives.size(), primitives.data());
  auto dterms = arena.allocate(system.ecp_terms.size(), system.ecp_terms.data());
  auto output = arena.allocate<double>(2 * stride);
  auto evaluate_grid = [&](unsigned nr, unsigned na, double* destination) {
    std::vector<EcpRadialPoint> radial_grid;
    std::vector<EcpSpherePoint> sphere;
    ecp_quadrature(nr, na, radial_grid, sphere);
    unsigned tile = ecp_radial_tile(n, sphere.size(), nr, na);
    const int nq = sphere.size();
    // Keep per-center filtered radial tables alive past Arena destruction,
    // which synchronizes the stream before host buffers unwind.
    std::vector<std::vector<EcpRadialPoint>> active_radials(system.atoms.size());
    Arena grid{stream, {}};
    auto dsphere = grid.allocate(sphere.size(), sphere.data());
    auto dradii = grid.allocate<EcpRadialPoint>(radial_grid.size());
    Four* staging = nullptr;
    try {
      staging = grid.allocate<Four>(tile * n * (nq + projector_count));
    } catch (const CudaFailure& error) {
      if (error.status != cudaErrorMemoryAllocation || tile == 1) throw;
      // Optional batching may exhaust either the active ledger or the device.
      // A failed allocation owns no staging. Clear that OOM before retrying
      // the original bounded schedule; other CUDA/host errors propagate.
      (void)cudaGetLastError();
      tile = 1;
      staging = grid.allocate<Four>(n * (nq + projector_count));
    }
    auto values = staging;
    auto projections = staging + tile * n * nq;
    check(cudaMemsetAsync(destination, 0, 2 * stride * sizeof(double), stream));
    const unsigned tiles_1d = static_cast<unsigned>((n + 15) / 16);
    const unsigned ab_tiles = tiles_1d * (tiles_1d + 1) / 2;
    // Split angular quadrature across blocks so medium/small basis sets still
    // saturate wide GPUs while keeping shared-memory reuse at 16x.
    const unsigned max_q_splits = std::max(1u, static_cast<unsigned>(nq / 64));
    const unsigned target_q_splits = (340u + ab_tiles - 1u) / ab_tiles;
    const unsigned q_splits = std::min({16u, max_q_splits, std::max(1u, target_q_splits)});
    const dim3 contract_grid(ab_tiles, q_splits);
    const dim3 contract_block(16, 16);
    for (unsigned c = 0; c < system.atoms.size(); ++c) {
      const auto& atom = system.atoms[c];
      if (!atom.ecp_core) continue;
      // Skip radial layers where all ECP channel potentials vanish (matches
      // CPU ecp_grid_cpu::layer and avoids launching AO/projection/contraction
      // work on exponentially decayed outer radial shells).
      auto& center_radial = active_radials[c];
      center_radial.reserve(radial_grid.size());
      std::vector<std::uint8_t> center_has_nonlocal;
      center_has_nonlocal.reserve(radial_grid.size());
      for (const auto& point : radial_grid) {
        double potentials[generated::ecp_max_projector_angular + 2];
        generated::ecp_potentials(system.ecp_terms.data(),
                                  static_cast<int>(system.ecp_terms.size()), point,
                                  static_cast<int>(c), potentials);
        if (std::any_of(std::begin(potentials), std::end(potentials),
                        [](double v) { return v != 0.0; })) {
          center_radial.push_back(point);
          // Conservative IEEE-754 non-underflow bound for nonlocal terms on center c:
          // exp(-alpha * r^2) flushes strictly to 0.0 for alpha * r^2 >= 746.0 on all
          // IEEE-754 hardware, so skipping projection when false is exact.
          bool maybe_nonlocal = false;
          const double r2 = point.r * point.r;
          for (const auto& term : system.ecp_terms) {
            if (term.atom_index == c && term.channel >= 0 && term.coefficient != 0.0 &&
                term.exponent * r2 < 746.0) {
              maybe_nonlocal = true;
              break;
            }
          }
          center_has_nonlocal.push_back(maybe_nonlocal ? 1 : 0);
        }
      }
      if (center_radial.empty()) continue;
      check(cudaMemcpyAsync(dradii, center_radial.data(),
                            center_radial.size() * sizeof(EcpRadialPoint), cudaMemcpyHostToDevice,
                            stream));
      const auto active_nr = static_cast<unsigned>(center_radial.size());
      const unsigned q_blocks = static_cast<unsigned>((nq + 127) / 128);
      for (unsigned r = 0; r < active_nr; r += tile) {
        const unsigned count = std::min(tile, active_nr - r);
        const bool tile_has_nonlocal =
            std::any_of(center_has_nonlocal.begin() + r, center_has_nonlocal.begin() + r + count,
                        [](std::uint8_t flag) { return flag != 0; });
        evaluate_ao<<<dim3(count * static_cast<unsigned>(n), q_blocks), 128, 0, stream>>>(
            daos, dprimitives, dsphere, dradii + r, n, nq, count, atom.position[0],
            atom.position[1], atom.position[2], derivatives, values);
        if (tile_has_nonlocal) {
          if (derivatives) {
            project<true>
                <<<count* static_cast<unsigned>(n), dim3(projector_count, 16), 0, stream>>>(
                    values, dsphere, n, nq, count, projections);
          } else {
            project<false>
                <<<count* static_cast<unsigned>(n), dim3(projector_count, 16), 0, stream>>>(
                    values, dsphere, n, nq, count, projections);
          }
        }
        if (derivatives) {
          contract_tiled<true><<<contract_grid, contract_block, 0, stream>>>(
              daos, dterms, system.ecp_terms.size(), dsphere, dradii + r, values, projections, n,
              nq, count, c, ncoord, static_cast<int>(q_splits), tile_has_nonlocal, destination);
        } else {
          contract_tiled<false><<<contract_grid, contract_block, 0, stream>>>(
              daos, dterms, system.ecp_terms.size(), dsphere, dradii + r, values, projections, n,
              nq, count, c, ncoord, static_cast<int>(q_splits), tile_has_nonlocal, destination);
        }
        check(cudaPeekAtLastError());
      }
    }
    check(cudaStreamSynchronize(stream));
  };
  if (convergence) {
    auto coarse = arena.allocate<double>(2 * stride);
    evaluate_grid(generated::ecp_coarse_radial_points, generated::ecp_coarse_polar_points, coarse);
    evaluate_grid(generated::ecp_refined_radial_points, generated::ecp_refined_polar_points,
                  output);
    auto failed = arena.allocate<int>(1);
    check(cudaMemsetAsync(failed, 0, sizeof(int), stream));
    check_grid<<<(2 * stride + 127) / 128, 128, 0, stream>>>(coarse, output, size, stride, failed);
    check(cudaPeekAtLastError());
    int host_failed = 0;
    runtime::CudaStreamDrainGuard failed_drain(stream, true);
    check(cudaMemcpyAsync(&host_failed, failed, sizeof(int), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    failed_drain.disarm();
    if (host_failed && is_qualified_small_core_mdf_ecp_system(system)) {
      // Match CPU checked_ecp_integrals refined retry grid (320,64)/(448,88) for steep
      // remote Br/I MDF ECP shells under the exact same convergence gate.
      evaluate_grid(320U, 64U, coarse);
      evaluate_grid(448U, 88U, output);
      check(cudaMemsetAsync(failed, 0, sizeof(int), stream));
      check_grid<<<(2 * stride + 127) / 128, 128, 0, stream>>>(coarse, output, size, stride,
                                                               failed);
      check(cudaPeekAtLastError());
      host_failed = 0;
      failed_drain.arm();
      check(cudaMemcpyAsync(&host_failed, failed, sizeof(int), cudaMemcpyDeviceToHost, stream));
      check(cudaStreamSynchronize(stream));
      failed_drain.disarm();
    }
    if (host_failed)
      throw std::runtime_error(
          "ECP quadrature convergence gate failed; input outside validated execution domain");
  } else {
    evaluate_grid(radial, polar, output);
  }
  if (hcore) {
    consume_hcore<<<(size + 127) / 128, 128, 0, stream>>>(output, size, ncoord, hcore);
    check(cudaPeekAtLastError());
  }
  if (forces && ncoord > 0) {
    consume_forces<<<ncoord, 256, 0, stream>>>(output, size, ncoord, density, forces,
                                               derivative_scale);
    check(cudaPeekAtLastError());
  }
  if (!gradient.empty()) {
    auto* compact = arena.allocate<double>(gradient.size());
    contract_gradient_parts<<<gradient.size(), 256, 0, stream>>>(output, size, ncoord, density,
                                                                 beta_density, compact);
    check(cudaPeekAtLastError());
    check(cudaMemcpyAsync(gradient.data(), compact, gradient.size_bytes(), cudaMemcpyDeviceToHost,
                          stream));
  }
  if (export_result) {
    auto& out = *export_result;
    out = EcpData{n,
                  static_cast<std::size_t>(ncoord),
                  std::vector<double>(size),
                  std::vector<double>(size),
                  std::vector<double>(size * ncoord),
                  std::vector<double>(size * ncoord)};
    check(cudaMemcpyAsync(out.local.data(), output, size * sizeof(double), cudaMemcpyDeviceToHost,
                          stream));
    check(cudaMemcpyAsync(out.nonlocal.data(), output + stride, size * sizeof(double),
                          cudaMemcpyDeviceToHost, stream));
    if (ncoord) {
      check(cudaMemcpyAsync(out.local_derivative.data(), output + size,
                            size * ncoord * sizeof(double), cudaMemcpyDeviceToHost, stream));
      check(cudaMemcpyAsync(out.nonlocal_derivative.data(), output + stride + size,
                            size * ncoord * sizeof(double), cudaMemcpyDeviceToHost, stream));
    }
  }
  check(cudaStreamSynchronize(stream));
}
}  // namespace

EcpCudaAddCapacity quote_ecp_cuda_add(const core::System& system, bool derivatives) {
  if (system.ecp_terms.empty()) return {};
  using runtime::size_add;
  using runtime::size_mul;
  const auto aos = molecule::ao_count(system);
  const auto stride = ecp_panel_stride(system, aos, derivatives);
  const bool qualified_mdf = is_qualified_small_core_mdf_ecp_system(system);
  const unsigned max_orbital_angular = qualified_mdf
                                           ? std::min(6U, generated::ecp_max_orbital_angular)
                                           : std::min(3U, generated::ecp_max_orbital_angular);
  std::size_t primitives{};
  for (const auto& shell : system.shells) {
    if (shell.angular_momentum > max_orbital_angular)
      throw std::invalid_argument("ECP AO expansion exceeds validated domain");
    primitives = size_add(primitives, shell.primitives.size());
    if (primitives > index_limit)
      throw std::overflow_error("ECP primitive offsets exceed the generated index type");
    for (const auto& expansion :
         molecule::ao_expansions(shell.angular_momentum, system.basis_representation))
      if (expansion.size() > molecule::kMaximumF12AoExpansionTerms)
        throw std::invalid_argument("ECP AO expansion exceeds validated domain");
  }
  const auto ao_bytes =
      size_add(size_mul(aos, sizeof(AO)), size_mul(primitives, sizeof(Primitive)));
  const auto metadata =
      size_add(ao_bytes, size_mul(system.ecp_terms.size(), sizeof(core::EcpTerm)));
  const auto output = size_mul(stride, 4 * sizeof(double));  // local/nonlocal, coarse/refined
  const auto grid = [&](unsigned radial, unsigned polar) {
    const auto nodes = size_mul(2, size_mul(polar, polar));
    const auto tile = ecp_radial_tile(aos, nodes, radial, polar);
    const auto grid_data =
        size_add(size_mul(nodes, sizeof(EcpSpherePoint)), size_mul(radial, sizeof(EcpRadialPoint)));
    const auto staging =
        size_mul(size_mul(tile, aos), size_mul(nodes + projector_count, sizeof(Four)));
    // The host also keeps the temporary roots and quadrature weights. Allow
    // for vector growth in the packers, not a second copy of the device panels.
    return EcpCudaAddCapacity{size_add(grid_data, staging),
                              size_add(size_mul(4, grid_data), size_mul(radial + polar, 64))};
  };
  const auto coarse = grid(generated::ecp_coarse_radial_points, generated::ecp_coarse_polar_points);
  const auto fine = grid(generated::ecp_refined_radial_points, generated::ecp_refined_polar_points);
  std::size_t peak_grid_device = std::max(coarse.device_bytes, fine.device_bytes);
  std::size_t peak_grid_host = std::max(coarse.host_staging_bytes, fine.host_staging_bytes);
  if (qualified_mdf) {
    // Include the bounded (320,64)/(448,88) refined retry grids evaluated in run()
    // while the outer convergence failure flag remains live on device.
    const auto retry_coarse = grid(320U, 64U);
    const auto retry_fine = grid(448U, 88U);
    peak_grid_device = std::max({peak_grid_device, size_add(retry_coarse.device_bytes, sizeof(int)),
                                 size_add(retry_fine.device_bytes, sizeof(int))});
    peak_grid_host =
        std::max({peak_grid_host, retry_coarse.host_staging_bytes, retry_fine.host_staging_bytes});
  }
  return {size_add(size_add(metadata, output), std::max(peak_grid_device, sizeof(int))),
          size_add(size_mul(4, ao_bytes), peak_grid_host)};
}

EcpCudaAddCapacity quote_ecp_cuda_gradient(const core::System& system) {
  auto capacity = quote_ecp_cuda_add(system, true);
  capacity.device_bytes = runtime::size_add(
      capacity.device_bytes, runtime::size_mul(system.atoms.size(), 6 * sizeof(double)));
  return capacity;
}

generativeqc_status ecp_gradient_cuda(int device, const core::System& system, void* stream,
                                      std::span<const double> alpha, std::span<const double> beta,
                                      std::span<double> output, std::size_t maximum_device_bytes,
                                      std::string& detail) {
  try {
    const auto aos = molecule::ao_count(system);
    const auto matrix = runtime::size_mul(aos, aos);
    if (!stream || !alpha.data() || alpha.size() != matrix ||
        (!beta.empty() && beta.size() != matrix) || system.ecp_terms.empty() ||
        output.size() != runtime::size_mul(system.atoms.size(), 6))
      throw std::invalid_argument("invalid CUDA ECP stationary gradient binding");
    if (quote_ecp_cuda_gradient(system).device_bytes > maximum_device_bytes) throw std::bad_alloc();
    DeviceGuard device_guard;
    check(cudaSetDevice(device));
    run(system, 0, 0, true, static_cast<cudaStream_t>(stream), nullptr, nullptr, alpha.data(),
        nullptr, true, 1.0, beta.empty() ? nullptr : beta.data(), output);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return map_ecp_exception(detail);
  }
}

generativeqc_status ecp_integrals_cuda(int device, const core::System& system, unsigned radial,
                                       unsigned polar, bool derivatives, EcpData& output,
                                       std::string& detail, bool convergence,
                                       bool allow_cartesian_g_for_spherical_parent) {
  try {
    if (!convergence) {
      const auto status = validate_ecp_cuda_grid(radial, polar, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    }
    DeviceGuard device_guard;
    check(cudaSetDevice(device));
    run(system, radial, polar, derivatives, nullptr, &output, nullptr, nullptr, nullptr,
        convergence, 1.0, nullptr, {}, allow_cartesian_g_for_spherical_parent);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return map_ecp_exception(detail);
  }
}
generativeqc_status add_ecp_cuda(int device, const core::System& system, void* stream,
                                 double* hcore, const double* density, double* forces,
                                 std::string& detail, double derivative_scale) {
  if (system.ecp_terms.empty()) return GENERATIVEQC_STATUS_SUCCESS;
  try {
    if (forces && !density) throw std::invalid_argument("ECP force requires density weights");
    DeviceGuard device_guard;
    check(cudaSetDevice(device));
    run(system, generated::ecp_coarse_radial_points, generated::ecp_coarse_polar_points,
        forces != nullptr, static_cast<cudaStream_t>(stream), nullptr, hcore, density, forces, true,
        derivative_scale);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return map_ecp_exception(detail);
  }
}
bool is_qualified_spherical_g_ecp_cuda_system(const core::System& system) {
  return is_qualified_small_core_mdf_ecp_system(system);
}
}  // namespace generativeqc::integrals
