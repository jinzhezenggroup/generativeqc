#include <math_constants.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "generated_scf_array_native.hpp"
#include "scf/cuda/matrix_index.cuh"
#include "scf/cuda/scf_diis_kernels.hpp"
#include "solver/diis_affine.hpp"
#include "tensor/cuda_history.cuh"
#include "tensor/cuda_ring_gram.cuh"
#include "tensor/cuda_ring_gram_staging.cuh"

namespace generativeqc::scf::cuda_execution {

namespace {
__device__ void decode_symmetric_pair(std::uint32_t pair, std::uint32_t width, std::uint32_t& row,
                                      std::uint32_t& column) {
  row = 0;
  auto row_width = width;
  while (pair >= row_width) {
    pair -= row_width;
    ++row;
    --row_width;
  }
  column = row + pair;
}

__global__ void diis_dot_partials_kernel(std::size_t vector_size, std::uint32_t history,
                                         const double* residual, const double* residual_history,
                                         const std::uint8_t* active, const std::uint32_t* counts,
                                         const std::uint32_t* heads, std::size_t parts,
                                         double* partials) {
  const auto system = blockIdx.z;
  if (!active[system]) return;
  __shared__ std::uint32_t pair_slots[2];
  if (threadIdx.x == 0) {
    decode_symmetric_pair(static_cast<std::uint32_t>(blockIdx.y), history, pair_slots[0],
                          pair_slots[1]);
  }
  __syncthreads();
  const auto row = pair_slots[0], column = pair_slots[1];
  const auto count = counts[system] < history ? counts[system] + 1 : history;
  // History retirement can leave a short live window anywhere in the ring.
  // Physical slot numbers therefore cannot be compared directly with count.
  const auto first = (heads[system] + 1 + history - count) % history;
  if (count < 2 || (row + history - first) % history >= count ||
      (column + history - first) % history >= count)
    return;
  // A not-yet-stored current residual logically occupies head. Other slots
  // remain read-only until this complete grid precedes the update kernel.
  const auto current = residual + system * vector_size;
  const auto base = residual_history + system * history * vector_size;
  const auto left = row == heads[system] ? current : base + row * vector_size;
  const auto right = column == heads[system] ? current : base + column * vector_size;
  const std::size_t begin = std::size_t{blockIdx.x} * 4096;
  const auto end = min(begin + 4096, vector_size);
  double value = 0;
  for (auto element = begin + threadIdx.x; element < end; element += blockDim.x)
    value += left[element] * right[element];
  for (unsigned delta = 16; delta; delta /= 2) value += __shfl_down_sync(0xffffffffU, value, delta);
  __shared__ double warps[8];
  if (threadIdx.x % 32 == 0) warps[threadIdx.x / 32] = value;
  __syncthreads();
  if (threadIdx.x < 32) {
    value = threadIdx.x < 8 ? warps[threadIdx.x] : 0;
    for (unsigned delta = 16; delta; delta /= 2)
      value += __shfl_down_sync(0xffffffffU, value, delta);
    if (threadIdx.x == 0) {
      const auto forward =
          ((static_cast<std::size_t>(system) * history + row) * history + column) * parts +
          blockIdx.x;
      partials[forward] = value;
      if (row != column) {
        const auto reverse =
            ((static_cast<std::size_t>(system) * history + column) * history + row) * parts +
            blockIdx.x;
        partials[reverse] = value;
      }
    }
  }
}
}  // namespace

void launch_diis_dot_partials(cudaStream_t stream, std::int32_t batch_size, std::int32_t nbf,
                              std::int32_t spins, std::uint32_t history, const double* residual,
                              const double* residual_history, const std::uint8_t* active,
                              const std::uint32_t* counts, const std::uint32_t* heads,
                              std::size_t parts, double* partials) {
  const auto pair_blocks = history * (history + 1U) / 2U;
  diis_dot_partials_kernel<<<dim3(parts, pair_blocks, batch_size), 256, 0, stream>>>(
      static_cast<std::size_t>(nbf) * nbf * spins, history, residual, residual_history, active,
      counts, heads, parts, partials);
}

bool ordered_incremental_diis_gram_requested() {
  const char* selection = std::getenv("GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM_REDUCTION");
  if (!selection || std::strcmp(selection, "cooperative") == 0) return false;
  if (std::strcmp(selection, "ordered") == 0) return true;
  throw std::invalid_argument(
      "GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM_REDUCTION must be cooperative or ordered");
}

bool incremental_diis_gram_requested() {
  const char* selection = std::getenv("GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM");
  if (!selection || std::strcmp(selection, "0") == 0) return false;
  if (std::strcmp(selection, "1") == 0) {
    // Resource queries and execution validate the same active reducer choice.
    (void)ordered_incremental_diis_gram_requested();
    return true;
  }
  throw std::invalid_argument("GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM must be 0 or 1");
}

bool hf_incremental_diis_gram_requested(std::size_t aos, std::size_t history, std::size_t spins) {
  if (history < 2) return false;
  if (std::getenv("GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM"))
    return incremental_diis_gram_requested();
  // The existing staged ordered kernel uses a full CTA at this vector size.
  // Smaller and unrestricted owners retain their separately qualified policy.
  if (aos < 512 || spins != 1) return false;
  (void)ordered_incremental_diis_gram_requested();
  return true;
}

bool hf_ordered_diis_gram_requested() {
  // Unset automatic admission preserves the scalar FP64 accumulation order.
  // Explicit enable/reducer controls keep their preexisting meaning.
  return (!std::getenv("GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM") &&
          !std::getenv("GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM_REDUCTION")) ||
         ordered_incremental_diis_gram_requested();
}

cudaError_t launch_diis_pending_gram(cudaStream_t stream, std::int32_t batch_size, std::int32_t nbf,
                                     std::int32_t spins, std::uint32_t history,
                                     const double* residual, const double* residual_history,
                                     const std::uint8_t* active, const std::uint32_t* counts,
                                     const std::uint32_t* heads, double* raw_gram) {
  if (batch_size <= 0 || nbf <= 0 || (spins != 1 && spins != 2) || history < 2 || history > 64 ||
      !residual || !residual_history || !active || !counts || !heads || !raw_gram)
    return cudaErrorInvalidValue;
  const auto vector_size = std::size_t(nbf) * nbf * spins;
  const auto maximum = std::size_t(std::numeric_limits<generativeqc_tensor::I>::max());
  if (vector_size > maximum / (std::size_t(batch_size) * history) ||
      std::size_t(batch_size) > maximum / (std::size_t(history) * history) ||
      std::size_t(batch_size) > std::size_t(std::numeric_limits<std::int32_t>::max()) / history)
    return cudaErrorInvalidValue;
  generativeqc_tensor::history_gram_pending_rows<generated::DiisNewRowStep>
      <<<static_cast<unsigned>(batch_size) * history, 256, 0, stream>>>(
          residual, residual_history, static_cast<generativeqc_tensor::I>(vector_size), history,
          active, counts, heads, raw_gram);
  return cudaGetLastError();
}

/** Broadcast immutable owner state to either the legacy warp or a full CTA.
 * The second barrier prevents a faster warp from overwriting shared transport
 * before every reader has copied it into its own register. */
template <bool WideVectors>
__device__ unsigned diis_owner_broadcast(unsigned value) {
  if constexpr (WideVectors) {
    __shared__ unsigned shared_value;
    if (threadIdx.x == 0) shared_value = value;
    __syncthreads();
    value = shared_value;
    __syncthreads();
    return value;
  } else {
    return __shfl_sync(0xffffffffU, value, 0);
  }
}

template <bool WideVectors>
__device__ void diis_owner_barrier() {
  if constexpr (WideVectors)
    __syncthreads();
  else
    __syncwarp();
}

template <bool CooperativeDots, bool IncrementalGram, bool CachedGram = false,
          bool WideVectors = false>
__global__ void update_diis_kernel(
    std::int32_t batch_size, std::int32_t nbf, std::int32_t matrices_per_system,
    std::uint32_t history_capacity, const double* fock, const double* residual,
    const std::uint8_t* active, double* fock_history, double* residual_history,
    double* linear_system, double* coefficients, std::uint32_t* history_count,
    std::uint32_t* history_head, double* effective_fock, bool normalize_metric,
    const double* dot_partials, std::size_t parts, const double* raw_gram,
    double* gram_cache = nullptr, tensor::RingGramWork* work = nullptr) {
  constexpr bool cooperative_dots = CooperativeDots;
  // One system retains one solve owner. The ordered pending-row route uses a
  // full CTA for elementwise history copies and Fock extrapolation; every output
  // still visits coefficients in the generated scalar order. Other routes keep
  // their original warp, including collective dot reductions. Only lane zero
  // mutates the small solve, so the wide route needs CTA-wide state/barriers.
  const std::int32_t system = static_cast<std::int32_t>(blockIdx.x);
  if (system >= batch_size || active[system] == 0) return;
  const std::size_t matrix_size = static_cast<std::size_t>(nbf) * nbf;
  const std::size_t vector_size = matrix_size * static_cast<std::size_t>(matrices_per_system);
  const std::size_t matrix_offset = static_cast<std::size_t>(system) * vector_size;
  if constexpr (IncrementalGram || CachedGram) {
    unsigned valid = 0;
    if (threadIdx.x == 0)
      valid = (CachedGram && history_capacity < 2) || (history_count[system] <= history_capacity &&
                                                       history_head[system] < history_capacity);
    valid = diis_owner_broadcast<WideVectors>(valid);
    if (!valid) {
      if (threadIdx.x == 0) {
        history_count[system] = 0;
        history_head[system] = 0;
      }
      for (std::size_t element = threadIdx.x; element < vector_size; element += blockDim.x)
        effective_fock[matrix_offset + element] = fock[matrix_offset + element];
      return;
    }
  }
  if (history_capacity < 2) {
    for (std::size_t element = threadIdx.x; element < vector_size; element += blockDim.x) {
      effective_fock[matrix_offset + element] = fock[matrix_offset + element];
    }
    return;
  }

  const std::size_t history_stride = static_cast<std::size_t>(history_capacity) * vector_size;
  std::uint32_t slot = 0;
  if (threadIdx.x == 0) slot = history_head[system];
  slot = diis_owner_broadcast<WideVectors>(slot);
  const std::size_t slot_offset = static_cast<std::size_t>(system) * history_stride +
                                  static_cast<std::size_t>(slot) * vector_size;
  for (std::size_t element = threadIdx.x; element < vector_size; element += blockDim.x) {
    fock_history[slot_offset + element] = fock[matrix_offset + element];
    residual_history[slot_offset + element] = residual[matrix_offset + element];
  }
  diis_owner_barrier<WideVectors>();
  std::uint32_t count = 0;
  std::uint32_t previous_count = 0;
  if (threadIdx.x == 0) {
    previous_count = history_count[system];
    count = previous_count < history_capacity ? previous_count + 1 : history_capacity;
    history_count[system] = count;
    history_head[system] = (slot + 1) % history_capacity;
  }
  count = diis_owner_broadcast<WideVectors>(count);
  if (count < 2) {
    for (std::size_t element = threadIdx.x; element < vector_size; element += blockDim.x) {
      effective_fock[matrix_offset + element] = fock[matrix_offset + element];
    }
    return;
  }

  if constexpr (CachedGram) {
    previous_count = diis_owner_broadcast<WideVectors>(previous_count);
    const auto first =
        normalize_metric ? (slot + 1 + history_capacity - count) % history_capacity : 0;
    tensor::refresh_ring_gram(
        residual_history + static_cast<std::size_t>(system) * history_stride, vector_size,
        history_capacity, slot, first, count, previous_count == 1,
        gram_cache + static_cast<std::size_t>(system) * history_capacity * history_capacity,
        work ? work + system : nullptr);
  }

  const std::size_t system_stride =
      static_cast<std::size_t>(history_capacity + 1) * (history_capacity + 1);
  double* matrix = linear_system + static_cast<std::size_t>(system) * system_stride;
  double* rhs = coefficients + static_cast<std::size_t>(system) * (history_capacity + 1);
  // Normalized KS and physical-reference DIIS retire the oldest dependent
  // error and retry, as CPU Diis does. Preserve chronological ring order
  // without moving matrices; ordinary HF retains its existing schedule.
  std::uint32_t first =
      normalize_metric ? (slot + 1 + history_capacity - count) % history_capacity : 0;
  int nonsingular = 1;
  for (;;) {
    const std::uint32_t dimension = count + 1;
    const std::size_t linear_elements = static_cast<std::size_t>(dimension) * dimension;
    for (std::size_t element = threadIdx.x; element < linear_elements; element += blockDim.x) {
      matrix[element] = 0.0;
    }
    for (std::uint32_t row = threadIdx.x; row < dimension; row += blockDim.x) {
      rhs[row] = row == count ? -1.0 : 0.0;
    }
    diis_owner_barrier<WideVectors>();
    const std::size_t dot_count = cooperative_dots
                                      ? static_cast<std::size_t>(count) * (count + 1U) / 2U
                                      : static_cast<std::size_t>(count) * count;
    // DF's compact solves have only a few history pairs on warm replays.
    // Assigning one lane per pair leaves nearly the whole warp idle while
    // each lane serially traverses nbf^2 values. The cooperative path also
    // exploits Gram symmetry and mirrors each upper-triangle result. The
    // small solve, common normalization and dependent-history retirement are
    // otherwise identical.
    for (std::size_t pair = cooperative_dots ? 0 : threadIdx.x; pair < dot_count;
         pair += cooperative_dots ? 1 : blockDim.x) {
      std::uint32_t row = 0, column = 0;
      if constexpr (CooperativeDots && WideVectors) {
        // A pure decode: every lane of the CTA forms the same pair.
        decode_symmetric_pair(static_cast<std::uint32_t>(pair), count, row, column);
      } else if constexpr (CooperativeDots) {
        if (threadIdx.x == 0)
          decode_symmetric_pair(static_cast<std::uint32_t>(pair), count, row, column);
        row = __shfl_sync(0xffffffffU, row, 0);
        column = __shfl_sync(0xffffffffU, column, 0);
      } else {
        row = static_cast<std::uint32_t>(pair / count);
        column = static_cast<std::uint32_t>(pair % count);
      }
      const std::size_t row_offset =
          static_cast<std::size_t>(system) * history_stride +
          static_cast<std::size_t>((first + row) % history_capacity) * vector_size;
      const std::size_t column_offset =
          static_cast<std::size_t>(system) * history_stride +
          static_cast<std::size_t>((first + column) % history_capacity) * vector_size;
      double dot = 0.0;
      if constexpr (IncrementalGram || CachedGram) {
        const auto row_slot = (first + row) % history_capacity;
        const auto column_slot = (first + column) % history_capacity;
        const auto* cache = CachedGram ? gram_cache : raw_gram;
        dot = cache[(static_cast<std::size_t>(system) * history_capacity + row_slot) *
                        history_capacity +
                    column_slot];
      } else if (cooperative_dots && dot_partials) {
        const auto row_slot = (first + row) % history_capacity;
        const auto column_slot = (first + column) % history_capacity;
        const auto offset =
            ((static_cast<std::size_t>(system) * history_capacity + row_slot) * history_capacity +
             column_slot) *
            parts;
        for (std::size_t part = threadIdx.x; part < parts; part += blockDim.x)
          dot += dot_partials[offset + part];
      } else
        for (std::size_t element = cooperative_dots ? threadIdx.x : 0; element < vector_size;
             element += cooperative_dots ? blockDim.x : 1) {
          dot += residual_history[row_offset + element] * residual_history[column_offset + element];
        }
      if (cooperative_dots)
        for (unsigned delta = 16; delta; delta /= 2)
          dot += __shfl_down_sync(0xffffffffU, dot, delta);
      if constexpr (CooperativeDots && WideVectors) {
        // Fold warp sums in warp order; lane zero of the CTA owns the result.
        __shared__ double warp_dots[32];
        if (threadIdx.x % 32 == 0) warp_dots[threadIdx.x / 32] = dot;
        __syncthreads();
        if (threadIdx.x < 32) {
          dot = threadIdx.x < blockDim.x / 32 ? warp_dots[threadIdx.x] : 0.0;
          for (unsigned delta = 16; delta; delta /= 2)
            dot += __shfl_down_sync(0xffffffffU, dot, delta);
        }
        __syncthreads();
      }
      if (!cooperative_dots || threadIdx.x == 0) {
        matrix[static_cast<std::size_t>(row) * dimension + column] = dot;
        if (cooperative_dots && row != column)
          matrix[static_cast<std::size_t>(column) * dimension + row] = dot;
      }
    }
    diis_owner_barrier<WideVectors>();
    if (threadIdx.x == 0) {
      // A common Gram scale preserves the affine DIIS solution. Tight physical
      // references need this too: an absolute pivot cutoff otherwise discards
      // useful small errors well before their density/stationarity gates pass.
      if (normalize_metric) {
        double scale = 0.0;
        for (std::uint32_t row = 0; row < count; ++row)
          scale = fmax(scale, fabs(matrix[static_cast<std::size_t>(row) * dimension + row]));
        if (scale > 0.0 && isfinite(scale))
          for (std::uint32_t row = 0; row < count; ++row)
            for (std::uint32_t column = 0; column < count; ++column)
              matrix[static_cast<std::size_t>(row) * dimension + column] /= scale;
      }
      for (std::uint32_t row = 0; row < count; ++row) {
        matrix[static_cast<std::size_t>(row) * dimension + count] = -1.0;
        matrix[static_cast<std::size_t>(count) * dimension + row] = -1.0;
      }
    }
    diis_owner_barrier<WideVectors>();

    nonsingular = 1;
    if (threadIdx.x == 0) {
      if (normalize_metric) {
        // Preserve the affine row through forward elimination/back substitution.
        // Invalid solves still use chronological retry/current-Fock fallback.
        nonsingular = ::generativeqc::solver::detail::solve_affine_diis_system(matrix, rhs, count);
      } else {
        for (std::uint32_t column = 0; column < dimension; ++column) {
          std::uint32_t pivot = column;
          double pivot_abs = fabs(matrix[static_cast<std::size_t>(column) * dimension + column]);
          bool nonfinite_column = !isfinite(pivot_abs);
          for (std::uint32_t row = column + 1; row < dimension; ++row) {
            const double candidate =
                fabs(matrix[static_cast<std::size_t>(row) * dimension + column]);
            if (!isfinite(candidate)) {
              nonfinite_column = true;
              break;
            }
            if (candidate > pivot_abs) {
              pivot = row;
              pivot_abs = candidate;
            }
          }
          const double diagonal = matrix[static_cast<std::size_t>(pivot) * dimension + column];
          if (nonfinite_column || !isfinite(diagonal) || fabs(diagonal) < 1.0e-14) {
            nonsingular = 0;
            break;
          }
          if (pivot != column) {
            for (std::uint32_t item = 0; item < dimension; ++item) {
              const std::size_t first = static_cast<std::size_t>(column) * dimension + item;
              const std::size_t second = static_cast<std::size_t>(pivot) * dimension + item;
              const double swap = matrix[first];
              matrix[first] = matrix[second];
              matrix[second] = swap;
            }
            const double swap = rhs[column];
            rhs[column] = rhs[pivot];
            rhs[pivot] = swap;
          }
          const double scale = matrix[static_cast<std::size_t>(column) * dimension + column];
          for (std::uint32_t item = column; item < dimension; ++item) {
            matrix[static_cast<std::size_t>(column) * dimension + item] /= scale;
          }
          rhs[column] /= scale;
          for (std::uint32_t row = 0; row < dimension; ++row) {
            if (row == column) continue;
            const double factor = matrix[static_cast<std::size_t>(row) * dimension + column];
            for (std::uint32_t item = column; item < dimension; ++item) {
              matrix[static_cast<std::size_t>(row) * dimension + item] -=
                  factor * matrix[static_cast<std::size_t>(column) * dimension + item];
            }
            rhs[row] -= factor * rhs[column];
          }
        }
        if (nonsingular) {
          for (std::uint32_t row = 0; row < count; ++row) {
            if (!isfinite(rhs[row])) {
              nonsingular = 0;
              break;
            }
          }
        }
      }
    }
    diis_owner_barrier<WideVectors>();
    // The solve is lane-zero-only; broadcast its success flag before any lane
    // decides whether it should form the extrapolated Fock matrix.
    nonsingular = diis_owner_broadcast<WideVectors>(nonsingular);

    if (nonsingular || !normalize_metric || count <= 2) break;
    --count;
    first = (first + 1) % history_capacity;
    if (threadIdx.x == 0) history_count[system] = count;
  }

  for (std::size_t element = threadIdx.x; element < vector_size; element += blockDim.x) {
    double value = fock[matrix_offset + element];
    if (nonsingular) {
      // The shared compiler owns the coefficient contraction. The solver
      // supplies its final live window after any dependent-history retirement.
      const tensor::RingHistoryElement history{
          fock_history + static_cast<std::size_t>(system) * history_stride, vector_size, element,
          first, history_capacity};
      value = tensor::generated::ordered_history_combination(rhs, count, history);
    }
    effective_fock[matrix_offset + element] = value;
  }
}

void launch_update_diis_kernel(
    dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream, std::int32_t batch_size,
    std::int32_t nbf, std::int32_t matrices_per_system, std::uint32_t history_capacity,
    const double* fock, const double* residual, const std::uint8_t* active, double* fock_history,
    double* residual_history, double* linear_system, double* coefficients,
    std::uint32_t* history_count, std::uint32_t* history_head, double* effective_fock,
    bool normalize_metric, bool cooperative_dots, const double* dot_partials, std::size_t parts,
    const double* raw_gram) {
  if (raw_gram && (cooperative_dots || raw_gram == linear_system))
    throw std::invalid_argument("invalid incremental DIIS solve binding");
  // Separate instantiations preserve the existing Direct/KS register and
  // instruction path; only the admitted DF policy uses collective dot work.
  const auto launch = [&]<bool CooperativeDots, bool IncrementalGram>() {
    update_diis_kernel<CooperativeDots, IncrementalGram><<<grid, block, shared_bytes, stream>>>(
        batch_size, nbf, matrices_per_system, history_capacity, fock, residual, active,
        fock_history, residual_history, linear_system, coefficients, history_count, history_head,
        effective_fock, normalize_metric, dot_partials, parts, raw_gram);
  };
  if (raw_gram)
    launch.template operator()<false, true>();
  else if (cooperative_dots && block.x > 32 && block.x % 32 == 0 && block.x <= 1024 &&
           block.y == 1 && block.z == 1)
    // A full CTA owns the elementwise history copy, extrapolation and every
    // collective dot; the scalar solve stays lane-zero-only.
    update_diis_kernel<true, false, false, true><<<grid, block, shared_bytes, stream>>>(
        batch_size, nbf, matrices_per_system, history_capacity, fock, residual, active,
        fock_history, residual_history, linear_system, coefficients, history_count, history_head,
        effective_fock, normalize_metric, dot_partials, parts, raw_gram);
  else if (cooperative_dots)
    update_diis_kernel<true, false><<<grid, 32, shared_bytes, stream>>>(
        batch_size, nbf, matrices_per_system, history_capacity, fock, residual, active,
        fock_history, residual_history, linear_system, coefficients, history_count, history_head,
        effective_fock, normalize_metric, dot_partials, parts, raw_gram);
  else
    launch.template operator()<false, false>();
}

void launch_update_diis_cached_gram(
    dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream, std::int32_t batch_size,
    std::int32_t nbf, std::int32_t matrices_per_system, std::uint32_t history_capacity,
    const double* fock, const double* residual, const std::uint8_t* active, double* fock_history,
    double* residual_history, double* linear_system, double* coefficients,
    std::uint32_t* history_count, std::uint32_t* history_head, double* effective_fock,
    double* gram_cache, bool normalize_metric, tensor::RingGramWork* work) {
  ordered_gram_admission::validate_ordered_gram_launch(
      grid, block, batch_size, nbf, matrices_per_system, history_capacity, fock, residual, active,
      fock_history, residual_history, linear_system, coefficients, history_count, history_head,
      effective_fock, gram_cache);
  if (nbf >= 32 && history_capacity >= 2) {
    // Coalesce residual loads with a full CTA without changing the generated
    // scalar dot order. The same cache and update/retirement owner consume the
    // staged row.
    tensor::pending_ordered_ring_gram<<<dim3(batch_size, history_capacity + 1), 256, 0, stream>>>(
        static_cast<std::size_t>(nbf) * nbf * matrices_per_system, history_capacity, residual,
        residual_history, active, history_count, history_head, normalize_metric, gram_cache, work);
    // Preserve a failed first launch for the caller's normal CUDA error gate.
    if (cudaPeekAtLastError() != cudaSuccess) return;
    update_diis_kernel<false, true, false, true><<<grid, 256, shared_bytes, stream>>>(
        batch_size, nbf, matrices_per_system, history_capacity, fock, residual, active,
        fock_history, residual_history, linear_system, coefficients, history_count, history_head,
        effective_fock, normalize_metric, nullptr, 0, gram_cache);
    return;
  }
  update_diis_kernel<false, false, true><<<grid, block, shared_bytes, stream>>>(
      batch_size, nbf, matrices_per_system, history_capacity, fock, residual, active, fock_history,
      residual_history, linear_system, coefficients, history_count, history_head, effective_fock,
      normalize_metric, nullptr, 0, nullptr, gram_cache, work);
}

/** Form out[b, i, j] = in[b, i, j] - in[b, j, i] for batched square matrices
 * using coalesced 16x16 shared-memory tiles with padded stride 17 (zero bank
 * conflicts). Distinct input/output strides allow interleaved spin layouts
 * (e.g. DF DIIS) without extra packing copies. */
__global__ void antisymmetrize_matrix_batches_kernel(std::int32_t batch_size,
                                                     std::int32_t matrices_per_system,
                                                     std::int32_t nbf, const double* input,
                                                     std::size_t input_stride,
                                                     const std::uint8_t* active, double* output,
                                                     std::size_t output_stride) {
  constexpr std::int32_t kTile = 16;
  __shared__ double tile_a[kTile][kTile + 1];
  __shared__ double tile_b[kTile][kTile + 1];

  const std::int32_t bx = static_cast<std::int32_t>(blockIdx.x);
  const std::int32_t by = static_cast<std::int32_t>(blockIdx.y);
  if (by < bx) return;

  const std::int32_t tx = static_cast<std::int32_t>(threadIdx.x);
  const std::int32_t ty = static_cast<std::int32_t>(threadIdx.y);
  const std::int32_t row_a = by * kTile + ty;
  const std::int32_t col_a = bx * kTile + tx;
  const std::int32_t row_b = bx * kTile + ty;
  const std::int32_t col_b = by * kTile + tx;
  const bool in_a = (row_a < nbf && col_a < nbf);
  const bool in_b = (row_b < nbf && col_b < nbf);

  const std::size_t n = static_cast<std::size_t>(nbf);
  const std::size_t matrix_count =
      static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(matrices_per_system);
  for (std::size_t state = blockIdx.z; state < matrix_count; state += gridDim.z) {
    const std::size_t system = state / static_cast<std::size_t>(matrices_per_system);
    if (active != nullptr && active[system] == 0) continue;

    const double* src = input + state * input_stride;
    double* dst = output + state * output_stride;

    tile_a[ty][tx] = in_a ? src[static_cast<std::size_t>(row_a) * n + col_a] : 0.0;
    if (bx == by) {
      __syncthreads();
      if (in_a) {
        dst[static_cast<std::size_t>(row_a) * n + col_a] = tile_a[ty][tx] - tile_a[tx][ty];
      }
      __syncthreads();
    } else {
      tile_b[ty][tx] = in_b ? src[static_cast<std::size_t>(row_b) * n + col_b] : 0.0;
      __syncthreads();
      if (in_a) {
        dst[static_cast<std::size_t>(row_a) * n + col_a] = tile_a[ty][tx] - tile_b[tx][ty];
      }
      if (in_b) {
        dst[static_cast<std::size_t>(row_b) * n + col_b] = tile_b[ty][tx] - tile_a[tx][ty];
      }
      __syncthreads();
    }
  }
}

void launch_antisymmetrize_matrix_batches_kernel(cudaStream_t stream, std::int32_t batch_size,
                                                 std::int32_t matrices_per_system, std::int32_t nbf,
                                                 const double* input, std::size_t input_stride,
                                                 const std::uint8_t* active, double* output,
                                                 std::size_t output_stride) {
  if (batch_size <= 0 || matrices_per_system <= 0 || nbf <= 0) return;
  const unsigned tiles = static_cast<unsigned>((nbf + 15) / 16);
  const std::size_t matrix_count =
      static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(matrices_per_system);
  const unsigned z = static_cast<unsigned>(std::min<std::size_t>(matrix_count, 65535U));
  antisymmetrize_matrix_batches_kernel<<<dim3(tiles, tiles, z), dim3(16U, 16U), 0, stream>>>(
      batch_size, matrices_per_system, nbf, input, input_stride, active, output, output_stride);
}

}  // namespace generativeqc::scf::cuda_execution
