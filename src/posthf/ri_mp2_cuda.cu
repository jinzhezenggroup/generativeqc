#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mp2/mp2_pair_energy.cuh"
#include "posthf/capacity.hpp"
#include "posthf/mp2_schedule_generated.hpp"
#include "posthf/ri_mp2_cuda.hpp"
#include "runtime/cuda_component_trace.hpp"
#include "runtime/cuda_resources.cuh"
#include "scf/cuda/df_plan_internal.hpp"
#include "scf/cuda_density_fitting.hpp"
#include "scf/cuda_density_fitting_eigen.hpp"
#include "tensor/cuda_runtime.cuh"

namespace generativeqc::mp2 {
namespace {

constexpr unsigned kThreads = 256;
constexpr int kTile = 32;
constexpr int kTileRows = 8;

void cuda_check(cudaError_t status, const char* what) {
  if (status == cudaErrorMemoryAllocation) throw std::bad_alloc();
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

std::size_t bytes(std::size_t elements) { return posthf::checked_mul(elements, sizeof(double)); }

std::size_t elements2(std::size_t a, std::size_t b) { return posthf::checked_mul(a, b); }

std::size_t elements3(std::size_t a, std::size_t b, std::size_t c) {
  return posthf::checked_mul(elements2(a, b), c);
}

struct SourceOwner {
  scf::CudaDensityFittingIntegralSource* pointer{};
  ~SourceOwner() { scf::destroy_cuda_density_fitting_integral_source(pointer); }
  SourceOwner() = default;
  SourceOwner(const SourceOwner&) = delete;
  SourceOwner& operator=(const SourceOwner&) = delete;
};

struct PlanOwner {
  scf::CudaDensityFittingJkPlan* pointer{};
  ~PlanOwner() { scf::destroy_cuda_density_fitting_jk_plan(pointer); }
  PlanOwner() = default;
  PlanOwner(const PlanOwner&) = delete;
  PlanOwner& operator=(const PlanOwner&) = delete;
};

struct EventPair {
  runtime::OwnedCudaEvent begin;
  runtime::OwnedCudaEvent end;
  explicit EventPair(int device) : begin(device), end(device) {}
  template <class Function>
  double measure(cudaStream_t stream, Function&& function) {
    begin.record(stream);
    function();
    end.record(stream);
    end.synchronize();
    return end.elapsed_since(begin);
  }
};

// Multi-block 32x32 shared-memory tiled RI-MP2 pair-energy reduction.
//
// Each block processes one or more 32x32 `(a, b)` tiles for an occupied index
// `j = j_begin + local_j`, loading `direct[a + a_count * b]` coalesced on `a`
// and `swapped[b + b_count * a]` coalesced on `b` into padded shared tiles
// (`tile[32][33]`) while caching `eps_a`/`eps_b` in shared memory. This removes
// stride-`b_count` uncoalesced exchange loads, eliminates inner-loop 64-bit
// divisions, and exposes `total_tiles * j_count` blocks across all SMs.
//
// When `same_virtual_block` is true (`a_count == b_count`), only upper-triangular
// tiles `ta <= tb` are launched: diagonal tiles (`ta == tb`) evaluate each
// `(a, b)` once from `tile_dir`, while off-diagonal tiles (`ta < tb`) combine
// both `(a, b)` and `(b, a)` orientations from `tile_dir` and `tile_swp`.
__global__ void reduce_ri_mp2_block(const double* __restrict__ g,
                                    const double* __restrict__ exchange, std::size_t g_stride,
                                    std::size_t exchange_stride, std::size_t a_count,
                                    std::size_t b_count, std::size_t j_count, std::size_t no,
                                    std::size_t nv, std::size_t i, std::size_t j_begin,
                                    std::size_t a_begin, std::size_t b_begin,
                                    const double* __restrict__ orbital_energies,
                                    bool same_virtual_block, double* __restrict__ pair_sums) {
  (void)nv;
  __shared__ double tile_dir[kTile][kTile + 1];
  __shared__ double tile_swp[kTile][kTile + 1];
  __shared__ double eps_a_s[kTile];
  __shared__ double eps_b_s[kTile];
  __shared__ double warp_os[kTileRows];
  __shared__ double warp_ss[kTileRows];

  const std::size_t a_tiles = (a_count + kTile - 1) / kTile;
  const std::size_t b_tiles = (b_count + kTile - 1) / kTile;
  const std::size_t total_tiles =
      same_virtual_block ? (a_tiles * (a_tiles + 1) / 2) : (a_tiles * b_tiles);
  const double eps_i = orbital_energies[i];

  for (std::size_t local_j = blockIdx.y; local_j < j_count; local_j += gridDim.y) {
    const std::size_t j = j_begin + local_j;
    const double eps_j = orbital_energies[j];
    const double* direct = g + local_j * g_stride;
    const double* swapped = same_virtual_block ? direct : exchange + local_j * exchange_stride;

    double os = 0.0;
    double ss = 0.0;
    double os_correction = 0.0;
    double ss_correction = 0.0;

    for (std::size_t tidx = blockIdx.x; tidx < total_tiles; tidx += gridDim.x) {
      std::size_t ta = 0;
      std::size_t tb = 0;
      if (same_virtual_block) {
        tb = static_cast<std::size_t>(
            floor(0.5 * (sqrt(8.0 * static_cast<double>(tidx) + 1.0) - 1.0)));
        while ((tb + 1) * (tb + 2) / 2 <= tidx) ++tb;
        while (tb * (tb + 1) / 2 > tidx) --tb;
        ta = tidx - tb * (tb + 1) / 2;
      } else {
        tb = tidx / a_tiles;
        ta = tidx - tb * a_tiles;
      }
      const std::size_t a0 = ta * kTile;
      const std::size_t b0 = tb * kTile;

      if (threadIdx.y == 0) {
        const std::size_t a = a0 + threadIdx.x;
        if (a < a_count) eps_a_s[threadIdx.x] = orbital_energies[no + a_begin + a];
      } else if (threadIdx.y == 1) {
        const std::size_t b = b0 + threadIdx.x;
        if (b < b_count) eps_b_s[threadIdx.x] = orbital_energies[no + b_begin + b];
      }

      // Coalesced load of direct[a + a_count * b] along contiguous `a`.
      const std::size_t a_col = a0 + threadIdx.x;
      if (a_col < a_count) {
        for (int dy = 0; dy < kTile; dy += kTileRows) {
          const std::size_t b_row = b0 + threadIdx.y + dy;
          if (b_row < b_count) {
            tile_dir[threadIdx.y + dy][threadIdx.x] = direct[a_col + a_count * b_row];
          }
        }
      }

      // Coalesced load of swapped[b + b_count * a] along contiguous `b`.
      const bool need_swapped = !same_virtual_block || (ta != tb);
      if (need_swapped) {
        const std::size_t b_col = b0 + threadIdx.x;
        if (b_col < b_count) {
          for (int dy = 0; dy < kTile; dy += kTileRows) {
            const std::size_t a_row = a0 + threadIdx.y + dy;
            if (a_row < a_count) {
              tile_swp[threadIdx.y + dy][threadIdx.x] = swapped[b_col + b_count * a_row];
            }
          }
        }
      }
      __syncthreads();

      if (a_col < a_count) {
        const double ea = eps_a_s[threadIdx.x];
        for (int dy = 0; dy < kTile; dy += kTileRows) {
          const int by = static_cast<int>(threadIdx.y) + dy;
          const std::size_t b_row = b0 + static_cast<std::size_t>(by);
          if (b_row < b_count) {
            const double eb = eps_b_s[by];
            const double direct_value = tile_dir[by][threadIdx.x];
            const double exchange_value =
                need_swapped ? tile_swp[threadIdx.x][by] : tile_dir[threadIdx.x][by];
            double os_value = 0.0;
            double ss_value = 0.0;
            (void)generated::ri_mp2_pair_energy(direct_value, exchange_value, eps_i, eps_j, ea, eb,
                                                os_value, ss_value);
            if (need_swapped) {
              // Off-diagonal virtual blocks (a_block < b_block) and off-diagonal
              // tile pairs (ta < tb) combine both `(direct, exchange)` and
              // `(exchange, direct)` orientations so both virtual and `(i, j)`
              // upper-triangle symmetries hold exactly.
              double os_swapped = 0.0;
              double ss_swapped = 0.0;
              (void)generated::ri_mp2_pair_energy(exchange_value, direct_value, eps_i, eps_j, ea,
                                                  eb, os_swapped, ss_swapped);
              os_value += os_swapped;
              ss_value += ss_swapped;
            }
            const double os_adjusted = os_value - os_correction;
            const double os_next = os + os_adjusted;
            os_correction = (os_next - os) - os_adjusted;
            os = os_next;
            const double ss_adjusted = ss_value - ss_correction;
            const double ss_next = ss + ss_adjusted;
            ss_correction = (ss_next - ss) - ss_adjusted;
            ss = ss_next;
          }
        }
      }
      __syncthreads();
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
      os += __shfl_down_sync(0xffffffffu, os, offset);
      ss += __shfl_down_sync(0xffffffffu, ss, offset);
    }
    if (threadIdx.x == 0) {
      warp_os[threadIdx.y] = os;
      warp_ss[threadIdx.y] = ss;
    }
    __syncthreads();
    if (threadIdx.y == 0 && threadIdx.x < kTileRows) {
      double block_os = warp_os[threadIdx.x];
      double block_ss = warp_ss[threadIdx.x];
      for (int offset = kTileRows / 2; offset > 0; offset >>= 1) {
        block_os += __shfl_down_sync(0x000000ffu, block_os, offset);
        block_ss += __shfl_down_sync(0x000000ffu, block_ss, offset);
      }
      if (threadIdx.x == 0) {
        const double pair_weight = (j == i) ? 1.0 : 2.0;
        const std::size_t pair = i * no + j;
        atomicAdd(&pair_sums[2 * pair], pair_weight * block_os);
        atomicAdd(&pair_sums[2 * pair + 1], pair_weight * block_ss);
      }
    }
    __syncthreads();
  }
}

__global__ void reduce_pair_sums(const double* pair_sums, std::size_t pairs, double* result) {
  double os = 0.0;
  double ss = 0.0;
  double os_correction = 0.0;
  double ss_correction = 0.0;
  for (std::size_t pair = threadIdx.x; pair < pairs; pair += blockDim.x) {
    const double os_adjusted = pair_sums[2 * pair] - os_correction;
    const double os_next = os + os_adjusted;
    os_correction = (os_next - os) - os_adjusted;
    os = os_next;
    const double ss_adjusted = pair_sums[2 * pair + 1] - ss_correction;
    const double ss_next = ss + ss_adjusted;
    ss_correction = (ss_next - ss) - ss_adjusted;
    ss = ss_next;
  }
  __shared__ double os_shared[kThreads];
  __shared__ double ss_shared[kThreads];
  os_shared[threadIdx.x] = os;
  ss_shared[threadIdx.x] = ss;
  __syncthreads();
  for (unsigned offset = blockDim.x / 2; offset != 0; offset /= 2) {
    if (threadIdx.x < offset) {
      os_shared[threadIdx.x] += os_shared[threadIdx.x + offset];
      ss_shared[threadIdx.x] += ss_shared[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    result[0] = os_shared[0];
    result[1] = ss_shared[0];
  }
}

std::size_t fixed_capacity(const posthf::RawSource& source, std::size_t n, std::size_t no,
                           std::size_t nv, std::size_t na, std::size_t source_device,
                           std::size_t source_host_peak) {
  const auto matrix = elements2(n, n);
  const auto metric = elements2(na, na);
  const auto row = elements2(n, na);
  const auto reference = posthf::checked_add(posthf::checked_mul(5, matrix), n);
  auto total = bytes(reference);
  total = posthf::checked_add(total, posthf::source_capacity(source.orbital()));
  total = posthf::checked_add(total, posthf::source_capacity(source.auxiliary()));
  total = posthf::checked_add(total, source_device);
  total = posthf::checked_add(total, source_host_peak);
  // Streamed DF plan: seven n*n matrices, four row-sized panels, three metric
  // matrices at setup peak, two auxiliary vectors, and one bounded eigensolver
  // allowance on each side of the host/device accounting boundary.
  total = posthf::checked_add(total, bytes(posthf::checked_mul(7, matrix)));
  total = posthf::checked_add(total, bytes(posthf::checked_mul(4, row)));
  total = posthf::checked_add(total, bytes(posthf::checked_mul(3, metric)));
  total = posthf::checked_add(total, bytes(posthf::checked_mul(3, na)));
  total = posthf::checked_add(total, scf::df_eigen_workspace_allowance(na));
  total = posthf::checked_add(total, scf::df_eigen_workspace_allowance(na));
  // Persistent coefficient/energy uploads and pair/result storage.
  total = posthf::checked_add(total, bytes(elements2(n, no)));
  total = posthf::checked_add(total, bytes(elements2(n, nv)));
  total = posthf::checked_add(total, bytes(n));
  total = posthf::checked_add(total, bytes(posthf::checked_mul(2, elements2(no, no))));
  total = posthf::checked_add(total, 2 * sizeof(double));
  return total;
}

}  // namespace

RiMp2CudaBlockPlan plan_ri_mp2_cuda_blocks(std::size_t fixed, std::size_t budget, std::size_t n,
                                           std::size_t no, std::size_t nv, std::size_t na) {
  const auto plan = generated::ri_mp2_residency_plan(fixed, budget, n, no, nv, na);
  return {plan.virtual_block, plan.j_batch, plan.peak_bytes, plan.full_resident};
}

RiMp2CudaEnergy density_fitted_energy_cuda(const hf::PhysicalReference& ref,
                                           const posthf::RawSource& source, std::size_t budget,
                                           double metric_relative_threshold, int device,
                                           std::size_t frozen_core) {
  const std::size_t n = ref.nbf;
  const std::size_t no_full = ref.nocc;
  if (frozen_core >= no_full)
    throw std::invalid_argument("CUDA RI-MP2 frozen_core must be less than nocc");
  const std::size_t no = no_full - frozen_core;
  const std::size_t nv = n - no_full;
  const std::size_t na = source.naux();
  if (device < 0 || !n || !no || !nv || !na)
    throw std::invalid_argument("invalid CUDA RI-MP2 dimensions");

  runtime::CudaDeviceScope device_scope(device);
  SourceOwner source_owner;
  std::vector<double> metric;
  std::size_t source_n = 0, source_na = 0;
  std::string detail;
  const auto source_status = scf::create_cuda_density_fitting_integral_source(
      device, {source.orbital()}, {source.auxiliary()}, &source_owner.pointer, metric, source_n,
      source_na, detail);
  if (source_status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
  if (source_status != GENERATIVEQC_STATUS_SUCCESS)
    throw std::runtime_error(detail.empty() ? "CUDA RI-MP2 DF source setup failed" : detail);
  if (source_n != n || source_na != na)
    throw std::runtime_error("CUDA RI-MP2 DF source dimensions changed during setup");

  const std::size_t source_device =
      scf::cuda_density_fitting_integral_source_device_bytes(source_owner.pointer);
  const std::size_t source_host_peak =
      scf::cuda_density_fitting_integral_source_host_peak_bytes(source_owner.pointer);
  const auto preflight = fixed_capacity(source, n, no, nv, na, source_device, source_host_peak);
  if (preflight > budget)
    throw std::length_error("CUDA RI-MP2 DF source/factorization exceeds numeric memory budget");

  PlanOwner plan_owner;
  std::vector<scf::CudaDensityFittingMetricDiagnostic> diagnostics;
  auto* transferred_source = source_owner.pointer;
  source_owner.pointer = nullptr;
  const auto plan_status = scf::create_cuda_density_fitting_jk_plan_from_source(
      device, &transferred_source, 1, n, na, metric, metric_relative_threshold, na, n,
      &plan_owner.pointer, diagnostics, detail, false);
  // The source-backed plan consumes/destroys the transferred handle on every outcome.
  transferred_source = nullptr;
  if (plan_status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
  if (plan_status != GENERATIVEQC_STATUS_SUCCESS)
    throw std::runtime_error(detail.empty() ? "CUDA RI-MP2 metric factorization failed" : detail);
  auto& plan = *plan_owner.pointer;
  if (!plan.streamed || !plan.integral_source || !plan.inverse_square_roots || plan.nbf != n ||
      plan.naux != na)
    throw std::runtime_error("CUDA RI-MP2 did not receive the expected streamed DF factor owner");
  if (diagnostics.size() != 1)
    throw std::runtime_error("CUDA RI-MP2 DF plan did not publish one resource diagnostic");

  const auto matrix = elements2(n, n);
  const auto reference_elements = posthf::checked_add(posthf::checked_mul(5, matrix), n);
  auto caller_bytes = bytes(reference_elements);
  caller_bytes = posthf::checked_add(caller_bytes, posthf::source_capacity(source.orbital()));
  caller_bytes = posthf::checked_add(caller_bytes, posthf::source_capacity(source.auxiliary()));

  const auto& plan_diagnostic = diagnostics.front();
  auto plan_setup_peak =
      posthf::checked_add(plan_diagnostic.peak_device_bytes, plan_diagnostic.peak_host_bytes);
  plan_setup_peak = posthf::checked_add(plan_setup_peak, caller_bytes);
  if (plan_setup_peak > budget)
    throw std::length_error("CUDA RI-MP2 metric-plan setup exceeds numeric memory budget");

  // The setup metric copy is no longer a correlation owner after the plan has
  // retained its eigensystem/inverse square root.
  metric.clear();
  metric.shrink_to_fit();

  auto execution_fixed = caller_bytes;
  execution_fixed = posthf::checked_add(execution_fixed, plan_diagnostic.device_resident_bytes);
  execution_fixed = posthf::checked_add(execution_fixed, plan_diagnostic.host_resident_bytes);
  // Compact occupied/virtual coefficients coexist once on host and once on
  // device; orbital energies add one device copy. The generated-row buffer,
  // pair accumulator and final device/host scalars are independent of B block size.
  execution_fixed = posthf::checked_add(execution_fixed, bytes(posthf::checked_mul(2, matrix)));
  execution_fixed = posthf::checked_add(execution_fixed, bytes(n));
  execution_fixed = posthf::checked_add(execution_fixed, bytes(elements2(n, na)));
  execution_fixed =
      posthf::checked_add(execution_fixed, bytes(posthf::checked_mul(2, elements2(no, no))));
  execution_fixed = posthf::checked_add(execution_fixed, 4 * sizeof(double));

  const auto blocking = plan_ri_mp2_cuda_blocks(execution_fixed, budget, n, no, nv, na);
  const auto virtual_block = blocking.virtual_block;
  const auto j_batch = blocking.j_batch;
  const bool full_resident = blocking.full_resident;
  const std::size_t planned_peak = std::max(plan_setup_peak, blocking.peak_bytes);

  const auto stream = plan.stream;
  runtime::cuda_trace::TraceOperation trace("ri_mp2_energy", stream,
                                            {1, n, na, true, !full_resident});
  runtime::cuda_trace::trace_counter("ri_mp2_virtual_block", virtual_block);
  runtime::cuda_trace::trace_counter("ri_mp2_virtual_blocks",
                                     (nv + virtual_block - 1) / virtual_block);
  runtime::cuda_trace::trace_counter("ri_mp2_j_batch", j_batch);
  runtime::cuda_trace::trace_counter("ri_mp2_preflight_bytes", preflight);
  runtime::cuda_trace::trace_counter("ri_mp2_plan_setup_peak_bytes", plan_setup_peak);
  runtime::cuda_trace::trace_counter("ri_mp2_execution_fixed_bytes", execution_fixed);
  runtime::cuda_trace::trace_counter("ri_mp2_planned_peak_bytes", planned_peak);

  std::vector<double> cocc(elements2(n, no));
  std::vector<double> cvir(elements2(n, nv));
  std::vector<double> active_eps(no + nv);
  for (std::size_t mu = 0; mu < n; ++mu) {
    for (std::size_t i = 0; i < no; ++i)
      cocc[mu + n * i] = ref.coefficients[mu * n + frozen_core + i];
    for (std::size_t a = 0; a < nv; ++a) cvir[mu + n * a] = ref.coefficients[mu * n + no_full + a];
  }
  for (std::size_t i = 0; i < no; ++i) active_eps[i] = ref.orbital_energies[frozen_core + i];
  for (std::size_t a = 0; a < nv; ++a) active_eps[no + a] = ref.orbital_energies[no_full + a];

  runtime::OwnedCudaBuffer<double> cocc_device(device, cocc.size(), stream);
  runtime::OwnedCudaBuffer<double> cvir_device(device, cvir.size(), stream);
  runtime::OwnedCudaBuffer<double> eps_device(device, active_eps.size(), stream);
  runtime::OwnedCudaBuffer<double> row_device(device, elements2(n, na), stream);
  runtime::OwnedCudaBuffer<double> tmp_device(device, elements3(n, na, virtual_block), stream);
  runtime::OwnedCudaBuffer<double> first_b(device, elements3(na, no, virtual_block), stream);
  runtime::OwnedCudaBuffer<double> second_b;
  runtime::OwnedCudaBuffer<double> direct_device(
      device, elements3(j_batch, virtual_block, virtual_block), stream);
  runtime::OwnedCudaBuffer<double> exchange_device;
  if (!full_resident) {
    second_b.allocate(device, elements3(na, no, virtual_block), stream);
    exchange_device.allocate(device, elements3(j_batch, virtual_block, virtual_block), stream);
  }
  runtime::OwnedCudaBuffer<double> pair_device(device, posthf::checked_mul(2, elements2(no, no)),
                                               stream);
  runtime::OwnedCudaBuffer<double> result_device(device, 2, stream);

  EventPair timer(device);
  RiMp2CudaEnergy result;
  result.numeric_capacity_bytes = planned_peak;
  result.virtual_block = virtual_block;
  result.metrics.provider_retained_bytes =
      bytes(elements3(na, no, full_resident ? nv : posthf::checked_mul(2, virtual_block)));

  const std::size_t coefficient_bytes =
      bytes(posthf::checked_add(posthf::checked_add(cocc.size(), cvir.size()), active_eps.size()));
  result.metrics.input_ms += timer.measure(stream, [&] {
    cuda_check(cudaMemcpyAsync(cocc_device.get(), cocc.data(), bytes(cocc.size()),
                               cudaMemcpyHostToDevice, stream),
               "upload RI-MP2 occupied coefficients");
    cuda_check(cudaMemcpyAsync(cvir_device.get(), cvir.data(), bytes(cvir.size()),
                               cudaMemcpyHostToDevice, stream),
               "upload RI-MP2 virtual coefficients");
    cuda_check(cudaMemcpyAsync(eps_device.get(), active_eps.data(), bytes(active_eps.size()),
                               cudaMemcpyHostToDevice, stream),
               "upload RI-MP2 orbital energies");
    cuda_check(cudaMemsetAsync(pair_device.get(), 0, bytes(pair_device.size()), stream),
               "clear RI-MP2 pair sums");
  });

  // Only scientific matrix shapes and batch broadcasts live here. The shared
  // Tensor adapter owns vendor submission through the borrowed DF plan handle.
  auto submit = [&](const char* operation, char left_t, char right_t, int rows, int columns,
                    int contracted, const double* left, const double* right, double* output,
                    std::int64_t left_stride, std::int64_t right_stride, std::int64_t output_stride,
                    int batches) {
    try {
      generativeqc_tensor::gemm(plan.blas, left_t, right_t, rows, columns, contracted, left, right,
                                output, left_stride, right_stride, output_stride, batches, 1.0,
                                0.0);
    } catch (const std::exception& error) {
      throw std::runtime_error(std::string(operation) + " failed with " + error.what());
    }
  };
  std::size_t source_passes = 0;
  std::size_t source_row_generations = 0;
  std::size_t transform_gemms = 0;
  auto transform_block = [&](std::size_t begin, std::size_t count, double* output) {
    runtime::cuda_trace::TraceRegion region("ri_mp2_ao_to_mo", stream);
    ++source_passes;
    for (std::size_t mu = 0; mu < n; ++mu) {
      const auto status = scf::generate_cuda_density_fitting_transformed_tile(
          plan.integral_source, 0, mu * n, n, 0, na, -1, plan.inverse_square_roots, stream,
          row_device.get(), detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS)
        throw std::runtime_error(detail.empty() ? "CUDA RI-MP2 transformed DF row failed" : detail);
      // Original column-major (na,count,n) GEMM, viewed row-major without packing.
      submit("RI-MP2 virtual AO-to-MO transform", 'N', 'N', static_cast<int>(count),
             static_cast<int>(na), static_cast<int>(n), cvir_device.get() + begin * n,
             row_device.get(), tmp_device.get() + mu * na * count, 0, 0, 0, 1);
      ++source_row_generations;
      ++transform_gemms;
    }
    const std::size_t rows = elements2(na, count);
    if (rows > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::invalid_argument("CUDA RI-MP2 transformed B exceeds cuBLAS int32 indexing");
    submit("RI-MP2 occupied AO-to-MO transform", 'N', 'N', static_cast<int>(no),
           static_cast<int>(rows), static_cast<int>(n), cocc_device.get(), tmp_device.get(), output,
           0, 0, 0, 1);
    ++transform_gemms;
  };

  std::size_t energy_gemms = 0;
  std::size_t contribution_blocks = 0;
  const auto blocks = (nv + virtual_block - 1) / virtual_block;
  const auto transform_started = std::chrono::steady_clock::now();
  for (std::size_t a_block = 0; a_block < blocks; ++a_block) {
    const std::size_t a_begin = a_block * virtual_block;
    const std::size_t a_count = std::min(virtual_block, nv - a_begin);
    transform_block(a_begin, a_count, first_b.get());
    // Exploit virtual-block symmetry (a_block <= b_block) and occupied-pair
    // symmetry (i <= j): diagonal blocks double j > i; off-diagonal blocks
    // accumulate both (g, x) and (x, g) orientations and double j > i, halving
    // resident contraction GEMMs and cutting virtual-blocked source passes by
    // ~2x and contraction GEMMs by ~4x.
    for (std::size_t b_block = a_block; b_block < blocks; ++b_block) {
      const std::size_t b_begin = b_block * virtual_block;
      const std::size_t b_count = std::min(virtual_block, nv - b_begin);
      const bool same = a_block == b_block;
      double* b_values = first_b.get();
      if (!same) {
        transform_block(b_begin, b_count, second_b.get());
        b_values = second_b.get();
      }

      runtime::cuda_trace::TraceRegion energy_region("ri_mp2_energy_contraction", stream);
      const std::size_t a_stride = elements2(na, a_count);
      const std::size_t b_stride = elements2(na, b_count);
      const std::size_t g_stride = elements2(a_count, b_count);
      for (std::size_t i = 0; i < no; ++i) {
        for (std::size_t j_begin = i; j_begin < no; j_begin += j_batch) {
          const std::size_t j_count = std::min(j_batch, no - j_begin);
          // A is broadcast (zero stride); B advances per occupied j.
          // Row-major B * A^T reverses the original column-major A^T * B.
          submit("RI-MP2 direct fitted-integral batch", 'N', 'T', static_cast<int>(b_count),
                 static_cast<int>(a_count), static_cast<int>(na), b_values + j_begin * b_stride,
                 first_b.get() + i * a_stride, direct_device.get(),
                 static_cast<std::int64_t>(b_stride), 0, static_cast<std::int64_t>(g_stride),
                 static_cast<int>(j_count));
          ++energy_gemms;
          if (!same) {
            submit("RI-MP2 exchange fitted-integral batch", 'N', 'T', static_cast<int>(a_count),
                   static_cast<int>(b_count), static_cast<int>(na),
                   first_b.get() + j_begin * a_stride, b_values + i * b_stride,
                   exchange_device.get(), static_cast<std::int64_t>(a_stride), 0,
                   static_cast<std::int64_t>(g_stride), static_cast<int>(j_count));
            ++energy_gemms;
          }
          const std::size_t a_tiles = (a_count + kTile - 1) / kTile;
          const std::size_t b_tiles = (b_count + kTile - 1) / kTile;
          const std::size_t tile_blocks =
              same ? (a_tiles * (a_tiles + 1) / 2) : (a_tiles * b_tiles);
          const dim3 reduce_block(kTile, kTileRows);
          const dim3 reduce_grid(static_cast<unsigned>(std::min<std::size_t>(tile_blocks, 65535)),
                                 static_cast<unsigned>(std::min<std::size_t>(j_count, 65535)));
          reduce_ri_mp2_block<<<reduce_grid, reduce_block, 0, stream>>>(
              direct_device.get(), same ? nullptr : exchange_device.get(), g_stride, g_stride,
              a_count, b_count, j_count, no, nv, i, j_begin, a_begin, b_begin, eps_device.get(),
              same, pair_device.get());
          cuda_check(cudaGetLastError(), "launch RI-MP2 energy reduction");
          contribution_blocks += j_count;
        }
      }
    }
  }
  // The outer wall/event scope is intentionally one stream-resident endpoint:
  // transformed B never crosses the host boundary.
  cuda_check(cudaStreamSynchronize(stream), "finish RI-MP2 transformed contractions");
  result.metrics.library_ms += std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - transform_started)
                                   .count();

  runtime::cuda_trace::trace_counter("ri_mp2_source_passes", source_passes);
  runtime::cuda_trace::trace_counter("ri_mp2_source_row_generations", source_row_generations);
  runtime::cuda_trace::trace_counter("ri_mp2_ao_to_mo_gemms", transform_gemms);
  runtime::cuda_trace::trace_counter("ri_mp2_energy_gemms", energy_gemms);
  runtime::cuda_trace::trace_counter("ri_mp2_contribution_blocks", contribution_blocks);
  const auto b_storage_bytes = bytes(posthf::checked_add(first_b.size(), second_b.size()));
  runtime::cuda_trace::trace_counter("ri_mp2_resident_b_bytes", b_storage_bytes);

  reduce_pair_sums<<<1, kThreads, 0, stream>>>(pair_device.get(), elements2(no, no),
                                               result_device.get());
  cuda_check(cudaGetLastError(), "launch RI-MP2 final reduction");
  double host_result[2]{};
  {
    // Synchronize stream before unwinding stack local `host_result` if timer.measure throws
    // after cudaMemcpyAsync has already enqueued the D2H DMA.
    struct StreamDrainGuard {
      cudaStream_t s;
      ~StreamDrainGuard() noexcept {
        if (s != nullptr) (void)cudaStreamSynchronize(s);
      }
    } drain_guard{stream};
    result.metrics.output_ms += timer.measure(stream, [&] {
      cuda_check(cudaMemcpyAsync(host_result, result_device.get(), sizeof(host_result),
                                 cudaMemcpyDeviceToHost, stream),
                 "download RI-MP2 energy scalars");
    });
    drain_guard.s = nullptr;
  }
  if (!std::isfinite(host_result[0]) || !std::isfinite(host_result[1]))
    throw std::runtime_error("nonfinite CUDA RI-MP2 energy accumulation");
  result.opposite_spin = host_result[0];
  result.same_spin = host_result[1];
  result.source_passes = source_passes;
  result.logical_tiles = posthf::checked_mul(elements2(no, no), elements2(blocks, blocks));

  const std::size_t metric_bytes = bytes(elements2(na, na));
  const std::size_t metric_diagnostic_bytes = posthf::checked_add(bytes(na), sizeof(int));
  result.transfer_bytes = coefficient_bytes;
  result.transfer_bytes = posthf::checked_add(result.transfer_bytes, metric_bytes);  // source D2H
  result.transfer_bytes = posthf::checked_add(result.transfer_bytes, metric_bytes);  // plan H2D
  result.transfer_bytes = posthf::checked_add(result.transfer_bytes, metric_diagnostic_bytes);
  result.transfer_bytes = posthf::checked_add(result.transfer_bytes, bytes(na));  // scales H2D
  result.transfer_bytes = posthf::checked_add(result.transfer_bytes, sizeof(host_result));
  const auto metric_h2d_bytes = posthf::checked_add(metric_bytes, bytes(na));
  const auto total_h2d_bytes = posthf::checked_add(coefficient_bytes, metric_h2d_bytes);
  const auto total_d2h_bytes = posthf::checked_add(
      posthf::checked_add(metric_bytes, metric_diagnostic_bytes), sizeof(host_result));
  runtime::cuda_trace::trace_counter("ri_mp2_transfer_bytes", result.transfer_bytes);
  runtime::cuda_trace::trace_counter("ri_mp2_h2d_bytes", total_h2d_bytes);
  runtime::cuda_trace::trace_counter("ri_mp2_d2h_bytes", total_d2h_bytes);
  runtime::cuda_trace::trace_counter("ri_mp2_metric_d2h_bytes", metric_bytes);
  runtime::cuda_trace::trace_counter("ri_mp2_metric_diagnostic_d2h_bytes", metric_diagnostic_bytes);
  runtime::cuda_trace::trace_counter("ri_mp2_metric_h2d_bytes", metric_h2d_bytes);
  runtime::cuda_trace::trace_counter("ri_mp2_coefficient_h2d_bytes", coefficient_bytes);
  runtime::cuda_trace::trace_counter("ri_mp2_final_d2h_bytes", sizeof(host_result));

  const auto working_elements = posthf::checked_add(
      posthf::checked_add(posthf::checked_add(cocc_device.size(), cvir_device.size()),
                          posthf::checked_add(eps_device.size(), row_device.size())),
      posthf::checked_add(
          posthf::checked_add(tmp_device.size(), first_b.size()),
          posthf::checked_add(
              posthf::checked_add(second_b.size(), direct_device.size()),
              posthf::checked_add(exchange_device.size(),
                                  posthf::checked_add(pair_device.size(), result_device.size())))));
  const auto working_device_bytes = bytes(working_elements);
  const auto plan_device_bytes = plan_diagnostic.device_resident_bytes;
  result.metrics.owned_device_bytes =
      static_cast<std::uint64_t>(posthf::checked_add(plan_device_bytes, working_device_bytes));
  runtime::cuda_trace::trace_counter("ri_mp2_plan_device_resident_bytes", plan_device_bytes);
  runtime::cuda_trace::trace_counter("ri_mp2_plan_host_resident_bytes",
                                     plan_diagnostic.host_resident_bytes);
  runtime::cuda_trace::trace_counter("ri_mp2_plan_peak_device_bytes",
                                     plan_diagnostic.peak_device_bytes);
  runtime::cuda_trace::trace_counter("ri_mp2_plan_peak_host_bytes",
                                     plan_diagnostic.peak_host_bytes);
  runtime::cuda_trace::trace_counter("ri_mp2_working_device_bytes", working_device_bytes);
  result.metrics.device_ms = result.metrics.input_ms + result.metrics.output_ms +
                             result.metrics.library_ms + result.metrics.kernel_ms;
  return result;
}

}  // namespace generativeqc::mp2
