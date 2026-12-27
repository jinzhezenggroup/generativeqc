#include "dft/cuda_xc.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "dft/compact_range_df_policy.hpp"
#include "dft/grid_spatial_order.hpp"
#include "dft/semilocal_family.hpp"
#include "dft/split_hybrid_cuda_domain.hpp"
#include "generated_libxc_semilocal_cuda_registry.hpp"
#include "generated_split_hybrid_registry.cuh"
#include "generativeqc/generativeqc.hpp"
#include "r2scan_cuda_domain.hpp"
#include "runtime/df_progress_trace.hpp"
#include "runtime/resource_cuda.cuh"
#include "tensor/cuda_error.hpp"

#if defined(GENERATIVEQC_TEST_HOOKS)
namespace {
thread_local cudaError_t fail_next_xc_status = cudaSuccess;
thread_local cudaError_t fail_next_nonlocal_xc_status = cudaSuccess;
}  // namespace
extern "C" void xc_cuda_fail_next_runtime_for_test_v1() { fail_next_xc_status = cudaErrorUnknown; }
extern "C" void xc_cuda_fail_next_allocation_for_test_v1() {
  fail_next_xc_status = cudaErrorMemoryAllocation;
}
extern "C" void xc_cuda_fail_next_nonlocal_runtime_for_test_v1() {
  fail_next_nonlocal_xc_status = cudaErrorUnknown;
}
extern "C" void xc_cuda_fail_next_nonlocal_allocation_for_test_v1() {
  fail_next_nonlocal_xc_status = cudaErrorMemoryAllocation;
}
#endif

namespace generativeqc::dft {
namespace {
using generativeqc::runtime::PrecisionPhase;
using generativeqc::runtime::size_add;
using generativeqc::runtime::size_mul;
using generativeqc::runtime::strict_fp64_precision;

struct CudaXcProgramTraits {
  bool supported{};
  bool requires_gradient{};
  bool requires_tau{};
  CudaXcFastPathCapabilities fast_paths{};
};

CudaXcProgramTraits cuda_xc_program_traits(std::uint32_t functional) noexcept {
  if (is_linked_cuda_split_hybrid_point(functional)) return {true, true, true, {}};
  if (kCudaR2scanVariational && functional == kCudaR2scanVariationalDomain)
    functional = semilocal_family_code(SemilocalFamily::R2scan);
  if (const auto* metadata = semilocal_family_metadata_from_code(functional))
    return {metadata->cuda_ks, metadata->requires_gradient, metadata->requires_tau,
            metadata->cuda_fast_paths};
  if (generated::split_hybrid_registered(functional))
    return {true, true, generated::split_hybrid_is_mgga(functional),
            generated::split_hybrid_fast_path_capabilities(functional)};
  if (const auto* program = generated::automatic_cuda_point_entry(functional))
    return {true, program->ingredient_mask != 1U, program->ingredient_mask == 15U,
            program->fast_paths};
  return {};
}

void check(cudaError_t status) {
  if (status == cudaErrorMemoryAllocation) throw std::bad_alloc();
  if (status != cudaSuccess)
    throw generativeqc::Error(GENERATIVEQC_STATUS_CUDA_ERROR, cudaGetErrorString(status));
}
void device_pointer(const void* pointer, int device) {
  if (!pointer) throw std::invalid_argument("null CUDA XC device buffer");
  cudaPointerAttributes attributes{};
  check(cudaPointerGetAttributes(&attributes, pointer));
  if (attributes.type != cudaMemoryTypeDevice || attributes.device != device)
    throw std::invalid_argument("CUDA XC requires a device buffer on the current device");
}
// Build before publishing a local map. A failed allocation leaves the prior
// dense binding valid; no per-tile search occurs after setup or during capture.
std::vector<CudaXcDensityLauncher> local_density_launchers(
    const CudaXcLayout& layout, const std::vector<std::size_t>& offsets) {
  std::vector<CudaXcDensityLauncher> result;
  result.reserve(offsets.size() - 1);
  for (std::size_t tile = 0; tile + 1 < offsets.size(); ++tile) {
    const auto count = std::min(layout.tile_points, layout.npoint - tile * layout.tile_points);
    result.push_back(cuda_xc_detail::prepare_density_binding(offsets[tile + 1] - offsets[tile],
                                                             count, layout.spins, layout.work_jets,
                                                             strict_fp64_precision(), 1)
                         .launch);
  }
  return result;
}
}  // namespace

CudaXcFastPathCapabilities cuda_xc_fast_path_capabilities(std::uint32_t functional) noexcept {
  return cuda_xc_program_traits(functional).fast_paths;
}

CudaXcLayout cuda_xc_layout(const AoBasis& basis, const MolecularGrid& grid,
                            std::uint32_t functional, bool unrestricted, std::size_t tile_points,
                            CudaXcAoPrecision ao_precision, double exchange_scale,
                            double correlation_scale, bool borrow_resident_grid,
                            const CudaXcPointProgram* user_program) {
  // Equal dimensions alone cannot bind a grid to its current geometry/basis.
  const AoBasis grid_basis(grid.system());
  if (basis.nao != grid_basis.nao || basis.natom != grid_basis.natom ||
      basis.nprimitive != grid_basis.nprimitive || basis.packed != grid_basis.packed)
    throw std::invalid_argument("CUDA XC grid/basis identity mismatch");
  if (borrow_resident_grid && !grid.cuda_view())
    throw std::invalid_argument("CUDA XC requested a resident grid from a host-only owner");
  return cuda_xc_layout_shape(basis.natom, basis.nprimitive, basis.nao, grid.point_count(),
                              functional, unrestricted, tile_points, false, ao_precision,
                              exchange_scale, correlation_scale, borrow_resident_grid,
                              user_program);
}

CudaXcLayout cuda_xc_layout_shape(std::size_t atoms, std::size_t primitives, std::size_t nao,
                                  std::size_t points, std::uint32_t functional, bool unrestricted,
                                  std::size_t tile_points, bool response,
                                  CudaXcAoPrecision ao_precision, double exchange_scale,
                                  double correlation_scale, bool borrow_resident_grid,
                                  const CudaXcPointProgram* user_program) {
  const auto program =
      user_program
          ? CudaXcProgramTraits{user_program->functional_code == functional && user_program->launch,
                                user_program->ingredient_mask != 1,
                                user_program->ingredient_mask == 15,
                                {}}
          : cuda_xc_program_traits(functional);
  if (!atoms || !primitives || !nao || !points || !tile_points || tile_points > INT_MAX ||
      atoms > INT_MAX || primitives > INT_MAX || nao > INT_MAX || !program.supported)
    throw std::invalid_argument("invalid CUDA XC resource shape");
  if (!std::isfinite(exchange_scale) || !std::isfinite(correlation_scale) || exchange_scale < 0.0 ||
      correlation_scale < 0.0)
    throw std::invalid_argument("invalid CUDA XC component scale");
  const bool scaled = exchange_scale != 1.0 || correlation_scale != 1.0;
  if (scaled && !cuda_xc_capability_qualified(program.fast_paths.component_scaling))
    throw std::invalid_argument("scaled CUDA XC point program is not qualified");
  if (response && !cuda_xc_capability_qualified(program.fast_paths.response))
    throw std::invalid_argument("CUDA XC response is not qualified for this point program");
  if (ao_precision != CudaXcAoPrecision::Fp64 &&
      ao_precision != CudaXcAoPrecision::Fp32ComputeFp64Storage)
    throw std::invalid_argument("unknown CUDA XC AO precision");
  if (ao_precision == CudaXcAoPrecision::Fp32ComputeFp64Storage &&
      !cuda_xc_capability_qualified(program.fast_paths.mixed_ao_precision))
    throw std::invalid_argument(
        "mixed CUDA XC AO precision is not qualified for this point program");
  if (ao_precision == CudaXcAoPrecision::Fp32ComputeFp64Storage && response)
    throw std::invalid_argument("CUDA XC response currently requires strict FP64 AO evaluation");
  constexpr auto overflow = "CUDA XC storage overflow";
  const auto packed =
      size_add(size_add(size_mul(3, atoms, overflow), size_mul(2, primitives, overflow), overflow),
               size_mul(16, nao, overflow), overflow);
  const auto ao_jets = program.requires_gradient ? 4U : 1U;
  const auto work_jets = program.requires_tau ? 4U : 1U;
  const auto feature_terms = program.requires_gradient ? (program.requires_tau ? 5U : 4U) : 1U;
  CudaXcLayout out{atoms,
                   primitives,
                   nao,
                   points,
                   std::min(tile_points, points),
                   unrestricted ? 2U : 1U,
                   ao_jets,
                   work_jets,
                   feature_terms,
                   packed,
                   0,
                   functional,
                   exchange_scale,
                   correlation_scale,
                   response,
                   ao_precision};
  out.borrowed_grid = borrow_resident_grid;
  out.user_program = user_program;
  out.fast_paths = program.fast_paths;
  std::size_t elements = out.packed_elements;
  if (!out.borrowed_grid)
    elements = size_add(elements, size_mul(4, out.npoint, overflow), overflow);
  const auto panel = size_mul(out.tile_points, out.nao, overflow);
  const auto panel_terms =
      size_add(out.jets, size_mul(out.spins, out.work_jets, overflow), overflow);
  elements = size_add(elements, size_mul(panel_terms, panel, overflow), overflow);
  auto feature_storage = size_mul(response ? 3 : 2, out.spins, overflow);
  feature_storage = size_mul(feature_storage, out.feature_terms, overflow);
  feature_storage = size_add(feature_storage, 3, overflow);
  elements = size_add(elements, size_mul(feature_storage, out.tile_points, overflow), overflow);
  const auto matrix = size_mul(out.nao, out.nao, overflow);
  elements = size_add(elements, size_mul(out.spins, matrix, overflow), overflow);
  elements = size_add(elements, kCudaXcTotalStorageElements, overflow);
  // The compensated totals and historical double-sized error slot share the
  // same overflow-checked request used by allocation and resource planning.
  out.device_bytes = size_mul(size_add(elements, 1, overflow), sizeof(double), overflow);
  return out;
}

CudaXcExecutionCapabilities cuda_xc_execution_capabilities(const CudaXcLayout& layout) {
  if (layout.user_program) return {};
  const auto program =
      cuda_xc_detail::resolve_point_capabilities(layout.functional, layout.response);
  const bool physical =
      !layout.response && layout.nao != 0 && layout.npoint != 0 && layout.tile_points != 0;
  return {
      physical && !layout.local_ao && layout.ao_precision == CudaXcAoPrecision::Fp64 &&
          program.local_ao_selection,
      physical && !layout.local_ao && program.mixed_density_contraction,
  };
}

CudaXcLayout cuda_xc_local_ao_layout_shape(CudaXcLayout dense, std::size_t entries,
                                           int derivative_order) {
  if (!cuda_xc_execution_capabilities(dense).local_ao_selection || dense.ao_map_entries ||
      dense.host_ao_map_bytes)
    throw std::invalid_argument("local CUDA XC maps require a dense physical FP64 layout");
  const int required_order = dense.jets == 1    ? 0
                             : dense.jets == 4  ? 1
                             : dense.jets == 10 ? 2
                             : dense.jets == 20 ? 3
                                                : -1;
  if (required_order < 0 || derivative_order < required_order || derivative_order > 3)
    throw std::invalid_argument("local CUDA XC map lacks the required derivative capability");
  const auto tiles = 1 + (dense.npoint - 1) / dense.tile_points;
  constexpr auto overflow = "local CUDA XC map storage overflow";
  if (entries > size_mul(tiles, dense.nao, overflow))
    throw std::invalid_argument("local CUDA XC map exceeds its dense domain");
  dense.local_ao = true;
  dense.map_derivative_order = derivative_order;
  dense.ao_map_entries = entries;
  dense.host_ao_map_bytes =
      size_add(size_mul(size_add(tiles, 1, overflow), sizeof(std::size_t), overflow),
               size_mul(tiles, sizeof(CudaXcDensityLauncher), overflow), overflow);
  dense.device_bytes =
      size_add(dense.device_bytes, size_mul(entries, sizeof(std::size_t), overflow), overflow);
  return dense;
}

CudaXcLayout cuda_xc_local_ao_layout(CudaXcLayout dense, const CudaXcAoTiles& maps) {
  const auto selected =
      cuda_xc_local_ao_layout_shape(dense, maps.indices.size(), maps.derivative_order);
  const auto tiles = 1 + (dense.npoint - 1) / dense.tile_points;
  if (maps.offsets.size() != tiles + 1 || maps.offsets.front() != 0 ||
      maps.offsets.back() != maps.indices.size())
    throw std::invalid_argument("local CUDA XC map offsets differ from the point tile domain");
  for (std::size_t tile = 0; tile < tiles; ++tile) {
    const auto first = maps.offsets[tile], last = maps.offsets[tile + 1];
    if (first > last || last > maps.indices.size() || last - first > dense.nao)
      throw std::invalid_argument("invalid local CUDA XC map extent");
    for (auto i = first; i < last; ++i)
      if (maps.indices[i] >= dense.nao || (i > first && maps.indices[i - 1] >= maps.indices[i]))
        throw std::invalid_argument("local CUDA XC AO maps must be sorted, unique and in range");
  }
  return selected;
}

CudaXcAoSelectionResources cuda_xc_ao_selection_resources(const CudaXcLayout& dense) {
  if (!cuda_xc_execution_capabilities(dense).local_ao_selection)
    throw std::invalid_argument("AO discovery requires a dense physical FP64 XC layout");
  constexpr auto overflow = "CUDA XC AO discovery resource overflow";
  CudaXcAoSelectionResources result;
  result.tiles = 1 + (dense.npoint - 1) / dense.tile_points;
  result.max_entries = size_mul(result.tiles, dense.nao, overflow);
  const auto indices = size_mul(result.max_entries, sizeof(std::size_t), overflow);
  result.device_bytes = size_add(dense.device_bytes, indices, overflow);
  const auto offsets = size_mul(size_add(result.tiles, 1, overflow), sizeof(std::size_t), overflow);
  result.host_peak_bytes = size_add(
      size_add(size_add(size_mul(dense.nao, sizeof(std::size_t), overflow), offsets, overflow),
               size_mul(dense.nao, sizeof(unsigned), overflow), overflow),
      size_mul(result.tiles, sizeof(CudaXcDensityLauncher), overflow), overflow);
  return result;
}

CudaXcPlan::CudaXcPlan(const AoBasis& basis, const MolecularGrid& grid, std::uint32_t functional,
                       bool unrestricted, std::size_t tile_points, void* arena,
                       std::size_t arena_bytes, cudaStream_t stream, CudaXcAoPrecision ao_precision,
                       double exchange_scale, double correlation_scale, bool borrow_resident_grid)
    : CudaXcPlan(cuda_xc_layout(basis, grid, functional, unrestricted, tile_points, ao_precision,
                                exchange_scale, correlation_scale, borrow_resident_grid),
                 basis.packed, grid.points(), grid.weights(), arena, arena_bytes, stream,
                 borrow_resident_grid ? grid.cuda_view() : CudaMolecularGridView{}) {}

CudaXcPlan::CudaXcPlan(CudaXcLayout layout, const std::vector<double>& packed_basis,
                       const std::vector<double>& points, const std::vector<double>& weights,
                       void* arena, std::size_t arena_bytes, cudaStream_t stream,
                       CudaMolecularGridView borrowed_grid, const CudaXcAoTiles* ao_maps)
    : layout_(cuda_xc_layout_shape(layout.natom, layout.nprimitive, layout.nao, layout.npoint,
                                   layout.functional, layout.spins == 2, layout.tile_points,
                                   layout.response, layout.ao_precision, layout.exchange_scale,
                                   layout.correlation_scale, layout.borrowed_grid,
                                   layout.user_program)),
      point_binding_(
          layout_.user_program
              ? CudaXcPointBinding{layout_.user_program->launch, nullptr, layout_.user_program}
              : cuda_xc_detail::resolve_point_binding(layout_.functional, layout_.response)),
      arena_(arena),
      arena_bytes_(arena_bytes),
      stream_(stream) {
  if (ao_maps) {
    layout_ = cuda_xc_local_ao_layout(layout_, *ao_maps);
    ao_offsets_ = ao_maps->offsets;
  }
  if (layout.local_ao != layout_.local_ao || layout.ao_map_entries != layout_.ao_map_entries ||
      layout.host_ao_map_bytes != layout_.host_ao_map_bytes ||
      layout.device_bytes != layout_.device_bytes)
    throw std::invalid_argument("CUDA XC local map resource layout mismatch");
  if (layout.spins != 1 && layout.spins != 2)
    throw std::invalid_argument("CUDA XC spin layout is invalid");
  if (packed_basis.size() != layout_.packed_elements || points.size() != 3 * layout_.npoint ||
      weights.size() != layout_.npoint)
    throw std::invalid_argument("CUDA XC explicit source shape mismatch");
  if (layout_.borrowed_grid != static_cast<bool>(borrowed_grid))
    throw std::invalid_argument("CUDA XC resident-grid layout/source mismatch");
  if (arena_bytes < layout_.device_bytes ||
      reinterpret_cast<std::uintptr_t>(arena) % alignof(double))
    throw std::invalid_argument("CUDA XC arena is too small or misaligned");
  check(cudaGetDevice(&device_));
  device_pointer(arena, device_);
  if (borrowed_grid) {
    if (borrowed_grid.device != device_ || borrowed_grid.point_count != layout_.npoint ||
        borrowed_grid.device_bytes !=
            cuda_resident_grid_bytes(layout_.npoint,
                                     borrowed_grid.atom_offsets ? layout_.natom : 0))
      throw std::invalid_argument("CUDA XC resident grid has incompatible device or shape");
    device_pointer(borrowed_grid.points, device_);
    device_pointer(borrowed_grid.weights, device_);
    grid_lifetime_ = borrowed_grid.lifetime;
  }
  prepare_density(strict_fp64_precision());
  const auto& l = layout_;
  generativeqc::runtime::BorrowedWorkspace arena_view(arena, arena_bytes);
  generativeqc::runtime::WorkspaceLayout workspace;
  auto take_double = [&](std::size_t count) {
    std::size_t offset = 0;
    if (!workspace.append<double>(count, offset))
      throw std::overflow_error("CUDA XC workspace layout overflow");
    return arena_view.view<double>(offset, count).data;
  };
  basis_ = take_double(l.packed_elements);
  double *owned_points = nullptr, *owned_weights = nullptr;
  if (l.borrowed_grid) {
    points_ = const_cast<double*>(borrowed_grid.points);
    weights_ = const_cast<double*>(borrowed_grid.weights);
  } else {
    owned_points = take_double(size_mul(3, l.npoint, "CUDA XC workspace layout overflow"));
    owned_weights = take_double(l.npoint);
    points_ = owned_points;
    weights_ = owned_weights;
  }
  const auto panel = size_mul(l.tile_points, l.nao, "CUDA XC workspace layout overflow");
  ao_ = take_double(size_mul(l.jets, panel, "CUDA XC workspace layout overflow"));
  work_ = take_double(size_mul(size_mul(l.spins, l.work_jets, "CUDA XC workspace layout overflow"),
                               panel, "CUDA XC workspace layout overflow"));
  const auto feature_panel =
      size_mul(l.spins, l.feature_terms, "CUDA XC workspace layout overflow");
  features_ =
      take_double(size_mul(feature_panel, l.tile_points, "CUDA XC workspace layout overflow"));
  coefficients_ =
      take_double(size_mul(feature_panel, l.tile_points, "CUDA XC workspace layout overflow"));
  if (l.response)
    delta_features_ =
        take_double(size_mul(feature_panel, l.tile_points, "CUDA XC workspace layout overflow"));
  point_totals_ = take_double(size_mul(3, l.tile_points, "CUDA XC workspace layout overflow"));
  const auto matrix = size_mul(l.nao, l.nao, "CUDA XC workspace layout overflow");
  potential_ = take_double(size_mul(l.spins, matrix, "CUDA XC workspace layout overflow"));
  totals_ = take_double(kCudaXcTotalStorageElements);
  auto* error_storage = take_double(1);
  error_ = reinterpret_cast<int*>(error_storage);
  if (l.ao_map_entries) {
    std::size_t offset = 0;
    if (!workspace.append<std::size_t>(l.ao_map_entries, offset))
      throw std::overflow_error("local CUDA XC map storage overflow");
    ao_ids_ = arena_view.view<std::size_t>(offset, l.ao_map_entries).data;
  }
  if (workspace.bytes() != layout_.device_bytes)
    throw std::logic_error("CUDA XC workspace layout mismatch");
  try {
    check(cudaMemcpyAsync(basis_, packed_basis.data(), l.packed_elements * sizeof(double),
                          cudaMemcpyHostToDevice, stream_));
    if (!l.borrowed_grid) {
      check(cudaMemcpyAsync(owned_points, points.data(), 3 * l.npoint * sizeof(double),
                            cudaMemcpyHostToDevice, stream_));
      check(cudaMemcpyAsync(owned_weights, weights.data(), l.npoint * sizeof(double),
                            cudaMemcpyHostToDevice, stream_));
    }
    if (l.ao_map_entries)
      check(cudaMemcpyAsync(ao_ids_, ao_maps->indices.data(),
                            l.ao_map_entries * sizeof(std::size_t), cudaMemcpyHostToDevice,
                            stream_));
    // Complete setup before releasing borrowed host quadrature/basis inputs.
    check(cudaStreamSynchronize(stream_));
  } catch (...) {
    cudaStreamSynchronize(stream_);
    throw;
  }
  const auto setup_elements =
      l.borrowed_grid
          ? l.packed_elements
          : size_add(l.packed_elements, size_mul(4, l.npoint, "CUDA XC transfer size overflow"),
                     "CUDA XC transfer size overflow");
  transfers_.setup_h2d_bytes =
      size_add(size_mul(setup_elements, sizeof(double), "CUDA XC transfer size overflow"),
               size_mul(l.ao_map_entries, sizeof(std::size_t), "CUDA XC transfer size overflow"),
               "CUDA XC transfer size overflow");
  transfers_.synchronizations = 1;
  canonical_points_ = points_;
  canonical_weights_ = weights_;
  prepare_potential();
}

bool CudaXcPlan::prepare_spatial_grid(const MolecularGrid& grid, std::size_t host_budget,
                                      std::size_t device_budget) {
  return prepare_spatial_grid(grid, host_budget, device_budget, false);
}

bool CudaXcPlan::prepare_spatial_grid(const MolecularGrid& grid, std::size_t host_budget,
                                      std::size_t device_budget, bool recursive_bisection) {
  check_device();
  if (evaluation_started_ || layout_.local_ao || point_batch_arena_ || spatial_grid_)
    throw std::logic_error("spatial XC ordering requires an unused unmapped owner");
  cudaStreamCaptureStatus capture{};
  check(cudaStreamIsCapturing(stream_, &capture));
  if (capture != cudaStreamCaptureStatusNone)
    throw std::invalid_argument("spatial XC preparation cannot capture");
  const auto source = grid.cuda_view();
  if (!layout_.borrowed_grid || layout_.response || !source || source.points != canonical_points_ ||
      source.weights != canonical_weights_ || source.device != device_ ||
      source.point_count != layout_.npoint)
    throw std::invalid_argument("spatial XC ordering requires its canonical resident source");
  const auto n = layout_.npoint;
  const auto bytes = size_mul(n, 4 * sizeof(double), "spatial XC device extent overflow");
  // Upper bound includes permutation construction and all reordered staging,
  // although the temporary atom/group arrays are released before upload.
  const auto index_bytes =
      size_mul(size_add(size_mul(2, n, "spatial XC index extent overflow"),
                        size_mul(4, layout_.natom, "spatial XC index extent overflow"),
                        "spatial XC index extent overflow"),
               sizeof(std::size_t), "spatial XC index extent overflow");
  if (bytes > device_budget ||
      size_add(bytes, index_bytes, "spatial XC host extent overflow") > host_budget)
    return false;
  double* allocation = nullptr;
  bool host_oom = false;
  const auto status =
      runtime::resource_cuda_malloc(reinterpret_cast<void**>(&allocation), bytes, &host_oom);
  if (status == cudaErrorMemoryAllocation) {
    if (host_oom) throw std::bad_alloc();
    const auto pending = cudaGetLastError();
    if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation) check(pending);
    return false;
  }
  check(status);
  // Host staging stays live through both the successful fence and failure
  // drain. Publish no pointer or accounting until the whole permutation lands.
  std::vector<double> staging;
  try {
    const auto order = recursive_bisection ? bisected_grid_order(grid, layout_.tile_points)
                                           : spatial_grid_order(grid);
    staging.resize(4 * n);
    for (std::size_t p = 0; p < n; ++p) {
      std::copy_n(grid.points().data() + 3 * order[p], 3, staging.data() + 3 * p);
      staging[3 * n + p] = grid.weights()[order[p]];
    }
    check(cudaMemcpyAsync(allocation, staging.data(), bytes, cudaMemcpyHostToDevice, stream_));
    check(cudaStreamSynchronize(stream_));
  } catch (...) {
    cudaStreamSynchronize(stream_);
    runtime::resource_cuda_free(allocation);
    throw;
  }
  spatial_grid_ = allocation;
  spatial_grid_bytes_ = bytes;
  points_ = allocation;
  weights_ = allocation + 3 * n;
  transfers_.setup_h2d_bytes += bytes;
  ++transfers_.synchronizations;
  return true;
}

void CudaXcPlan::prepare_point_batches(std::size_t requested_tiles, std::size_t device_budget,
                                       bool compact, bool ragged) {
  check_device();
  if (evaluation_started_ || point_batch_arena_)
    throw std::logic_error("XC point batching requires an unused unbatched owner");
  cudaStreamCaptureStatus capture{};
  check(cudaStreamIsCapturing(stream_, &capture));
  if (capture != cudaStreamCaptureStatusNone)
    throw std::invalid_argument("XC point batch preparation cannot capture");
  // The prepared provider carries production qualification separately from
  // raw kernel availability. Unsupported providers retain the bounded tile.
  if (!point_binding_.launch_batch) return;
  if (!admitted_density_[0].precision.arithmetic.is_strict_fp64()) return;
  // Optional providers keep their qualified materialization/epilogue. This
  // candidate must never silently replace a selected library execution path.
  compact = compact && !(density_provider_ && density_provider_->enabled()) &&
            !(potential_binding_ && potential_binding_->diagnostic().provider_allowance);
  const auto plan = cuda_xc_detail::prepare_point_batch_plan(layout_, ao_offsets_, requested_tiles,
                                                             device_budget, compact, ragged);
  if (plan.tiles == 1) return;
  const auto launcher = point_binding_.launch_batch;
  double* arena = nullptr;
  bool host_oom = false;
  const auto status = generativeqc::runtime::resource_cuda_malloc(reinterpret_cast<void**>(&arena),
                                                                  plan.device_bytes, &host_oom);
  if (status == cudaErrorMemoryAllocation) {
    if (host_oom) throw std::bad_alloc();
    const auto pending = cudaGetLastError();
    if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation) check(pending);
    return;
  }
  check(status);
  // Keep staging alive through the failure drain as well as the success fence.
  std::vector<CudaXcCompactTile> tiles;
  try {
    if (plan.compact) {
      const auto tile_count = 1 + (layout_.npoint - 1) / layout_.tile_points;
      tiles.reserve(tile_count);
      std::size_t ao_offset = 0, work_offset = 0, potential_offset = 0;
      bool grouped = false;
      for (std::size_t tile = 0; tile < tile_count; ++tile) {
        if (tile % plan.tiles == 0) {
          ao_offset = work_offset = potential_offset = 0;
          grouped = cuda_xc_detail::compact_point_batch_admitted(
              layout_, ao_offsets_, tile, std::min(tile_count, tile + plan.tiles), plan.ragged);
        }
        const auto begin = tile * layout_.tile_points;
        const auto count = std::min(layout_.tile_points, layout_.npoint - begin);
        const auto active =
            layout_.local_ao ? ao_offsets_[tile + 1] - ao_offsets_[tile] : layout_.nao;
        tiles.push_back({begin, count, active, layout_.local_ao ? ao_offsets_[tile] : 0, ao_offset,
                         work_offset, potential_offset});
        ao_offset += count * active * layout_.jets;
        if (grouped) {
          work_offset += count * active * layout_.spins * layout_.work_jets;
          potential_offset += active * active * layout_.spins;
        }
      }
      auto* descriptors = arena + plan.ao_elements + 2 * plan.feature_elements +
                          plan.total_elements + plan.work_elements + plan.potential_elements;
      check(cudaMemcpyAsync(descriptors, tiles.data(), plan.descriptor_bytes,
                            cudaMemcpyHostToDevice, stream_));
      // The setup-only staging vector cannot outlive an unfinished H2D copy.
      check(cudaStreamSynchronize(stream_));
    }
  } catch (...) {
    cudaStreamSynchronize(stream_);
    generativeqc::runtime::resource_cuda_free(arena);
    throw;
  }
  point_batch_arena_ = arena;
  point_batch_plan_ = plan;
  point_batch_launcher_ = launcher;
  if (plan.compact) {
    transfers_.setup_h2d_bytes += plan.descriptor_bytes;
    ++transfers_.synchronizations;
  }
  runtime::df_progress::Scope trace("cuda_xc_batch_plan", "host_prepared");
  runtime::df_progress::Scope::number("tiles_per_batch", plan.tiles);
  runtime::df_progress::Scope::number("compact", plan.compact);
  runtime::df_progress::Scope::number("ragged", plan.ragged);
  runtime::df_progress::Scope::number("device_bytes", plan.device_bytes);
  runtime::df_progress::Scope::number("compact_groups", plan.compact_groups);
  runtime::df_progress::Scope::number("compact_tiles", plan.compact_tiles);
  runtime::df_progress::Scope::number("compact_nonempty_tiles", plan.compact_nonempty_tiles);
  runtime::df_progress::Scope::number("compact_large_tiles", plan.compact_large_tiles);
  runtime::df_progress::Scope::number("max_active", ao_selection_work().max_active);
}

void CudaXcPlan::prepare_resident_ao(std::size_t device_budget) {
  check_device();
  if (evaluation_started_ || resident_ao_)
    throw std::logic_error("resident AO preparation requires an unused XC owner");
  if (!layout_.local_ao || layout_.response || layout_.jets != 4 ||
      layout_.ao_precision != CudaXcAoPrecision::Fp64)
    return;
  const auto bytes_per_visit = layout_.jets * sizeof(double);
  const auto capacity = device_budget / bytes_per_visit;
  std::size_t visits{};
  for (std::size_t tile = 0; tile + 1 < ao_offsets_.size(); ++tile) {
    const auto count = std::min(layout_.tile_points, layout_.npoint - tile * layout_.tile_points);
    const auto active = ao_offsets_[tile + 1] - ao_offsets_[tile];
    if (active > (capacity - visits) / count) return;
    visits += active * count;
  }
  if (!visits) return;
  const auto bytes = visits * bytes_per_visit;
  std::size_t available{}, total{};
  check(cudaMemGetInfo(&available, &total));
  if (bytes > available / 4) return;
  cudaStreamCaptureStatus capture{};
  check(cudaStreamIsCapturing(stream_, &capture));
  if (capture != cudaStreamCaptureStatusNone)
    throw std::invalid_argument("resident AO preparation cannot capture");
  double* storage{};
  bool host_oom{};
  const auto status =
      runtime::resource_cuda_malloc(reinterpret_cast<void**>(&storage), bytes, &host_oom);
  if (status == cudaErrorMemoryAllocation) {
    if (host_oom) throw std::bad_alloc();
    const auto pending = cudaGetLastError();
    if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation) check(pending);
    return;
  }
  check(status);
  // Keep host error flag alive through both the success fence and failure drain.
  int error{};
  try {
    check(cudaMemsetAsync(error_, 0, sizeof(int), stream_));
    cuda_xc_detail::populate_selected_ao(layout_, stream_, basis_, points_, ao_offsets_, ao_ids_,
                                         storage, error_);
    check(cudaMemcpyAsync(&error, error_, sizeof(int), cudaMemcpyDeviceToHost, stream_));
    check(cudaStreamSynchronize(stream_));
    if (error) throw std::runtime_error("nonfinite selected XC AO panel");
  } catch (...) {
    cudaStreamSynchronize(stream_);
    runtime::resource_cuda_free(storage);
    throw;
  }
  resident_ao_ = storage;
  resident_ao_bytes_ = bytes;
  transfers_.output_d2h_bytes += sizeof(int);  // setup validation result
  ++transfers_.synchronizations;
}

std::size_t CudaXcPlan::retire_resident_ao() {
  if (!resident_ao_) return 0;
  check_device();
  const auto bytes = resident_ao_bytes_;
  auto* storage = resident_ao_;
  resident_ao_ = nullptr;
  resident_ao_bytes_ = 0;
  generativeqc::runtime::resource_cuda_free(storage);
  return bytes;
}

void CudaXcPlan::prepare_potential(std::size_t provider_budget, std::uint64_t expected_replays,
                                   bool compact_indexed_potential) {
  check_device();
  if (evaluation_started_)
    throw std::logic_error("XC potential preparation after evaluation began");
  // Re-preparation may replace the allocation-free incumbent, but must not
  // transiently own two optional-provider reservations under one allowance.
  if (potential_binding_ && potential_binding_->diagnostic().provider_allowance)
    throw std::logic_error("XC potential provider is already prepared");
  try {
    // Replay phases can lower arithmetic without mutating the physical layout.
    // They cannot inherit the automatic strict-FP64 library qualification.
    potential_binding_ = cuda_xc_detail::prepare_potential(
        layout_, stream_, mixed_matrix_contractions_ || mixed_pbe_ao_ ? 0 : provider_budget,
        expected_replays,
        compact_range_df_indexed_vxc(compact_indexed_potential, layout_.tile_points,
                                     point_binding_.launch_batch != nullptr));
  } catch (const generativeqc_tensor::DeviceAllocationError&) {
    throw std::bad_alloc();
  } catch (const generativeqc_tensor::DeviceRuntimeError& error) {
    throw generativeqc::Error(GENERATIVEQC_STATUS_CUDA_ERROR, error.what());
  }
  runtime::df_progress::Scope trace("cuda_xc_potential_binding");
  if (trace.enabled()) {
    const auto& plan = potential_binding_->diagnostic();
    runtime::df_progress::Scope::label("algorithm", plan.candidate.algorithm.data());
    runtime::df_progress::Scope::number("budget_bytes", provider_budget);
    runtime::df_progress::Scope::number("provider_allowance_bytes", plan.provider_allowance);
    runtime::df_progress::Scope::number("matrix_bytes", plan.matrix_bytes);
    runtime::df_progress::Scope::number("tile_points", layout_.tile_points);
    runtime::df_progress::Scope::number("point_launcher_bound", point_binding_.launch != nullptr);
    runtime::df_progress::Scope::number("point_batch_launcher_bound",
                                        point_binding_.launch_batch != nullptr);
    if (const auto* point = point_binding_.automatic_program)
      runtime::df_progress::Scope::label("automatic_point_program", point->identifier);
  }
}

void CudaXcPlan::prepare_mixed_pbe_points(bool mixed_ao, bool mixed_contractions) {
  check_device();
  if (evaluation_started_ || layout_.response || layout_.spins != 1 ||
      layout_.functional != static_cast<std::uint32_t>(SemilocalFamily::Pbe))
    throw std::invalid_argument("mixed point preparation requires physical restricted PBE");
  if (mixed_ao && !cuda_xc_capability_qualified(layout_.fast_paths.mixed_ao_precision))
    throw std::invalid_argument("mixed PBE AO arithmetic is unavailable for this point program");
  mixed_pbe_points_ = true;
  mixed_pbe_ao_ = mixed_ao;
  mixed_matrix_contractions_ = mixed_contractions;
}

void CudaXcPlan::prepare_mixed_matrix_contractions() {
  check_device();
  if (evaluation_started_ || !cuda_xc_detail::mixed_matrix_contractions_supported(layout_))
    throw std::invalid_argument("mixed matrix contractions require a supported physical XC layout");
  cudaStreamCaptureStatus capture{};
  check(cudaStreamIsCapturing(stream_, &capture));
  if (capture != cudaStreamCaptureStatusNone)
    throw std::invalid_argument("mixed matrix preparation cannot capture");
  mixed_matrix_contractions_ = true;
}

bool CudaXcPlan::density_provider_retirement_pending() const noexcept {
  return density_provider_ && !density_provider_->enabled() &&
         (density_provider_->diagnostic().matrix_bytes ||
          density_provider_->diagnostic().provider_allowance);
}

void CudaXcPlan::retire_density_provider() {
  try {
    if (density_provider_) density_provider_->release();
  } catch (const generativeqc_tensor::DeviceAllocationError&) {
    throw std::bad_alloc();
  } catch (const generativeqc_tensor::DeviceRuntimeError& error) {
    throw generativeqc::Error(GENERATIVEQC_STATUS_CUDA_ERROR, error.what());
  }
  provider_density_binding_.reset();
  density_provider_.reset();
}

void CudaXcPlan::prepare_density(generativeqc::runtime::PrecisionDirective admitted,
                                 std::uint64_t expected_replays, std::size_t provider_budget,
                                 std::size_t automatic_provider_budget) {
  check_device();
  if (evaluation_started_)
    throw std::invalid_argument("density binding is immutable after first evaluation");
  cudaStreamCaptureStatus capture{};
  check(cudaStreamIsCapturing(stream_, &capture));
  if (capture != cudaStreamCaptureStatusNone)
    throw std::invalid_argument("density preparation cannot capture");
  if (!admitted.is_strict_fp64() || mixed_matrix_contractions_ || mixed_pbe_ao_)
    automatic_provider_budget = 0;
  if (!admitted.is_strict_fp64() &&
      !cuda_xc_execution_capabilities(layout_).mixed_density_contraction)
    throw std::invalid_argument("mixed density contraction is not qualified for this domain");
  if (point_batch_arena_ && !admitted.is_strict_fp64())
    throw std::invalid_argument("batched point scheduling requires strict density arithmetic");
  if (!admitted.is_strict_fp64() &&
      !cuda_xc_capability_qualified(layout_.fast_paths.mixed_density_precision))
    throw std::invalid_argument(
        "mixed CUDA XC density precision is not qualified for this point program");
  // Replacing a live optional owner would transiently charge two provider
  // reservations. A zero-budget replacement can release it transactionally.
  if ((provider_budget || automatic_provider_budget) && density_provider_ &&
      density_provider_->enabled())
    throw std::logic_error("XC density provider is already prepared");
  // Prepare into temporaries so malformed admission/allocation cannot expose
  // a partially changed table. Only the final grid tile has a distinct shape.
  std::array<CudaXcDensityBinding, 2> strict, selected;
  const auto tail = 1 + (layout_.npoint - 1) % layout_.tile_points;
  for (std::size_t i = 0; i < 2; ++i) {
    const auto count = i ? tail : layout_.tile_points;
    strict[i] = cuda_xc_detail::prepare_density_binding(layout_.nao, count, layout_.spins,
                                                        layout_.work_jets, strict_fp64_precision(),
                                                        expected_replays);
    selected[i] = cuda_xc_detail::prepare_density_binding(
        layout_.nao, count, layout_.spins, layout_.work_jets, admitted, expected_replays);
  }
  if (layout_.local_ao && local_density_launchers_.empty())
    local_density_launchers_ = local_density_launchers(layout_, ao_offsets_);
  // Optional resources are prepared transactionally. The generated tables
  // remain available for mixed arithmetic, signed response and empty maps.
  // An empty indexed domain needs no materialized matrix or provider handle.
  const bool nonempty = !layout_.local_ao || ao_offsets_.back() != 0;
  std::unique_ptr<tensor::PreparedPanelProduct> provider;
  try {
    if ((provider_budget || automatic_provider_budget) && nonempty)
      provider = cuda_xc_detail::prepare_density_provider(
          layout_, stream_, provider_budget, automatic_provider_budget, expected_replays);
  } catch (const generativeqc_tensor::DeviceAllocationError&) {
    throw std::bad_alloc();
  } catch (const generativeqc_tensor::DeviceRuntimeError& error) {
    throw generativeqc::Error(GENERATIVEQC_STATUS_CUDA_ERROR, error.what());
  }
  std::unique_ptr<CudaXcDensityBinding> provider_binding;
  if (provider && provider->enabled()) {
    provider_binding = std::make_unique<CudaXcDensityBinding>(strict[0]);
    provider_binding->candidate = provider->diagnostic().candidate;
  }
  strict_density_ = strict;
  admitted_density_ = selected;
  provider_density_binding_ = std::move(provider_binding);
  density_provider_ = std::move(provider);
}

const tensor::PreparedPanelProduct* CudaXcPlan::density_execution_provider(
    PrecisionPhase phase) const {
  if (phase != PrecisionPhase::StrictAudit && phase != PrecisionPhase::Admitted)
    throw std::invalid_argument("unknown execution precision phase");
  const auto& binding =
      phase == PrecisionPhase::Admitted ? admitted_density_[0] : strict_density_[0];
  return density_provider_ && density_provider_->enabled() && !layout_.response &&
                 binding.precision.arithmetic.is_strict_fp64()
             ? density_provider_.get()
             : nullptr;
}

const CudaXcDensityBinding& CudaXcPlan::density_binding(PrecisionPhase phase) const {
  if (density_execution_provider(phase)) return *provider_density_binding_;
  if (phase == PrecisionPhase::Admitted) return admitted_density_[0];
  if (phase == PrecisionPhase::StrictAudit) return strict_density_[0];
  throw std::invalid_argument("unknown execution precision phase");
}

bool CudaXcPlan::select_local_ao(double cutoff, std::size_t max_host_bytes,
                                 CudaXcAoDiscovery schedule) {
  check_device();
  if (evaluation_started_ || point_batch_arena_ || layout_.local_ao || !std::isfinite(cutoff) ||
      cutoff <= 0)
    throw std::invalid_argument("AO discovery requires an unused dense plan and positive cutoff");
  if (!admitted_density_[0].precision.arithmetic.is_strict_fp64())
    throw std::invalid_argument("local AO discovery requires strict density binding");
  const auto bound = cuda_xc_ao_selection_resources(layout_);
  if (bound.device_bytes > arena_bytes_ || bound.host_peak_bytes > max_host_bytes) return false;
  if (schedule != CudaXcAoDiscovery::HostTiles && schedule != CudaXcAoDiscovery::DeviceChunks)
    throw std::invalid_argument("unknown CUDA XC AO discovery schedule");
  runtime::df_progress::Scope trace("cuda_xc_ao_discovery", "completed_stream");
  const auto started = std::chrono::steady_clock::now();
  const bool device_compaction = schedule == CudaXcAoDiscovery::DeviceChunks;
  CudaXcAoTiles maps;
  maps.derivative_order = layout_.jets == 1 ? 0 : 1;
  // Both schedules share the same worst-case resource admission. Device
  // compaction uses dead point-total/work scratch and retains only offsets;
  // the host control additionally retains one tile's flags and indices.
  maps.offsets.resize(bound.tiles + 1);
  if (!device_compaction) maps.indices.reserve(layout_.nao);
  std::vector<unsigned> flags(device_compaction ? 0 : layout_.nao);
  auto* indices = reinterpret_cast<std::size_t*>(static_cast<char*>(arena_) + layout_.device_bytes);
  // An async copy may still borrow the tile vector if discovery/launcher
  // construction throws. Drain before its backing storage leaves this scope.
  struct UploadDrain {
    cudaStream_t stream;
    bool active{true};
    ~UploadDrain() {
      if (active) (void)cudaStreamSynchronize(stream);
    }
  } upload_drain{stream_};
  CudaXcAoSelectionWork work;
  work.requested = true;
  work.cutoff = cutoff;
  work.reserved_device_bytes = bound.device_bytes;
  work.host_peak_bytes = bound.host_peak_bytes;
  work.min_active = layout_.nao;
  work.device_compaction = device_compaction;
  if (device_compaction) {
    // Each chunk reuses at most 128 offsets in the already charged dead
    // point-total panel. No full-grid AO bitmap or extra device owner exists.
    const auto chunk_tiles = std::min(std::size_t{128}, 3 * layout_.tile_points);
    for (std::size_t first = 0; first < bound.tiles; first += chunk_tiles) {
      const auto count = std::min(chunk_tiles, bound.tiles - first);
      cuda_xc_detail::select_ao_chunk(layout_, stream_, basis_, points_, first, count, cutoff, ao_,
                                      work_, point_totals_, error_, indices, bound.max_entries,
                                      maps.offsets[first], maps.offsets.data() + first + 1);
      ++work.discovery_chunks;
      ++work.discovery_synchronizations;
      work.discovery_d2h_bytes += count * sizeof(std::size_t) + sizeof(int);
    }
  } else {
    for (std::size_t tile = 0; tile < bound.tiles; ++tile) {
      const auto begin = tile * layout_.tile_points;
      const auto count = std::min(layout_.tile_points, layout_.npoint - begin);
      cuda_xc_detail::select_ao(layout_, stream_, basis_, points_ + 3 * begin, count, cutoff, ao_,
                                work_, error_, flags.data());
      // This fence also retires the preceding upload before reusing the host
      // tile vector. Increasing AO enumeration establishes sorted unique IDs.
      maps.indices.clear();
      for (std::size_t ao = 0; ao < layout_.nao; ++ao)
        if (flags[ao]) maps.indices.push_back(ao);
      const auto active = maps.indices.size();
      if (active)
        check(cudaMemcpyAsync(indices + maps.offsets[tile], maps.indices.data(),
                              active * sizeof(std::size_t), cudaMemcpyHostToDevice, stream_));
      maps.offsets[tile + 1] = maps.offsets[tile] + active;
      ++work.discovery_chunks;
      ++work.discovery_synchronizations;
      work.discovery_d2h_bytes += layout_.nao * sizeof(unsigned) + sizeof(int);
      work.discovery_h2d_bytes += active * sizeof(std::size_t);
    }
  }
  for (std::size_t tile = 0; tile < bound.tiles; ++tile) {
    const auto count = std::min(layout_.tile_points, layout_.npoint - tile * layout_.tile_points);
    const auto first = maps.offsets[tile], last = maps.offsets[tile + 1];
    if (first > last || last > bound.max_entries || last - first > layout_.nao)
      throw std::runtime_error("invalid CUDA XC discovered CSR offset");
    const auto active = last - first;
    ++work.tiles;
    work.empty_tiles += active == 0;
    work.min_active = std::min(work.min_active, active);
    work.max_active = std::max(work.max_active, active);
    work.active_sum += active;
    work.point_ao_visits += size_mul(count, active, "AO work count overflow");
    work.point_ao_square_sum += size_mul(size_mul(count, active, "AO work count overflow"), active,
                                         "AO work count overflow");
  }
  work.discovery_ao_jet_values =
      size_mul(size_mul(layout_.npoint, layout_.nao, "AO work count overflow"), layout_.jets,
               "AO work count overflow");
  work.dense_point_ao_square_sum =
      size_mul(size_mul(layout_.npoint, layout_.nao, "AO work count overflow"), layout_.nao,
               "AO work count overflow");
  const auto entries = maps.offsets.back();
  const auto selected = cuda_xc_local_ao_layout_shape(layout_, entries, maps.derivative_order);
  auto launchers = local_density_launchers(selected, maps.offsets);
  // The appended map begins exactly after the unchanged dense scratch. Publish
  // its layout only after the copy has completed; a failed preparation leaves
  // the original dense route valid and no partial map externally observable.
  if (!device_compaction) {
    check(cudaStreamSynchronize(stream_));
    ++work.discovery_synchronizations;
  }
  upload_drain.active = false;
  local_density_launchers_ = std::move(launchers);
  ao_offsets_ = std::move(maps.offsets);
  ao_ids_ = indices;
  // Discovery changes the materialization domain. A previously prepared dense
  // factor cannot serve compact maps; retain generated execution until the
  // owner explicitly prepares against the published indexed layout.
  provider_density_binding_.reset();
  density_provider_.reset();
  layout_ = selected;
  transfers_.setup_h2d_bytes += work.discovery_h2d_bytes;
  transfers_.synchronizations += work.discovery_synchronizations;
  work.selected = true;
  work.discovery_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  ao_selection_work_ = work;
  runtime::df_progress::label("schedule", device_compaction ? "device_chunks" : "host_tiles");
  runtime::df_progress::number("tiles", work.tiles);
  runtime::df_progress::number("chunks", work.discovery_chunks);
  runtime::df_progress::number("synchronizations", work.discovery_synchronizations);
  runtime::df_progress::number("d2h_bytes", work.discovery_d2h_bytes);
  runtime::df_progress::number("h2d_bytes", work.discovery_h2d_bytes);
  runtime::df_progress::number("ao_jet_values", work.discovery_ao_jet_values);
  runtime::df_progress::number("active_sum", work.active_sum);
  return true;
}

CudaXcPlan::~CudaXcPlan() {
  int previous = 0;
  cudaGetDevice(&previous);
  cudaSetDevice(device_);
  cudaStreamSynchronize(stream_);
  if (resident_ao_) generativeqc::runtime::resource_cuda_free(resident_ao_);
  if (point_batch_arena_) generativeqc::runtime::resource_cuda_free(point_batch_arena_);
  if (spatial_grid_) generativeqc::runtime::resource_cuda_free(spatial_grid_);
  cudaSetDevice(previous);
}

void CudaXcPlan::check_device() const {
  int current = -1;
  check(cudaGetDevice(&current));
  if (current != device_) throw std::invalid_argument("CUDA XC current device changed");
}

CudaXcGridView CudaXcPlan::grid_view() const {
  check_device();
  return {points_, weights_, layout_.npoint, stream_};
}

CudaXcGridView CudaXcPlan::canonical_grid_view() const {
  check_device();
  return {canonical_points_, canonical_weights_, layout_.npoint, stream_};
}

const double* CudaXcPlan::packed_basis() const {
  check_device();
  return basis_;
}

void CudaXcPlan::enqueue(const double* density, std::size_t elements, std::uint64_t generation,
                         PrecisionPhase phase, CudaXcOccupiedDensity occupied) {
  if (layout_.response) throw std::invalid_argument("XC response plan requires a direction");
  enqueue_impl(density, nullptr, elements, generation, phase, nullptr, nullptr, true, occupied);
}

void CudaXcPlan::enqueue_density_features(const double* density, std::size_t elements,
                                          std::uint64_t generation, double* total_density,
                                          double* total_gradient, PrecisionPhase phase) {
  if (layout_.response)
    throw std::invalid_argument("XC response plan cannot publish physical features");
  if (total_density == nullptr || total_gradient == nullptr)
    throw std::invalid_argument("CUDA XC density-feature export requires both output buffers");
  enqueue_impl(density, nullptr, elements, generation, phase, total_density, total_gradient);
}

CudaXcView CudaXcPlan::enqueue_replay_density_features(const double* density, std::size_t elements,
                                                       double* total_density,
                                                       double* total_gradient,
                                                       PrecisionPhase phase) {
  if (layout_.response)
    throw std::invalid_argument("XC response plan cannot publish physical replay features");
  if (total_density == nullptr || total_gradient == nullptr)
    throw std::invalid_argument("CUDA XC replay density-feature export requires both outputs");
  enqueue_impl(density, nullptr, elements, 0, phase, total_density, total_gradient, false);
  return {0, layout_.nao, layout_.spins, potential_, totals_, error_, stream_};
}

void CudaXcPlan::enqueue_response(const double* density, const double* direction,
                                  std::size_t elements, std::uint64_t generation) {
  if (!layout_.response) throw std::invalid_argument("XC plan was not prepared for response");
  enqueue_impl(density, direction, elements, generation, PrecisionPhase::StrictAudit);
}

CudaXcView CudaXcPlan::enqueue_replay_body(const double* density, std::size_t elements,
                                           PrecisionPhase phase) {
  if (layout_.response) throw std::invalid_argument("XC response plan requires a direction");
  enqueue_impl(density, nullptr, elements, 0, phase, nullptr, nullptr, false);
  return {0, layout_.nao, layout_.spins, potential_, totals_, error_, stream_};
}

void CudaXcPlan::publish_submitted_generation(std::uint64_t generation) {
  generations_.begin(generation);
  publish_potential_work();
  generations_.commit(generation);
  ++transfers_.evaluations;
}

void CudaXcPlan::publish_potential_work() {
  // This is logical physical-submission accounting, never part of capture.
  // Local maps are immutable after setup and empty tiles do no matrix work.
  cudaStreamCaptureStatus capture{};
  check(cudaStreamIsCapturing(stream_, &capture));
  if (capture != cudaStreamCaptureStatusNone) return;
  auto calls = transfers_.potential_calls, summands = transfers_.potential_summands;
  for (std::size_t begin = 0; begin < layout_.npoint; begin += layout_.tile_points) {
    const auto tile = begin / layout_.tile_points;
    const auto n = layout_.local_ao ? ao_offsets_[tile + 1] - ao_offsets_[tile] : layout_.nao;
    if (!n) continue;
    const auto points = std::min(layout_.tile_points, layout_.npoint - begin);
    calls = runtime::lowering_add(calls, layout_.spins);
    const auto work = runtime::lowering_multiply(
        runtime::lowering_multiply(n, n + 1),
        runtime::lowering_multiply(points, layout_.work_jets * layout_.spins));
    summands = runtime::lowering_add(summands, work);
  }
  transfers_.potential_calls = calls;
  transfers_.potential_summands = summands;
}

void CudaXcPlan::enqueue_nonlocal_potential(std::uint64_t generation,
                                            const double* effective_weights,
                                            const double* total_gradient, const double* vrho,
                                            const double* vsigma, const double* nonlocal_energy,
                                            double* separate_potential) {
  enqueue_nonlocal_potential_impl(generation, true, effective_weights, total_gradient, vrho, vsigma,
                                  nonlocal_energy, separate_potential);
}

void CudaXcPlan::enqueue_replay_nonlocal_potential(const double* effective_weights,
                                                   const double* total_gradient, const double* vrho,
                                                   const double* vsigma,
                                                   const double* nonlocal_energy) {
  enqueue_nonlocal_potential_impl(0, false, effective_weights, total_gradient, vrho, vsigma,
                                  nonlocal_energy);
}

void CudaXcPlan::enqueue_nonlocal_potential_impl(std::uint64_t generation, bool publish_generation,
                                                 const double* effective_weights,
                                                 const double* total_gradient, const double* vrho,
                                                 const double* vsigma,
                                                 const double* nonlocal_energy,
                                                 double* separate_potential) {
  check_device();
  if (layout_.response)
    throw std::invalid_argument("XC response plan cannot accumulate a physical nonlocal potential");
  if (layout_.feature_terms < 4 || layout_.ao_precision != CudaXcAoPrecision::Fp64)
    throw std::invalid_argument("CUDA nonlocal AO assembly requires strict-FP64 GGA ingredients");
  if (publish_generation)
    generations_.require(generation);
  else if (generation != 0)
    throw std::invalid_argument("CUDA replay nonlocal assembly received a logical generation");
  if (!effective_weights || !total_gradient || !vrho || !vsigma || !nonlocal_energy)
    throw std::invalid_argument("CUDA nonlocal AO assembly received a null device input");
  const auto scalar_bytes =
      size_mul(layout_.npoint, sizeof(double), "CUDA nonlocal AO input size overflow");
  const auto gradient_bytes =
      size_mul(size_mul(3, layout_.npoint, "CUDA nonlocal AO input size overflow"), sizeof(double),
               "CUDA nonlocal AO input size overflow");
  for (const auto* pointer : {effective_weights, vrho, vsigma, nonlocal_energy})
    device_pointer(pointer, device_);
  device_pointer(total_gradient, device_);
  const auto overlaps_arena = [&](const void* pointer, std::size_t bytes) {
    return generativeqc::runtime::ranges_overlap(pointer, bytes, arena_, layout_.device_bytes);
  };
  if (overlaps_arena(effective_weights, scalar_bytes) ||
      overlaps_arena(total_gradient, gradient_bytes) || overlaps_arena(vrho, scalar_bytes) ||
      overlaps_arena(vsigma, scalar_bytes) || overlaps_arena(nonlocal_energy, sizeof(double)))
    throw std::invalid_argument("CUDA nonlocal AO inputs alias the semilocal XC workspace");

  if (separate_potential) {
    // Retain the contribution directly, avoiding cancellation from subtracting
    // two large XC matrices. Every live assembly input must remain disjoint.
    device_pointer(separate_potential, device_);
    const auto output_bytes = size_mul(
        size_mul(layout_.spins, size_mul(layout_.nao, layout_.nao, "nonlocal matrix overflow"),
                 "nonlocal spin matrices overflow"),
        sizeof(double), "nonlocal matrix bytes overflow");
    if (overlaps_arena(separate_potential, output_bytes))
      throw std::invalid_argument("separate nonlocal potential aliases XC workspace");
    for (const auto& [pointer, bytes] :
         {std::pair<const void*, std::size_t>{effective_weights, scalar_bytes},
          {points_, gradient_bytes},
          {total_gradient, gradient_bytes},
          {vrho, scalar_bytes},
          {vsigma, scalar_bytes},
          {ao_ids_,
           size_mul(layout_.ao_map_entries, sizeof(std::size_t), "nonlocal AO map bytes overflow")},
          {nonlocal_energy, sizeof(double)}})
      if (generativeqc::runtime::ranges_overlap(separate_potential, output_bytes, pointer, bytes))
        throw std::invalid_argument("separate nonlocal potential aliases pair inputs");
  }

  // Ordinary execution revokes the published semilocal generation while the
  // nonlocal contribution mutates it. Replay execution has no logical
  // generation yet; the SolverRegion publishes only after physical submission.
  if (publish_generation) generations_.revoke(generation);
  try {
#if defined(GENERATIVEQC_TEST_HOOKS)
    const auto injected = fail_next_nonlocal_xc_status;
    fail_next_nonlocal_xc_status = cudaSuccess;
    generativeqc_tensor::cuda_check(injected);
#endif
    cuda_xc_detail::enqueue_nonlocal_potential(
        layout_, stream_, basis_, points_, effective_weights, total_gradient, vrho, vsigma,
        nonlocal_energy, ao_, coefficients_, separate_potential ? separate_potential : potential_,
        totals_, error_, work_, ao_offsets_, ao_ids_);
    if (publish_generation) generations_.commit(generation);
  } catch (const generativeqc_tensor::DeviceAllocationError&) {
    (void)cudaStreamSynchronize(stream_);
    throw std::bad_alloc();
  } catch (const generativeqc_tensor::DeviceRuntimeError& error) {
    (void)cudaStreamSynchronize(stream_);
    throw generativeqc::Error(GENERATIVEQC_STATUS_CUDA_ERROR, error.what());
  } catch (...) {
    (void)cudaStreamSynchronize(stream_);
    throw;
  }
}

void CudaXcPlan::enqueue_impl(const double* density, const double* direction, std::size_t elements,
                              std::uint64_t generation, PrecisionPhase phase, double* total_density,
                              double* total_gradient, bool publish_generation,
                              CudaXcOccupiedDensity occupied) {
  check_device();
  const auto matrix = size_mul(layout_.nao, layout_.nao, "CUDA XC density size overflow");
  const auto count = size_mul(layout_.spins, matrix, "CUDA XC density size overflow");
  if (elements != count) throw std::invalid_argument("CUDA XC density size is invalid");
  density_binding(phase);  // Validate before any submission.
  const bool occupied_layout =
      (layout_.feature_terms == 1 && layout_.jets == 1 && layout_.work_jets == 1) ||
      (layout_.feature_terms == 4 && layout_.jets == 4 && layout_.work_jets == 1) ||
      (layout_.feature_terms == 5 && layout_.jets == 4 && layout_.work_jets == 4);
  if ((occupied.provisional && phase != PrecisionPhase::Admitted) || !publish_generation ||
      layout_.response || !occupied_layout ||
      (!occupied.provisional && layout_.feature_terms != 5) ||
      layout_.ao_precision != CudaXcAoPrecision::Fp64 ||
      !density_binding(phase).precision.arithmetic.is_strict_fp64() ||
      !occupied.matches(density, layout_.nao, layout_.spins, generation))
    occupied = {};
  if (publish_generation && (!generation || generation <= generations_.submitted()))
    throw std::invalid_argument("CUDA XC density generation is stale");
  device_pointer(density, device_);
  const auto input_bytes = size_mul(count, sizeof(double), "CUDA XC density size overflow");
  if (occupied.coefficients) {
    device_pointer(occupied.coefficients, device_);
    if (generativeqc::runtime::ranges_overlap(occupied.coefficients, input_bytes, arena_,
                                              layout_.device_bytes) ||
        generativeqc::runtime::ranges_overlap(occupied.coefficients, input_bytes, density,
                                              input_bytes))
      throw std::invalid_argument("CUDA XC occupied frame aliases density or scratch");
  }
  if (generativeqc::runtime::ranges_overlap(density, input_bytes, arena_, layout_.device_bytes))
    throw std::invalid_argument("CUDA XC density aliases its workspace");
  if ((total_density == nullptr) != (total_gradient == nullptr))
    throw std::invalid_argument("CUDA XC density-feature outputs must be provided together");
  if (total_density) {
    if (layout_.feature_terms < 4)
      throw std::invalid_argument("CUDA XC density-gradient export requires GGA ingredients");
    const auto rho_bytes =
        size_mul(layout_.npoint, sizeof(double), "CUDA XC feature export size overflow");
    const auto gradient_bytes =
        size_mul(size_mul(3, layout_.npoint, "CUDA XC feature export size overflow"),
                 sizeof(double), "CUDA XC feature export size overflow");
    device_pointer(total_density, device_);
    device_pointer(total_gradient, device_);
    if (generativeqc::runtime::ranges_overlap(total_density, rho_bytes, arena_,
                                              layout_.device_bytes) ||
        generativeqc::runtime::ranges_overlap(total_gradient, gradient_bytes, arena_,
                                              layout_.device_bytes) ||
        generativeqc::runtime::ranges_overlap(total_density, rho_bytes, density, input_bytes) ||
        generativeqc::runtime::ranges_overlap(total_gradient, gradient_bytes, density,
                                              input_bytes) ||
        generativeqc::runtime::ranges_overlap(total_density, rho_bytes, total_gradient,
                                              gradient_bytes))
      throw std::invalid_argument("CUDA XC density-feature outputs alias live input/workspace");
  }
  if (layout_.response) {
    device_pointer(direction, device_);
    if (generativeqc::runtime::ranges_overlap(direction, input_bytes, arena_, layout_.device_bytes))
      throw std::invalid_argument("CUDA XC direction aliases its workspace");
  }
  if (publish_generation) generations_.begin(generation);
  // A replay body may touch scratch before publishing its logical generation.
  // Discovery is setup-only even during that unpublished/captured interval.
  evaluation_started_ = true;
  try {
#if defined(GENERATIVEQC_TEST_HOOKS)
    // Exercise the generated executor's real exception types without leaving a
    // failed CUDA context behind; explicit replay must retain the last-good seed.
    const auto injected = fail_next_xc_status;
    fail_next_xc_status = cudaSuccess;
    generativeqc_tensor::cuda_check(injected);
#endif
    const bool mixed_point = mixed_pbe_points_ && phase == PrecisionPhase::Admitted;
    auto execution_layout = layout_;
    execution_layout.fp32_contractions =
        mixed_matrix_contractions_ && phase == PrecisionPhase::Admitted;
    execution_layout.fp32_point_totals = mixed_point && execution_layout.fp32_contractions;
    if (mixed_point && mixed_pbe_ao_)
      execution_layout.ao_precision = CudaXcAoPrecision::Fp32ComputeFp64Storage;
    cuda_xc_detail::enqueue(
        execution_layout,
        mixed_point ? cuda_xc_detail::mixed_pbe_point_launcher() : point_binding_.launch, stream_,
        basis_, points_, weights_, density, ao_, work_, features_, coefficients_, point_totals_,
        potential_, totals_, error_,
        phase == PrecisionPhase::Admitted ? admitted_density_ : strict_density_,
        local_density_launchers_, direction, delta_features_, total_density, total_gradient,
        ao_offsets_, ao_ids_, density_execution_provider(phase), potential_binding_.get(),
        point_batch_plan_,
        mixed_point ? cuda_xc_detail::mixed_pbe_point_batch_launcher() : point_batch_launcher_,
        point_batch_arena_, occupied,
        execution_layout.ao_precision == CudaXcAoPrecision::Fp64 ? resident_ao_ : nullptr);
  } catch (const generativeqc_tensor::DeviceAllocationError&) {
    // The generated executor has a separate exception vocabulary. Translate at
    // this native owner boundary so both single-point and batch APIs preserve it.
    throw std::bad_alloc();
  } catch (const generativeqc_tensor::DeviceRuntimeError& error) {
    throw generativeqc::Error(GENERATIVEQC_STATUS_CUDA_ERROR, error.what());
  }
  if (publish_generation) {
    // Accounting may fail on a CUDA capture query or checked work overflow.
    // Finish it before making this submission's output generation observable.
    publish_potential_work();
    generations_.commit(generation);
    ++transfers_.evaluations;
  }
}

CudaXcView CudaXcPlan::view(std::uint64_t generation) const {
  check_device();
  generations_.require(generation);
  return {generation, layout_.nao, layout_.spins, potential_, totals_, error_, stream_};
}

CudaXcScalars CudaXcPlan::read_scalars(std::uint64_t generation) {
  const auto result = view(generation);
  double values[3]{};
  CudaXcScalars out;
  try {
    check(cudaMemcpyAsync(values, result.totals, sizeof(values), cudaMemcpyDeviceToHost, stream_));
    check(cudaMemcpyAsync(&out.error, result.error, sizeof(out.error), cudaMemcpyDeviceToHost,
                          stream_));
    check(cudaStreamSynchronize(stream_));
  } catch (...) {
    cudaStreamSynchronize(stream_);
    throw;
  }
  out.energy = values[0];
  out.electrons = {values[1], values[2]};
  transfers_.output_d2h_bytes += sizeof(values) + sizeof(out.error);
  ++transfers_.synchronizations;
  return out;
}

std::vector<double> CudaXcPlan::download_potential(std::uint64_t generation) {
  const auto result = view(generation);
  std::vector<double> output(layout_.spins * layout_.nao * layout_.nao);
  try {
    check(cudaMemcpyAsync(output.data(), result.potential, output.size() * sizeof(double),
                          cudaMemcpyDeviceToHost, stream_));
    check(cudaStreamSynchronize(stream_));
  } catch (...) {
    cudaStreamSynchronize(stream_);
    throw;
  }
  transfers_.output_d2h_bytes += output.size() * sizeof(double);
  ++transfers_.synchronizations;
  return output;
}
}  // namespace generativeqc::dft
