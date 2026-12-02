#pragma once
// Bounded stationary runtime. Graph-emitted primitive, AO pullback and
// Becke entries precede this include; compiler-emitted contraction bodies follow it.
// This header owns only resource state, validation, transfers, launches and ABI.
#include <chrono>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <vector>

#include "../tensor/cuda_runtime.cuh"
#include "becke_scaled_policy.hpp"
#include "grid_task_view.cuh"
#include "runtime/bounded_workspace.hpp"
#include "xc_point.hpp"
#if defined(GENERATIVEQC_NATIVE_SHARED_REDUCTION)
#include "dft/native_stationary_shared_kernels.hpp"
#endif
#if defined(GENERATIVEQC_NATIVE_STAGED_POINT)
#include "dft/cuda_xc_point_program.hpp"
#endif

namespace generativeqc_stationary_cuda {
using namespace generativeqc_tensor;
constexpr size_t record_stride = 26, task_stride = 9;
struct OrderedAoTaskInput {
  const int64_t *ao_ranges{}, *component_counts{}, *component_labels{};
  const double* component_coefficients{};
  const int64_t *kinds{}, *attraction_kinds{};
  const double* ionic_charges{};
  size_t component_width{}, component_stride{};
};

struct Owner {
  Context context;
#if defined(GENERATIVEQC_NATIVE_STAGED_POINT)
  // This bounded tile is charged by allocation() and reused on the borrowed
  // geometry stream. The point launcher has process-lifetime AOT ownership.
  StationaryPointValue* staged_points{};
  generativeqc::dft::CudaXcStationaryPointLauncher point_launcher{};
  uint64_t staged_point_launches{}, staged_point_count{};
#endif
  generativeqc::runtime::OwnedCudaBuffer<unsigned char> phased_storage;
  size_t atoms{}, aos{}, primitives{}, points{}, task_capacity{}, spin_blocks{},
      max_page_primitive_work{}, bytes{}, geometry_lanes{}, geometry_threads{},
      geometry_peak_lanes{}, center_geometry_bytes{}, becke_threads_per_point{1},
      becke_shared_bytes{}, becke_pair_rows{}, byte_budget{}, phased_bytes{};
  // Fixed molecular topology is independent of moving centers. Versioned
  // grids may have different shell populations on every atom.
  bool adjusted_partition = false;
  size_t molecular_points{};
  size_t* atom_offsets{};
  double* atomic_radii{};
  bool failed = true, topology_ready = false;
  bool profile = false, geometry_pending = false;
  bool becke_primitive_requested = false, becke_primitive = false,
       becke_primitive_configured = false;
  unsigned becke_primitive_mode{};
  bool becke_binary_scaled_requested = false, becke_binary_scaled_automatic = true;
  // Forward-mode partition derivative without the phased pair panel.
  bool becke_analytic = true, becke_analytic_automatic = true;
  size_t becke_analytic_adjustment_bytes{};
  double geometry_tolerance{};
  unsigned long long* becke_zero_seed_points{};
  bool becke_zero_seed_requested = true, becke_zero_seed_configured = false;
  bool becke_normalize_supported = false, becke_normalize_cooperative = false,
       becke_normalize_configured = false;
  cudaStream_t geometry_stream{};
  cudaEvent_t stage0{}, stage1{}, stage2{}, stage3{};
  cudaEvent_t becke_events[8]{};
  double becke_phase_ms[7]{};
  double synchronization_wait_ms{}, setup_transfer_ms{}, setup_validation_ms{};
  double primitive_h2d_ms{}, primitive_kernel_ms{}, primitive_reduction_ms{};
  double geometry_h2d_ms{}, geometry_kernel_ms{}, geometry_reduction_ms{}, final_d2h_wall_ms{};
  double *primitive_table{}, *ao_norms{}, *task_charges{}, *task_values{}, *centers{}, *weights{},
      *raw{}, *partial{}, *scratch{}, *sources{}, *density{}, *weighted_density{};
  generativeqc_grid_adjoint::CenterPair* center_pairs{};
  int64_t *ao_ranges{}, *tasks{}, *ao_atoms{}, *point_atoms{};
  uint64_t uploads{}, downloads{}, launches{}, primitive_count{}, point_count{}, pair_visits{},
      task_count{}, task_batches{};
  uint64_t h2d_calls{}, d2h_calls{}, synchronizations{}, geometry_batches{};
  uint64_t center_distance_evaluations{}, center_geometry_preparations{},
      becke_pair_state_evaluations{}, phased_batches{};
  uint64_t becke_primitive_batches{}, becke_primitive_reverse_pair_visits{};
  uint64_t phased_points{}, becke_profile_batches{};
  // Subset of phased batches/points executed by the analytic forward lanes.
  uint64_t analytic_batches{}, analytic_points{};
  uint64_t becke_binary_scaled_batches{}, becke_binary_scaled_points{};
  uint64_t restricted_point_batches{}, restricted_point_count{}, general_point_batches{},
      general_point_count{};
  uint64_t fp32_geometry_batches{}, fp32_geometry_points{};
  bool retains_becke_pair_state(bool fp32_geometry = false) const {
    // FP32 point transport uses the bounded kernels even when FP64 phase
    // storage is reserved. Count the executed schedule, not reserved panels.
    return (bool(phased_storage) && !fp32_geometry) ||
           (becke_threads_per_point > 1 && atoms <= stationary_becke_retained_max_atoms);
  }
  bool analytic_becke_active(bool fp32_geometry = false) const {
    return bool(phased_storage) && !fp32_geometry && becke_analytic && !becke_primitive;
  }
  // Switch states evaluated per tile by the executed schedule: the retained
  // phase panel evaluates each unordered pair once, the bounded kernels each
  // ordered pair once, and the analytic product and motion lanes each ordered
  // pair once per lane (the motion owner lane is replaced by one owner pair).
  uint64_t becke_pair_states(size_t points, bool fp32_geometry = false) const {
    const uint64_t ordered = uint64_t(points) * atoms * (atoms - 1);
    if (analytic_becke_active(fp32_geometry)) return 2 * ordered;
    return ordered / (retains_becke_pair_state(fp32_geometry) ? 2 : 1);
  }
  bool binary_scaled_becke_active() const {
    static_assert(generativeqc_grid_scaled::maximum_scaled_atoms ==
                  generativeqc::dft::binary_scaled_becke_atom_limit);
    // Binary scaling lowers the pair route's products; analytic lanes keep
    // their own scaled products and never read it.
    return !adjusted_partition && !analytic_becke_active() && becke_binary_scaled_requested &&
           (!becke_binary_scaled_automatic ||
            generativeqc::dft::binary_scaled_becke_automatic(atoms)) &&
           generativeqc::dft::binary_scaled_becke_eligible(
               atoms, bool(phased_storage), center_pairs != nullptr, becke_primitive);
  }
  // Primitive metrics are cumulative across one reset/force execution. Admission
  // is page-local so arbitrarily many bounded pages may contribute to one force.
  void check_page_primitive_work(size_t work) const {
    if (work > max_page_primitive_work)
      throw std::invalid_argument("stationary primitive page work budget exceeded");
  }
  void count_primitive_work(size_t work) {
    if (work > std::numeric_limits<uint64_t>::max() - primitive_count)
      throw std::invalid_argument("stationary primitive work counter overflow");
    primitive_count += work;
  }
};
size_t phased_allocation(size_t atoms, size_t points) {
  static_assert(sizeof(size_t) == 8 && sizeof(double) == 8 && sizeof(uint2) == 8);
  using generativeqc::runtime::size_add;
  using generativeqc::runtime::size_mul;
  const size_t pairs = size_mul(atoms, atoms - 1) / 2;
  const size_t fields = size_add(size_mul(12, atoms), 2);
  return size_mul(8, size_add(size_mul(size_add(size_mul(4, pairs), fields), points), pairs));
}
PhasedBeckeInput phased_input(Owner& owner, size_t points) {
  const size_t pairs = owner.atoms * (owner.atoms - 1) / 2;
  auto* pair_storage = reinterpret_cast<double*>(owner.phased_storage.get());
  double* fields = pair_storage + 4 * pairs * owner.points;
  auto* zeros = reinterpret_cast<size_t*>(fields + 11 * owner.atoms * owner.points);
  double* maximum = reinterpret_cast<double*>(zeros + owner.atoms * owner.points);
  PhasedBeckeInput input{};
  input.work = {owner.atoms, points, pair_storage, fields, zeros, maximum};
  input.binary_scaled_products = owner.binary_scaled_becke_active();
  input.seeds = maximum + owner.points;
  input.indices = reinterpret_cast<uint2*>(input.seeds + owner.points);
  // Only the authenticated first-derivative route may elide zero cotangents.
  // A positive separation floor keeps prepared reciprocal partials finite;
  // smaller tolerances retain the ordinary error/overflow behavior unchanged.
  input.zero_seed_elision = owner.becke_primitive && owner.becke_primitive_mode == 2 &&
                            owner.becke_zero_seed_requested && owner.geometry_tolerance >= 1e-12;
  input.zero_seed_points = owner.becke_zero_seed_points;
  return input;
}
// The general geometry kernel uses planned O(lanes*atoms) scratch. The
// cooperative/retained-pair specializations have their own shape checks and
// may fall back to it. Point extents follow the signed grid-contraction ABI;
// geometry lanes, not point count, determine the geometry launch and scratch.
size_t allocation(size_t na, size_t n, size_t nprimitive, size_t np, size_t ntask, size_t ns,
                  size_t geometry_lanes, bool cache_center_geometry = false) {
  using generativeqc::runtime::size_add;
  using generativeqc::runtime::size_mul;
  if (!na || !n || !nprimitive || !np || np > std::numeric_limits<int>::max() || !ntask ||
      ntask > 4096 || (ns != 1 && ns != 2) || ns != stationary_spin_blocks || !geometry_lanes ||
      geometry_lanes > np || geometry_lanes > stationary_geometry_max_lanes ||
      size_mul(size_mul(18, geometry_lanes), size_mul(na, sizeof(double))) >
          stationary_geometry_max_scratch_bytes)
    throw std::invalid_argument("stationary CUDA shape exceeds its geometry workspace");
  const auto centers = size_mul(
      size_add(size_add(5, size_mul(18, geometry_lanes)), size_mul(3, stationary_source_count)),
      na);
  const auto matrices = size_mul(size_mul(2, ns), size_mul(n, n));
  auto elements = size_add(size_mul(2, nprimitive), size_mul(4, n));
  elements = size_add(elements, size_mul(22, ntask));
  elements = size_add(elements, size_add(centers, size_add(1, size_mul(3, np))));
  elements = size_add(elements, matrices);
  const auto cached = cache_center_geometry ? size_mul(48, size_mul(na, na - 1) / 2) : 0;
  auto bytes = size_add(size_add(size_mul(sizeof(double), elements), cached), 256);
#if defined(GENERATIVEQC_NATIVE_STAGED_POINT)
  // The staged producer uses the same overflow-checked workspace admission.
  bytes = size_add(bytes, size_mul(np, sizeof(StationaryPointValue)));
#endif
  return bytes;
}
/** Preserve allocation (2/3), device runtime (4), and numerical source (5)
 * failures. Invalid contracts remain 1. Existing nonzero-rejection callers
 * retain their behavior; candidates must never retry driver/identity failures
 * as though changing arithmetic could repair them. */
template <class F>
int guarded(Owner* owner, char* error, size_t size, F f) noexcept {
  try {
    f();
    return 0;
  } catch (const DeviceAllocationError& e) {
    if (owner) owner->failed = true;
    error_text(error, size, e.what());
    return 2;
  } catch (const std::bad_alloc& e) {
    if (owner) owner->failed = true;
    error_text(error, size, e.what());
    return 3;
  } catch (const DeviceRuntimeError& failure) {
    if (owner) owner->failed = true;
    error_text(error, size, failure.what());
    return 4;
  } catch (const std::range_error& failure) {
    if (owner) owner->failed = true;
    error_text(error, size, failure.what());
    return 5;
  } catch (const std::exception& e) {
    if (owner) owner->failed = true;
    error_text(error, size, e.what());
    return 1;
  } catch (...) {
    if (owner) owner->failed = true;
    error_text(error, size, "unknown stationary CUDA failure");
    return 1;
  }
}
// A local collocation panel retains the global density and atom domains.
// Null IDs denote identity only for a full panel; an empty explicit selection
// needs no map dereference. GridPlan validates/uploads nonempty map contents.
bool valid_geometry_ao_map(const generativeqc::dft::GridTaskView& view, size_t aos) {
  return view.nao == aos && view.nactive <= aos &&
         (view.nactive == 0 || view.ao_ids != nullptr || view.nactive == aos);
}
void check(Owner& p) {
  if (p.failed) throw std::runtime_error("failed stationary owner; reset before reuse");
  if (!p.topology_ready) throw std::runtime_error("stationary topology is not prepared");
  p.context.check_device();
}
void profile_record(Owner& p, cudaEvent_t event, cudaStream_t stream) {
  if (p.profile) cuda_check(cudaEventRecord(event, stream));
}
void profile_elapsed(Owner& p, double& total, cudaEvent_t begin, cudaEvent_t end) {
  if (!p.profile) return;
  float elapsed = 0;
  cuda_check(cudaEventElapsedTime(&elapsed, begin, end));
  total += elapsed;
}
void finished(Owner& p, cudaStream_t stream) {
  int failure = 0;
  cuda_check(cudaGetLastError());
  cuda_check(
      cudaMemcpyAsync(&failure, p.context.error, sizeof(int), cudaMemcpyDeviceToHost, stream));
  ++p.d2h_calls;
  auto sync_begin = std::chrono::steady_clock::time_point{};
  if (p.profile) sync_begin = std::chrono::steady_clock::now();
  cuda_check(cudaStreamSynchronize(stream));
  if (p.profile) {
    p.synchronization_wait_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sync_begin)
            .count();
  }
  ++p.synchronizations;
  p.downloads += sizeof(int);
  if (failure) throw std::range_error("nonfinite or invalid stationary CUDA source");
}
void drain_geometry(Owner& p) {
  if (!p.geometry_pending) return;
  auto stream = p.geometry_stream;
  p.geometry_pending = false;
  p.geometry_stream = nullptr;
  finished(p, stream);
}
/** Reset discards numerical status, but never outstanding storage users or
 * asynchronous driver failures. Re-reading discarded sticky status here would
 * prevent a complete FP64 retry after an early mixed-source failure. */
void discard_geometry(Owner& p) {
  if (!p.geometry_pending) return;
  auto stream = p.geometry_stream;
  p.geometry_pending = false;
  p.geometry_stream = nullptr;
  cuda_check(cudaStreamSynchronize(stream));
  ++p.synchronizations;
}
template <class T>
void upload(Owner& p, T* out, const T* in, size_t n, cudaStream_t stream) {
  if (n && !in) throw std::invalid_argument("null stationary source");
  cuda_check(cudaMemcpyAsync(out, in, n * sizeof(T), cudaMemcpyHostToDevice, stream));
  ++p.h2d_calls;
  p.uploads += n * sizeof(T);
}
__global__ void task_kernel(const int64_t* tasks, const double* charges, size_t count,
                            const double* primitives, size_t nprimitive, const int64_t* ao_ranges,
                            const double* ao_norms, const int64_t* ao_atoms, const double* centers,
                            const double* density, const double* weighted_density, size_t nao,
                            size_t na, double* output, int* error);
__global__ void task_reduce(const double* input, const int64_t* tasks, size_t count,
                            const int64_t* ao_atoms, size_t na, double* output, int* error);
__global__ void nuclear_kernel(unsigned kind, int64_t a, int64_t b, double za, double zb,
                               const double* centers, size_t na, double* output, int* error);
__global__ void nuclear_all_kernel(unsigned kind, const double* charges, const double* centers,
                                   size_t na, double* output, int* error);
__global__ void validate_centers(const double* centers, size_t na, double tolerance,
                                 generativeqc_grid_adjoint::CenterPair* center_pairs, int* error);
template <class Arithmetic>
__global__ void geometry_kernel(generativeqc::dft::GridTaskView view, const double* work,
                                const int64_t* ao_atoms, const int64_t* owners, size_t owner_offset,
                                size_t points_per_atom, const double* centers, size_t na,
                                const double* weights, const double* raw, const double* external,
                                size_t external_stride, size_t external_offset,
                                size_t geometry_lanes, double* partial, double* scratch,
                                const generativeqc_grid_adjoint::CenterPair* center_pairs,
                                int* error, bool bound_point, const double* atomic_radii);
template <bool restricted_point>
__global__ void geometry_point_kernel(generativeqc::dft::GridTaskView view, const int64_t* owners,
                                      size_t owner_offset, size_t points_per_atom, size_t na,
                                      const double* weights, const double* raw,
                                      const double* external, size_t external_stride,
                                      size_t external_offset, double* scratch, double* phase_seeds,
                                      int* error);
template <bool precomputed_point, class Arithmetic>
__global__ void geometry_cooperative_kernel(
    generativeqc::dft::GridTaskView view, const double* work, const int64_t* ao_atoms,
    const int64_t* owners, size_t owner_offset, size_t points_per_atom, const double* centers,
    size_t na, const double* weights, const double* raw, const double* external,
    size_t external_stride, size_t external_offset, size_t geometry_lanes, double* partial,
    double* scratch, const generativeqc_grid_adjoint::CenterPair* center_pairs, int* error,
    double* phase_seeds, bool bound_point, const double* atomic_radii, size_t phase_ao_capacity,
    size_t pair_rows);
__global__ void geometry_reduce(const double* partial, size_t na, size_t geometry_lanes,
                                double* output, int* error);
#if !defined(GENERATIVEQC_NATIVE_SHARED_REDUCTION)
__global__ void source_reduce(const double* input, size_t na, double* output, int* error);
#endif
// Host dispatch keeps experimental arithmetic out of incumbent device kernels.
template <bool BinaryScaled>
void launch_phased_becke_normalize(PhasedBeckeInput input, bool cooperative, cudaStream_t stream) {
  if constexpr (stationary_becke_cooperative_normalize) {
    if (cooperative) {
      phased_becke_normalize_cooperative<BinaryScaled>
          <<<blocks(input.work.points, stationary_becke_normalize_point_lanes),
             dim3(stationary_becke_normalize_point_lanes,
                  128 / stationary_becke_normalize_point_lanes),
             0, stream>>>(input);
      return;
    }
  }
  phased_becke_normalize<BinaryScaled><<<blocks(input.work.points, 128), 128, 0, stream>>>(input);
}
bool stationary_grid_span(const Owner& owner, size_t begin, size_t count, size_t points_per_atom) {
  if (points_per_atom > SIZE_MAX / owner.atoms) return false;
  const size_t total = points_per_atom ? points_per_atom * owner.atoms : owner.molecular_points;
  return total && begin <= total && count <= total - begin;
}
__global__ void stationary_grid_owners(const size_t* offsets, size_t atoms, size_t begin,
                                       size_t count, int64_t* owners) {
  for (size_t p = blockIdx.x * blockDim.x + threadIdx.x; p < count;
       p += size_t(blockDim.x) * gridDim.x) {
    size_t low = 0, high = atoms;
    while (low + 1 < high) {
      const size_t middle = (low + high) / 2;
      if (offsets[middle] <= begin + p)
        low = middle;
      else
        high = middle;
    }
    owners[p] = low;
  }
}
// An AO-only phase needs one shared XC value and one gradient per thread,
// independent of the atom count and of the inline Becke block's shared arena.
constexpr size_t phase_worker_threads = 128;
constexpr size_t phase_worker_shared_bytes =
    ((sizeof(StationaryPointValue) + sizeof(double) - 1) / sizeof(double) +
     3 * phase_worker_threads) *
    sizeof(double);

void launch_geometry(Owner& owner, cudaStream_t stream, generativeqc::dft::GridTaskView view,
                     const double* work, const int64_t* ao_atoms, const int64_t* owners,
                     size_t owner_offset, size_t points_per_atom, const double* centers, size_t na,
                     const double* weights, const double* raw, const double* external,
                     size_t external_stride, size_t external_offset, size_t geometry_lanes,
                     double* partial, double* scratch,
                     const generativeqc_grid_adjoint::CenterPair* center_pairs, int* error,
                     bool restricted_point = false, bool fp32_geometry = false) {
#if defined(GENERATIVEQC_NATIVE_STAGED_POINT)
  if (fp32_geometry || (!external && (!owner.point_launcher || !owner.staged_points)))
    throw std::invalid_argument("staged stationary geometry has no matching point producer");
  if (!external) {
    cuda_check(cudaPeekAtLastError());
    owner.point_launcher(stream, view.features, view.npoint, owner.spin_blocks, owner.staged_points,
                         error, view.error);
    cuda_check(cudaPeekAtLastError());
    external = reinterpret_cast<const double*>(owner.staged_points);
    ++owner.launches;
    ++owner.staged_point_launches;
    owner.staged_point_count += view.npoint;
  }
#endif
  if (!owners && !points_per_atom && owner.molecular_points) {
    stationary_grid_owners<<<blocks(view.npoint, 128), 128, 0, stream>>>(
        owner.atom_offsets, na, owner_offset, view.npoint, owner.point_atoms);
    cuda_check(cudaPeekAtLastError());
    owners = owner.point_atoms;
    ++owner.launches;
  }
  const double* radii = owner.adjusted_partition ? owner.atomic_radii : nullptr;
  const bool phased_active = bool(owner.phased_storage);
  if (fp32_geometry) {
    if (external || !stationary_fp32_point_capable)
      throw std::invalid_argument("unsupported FP32 stationary geometry point contract");
    if (owner.becke_threads_per_point > 1)
      geometry_cooperative_kernel<false, float>
          <<<geometry_lanes, owner.becke_threads_per_point,
             owner.becke_shared_bytes - stationary_becke_control_bytes, stream>>>(
              view, work, ao_atoms, owners, owner_offset, points_per_atom, centers, na, weights,
              raw, external, external_stride, external_offset, geometry_lanes, partial, scratch,
              center_pairs, error, nullptr, false, radii, 0, owner.becke_pair_rows);
    else
      geometry_kernel<float>
          <<<blocks(geometry_lanes, owner.geometry_threads), owner.geometry_threads, 0, stream>>>(
              view, work, ao_atoms, owners, owner_offset, points_per_atom, centers, na, weights,
              raw, external, external_stride, external_offset, geometry_lanes, partial, scratch,
              center_pairs, error, false, radii);
    cuda_check(cudaPeekAtLastError());
    return;
  }
  const bool phase_ao_only = phased_active && owner.becke_threads_per_point == 1;
  const auto ao_threads = phase_ao_only ? phase_worker_threads : owner.becke_threads_per_point;
  const auto ao_shared = phase_ao_only ? phase_worker_shared_bytes
                         : owner.becke_threads_per_point > 1
                             ? owner.becke_shared_bytes - stationary_becke_control_bytes
                             : 0;
  const auto phase_ao_capacity = phase_ao_only ? phase_worker_threads : 0;
  PhasedBeckeInput phased{};
  if (phased_active) {
    if (geometry_lanes != view.npoint || !center_pairs)
      throw std::invalid_argument("phased Becke lane/cache contract changed");
    phased = phased_input(owner, view.npoint);
    phased.normalized_adjoints = owner.becke_primitive && owner.becke_primitive_mode == 2;
    phased.points = view.points;
    phased.centers = centers;
    phased.owners = owners;
    phased.owner_offset = owner_offset;
    phased.points_per_atom = points_per_atom;
    phased.center_pairs = center_pairs;
    phased.atomic_radii = radii;
    phased.partial = partial;
    phased.error = error;
  }
  // Only phased, one-point-per-lane geometry may lend its unused inline scratch
  // to the bulk point producer. Keep small atom counts and all bounded/nonphased
  // routes on the original evaluator; no new resident-storage requirement.
  static_assert(alignof(StationaryPointValue) <= alignof(double));
  const bool precomputed_point =
#if defined(GENERATIVEQC_NATIVE_STAGED_POINT)
      false;
#else
      phased_active &&
      na >= (sizeof(StationaryPointValue) + 3 * sizeof(double) - 1) / (3 * sizeof(double));
#endif
  if (precomputed_point) {
    // Preserve incoming launch status and stop before any consumer can observe
    // scratch from a failed producer. Peeking neither clears nor synchronizes.
    cuda_check(cudaPeekAtLastError());
    const bool bound_point = !external && stationary_restricted_point_selected(restricted_point);
    if constexpr (stationary_restricted_point_capable) {
      if (bound_point)
        geometry_point_kernel<true><<<blocks(view.npoint, 128), 128, 0, stream>>>(
            view, owners, owner_offset, points_per_atom, na, weights, raw, external,
            external_stride, external_offset, scratch, phased.seeds, error);
      else
        geometry_point_kernel<false><<<blocks(view.npoint, 128), 128, 0, stream>>>(
            view, owners, owner_offset, points_per_atom, na, weights, raw, external,
            external_stride, external_offset, scratch, phased.seeds, error);
    } else
      geometry_point_kernel<false><<<blocks(view.npoint, 128), 128, 0, stream>>>(
          view, owners, owner_offset, points_per_atom, na, weights, raw, external, external_stride,
          external_offset, scratch, phased.seeds, error);
    cuda_check(cudaPeekAtLastError());
    if (bound_point) {
      ++owner.restricted_point_batches;
      owner.restricted_point_count += view.npoint;
    }
    ++owner.launches;
    geometry_cooperative_kernel<true, double><<<geometry_lanes, ao_threads, ao_shared, stream>>>(
        view, work, ao_atoms, owners, owner_offset, points_per_atom, centers, na, weights, raw,
        external, external_stride, external_offset, geometry_lanes, partial, scratch, center_pairs,
        error, phased.seeds, false, radii, phase_ao_capacity, owner.becke_pair_rows);
    cuda_check(cudaPeekAtLastError());
  } else if (phase_ao_only || owner.becke_threads_per_point > 1)
    // The template flag denotes a fully prepared phased-Becke seed, not merely
    // an external XC value. Staged points still need geometry_point_setup to
    // form that seed and either publish it or contract inline partition motion.
    // Selecting <true> here silently drops Becke response on nonphased tiles.
    geometry_cooperative_kernel<false, double><<<geometry_lanes, ao_threads, ao_shared, stream>>>(
        view, work, ao_atoms, owners, owner_offset, points_per_atom, centers, na, weights, raw,
        external, external_stride, external_offset, geometry_lanes, partial, scratch, center_pairs,
        error, phased.seeds, !external && stationary_restricted_point_selected(restricted_point),
        radii, phase_ao_capacity, owner.becke_pair_rows);
  else
    geometry_kernel<double>
        <<<blocks(geometry_lanes, owner.geometry_threads), owner.geometry_threads, 0, stream>>>(
            view, work, ao_atoms, owners, owner_offset, points_per_atom, centers, na, weights, raw,
            external, external_stride, external_offset, geometry_lanes, partial, scratch,
            center_pairs, error,
            !external && stationary_restricted_point_selected(restricted_point), radii);
  if (!external && stationary_restricted_point_selected(restricted_point)) {
    if (!precomputed_point) {
      ++owner.restricted_point_batches;
      owner.restricted_point_count += view.npoint;
    }
  } else {
    ++owner.general_point_batches;
    owner.general_point_count += view.npoint;
  }
  if (phased_active && owner.becke_analytic && !owner.becke_primitive) {
    // Same distance phase and output layout; products, normalization and the
    // partition derivative are forward-mode lanes with no pair panel.
    const dim3 atom_blocks(blocks(view.npoint, 128), na);
    // Normalization and owner folds use one warp per point.
    const unsigned point_blocks = blocks(32 * view.npoint, 128);
    phased.binary_scaled_products = false;
    const size_t adjustment_bytes = radii ? owner.becke_analytic_adjustment_bytes : 0;
    // The table is independent of the fixed cooperative normalizer shape.
    const bool fallback = radii && !adjustment_bytes;
    profile_record(owner, owner.becke_events[0], stream);
    phased_becke_atom<0><<<atom_blocks, 128, 0, stream>>>(phased);
    profile_record(owner, owner.becke_events[1], stream);
    if (fallback)
      analytic_becke_products<true><<<atom_blocks, 128, 0, stream>>>(phased);
    else
      analytic_becke_products<false><<<atom_blocks, 128, adjustment_bytes, stream>>>(phased);
    profile_record(owner, owner.becke_events[2], stream);
    profile_record(owner, owner.becke_events[3], stream);
    analytic_becke_normalize<<<point_blocks, 128, 0, stream>>>(phased);
    profile_record(owner, owner.becke_events[4], stream);
    profile_record(owner, owner.becke_events[5], stream);
    if (fallback)
      analytic_becke_motion<true><<<atom_blocks, 128, 0, stream>>>(phased);
    else
      analytic_becke_motion<false><<<atom_blocks, 128, adjustment_bytes, stream>>>(phased);
    profile_record(owner, owner.becke_events[6], stream);
    analytic_becke_owner<<<point_blocks, 128, 0, stream>>>(phased);
    profile_record(owner, owner.becke_events[7], stream);
    owner.launches += 5;
    ++owner.phased_batches;
    owner.phased_points += view.npoint;
    ++owner.analytic_batches;
    owner.analytic_points += view.npoint;
    if (owner.profile) {
      cuda_check(cudaEventSynchronize(owner.becke_events[7]));
      ++owner.synchronizations;
      ++owner.becke_profile_batches;
      for (size_t phase = 0; phase < 7; ++phase)
        profile_elapsed(owner, owner.becke_phase_ms[phase], owner.becke_events[phase],
                        owner.becke_events[phase + 1]);
    }
  } else if (phased_active) {
    const dim3 atom_blocks(blocks(view.npoint, 128), na);
    const dim3 pair_blocks(blocks(view.npoint, 128), na * (na - 1) / 2);
    // These events follow the AO/XC seed producer on its borrowed stream.
    // Disabled profiling records nothing and adds no device synchronization.
    profile_record(owner, owner.becke_events[0], stream);
    phased_becke_atom<0><<<atom_blocks, 128, 0, stream>>>(phased);
    profile_record(owner, owner.becke_events[1], stream);
    if (phased.binary_scaled_products)
      phased_becke_pair<false, false, false, true><<<pair_blocks, 128, 0, stream>>>(phased);
    else
      phased_becke_pair<false><<<pair_blocks, 128, 0, stream>>>(phased);
    profile_record(owner, owner.becke_events[2], stream);
    if (phased.binary_scaled_products)
      phased_becke_atom<1, false, true><<<atom_blocks, 128, 0, stream>>>(phased);
    else
      phased_becke_atom<1><<<atom_blocks, 128, 0, stream>>>(phased);
    profile_record(owner, owner.becke_events[3], stream);
    if (phased.binary_scaled_products)
      launch_phased_becke_normalize<true>(phased, owner.becke_normalize_cooperative, stream);
    else
      launch_phased_becke_normalize<false>(phased, owner.becke_normalize_cooperative, stream);
    profile_record(owner, owner.becke_events[4], stream);
    if (owner.becke_primitive) {
      if (owner.becke_primitive_mode == 2)
        phased_becke_pair<true, false, true><<<pair_blocks, 128, 0, stream>>>(phased);
      else
        phased_becke_pair<true, true><<<pair_blocks, 128, 0, stream>>>(phased);
      profile_record(owner, owner.becke_events[5], stream);
      if (owner.becke_primitive_mode == 2)
        phased_becke_atom<2><<<atom_blocks, 128, 0, stream>>>(phased);
      else
        phased_becke_atom<2, true><<<atom_blocks, 128, 0, stream>>>(phased);
      ++owner.becke_primitive_batches;
      owner.becke_primitive_reverse_pair_visits += view.npoint * na * (na - 1) / 2;
    } else {
      if (phased.binary_scaled_products)
        phased_becke_pair<true, false, false, true><<<pair_blocks, 128, 0, stream>>>(phased);
      else
        phased_becke_pair<true><<<pair_blocks, 128, 0, stream>>>(phased);
      profile_record(owner, owner.becke_events[5], stream);
      phased_becke_atom<2><<<atom_blocks, 128, 0, stream>>>(phased);
    }
    profile_record(owner, owner.becke_events[6], stream);
    phased_becke_atom<3><<<atom_blocks, 128, 0, stream>>>(phased);
    profile_record(owner, owner.becke_events[7], stream);
    owner.launches += 7;
    ++owner.phased_batches;
    owner.phased_points += view.npoint;
    if (phased.binary_scaled_products) {
      ++owner.becke_binary_scaled_batches;
      owner.becke_binary_scaled_points += view.npoint;
    }
    if (owner.profile) {
      // Event reuse across deferred tiles is safe only after the last event.
      // This intentional per-tile fence is intrusive qualification, never a
      // clean endpoint sample; report its event/fence counts separately.
      cuda_check(cudaEventSynchronize(owner.becke_events[7]));
      ++owner.synchronizations;
      ++owner.becke_profile_batches;
      for (size_t phase = 0; phase < 7; ++phase)
        profile_elapsed(owner, owner.becke_phase_ms[phase], owner.becke_events[phase],
                        owner.becke_events[phase + 1]);
    }
  }
}
}  // namespace generativeqc_stationary_cuda

extern "C" {
int stationary_create(int device, int major, int minor, size_t na, size_t n, size_t nprimitive,
                      size_t np, size_t ntask, size_t ns, size_t max_primitive_work, size_t budget,
                      size_t geometry_lanes, size_t geometry_threads, void** output, char* error,
                      size_t size) {
  using namespace generativeqc_stationary_cuda;
  if (output) *output = nullptr;
  return guarded(nullptr, error, size, [&] {
    if (!output || !max_primitive_work)
      throw std::invalid_argument("invalid stationary owner output/work budget");
    const bool binary_scaled_requested = generativeqc::dft::binary_scaled_becke_requested(
        std::getenv("GENERATIVEQC_STATIONARY_BECKE_SCALED_PRODUCTS"));
    size_t bytes = allocation(na, n, nprimitive, np, ntask, ns, geometry_lanes);
    if (bytes > budget) throw std::invalid_argument("stationary CUDA byte budget exceeded");
    // Reuse spare capacity only; point concurrency remains compiler-planned.
    const size_t pair_bytes = 48 * (na * (na - 1) / 2);
    size_t center_bytes = pair_bytes <= budget - bytes ? pair_bytes : 0;
    bytes += center_bytes;
    int device_count = 0;
    cuda_check(cudaGetDeviceCount(&device_count));
    if (device < 0 || device >= device_count)
      throw std::invalid_argument("invalid stationary CUDA device ordinal");
    cudaDeviceProp property{};
    cuda_check(cudaGetDeviceProperties(&property, device));
    if (!geometry_threads || geometry_threads > stationary_geometry_max_threads ||
        geometry_threads > geometry_lanes ||
        geometry_threads > size_t(property.maxThreadsPerBlock) ||
        geometry_threads > size_t(property.maxThreadsDim[0]) ||
        (geometry_lanes + geometry_threads - 1) / geometry_threads >
            size_t(property.maxGridSize[0]))
      throw std::invalid_argument("invalid stationary geometry launch plan");
    auto p = std::make_unique<Owner>();
    try {
      p->context.prepare(device, major, minor, bytes, bytes - 256, 0, 0, 0, false);
    } catch (const DeviceAllocationError&) {
      if (!center_bytes) throw;
      // Release every partially constructed CUDA resource before retrying the
      // already-admitted direct arena once. Other device errors still fail.
      p.reset();
      (void)cudaGetLastError();
      bytes -= center_bytes;
      center_bytes = 0;
      p = std::make_unique<Owner>();
      p->context.prepare(device, major, minor, bytes, bytes - 256, 0, 0, 0, false);
    }
    p->atoms = na;
    p->becke_binary_scaled_requested = binary_scaled_requested;
    p->becke_binary_scaled_automatic =
        std::getenv("GENERATIVEQC_STATIONARY_BECKE_SCALED_PRODUCTS") == nullptr;
    const char* route = std::getenv("GENERATIVEQC_STATIONARY_BECKE_ROUTE");
    if (route && std::strcmp(route, "phased") != 0 && std::strcmp(route, "analytic") != 0)
      throw std::invalid_argument(
          "GENERATIVEQC_STATIONARY_BECKE_ROUTE requires phased or analytic");
    p->becke_analytic = !route || std::strcmp(route, "analytic") == 0;
    p->becke_analytic_automatic = route == nullptr;
    p->aos = n;
    p->primitives = nprimitive;
    p->points = np;
    p->task_capacity = ntask;
    p->spin_blocks = ns;
    p->max_page_primitive_work = max_primitive_work;
    p->bytes = bytes;
    p->byte_budget = budget;
    p->geometry_lanes = geometry_lanes;
    p->geometry_threads = geometry_threads;
    p->center_geometry_bytes = center_bytes;
    auto* next = reinterpret_cast<double*>(p->context.arena);
    auto take = [&](size_t count) {
      auto* ptr = next;
      next += count;
      return ptr;
    };
    p->primitive_table = take(2 * nprimitive);
    p->ao_norms = take(n);
    p->task_charges = take(ntask);
    p->task_values = take(12 * ntask);
    p->centers = take(3 * na);
    p->atomic_radii = take(na);
    p->atom_offsets = reinterpret_cast<size_t*>(take(na + 1));
    if (center_bytes)
      p->center_pairs = reinterpret_cast<generativeqc_grid_adjoint::CenterPair*>(
          take(center_bytes / sizeof(double)));
    p->weights = take(np);
    p->raw = take(np);
    p->partial = take(geometry_lanes * 9 * na);
    p->scratch = take(geometry_lanes * 9 * na);
    p->sources = take(3 * stationary_source_count * na);
    p->ao_ranges = reinterpret_cast<int64_t*>(take(2 * n));
    p->tasks = reinterpret_cast<int64_t*>(take(task_stride * ntask));
    p->ao_atoms = reinterpret_cast<int64_t*>(take(n));
    p->point_atoms = reinterpret_cast<int64_t*>(take(np));
    p->density = take(ns * n * n);
    p->weighted_density = take(ns * n * n);
#if defined(GENERATIVEQC_NATIVE_STAGED_POINT)
    static_assert(sizeof(StationaryPointValue) % sizeof(double) == 0);
    static_assert(alignof(StationaryPointValue) <= alignof(double));
    p->staged_points = reinterpret_cast<StationaryPointValue*>(
        take(np * sizeof(StationaryPointValue) / sizeof(double)));
#endif
    // The charged 256-byte control panel reserves two error words followed by
    // this aligned counter. It is not part of the mathematical scratch alias.
    p->becke_zero_seed_points = reinterpret_cast<unsigned long long*>(
        reinterpret_cast<unsigned char*>(p->context.error) + 8);
    cuda_check(cudaMemsetAsync(p->becke_zero_seed_points, 0, sizeof(unsigned long long),
                               p->context.stream));
    *output = p.release();
  });
}
/** Copy only O(natom) immutable topology, with a setup fence before borrowed
 * streams may use it. Bounded and phased derivatives borrow the same radii;
 * neither schedule changes them when geometry is rebound. */
int stationary_grid_topology_v1(void* pointer, const size_t* offsets, const double* radii,
                                size_t atoms, char* error, size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p || atoms != p->atoms || !offsets || offsets[0] || p->geometry_pending)
      throw std::invalid_argument("invalid stationary molecular grid topology");
    for (size_t a = 0; a < atoms; ++a)
      if (offsets[a + 1] <= offsets[a] || (radii && (!std::isfinite(radii[a]) || radii[a] <= 0)))
        throw std::invalid_argument("invalid stationary atom extent or radius");
    p->context.check_device();
    upload(*p, p->atom_offsets, offsets, atoms + 1, p->context.stream);
    if (radii) upload(*p, p->atomic_radii, radii, atoms, p->context.stream);
    cuda_check(cudaStreamSynchronize(p->context.stream));
    ++p->synchronizations;
    p->molecular_points = offsets[atoms];
    p->adjusted_partition = radii != nullptr;
  });
}

int stationary_configure_becke(void* pointer, size_t threads, size_t shared_bytes, char* error,
                               size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p || p->topology_ready)
      throw std::invalid_argument("Becke schedule must be configured before topology");
    p->context.check_device();
    if (threads == 1 && shared_bytes == 0) {
      p->becke_threads_per_point = 1;
      p->becke_shared_bytes = 0;
      p->becke_pair_rows = 0;
      return;
    }
    if (p->atoms < 2 || threads != stationary_becke_threads)
      throw std::invalid_argument("invalid cooperative Becke resource plan");
    const bool retained = p->atoms <= stationary_becke_retained_max_atoms;
    const auto footprint = [&](size_t rows) {
      const auto states =
          retained ? p->atoms * (p->atoms - 1) / 2 : rows * (2 * p->atoms - rows - 1) / 2;
      return stationary_becke_control_bytes + sizeof(generativeqc_grid_adjoint::PointPair) * states;
    };
    size_t rows = std::min(stationary_becke_pair_tile_rows, p->atoms - 1);
    while (!retained && rows > 1 && footprint(rows) > shared_bytes) --rows;
    if (shared_bytes != footprint(rows))
      throw std::invalid_argument("invalid cooperative Becke resource plan");
    p->becke_threads_per_point = 1;
    p->becke_shared_bytes = 0;
    p->becke_pair_rows = 0;
    cudaDeviceProp property{};
    cuda_check(cudaGetDeviceProperties(&property, p->context.device));
    // The target quote bounds the launch. Shrink it on devices with less
    // shared memory; if even one row cannot fit, keep generic point workers.
    if (threads > size_t(property.maxThreadsPerBlock) ||
        threads > size_t(property.maxThreadsDim[0]) ||
        p->geometry_lanes > size_t(property.maxGridSize[0]))
      return;
    const auto available = size_t(property.sharedMemPerBlock);
    while (!retained && rows > 1 && footprint(rows) > available) --rows;
    const auto required = footprint(rows);
    if (required > available) return;
    p->becke_threads_per_point = threads;
    p->becke_shared_bytes = required;
    p->becke_pair_rows = rows;
  });
}
int stationary_configure_phased_becke_v1(void* pointer, size_t bytes, char* error, size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* owner = static_cast<Owner*>(pointer);
  return guarded(owner, error, size, [&] {
    if (!owner || owner->topology_ready || owner->phased_storage)
      throw std::invalid_argument("phased Becke must be configured once before topology");
    owner->context.check_device();
    if (bytes != phased_allocation(owner->atoms, owner->points) ||
        bytes > owner->byte_budget - owner->bytes)
      throw std::invalid_argument("phased Becke concurrent byte budget mismatch");
    if (owner->atoms <= stationary_becke_retained_max_atoms ||
        owner->geometry_lanes != owner->points || !owner->center_pairs)
      return;
    cudaDeviceProp property{};
    cuda_check(cudaGetDeviceProperties(&property, owner->context.device));
    const size_t pairs = owner->atoms * (owner->atoms - 1) / 2;
    const auto grid_x = size_t(property.maxGridSize[0]);
    const auto grid_y = size_t(property.maxGridSize[1]);
    // Phased partition response uses ordinary CUDA kernels. Admission depends
    // on their launch dimensions and retained byte budget, not a GPU model.
    // Allow for the widest normalization (one warp per point) and index setup.
    if (property.maxThreadsPerBlock < 128 || property.maxThreadsDim[0] < 128 || pairs > grid_y ||
        owner->atoms > grid_y || owner->atoms > grid_x || owner->points > grid_x ||
        (owner->becke_threads_per_point == 1 &&
         phase_worker_shared_bytes + stationary_becke_control_bytes >
             size_t(property.sharedMemPerBlock)))
      return;
    try {
      owner->phased_storage.allocate(owner->context.device, bytes, owner->context.stream);
    } catch (const std::bad_alloc&) {
      // Optional retention must not revoke the already admitted bounded path.
      (void)cudaGetLastError();
      return;
    } catch (const std::runtime_error& failure) {
      // The allocation owner reports non-OOM CUDA faults as runtime_error.
      // Preserve the driver's type before crossing the stationary C ABI.
      throw DeviceRuntimeError(failure.what());
    }
    // Keep automatic routing within the qualified domain; capacity only
    // selects table residency for owners using the analytic route.
    if (owner->becke_analytic_automatic && (owner->becke_threads_per_point == 1 ||
                                            owner->atoms > stationary_becke_normalize_max_atoms))
      owner->becke_analytic = false;
    if (owner->becke_analytic) {
      const auto fits = [&](auto kernel, size_t requested) {
        cudaFuncAttributes attributes{};
        cuda_check(cudaFuncGetAttributes(&attributes, kernel));
        return attributes.maxThreadsPerBlock >= 128 && attributes.maxDynamicSharedSizeBytes > 0 &&
               requested <= size_t(attributes.maxDynamicSharedSizeBytes) &&
               attributes.sharedSizeBytes <= size_t(property.sharedMemPerBlock) &&
               requested <= size_t(property.sharedMemPerBlock) - attributes.sharedSizeBytes;
      };
      if (owner->atoms <= SIZE_MAX / sizeof(double)) {
        const auto requested = owner->atoms * sizeof(double);
        if (fits(analytic_becke_products<false>, requested) &&
            fits(analytic_becke_motion<false>, requested))
          owner->becke_analytic_adjustment_bytes = requested;
      }
    }
    auto input = phased_input(*owner, owner->points);
    phased_becke_indices<<<owner->atoms, 128, 0, owner->context.stream>>>(
        owner->atoms, const_cast<uint2*>(input.indices));
    cuda_check(cudaGetLastError());
    cuda_check(cudaStreamSynchronize(owner->context.stream));
    owner->phased_bytes = bytes;
    owner->bytes += bytes;
    if constexpr (stationary_becke_cooperative_normalize) {
      cudaDeviceProp property{};
      cudaFuncAttributes attributes{};
      cuda_check(cudaGetDeviceProperties(&property, owner->context.device));
      cuda_check(cudaFuncGetAttributes(&attributes, phased_becke_normalize_cooperative<false>));
      owner->becke_normalize_supported =
          owner->atoms <= stationary_becke_normalize_max_atoms &&
          size_t(property.maxThreadsDim[0]) >= stationary_becke_normalize_point_lanes &&
          size_t(property.maxThreadsDim[1]) >= 128 / stationary_becke_normalize_point_lanes &&
          property.maxThreadsPerBlock >= 128 && attributes.maxThreadsPerBlock >= 128 &&
          attributes.sharedSizeBytes <= size_t(property.sharedMemPerBlock);
      owner->becke_normalize_cooperative = owner->becke_normalize_supported;
      if (owner->becke_binary_scaled_requested) {
        cuda_check(cudaFuncGetAttributes(&attributes, phased_becke_normalize_cooperative<true>));
        owner->becke_normalize_supported =
            owner->becke_normalize_supported && attributes.maxThreadsPerBlock >= 128 &&
            attributes.sharedSizeBytes <= size_t(property.sharedMemPerBlock);
        owner->becke_normalize_cooperative = owner->becke_normalize_supported;
      }
    }
    ++owner->launches;
    ++owner->synchronizations;
  });
}
int stationary_phased_becke_metrics_v1(void* pointer, uint64_t* output, size_t count) {
  auto* owner = static_cast<generativeqc_stationary_cuda::Owner*>(pointer);
  if (!owner || !output || count != 2) return 1;
  output[0] = owner->phased_bytes;
  output[1] = owner->phased_batches;
  return 0;
}
/** Admission and actual launched domains, not executed pair instruction counts.
 * Read outside timed execution; legacy artifacts may omit this optional ABI. */
int stationary_becke_binary_scaled_metrics_v1(void* pointer, uint64_t* output, size_t count) {
  auto* owner = static_cast<generativeqc_stationary_cuda::Owner*>(pointer);
  if (!owner || !output || count != 6) return 1;
  output[0] = owner->becke_binary_scaled_requested;
  output[1] = owner->binary_scaled_becke_active();
  output[2] = owner->becke_binary_scaled_batches;
  output[3] = owner->becke_binary_scaled_points;
  output[4] = owner->phased_bytes;
  output[5] = owner->becke_normalize_cooperative;
  return 0;
}
// Qualification may compare the two schedules, but never mutate a live
// topology/geometry owner. Both use the same reservation and canonical AD.
int stationary_configure_becke_normalize_v1(void* pointer, int enabled, char* error, size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* owner = static_cast<Owner*>(pointer);
  return guarded(owner, error, size, [&] {
    if (!owner || owner->topology_ready || owner->becke_normalize_configured ||
        (enabled != 0 && enabled != 1))
      throw std::invalid_argument("Becke normalization must be configured once before topology");
    owner->context.check_device();
    owner->becke_normalize_configured = true;
    owner->becke_normalize_cooperative = enabled && owner->becke_normalize_supported;
  });
}
int stationary_becke_normalize_metrics_v1(void* pointer, uint64_t* output, size_t count) {
  auto* owner = static_cast<generativeqc_stationary_cuda::Owner*>(pointer);
  if (!owner || !output || count != 4) return 1;
  output[0] = owner->becke_normalize_supported;
  output[1] = owner->becke_normalize_cooperative;
  output[2] = owner->phased_batches;
  output[3] = owner->phased_points;
  return 0;
}
int stationary_configure_becke_primitive_v1(void* pointer, int enabled, char* error, size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* owner = static_cast<Owner*>(pointer);
  return guarded(owner, error, size, [&] {
    if (!owner || owner->topology_ready || owner->becke_primitive_configured ||
        (enabled < 0 || enabled > 2))
      throw std::invalid_argument("Becke primitive must be configured once before topology");
    owner->context.check_device();
    owner->becke_primitive_configured = true;
    owner->becke_primitive_requested = enabled;
    owner->becke_primitive_mode = enabled;
    // A losing schedule is opt-in only. Reuse the already admitted reservation,
    // center lifetime and point lanes; never allocate or evict another owner.
    if (!enabled || !owner->phased_storage || !owner->center_pairs ||
        owner->atoms > stationary_becke_primitive_max_atoms)
      return;
    cudaFuncAttributes reverse{}, gather{};
    if (enabled == 2) {
      cuda_check(cudaFuncGetAttributes(&reverse, phased_becke_pair<true, false, true>));
      cuda_check(cudaFuncGetAttributes(&gather, phased_becke_atom<2>));
    } else {
      cuda_check(cudaFuncGetAttributes(&reverse, phased_becke_pair<true, true>));
      cuda_check(cudaFuncGetAttributes(&gather, phased_becke_atom<2, true>));
    }
    if (reverse.maxThreadsPerBlock < 128 || gather.maxThreadsPerBlock < 128) return;
    owner->becke_primitive = true;
  });
}
int stationary_configure_becke_normalized_adjoint_v1(void* pointer, char* error, size_t size) {
  return stationary_configure_becke_primitive_v1(pointer, 2, error, size);
}
int stationary_becke_primitive_metrics_v1(void* pointer, uint64_t* output, size_t count) {
  auto* owner = static_cast<generativeqc_stationary_cuda::Owner*>(pointer);
  if (!owner || !output || count != 4) return 1;
  output[0] = owner->becke_primitive_mode;
  output[1] = owner->becke_primitive ? owner->becke_primitive_mode : 0;
  output[2] = owner->becke_primitive_batches;
  output[3] = owner->becke_primitive_reverse_pair_visits;
  return 0;
}
int stationary_becke_phase_metrics_v1(void* pointer, uint64_t* output, size_t count) {
  auto* owner = static_cast<generativeqc_stationary_cuda::Owner*>(pointer);
  if (!owner || !output || count != 17) return 1;
  // Analytic batches share the distance, normalization and motion lane domains
  // but no pair domain or pair panel; their own work is reported separately.
  const uint64_t points = owner->phased_points;
  const uint64_t pair_points = points - owner->analytic_points;
  const uint64_t atom_entries = points * owner->atoms;
  const uint64_t pairs = pair_points * owner->atoms * (owner->atoms - 1) / 2;
  const bool coefficients = owner->becke_primitive && owner->becke_primitive_mode == 1;
  const uint64_t reverse_words = coefficients ? 2 : 4;
  // Dense launched domains and logical distinct panel values, not hardware
  // transactions or completed work from a failed force. Conditional primal/log
  // reads and scalar transcendental evaluations are deliberately not inferred.
  const uint64_t values[]{
      owner->phased_batches,
      points,
      atom_entries,
      pairs,
      2 * pairs,
      atom_entries,
      pairs,
      2 * pairs,
      atom_entries,
      7 * (owner->phased_batches - owner->analytic_batches) + 5 * owner->analytic_batches,
      4 * 8 * pairs,
      reverse_words * 8 * pairs,
      2 * reverse_words * 8 * pairs,
      coefficients ? 2 * 3 * 8 * pairs : 0,
      owner->becke_profile_batches,
      8 * owner->becke_profile_batches,
      owner->becke_profile_batches};
  std::copy(values, values + 17, output);
  return 0;
}
/** Route selected at creation, analytic batches/points, and the switch states
 * their product and motion lanes evaluate. Optional ABI; read outside timing. */
int stationary_becke_analytic_metrics_v1(void* pointer, uint64_t* output, size_t count) {
  auto* owner = static_cast<generativeqc_stationary_cuda::Owner*>(pointer);
  if (!owner || !output || count != 4) return 1;
  output[0] = owner->becke_analytic;
  output[1] = owner->analytic_batches;
  output[2] = owner->analytic_points;
  output[3] = 2 * owner->analytic_points * owner->atoms * (owner->atoms - 1);
  return 0;
}
int stationary_becke_phase_profile_v1(void* pointer, double* output, size_t count) {
  auto* owner = static_cast<generativeqc_stationary_cuda::Owner*>(pointer);
  if (!owner || !output || count != 7) return 1;
  std::copy(owner->becke_phase_ms, owner->becke_phase_ms + 7, output);
  return 0;
}
int stationary_becke_zero_seed_metrics_v1(void* pointer, uint64_t* output, size_t count) {
  using namespace generativeqc_stationary_cuda;
  auto* owner = static_cast<Owner*>(pointer);
  if (!owner || !output || count != 2) return 1;
  try {
    owner->context.check_device();
    drain_geometry(*owner);
    output[0] = owner->becke_primitive && owner->becke_primitive_mode == 2 &&
                owner->becke_zero_seed_requested && owner->geometry_tolerance >= 1e-12;
    output[1] = 0;
    if (owner->becke_primitive_mode != 2) return 0;
    cuda_check(cudaMemcpyAsync(output + 1, owner->becke_zero_seed_points, sizeof(uint64_t),
                               cudaMemcpyDeviceToHost, owner->context.stream));
    cuda_check(cudaStreamSynchronize(owner->context.stream));
    owner->downloads += sizeof(uint64_t);
    ++owner->d2h_calls;
    ++owner->synchronizations;
    return 0;
  } catch (...) {
    owner->failed = true;
    return 1;
  }
}
int stationary_topology(void* pointer, const double* primitives, const int64_t* ao_ranges,
                        const double* ao_norms, const int64_t* ao_atoms, char* error, size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p || !primitives || !ao_ranges || !ao_norms || !ao_atoms || p->topology_ready)
      throw std::invalid_argument("invalid stationary topology");
    p->context.check_device();
    for (size_t i = 0; i < p->primitives; ++i)
      if (!std::isfinite(primitives[2 * i]) || !(primitives[2 * i] > 0) ||
          !std::isfinite(primitives[2 * i + 1]))
        throw std::invalid_argument("invalid stationary primitive topology");
    for (size_t i = 0; i < p->aos; ++i) {
      const auto begin = ao_ranges[2 * i], extent = ao_ranges[2 * i + 1];
      if (begin < 0 || extent <= 0 || begin > int64_t(p->primitives) ||
          extent > int64_t(p->primitives) - begin || !std::isfinite(ao_norms[i]) ||
          ao_atoms[i] < 0 || ao_atoms[i] >= int64_t(p->atoms))
        throw std::invalid_argument("invalid stationary AO topology");
    }
    auto stream = p->context.stream;
    profile_record(*p, p->stage0, stream);
    upload(*p, p->primitive_table, primitives, 2 * p->primitives, stream);
    upload(*p, p->ao_ranges, ao_ranges, 2 * p->aos, stream);
    upload(*p, p->ao_norms, ao_norms, p->aos, stream);
    upload(*p, p->ao_atoms, ao_atoms, p->aos, stream);
    profile_record(*p, p->stage1, stream);
    auto sync_begin = std::chrono::steady_clock::time_point{};
    if (p->profile) sync_begin = std::chrono::steady_clock::now();
    cuda_check(cudaStreamSynchronize(stream));
    if (p->profile) {
      p->synchronization_wait_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sync_begin)
              .count();
    }
    ++p->synchronizations;
    profile_elapsed(*p, p->setup_transfer_ms, p->stage0, p->stage1);
    p->topology_ready = true;
  });
}
int stationary_profile(void* pointer, char* error, size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p) throw std::invalid_argument("null stationary owner");
    p->context.check_device();
    if (p->profile) return;
    cudaEvent_t events[12]{};
    try {
      for (auto& event : events) cuda_check(cudaEventCreate(&event));
    } catch (...) {
      for (auto event : events)
        if (event) cudaEventDestroy(event);
      throw;
    }
    p->stage0 = events[0];
    p->stage1 = events[1];
    p->stage2 = events[2];
    p->stage3 = events[3];
    std::copy(events + 4, events + 12, p->becke_events);
    p->profile = true;
  });
}
int stationary_configure_becke_zero_seed_v1(void* pointer, int enabled, char* error, size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* owner = static_cast<Owner*>(pointer);
  return guarded(owner, error, size, [&] {
    if (!owner || owner->topology_ready || owner->becke_zero_seed_configured ||
        (enabled != 0 && enabled != 1))
      throw std::invalid_argument(
          "Becke zero-seed elision must be configured once before topology");
    owner->context.check_device();
    owner->becke_zero_seed_configured = true;
    owner->becke_zero_seed_requested = enabled;
  });
}
int stationary_reset(void* pointer, const double* centers, const double* density,
                     const double* weighted_density, double tolerance, char* error, size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p || !p->topology_ready || !std::isfinite(tolerance) || tolerance < 0)
      throw std::invalid_argument("invalid reset");
    p->context.check_device();
    discard_geometry(*p);
    p->failed = false;
    p->geometry_peak_lanes = 0;
    p->geometry_tolerance = tolerance;
    auto stream = p->context.stream;
    profile_record(*p, p->stage0, stream);
    cuda_check(cudaMemsetAsync(p->context.error, 0, sizeof(int), stream));
    cuda_check(cudaMemsetAsync(p->sources, 0, 3 * stationary_source_count * p->atoms * 8, stream));
    upload(*p, p->centers, centers, 3 * p->atoms, stream);
    upload(*p, p->density, density, p->spin_blocks * p->aos * p->aos, stream);
    upload(*p, p->weighted_density, weighted_density, p->spin_blocks * p->aos * p->aos, stream);
    profile_record(*p, p->stage1, stream);
    validate_centers<<<1, 1, 0, stream>>>(p->centers, p->atoms, tolerance, p->center_pairs,
                                          p->context.error);
    profile_record(*p, p->stage2, stream);
    ++p->launches;
    p->pair_visits += p->atoms * (p->atoms - 1) / 2;
    p->center_distance_evaluations += p->atoms * (p->atoms - 1) / 2;
    if (p->center_pairs) ++p->center_geometry_preparations;
    finished(*p, stream);
    profile_elapsed(*p, p->setup_transfer_ms, p->stage0, p->stage1);
    profile_elapsed(*p, p->setup_validation_ms, p->stage1, p->stage2);
  });
}
int stationary_geometry_reset(void* pointer, const double* centers, double tolerance, char* error,
                              size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p || !p->topology_ready || !std::isfinite(tolerance) || tolerance < 0)
      throw std::invalid_argument("invalid geometry-only reset");
    p->context.check_device();
    discard_geometry(*p);
    p->failed = false;
    p->geometry_peak_lanes = 0;
    p->geometry_tolerance = tolerance;
    auto stream = p->context.stream;
    profile_record(*p, p->stage0, stream);
    cuda_check(cudaMemsetAsync(p->context.error, 0, sizeof(int), stream));
    cuda_check(cudaMemsetAsync(p->sources, 0, 3 * stationary_source_count * p->atoms * 8, stream));
    upload(*p, p->centers, centers, 3 * p->atoms, stream);
    profile_record(*p, p->stage1, stream);
    validate_centers<<<1, 1, 0, stream>>>(p->centers, p->atoms, tolerance, p->center_pairs,
                                          p->context.error);
    profile_record(*p, p->stage2, stream);
    ++p->launches;
    p->pair_visits += p->atoms * (p->atoms - 1) / 2;
    p->center_distance_evaluations += p->atoms * (p->atoms - 1) / 2;
    if (p->center_pairs) ++p->center_geometry_preparations;
    finished(*p, stream);
    profile_elapsed(*p, p->setup_transfer_ms, p->stage0, p->stage1);
    profile_elapsed(*p, p->setup_validation_ms, p->stage1, p->stage2);
  });
}
int stationary_tasks(void* pointer, const int64_t* tasks, const double* charges, size_t count,
                     char* error, size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p || !tasks || !charges || !count || count > p->task_capacity)
      throw std::invalid_argument("invalid stationary task page");
    check(*p);
    drain_geometry(*p);
    size_t primitive_work = 0;
    for (size_t i = 0; i < count; ++i) {
      const auto* task = tasks + task_stride * i;
      const auto source = task[1], rank = task[2], nucleus = task[3], work = task[8];
      if (!stationary_integral_source(source) || (rank != 2 && rank != 4) ||
          (nucleus >= 0 && (rank != 2 || nucleus >= int64_t(p->atoms))) || work <= 0)
        throw std::invalid_argument("invalid stationary task descriptor");
      for (size_t center = 0; center < size_t(rank); ++center)
        if (task[4 + center] < 0 || task[4 + center] >= int64_t(p->aos))
          throw std::invalid_argument("invalid stationary AO task index");
      if (size_t(work) > p->max_page_primitive_work ||
          primitive_work > p->max_page_primitive_work - size_t(work))
        throw std::invalid_argument("stationary primitive page work budget exceeded");
      primitive_work += size_t(work);
    }
    p->check_page_primitive_work(primitive_work);
    auto stream = p->context.stream;
    profile_record(*p, p->stage0, stream);
    upload(*p, p->tasks, tasks, task_stride * count, stream);
    upload(*p, p->task_charges, charges, count, stream);
    profile_record(*p, p->stage1, stream);
    task_kernel<<<blocks(count, 64), 64, 0, stream>>>(
        p->tasks, p->task_charges, count, p->primitive_table, p->primitives, p->ao_ranges,
        p->ao_norms, p->ao_atoms, p->centers, p->density, p->weighted_density, p->aos, p->atoms,
        p->task_values, p->context.error);
    profile_record(*p, p->stage2, stream);
    task_reduce<<<blocks(3 * stationary_source_count * p->atoms, 64), 64, 0, stream>>>(
        p->task_values, p->tasks, count, p->ao_atoms, p->atoms, p->sources, p->context.error);
    profile_record(*p, p->stage3, stream);
    p->launches += 2;
    p->count_primitive_work(primitive_work);
    p->task_count += count;
    ++p->task_batches;
    finished(*p, stream);
    profile_elapsed(*p, p->primitive_h2d_ms, p->stage0, p->stage1);
    profile_elapsed(*p, p->primitive_kernel_ms, p->stage1, p->stage2);
    profile_elapsed(*p, p->primitive_reduction_ms, p->stage2, p->stage3);
  });
}

/** Own the ordered AO fallback schedule without changing the generated task
 * kernels. Reuse the caller's descriptor staging and sort only one bounded
 * submission at a time. The compiler still determines kind IDs and Cartesian
 * coefficients; this code only resolves their transport order. */
int stationary_ordered_ao_tasks_v1(void* pointer, int64_t source, unsigned rank,
                                   const generativeqc_stationary_cuda::OrderedAoTaskInput* input,
                                   int64_t* scratch, double* scratch_charges, size_t capacity,
                                   uint64_t* receipt, size_t receipt_count, char* error,
                                   size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* owner = static_cast<Owner*>(pointer);
  int status = 0;
  const int admission = guarded(owner, error, size, [&] {
    if (!owner || !input || !scratch || !scratch_charges || !receipt || receipt_count != 4 ||
        !capacity || capacity > owner->task_capacity || capacity > SIZE_MAX / task_stride ||
        !stationary_integral_source(source) || (rank != 2 && rank != 4) || !owner->aos ||
        !input->ao_ranges || !input->kinds || !input->component_labels || !input->component_width ||
        (input->component_stride != 1 && input->component_stride != 3) ||
        ((input->component_counts != nullptr) != (input->component_stride == 3)) ||
        ((input->component_coefficients != nullptr) != (input->component_stride == 3)) ||
        ((input->attraction_kinds != nullptr) != (input->ionic_charges != nullptr)) ||
        (input->attraction_kinds && rank != 2))
      throw std::invalid_argument("invalid ordered stationary AO task binding");
    check(*owner);
    size_t logical_size = 1, kind_size = 1, largest_contraction = 0;
    for (unsigned axis = 0; axis < rank; ++axis) {
      if (logical_size > SIZE_MAX / owner->aos || kind_size > SIZE_MAX / input->component_width)
        throw std::invalid_argument("ordered stationary AO task extent overflow");
      logical_size *= owner->aos;
      kind_size *= input->component_width;
    }
    for (size_t ao = 0; ao < owner->aos; ++ao) {
      const auto primitives = input->ao_ranges[2 * ao + 1];
      const auto terms = input->component_counts ? input->component_counts[ao] : 1;
      if (primitives <= 0 || uint64_t(primitives) > owner->primitives || terms <= 0 ||
          uint64_t(terms) > input->component_stride)
        throw std::invalid_argument("invalid ordered stationary AO topology");
      largest_contraction = std::max(largest_contraction, size_t(primitives));
      for (size_t term = 0; term < size_t(terms); ++term) {
        const auto index = ao * input->component_stride + term;
        const auto label = input->component_labels[index];
        if (label < 0 || size_t(label) >= input->component_width ||
            (input->component_coefficients && !std::isfinite(input->component_coefficients[index])))
          throw std::invalid_argument("invalid ordered stationary AO component");
      }
    }
    if (input->ionic_charges)
      for (size_t atom = 0; atom < owner->atoms; ++atom)
        if (!std::isfinite(input->ionic_charges[atom]))
          throw std::invalid_argument("invalid ordered stationary ionic charge");
    size_t maximum_descriptor = 1;
    for (unsigned axis = 0; axis < rank; ++axis) {
      if (maximum_descriptor > owner->max_page_primitive_work / largest_contraction)
        throw std::invalid_argument(
            "stationary CUDA descriptor exceeds primitive page work budget");
      maximum_descriptor *= largest_contraction;
    }

    // A permutation plus a sorted 10-word page replaces Python's charged
    // sort staging. Do not use stable_sort's implementation-dependent buffer.
    std::vector<size_t> order(capacity);
    std::vector<int64_t> sorted(capacity * task_stride);
    std::vector<double> sorted_charges(capacity);
    size_t used = 0, pending = 0, logical_pages = 0, submitted = 0, peak = 0, descriptors = 0;
    const auto flush = [&] {
      if (!used) return true;
      std::iota(order.begin(), order.begin() + used, size_t{0});
      std::sort(order.begin(), order.begin() + used, [&](size_t left, size_t right) {
        const auto lhs = scratch[left * task_stride], rhs = scratch[right * task_stride];
        return lhs != rhs ? lhs < rhs : left < right;
      });
      for (size_t index = 0; index < used; ++index) {
        std::copy_n(scratch + order[index] * task_stride, task_stride,
                    sorted.data() + index * task_stride);
        sorted_charges[index] = scratch_charges[order[index]];
      }
      status = stationary_tasks(pointer, sorted.data(), sorted_charges.data(), used, error, size);
      if (status) return false;
      ++submitted;
      peak = std::max(peak, pending);
      used = pending = 0;
      return true;
    };
    const auto emit = [&](size_t begin, size_t end, const int64_t* kinds, int64_t nucleus,
                          double charge) {
      for (auto logical = begin; logical < end; ++logical) {
        size_t aos[4]{}, terms[4]{}, fanout = 1, primitive_work = 1, ordinal = logical;
        for (unsigned axis = rank; axis-- > 0;) {
          const auto ao = aos[axis] = ordinal % owner->aos;
          ordinal /= owner->aos;
          terms[axis] = input->component_counts ? input->component_counts[ao] : 1;
          fanout *= terms[axis];
          primitive_work *= size_t(input->ao_ranges[2 * ao + 1]);
        }
        for (size_t component = 0; component < fanout; ++component) {
          size_t selected[4]{}, remaining = component;
          for (unsigned axis = rank; axis-- > 0;) {
            selected[axis] = aos[axis] * input->component_stride + remaining % terms[axis];
            remaining /= terms[axis];
          }
          size_t key = 0;
          double coefficient = 1.0;
          for (unsigned axis = 0; axis < rank; ++axis) {
            key = key * input->component_width + size_t(input->component_labels[selected[axis]]);
            if (input->component_coefficients)
              coefficient *= input->component_coefficients[selected[axis]];
          }
          const auto kind = kinds[key];
          if (kind < 0)
            throw std::invalid_argument("ordered stationary task uses an unavailable kind");
          if ((used == capacity || pending > owner->max_page_primitive_work - primitive_work) &&
              !flush())
            return false;
          auto* task = scratch + used * task_stride;
          task[0] = kind;
          task[1] = source;
          task[2] = rank;
          task[3] = nucleus;
          for (unsigned axis = 0; axis < 4; ++axis)
            task[4 + axis] = axis < rank ? int64_t(aos[axis]) : -1;
          task[8] = int64_t(primitive_work);
          scratch_charges[used++] = charge * coefficient;
          pending += primitive_work;
          ++descriptors;
        }
      }
      return true;
    };
    for (size_t begin = 0; begin < logical_size;) {
      const auto end = begin + std::min(capacity, logical_size - begin);
      if (!emit(begin, end, input->kinds, -1, 1.0)) return;
      if (input->attraction_kinds)
        for (size_t atom = 0; atom < owner->atoms; ++atom)
          if (!emit(begin, end, input->attraction_kinds, int64_t(atom), input->ionic_charges[atom]))
            return;
      ++logical_pages;
      begin = end;
    }
    if (!flush()) return;
    receipt[0] = logical_pages;
    receipt[1] = submitted;
    receipt[2] = peak;
    receipt[3] = descriptors;
  });
  return admission ? admission : status;
}

int stationary_nuclear(void* pointer, unsigned kind, int64_t a, int64_t b, double za, double zb,
                       char* error, size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p) throw std::invalid_argument("invalid stationary owner");
    check(*p);
    drain_geometry(*p);
    p->check_page_primitive_work(1);
    auto stream = p->context.stream;
    profile_record(*p, p->stage0, stream);
    nuclear_kernel<<<1, 1, 0, stream>>>(kind, a, b, za, zb, p->centers, p->atoms, p->sources,
                                        p->context.error);
    profile_record(*p, p->stage1, stream);
    ++p->launches;
    p->count_primitive_work(1);
    finished(*p, stream);
    profile_elapsed(*p, p->primitive_kernel_ms, p->stage0, p->stage1);
  });
}
int stationary_nuclear_all(void* pointer, unsigned kind, const double* charges, size_t count,
                           char* error, size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p || !charges || count != p->atoms)
      throw std::invalid_argument("invalid stationary nuclear batch");
    check(*p);
    drain_geometry(*p);
    const auto pair_work = p->atoms * (p->atoms - 1) / 2;
    p->check_page_primitive_work(pair_work);
    auto stream = p->context.stream;
    profile_record(*p, p->stage0, stream);
    upload(*p, p->scratch, charges, p->atoms, stream);
    profile_record(*p, p->stage1, stream);
    nuclear_all_kernel<<<1, 1, 0, stream>>>(kind, p->scratch, p->centers, p->atoms, p->sources,
                                            p->context.error);
    profile_record(*p, p->stage2, stream);
    ++p->launches;
    p->count_primitive_work(pair_work);
    finished(*p, stream);
    profile_elapsed(*p, p->primitive_h2d_ms, p->stage0, p->stage1);
    profile_elapsed(*p, p->primitive_kernel_ms, p->stage1, p->stage2);
  });
}
int stationary_geometry_external(void* pointer, const generativeqc::dft::GridTaskView* view,
                                 const double* work, const int64_t* owners, const double* weights,
                                 const double* raw, const double* external, char* error,
                                 size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p || !view || view->version != 1 || !valid_geometry_ao_map(*view, p->aos) ||
        view->npoint > p->points || view->jets < stationary_ao_jets || !view->features || !work ||
        !view->ao || !view->points)
      throw std::invalid_argument("invalid geometry task lease");
    check(*p);
    if (!view->npoint) return;
    const size_t geometry_lanes = std::min(p->geometry_lanes, view->npoint);
    p->geometry_peak_lanes = std::max(p->geometry_peak_lanes, geometry_lanes);
    drain_geometry(*p);
    auto stream = view->stream;
    // This optional bounded tile is accounted separately by the nonlocal
    // caller (6*npoint FP64 values). It lives through the borrowed stream.
    generativeqc::runtime::OwnedCudaBuffer<double> seeds;
    if (external) {
      for (size_t i = 0; i < 6 * view->npoint; ++i)
        if (!std::isfinite(external[i]))
          throw std::invalid_argument("nonfinite nonlocal geometry seed");
      seeds.allocate(p->context.device, 6 * view->npoint, stream);
      upload(*p, seeds.get(), external, 6 * view->npoint, stream);
    }
    // CudaGrid synchronized its producer before lending this view. Finish on
    // the SAME borrowed stream before the lease ends; retain no task pointers.
    try {
      profile_record(*p, p->stage0, stream);
      upload(*p, p->point_atoms, owners, view->npoint, stream);
      upload(*p, p->weights, weights, view->npoint, stream);
      upload(*p, p->raw, raw, view->npoint, stream);
      profile_record(*p, p->stage1, stream);
      launch_geometry(*p, stream, *view, work, p->ao_atoms, p->point_atoms, 0, 0, p->centers,
                      p->atoms, p->weights, p->raw, seeds.get(), view->npoint, 0, geometry_lanes,
                      p->partial, p->scratch, p->center_pairs, p->context.error);
      profile_record(*p, p->stage2, stream);
      geometry_reduce<<<blocks(9 * p->atoms, 64), 64, 0, stream>>>(
          p->partial, p->atoms, geometry_lanes, p->sources + 3 * stationary_xc_source * p->atoms,
          p->context.error);
      profile_record(*p, p->stage3, stream);
      p->launches += 2;
      p->point_count += view->npoint;
      p->pair_visits += view->npoint * p->atoms * (p->atoms - 1);
      p->becke_pair_state_evaluations += p->becke_pair_states(view->npoint);
      if (!p->center_pairs)
        p->center_distance_evaluations += view->npoint * p->atoms * (p->atoms - 1);
      ++p->geometry_batches;
      finished(*p, stream);
      profile_elapsed(*p, p->geometry_h2d_ms, p->stage0, p->stage1);
      profile_elapsed(*p, p->geometry_kernel_ms, p->stage1, p->stage2);
      profile_elapsed(*p, p->geometry_reduction_ms, p->stage2, p->stage3);
    } catch (...) {
      // Even an upload/launch failure must drain the borrowed stream before
      // our arena can be freed or the grid owner can reuse its leased buffers.
      const auto sync_begin = std::chrono::steady_clock::now();
      if (cudaStreamSynchronize(stream) == cudaSuccess) {
        if (p->profile) {
          p->synchronization_wait_ms += std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - sync_begin)
                                            .count();
        }
        ++p->synchronizations;
      }
      throw;
    }
  });
}
int stationary_geometry_external_device(void* pointer, const generativeqc::dft::GridTaskView* view,
                                        const double* work, const int64_t* owners,
                                        const double* weights, const double* raw,
                                        const double* external_device, size_t external_stride,
                                        size_t external_offset, char* error, size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p || !view || view->version != 1 || !valid_geometry_ao_map(*view, p->aos) ||
        view->npoint > p->points || view->jets < stationary_ao_jets || !view->features || !work ||
        !view->ao || !view->points || !external_device || external_stride < external_offset ||
        view->npoint > external_stride - external_offset)
      throw std::invalid_argument("invalid resident nonlocal geometry seed lease");
    check(*p);
    if (!view->npoint) return;
    const size_t geometry_lanes = std::min(p->geometry_lanes, view->npoint);
    p->geometry_peak_lanes = std::max(p->geometry_peak_lanes, geometry_lanes);
    drain_geometry(*p);
    auto stream = view->stream;
    // external_device is caller-owned device memory. The caller guarantees
    // readiness on this borrowed stream and retains the allocation until this
    // synchronous gate returns. The kernel validates all six seed fields.
    try {
      profile_record(*p, p->stage0, stream);
      upload(*p, p->point_atoms, owners, view->npoint, stream);
      upload(*p, p->weights, weights, view->npoint, stream);
      upload(*p, p->raw, raw, view->npoint, stream);
      profile_record(*p, p->stage1, stream);
      launch_geometry(*p, stream, *view, work, p->ao_atoms, p->point_atoms, 0, 0, p->centers,
                      p->atoms, p->weights, p->raw, external_device, external_stride,
                      external_offset, geometry_lanes, p->partial, p->scratch, p->center_pairs,
                      p->context.error);
      profile_record(*p, p->stage2, stream);
      geometry_reduce<<<blocks(9 * p->atoms, 64), 64, 0, stream>>>(
          p->partial, p->atoms, geometry_lanes, p->sources + 3 * stationary_xc_source * p->atoms,
          p->context.error);
      profile_record(*p, p->stage3, stream);
      p->launches += 2;
      p->point_count += view->npoint;
      p->pair_visits += view->npoint * p->atoms * (p->atoms - 1);
      p->becke_pair_state_evaluations += p->becke_pair_states(view->npoint);
      if (!p->center_pairs)
        p->center_distance_evaluations += view->npoint * p->atoms * (p->atoms - 1);
      ++p->geometry_batches;
      finished(*p, stream);
      profile_elapsed(*p, p->geometry_h2d_ms, p->stage0, p->stage1);
      profile_elapsed(*p, p->geometry_kernel_ms, p->stage1, p->stage2);
      profile_elapsed(*p, p->geometry_reduction_ms, p->stage2, p->stage3);
    } catch (...) {
      const auto sync_begin = std::chrono::steady_clock::now();
      if (cudaStreamSynchronize(stream) == cudaSuccess) {
        if (p->profile) {
          p->synchronization_wait_ms += std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - sync_begin)
                                            .count();
        }
        ++p->synchronizations;
      }
      throw;
    }
  });
}
int stationary_geometry_external_device_enqueue(
    void* pointer, const generativeqc::dft::GridTaskView* view, const double* work,
    const int64_t* owners, const double* weights, const double* raw, const double* external_device,
    size_t external_stride, size_t external_offset, char* error, size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p || !view || view->version != 1 || !valid_geometry_ao_map(*view, p->aos) ||
        view->npoint > p->points || view->jets < stationary_ao_jets || !view->features || !work ||
        !view->ao || !view->points || !external_device || external_stride < external_offset ||
        view->npoint > external_stride - external_offset)
      throw std::invalid_argument("invalid deferred resident nonlocal geometry seed lease");
    check(*p);
    if (!view->npoint) return;
    const size_t geometry_lanes = std::min(p->geometry_lanes, view->npoint);
    p->geometry_peak_lanes = std::max(p->geometry_peak_lanes, geometry_lanes);
    auto stream = view->stream;
    if (p->geometry_pending && p->geometry_stream != stream)
      throw std::invalid_argument("stationary deferred geometry stream changed before drain");
    if (!p->geometry_pending) {
      p->geometry_stream = stream;
      p->geometry_pending = true;
    }
    // The caller retains the full-grid seed owner until drain_geometry().
    // Stream order protects both the borrowed GridTaskView and device seeds.
    upload(*p, p->point_atoms, owners, view->npoint, stream);
    upload(*p, p->weights, weights, view->npoint, stream);
    upload(*p, p->raw, raw, view->npoint, stream);
    launch_geometry(*p, stream, *view, work, p->ao_atoms, p->point_atoms, 0, 0, p->centers,
                    p->atoms, p->weights, p->raw, external_device, external_stride, external_offset,
                    geometry_lanes, p->partial, p->scratch, p->center_pairs, p->context.error);
    geometry_reduce<<<blocks(9 * p->atoms, 64), 64, 0, stream>>>(
        p->partial, p->atoms, geometry_lanes, p->sources + 3 * stationary_xc_source * p->atoms,
        p->context.error);
    cuda_check(cudaGetLastError());
    p->launches += 2;
    p->point_count += view->npoint;
    p->pair_visits += view->npoint * p->atoms * (p->atoms - 1);
    p->becke_pair_state_evaluations += p->becke_pair_states(view->npoint);
    if (!p->center_pairs)
      p->center_distance_evaluations += view->npoint * p->atoms * (p->atoms - 1);
    ++p->geometry_batches;
  });
}

int stationary_geometry_external_device_molecular_enqueue(
    void* pointer, const generativeqc::dft::GridTaskView* view, const double* work,
    size_t owner_offset, size_t points_per_atom, const double* weights, const double* raw,
    const double* external_device, size_t external_stride, size_t external_offset, char* error,
    size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p || !view || view->version != 1 || !valid_geometry_ao_map(*view, p->aos) ||
        view->npoint > p->points || view->jets < stationary_ao_jets || !view->features || !work ||
        !view->ao || !view->points || !external_device ||
        !stationary_grid_span(*p, owner_offset, view->npoint, points_per_atom) ||
        external_stride < external_offset || view->npoint > external_stride - external_offset)
      throw std::invalid_argument("invalid implicit-owner nonlocal geometry lease");
    check(*p);
    if (!view->npoint) return;
    const size_t geometry_lanes = std::min(p->geometry_lanes, view->npoint);
    p->geometry_peak_lanes = std::max(p->geometry_peak_lanes, geometry_lanes);
    auto stream = view->stream;
    if (p->geometry_pending && p->geometry_stream != stream)
      throw std::invalid_argument("stationary deferred geometry stream changed before drain");
    if (!p->geometry_pending) {
      p->geometry_stream = stream;
      p->geometry_pending = true;
    }
    upload(*p, p->weights, weights, view->npoint, stream);
    upload(*p, p->raw, raw, view->npoint, stream);
    launch_geometry(*p, stream, *view, work, p->ao_atoms, nullptr, owner_offset, points_per_atom,
                    p->centers, p->atoms, p->weights, p->raw, external_device, external_stride,
                    external_offset, geometry_lanes, p->partial, p->scratch, p->center_pairs,
                    p->context.error);
    geometry_reduce<<<blocks(9 * p->atoms, 64), 64, 0, stream>>>(
        p->partial, p->atoms, geometry_lanes, p->sources + 3 * stationary_xc_source * p->atoms,
        p->context.error);
    cuda_check(cudaGetLastError());
    p->launches += 2;
    p->point_count += view->npoint;
    p->pair_visits += view->npoint * p->atoms * (p->atoms - 1);
    p->becke_pair_state_evaluations += p->becke_pair_states(view->npoint);
    if (!p->center_pairs)
      p->center_distance_evaluations += view->npoint * p->atoms * (p->atoms - 1);
    ++p->geometry_batches;
  });
}

static int stationary_geometry_external_device_molecular_resident_weights_to_source(
    void* pointer, const generativeqc::dft::GridTaskView* view, const double* work,
    size_t owner_offset, size_t points_per_atom, const double* device_weights,
    const double* device_raw, const double* external_device, size_t external_stride,
    size_t external_offset, size_t source_slot, char* error, size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p || !view || view->version != 1 || !valid_geometry_ao_map(*view, p->aos) ||
        view->npoint > p->points || view->jets < stationary_ao_jets || !view->features || !work ||
        !view->ao || !view->points || !device_weights || !device_raw || !external_device ||
        source_slot + 3 > stationary_source_count ||
        !stationary_grid_span(*p, owner_offset, view->npoint, points_per_atom) ||
        external_stride < external_offset || view->npoint > external_stride - external_offset)
      throw std::invalid_argument("invalid resident-weight nonlocal geometry lease");
    check(*p);
    if (!view->npoint) return;
    const size_t geometry_lanes = std::min(p->geometry_lanes, view->npoint);
    p->geometry_peak_lanes = std::max(p->geometry_peak_lanes, geometry_lanes);
    auto stream = view->stream;
    if (p->geometry_pending && p->geometry_stream != stream)
      throw std::invalid_argument("stationary deferred geometry stream changed before drain");
    if (!p->geometry_pending) {
      p->geometry_stream = stream;
      p->geometry_pending = true;
    }
    launch_geometry(*p, stream, *view, work, p->ao_atoms, nullptr, owner_offset, points_per_atom,
                    p->centers, p->atoms, device_weights, device_raw, external_device,
                    external_stride, external_offset, geometry_lanes, p->partial, p->scratch,
                    p->center_pairs, p->context.error);
    geometry_reduce<<<blocks(9 * p->atoms, 64), 64, 0, stream>>>(
        p->partial, p->atoms, geometry_lanes, p->sources + 3 * source_slot * p->atoms,
        p->context.error);
    cuda_check(cudaGetLastError());
    p->launches += 2;
    p->point_count += view->npoint;
    p->pair_visits += view->npoint * p->atoms * (p->atoms - 1);
    p->becke_pair_state_evaluations += p->becke_pair_states(view->npoint);
    if (!p->center_pairs)
      p->center_distance_evaluations += view->npoint * p->atoms * (p->atoms - 1);
    ++p->geometry_batches;
  });
}

int stationary_geometry_external_device_molecular_resident_weights_enqueue(
    void* pointer, const generativeqc::dft::GridTaskView* view, const double* work,
    size_t owner_offset, size_t points_per_atom, const double* device_weights,
    const double* device_raw, const double* external_device, size_t external_stride,
    size_t external_offset, char* error, size_t size) {
  return stationary_geometry_external_device_molecular_resident_weights_to_source(
      pointer, view, work, owner_offset, points_per_atom, device_weights, device_raw,
      external_device, external_stride, external_offset,
      generativeqc_stationary_cuda::stationary_xc_source, error, size);
}

static int stationary_geometry_molecular_resident_weights_enqueue_impl(
    void* pointer, const generativeqc::dft::GridTaskView* view, const double* work,
    size_t owner_offset, size_t points_per_atom, const double* device_weights,
    const double* device_raw, bool versioned_binding, uint64_t generation, uint64_t binding_flags,
    char* error, size_t size, bool fp32_geometry = false) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p || !view || view->version != 1 || !valid_geometry_ao_map(*view, p->aos) ||
        view->npoint > p->points || view->jets < stationary_ao_jets || !view->features || !work ||
        !view->ao || !view->points || !device_weights || !device_raw ||
        !stationary_grid_span(*p, owner_offset, view->npoint, points_per_atom))
      throw std::invalid_argument("invalid resident-weight geometry task lease");
    // Bit zero witnesses all requested paired features, including tau: the owned
    // producer copies the contracted panels before identical spin reductions.
    // A functional name is not a proof; v1 never selects this route.
    if (versioned_binding && (generation != view->generation || (binding_flags & ~uint64_t{1})))
      throw std::invalid_argument("invalid resident-weight density binding proof");
    check(*p);
    if (!view->npoint) return;
    const size_t geometry_lanes = std::min(p->geometry_lanes, view->npoint);
    p->geometry_peak_lanes = std::max(p->geometry_peak_lanes, geometry_lanes);
    auto stream = view->stream;
    if (p->geometry_pending && p->geometry_stream != stream)
      throw std::invalid_argument("stationary deferred geometry stream changed before drain");
    if (!p->geometry_pending) {
      p->geometry_stream = stream;
      p->geometry_pending = true;
    }
    launch_geometry(*p, stream, *view, work, p->ao_atoms, nullptr, owner_offset, points_per_atom,
                    p->centers, p->atoms, device_weights, device_raw, nullptr, 0, 0, geometry_lanes,
                    p->partial, p->scratch, p->center_pairs, p->context.error,
                    versioned_binding && (binding_flags & 1), fp32_geometry);
    geometry_reduce<<<blocks(9 * p->atoms, 64), 64, 0, stream>>>(
        p->partial, p->atoms, geometry_lanes, p->sources + 3 * stationary_xc_source * p->atoms,
        p->context.error);
    cuda_check(cudaGetLastError());
    p->launches += 2;
    p->point_count += view->npoint;
    p->pair_visits += view->npoint * p->atoms * (p->atoms - 1);
    p->becke_pair_state_evaluations += p->becke_pair_states(view->npoint, fp32_geometry);
    if (!p->center_pairs)
      p->center_distance_evaluations += view->npoint * p->atoms * (p->atoms - 1);
    ++p->geometry_batches;
  });
}

int stationary_geometry_molecular_resident_weights_enqueue(
    void* pointer, const generativeqc::dft::GridTaskView* view, const double* work,
    size_t owner_offset, size_t points_per_atom, const double* device_weights,
    const double* device_raw, char* error, size_t size) {
  return stationary_geometry_molecular_resident_weights_enqueue_impl(
      pointer, view, work, owner_offset, points_per_atom, device_weights, device_raw, false, 0, 0,
      error, size);
}

int stationary_geometry_molecular_resident_weights_enqueue_v2(
    void* pointer, const generativeqc::dft::GridTaskView* view, const double* work,
    size_t owner_offset, size_t points_per_atom, const double* device_weights,
    const double* device_raw, uint64_t generation, uint64_t binding_flags, char* error,
    size_t size) {
  return stationary_geometry_molecular_resident_weights_enqueue_impl(
      pointer, view, work, owner_offset, points_per_atom, device_weights, device_raw, true,
      generation, binding_flags, error, size);
}

int stationary_point_binding_metrics_v1(void* pointer, uint64_t* output, size_t count) {
  using namespace generativeqc_stationary_cuda;
  const auto* owner = static_cast<const Owner*>(pointer);
  if (!owner || !output || count != 5) return 1;
  output[0] = stationary_pbe0_restricted_point_capable;
  output[1] = owner->restricted_point_batches;
  output[2] = owner->restricted_point_count;
  output[3] = owner->general_point_batches;
  output[4] = owner->general_point_count;
  return 0;
}

using StationaryDenseGridEvaluate = int (*)(void*, const double*, size_t, int, const size_t*,
                                            size_t, double*, double*, char*, size_t);
using StationaryIndexedGridEvaluate = int (*)(void*, const double*, size_t, size_t, const char*,
                                              char*, size_t);
using StationaryGridBorrow = int (*)(void*, generativeqc::dft::GridTaskView*, char*, size_t);
using StationaryGridDensity = int (*)(void*, uint64_t, unsigned, const double**, uint64_t*, char*,
                                      size_t);

/** Submit one admitted FP64 molecular-grid window. The caller leases
 * both owners and passes native grid entry points so a generated runtime never
 * links against a second grid owner. Each borrowed view is consumed on its
 * own producer stream before the next tile reuses that storage. */
static int stationary_geometry_resident_chunk_impl(
    void* pointer, void* grid, const double* points, const double* weights, const double* raw,
    size_t begin, size_t count, size_t tile_points, size_t points_per_atom, unsigned jets,
    int restricted_point, StationaryDenseGridEvaluate dense, StationaryIndexedGridEvaluate indexed,
    StationaryGridBorrow borrow, StationaryGridDensity density, const char* map_identity,
    uint64_t* indexed_work, size_t indexed_work_count, uintptr_t* stream, char* error,
    size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* owner = static_cast<Owner*>(pointer);
  enum Work { visits, square_sum, active_sum, active_min, active_max, empty, partial, work_size };
  const auto admission = guarded(owner, error, size, [&] {
    if (!owner || !grid || !points || !weights || !raw || (!dense && !indexed) || !borrow ||
        !density || !stream || !count || !tile_points || tile_points > owner->points ||
        (jets != 1 && jets != 4) || (restricted_point != 0 && restricted_point != 1) ||
        1 + (count - 1) / tile_points > 4096 ||
        !stationary_grid_span(*owner, begin, count, points_per_atom) ||
        begin + count > SIZE_MAX / (3 * sizeof(double)))
      throw std::invalid_argument("invalid resident stationary grid window");
    if (indexed &&
        (!map_identity || !*map_identity || !indexed_work || indexed_work_count != work_size ||
         begin % tile_points || !owner->aos || count > UINT64_MAX / owner->aos / owner->aos))
      throw std::invalid_argument("invalid indexed stationary grid window");
    check(*owner);
  });
  if (admission) return admission;
  const auto end = begin + count;
  uintptr_t grid_stream = 0;
  uint64_t work_summary[work_size]{};
  work_summary[active_min] = owner->aos;
  for (auto offset = begin; offset < end;) {
    const auto extent = std::min(tile_points, end - offset);
    auto status =
        indexed ? indexed(grid, points + 3 * offset, extent, offset, map_identity, error, size)
                : dense(grid, points + 3 * offset, extent, 1, nullptr, owner->aos, nullptr, nullptr,
                        error, size);
    if (status) return status;
    generativeqc::dft::GridTaskView view;
    status = borrow(grid, &view, error, size);
    if (status) return status;
    const auto current_stream = reinterpret_cast<uintptr_t>(view.stream);
    if (view.version != 1 || view.npoint != extent || view.nao != owner->aos ||
        (!indexed && (view.nactive != view.nao || view.ao_ids)) || !current_stream ||
        (grid_stream && grid_stream != current_stream)) {
      return guarded(owner, error, size, [] {
        throw std::invalid_argument("resident stationary grid produced an incompatible tile");
      });
    }
    grid_stream = current_stream;
    const double* work = nullptr;
    uint64_t flags = 0;
    status = density(grid, view.generation, jets, &work, &flags, error, size);
    if (status) return status;
    status = stationary_geometry_molecular_resident_weights_enqueue_impl(
        pointer, &view, work, offset, points_per_atom, weights + offset, raw + offset,
        restricted_point != 0, view.generation, flags, error, size);
    if (status) return status;
    if (indexed) {
      const uint64_t active = view.nactive;
      work_summary[visits] += extent * active;
      work_summary[square_sum] += extent * active * active;
      work_summary[active_sum] += active;
      work_summary[active_min] = std::min(work_summary[active_min], active);
      work_summary[active_max] = std::max(work_summary[active_max], active);
      work_summary[empty] += active == 0;
      work_summary[partial] += active && active < view.nao;
    }
    offset += extent;
  }
  if (indexed) std::copy_n(work_summary, work_size, indexed_work);
  *stream = grid_stream;
  return 0;
}

int stationary_geometry_resident_chunk_v1(
    void* pointer, void* grid, const double* points, const double* weights, const double* raw,
    size_t begin, size_t count, size_t tile_points, size_t points_per_atom, unsigned jets,
    int restricted_point, StationaryDenseGridEvaluate evaluate, StationaryGridBorrow borrow,
    StationaryGridDensity density, uintptr_t* stream, char* error, size_t size) {
  return stationary_geometry_resident_chunk_impl(pointer, grid, points, weights, raw, begin, count,
                                                 tile_points, points_per_atom, jets,
                                                 restricted_point, evaluate, nullptr, borrow,
                                                 density, nullptr, nullptr, 0, stream, error, size);
}

/** The existing grid owner validates each CSR/bitmask span against the
 * immutable map and derives IDs on device. Only aggregate host metadata is
 * published here; the density proof and AO panel remain same-stream borrows. */
int stationary_geometry_resident_indexed_chunk_v1(
    void* pointer, void* grid, const double* points, const double* weights, const double* raw,
    size_t begin, size_t count, size_t tile_points, size_t points_per_atom, unsigned jets,
    int restricted_point, StationaryIndexedGridEvaluate evaluate, StationaryGridBorrow borrow,
    StationaryGridDensity density, const char* map_identity, uint64_t* work, size_t work_count,
    uintptr_t* stream, char* error, size_t size) {
  return stationary_geometry_resident_chunk_impl(
      pointer, grid, points, weights, raw, begin, count, tile_points, points_per_atom, jets,
      restricted_point, nullptr, evaluate, borrow, density, map_identity, work, work_count, stream,
      error, size);
}

/** Diagnostic arithmetic transport for the phased/composite owner. It borrows
 * the current density proof; neither the symbol nor its counts qualify a model.
 * Point tails retain their strict evaluator, and external nonlocal seeds never
 * enter this consumer. Counts describe enqueued candidate work, not FP32-only
 * point algebra or successful publication before the final drain. */
int stationary_geometry_molecular_resident_weights_fp32_enqueue_v1(
    void* pointer, const generativeqc::dft::GridTaskView* view, const double* work,
    size_t owner_offset, size_t points_per_atom, const double* device_weights,
    const double* device_raw, uint64_t generation, uint64_t binding_flags, char* error,
    size_t size) {
  const int status = stationary_geometry_molecular_resident_weights_enqueue_impl(
      pointer, view, work, owner_offset, points_per_atom, device_weights, device_raw, true,
      generation, binding_flags, error, size, true);
  if (!status && view->npoint) {
    auto& owner = *static_cast<generativeqc_stationary_cuda::Owner*>(pointer);
    ++owner.fp32_geometry_batches;
    owner.fp32_geometry_points += view->npoint;
  }
  return status;
}

int stationary_geometry_precision_metrics_v1(void* pointer, uint64_t* output, size_t count) {
  const auto* owner = static_cast<const generativeqc_stationary_cuda::Owner*>(pointer);
  if (!owner || !output || count != 3) return 1;
  output[0] = stationary_fp32_point_capable;
  output[1] = owner->fp32_geometry_batches;
  output[2] = owner->fp32_geometry_points;
  return 0;
}

int stationary_geometry_molecular_enqueue(void* pointer,
                                          const generativeqc::dft::GridTaskView* view,
                                          const double* work, size_t owner_offset,
                                          size_t points_per_atom, const double* weights,
                                          const double* raw, char* error, size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p || !view || view->version != 1 || !valid_geometry_ao_map(*view, p->aos) ||
        view->npoint > p->points || view->jets < stationary_ao_jets || !view->features || !work ||
        !view->ao || !view->points ||
        !stationary_grid_span(*p, owner_offset, view->npoint, points_per_atom))
      throw std::invalid_argument("invalid implicit-owner geometry task lease");
    check(*p);
    if (!view->npoint) return;
    const size_t geometry_lanes = std::min(p->geometry_lanes, view->npoint);
    p->geometry_peak_lanes = std::max(p->geometry_peak_lanes, geometry_lanes);
    auto stream = view->stream;
    if (p->geometry_pending && p->geometry_stream != stream)
      throw std::invalid_argument("stationary deferred geometry stream changed before drain");
    if (!p->geometry_pending) {
      p->geometry_stream = stream;
      p->geometry_pending = true;
    }
    upload(*p, p->weights, weights, view->npoint, stream);
    upload(*p, p->raw, raw, view->npoint, stream);
    launch_geometry(*p, stream, *view, work, p->ao_atoms, nullptr, owner_offset, points_per_atom,
                    p->centers, p->atoms, p->weights, p->raw, nullptr, 0, 0, geometry_lanes,
                    p->partial, p->scratch, p->center_pairs, p->context.error);
    geometry_reduce<<<blocks(9 * p->atoms, 64), 64, 0, stream>>>(
        p->partial, p->atoms, geometry_lanes, p->sources + 3 * stationary_xc_source * p->atoms,
        p->context.error);
    cuda_check(cudaGetLastError());
    p->launches += 2;
    p->point_count += view->npoint;
    p->pair_visits += view->npoint * p->atoms * (p->atoms - 1);
    p->becke_pair_state_evaluations += p->becke_pair_states(view->npoint);
    if (!p->center_pairs)
      p->center_distance_evaluations += view->npoint * p->atoms * (p->atoms - 1);
    ++p->geometry_batches;
  });
}

int stationary_geometry_enqueue(void* pointer, const generativeqc::dft::GridTaskView* view,
                                const double* work, const int64_t* owners, const double* weights,
                                const double* raw, char* error, size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p || !view || view->version != 1 || !valid_geometry_ao_map(*view, p->aos) ||
        view->npoint > p->points || view->jets < stationary_ao_jets || !view->features || !work ||
        !view->ao || !view->points)
      throw std::invalid_argument("invalid deferred geometry task lease");
    check(*p);
    if (!view->npoint) return;
    const size_t geometry_lanes = std::min(p->geometry_lanes, view->npoint);
    p->geometry_peak_lanes = std::max(p->geometry_peak_lanes, geometry_lanes);
    auto stream = view->stream;
    if (p->geometry_pending && p->geometry_stream != stream)
      throw std::invalid_argument("stationary deferred geometry stream changed before drain");
    if (!p->geometry_pending) {
      p->geometry_stream = stream;
      p->geometry_pending = true;
    }
    // The borrowed task pointers are consumed only by work enqueued here.
    // Later grid tiles reuse the same buffers on the same stream, so CUDA
    // stream order protects their lifetime without a per-tile host fence.
    upload(*p, p->point_atoms, owners, view->npoint, stream);
    upload(*p, p->weights, weights, view->npoint, stream);
    upload(*p, p->raw, raw, view->npoint, stream);
    launch_geometry(*p, stream, *view, work, p->ao_atoms, p->point_atoms, 0, 0, p->centers,
                    p->atoms, p->weights, p->raw, nullptr, 0, 0, geometry_lanes, p->partial,
                    p->scratch, p->center_pairs, p->context.error);
    geometry_reduce<<<blocks(9 * p->atoms, 64), 64, 0, stream>>>(
        p->partial, p->atoms, geometry_lanes, p->sources + 3 * stationary_xc_source * p->atoms,
        p->context.error);
    cuda_check(cudaGetLastError());
    p->launches += 2;
    p->point_count += view->npoint;
    p->pair_visits += view->npoint * p->atoms * (p->atoms - 1);
    p->becke_pair_state_evaluations += p->becke_pair_states(view->npoint);
    if (!p->center_pairs)
      p->center_distance_evaluations += view->npoint * p->atoms * (p->atoms - 1);
    ++p->geometry_batches;
  });
}
int stationary_geometry(void* pointer, const generativeqc::dft::GridTaskView* view,
                        const double* work, const int64_t* owners, const double* weights,
                        const double* raw, char* error, size_t size) {
  return stationary_geometry_external(pointer, view, work, owners, weights, raw, nullptr, error,
                                      size);
}
int stationary_geometry_drain(void* pointer, char* error, size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p) throw std::invalid_argument("invalid stationary owner");
    check(*p);
    drain_geometry(*p);
  });
}
int stationary_finish(void* pointer, double* output, size_t count, char* error, size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p || !output || count != 3 * stationary_source_count * p->atoms)
      throw std::invalid_argument("invalid source output");
    check(*p);
    drain_geometry(*p);
    finished(*p, p->context.stream);
    // Host output is touched only after every device source passed its gate.
    std::vector<double> candidate(count);
    auto d2h_begin = std::chrono::steady_clock::time_point{};
    if (p->profile) d2h_begin = std::chrono::steady_clock::now();
    cuda_check(cudaMemcpy(candidate.data(), p->sources, count * 8, cudaMemcpyDeviceToHost));
    if (p->profile) {
      p->final_d2h_wall_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d2h_begin)
              .count();
    }
    ++p->d2h_calls;
    p->downloads += count * 8;
    for (double v : candidate)
      if (!std::isfinite(v)) throw std::runtime_error("nonfinite gradient");
    std::copy(candidate.begin(), candidate.end(), output);
  });
}
int stationary_finish_span(void* pointer, size_t source_begin, size_t source_count, double* output,
                           size_t count, char* error, size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p || !output || !source_count || source_begin >= stationary_source_count ||
        source_count > stationary_source_count - source_begin ||
        count != 3 * source_count * p->atoms)
      throw std::invalid_argument("invalid source span output");
    check(*p);
    drain_geometry(*p);
    finished(*p, p->context.stream);
    std::vector<double> candidate(count);
    auto d2h_begin = std::chrono::steady_clock::time_point{};
    if (p->profile) d2h_begin = std::chrono::steady_clock::now();
    const auto offset = 3 * source_begin * p->atoms;
    cuda_check(
        cudaMemcpy(candidate.data(), p->sources + offset, count * 8, cudaMemcpyDeviceToHost));
    if (p->profile) {
      p->final_d2h_wall_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d2h_begin)
              .count();
    }
    ++p->d2h_calls;
    p->downloads += count * 8;
    for (double v : candidate)
      if (!std::isfinite(v)) throw std::runtime_error("nonfinite gradient source span");
    std::copy(candidate.begin(), candidate.end(), output);
  });
}
int stationary_finish_reduced(void* pointer, double* output, size_t count, char* error,
                              size_t size) {
  using namespace generativeqc_stationary_cuda;
  auto* p = static_cast<Owner*>(pointer);
  return guarded(p, error, size, [&] {
    if (!p || !output || count != 3 * p->atoms)
      throw std::invalid_argument("invalid reduced output");
    if (!stationary_native_reduction_supported)
      throw std::invalid_argument("stationary source inventory requires external reduction");
    check(*p);
    drain_geometry(*p);
    auto stream = p->context.stream;
#if defined(GENERATIVEQC_NATIVE_SHARED_REDUCTION)
    cuda_check(generativeqc::dft::launch_native_stationary_source_reduction(
        p->sources, p->atoms, stationary_source_count, p->partial, p->context.error, stream));
#else
    source_reduce<<<blocks(3 * p->atoms, 64), 64, 0, stream>>>(p->sources, p->atoms, p->partial,
                                                               p->context.error);
#endif
    ++p->launches;
    finished(*p, stream);
    std::vector<double> candidate(count);
    auto d2h_begin = std::chrono::steady_clock::time_point{};
    if (p->profile) d2h_begin = std::chrono::steady_clock::now();
    cuda_check(cudaMemcpy(candidate.data(), p->partial, count * 8, cudaMemcpyDeviceToHost));
    if (p->profile) {
      p->final_d2h_wall_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d2h_begin)
              .count();
    }
    ++p->d2h_calls;
    p->downloads += count * 8;
    for (double v : candidate)
      if (!std::isfinite(v)) throw std::runtime_error("nonfinite reduced gradient");
    std::copy(candidate.begin(), candidate.end(), output);
  });
}
int stationary_profile_metrics(void* pointer, double* output, size_t count) {
  auto* p = static_cast<generativeqc_stationary_cuda::Owner*>(pointer);
  if (!p || !output || count != 10) return 1;
  const double values[]{p->synchronization_wait_ms, p->setup_transfer_ms,
                        p->setup_validation_ms,     p->primitive_h2d_ms,
                        p->primitive_kernel_ms,     p->primitive_reduction_ms,
                        p->geometry_h2d_ms,         p->geometry_kernel_ms,
                        p->geometry_reduction_ms,   p->final_d2h_wall_ms};
  std::copy(values, values + 10, output);
  return 0;
}
int stationary_metrics(void* pointer, uint64_t* output, size_t count) {
  auto* p = static_cast<generativeqc_stationary_cuda::Owner*>(pointer);
  if (!p || !output || count != 24) return 1;
  const uint64_t values[]{p->bytes,
                          p->uploads,
                          p->downloads,
                          p->launches,
                          p->primitive_count,
                          p->point_count,
                          p->pair_visits,
                          reinterpret_cast<uintptr_t>(p->context.stream),
                          p->task_count,
                          p->task_batches,
                          p->h2d_calls,
                          p->d2h_calls,
                          p->synchronizations,
                          p->geometry_batches,
                          p->geometry_lanes,
                          p->geometry_threads,
                          18 * p->geometry_lanes * p->atoms * sizeof(double),
                          p->geometry_peak_lanes,
                          p->center_geometry_bytes,
                          p->center_distance_evaluations,
                          p->center_geometry_preparations,
                          p->becke_threads_per_point,
                          p->becke_shared_bytes,
                          p->becke_pair_state_evaluations};
  std::copy(values, values + 24, output);
  return 0;
}
void stationary_destroy(void* pointer) {
  auto* p = static_cast<generativeqc_stationary_cuda::Owner*>(pointer);
  if (!p) return;
  int previous = 0;
  const bool have_device = cudaGetDevice(&previous) == cudaSuccess;
  if (cudaSetDevice(p->context.device) == cudaSuccess) {
    if (p->geometry_pending && p->geometry_stream) cudaStreamSynchronize(p->geometry_stream);
    p->geometry_pending = false;
    p->geometry_stream = nullptr;
    if (p->stage0) cudaEventDestroy(p->stage0);
    if (p->stage1) cudaEventDestroy(p->stage1);
    if (p->stage2) cudaEventDestroy(p->stage2);
    if (p->stage3) cudaEventDestroy(p->stage3);
    for (auto event : p->becke_events)
      if (event) cudaEventDestroy(event);
  }
  if (have_device) cudaSetDevice(previous);
  delete p;
}
}
