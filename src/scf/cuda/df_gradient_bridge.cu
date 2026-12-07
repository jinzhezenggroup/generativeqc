#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "generated_df_pair_screening.cuh"
#include "molecule/basis.hpp"
#include "runtime/cuda_architecture.hpp"
#include "runtime/cuda_component_trace.hpp"
#include "runtime/host_component_trace.hpp"
#include "runtime/resource_cuda.cuh"
#include "scf/cuda/df_derivatives.cuh"
#include "scf/cuda/df_jk_kernels.hpp"
#include "scf/cuda/df_metric_kernels.hpp"
#include "scf/cuda/df_metric_shell_derivatives.cuh"
#include "scf/cuda/df_packed_values.hpp"
#include "scf/cuda/df_response_weights.cuh"
#include "scf/cuda/df_runtime.hpp"
#include "scf/cuda/df_shell_derivatives.cuh"
#include "scf/cuda_density_fitting.hpp"
#include "scf/cuda_df_gradient.hpp"
#include "scf/cuda_df_nuclear_sink.hpp"
#include "scf/df_derivative_policy.hpp"
#include "scf/df_response_tile_budget.hpp"
#include "tensor/cuda_runtime.cuh"

namespace generativeqc::scf {
namespace {
/** The six-term owner also selects the larger raised-moment response policy. */
bool high_df_domain(const core::System& orbital, const core::System& auxiliary) {
  for (const auto* system : {&orbital, &auxiliary})
    if (std::any_of(system->shells.begin(), system->shells.end(),
                    [](const auto& shell) { return shell.angular_momentum >= 4; }))
      return true;
  return false;
}

struct CudaFailure {
  cudaError_t status;
};
// Preserve a borrowed producer's native status through the arena's stream drain.
struct RawChargeFailure {
  generativeqc_status status;
};

/** Prepare shell envelopes once, independently of auxiliary panels and weights.
 * Native code owns normalized-basis traversal and storage. The compiler owns
 * the radial envelope and raised/lowered center derivative mathematics.
 */
__global__ void build_df_pair_force_norms(DfShellBasisView view, const double* positions,
                                          std::size_t shells, double* output) {
  const auto index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (index >= shells * (shells + 1) / 2) return;
  auto first = static_cast<std::size_t>((sqrt(8.0 * index + 1) - 1) * .5);
  while (first * (first + 1) / 2 > index) --first;
  while ((first + 1) * (first + 2) / 2 <= index) ++first;
  const auto second = index - first * (first + 1) / 2;
  const auto& b = view.basis;
  const auto* a_power = b.term_angular + view.ao_offsets[first] * view.expansion_terms * 3;
  const auto* b_power = b.term_angular + view.ao_offsets[second] * view.expansion_terms * 3;
  const unsigned la = a_power[0] + a_power[1] + a_power[2];
  const unsigned lb = b_power[0] + b_power[1] + b_power[2];
  double distance2 = 0;
  for (unsigned axis = 0; axis < 3; ++axis) {
    const double delta =
        positions[3 * b.shell_atoms[first] + axis] - positions[3 * b.shell_atoms[second] + axis];
    distance2 += delta * delta;
  }
  const double distance = sqrt(distance2);
  double bound = 0;
  for (auto ia = b.primitive_offsets[first]; ia < b.primitive_offsets[first + 1]; ++ia)
    for (auto ib = b.primitive_offsets[second]; ib < b.primitive_offsets[second + 1]; ++ib) {
      const double coefficient = fabs(b.coefficients[ia] * b.coefficients[ib]);
      // A product underflow must never hide a later large normalization factor.
      if (!coefficient && b.coefficients[ia] && b.coefficients[ib]) {
        bound = HUGE_VAL;
        continue;
      }
      bound += generated_df_screening::radial_pair_derivative_norm(
          la, lb, b.exponents[ia], b.exponents[ib], distance, coefficient);
    }
  output[first * shells + second] = output[second * shells + first] = bound;
}

__global__ void build_df_auxiliary_value_norms(DfShellBasisView view, std::size_t shells,
                                               double* output) {
  const auto shell = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (shell >= shells) return;
  const auto& b = view.basis;
  const auto* power = b.term_angular + view.ao_offsets[shell] * view.expansion_terms * 3;
  const unsigned angular = power[0] + power[1] + power[2];
  double bound = 0;
  for (auto p = b.primitive_offsets[shell]; p < b.primitive_offsets[shell + 1]; ++p)
    bound += generated_df_screening::radial_pair_norm(angular, 0, b.exponents[p], 0, 0,
                                                      fabs(b.coefficients[p]));
  output[shell] = bound;
}
/** Complete metric panels contract each ordered auxiliary shell pair once with
 * top-order Hermite Gaussians. 0 keeps the per-AO pair traversal; an explicit
 * dense rollback (PAIRS=0) or an invalid pair control never reaches it. */
bool metric_shells_selected(const core::System& auxiliary, double range_omega,
                            DfMetricHermiteTable& table) {
  const char* control = std::getenv("GENERATIVEQC_DF_METRIC_DERIVATIVE_SHELLS");
  const std::string_view policy = control ? control : "1";
  if (policy != "0" && policy != "1")
    throw std::invalid_argument("unknown DF metric derivative shells (use 0 or 1)");
  const char* pairs = std::getenv("GENERATIVEQC_DF_METRIC_DERIVATIVE_PAIRS");
  return policy == "1" && (!pairs || std::string_view(pairs) == "1") &&
         std::isfinite(range_omega) && range_omega >= 0.0 &&
         prepare_df_metric_hermite_table(auxiliary, table);
}
void check(cudaError_t status) {
  if (status != cudaSuccess) throw CudaFailure{status};
}
/** Restore thread-local selection only after the arena has drained its stream. */
struct DeviceGuard {
  int previous{};
  DeviceGuard() { check(cudaGetDevice(&previous)); }
  ~DeviceGuard() { (void)cudaSetDevice(previous); }
  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;
};
/** Diagnostic staging only; declare before Arena so queued reads drain first. */
struct PinnedResponseSlice {
  double* data{};
  ~PinnedResponseSlice() {
    if (data) (void)cudaFreeHost(data);
  }
};
/** Two bounded pinned panels, each protected by its last queued H2D read.
 * Declare before Arena: even an exceptional exit drains GPU reads before the
 * host allocation is released. Events mark copies, rather than later response
 * work, so recycling one panel need not drain the entire response stream.
 */
struct PinnedResponsePanels {
  struct Slot {
    cudaEvent_t last_read{};
    std::size_t begin{}, count{};
  } slots[2];
  double* data{};
  std::size_t matrix{}, auxiliary{}, columns{}, stride{}, next{};
  ~PinnedResponsePanels() {
    for (const auto& slot : slots)
      if (slot.last_read) (void)cudaEventDestroy(slot.last_read);
    if (data) (void)cudaFreeHost(data);
  }
  std::size_t initialize(std::size_t pairs, std::size_t naux, std::size_t available) {
    matrix = pairs;
    auxiliary = naux;
    // Offset adjacent column cache sets by one line. An unpadded AO-square
    // stride aliases cache sets for the 192/384 sentinels during the transpose.
    stride = ((matrix + 511) / 512) * 512 + 8;
    columns = std::min({std::size_t{16}, auxiliary, available / sizeof(double) / stride / 2});
    if (!columns) throw std::bad_alloc();
    const auto bytes = 2 * columns * stride * sizeof(double);
    check(cudaMallocHost(reinterpret_cast<void**>(&data), bytes));
    for (auto& slot : slots)
      check(cudaEventCreateWithFlags(&slot.last_read, cudaEventDisableTiming));
    return bytes;
  }
  unsigned prepare(std::size_t p, std::span<const double> raw, cudaStream_t stream,
                   std::size_t nbf) {
    for (unsigned i = 0; i < 2; ++i)
      if (p >= slots[i].begin && p - slots[i].begin < slots[i].count) {
        runtime::cuda_trace::trace_counter("raw_panel_host_cache_hits", 1);
        return i;
      }
    const auto i = static_cast<unsigned>(next++ % 2);
    auto& slot = slots[i];
    if (slot.count) {
      runtime::cuda_trace::TraceRegion reuse("raw_panel_host_reuse_wait", stream);
      check(cudaEventSynchronize(slot.last_read));
      runtime::cuda_trace::trace_counter("raw_panel_event_synchronizations", 1);
    }
    slot.begin = p / columns * columns;
    slot.count = std::min(columns, auxiliary - slot.begin);
    runtime::cuda_trace::TraceRegion gather("raw_panel_host_gather", stream);
    runtime::host_trace::Region host_gather("df_raw_panel_host_gather", nbf);
    auto* output = data + i * columns * stride;
    // Traverse a bounded row group one output column at a time. Contiguous
    // stores avoid cycling through sixteen distant destination pages for
    // every AO pair, while the group's source cache lines stay reusable by
    // the adjacent columns. This changes only byte-copy order, not storage.
    constexpr std::size_t gather_rows = 128;
    for (std::size_t first = 0; first < matrix; first += gather_rows)
      for (std::size_t q = 0; q < slot.count; ++q)
        for (std::size_t ij = first; ij < std::min(matrix, first + gather_rows); ++ij)
          output[q * stride + ij] = raw[ij * auxiliary + slot.begin + q];
    runtime::cuda_trace::trace_counter("raw_panel_host_gather_elements", matrix * slot.count);
    return i;
  }
  const double* column(unsigned slot, std::size_t p) const {
    return data + (slot * columns + p - slots[slot].begin) * stride;
  }
  void record(unsigned slot, cudaStream_t stream) {
    check(cudaEventRecord(slots[slot].last_read, stream));
  }
};
/** Compact metadata independent of Direct quartet queues and derivative tensors. */
struct HostBasis {
  std::vector<std::int32_t> shell_atoms, ao_shells;
  std::vector<std::int64_t> primitive_offsets;
  std::vector<std::uint8_t> term_counts, term_angular;
  std::vector<double> term_coefficients, exponents, coefficients;
};
/** Live heap workspace of one ao_expansions call, separate from packed arrays.
 * Cartesian shells retain one term per AO. The spherical d/f initializer lists
 * overlap their term arrays with the returned copies. Spherical g reserves its
 * AO/term vectors and retains one Cartesian-sized polynomial while filling them.
 */
std::size_t host_basis_expansion_bytes(unsigned angular,
                                       generativeqc_basis_representation representation) {
  if (angular > 5)
    throw std::invalid_argument("generated DF gradient shell exceeds its admitted basis role");
  const auto cartesian = molecule::cartesian_count(angular);
  const auto components = cartesian * sizeof(molecule::CartesianComponent);
  if (representation == GENERATIVEQC_BASIS_CARTESIAN || angular < 2)
    return components +
           cartesian * (sizeof(molecule::AoExpansion) + sizeof(molecule::CartesianExpansionTerm));
  const auto spherical = 2 * angular + 1;
  if (angular < 4)
    return components + spherical * (sizeof(molecule::AoExpansion) +
                                     2 * molecule::kMaximumAoExpansionTerms *
                                         sizeof(molecule::CartesianExpansionTerm));
  return components + cartesian * sizeof(double) +
         spherical * (sizeof(molecule::AoExpansion) + molecule::kMaximumAuxiliaryAoExpansionTerms *
                                                          sizeof(molecule::CartesianExpansionTerm));
}
HostBasis pack(const core::System& system, unsigned maximum_angular = 3,
               std::size_t expansion_terms = molecule::kMaximumAoExpansionTerms) {
  HostBasis h;
  // Admit exact capacities before packing. Geometric growth can temporarily
  // retain both the old and new primitive arrays, exceeding a 2x logical bound
  // even when the final capacities fit that bound.
  const auto aos = molecule::ao_count(system), shells = system.shells.size();
  const auto index_limit = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
  if ((!aos && shells) || aos > index_limit || shells > index_limit || !expansion_terms ||
      aos > h.ao_shells.max_size() || aos > h.term_counts.max_size() ||
      shells > h.shell_atoms.max_size() || shells >= h.primitive_offsets.max_size() ||
      expansion_terms > h.term_coefficients.max_size() ||
      aos > h.term_coefficients.max_size() / expansion_terms ||
      expansion_terms > h.term_angular.max_size() / 3 ||
      aos > h.term_angular.max_size() / 3 / expansion_terms)
    throw std::length_error("DF gradient metadata dimensions exceed host capacity");
  std::size_t primitives = 0;
  for (const auto& shell : system.shells) {
    if (shell.angular_momentum > maximum_angular || shell.atom_index >= system.atoms.size())
      throw std::invalid_argument("generated DF gradient shell exceeds its admitted basis role");
    if (shell.primitives.size() > h.exponents.max_size() - primitives)
      throw std::length_error("DF gradient primitives exceed host capacity");
    primitives += shell.primitives.size();
  }
  h.shell_atoms.reserve(shells);
  h.ao_shells.reserve(aos);
  h.primitive_offsets.reserve(shells + 1);
  h.term_counts.reserve(aos);
  h.term_angular.reserve(3 * expansion_terms * aos);
  h.term_coefficients.reserve(expansion_terms * aos);
  h.exponents.reserve(primitives);
  h.coefficients.reserve(primitives);
  h.primitive_offsets.push_back(0);
  for (const auto& shell : system.shells) {
    const auto si = static_cast<std::int32_t>(h.shell_atoms.size());
    h.shell_atoms.push_back(shell.atom_index);
    for (const auto& p : shell.primitives) {
      h.exponents.push_back(p.exponent);
      h.coefficients.push_back(p.coefficient);
    }
    h.primitive_offsets.push_back(h.exponents.size());
    for (const auto& expansion :
         molecule::ao_expansions(shell.angular_momentum, system.basis_representation)) {
      h.ao_shells.push_back(si);
      if (expansion.size() > expansion_terms)
        throw std::invalid_argument("DF gradient AO expansion exceeds its metadata stride");
      h.term_counts.push_back(expansion.size());
      for (std::size_t term = 0; term < expansion_terms; ++term) {
        if (term < expansion.size()) {
          const auto& item = expansion[term];
          for (auto power : item.component) h.term_angular.push_back(power);
          h.term_coefficients.push_back(
              item.coefficient * molecule::cartesian_component_normalization(item.component));
        } else {
          h.term_angular.insert(h.term_angular.end(), 3, 0);
          h.term_coefficients.push_back(0.0);
        }
      }
    }
  }
  return h;
}
/** The stream is drained before device buffers and host D2H destinations expire. */
struct Arena {
  cudaStream_t stream{};
  bool completed{};
  bool owns_stream{true};
  std::size_t budget;
  DfGradientResources stats;
  std::vector<void*> pointers;
  explicit Arena(std::size_t maximum) : budget(maximum) {}
  ~Arena() {
    if (stream && !completed) (void)cudaStreamSynchronize(stream);
    for (auto p : pointers) (void)runtime::resource_cuda_free(p);
    if (stream && owns_stream) (void)cudaStreamDestroy(stream);
  }
  /** An optional wider device buffer may fall back only on device OOM. */
  void* allocate(std::size_t bytes, bool optional = false) {
    if (bytes > budget - stats.device_bytes) {
      runtime::cuda_trace::trace_counter("response_failed_budget_request_bytes", bytes);
      runtime::cuda_trace::trace_counter("response_failed_retained_device_bytes",
                                         stats.device_bytes);
      throw std::bad_alloc();
    }
    void* p = nullptr;
    bool host_oom = false;
    const auto status = runtime::resource_cuda_malloc(&p, bytes, &host_oom);
    if (status != cudaSuccess) {
      if (optional && status == cudaErrorMemoryAllocation && !host_oom) {
        const auto pending = cudaGetLastError();
        if (pending != cudaErrorMemoryAllocation) check(pending);
        return nullptr;
      }
      // Preserve the failing live set before exceptional cleanup frees it.
      // A declared allowance failure and physical-device pressure need
      // different repairs; both otherwise collapse to the public OOM status.
      runtime::cuda_trace::trace_counter("response_failed_device_request_bytes", bytes);
      runtime::cuda_trace::trace_counter("response_failed_retained_device_bytes",
                                         stats.device_bytes);
      std::size_t free_bytes{}, total_bytes{};
      if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess)
        runtime::cuda_trace::trace_counter("response_failure_free_device_bytes", free_bytes);
      check(status);
    }
    try {
      pointers.push_back(p);
    } catch (...) {
      (void)runtime::resource_cuda_free(p);
      throw;
    }
    stats.device_bytes += bytes;
    return p;
  }
  template <class T>
  const T* upload(const std::vector<T>& data) {
    stats.host_bytes += data.capacity() * sizeof(T);
    if (data.empty()) return nullptr;
    auto* p = static_cast<T*>(allocate(data.size() * sizeof(T)));
    check(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    stats.host_to_device_bytes += data.size() * sizeof(T);
    ++stats.uploads;
    return p;
  }
  DfDerivativeBasisView upload(const HostBasis& b) {
    return {b.ao_shells.size(),          upload(b.shell_atoms), upload(b.ao_shells),
            upload(b.primitive_offsets), upload(b.term_counts), upload(b.term_angular),
            upload(b.term_coefficients), upload(b.exponents),   upload(b.coefficients)};
  }
};

/** Reuse only drained diagnostic storage, admitted before allocation/copy. */
std::span<double> prepare_screening_buffer(std::unique_ptr<double[]>& storage,
                                           std::size_t& capacity, std::size_t count, Arena& arena) {
  if (count > capacity) {
    const auto retained = capacity * sizeof(double);
    if (retained > arena.stats.host_bytes)
      throw std::logic_error("invalid screening storage charge");
    const auto other = arena.stats.host_bytes - retained;
    if (other > arena.budget || count > (arena.budget - other) / sizeof(double))
      throw std::bad_alloc();
    // The previous diagnostic D2H was synchronized before this callback returns.
    // Release it first: growing must not transiently retain two response panels.
    storage.reset();
    capacity = 0;
    arena.stats.host_bytes = other;
    storage = std::make_unique<double[]>(count);
    capacity = count;
    arena.stats.host_bytes += capacity * sizeof(double);
  }
  return {storage.get(), count};
}

/** Optional shell traversal metadata, charged to the response owner's budget.
 * Class lists retain original shell order, so clipping a panel needs only two
 * binary searches per angular class, including panels cutting through a shell.
 */
struct ShellMetadata {
  struct SignatureGroup {
    unsigned angular{};
    std::size_t primitives{}, begin{}, count{};
  };
  std::vector<std::int32_t> ids, signature_ids;
  std::vector<std::int64_t> offsets;
  std::vector<SignatureGroup> signature_groups;
  DfShellBasisView view, signature_view;
  ShellMetadata(const core::System& system, const HostBasis& host, DfDerivativeBasisView basis,
                Arena& arena, bool signatures,
                std::size_t expansion_terms = molecule::kMaximumAoExpansionTerms) {
    view.expansion_terms = signature_view.expansion_terms = expansion_terms;
    offsets.reserve(system.shells.size() + 1);
    for (std::size_t shell = 0; shell < system.shells.size(); ++shell)
      offsets.push_back(std::lower_bound(host.ao_shells.begin(), host.ao_shells.end(), shell) -
                        host.ao_shells.begin());
    offsets.push_back(host.ao_shells.size());
    ids.reserve(system.shells.size());
    if (signatures) signature_ids.reserve(system.shells.size());
    for (unsigned l = 0; l < 5; ++l) {
      view.begin[l] = ids.size();
      for (std::size_t shell = 0; shell < system.shells.size(); ++shell)
        if (system.shells[shell].angular_momentum == l) ids.push_back(shell);
      view.count[l] = ids.size() - view.begin[l];

      if (!signatures) continue;
      // Preserve public shell order within each signature: panel clipping then
      // remains a binary search, including a panel that splits an auxiliary shell.
      std::vector<std::size_t> primitive_counts;
      for (auto shell : std::span(ids).subspan(view.begin[l], view.count[l]))
        primitive_counts.push_back(system.shells[shell].primitives.size());
      std::sort(primitive_counts.begin(), primitive_counts.end());
      primitive_counts.erase(std::unique(primitive_counts.begin(), primitive_counts.end()),
                             primitive_counts.end());
      for (auto primitives : primitive_counts) {
        const auto begin = signature_ids.size();
        for (auto shell : std::span(ids).subspan(view.begin[l], view.count[l]))
          if (system.shells[shell].primitives.size() == primitives) signature_ids.push_back(shell);
        signature_groups.push_back({l, primitives, begin, signature_ids.size() - begin});
      }
    }
    view.basis = basis;
    view.shell_ids = arena.upload(ids);
    view.ao_offsets = arena.upload(offsets);
    signature_view.basis = basis;
    if (signatures) signature_view.shell_ids = arena.upload(signature_ids);
    signature_view.ao_offsets = view.ao_offsets;
    if (arena.stats.host_bytes > arena.budget) throw std::bad_alloc();
  }
  DfShellBasisView panel(std::size_t begin, std::size_t count) const {
    auto result = view;
    for (unsigned l = 0; l < 5; ++l) {
      const auto first = ids.begin() + view.begin[l], end = first + view.count[l];
      const auto low =
          std::partition_point(first, end, [&](auto shell) { return offsets[shell + 1] <= begin; });
      const auto high = std::partition_point(
          low, end, [&](auto shell) { return offsets[shell] < begin + count; });
      result.begin[l] = low - ids.begin();
      result.count[l] = high - low;
    }
    return result;
  }
  DfShellBasisView signature_group(std::size_t group, std::size_t panel_begin = 0,
                                   std::size_t panel_count = 0) const {
    DfShellBasisView result = signature_view;
    const auto& g = signature_groups.at(group);
    result.begin[g.angular] = g.begin;
    result.count[g.angular] = g.count;
    result.primitives = g.primitives;
    if (panel_count) {
      const auto first = signature_ids.begin() + g.begin, end = first + g.count;
      const auto low = std::partition_point(
          first, end, [&](auto shell) { return offsets[shell + 1] <= panel_begin; });
      const auto high = std::partition_point(
          low, end, [&](auto shell) { return offsets[shell] < panel_begin + panel_count; });
      result.begin[g.angular] = low - signature_ids.begin();
      result.count[g.angular] = high - low;
    }
    return result;
  }
};
/** Intrusive #437 diagnostic: histogram the exact folded public response weights
 * seen by each shell class without changing the derivative kernel. The D2H copy
 * and host traversal are enabled only by GENERATIVEQC_DF_SCREENING_FEATURES=1.
 */
inline constexpr std::array<double, 10> kDfWeightMagnitudeEdges{1e-18, 1e-16, 1e-14, 1e-12, 1e-10,
                                                                1e-8,  1e-6,  1e-4,  1e-2,  1.0};
inline constexpr unsigned kDfWeightMagnitudeBins = kDfWeightMagnitudeEdges.size() + 2;

unsigned df_weight_magnitude_bin(double value) {
  if (value == 0.0) return 0;
  const auto magnitude = std::abs(value);
  if (!std::isfinite(magnitude))
    throw std::runtime_error("nonfinite DF response weight in screening diagnostic");
  unsigned bin = 1;
  while (bin <= kDfWeightMagnitudeEdges.size() && magnitude >= kDfWeightMagnitudeEdges[bin - 1])
    ++bin;
  return bin;
}

void trace_df_weight_histogram(const ShellMetadata& orbital, const ShellMetadata& auxiliary,
                               std::size_t panel_begin, std::size_t panel_count, std::size_t nbf,
                               std::span<const double> weights, DfDerivativePairs pairs,
                               bool full_domain) {
  constexpr unsigned classes = 80;
  std::array<std::array<unsigned long long, kDfWeightMagnitudeBins>, classes> histograms{};
  std::array<unsigned long long, classes> samples{}, loads{};
  const auto packed_stride = nbf * (nbf + 1) / 2;
  const auto stride = pairs == DfDerivativePairs::packed ? packed_stride : nbf * nbf;
  if (weights.size() != panel_count * stride)
    throw std::invalid_argument("DF screening histogram weight shape mismatch");

  for (unsigned a = 0; a < 4; ++a)
    for (unsigned b = 0; b < 4; ++b) {
      if (pairs != DfDerivativePairs::full && a < b) continue;
      for (unsigned c = 0; c < 5; ++c) {
        if (!full_domain && (a > 1 || b > 1 || c > 1 || a + b + c == 0)) continue;
        const auto class_index = 20 * a + 5 * b + c;
        const auto a_begin = orbital.view.begin[a], a_end = a_begin + orbital.view.count[a];
        const auto b_begin = orbital.view.begin[b], b_end = b_begin + orbital.view.count[b];
        const auto c_begin = auxiliary.view.begin[c], c_end = c_begin + auxiliary.view.count[c];
        for (auto ia = a_begin; ia < a_end; ++ia) {
          const auto sa = static_cast<std::size_t>(orbital.ids[ia]);
          for (auto ib = b_begin; ib < b_end; ++ib) {
            if (pairs != DfDerivativePairs::full && a == b && ib > ia) continue;
            const auto sb = static_cast<std::size_t>(orbital.ids[ib]);
            for (auto ic = c_begin; ic < c_end; ++ic) {
              const auto sc = static_cast<std::size_t>(auxiliary.ids[ic]);
              const auto ci_begin = std::max<std::size_t>(auxiliary.offsets[sc], panel_begin);
              const auto ci_end =
                  std::min<std::size_t>(auxiliary.offsets[sc + 1], panel_begin + panel_count);
              if (ci_begin >= ci_end) continue;
              for (auto ai = static_cast<std::size_t>(orbital.offsets[sa]);
                   ai < static_cast<std::size_t>(orbital.offsets[sa + 1]); ++ai)
                for (auto bi = static_cast<std::size_t>(orbital.offsets[sb]);
                     bi < static_cast<std::size_t>(orbital.offsets[sb + 1]); ++bi) {
                  if (pairs == DfDerivativePairs::packed && sa == sb && ai < bi) continue;
                  for (auto ci = ci_begin; ci < ci_end; ++ci) {
                    double weight = 0;
                    if (pairs == DfDerivativePairs::packed) {
                      const auto hi = std::max(ai, bi), lo = std::min(ai, bi);
                      weight = weights[(ci - panel_begin) * packed_stride + hi * (hi + 1) / 2 + lo];
                      ++loads[class_index];
                    } else {
                      const auto offset = (ci - panel_begin) * nbf * nbf;
                      weight = weights[offset + ai * nbf + bi];
                      ++loads[class_index];
                      if (pairs == DfDerivativePairs::symmetric && sa != sb) {
                        weight += weights[offset + bi * nbf + ai];
                        ++loads[class_index];
                      }
                    }
                    ++samples[class_index];
                    ++histograms[class_index][df_weight_magnitude_bin(weight)];
                  }
                }
            }
          }
        }
      }
    }

  runtime::cuda_trace::trace_maximum("screening_weight_histogram_version", 1);
  runtime::cuda_trace::trace_maximum("screening_weight_histogram_bin_count",
                                     kDfWeightMagnitudeBins);
  for (unsigned a = 0; a < 4; ++a)
    for (unsigned b = 0; b < 4; ++b)
      for (unsigned c = 0; c < 5; ++c) {
        const auto class_index = 20 * a + 5 * b + c;
        if (!samples[class_index]) continue;
        char name[128];
        std::snprintf(name, sizeof(name), "shell_%u%u%u_weight_effective_samples", a, b, c);
        runtime::cuda_trace::trace_counter(name, samples[class_index]);
        std::snprintf(name, sizeof(name), "shell_%u%u%u_weight_underlying_loads", a, b, c);
        runtime::cuda_trace::trace_counter(name, loads[class_index]);
        for (unsigned bin = 0; bin < kDfWeightMagnitudeBins; ++bin) {
          std::snprintf(name, sizeof(name), "shell_%u%u%u_weight_magnitude_bin_%02u", a, b, c, bin);
          runtime::cuda_trace::trace_counter(name, histograms[class_index][bin]);
        }
      }
}
}  // namespace
/** Borrowed-stream lifetime is independent of caller-owned response buffers. */
struct CudaDfNuclearSink::Impl {
  int device;
  std::size_t host_bound{}, numeric_bytes{}, expansion_terms{};
  bool closed{};
  std::vector<double> result;
  // Arena dies first, draining any outstanding D2H into result on exceptions.
  std::unique_ptr<Arena> arena;
  DfDerivativeBasisView orbital, auxiliary;
  const double* positions{};
  double* output{};
  explicit Impl(int selected) : device(selected) {}
  ~Impl() {
    int previous = device;
    (void)cudaGetDevice(&previous);
    (void)cudaSetDevice(device);
    arena.reset();
    (void)cudaSetDevice(previous);
  }
};

CudaDfNuclearSink::CudaDfNuclearSink(int device, const core::System& orbital,
                                     const core::System& auxiliary, std::size_t maximum_bytes) {
  const auto n = molecule::ao_count(orbital), q = molecule::ao_count(auxiliary),
             atoms = orbital.atoms.size();
  const auto limit = std::numeric_limits<std::size_t>::max() / sizeof(double);
  const auto index_limit = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
  if (device < 0 || !maximum_bytes || !n || !q || !atoms || n > index_limit || q > index_limit ||
      atoms > index_limit / 3 || atoms != auxiliary.atoms.size() || n > limit / n ||
      q > limit / q || n * n > limit / q)
    throw std::invalid_argument("invalid DF nuclear sink dimensions/budget");
  for (std::size_t atom = 0; atom < atoms; ++atom)
    if (orbital.atoms[atom].position != auxiliary.atoms[atom].position)
      throw std::invalid_argument("DF nuclear sink requires matching physical atom coordinates");
  const auto terms = high_df_domain(orbital, auxiliary)
                         ? molecule::kMaximumAuxiliaryAoExpansionTerms
                         : molecule::kMaximumAoExpansionTerms;
  long double primitives = 0;
  std::size_t expansion_workspace = 0;
  for (const auto* system : {&orbital, &auxiliary})
    for (const auto& shell : system->shells) {
      primitives += shell.primitives.size();
      expansion_workspace = std::max(
          expansion_workspace,
          host_basis_expansion_bytes(shell.angular_momentum, system->basis_representation));
    }
  const long double per_ao = sizeof(std::int32_t) + sizeof(std::uint8_t) +
                             terms * (3 * sizeof(std::uint8_t) + sizeof(double));
  // Eight metadata arrays per basis, positions and output. Reserve this table
  // once so its growth cannot overlap the admitted host metadata allocation.
  constexpr std::size_t device_allocations = 18;
  // pack() reserves exact output sizes; only one shell's expansion workspace
  // overlaps those arrays. Positions/result and the pointer table remain live
  // while device uploads allocate, so all are admitted together.
  const long double host_bound = per_ao * (n + q) + 2 * sizeof(double) * primitives +
                                 (sizeof(std::int32_t) + sizeof(std::int64_t)) *
                                     (orbital.shells.size() + auxiliary.shells.size()) +
                                 6 * sizeof(double) * atoms + 2 * sizeof(std::int64_t) +
                                 expansion_workspace + device_allocations * sizeof(void*);
  if (host_bound >= maximum_bytes)
    throw std::length_error("DF nuclear sink metadata exceeds complete numeric budget");
  auto state = std::make_unique<Impl>(device);
  state->host_bound = static_cast<std::size_t>(host_bound);
  state->expansion_terms = terms;
  // Reserve the complete host setup bound before packing or device allocation.
  // This bounds their overlap, rather than checking two separate maxima.
  state->arena = std::make_unique<Arena>(maximum_bytes - state->host_bound);
  auto& arena = *state->arena;
  arena.pointers.reserve(device_allocations);
  arena.stats.host_bytes += arena.pointers.capacity() * sizeof(void*);
  try {
    DeviceGuard restore;
    check(cudaSetDevice(device));
    check(cudaStreamCreateWithFlags(&arena.stream, cudaStreamNonBlocking));
    const auto host_o = pack(orbital, 4, terms), host_x = pack(auxiliary, 5, terms);
    std::vector<double> positions(3 * atoms);
    state->result.resize(positions.size());
    for (std::size_t atom = 0; atom < atoms; ++atom)
      std::copy(orbital.atoms[atom].position.begin(), orbital.atoms[atom].position.end(),
                positions.begin() + 3 * atom);
    state->orbital = arena.upload(host_o);
    state->auxiliary = arena.upload(host_x);
    state->positions = arena.upload(positions);
    arena.stats.host_bytes += state->result.capacity() * sizeof(double);
    if (arena.stats.host_bytes > state->host_bound) throw std::bad_alloc();
    state->output = static_cast<double*>(arena.allocate(positions.size() * sizeof(double)));
    // Synchronous setup leaves no metadata dependency on the producer stream,
    // which is intentionally not borrowed until the first response callback.
    check(cudaMemsetAsync(state->output, 0, positions.size() * sizeof(double), arena.stream));
    check(cudaStreamSynchronize(arena.stream));
    ++arena.stats.stream_synchronizations;
    check(cudaStreamDestroy(arena.stream));
    arena.stream = nullptr;
    arena.owns_stream = false;
    state->numeric_bytes = state->host_bound + arena.stats.device_bytes;
  } catch (const CudaFailure& error) {
    throw std::runtime_error(std::string("DF nuclear sink CUDA setup: ") +
                             cudaGetErrorString(error.status));
  }
  implementation_ = std::move(state);
}

CudaDfNuclearSink::~CudaDfNuclearSink() = default;

void CudaDfNuclearSink::consume(unsigned kind, runtime::StridedRange range, const double* weights,
                                std::size_t count, void* producer_stream) {
  auto& state = *implementation_;
  auto& arena = *state.arena;
  if (state.closed) throw std::logic_error("DF nuclear sink is already closed");
  try {
    const auto stream = reinterpret_cast<cudaStream_t>(producer_stream);
    if (!stream || (arena.stream && arena.stream != stream))
      throw std::invalid_argument("DF nuclear sink producer stream changed");
    if (count > (std::numeric_limits<std::size_t>::max() - arena.stats.device_response_bytes) /
                    sizeof(double))
      throw std::length_error("DF nuclear sink response work count overflows");
    DeviceGuard restore;
    check(cudaSetDevice(state.device));
    arena.stream = stream;
    check(launch_df_derivative_tile(state.orbital, state.auxiliary, state.positions, kind, range,
                                    count, weights, 0, state.output, stream, 0, 0, 1, false,
                                    state.expansion_terms));
    arena.stats.device_response_bytes += count * sizeof(double);
    arena.stats.weight_tile_elements = std::max(arena.stats.weight_tile_elements, count);
    ++arena.stats.tiles;
    arena.stats.device_response = true;
  } catch (const CudaFailure& error) {
    state.closed = true;
    throw std::runtime_error(std::string("DF nuclear sink CUDA consume: ") +
                             cudaGetErrorString(error.status));
  } catch (...) {
    state.closed = true;
    throw;
  }
}

std::vector<double> CudaDfNuclearSink::finish() {
  auto& state = *implementation_;
  auto& arena = *state.arena;
  if (state.closed || !arena.stream) throw std::logic_error("DF nuclear sink cannot publish");
  state.closed = true;
  try {
    DeviceGuard restore;
    check(cudaSetDevice(state.device));
    check(cudaMemcpyAsync(state.result.data(), state.output, state.result.size() * sizeof(double),
                          cudaMemcpyDeviceToHost, arena.stream));
    check(cudaStreamSynchronize(arena.stream));
    arena.completed = true;
    arena.stats.device_to_host_bytes = state.result.size() * sizeof(double);
    ++arena.stats.stream_synchronizations;
    if (!std::all_of(state.result.begin(), state.result.end(),
                     [](double x) { return std::isfinite(x); }))
      throw std::runtime_error("nonfinite DF nuclear sink result");
    return std::move(state.result);
  } catch (const CudaFailure& error) {
    throw std::runtime_error(std::string("DF nuclear sink CUDA finish: ") +
                             cudaGetErrorString(error.status));
  }
}

std::size_t CudaDfNuclearSink::numeric_capacity_bytes() const noexcept {
  return implementation_->numeric_bytes;
}
DfGradientResources CudaDfNuclearSink::resources() const noexcept {
  return implementation_->arena->stats;
}

generativeqc_status execute_cuda_df_gradient(
    int device, const core::System& orbital, const core::System& auxiliary,
    std::span<const double> bar_a, std::span<const double> bar_m, unsigned schedule,
    std::size_t maximum_bytes, std::size_t maximum_tile_elements, std::vector<double>& gradient,
    std::string& detail, DfGradientResources* resources) {
  detail.clear();
  if (resources) *resources = {};
  const auto n = molecule::ao_count(orbital), a = molecule::ao_count(auxiliary),
             atoms = orbital.atoms.size();
  const auto maximum = std::numeric_limits<std::size_t>::max() / sizeof(double);
  const auto index_limit = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
  if (device < 0 || schedule > 1 || !maximum_bytes || !n || !a || !atoms || n > index_limit ||
      a > index_limit || atoms > index_limit / 3 || n > maximum / n || a > maximum / a ||
      n * n > maximum / a || atoms != auxiliary.atoms.size()) {
    detail = "invalid generated DF gradient dimensions or budget";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  for (std::size_t i = 0; i < atoms; ++i)
    if (orbital.atoms[i].position != auxiliary.atoms[i].position) {
      detail = "DF orbital/auxiliary bases must share physical atom coordinates";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
  if ((!bar_a.empty() && bar_a.size() != n * n * a) || (!bar_m.empty() && bar_m.size() != a * a)) {
    detail = "DF response weights require full A[mu,nu,P] and M[P,Q] layouts";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  for (auto weights : {bar_a, bar_m})
    if (!std::all_of(weights.begin(), weights.end(), [](double x) { return std::isfinite(x); })) {
      detail = "DF response weights must be finite";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
  const auto expansion_terms = high_df_domain(orbital, auxiliary)
                                   ? molecule::kMaximumAuxiliaryAoExpansionTerms
                                   : molecule::kMaximumAoExpansionTerms;
  long double primitives = 0;
  for (const auto* system : {&orbital, &auxiliary})
    for (const auto& shell : system->shells) primitives += shell.primitives.size();
  // Conservative geometric-capacity bound before creating any metadata vectors.
  const long double per_ao = 2 * sizeof(std::int32_t) + sizeof(std::int64_t) +
                             sizeof(std::uint8_t) +
                             expansion_terms * (3 * sizeof(std::uint8_t) + sizeof(double));
  const long double host_bound = 2 * (per_ao * (n + a) + 2 * sizeof(double) * primitives +
                                      6 * sizeof(double) * atoms + 2 * sizeof(std::int64_t));
  if (host_bound > maximum_bytes) {
    detail = "generated DF host staging exceeds maximum_bytes";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  }
  try {
    const auto host_o = pack(orbital, 4, expansion_terms),
               host_a = pack(auxiliary, 5, expansion_terms);
    std::vector<double> positions(3 * atoms), result(3 * atoms);
    for (std::size_t atom = 0; atom < atoms; ++atom)
      std::copy(orbital.atoms[atom].position.begin(), orbital.atoms[atom].position.end(),
                positions.begin() + 3 * atom);
    DeviceGuard device_guard;
    check(cudaSetDevice(device));
    Arena arena(maximum_bytes);
    check(cudaStreamCreateWithFlags(&arena.stream, cudaStreamNonBlocking));
    const auto o = arena.upload(host_o), x = arena.upload(host_a);
    DfMetricHermiteTable metric_table;
    std::unique_ptr<ShellMetadata> metric_shells;
    if (!bar_m.empty() && metric_shells_selected(auxiliary, 0.0, metric_table))
      metric_shells =
          std::make_unique<ShellMetadata>(auxiliary, host_a, x, arena, false, expansion_terms);
    const auto* r = arena.upload(positions);
    auto* output = static_cast<double*>(arena.allocate(result.size() * sizeof(double)));
    arena.stats.host_bytes += result.capacity() * sizeof(double);
    // Validate retained capacities as well as the geometric preflight bound;
    // vector growth policies must never permit a successful over-budget call.
    if (arena.stats.host_bytes > maximum_bytes) throw std::bad_alloc();
    check(cudaMemsetAsync(output, 0, result.size() * sizeof(double), arena.stream));
    const auto available = (maximum_bytes - arena.stats.device_bytes) / sizeof(double);
    const auto requested = maximum_tile_elements ? maximum_tile_elements : 65536U;
    const auto streaming_tile =
        std::min({available, requested, std::max(bar_a.size(), bar_m.size())});
    if ((!bar_a.empty() || !bar_m.empty()) && !streaming_tile) throw std::bad_alloc();
    // Only a complete metric can use the shell contraction. Give that route
    // the remaining device allowance without widening the three-center or
    // serial launches, and retain the bounded path if the allocation is refused.
    double* weights = nullptr;
    auto metric_tile = streaming_tile;
    if (!maximum_tile_elements && !schedule && metric_shells && bar_m.size() > streaming_tile &&
        bar_m.size() <= available) {
      weights = static_cast<double*>(arena.allocate(bar_m.size() * sizeof(double), true));
      if (weights) metric_tile = bar_m.size();
    }
    if (!weights && streaming_tile)
      weights = static_cast<double*>(arena.allocate(streaming_tile * sizeof(double)));
    arena.stats.weight_tile_elements = metric_tile;
    for (unsigned kind = 0; kind < 2; ++kind) {
      const auto source = kind ? bar_m : bar_a;
      const auto tile = kind ? metric_tile : streaming_tile;
      for (std::size_t begin = 0; begin < source.size(); begin += tile) {
        const auto count = std::min(tile, source.size() - begin);
        check(cudaMemcpyAsync(weights, source.data() + begin, count * sizeof(double),
                              cudaMemcpyHostToDevice, arena.stream));
        arena.stats.host_to_device_bytes += count * sizeof(double);
        arena.stats.response_host_to_device_bytes += count * sizeof(double);
        ++arena.stats.uploads;
        if (kind == 1 && metric_shells && !schedule && !begin && count == a * a)
          check(launch_df_metric_shell_derivative(metric_shells->view, metric_table, r, weights,
                                                  output, arena.stream));
        else
          check(launch_df_derivative_tile(o, x, r, kind, {begin, 1, 1, 1}, count, weights, schedule,
                                          output, arena.stream, 0, 0, 1, false, expansion_terms));
        ++arena.stats.tiles;
      }
    }
    check(cudaMemcpyAsync(result.data(), output, result.size() * sizeof(double),
                          cudaMemcpyDeviceToHost, arena.stream));
    arena.stats.device_to_host_bytes = result.size() * sizeof(double);
    check(cudaStreamSynchronize(arena.stream));
    arena.completed = true;
    arena.stats.stream_synchronizations = 1;
    if (!std::all_of(result.begin(), result.end(), [](double x) { return std::isfinite(x); })) {
      detail = "nonfinite generated DF gradient";
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    }
    gradient.swap(result);
    if (resources) *resources = arena.stats;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const CudaFailure& error) {
    detail = std::string("generated DF CUDA failure: ") + cudaGetErrorString(error.status);
    return error.status == cudaErrorMemoryAllocation ? GENERATIVEQC_STATUS_OUT_OF_MEMORY
                                                     : GENERATIVEQC_STATUS_CUDA_ERROR;
  } catch (const std::bad_alloc&) {
    detail = "generated DF gradient exceeded its allocation budget";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (const std::invalid_argument& error) {
    detail = error.what();
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
}

generativeqc_status execute_cuda_df_gradient_tile(
    int device, const core::System& orbital, const core::System& auxiliary, unsigned kind,
    runtime::StridedRange range, std::span<const double> weights, unsigned schedule,
    std::size_t maximum_bytes, std::vector<double>& gradient, std::string& detail,
    DfGradientResources* resources) {
  detail.clear();
  if (resources) *resources = {};
  const auto n = molecule::ao_count(orbital), a = molecule::ao_count(auxiliary),
             atoms = orbital.atoms.size();
  const auto index_limit = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
  const auto element_limit = std::numeric_limits<std::size_t>::max() / sizeof(double);
  if (device < 0 || kind > 1 || schedule > 1 || !maximum_bytes || weights.empty() || !n || !a ||
      !atoms || n > index_limit || a > index_limit || atoms > index_limit / 3 ||
      atoms != auxiliary.atoms.size() || !range.row_length || !range.row_stride ||
      !range.column_stride || n > element_limit / n || a > element_limit / a ||
      n * n > element_limit / a || weights.size() > element_limit)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  for (std::size_t atom = 0; atom < atoms; ++atom)
    if (orbital.atoms[atom].position != auxiliary.atoms[atom].position) {
      detail = "DF orbital/auxiliary bases must share physical atom coordinates";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
  if (!std::all_of(weights.begin(), weights.end(),
                   [](double value) { return std::isfinite(value); })) {
    detail = "DF response weight tile must be finite";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const auto maximum = std::numeric_limits<std::size_t>::max();
  const auto row = (weights.size() - 1) / range.row_length;
  const auto column = (weights.size() - 1) % range.row_length;
  if (row > maximum / range.row_stride || column > maximum / range.column_stride ||
      range.offset > maximum - row * range.row_stride ||
      range.offset + row * range.row_stride > maximum - column * range.column_stride) {
    detail = "DF response weight tile range overflows size_t";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const auto last = range.index(weights.size() - 1);
  const auto total = kind ? a * a : n * n * a;
  if (last >= total) {
    detail = "DF response weight tile exceeds its full tensor";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const auto expansion_terms = high_df_domain(orbital, auxiliary)
                                   ? molecule::kMaximumAuxiliaryAoExpansionTerms
                                   : molecule::kMaximumAoExpansionTerms;
  long double primitives = 0;
  for (const auto* system : {&orbital, &auxiliary})
    for (const auto& shell : system->shells) primitives += shell.primitives.size();
  const long double per_ao = 2 * sizeof(std::int32_t) + sizeof(std::int64_t) +
                             sizeof(std::uint8_t) +
                             expansion_terms * (3 * sizeof(std::uint8_t) + sizeof(double));
  const long double host_bound = 2 * (per_ao * (n + a) + 2 * sizeof(double) * primitives +
                                      6 * sizeof(double) * atoms + 2 * sizeof(std::int64_t));
  if (host_bound > maximum_bytes) {
    detail = "generated DF tile host staging exceeds maximum_bytes";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  }
  try {
    const auto host_o = pack(orbital, 4, expansion_terms),
               host_a = pack(auxiliary, 5, expansion_terms);
    std::vector<double> positions(3 * atoms), result(3 * atoms);
    for (std::size_t atom = 0; atom < atoms; ++atom)
      std::copy(orbital.atoms[atom].position.begin(), orbital.atoms[atom].position.end(),
                positions.begin() + 3 * atom);
    DeviceGuard device_guard;
    check(cudaSetDevice(device));
    Arena arena(maximum_bytes);
    check(cudaStreamCreateWithFlags(&arena.stream, cudaStreamNonBlocking));
    const auto o = arena.upload(host_o), x = arena.upload(host_a);
    const auto* r = arena.upload(positions);
    auto* output = static_cast<double*>(arena.allocate(result.size() * sizeof(double)));
    arena.stats.host_bytes += result.capacity() * sizeof(double);
    if (arena.stats.host_bytes > maximum_bytes) throw std::bad_alloc();
    check(cudaMemsetAsync(output, 0, result.size() * sizeof(double), arena.stream));
    auto* device_weights = static_cast<double*>(arena.allocate(weights.size() * sizeof(double)));
    check(cudaMemcpyAsync(device_weights, weights.data(), weights.size() * sizeof(double),
                          cudaMemcpyHostToDevice, arena.stream));
    arena.stats.host_to_device_bytes += weights.size() * sizeof(double);
    arena.stats.response_host_to_device_bytes += weights.size() * sizeof(double);
    arena.stats.weight_tile_elements = weights.size();
    arena.stats.uploads += 1;
    check(launch_df_derivative_tile(o, x, r, kind, range, weights.size(), device_weights, schedule,
                                    output, arena.stream, 0, 0, 1, false, expansion_terms));
    arena.stats.tiles = 1;
    check(cudaMemcpyAsync(result.data(), output, result.size() * sizeof(double),
                          cudaMemcpyDeviceToHost, arena.stream));
    arena.stats.device_to_host_bytes = result.size() * sizeof(double);
    check(cudaStreamSynchronize(arena.stream));
    arena.completed = true;
    arena.stats.stream_synchronizations = 1;
    if (!std::all_of(result.begin(), result.end(),
                     [](double value) { return std::isfinite(value); })) {
      detail = "nonfinite generated DF tile gradient";
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    }
    gradient.swap(result);
    if (resources) *resources = arena.stats;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const CudaFailure& error) {
    detail = std::string("generated DF tile CUDA failure: ") + cudaGetErrorString(error.status);
    return error.status == cudaErrorMemoryAllocation ? GENERATIVEQC_STATUS_OUT_OF_MEMORY
                                                     : GENERATIVEQC_STATUS_CUDA_ERROR;
  } catch (const std::bad_alloc&) {
    detail = "generated DF tile gradient exceeded its allocation budget";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (const std::invalid_argument& error) {
    detail = error.what();
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
}

generativeqc_status execute_cuda_df_hf_gradient(
    int device, void* stream_handle, CudaDensityFittingIntegralSource* source,
    std::size_t source_index, const core::System& orbital, const core::System& auxiliary,
    std::span<const double> raw_a, const std::vector<double>& metric,
    const std::vector<double>& inverse, std::span<const DensityFittingDensityResponse> terms,
    double relative_threshold, unsigned schedule, std::size_t maximum_bytes,
    std::size_t maximum_auxiliary_tile, std::vector<double>& gradient, std::string& detail,
    DfGradientResources* resources, const CudaDfMetricView* device_metric, void* blas_handle,
    const CudaDfResponseBuffers* borrowed, const CudaDfPackedRawTensorView* packed_raw,
    const CudaDfWhitenedTensorView* whitened, const CudaDfOccupiedResponseView* occupied,
    const CudaDfBorrowedResponseDensity* borrowed_density, bool mixed_shell,
    const CudaDfRawChargeView* raw_charge, const CudaDfResidentForceRequest* resident_force) {
  const double range_omega = cuda_density_fitting_integral_source_range_omega(source);
  detail.clear();
  // Validate even when the selected execution path retains strict evaluation.
  double target = 0;
  const char* screen_control = std::getenv("GENERATIVEQC_DF_FORCE_SCREEN_ABS");
  if (screen_control && std::string_view(screen_control) != "off") {
    char* end = nullptr;
    target = std::strtod(screen_control, &end);
    if (end == screen_control || *end || !std::isfinite(target) || target < 0) {
      detail = "GENERATIVEQC_DF_FORCE_SCREEN_ABS requires off or a finite nonnegative force budget";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
  }
  double shell_target = 0;
  const char* shell_screen_control = std::getenv("GENERATIVEQC_DF_SHELL_SCREEN_ABS");
  if (shell_screen_control && std::string_view(shell_screen_control) != "off") {
    char* end = nullptr;
    shell_target = std::strtod(shell_screen_control, &end);
    if (end == shell_screen_control || *end || !std::isfinite(shell_target) || shell_target < 0) {
      detail = "GENERATIVEQC_DF_SHELL_SCREEN_ABS requires off or a finite nonnegative force budget";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
  }

  if (resources) *resources = {};
  const auto n = molecule::ao_count(orbital), a = molecule::ao_count(auxiliary),
             atoms = orbital.atoms.size();
  const auto maximum = std::numeric_limits<std::size_t>::max() / sizeof(double);
  const auto index_limit = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
  if (n > index_limit || a > index_limit || atoms > index_limit / 3 || device < 0 ||
      !stream_handle || schedule > 1 || !maximum_bytes || !n || !a || !atoms || n > maximum / n ||
      a > maximum / a || n * n > maximum / a || atoms > maximum / 3 ||
      atoms != auxiliary.atoms.size() || (source && !device_metric) ||
      (!source && !packed_raw && raw_a.size() != n * n * a) ||
      (device_metric && (!blas_handle || n * n > index_limit)) ||
      (device_metric ? (!device_metric->inverse_square_root || !device_metric->eigenvectors ||
                        !device_metric->eigenvalues)
                     : (metric.size() != a * a || inverse.size() != a * a)) ||
      terms.empty() || !std::isfinite(relative_threshold) || relative_threshold <= 0 ||
      relative_threshold >= 1) {
    detail = "invalid generated DF-HF response dimensions or budget";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (resident_force &&
      (!source || !device_metric || resident_force->device_id != device ||
       resident_force->stream != stream_handle || resident_force->matrix_elements != n * n ||
       !resident_force->consume || terms.size() > 2 || !resident_force->densities[0] ||
       (terms.size() == 2 && !resident_force->densities[1]))) {
    detail = "native DF response has an incompatible resident density/output lease";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (raw_charge &&
      (!source || !device_metric || !device_metric->full_rank || !raw_charge->context ||
       !raw_charge->submit || raw_charge->device_id != device ||
       raw_charge->stream != stream_handle || raw_charge->nbf != n || raw_charge->naux != a ||
       !raw_charge->device_bytes || !raw_charge->owner_identity ||
       raw_charge->owner_identity != device_metric->owner_identity ||
       ((raw_charge->derivative || raw_charge->metric_derivative) &&
        raw_charge->natom != orbital.atoms.size()) ||
       !std::all_of(terms.begin(), terms.end(),
                    [](const auto& term) { return term.exchange_coefficient == 0; }))) {
    detail = "borrowed raw charge differs from the full-rank Coulomb source/metric owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (borrowed_density &&
      (!device_metric || !*borrowed_density || borrowed_density->device_id != device ||
       borrowed_density->stream != stream_handle || borrowed_density->matrix_elements != n * n ||
       terms.size() != 1 || terms[0].density.size() != n * n ||
       terms[0].coulomb_coefficient == 0.0 || terms[0].exchange_coefficient != 0.0)) {
    detail = "borrowed DF response density is incompatible with the Coulomb response";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const auto metric_matches = [&](const CudaDfMetricView& view) {
    return device_metric && view.inverse_square_root == device_metric->inverse_square_root &&
           view.eigenvectors == device_metric->eigenvectors &&
           view.eigenvalues == device_metric->eigenvalues &&
           view.relative_threshold == device_metric->relative_threshold &&
           view.full_rank == device_metric->full_rank &&
           view.owner_identity == device_metric->owner_identity;
  };
  const bool spectral_occupied = occupied && device_metric && !device_metric->full_rank &&
                                 terms.size() == 1 && terms[0].coulomb_coefficient == 0.0 &&
                                 terms[0].exchange_coefficient != 0.0 &&
                                 occupied->factors[0].rank && !whitened;
  if (occupied) {
    if (!device_metric || (!device_metric->full_rank && !spectral_occupied) ||
        !occupied->owner_identity || occupied->owner_identity != device_metric->owner_identity ||
        occupied->nbf != n || occupied->naux != a || !source || borrowed || packed_raw ||
        (whitened && !whitened->packed_pairs) || terms.size() > occupied->factors.size()) {
      detail = "streamed occupied DF factors differ from the full-rank metric owner";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    for (const auto& factor : occupied->factors) {
      if (factor.rank > n || (factor.rank && !factor.coefficients) ||
          !std::isfinite(factor.density_scale) || factor.density_scale < 0 ||
          factor.rank * factor.rank > maximum / a / occupied->factors.size()) {
        detail = "invalid streamed occupied DF response factor";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
    }
    if (occupied->recyclable_final_projection &&
        (occupied->recyclable_final_projection != occupied->final_fitted_occupied_projection ||
         terms.size() != 1 ||
         occupied->recyclable_final_projection_elements != n * a * occupied->factors[0].rank)) {
      detail = "recycled DF scratch must identify the exclusive final projection allocation";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    if (occupied->final_fitted_occupied_projection &&
        (!whitened || !whitened->packed_pairs || terms.size() != 1 || !occupied->factors[0].rank ||
         occupied->factors[0].density_scale != 2.0)) {
      detail = "final fitted occupied projection lacks its canonical single-B owner";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
  }
  if (whitened &&
      (!whitened->data || !whitened->owner_identity || whitened->nbf != n || whitened->naux != a ||
       !whitened->metric.full_rank || !metric_matches(whitened->metric) ||
       whitened->owner_identity != device_metric->owner_identity ||
       whitened->pair_count != (whitened->packed_pairs ? n * (n + 1) / 2 : n * n) ||
       (packed_raw && whitened->owner_identity != packed_raw->owner_identity) ||
       (borrowed && (whitened->data == borrowed->staging_weights ||
                     whitened->data == borrowed->raw_auxiliary_major ||
                     whitened->data == borrowed->exchange_response ||
                     (borrowed->resident_raw.data &&
                      whitened->owner_identity != borrowed->resident_raw.owner_identity))))) {
    detail = "resident whitened DF view differs from response shape, rank or metric owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (packed_raw && (!packed_raw->data || !packed_raw->owner_identity || packed_raw->nbf != n ||
                     packed_raw->naux != a || packed_raw->pair_count != n * (n + 1) / 2 ||
                     !metric_matches(packed_raw->metric))) {
    detail = "packed raw DF view differs from response shape or metric owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  // A packed resident borrow is admitted only for the occupied algorithm.
  // Dense/rejected factors keep the bounded loader below; they must not enter
  // the old all-Q routine with capacities sized for one auxiliary panel.
  const bool packed_borrow =
      borrowed && packed_raw && borrowed->occupied_response &&
      borrowed->resident_packed_raw.data == packed_raw->data &&
      borrowed->resident_packed_raw.owner_identity == packed_raw->owner_identity &&
      borrowed->resident_packed_raw.nbf == n && borrowed->resident_packed_raw.naux == a &&
      borrowed->resident_packed_raw.pair_count == packed_raw->pair_count &&
      metric_matches(borrowed->resident_packed_raw.metric) &&
      packed_raw->data != borrowed->staging_weights &&
      packed_raw->data != borrowed->raw_auxiliary_major &&
      packed_raw->data != borrowed->exchange_response && !borrowed->resident_raw.data;
  // Full dense scratch can receive one source-generated raw tensor when the
  // batch has no persistent raw owner or the reuse diagnostic disables it.
  // Packed storage still requires its separately validated occupied lease.
  const bool source_dense_borrow =
      source && borrowed && !packed_raw && !borrowed->resident_packed_raw.data;
  const auto minimum_scratch = packed_borrow ? n * n : n * n * a;
  if (borrowed &&
      (!device_metric ||
       ((source || packed_raw || borrowed->resident_packed_raw.data) && !packed_borrow &&
        !source_dense_borrow) ||
       n * n * a > maximum / 3 || borrowed->staging_capacity() < minimum_scratch ||
       borrowed->raw_capacity() < minimum_scratch ||
       borrowed->exchange_capacity() < minimum_scratch ||
       borrowed->staging_capacity() > maximum / 3 || borrowed->raw_capacity() > maximum / 3 ||
       borrowed->exchange_capacity() > maximum / 3 || !borrowed->staging_weights ||
       !borrowed->raw_auxiliary_major || !borrowed->exchange_response ||
       borrowed->staging_weights == borrowed->raw_auxiliary_major ||
       borrowed->staging_weights == borrowed->exchange_response ||
       borrowed->raw_auxiliary_major == borrowed->exchange_response)) {
    detail = "invalid borrowed resident DF response tensors";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (borrowed && borrowed->resident_raw.data) {
    const auto& raw = borrowed->resident_raw;
    if (!raw.owner_identity || raw.data != borrowed->raw_auxiliary_major || raw.nbf != n ||
        raw.naux != a || raw.auxiliary_stride != n * n || raw.row_stride != n ||
        raw.column_stride != 1 ||
        raw.metric.inverse_square_root != device_metric->inverse_square_root ||
        raw.metric.eigenvectors != device_metric->eigenvectors ||
        raw.metric.eigenvalues != device_metric->eigenvalues ||
        raw.metric.relative_threshold != device_metric->relative_threshold ||
        raw.metric.full_rank != device_metric->full_rank ||
        raw.metric.owner_identity != device_metric->owner_identity) {
      detail = "resident raw DF view differs from the response shape/layout/metric owner";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
  }
  if (borrowed && borrowed->occupied_response) {
    if (terms.size() > borrowed->occupied_factors.size()) {
      detail = "too many occupied DF response descriptors";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    std::size_t projected = 0;
    for (std::size_t t = 0; t < terms.size(); ++t) {
      const auto& factor = borrowed->occupied_factors[t];
      if (factor.rank > n || (factor.rank && !factor.coefficients) ||
          !std::isfinite(factor.density_scale) || factor.density_scale < 0 ||
          factor.rank * factor.rank > borrowed->staging_capacity() / a - projected ||
          factor.rank * factor.rank > borrowed->exchange_capacity() / a) {
        detail = "invalid occupied DF response factor or borrowed capacity";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      projected += factor.rank * factor.rank;
    }
  }
  for (const auto& term : terms) {
    if ((!resident_force && term.density.size() != n * n) ||
        (resident_force && !term.density.empty()) || !std::isfinite(term.coulomb_coefficient) ||
        !std::isfinite(term.exchange_coefficient)) {
      detail = "invalid HF density response term";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    if (resident_force) continue;  // Exact final D was accepted on device by the KS owner.
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j)
        if (!std::isfinite(term.density[i * n + j]) ||
            std::abs(term.density[i * n + j] - term.density[j * n + i]) > 1e-10) {
          detail = "HF response requires finite symmetric densities";
          return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        }
  }
  for (std::size_t atom = 0; atom < atoms; ++atom)
    if (orbital.atoms[atom].position != auxiliary.atoms[atom].position) {
      detail = "DF-HF orbital/auxiliary bases must share physical atoms";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
  long double primitives = 0;
  for (const auto* system : {&orbital, &auxiliary})
    for (const auto& shell : system->shells) primitives += shell.primitives.size();
  const bool auxiliary_h =
      std::any_of(auxiliary.shells.begin(), auxiliary.shells.end(),
                  [](const auto& shell) { return shell.angular_momentum == 5; });
  const bool auxiliary_high = high_df_domain(orbital, auxiliary);
  const bool orbital_g = std::any_of(orbital.shells.begin(), orbital.shells.end(),
                                     [](const auto& shell) { return shell.angular_momentum == 4; });
  if ((auxiliary_h || orbital_g) && range_omega != 0.0) {
    detail = "g orbital/h auxiliary DF response requires the full-range Coulomb operator";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  const auto expansion_terms = auxiliary_high ? molecule::kMaximumAuxiliaryAoExpansionTerms
                                              : molecule::kMaximumAoExpansionTerms;
  const long double per_ao = 2 * sizeof(std::int32_t) + sizeof(std::int64_t) +
                             sizeof(std::uint8_t) +
                             expansion_terms * (3 * sizeof(std::uint8_t) + sizeof(double));
  const long double host_bound = 2 * (per_ao * (n + a) + 2 * sizeof(double) * primitives +
                                      6 * sizeof(double) * atoms + 2 * sizeof(std::int64_t));
  if (host_bound > maximum_bytes) {
    detail = "generated DF-HF metadata exceeds maximum_bytes";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  }
  try {
    const auto host_o = pack(orbital, 4, expansion_terms),
               host_a = pack(auxiliary, 5, expansion_terms);
    std::vector<double> positions(3 * atoms), result(3 * atoms);
    for (std::size_t atom = 0; atom < atoms; ++atom)
      std::copy(orbital.atoms[atom].position.begin(), orbital.atoms[atom].position.end(),
                positions.begin() + 3 * atom);
    DeviceGuard device_guard;
    check(cudaSetDevice(device));
    runtime::cuda_trace::TraceOperation trace("force_response",
                                              reinterpret_cast<cudaStream_t>(stream_handle),
                                              {1, n, a, source != nullptr, true, source_index});
    runtime::cuda_trace::TraceRegion preparation("response_allocation_and_uploads",
                                                 reinterpret_cast<cudaStream_t>(stream_handle));
    runtime::cuda_trace::trace_counter("response_declared_device_budget_bytes", maximum_bytes);
    PinnedResponseSlice packed_slice;
    PinnedResponsePanels raw_panels;
    // The host destination must outlive Arena's exceptional-path stream drain.
    std::array<unsigned long long, 6> observed_shell_work{};
    std::array<unsigned long long, 3> observed_screen_work{};
    std::array<unsigned long long, 3> observed_shell_screen_work{};
    std::array<unsigned long long, 3> observed_precision_work{};
    unsigned long long* precision_work = nullptr;
    std::unique_ptr<double[]> screening_feature_weights;
    std::size_t screening_feature_capacity{};
    unsigned long long* screen_counters = nullptr;
    unsigned long long* shell_screen_counters = nullptr;
    std::vector<unsigned long long> detailed_shell_work_host;
    DfShellDiagnostics detailed_shell_work;
    DfShellDiagnostics* shell_diagnostics = nullptr;
    unsigned long long* shell_counters = nullptr;
    Arena arena(maximum_bytes);
    arena.stream = reinterpret_cast<cudaStream_t>(stream_handle);
    arena.owns_stream = false;
    const auto o = arena.upload(host_o), x = arena.upload(host_a);
    // Work-based admission is architecture-independent, and does not replace
    // source/metric/diagnostic eligibility. Small or unprobed targets retain
    // the generic route. Packed response has a separate qualification boundary.
    bool promoted_default = false;
    bool promoted_source_coulomb = false;
    bool promoted_range = false;
    const auto source_fixed_elements = df_source_response_fixed_workspace(
        n, a, terms.size(), device_metric && !device_metric->full_rank,
        spectral_occupied ? occupied->factors[0].rank : 0);
    if (!source_fixed_elements) throw std::bad_alloc();
    unsigned derivative_architecture = 0;
    const char* upload_diagnostic = std::getenv("GENERATIVEQC_DF_RESPONSE_UPLOAD_PROBE");
    const char* scatter_diagnostic = std::getenv("GENERATIVEQC_DF_RESPONSE_SCATTER_PROBE");
    const char* serial_diagnostic = std::getenv("GENERATIVEQC_DF_SERIAL_RESPONSE_DOT");
    const char* source_schedule_control = std::getenv("GENERATIVEQC_DF_SOURCE_DERIVATIVE_SCHEDULE");
    const std::string_view source_schedule =
        source_schedule_control ? source_schedule_control : "auto";
    if (source_schedule != "auto" && source_schedule != "qualify")
      throw std::invalid_argument(
          "GENERATIVEQC_DF_SOURCE_DERIVATIVE_SCHEDULE requires auto or qualify");
    const bool source_schedule_eligible = df_response_shell_source_eligible(
        source != nullptr, packed_raw != nullptr, whitened != nullptr,
        occupied && device_metric && device_metric->full_rank, source_schedule == "qualify");
    const char* source_algebra = std::getenv("GENERATIVEQC_DF_RESPONSE_ALGEBRA");
    const char* source_coulomb_policy = std::getenv("GENERATIVEQC_DF_COULOMB_RESPONSE");
    // Pure-J cotangents do not need occupied/fitted tensor residency to use
    // the generated shell consumer. Keep this admission separate from the
    // resident profile: it changes only derivative execution, not pair folding,
    // screening, precision, raw-value storage or occupied/exchange policy.
    const bool source_coulomb_eligible =
        source && device_metric && device_metric->full_rank && !borrowed && !packed_raw &&
        !whitened && !occupied && (!source_algebra || std::string_view(source_algebra) == "blas") &&
        (!source_coulomb_policy || std::string_view(source_coulomb_policy) == "auto" ||
         std::string_view(source_coulomb_policy) == "slices") &&
        std::all_of(terms.begin(), terms.end(),
                    [](const auto& term) { return term.exchange_coefficient == 0; });
    // The independent LR spectral response already carries both ordered AO
    // adjoints. Shell folding does not require a full-rank metric or an occupied
    // lease; retain its existing FP64 algebra, warp schedule and strict screen.
    const bool range_shell_eligible =
        range_omega > 0.0 && source && device_metric && !borrowed && !packed_raw && !whitened &&
        (!source_algebra || std::string_view(source_algebra) == "blas");
    runtime::cuda_trace::trace_counter("response_source_derivative_qualification_requested",
                                       source_schedule == "qualify");
    if (device_metric && schedule == 0 &&
        (source_schedule_eligible || source_coulomb_eligible || range_shell_eligible) &&
        !(upload_diagnostic && *upload_diagnostic) &&
        !(scatter_diagnostic && *scatter_diagnostic) &&
        !(serial_diagnostic && std::string_view(serial_diagnostic) == "1")) {
      check(runtime::cuda_architecture(device, derivative_architecture));
      const bool sufficient_work = df_shell_execution_preferred(n, a, derivative_architecture);
      promoted_default = range_omega == 0.0 && source_schedule_eligible && sufficient_work;
      // Ordinary shell metadata owns one ID and one AO offset per shell, plus
      // two terminal offsets. Reserve it together with positions/output and
      // the existing minimum response tile before changing the default route.
      // A budget that admits only generic response must keep that fallback.
      const long double shell_metadata_bytes =
          (static_cast<long double>(orbital.shells.size()) + auxiliary.shells.size()) *
              (sizeof(std::int32_t) + sizeof(std::int64_t)) +
          2 * sizeof(std::int64_t);
      const long double mandatory_device_bytes =
          6.0L * atoms * sizeof(double) +
          (static_cast<long double>(source_fixed_elements) + 2.0L * n * n) * sizeof(double);
      const auto pending_device_bytes = shell_metadata_bytes + mandatory_device_bytes;
      const long double pending_host_bytes =
          shell_metadata_bytes +
          (static_cast<long double>(positions.capacity()) + result.capacity()) * sizeof(double);
      const bool source_shell_fits =
          pending_device_bytes <= maximum_bytes - arena.stats.device_bytes &&
          pending_host_bytes < maximum_bytes - arena.stats.host_bytes;
      promoted_source_coulomb = source_coulomb_eligible && sufficient_work && source_shell_fits;
      promoted_range = range_shell_eligible && sufficient_work && source_shell_fits;
      if (promoted_range) {
        // Optional shell metadata must not consume the last generic-response
        // bytes under physical or owner-ledger pressure either. This snapshot
        // is advisory; concurrent allocations can still refuse later storage.
        std::size_t free_bytes{}, total_bytes{};
        check(cudaMemGetInfo(&free_bytes, &total_bytes));
        promoted_range = df_response_optional_storage_fits(
            mandatory_device_bytes, shell_metadata_bytes, maximum_bytes - arena.stats.device_bytes,
            free_bytes, runtime::device_resource_available(device));
      }
      runtime::cuda_trace::trace_counter(
          "response_source_coulomb_shell_budget_refused",
          source_coulomb_eligible && sufficient_work && !source_shell_fits);
      // The generalized packed preference is a candidate, not measured promotion
      // evidence. Keep automatic response on the established symmetric/full
      // routes; explicit packed selection remains available for qualification.
    }
    const char* execution_control = std::getenv("GENERATIVEQC_DF_WEIGHTED_EXECUTION");
    const std::string_view execution =
        execution_control
            ? execution_control
            : (promoted_default || promoted_source_coulomb || promoted_range ? "shell" : "generic");
    if (execution != "generic" && execution != "shell-sp" && execution != "shell")
      throw std::invalid_argument("unknown DF weighted execution (use generic, shell-sp or shell)");
    // Shell reuse includes auxiliary g using the compiler's raised polynomial
    // domain. Metric response retains its independent complete contraction.
    // LR reuses the same generated radial geometry as the generic derivative.
    // A work/capacity-admitted LR source uses the qualified shell path without
    // enabling its full-range screening, compact schedule or mixed precision.
    // H has no promoted shell schedule. Keep its complete response on the
    // independently qualified, bounded six-term polynomial panel consumer.
    const bool shell_execution = !auxiliary_h && !orbital_g &&
                                 (range_omega == 0.0 || execution_control || promoted_range) &&
                                 execution != "generic" && device_metric && schedule == 0;
    mixed_shell = mixed_shell && shell_execution && !auxiliary_high && range_omega == 0.0;
    if (mixed_shell) {
      precision_work =
          static_cast<unsigned long long*>(arena.allocate(sizeof(observed_precision_work)));
      arena.stats.host_bytes += sizeof(observed_precision_work);
      check(cudaMemsetAsync(precision_work, 0, sizeof(observed_precision_work), arena.stream));
    }
    runtime::cuda_trace::trace_counter("response_derivative_shell_execution", shell_execution);
    runtime::cuda_trace::trace_counter("response_long_range_operator", range_omega > 0.0);
    runtime::cuda_trace::trace_counter("response_range_shell_promoted",
                                       promoted_range && !execution_control);
    runtime::cuda_trace::trace_counter("response_derivative_profile_promoted", promoted_default);
    runtime::cuda_trace::trace_counter("response_source_coulomb_shell_promoted",
                                       promoted_source_coulomb && !execution_control);
    const bool full_shell_domain = execution == "shell";
    // A work-qualified shell domain admits the same analytically bounded
    // force-component screen on every CUDA architecture. Since
    // 0 <= erf(omega*r)/r <= 1/r, the positive Gaussian Coulomb majorant
    // envelopes rigorously upper-bound every LR 3-center derivative contraction
    // as well, keeping screened force errors well below 1e-9 Eh/bohr. Small or
    // diagnostic workloads stay strict; explicit controls remain independent.
    if (!shell_screen_control && (promoted_default || promoted_range)) shell_target = 1e-10;
    const char* pair_control = std::getenv("GENERATIVEQC_DF_DERIVATIVE_PAIRS");
    const std::string_view pair_policy = pair_control ? pair_control : "auto";
    if (pair_policy != "auto" && pair_policy != "full" && pair_policy != "symmetric" &&
        pair_policy != "packed")
      throw std::invalid_argument(
          "unknown DF derivative pairs (use auto, full, symmetric or packed)");
    // Only the trusted occupied producer supplies folded packed AO weights.
    // Unsupported states retain dense response, folding its two ordered
    // adjoints when a generated shell consumer is available.
    const bool packed_pairs = (!device_metric || device_metric->full_rank) &&
                              pair_policy == "packed" && shell_execution && full_shell_domain &&
                              !auxiliary_high && borrowed && borrowed->occupied_response;
    const auto derivative_pairs =
        packed_pairs ? DfDerivativePairs::packed
        : pair_policy == "symmetric" || pair_policy == "packed" ||
                (pair_policy == "auto" && (promoted_default || promoted_range))
            ? DfDerivativePairs::symmetric
            : DfDerivativePairs::full;
    const char* screening_feature_control = std::getenv("GENERATIVEQC_DF_SCREENING_FEATURES");
    const std::string_view screening_feature_policy =
        screening_feature_control ? screening_feature_control : "off";
    if (screening_feature_policy != "off" && screening_feature_policy != "1")
      throw std::invalid_argument("unknown DF screening feature diagnostic (use off or 1)");
    const bool screening_features = screening_feature_policy == "1";
    if (screening_features && (!shell_execution || !full_shell_domain))
      throw std::invalid_argument("DF screening feature diagnostic requires full shell execution");
    const auto response_pair_stride = packed_pairs ? n * (n + 1) / 2 : n * n;
    const char* block_control = std::getenv("GENERATIVEQC_DF_PACKED_AO_BLOCK_ROWS");
    // The 64-row experiment halved weight storage but paid for many small
    // GEMMs. 256 rows recover the complete endpoint while still skipping all
    // upper off-diagonal blocks; diagnostic sizes preserve that experiment.
    const std::string_view block_policy = block_control ? block_control : "256";
    if (block_policy != "64" && block_policy != "128" && block_policy != "256" &&
        block_policy != "384")
      throw std::invalid_argument("unknown DF packed AO block size (use 64, 128, 256 or 384)");
    const std::size_t packed_block_rows = block_policy == "64"    ? 64
                                          : block_policy == "128" ? 128
                                          : block_policy == "256" ? 256
                                                                  : 384;
    const char* shell_schedule_control = std::getenv("GENERATIVEQC_DF_SHELL_SCHEDULE");
    const std::string_view shell_schedule =
        shell_schedule_control ? shell_schedule_control : (promoted_default ? "compact" : "warp");
    if (shell_schedule != "auto" && shell_schedule != "warp" && shell_schedule != "packed" &&
        shell_schedule != "compact")
      throw std::invalid_argument("unknown DF shell schedule (use auto, warp, packed or compact)");
    const unsigned shell_variant = shell_schedule == "auto"     ? (promoted_default ? 2 : 0)
                                   : shell_schedule == "warp"   ? 0
                                   : shell_schedule == "packed" ? 1
                                                                : 2;
    const char* primitive_bucket_control = std::getenv("GENERATIVEQC_DF_PRIMITIVE_BUCKETS");
    const std::string_view primitive_bucket_policy =
        primitive_bucket_control ? primitive_bucket_control : "auto";
    if (primitive_bucket_policy != "auto" && primitive_bucket_policy != "off" &&
        primitive_bucket_policy != "on" && primitive_bucket_policy != "packet")
      throw std::invalid_argument("unknown DF primitive buckets (use auto, off, on or packet)");
    // Estimate primitive loop work without naming a molecule or exact shell
    // histogram. Grouping is useful only when lengths vary within an l class.
    const auto primitive_work = [](const core::System& system) {
      std::size_t total = 0;
      std::array<std::size_t, 4> minimum{}, maximum{};
      for (const auto& shell : system.shells) {
        const auto l = shell.angular_momentum;
        const auto p = shell.primitives.size();
        if (l >= minimum.size() || !p || p > std::numeric_limits<std::size_t>::max() - total)
          return std::pair<std::size_t, bool>{0, false};
        total += p;
        minimum[l] = minimum[l] ? std::min(minimum[l], p) : p;
        maximum[l] = std::max(maximum[l], p);
      }
      return std::pair{total, minimum != maximum};
    };
    const auto [orbital_primitives, orbital_heterogeneous] = primitive_work(orbital);
    const auto [auxiliary_primitives, auxiliary_heterogeneous] = primitive_work(auxiliary);
    const bool automatic_packets =
        primitive_bucket_policy == "auto" && promoted_default && full_shell_domain &&
        shell_variant == 2 && derivative_pairs != DfDerivativePairs::full && terms.size() == 1 &&
        orbital.basis_representation == GENERATIVEQC_BASIS_SPHERICAL &&
        auxiliary.basis_representation == GENERATIVEQC_BASIS_SPHERICAL &&
        df_signature_packets_preferred(orbital_primitives, auxiliary_primitives,
                                       orbital_heterogeneous || auxiliary_heterogeneous,
                                       derivative_architecture);
    const bool signature_packets = primitive_bucket_policy == "packet" || automatic_packets;
    const bool primitive_buckets =
        shell_execution && (primitive_bucket_policy == "on" || signature_packets);
    runtime::cuda_trace::trace_counter("shell_primitive_signature_policy", !primitive_buckets  ? 0
                                                                           : signature_packets ? 2
                                                                                               : 1);
    DfMetricHermiteTable metric_table;
    // Complete-metric shell launches require !schedule; skip optional metadata
    // construction when a diagnostic schedule forces the generic derivative path.
    const bool metric_shell_admitted =
        !schedule && metric_shells_selected(auxiliary, range_omega, metric_table);
    std::unique_ptr<ShellMetadata> metric_shell_owner;
    std::unique_ptr<ShellMetadata> shell_o, shell_x;
    if (shell_execution) {
      {
        runtime::host_trace::Region metadata("df_shell_metadata", n);
        runtime::cuda_trace::TraceRegion metadata_device("shell_metadata_preparation",
                                                         arena.stream);
        shell_o = std::make_unique<ShellMetadata>(orbital, host_o, o, arena, primitive_buckets,
                                                  expansion_terms);
        shell_x = std::make_unique<ShellMetadata>(auxiliary, host_a, x, arena, primitive_buckets,
                                                  expansion_terms);
        for (auto* metadata : {shell_o.get(), shell_x.get()})
          metadata->view.range_omega = metadata->signature_view.range_omega = range_omega;
        runtime::cuda_trace::trace_counter(
            "shell_signature_id_bytes",
            (shell_o->signature_ids.size() + shell_x->signature_ids.size()) * sizeof(std::int32_t));
        runtime::cuda_trace::trace_counter(
            "shell_signature_groups",
            shell_o->signature_groups.size() + shell_x->signature_groups.size());
        runtime::cuda_trace::trace_counter(
            "shell_signature_host_range_bytes",
            (shell_o->signature_groups.capacity() + shell_x->signature_groups.capacity()) *
                sizeof(ShellMetadata::SignatureGroup));
      }
      // Count distinct orbital shell pairs once, independently of auxiliary
      // classes and panel clipping (which can revisit a partial auxiliary shell).
      std::size_t logical_pairs = 0;
      for (unsigned la = 0; la < 4; ++la)
        for (unsigned lb = 0; lb < 4; ++lb) {
          if ((!full_shell_domain && (la > 1 || lb > 1)) ||
              (!full_shell_domain && la + lb == 0 && !shell_x->view.count[1]) ||
              (derivative_pairs != DfDerivativePairs::full && la < lb))
            continue;
          const auto na = shell_o->view.count[la], nb = shell_o->view.count[lb];
          logical_pairs +=
              derivative_pairs != DfDerivativePairs::full && la == lb ? na * (na + 1) / 2 : na * nb;
        }
      runtime::cuda_trace::trace_counter("shell_pairs_logical", logical_pairs);
      const char* counter_control = std::getenv("GENERATIVEQC_DF_SHELL_COUNTERS");
      if (counter_control && std::string_view(counter_control) == "1") {
        shell_counters =
            static_cast<unsigned long long*>(arena.allocate(sizeof(observed_shell_work)));
        check(cudaMemsetAsync(shell_counters, 0, sizeof(observed_shell_work), arena.stream));
        arena.stats.host_bytes += sizeof(observed_shell_work);
      }
      {
        if (target > 0 && full_shell_domain && range_omega == 0.0) {
          // S auxiliary shells have one AO and intersect exactly one response
          // panel. Ordered orbital pairs bound full/symmetric/packed work;
          // summing all primitive allowances therefore bounds every final
          // force component independently of response weights and cancellation.
          long double orbital_primitives = 0, auxiliary_primitives = 0;
          for (const auto& shell : orbital.shells)
            if (!shell.angular_momentum) orbital_primitives += shell.primitives.size();
          for (const auto& shell : auxiliary.shells)
            if (!shell.angular_momentum) auxiliary_primitives += shell.primitives.size();
          const auto capacity = orbital_primitives * orbital_primitives * auxiliary_primitives;
          if (capacity > 0 && capacity <= std::numeric_limits<unsigned long long>::max()) {
            const double budget = std::nextafter(static_cast<double>(target / capacity), 0.0);
            shell_o->view.force_screen_budget = shell_o->signature_view.force_screen_budget =
                budget;
            runtime::cuda_trace::trace_counter("screening_000_primitive_capacity",
                                               static_cast<unsigned long long>(capacity));
            runtime::cuda_trace::trace_counter("screening_000_enabled", budget > 0);
            if (shell_counters && budget > 0) {
              screen_counters =
                  static_cast<unsigned long long*>(arena.allocate(sizeof(observed_screen_work)));
              check(
                  cudaMemsetAsync(screen_counters, 0, sizeof(observed_screen_work), arena.stream));
              arena.stats.host_bytes += sizeof(observed_screen_work);
              shell_o->view.force_screen_counts = shell_o->signature_view.force_screen_counts =
                  screen_counters;
            }
          }
        }
      }
      const char* work_control = std::getenv("GENERATIVEQC_DF_SHELL_WORK");
      if (work_control && std::string_view(work_control) == "1") {
        // One fixed packet buffer is reused after each explicitly intrusive
        // readback. Keep its host destination alive through exceptional drains.
        detailed_shell_work_host.resize(DfShellDiagnostics::elements);
        const auto bytes = detailed_shell_work_host.size() * sizeof(unsigned long long);
        detailed_shell_work.device = static_cast<unsigned long long*>(arena.allocate(bytes));
        detailed_shell_work.host = detailed_shell_work_host.data();
        shell_diagnostics = &detailed_shell_work;
        arena.stats.host_bytes += bytes;
        runtime::cuda_trace::trace_counter("shell_work_diagnostic_bytes", bytes);
        runtime::cuda_trace::trace_counter("shell_work_diagnostics_enabled", 1);
        runtime::cuda_trace::trace_counter("shell_work_pair_mode",
                                           static_cast<unsigned>(derivative_pairs));
      }
    }
    if (metric_shell_admitted && !shell_x) {
      // Optional metric-shell metadata must not displace mandatory generic
      // response storage under tight explicit budgets or live VRAM pressure.
      const long double metric_shell_bytes = static_cast<long double>(auxiliary.shells.size()) *
                                                 (sizeof(std::int32_t) + sizeof(std::int64_t)) +
                                             sizeof(std::int64_t);
      const long double mandatory_device_bytes =
          6.0L * atoms * sizeof(double) +
          (static_cast<long double>(source_fixed_elements) + 2.0L * n * n) * sizeof(double);
      const long double pending_host_bytes =
          metric_shell_bytes +
          (static_cast<long double>(positions.capacity()) + result.capacity()) * sizeof(double);
      if (metric_shell_bytes + mandatory_device_bytes <= maximum_bytes - arena.stats.device_bytes &&
          pending_host_bytes < maximum_bytes - arena.stats.host_bytes) {
        std::size_t free_bytes{}, total_bytes{};
        check(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (df_response_optional_storage_fits(mandatory_device_bytes, metric_shell_bytes,
                                              maximum_bytes - arena.stats.device_bytes, free_bytes,
                                              runtime::device_resource_available(device))) {
          metric_shell_owner =
              std::make_unique<ShellMetadata>(auxiliary, host_a, x, arena, false, expansion_terms);
          metric_shell_owner->view.range_omega = range_omega;
        }
      }
    }
    const ShellMetadata* metric_shells = !metric_shell_admitted ? nullptr
                                         : shell_x              ? shell_x.get()
                                                                : metric_shell_owner.get();
    const auto* r = arena.upload(positions);
    auto* output = static_cast<double*>(arena.allocate(result.size() * sizeof(double)));
    arena.stats.host_bytes += result.capacity() * sizeof(double);
    if (arena.stats.host_bytes >= maximum_bytes) throw std::bad_alloc();
    check(cudaMemsetAsync(output, 0, result.size() * sizeof(double), arena.stream));
    if (device_metric) {
      const bool whitened_response = !device_metric->full_rank;
      // Choose the auxiliary block from the remaining *device* budget, after
      // basis metadata, coordinates and final output have been charged. Every
      // new response allocation is owned here; launch wrappers allocate
      // nothing. Full borrowed J/K tensors stay charged to the value plan.
      // The fitted occupied branch either executes or explicitly refuses
      // allocation below; it cannot fall through to a general-layout consumer.
      // Its full-rank metric adjoint needs no inverse/Frechet scratch. Retain
      // one additional matrix only for an implicit spectral response root.
      const bool compact_fitted_metric_workspace = occupied && whitened && !whitened_response;
      const auto occupied_layout = df_occupied_response_workspace(
          n, a, terms.size(), compact_fitted_metric_workspace,
          whitened && whitened->spectral_basis && !whitened->factor_response_root);
      if (!occupied_layout.elements) throw std::bad_alloc();
      const long double fixed_elements =
          compact_fitted_metric_workspace
              ? static_cast<long double>(occupied_layout.elements) + 1.0L * terms.size() * n * n
              : static_cast<long double>(source_fixed_elements);
      // The prepared allowance is a ceiling, not a reservation of physical
      // memory. Other retained consumers (notably a nonlocal XC force owner)
      // may grow after the cold call. Replan the bounded auxiliary tile from
      // current headroom on every force call instead of failing a warm replay
      // merely because its previously affordable largest tile no longer fits.
      std::size_t free_device_bytes{}, total_device_bytes{};
      check(cudaMemGetInfo(&free_device_bytes, &total_device_bytes));
      const auto available = std::min(maximum_bytes - arena.stats.device_bytes, free_device_bytes);
      runtime::cuda_trace::trace_counter("response_available_device_headroom_bytes", available);
      if ((fixed_elements + 2.0L * n * n) * sizeof(double) > available) {
        runtime::cuda_trace::trace_counter("response_fixed_storage_refused", 1);
        throw std::bad_alloc();
      }
      const auto panel_capacity =
          static_cast<std::size_t>((available / sizeof(double) - fixed_elements) / (1.0L * n * n));
      std::size_t occupied_retained = 0, occupied_largest = 0, occupied_coefficients = 0;
      std::size_t occupied_max_rank = 0;
      if (occupied)
        for (std::size_t t = 0; t < terms.size(); ++t) {
          const auto rank = occupied->factors[t].rank;
          if (!terms[t].exchange_coefficient) continue;
          occupied_retained += a * rank * rank;
          occupied_largest = std::max(occupied_largest, a * rank * rank);
          occupied_coefficients += n * rank;
          occupied_max_rank = std::max(occupied_max_rank, rank);
        }
      // Fitted B projection needs one unpacked AO slice and B*C simultaneously.
      // A one-Q force tile alone is too small even when the factor/metric fits;
      // reserve this phase independently of the subsequent derivative panel.
      const auto occupied_scratch =
          std::max(occupied_largest, n * n + (whitened ? n * occupied_max_rank : 0));
      const auto factor_capacity =
          static_cast<std::size_t>(available / sizeof(double) - fixed_elements);
      // A current fitted final projection has already eliminated the source
      // projection pass. Larger bounded derivative panels then amortize shell
      // launches; unqualified/raw/UHF factors retain their existing schedule.
      const std::size_t occupied_tile =
          occupied && occupied->final_fitted_occupied_projection ? 512 : 64;
      const auto preferred_scratch = std::max(occupied_scratch, std::min(a, occupied_tile) * n * n);
      const bool recycle_projection =
          occupied && occupied->recyclable_final_projection && whitened &&
          df_recycled_projection_preferred(factor_capacity, occupied_retained, occupied_scratch,
                                           preferred_scratch,
                                           occupied->recyclable_final_projection_elements);
      const auto owned_occupied_scratch = recycle_projection ? 0 : occupied_scratch;
      const char* requested_algebra = std::getenv("GENERATIVEQC_DF_RESPONSE_ALGEBRA");
      const char* requested_dot = std::getenv("GENERATIVEQC_DF_SERIAL_RESPONSE_DOT");
      const char* requested_scatter = std::getenv("GENERATIVEQC_DF_RESPONSE_SCATTER_PROBE");
      const char* coulomb_control = std::getenv("GENERATIVEQC_DF_COULOMB_RESPONSE");
      const std::string_view coulomb_policy = coulomb_control ? coulomb_control : "auto";
      if (coulomb_policy != "auto" && coulomb_policy != "panels" && coulomb_policy != "slices")
        throw std::invalid_argument("unknown DF Coulomb response (use auto, panels or slices)");
      // Only the truly bounded range needs a different factor layout. Full
      // tensor and resident-C routes retain their already qualified selection.
      // Both UHF projections coexist; the reusable projection/weight buffer
      // must hold the largest spin's all-Q projection and at least one AO slice.
      const bool owned_occupied =
          !whitened_response && occupied && (whitened || panel_capacity <= a) &&
          occupied_retained <= factor_capacity &&
          owned_occupied_scratch <= factor_capacity - occupied_retained &&
          (!requested_algebra || std::string_view(requested_algebra) == "blas") &&
          (!requested_dot || std::string_view(requested_dot) != "1") &&
          (!requested_scatter || !*requested_scatter);
      // A requested fitted occupied route must not silently fall through to
      // the AO-space repeated-fit algorithm if its small factors cannot fit.
      if (occupied && whitened && !owned_occupied) {
        runtime::cuda_trace::trace_counter("response_occupied_storage_refused", 1);
        throw std::bad_alloc();
      }
      // Select pure-J algebra before sizing optional tensors. Contracting D
      // into raw charge requires only metric-vector solves, regardless of how
      // much scratch fits. Letting a larger allowance select one fitted tensor
      // first instead introduces O(Nao^2 Naux^2) work and makes medium sources
      // slower than larger ones. Retained/occupied factors, exchange, truncated
      // metrics and explicit panel/dot diagnostics keep their existing routes.
      const bool raw_coulomb =
          source && device_metric->full_rank && !borrowed && !owned_occupied && !whitened &&
          !packed_pairs && coulomb_policy != "panels" &&
          (!requested_algebra || std::string_view(requested_algebra) == "blas") &&
          (!requested_dot || std::string_view(requested_dot) != "1") &&
          std::all_of(terms.begin(), terms.end(),
                      [](const auto& term) { return term.exchange_coefficient == 0; });
      // If two complete tensors do not fit, a streamed owner can still supply
      // one raw tensor once. Transform it in place and retain a smaller W panel.
      // This prevents both the unstable raw-Gram fallback and repeated source
      // generation for this capacity range without borrowing unowned memory.
      const bool single_fitted_tensor = device_metric->full_rank && !borrowed && !whitened &&
                                        !raw_coulomb && panel_capacity / 2 < a &&
                                        panel_capacity > a;
      const auto capacity =
          spectral_occupied ? std::min<std::size_t>(512, panel_capacity)
          : owned_occupied
              ? std::min(occupied_tile,
                         (recycle_projection ? occupied->recyclable_final_projection_elements
                                             : factor_capacity - occupied_retained) /
                             (n * n))
              : (single_fitted_tensor ? panel_capacity - a : panel_capacity / 2);
      auto tile = std::min({a, capacity, maximum_auxiliary_tile ? maximum_auxiliary_tile : a});
      const double* densities = nullptr;
      if (resident_force && terms.size() == 1) {
        densities = resident_force->densities[0];
        arena.stats.borrowed_device_bytes += n * n * sizeof(double);
      } else if (borrowed_density) {
        densities = borrowed_density->density;
        const auto bytes = n * n * sizeof(double);
        arena.stats.borrowed_device_bytes += bytes;
        runtime::cuda_trace::trace_counter("response_borrowed_density_bytes", bytes);
        runtime::cuda_trace::trace_counter("response_borrowed_density", 1);
      } else {
        auto* owned_densities =
            static_cast<double*>(arena.allocate(terms.size() * n * n * sizeof(double)));
        densities = owned_densities;
        for (std::size_t t = 0; t < terms.size(); ++t) {
          if (resident_force) {
            check(cudaMemcpyAsync(owned_densities + t * n * n, resident_force->densities[t],
                                  n * n * sizeof(double), cudaMemcpyDeviceToDevice, arena.stream));
            arena.stats.borrowed_device_bytes += n * n * sizeof(double);
          } else {
            check(cudaMemcpyAsync(owned_densities + t * n * n, terms[t].density.data(),
                                  n * n * sizeof(double), cudaMemcpyHostToDevice, arena.stream));
            arena.stats.host_to_device_bytes += n * n * sizeof(double);
            arena.stats.density_host_to_device_bytes += n * n * sizeof(double);
            ++arena.stats.uploads;
          }
        }
      }
      const auto workspace_size = [&](std::size_t block) {
        if (spectral_occupied)
          return df_spectral_occupied_workspace(n, a, occupied->factors[0].rank, block);
        return (compact_fitted_metric_workspace
                    ? occupied_layout.elements
                    : cuda_df_response_workspace_elements(
                          n, a, terms.size(),
                          !whitened_response &&
                                  ((borrowed && borrowed->occupied_response) || owned_occupied)
                              ? 0
                              : block,
                          whitened_response)) +
               (single_fitted_tensor ? (a - block) * n * n : 0) +
               (owned_occupied
                    ? occupied_retained +
                          (recycle_projection ? 0 : std::max(occupied_scratch, block * n * n))
                    : 0);
      };
      const auto orbital_shells = orbital.shells.size();
      const auto auxiliary_shells = auxiliary.shells.size();
      const auto norm_bytes = (orbital_shells * orbital_shells + auxiliary_shells) * sizeof(double);
      const auto counter_bytes = shell_counters ? sizeof(observed_shell_screen_work) : 0;
      const auto density_reservation = borrowed_density ? n * n * sizeof(double) : std::size_t{0};
      if (shell_target > 0 && shell_execution && full_shell_domain &&
          counter_bytes <= maximum_bytes - arena.stats.host_bytes) {
        // Filling the allowance with the largest panel can leave less than one
        // MiB for shell norms and abruptly disable screening. Prefer a slightly
        // smaller panel when the same algebra and its minimum scratch still fit.
        // Account for density uploaded since the headroom query, and preserve
        // the existing logical reservation for a borrowed resident density.
        const auto density_bytes = borrowed_density ? 0 : terms.size() * n * n * sizeof(double);
        const auto original_tile = tile;
        tile = df_response_tile_with_headroom(
            tile, available - density_bytes, norm_bytes + counter_bytes + density_reservation,
            [&](std::size_t block) { return workspace_size(block) * sizeof(double); });
        runtime::cuda_trace::trace_counter("screening_shell_tile_reduced", tile < original_tile);
      }
      double* workspace = nullptr;
      // Free bytes are advisory: allocation granularity, fragmentation or a
      // concurrent consumer can still refuse the proposed panel. No response
      // work has begun, so halve only the auxiliary panel and retry the same
      // algebra. Fixed occupied/source storage never changes representation;
      // if shrinking cannot reduce the request, preserve the original error.
      for (;;) {
        const auto elements = workspace_size(tile);
        // The public cap or active owner's promise can be tighter than the
        // local response allowance. Retain the already selected algebra and
        // tensor layout: clipping their earlier policy input can select a
        // different retained tensor and lose a previously admitted small-cap
        // fallback. Apply the same panel reduction as physical OOM recovery,
        // but before making a request known to exceed the bound ledger.
        if (elements > runtime::device_resource_available(device) / sizeof(double)) {
          const auto smaller = std::max(std::size_t{1}, tile / 2);
          if (tile <= 1 || workspace_size(smaller) >= elements) throw std::bad_alloc();
          tile = smaller;
          runtime::cuda_trace::trace_counter("response_ledger_panel_replans", 1);
          continue;
        }
        try {
          workspace = static_cast<double*>(arena.allocate(elements * sizeof(double)));
          break;
        } catch (const CudaFailure& error) {
          const auto smaller = std::max(std::size_t{1}, tile / 2);
          if (error.status != cudaErrorMemoryAllocation || tile <= 1 ||
              workspace_size(smaller) >= elements)
            throw;
          const auto pending = cudaGetLastError();
          if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation) check(pending);
          tile = smaller;
          runtime::cuda_trace::trace_counter("response_allocation_panel_retries", 1);
        }
      }
      // Occupied projection scratch is dead before derivative consumption.
      // Borrow at most 64 auxiliary AO matrices from it: this bounds W
      // independently of Naux and avoids fragmenting generated shell work.
      const auto consume_tile =
          borrowed && !whitened_response
              ? std::min({a, borrowed->occupied_response ? std::size_t{64} : a,
                          borrowed->exchange_capacity() / (n * n),
                          maximum_auxiliary_tile ? maximum_auxiliary_tile : a})
              : tile;
      CudaDfResponseBuffers owned_buffers;
      if (owned_occupied) {
        // Raw A occupies the third, otherwise idle, AO temporary while the
        // first holds A*C. All-Q projections live in disjoint owned intervals;
        // exchange_response becomes the bounded derivative panel after fitting.
        owned_buffers.staging_weights = workspace + occupied_layout.elements;
        // contract_occupied_response first finishes C^T*U into staging_weights.
        // Its next gather may then overwrite U; all later projection/derivative
        // phases use this exclusive interval on the same ordered stream.
        owned_buffers.exchange_response = recycle_projection
                                              ? occupied->recyclable_final_projection
                                              : owned_buffers.staging_weights + occupied_retained;
        owned_buffers.raw_auxiliary_major = workspace + occupied_layout.ao_temporary + 2 * n * n;
        owned_buffers.staging_elements = occupied_retained;
        owned_buffers.exchange_elements = std::max(occupied_scratch, tile * n * n);
        owned_buffers.raw_elements = n * n;
        owned_buffers.occupied_factors = occupied->factors;
        owned_buffers.occupied_response = true;
        owned_buffers.fitted_occupied_source = whitened;
        owned_buffers.final_fitted_occupied_projection = occupied->final_fitted_occupied_projection;
        const auto occupied_factor_bytes = occupied_coefficients * sizeof(double);
        arena.stats.borrowed_device_bytes += occupied_factor_bytes;
        runtime::cuda_trace::trace_counter("response_borrowed_occupied_factor_bytes",
                                           occupied_factor_bytes);
        if (whitened) {
          const auto forward_bytes = whitened->pair_count * a * sizeof(double);
          arena.stats.borrowed_device_bytes += forward_bytes;
          runtime::cuda_trace::trace_counter("response_borrowed_whitened_bytes", forward_bytes);
        }
        if (occupied->final_fitted_occupied_projection) {
          const auto rank = occupied->factors[0].rank;
          const auto projection_bytes = n * a * rank * sizeof(double);
          arena.stats.borrowed_device_bytes += projection_bytes;
          runtime::cuda_trace::trace_counter("response_borrowed_final_fitted_projection_bytes",
                                             projection_bytes);
        }
        runtime::cuda_trace::trace_counter(
            "response_owned_occupied_projection_bytes",
            (occupied_retained + (recycle_projection ? 0 : owned_buffers.exchange_elements)) *
                sizeof(double));
        runtime::cuda_trace::trace_counter(
            "response_recycled_final_projection_scratch_bytes",
            recycle_projection ? owned_buffers.exchange_elements * sizeof(double) : 0);
        runtime::cuda_trace::trace_counter("response_metric_workspace_matrices",
                                           occupied_layout.metric_matrices);
        runtime::cuda_trace::trace_counter(
            "response_metric_workspace_bytes_avoided",
            (4 - occupied_layout.metric_matrices) * a * a * sizeof(double));
      }
      arena.stats.device_response = true;
      arena.stats.occupied_response =
          !whitened_response && ((borrowed && borrowed->occupied_response) || owned_occupied);
      arena.stats.auxiliary_weight_tile = consume_tile;
      arena.stats.weight_tile_elements = consume_tile * response_pair_stride;
      if (borrowed) {
        // These allocations remain owned and charged by the value plan. Keep
        // their capacity visible without double-counting it as new response
        // scratch or silently widening the caller's private force allowance.
        const auto jk_borrowed_bytes =
            (whitened_response ? (borrowed->resident_raw.data ? n * n * a : 0)
                               : borrowed->staging_capacity() + borrowed->raw_capacity() +
                                     borrowed->exchange_capacity()) *
            sizeof(double);
        arena.stats.borrowed_device_bytes += jk_borrowed_bytes;
        runtime::cuda_trace::trace_counter("response_borrowed_jk_bytes", jk_borrowed_bytes);
        runtime::cuda_trace::trace_counter("response_resident_auxiliary_tile", consume_tile);
      }
      auto response_scratch_bytes = arena.stats.device_bytes;
      runtime::cuda_trace::trace_counter("density_upload_bytes",
                                         arena.stats.density_host_to_device_bytes);
      // Causal attribution controls, not production schedule candidates. Both
      // drain prior work before a raw read; packed additionally exposes the
      // CPU gather and a contiguous pinned H2D copy as separate intervals.
      // Probes retain the original pageable strided submission by default.
      const char* upload_probe = std::getenv("GENERATIVEQC_DF_RESPONSE_UPLOAD_PROBE");
      const std::string_view probe = upload_probe ? upload_probe : "";
      if (!probe.empty() && probe != "drain" && probe != "packed")
        throw std::invalid_argument("unknown DF response upload probe (use drain or packed)");
      if (!probe.empty() && source)
        throw std::invalid_argument("DF response upload probe requires resident host raw values");
      if (borrowed && !probe.empty())
        throw std::invalid_argument("resident JK scratch cannot be combined with upload probes");
      const char* staging_control = std::getenv("GENERATIVEQC_DF_RAW_STAGING");
      const std::string_view staging =
          staging_control ? staging_control : (promoted_default ? "pinned-panels" : "pageable");
      if (staging != "pageable" && staging != "pinned-panels")
        throw std::invalid_argument("unknown DF raw staging (use pageable or pinned-panels)");
      if (staging == "pinned-panels" && !source && !borrowed) {
        if (!probe.empty())
          throw std::invalid_argument("pinned panel staging cannot be combined with upload probes");
        const auto bytes = raw_panels.initialize(n * n, a, maximum_bytes - arena.stats.host_bytes);
        arena.stats.host_bytes += bytes;
        runtime::cuda_trace::trace_counter("raw_panel_pinned_host_bytes", bytes);
        runtime::cuda_trace::trace_counter("raw_panel_columns", raw_panels.columns);
      }
      if (probe == "packed") {
        const auto bytes = n * n * sizeof(double);
        if (bytes > maximum_bytes - arena.stats.host_bytes) throw std::bad_alloc();
        check(cudaMallocHost(reinterpret_cast<void**>(&packed_slice.data), bytes));
        arena.stats.host_bytes += bytes;
        runtime::cuda_trace::trace_counter("raw_probe_pinned_host_bytes", bytes);
      }
      // Keep the original auxiliary tile and response scratch unchanged. This
      // diagnostic reserves only unused budget headroom; insufficient room is
      // an error, never a silent tile/traffic change that confounds attribution.
      const char* sink_policy = std::getenv("GENERATIVEQC_DF_RESPONSE_SCATTER_PROBE");
      const std::string_view sink = sink_policy ? sink_policy : "";
      if (!sink.empty() && sink != "sharded")
        throw std::invalid_argument("unknown DF response scatter probe (use sharded)");
      const unsigned gradient_copies = sink.empty() ? 1 : 128;
      if (shell_execution && gradient_copies != 1)
        throw std::invalid_argument("shell execution cannot be combined with the scatter probe");
      auto* derivative_output = output;
      const double* ones = nullptr;
      if (gradient_copies > 1) {
        const auto bytes = result.size() * gradient_copies * sizeof(double);
        if (gradient_copies * sizeof(double) > maximum_bytes - arena.stats.host_bytes)
          throw std::bad_alloc();
        derivative_output = static_cast<double*>(arena.allocate(bytes));
        ones = arena.upload(std::vector<double>(gradient_copies, 1.0));
        check(cudaMemsetAsync(derivative_output, 0, bytes, arena.stream));
        runtime::cuda_trace::trace_counter("derivative_probe_gradient_copies", gradient_copies);
        runtime::cuda_trace::trace_counter("derivative_probe_scratch_bytes",
                                           bytes + gradient_copies * sizeof(double));
      }
      if (shell_target > 0 && shell_execution && full_shell_domain) {
        // Tile planning leaves room when feasible, but allocation granularity or
        // another consumer may still deny the optional screen. Keep the exact
        // unscreened fallback and charge a borrowed density's logical reserve.
        const auto device_headroom = maximum_bytes - arena.stats.device_bytes;
        double* norms = nullptr;
        if (density_reservation <= device_headroom &&
            norm_bytes + counter_bytes <= device_headroom - density_reservation &&
            counter_bytes <= maximum_bytes - arena.stats.host_bytes) {
          // One optional allocation also makes actual device-memory pressure
          // a strict fallback, without leaving a partially admitted screen.
          try {
            norms = static_cast<double*>(arena.allocate(norm_bytes + counter_bytes));
          } catch (const CudaFailure& error) {
            if (error.status != cudaErrorMemoryAllocation) throw;
            (void)cudaGetLastError();
          } catch (const std::bad_alloc&) {
            // Arena cleans a failed host ownership insertion before throwing.
          }
        }
        if (norms) {
          runtime::cuda_trace::TraceRegion norm_preparation("force_screen_norm_preparation",
                                                            arena.stream);
          auto* auxiliary_norms = norms + orbital_shells * orbital_shells;
          if (counter_bytes) {
            shell_screen_counters =
                reinterpret_cast<unsigned long long*>(auxiliary_norms + auxiliary_shells);
            check(cudaMemsetAsync(shell_screen_counters, 0, counter_bytes, arena.stream));
            arena.stats.host_bytes += counter_bytes;
          }
          build_df_pair_force_norms<<<(orbital_shells * (orbital_shells + 1) / 2 + 127) / 128, 128,
                                      0, arena.stream>>>(shell_o->view, r, orbital_shells, norms);
          check(cudaGetLastError());
          build_df_auxiliary_value_norms<<<(auxiliary_shells + 127) / 128, 128, 0, arena.stream>>>(
              shell_x->view, auxiliary_shells, auxiliary_norms);
          check(cudaGetLastError());
          const double budget = std::nextafter(
              static_cast<double>(static_cast<long double>(shell_target) / n / n / a), 0.0);
          for (auto* view : {&shell_o->view, &shell_o->signature_view}) {
            view->force_shell_norms = norms;
            view->force_shell_stride = orbital_shells;
            view->force_shell_budget = budget;
            view->force_shell_counts = shell_screen_counters;
          }
          shell_x->view.force_shell_norms = shell_x->signature_view.force_shell_norms =
              auxiliary_norms;
          runtime::cuda_trace::trace_counter("screening_shell_norm_bytes", norm_bytes);
          runtime::cuda_trace::trace_counter("screening_shell_enabled", 1);
          // Add production metadata to the scratch ledger while preserving
          // the separate accounting of explicitly requested probe buffers.
          response_scratch_bytes += norm_bytes + counter_bytes;
        } else {
          runtime::cuda_trace::trace_counter("screening_shell_capacity_fallback", 1);
        }
      }
      runtime::cuda_trace::trace_counter("response_scratch_bytes", response_scratch_bytes);
      runtime::cuda_trace::trace_counter("response_probe_total_device_bytes",
                                         arena.stats.device_bytes);
      preparation.finish();
      runtime::cuda_trace::TraceRegion response_weights("response_weights", arena.stream);
      const char* dot_policy = std::getenv("GENERATIVEQC_DF_SERIAL_RESPONSE_DOT");
      const bool serial_dot = dot_policy && dot_policy[0] == '1' && dot_policy[1] == '\0';
      const char* algebra_control = std::getenv("GENERATIVEQC_DF_RESPONSE_ALGEBRA");
      // Response algebra is independent of storage/resource ownership. Production
      // always uses the compiler-qualified BLAS contractions; scalar remains an
      // explicit diagnostic/ablation route only.
      const std::string_view algebra = algebra_control ? algebra_control : "blas";
      if (algebra != "scalar" && algebra != "blas")
        throw std::invalid_argument("unknown DF response algebra (use scalar or blas)");
      if (borrowed && (algebra != "blas" || serial_dot || gradient_copies != 1))
        throw std::invalid_argument(
            "resident JK scratch requires BLAS response without serial/scatter probes");
      CudaDfResponseBuffers generated_buffers;
      const bool regenerate_raw = source_dense_borrow && !borrowed->resident_raw.data;
      if (regenerate_raw) {
        // Generation and transpose use only already-borrowed full buffers.
        // The source index selects the current batch item; this temporary view
        // is valid for this response only, not a cache shared between items.
        const auto status = generate_cuda_density_fitting_raw_tile(
            source, source_index, 0, n * n, 0, a, -1, stream_handle, borrowed->staging_weights,
            detail);
        if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
        if (status != GENERATIVEQC_STATUS_SUCCESS) throw std::runtime_error(detail);
        cuda_df::launch_gather_auxiliary_tile_kernel(
            dim3(cuda_df::blocks_for(n * n * a)), dim3(cuda_df::kThreads), 0, arena.stream, n * n,
            a, 0, 0, a, borrowed->staging_weights, borrowed->raw_auxiliary_major);
        check(cudaGetLastError());
        generated_buffers = *borrowed;
        generated_buffers.resident_raw = {borrowed->raw_auxiliary_major,
                                          n,
                                          a,
                                          n * n,
                                          n,
                                          1,
                                          device_metric->owner_identity,
                                          *device_metric};
        borrowed = &generated_buffers;
        arena.stats.recomputed_value_bytes += n * n * a * sizeof(double);
        arena.stats.value_slices += a;
        runtime::cuda_trace::trace_counter("response_generated_raw_bytes",
                                           n * n * a * sizeof(double));
      }
      if (borrowed && !borrowed->resident_raw.data && !packed_borrow) {
        arena.stats.host_to_device_bytes += raw_a.size_bytes();
        arena.stats.tensor_host_to_device_bytes += raw_a.size_bytes();
        arena.stats.value_slices += a;
        ++arena.stats.uploads;
      }
      if (borrowed && borrowed->resident_raw.data) {
        runtime::cuda_trace::trace_counter("raw_value_upload_bytes", 0);
        runtime::cuda_trace::trace_counter("raw_value_bulk_uploads", 0);
        runtime::cuda_trace::trace_counter("raw_value_reused_bytes",
                                           regenerate_raw ? 0 : n * n * a * sizeof(double));
        runtime::cuda_trace::trace_counter("raw_value_owner_identity",
                                           borrowed->resident_raw.owner_identity);
      }
      // Every fitted-panel route, including one full-width panel, reads the
      // whitened owner instead. Merely
      // receiving a packed raw view does not establish any raw-value traffic.
      if (packed_raw && (borrowed || !whitened)) {
        runtime::cuda_trace::trace_counter("raw_packed_value_reused_bytes",
                                           packed_raw->pair_count * a * sizeof(double));
        runtime::cuda_trace::trace_counter("raw_value_owner_identity", packed_raw->owner_identity);
      }
      std::function<void(std::size_t, std::size_t, double*, double*)> source_panel_reader;
      const char* source_projection_control = std::getenv("GENERATIVEQC_DF_SOURCE_PROJECTION");
      const std::string_view source_projection =
          source_projection_control ? source_projection_control : "auto";
      if (source_projection != "auto" && source_projection != "batched")
        throw std::invalid_argument("GENERATIVEQC_DF_SOURCE_PROJECTION requires auto or batched");
      if (source_projection == "batched") {
        if (!source || !owned_occupied || whitened)
          throw std::invalid_argument(
              "batched source projection requires an admitted raw occupied response");
        source_panel_reader = [&](std::size_t begin, std::size_t count, double* panels,
                                  double* staging) {
          const auto status = generate_cuda_density_fitting_raw_tile(
              source, source_index, 0, n * n, begin, count, -1, stream_handle, staging, detail);
          if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
          if (status != GENERATIVEQC_STATUS_SUCCESS) throw std::runtime_error(detail);
          cuda_df::launch_gather_auxiliary_tile_kernel(dim3(cuda_df::blocks_for(n * n * count)),
                                                       dim3(cuda_df::kThreads), 0, arena.stream,
                                                       n * n, count, 0, 0, count, staging, panels);
          check(cudaGetLastError());
          arena.stats.recomputed_value_bytes += n * n * count * sizeof(double);
          arena.stats.value_slices += count;
          runtime::cuda_trace::trace_counter("response_batched_raw_source_calls", 1);
          runtime::cuda_trace::trace_counter("response_batched_raw_source_values", n * n * count);
        };
        owned_buffers.read_occupied_panels = &source_panel_reader;
      }
      std::function<void(std::size_t, std::size_t, double*)> read_fitted;
      std::function<void(std::size_t, std::size_t, double*)> raw_coulomb_reader;
      std::function<void(const double*, double*)> raw_charge_reader;
      std::function<void(const double*, const double*, double)> raw_derivative_consumer;
      std::function<void(const double*, double)> raw_metric_consumer;
      if (raw_coulomb && coulomb_policy == "auto" && raw_charge) {
        // Recompute from the exact density frame supplied to this force call.
        // The value owner's stream and identity were checked before allocation;
        // its E/H storage remains charged to that owner, never to this arena.
        if (raw_charge->device_bytes >
            std::numeric_limits<std::size_t>::max() - arena.stats.borrowed_device_bytes)
          throw std::bad_alloc();
        arena.stats.borrowed_device_bytes += raw_charge->device_bytes;
        runtime::cuda_trace::trace_counter("response_md_charge_borrowed_bytes",
                                           raw_charge->device_bytes);
        raw_charge_reader = [&](const double* density, double* charge) {
          const auto status = raw_charge->submit(raw_charge->context, density, charge, detail);
          if (status != GENERATIVEQC_STATUS_SUCCESS) throw RawChargeFailure{status};
          runtime::cuda_trace::trace_counter("response_md_charge_calls", 1);
        };
        if (raw_charge->derivative && !mixed_shell && gradient_copies == 1 && !shell_diagnostics &&
            !screening_features && shell_target == 0) {
          raw_derivative_consumer = [&](const double* density, const double* potential,
                                        double coefficient) {
            runtime::cuda_trace::TraceRegion contraction("three_center_md_derivative",
                                                         arena.stream);
            const auto status = raw_charge->derivative(raw_charge->context, density, potential,
                                                       coefficient, derivative_output, detail);
            if (status != GENERATIVEQC_STATUS_SUCCESS) throw RawChargeFailure{status};
            runtime::cuda_trace::trace_counter("response_md_derivative_calls", 1);
          };
        }
        if (raw_charge->metric_derivative && !mixed_shell && gradient_copies == 1 &&
            !shell_diagnostics && !screening_features && shell_target == 0) {
          raw_metric_consumer = [&](const double* potential, double coefficient) {
            runtime::cuda_trace::TraceRegion contraction("metric_md_derivative", arena.stream);
            const auto status = raw_charge->metric_derivative(
                raw_charge->context, potential, coefficient, derivative_output, detail);
            if (status != GENERATIVEQC_STATUS_SUCCESS) throw RawChargeFailure{status};
            runtime::cuda_trace::trace_counter("response_md_metric_derivative_calls", 1);
            runtime::cuda_trace::trace_counter("response_metric_weight_elements_avoided", a * a);
          };
        }
      } else if (raw_coulomb && packed_raw && coulomb_policy == "auto") {
        // A raw resident owner must feed the charge contraction directly.
        // Regenerating auxiliary panels here repeats all source integrals even
        // though the immutable packed A was already authenticated above. The
        // ordinary raw matrix interval is dead during charge preparation and
        // can hold folded D; the response retains its own metric-vector solve.
        const auto bytes = packed_raw->pair_count * a * sizeof(double);
        if (bytes > std::numeric_limits<std::size_t>::max() - arena.stats.borrowed_device_bytes)
          throw std::bad_alloc();
        arena.stats.borrowed_device_bytes += bytes;
        raw_charge_reader = [&](const double* density, double* charge) {
          auto* packed_density = workspace + 4 * a * a;
          cuda_df::launch_pack_df_density(arena.stream, n, density, packed_density);
          check(cudaGetLastError());
          const double one = 1, zero = 0;
          const auto status = generativeqc_tensor::submit_column_gemv(
              {reinterpret_cast<cublasHandle_t>(blas_handle), false, static_cast<int>(a),
               static_cast<int>(packed_raw->pair_count), &one, packed_raw->data,
               static_cast<int>(a), packed_density, 1, &zero, charge, 1});
          if (status != CUBLAS_STATUS_SUCCESS) throw CudaDfResponseBlasFailure{status};
          runtime::cuda_trace::trace_counter("response_resident_raw_charge_calls", 1);
          runtime::cuda_trace::trace_counter("response_resident_raw_charge_values",
                                             packed_raw->pair_count * a);
        };
      } else if (raw_coulomb && coulomb_policy != "slices") {
        // The response owns a tile-sized weight interval that is dead during
        // charge preparation. Emit the source's native pair-major panel there;
        // the charge GEMM consumes it before either the next read or W emission.
        raw_coulomb_reader = [&](std::size_t begin, std::size_t count, double* values) {
          const auto status = generate_cuda_density_fitting_raw_tile(
              source, source_index, 0, n * n, begin, count, -1, stream_handle, values, detail);
          if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
          if (status != GENERATIVEQC_STATUS_SUCCESS) throw std::runtime_error(detail);
          arena.stats.recomputed_value_bytes += n * n * count * sizeof(double);
          arena.stats.value_slices += count;
        };
      }
      if (whitened && !borrowed && !owned_occupied) {
        // The forward plan already owns this immutable tensor. Reading it is
        // an explicit borrow, not extra response allocation or raw regeneration.
        // Full-width panels must use the same reader: falling back to raw A
        // would regenerate every Q solely because more scratch is available.
        const auto bytes = whitened->pair_count * a * sizeof(double);
        arena.stats.borrowed_device_bytes += bytes;
        runtime::cuda_trace::trace_counter("response_borrowed_whitened_bytes", bytes);
        read_fitted = [&, root_ready = false](std::size_t begin, std::size_t count,
                                              double* values) mutable {
          const double* fitted_response_root = device_metric->inverse_square_root;
          if (whitened->factor_response_root) {
            fitted_response_root = whitened->factor_response_root;
          } else if (whitened->spectral_basis) {
            // Full-rank panel response never writes the first metric interval.
            // Prepare R there on the first actual read: pure-J response uses
            // its vector-only map and need not prepare this unused panel map.
            if (!root_ready) {
              cuda_df::launch_spectral_response_root(arena.stream, a, device_metric->eigenvectors,
                                                     device_metric->eigenvalues, workspace);
              check(cudaGetLastError());
              root_ready = true;
            }
            fitted_response_root = workspace;
          }
          runtime::cuda_trace::TraceRegion projection("response_fitted_panel_projection",
                                                      arena.stream);
          const double one = 1, zero = 0;
          const auto ai = static_cast<int>(a), mi = static_cast<int>(n * n);
          const auto handle = reinterpret_cast<cublasHandle_t>(blas_handle);
          const auto checked = [](cublasStatus_t status) {
            if (status != CUBLAS_STATUS_SUCCESS) throw CudaDfResponseBlasFailure{status};
          };
          if (!whitened->packed_pairs) {
            // Public C[ij,Q] is column-major [Q,ij]. Emit [ij,P] directly
            // into the bounded auxiliary-major panel used by the response.
            checked(generativeqc_tensor::submit_column_gemm(
                {handle, true, false, mi, static_cast<int>(count), ai, &one, whitened->data, ai,
                 fitted_response_root + begin * a, ai, &zero, values, mi}));
            runtime::cuda_trace::trace_counter("response_fitted_panel_gemms", 1);
          } else {
            // Project the whole packed panel with GEMM into the tail of its
            // dense destination. Expand Q in ascending order after staging
            // that Q's packed values in the existing spare AO matrix. The end
            // of dense slice Q never exceeds the start of packed slice Q+1:
            // (Q+1)*matrix <= count*(matrix-pairs)+(Q+1)*pairs. Thus expansion
            // cannot destroy an unread later slice, including a short tail.
            // Staging the current slice also excludes in-kernel read/write
            // aliases while avoiding one full-tensor GEMV per output Q.
            const auto pairs = whitened->pair_count;
            auto* packed_panel = values + count * (n * n - pairs);
            auto* packed_values = workspace + 4 * a * a;
            checked(generativeqc_tensor::submit_column_gemm(
                {handle, true, false, static_cast<int>(pairs), static_cast<int>(count), ai, &one,
                 whitened->data, ai, fitted_response_root + begin * a, ai, &zero, packed_panel,
                 static_cast<int>(pairs)}));
            for (std::size_t p = 0; p < count; ++p) {
              check(cudaMemcpyAsync(packed_values, packed_panel + p * pairs, pairs * sizeof(double),
                                    cudaMemcpyDeviceToDevice, arena.stream));
              cuda_df::launch_unpack_df_values(arena.stream, n, 1, 0, n, 0, 1, true, packed_values,
                                               values + p * n * n);
            }
            check(cudaGetLastError());
            runtime::cuda_trace::trace_counter("response_fitted_panel_gemms", 1);
            runtime::cuda_trace::trace_counter("response_fitted_unpack_staging_copies", count);
            runtime::cuda_trace::trace_counter("response_fitted_unpack_staging_bytes",
                                               count * pairs * sizeof(double));
          }
          runtime::cuda_trace::trace_counter("response_fitted_panel_calls", 1);
          runtime::cuda_trace::trace_counter("response_inverse_applied_factor_elements",
                                             count * n * n);
          runtime::cuda_trace::trace_counter("response_fitted_projection_flops",
                                             2 * a * whitened->pair_count * count);
        };
      } else if (source && device_metric->full_rank && !borrowed && !owned_occupied &&
                 !single_fitted_tensor && !raw_coulomb && tile < a) {
        // Corrected or arbitrary densities need no SCF-factor lease. Keep all
        // eigendirections of a small AO-pair block until after division by
        // lambda, then emit only the requested public auxiliary columns of
        // B=A*M^-1. Applying an explicit inverse to a raw Gram is unstable.
        // The bounded full-rank contraction keeps only workspace[aa:2*aa]
        // live for bar_M; these two other metric matrices are dead scratch.
        // W and the fitted output remain disjoint throughout every reread.
        auto* raw = workspace + 2 * a * a;
        auto* projected = workspace + 3 * a * a;
        const auto pair_tile = std::min(a, n * n);
        runtime::cuda_trace::trace_counter("response_streamed_general_factor_first", 1);
        runtime::cuda_trace::trace_counter("response_streamed_fitting_scratch_bytes",
                                           2 * a * a * sizeof(double));
        runtime::cuda_trace::trace_counter("response_streamed_fitting_pair_tile", pair_tile);
        read_fitted = [&, raw, projected, pair_tile](std::size_t begin, std::size_t count,
                                                     double* values) {
          runtime::cuda_trace::TraceRegion projection("response_streamed_fitted_panel",
                                                      arena.stream);
          const double one = 1, zero = 0;
          const auto ai = static_cast<int>(a), mi = static_cast<int>(n * n);
          const auto handle = reinterpret_cast<cublasHandle_t>(blas_handle);
          const auto checked = [](cublasStatus_t status) {
            if (status != CUBLAS_STATUS_SUCCESS) throw CudaDfResponseBlasFailure{status};
          };
          for (std::size_t pair = 0; pair < n * n; pair += pair_tile) {
            const auto pairs = std::min(pair_tile, n * n - pair);
            const auto status = generate_cuda_density_fitting_raw_tile(
                source, source_index, pair, pairs, 0, a, -1, stream_handle, raw, detail);
            if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
            if (status != GENERATIVEQC_STATUS_SUCCESS) throw std::runtime_error(detail);
            arena.stats.recomputed_value_bytes += pairs * a * sizeof(double);
            ++arena.stats.value_slices;
            // Raw [pair,P] is column-major [P,pair]. Divide Q^T*A before
            // the public-axis rotation, then write [pair,output_P] directly
            // into the auxiliary-major fitted panel with leading n*n.
            checked(generativeqc_tensor::submit_column_gemm(
                {handle, true, false, ai, static_cast<int>(pairs), ai, &one,
                 device_metric->eigenvectors, ai, raw, ai, &zero, projected, ai}));
            cuda_df::launch_scale_metric_projection(arena.stream, a, pairs,
                                                    device_metric->eigenvalues, false, projected);
            check(cudaGetLastError());
            checked(generativeqc_tensor::submit_column_gemm(
                {handle, true, true, static_cast<int>(pairs), static_cast<int>(count), ai, &one,
                 projected, ai, device_metric->eigenvectors + begin, ai, &zero, values + pair,
                 mi}));
            runtime::cuda_trace::trace_counter("response_fitted_panel_gemms", 2);
          }
          // Every fitted-panel request regenerates one full logical raw
          // tensor. Capture/trace counts must not disguise these rereads as
          // one pass over the complete response or as clean endpoint timing.
          runtime::cuda_trace::trace_counter("response_streamed_fitting_raw_passes", 1);
          runtime::cuda_trace::trace_counter("response_fitted_panel_calls", 1);
          runtime::cuda_trace::trace_counter("response_inverse_applied_factor_elements",
                                             count * n * n);
          runtime::cuda_trace::trace_counter("response_fitted_projection_flops",
                                             2 * n * n * a * (a + count));
        };
      }
      // The spectral projection reads raw slices monotonically, before any
      // derivative weights are written. Keep one packed auxiliary panel in
      // that otherwise dead weight interval; its tile*pairs elements fit in
      // the already charged tile*n*n allocation even for a one-column tile.
      // This cache belongs to this response call and shares its stream, so a
      // warm replay or a changed geometry cannot reuse stale integrals.
      std::size_t spectral_raw_begin = a, spectral_raw_count = 0;
      std::function<void(std::size_t, std::size_t, double*)> spectral_raw_panels;
      if (spectral_occupied && source && !raw_coulomb) {
        spectral_raw_panels = [&](std::size_t begin, std::size_t count, double* values) {
          auto* packed = workspace + (source_fixed_elements - n * n);
          if (begin < spectral_raw_begin ||
              begin + count > spectral_raw_begin + spectral_raw_count) {
            spectral_raw_begin = begin;
            spectral_raw_count = std::min(tile, a - begin);
            const auto status = generate_cuda_density_fitting_packed_raw_tile(
                source, source_index, 0, n * (n + 1) / 2, begin, spectral_raw_count, stream_handle,
                packed, detail);
            if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
            if (status != GENERATIVEQC_STATUS_SUCCESS) throw std::runtime_error(detail);
            arena.stats.recomputed_value_bytes +=
                n * (n + 1) / 2 * spectral_raw_count * sizeof(double);
            runtime::cuda_trace::trace_counter("response_spectral_packed_raw_panels", 1);
          }
          cuda_df::launch_unpack_df_values(arena.stream, n, spectral_raw_count, 0, n,
                                           begin - spectral_raw_begin, count, true, packed, values);
          check(cudaGetLastError());
          runtime::cuda_trace::trace_counter("response_spectral_packed_raw_slices", count);
        };
      }
      check(contract_cuda_df_response_weights(
          n, a, terms, densities, *device_metric, consume_tile, workspace, arena.stream,
          reinterpret_cast<cublasHandle_t>(blas_handle), serial_dot, algebra == "blas",
          [&](std::size_t p, double* values) {
            if (whitened_response && borrowed && borrowed->resident_raw.data) {
              // The validated raw owner preserves discarded metric directions.
              // Reuse it without borrowing mutable forward J/K work buffers.
              check(cudaMemcpyAsync(values, borrowed->resident_raw.data + p * n * n,
                                    n * n * sizeof(double), cudaMemcpyDeviceToDevice,
                                    arena.stream));
              runtime::cuda_trace::trace_counter("raw_value_cache_hits", 1);
              runtime::cuda_trace::trace_counter("raw_value_reuse_bytes", n * n * sizeof(double));
            } else if (packed_raw) {
              cuda_df::launch_unpack_df_values(arena.stream, n, a, 0, n, p, 1, true,
                                               packed_raw->data, values);
              check(cudaGetLastError());
              runtime::cuda_trace::trace_counter("raw_packed_unpacked_elements", n * n);
            } else if (spectral_occupied && source) {
              // Generate a bounded panel once, then unpack each requested Q
              // into the disjoint raw AO slice used by C^T*A*C. Auxiliary
              // columns remain contiguous per packed pair, including tails.
              // The admitted fixed count includes the separately allocated density.
              // The packed panel begins after the spectral workspace alone.
              auto* packed = workspace + (source_fixed_elements - n * n);
              if (p < spectral_raw_begin || p - spectral_raw_begin >= spectral_raw_count) {
                spectral_raw_begin = p;
                spectral_raw_count = std::min(tile, a - p);
                const auto status = generate_cuda_density_fitting_packed_raw_tile(
                    source, source_index, 0, n * (n + 1) / 2, p, spectral_raw_count, stream_handle,
                    packed, detail);
                if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
                if (status != GENERATIVEQC_STATUS_SUCCESS) throw std::runtime_error(detail);
                arena.stats.recomputed_value_bytes +=
                    n * (n + 1) / 2 * spectral_raw_count * sizeof(double);
                runtime::cuda_trace::trace_counter("response_spectral_packed_raw_panels", 1);
              }
              cuda_df::launch_unpack_df_values(arena.stream, n, spectral_raw_count, 0, n,
                                               p - spectral_raw_begin, 1, true, packed, values);
              check(cudaGetLastError());
              runtime::cuda_trace::trace_counter("response_spectral_packed_raw_slices", 1);
            } else if (source) {
              const auto status = generate_cuda_density_fitting_raw_tile(
                  source, source_index, 0, n * n, p, 1, -1, stream_handle, values, detail);
              if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
              if (status != GENERATIVEQC_STATUS_SUCCESS) throw std::runtime_error(detail);
              arena.stats.recomputed_value_bytes += n * n * sizeof(double);
            } else {
              const unsigned raw_panel =
                  raw_panels.data ? raw_panels.prepare(p, raw_a, arena.stream, n) : 0;
              if (!probe.empty()) {
                runtime::cuda_trace::TraceRegion wait("raw_value_prior_stream_wait", arena.stream);
                check(cudaStreamSynchronize(arena.stream));
                ++arena.stats.stream_synchronizations;
                runtime::cuda_trace::trace_counter("raw_probe_prior_stream_drains", 1);
              }
              if (packed_slice.data) {
                runtime::cuda_trace::TraceRegion gather("raw_value_host_gather", arena.stream);
                runtime::host_trace::Region host_gather("df_raw_value_host_gather", n);
                for (std::size_t ij = 0; ij < n * n; ++ij)
                  packed_slice.data[ij] = raw_a[ij * a + p];
                host_gather.finish();
                runtime::cuda_trace::trace_counter("raw_probe_gather_elements", n * n);
              }
              // raw_a is caller-owned [mu*nu,P], live until the bridge drains
              // its stream. Gather a column directly into existing device
              // scratch; no host response matrix or full raw GPU copy is made.
              runtime::cuda_trace::TraceRegion upload("raw_value_slice_upload", arena.stream);
              if (raw_panels.data) {
                check(cudaMemcpyAsync(values, raw_panels.column(raw_panel, p),
                                      n * n * sizeof(double), cudaMemcpyHostToDevice,
                                      arena.stream));
                raw_panels.record(raw_panel, arena.stream);
              } else if (packed_slice.data)
                check(cudaMemcpyAsync(values, packed_slice.data, n * n * sizeof(double),
                                      cudaMemcpyHostToDevice, arena.stream));
              else
                check(cudaMemcpy2DAsync(values, sizeof(double), raw_a.data() + p,
                                        a * sizeof(double), sizeof(double), n * n,
                                        cudaMemcpyHostToDevice, arena.stream));
              arena.stats.host_to_device_bytes += n * n * sizeof(double);
              arena.stats.tensor_host_to_device_bytes += n * n * sizeof(double);
              ++arena.stats.uploads;
              runtime::cuda_trace::trace_counter("raw_value_upload_bytes", n * n * sizeof(double));
            }
            ++arena.stats.value_slices;
          },
          [&](unsigned kind, runtime::StridedRange range, std::size_t count,
              const double* weights) {
            const bool metric_weights = kind == 1;
            const auto stride = kind == 2 ? n * (n + 1) / 2 : n * n;
            runtime::cuda_trace::TraceRegion derivatives(
                metric_weights ? "metric_center_derivative_contraction"
                               : "three_center_derivative_contraction",
                arena.stream);
            runtime::cuda_trace::trace_counter(
                metric_weights ? "metric_derivative_weights" : "three_center_derivative_weights",
                count);
            runtime::cuda_trace::trace_counter(metric_weights
                                                   ? "metric_derivative_weight_bytes"
                                                   : "three_center_derivative_weight_bytes",
                                               count * sizeof(double));
            if (shell_execution && !metric_weights) {
              const auto panel_count = count / stride;
              if (screening_features) {
                const auto features = prepare_screening_buffer(
                    screening_feature_weights, screening_feature_capacity, count, arena);
                check(cudaMemcpyAsync(features.data(), weights, count * sizeof(double),
                                      cudaMemcpyDeviceToHost, arena.stream));
                arena.stats.device_to_host_bytes += count * sizeof(double);
                check(cudaStreamSynchronize(arena.stream));
                ++arena.stats.stream_synchronizations;
                runtime::cuda_trace::trace_maximum("screening_feature_host_capacity_bytes",
                                                   screening_feature_capacity * sizeof(double));
                runtime::cuda_trace::trace_counter("screening_feature_weight_d2h_bytes",
                                                   count * sizeof(double));
                runtime::cuda_trace::trace_counter("screening_feature_stream_drains", 1);
                trace_df_weight_histogram(*shell_o, *shell_x, range.offset, panel_count, n,
                                          std::span<const double>(features), derivative_pairs,
                                          full_shell_domain);
              }
              if (shell_diagnostics) {
                char panel_name[96];
                std::snprintf(panel_name, sizeof(panel_name), "shell_work_panel_%zu_%zu",
                              range.offset, panel_count);
                runtime::cuda_trace::trace_counter(panel_name, 1);
              }
              if (primitive_buckets) {
                runtime::host_trace::Region grouping("df_shell_signature_dispatch", n);
                // Products of compact shell slices are implicit task queues: no
                // shell-triple descriptors, device prefix/scatter, or readback.
                std::vector<DfShellBasisView> auxiliary_groups;
                auxiliary_groups.reserve(shell_x->signature_groups.size());
                for (std::size_t gc = 0; gc < shell_x->signature_groups.size(); ++gc)
                  auxiliary_groups.push_back(
                      shell_x->signature_group(gc, range.offset, panel_count));
                if (signature_packets) {
                  std::vector<DfShellBasisView> orbital_groups;
                  orbital_groups.reserve(shell_o->signature_groups.size());
                  for (std::size_t g = 0; g < shell_o->signature_groups.size(); ++g)
                    orbital_groups.push_back(shell_o->signature_group(g));
                  runtime::cuda_trace::trace_maximum(
                      "signature_packet_host_view_bytes",
                      (orbital_groups.capacity() + auxiliary_groups.capacity()) *
                          sizeof(DfShellBasisView));
                  check(launch_df_shell_derivative_packets(
                      orbital_groups, auxiliary_groups, r, range.offset, panel_count, weights,
                      derivative_output, shell_counters, arena.stream, full_shell_domain,
                      shell_variant, derivative_pairs, shell_diagnostics, mixed_shell,
                      precision_work));
                } else {
                  std::size_t signature_launches = 0;
                  for (std::size_t ga = 0; ga < shell_o->signature_groups.size(); ++ga) {
                    const auto& a_group = shell_o->signature_groups[ga];
                    for (std::size_t gb = 0; gb < shell_o->signature_groups.size(); ++gb) {
                      const auto& b_group = shell_o->signature_groups[gb];
                      if (derivative_pairs != DfDerivativePairs::full &&
                          (a_group.angular < b_group.angular ||
                           (a_group.angular == b_group.angular && ga < gb)))
                        continue;
                      const auto first = shell_o->signature_group(ga);
                      const auto second = shell_o->signature_group(gb);
                      for (std::size_t gc = 0; gc < shell_x->signature_groups.size(); ++gc) {
                        const auto lc = shell_x->signature_groups[gc].angular;
                        if (!auxiliary_groups[gc].count[lc] ||
                            (!full_shell_domain &&
                             (a_group.angular > 1 || b_group.angular > 1 || lc > 1 ||
                              a_group.angular + b_group.angular + lc == 0)))
                          continue;
                        check(launch_df_shell_derivative_group(
                            first, second, auxiliary_groups[gc], r, range.offset, panel_count,
                            weights, derivative_output, shell_counters, arena.stream,
                            full_shell_domain, shell_variant, derivative_pairs,
                            derivative_pairs != DfDerivativePairs::full && ga == gb,
                            shell_diagnostics, mixed_shell, precision_work));
                        ++signature_launches;
                      }
                    }
                  }
                  runtime::cuda_trace::trace_counter("three_center_primitive_signature_launches",
                                                     signature_launches);
                }
              } else {
                check(launch_df_shell_derivative_panel(
                    shell_o->view, shell_x->panel(range.offset, panel_count), r, range.offset,
                    panel_count, weights, derivative_output, shell_counters, arena.stream,
                    full_shell_domain, shell_variant, derivative_pairs, shell_diagnostics,
                    mixed_shell, precision_work));
              }
              runtime::cuda_trace::trace_counter("three_center_shell_panels", 1);
            }
            const bool complete_metric = metric_weights && metric_shells && !schedule &&
                                         gradient_copies == 1 && !range.offset && count == a * a &&
                                         range.column_stride == 1 &&
                                         range.row_stride == range.row_length;
            if (metric_weights)
              runtime::cuda_trace::trace_counter("metric_derivative_shell_panels",
                                                 complete_metric ? 1 : 0);
            if (complete_metric)
              check(launch_df_metric_shell_derivative(metric_shells->view, metric_table, r, weights,
                                                      derivative_output, arena.stream));
            else if (metric_weights || !shell_execution || !full_shell_domain)
              check(launch_df_derivative_tile(
                  o, x, r, kind, range, count, weights, schedule, derivative_output, arena.stream,
                  0, result.size(), gradient_copies,
                  shell_execution && !full_shell_domain && !metric_weights, expansion_terms, false,
                  range_omega));
            ++arena.stats.tiles;
            arena.stats.device_response_bytes += count * sizeof(double);
          },
          borrowed, raw_a, packed_pairs,
          packed_pairs ? std::span<const std::int64_t>(shell_x->offsets)
                       : std::span<const std::int64_t>{},
          packed_block_rows, read_fitted, single_fitted_tensor,
          owned_occupied ? &owned_buffers : nullptr,
          coulomb_policy != "panels" ? whitened : nullptr, raw_coulomb,
          spectral_raw_panels ? spectral_raw_panels : raw_coulomb_reader, raw_charge_reader,
          raw_derivative_consumer, compact_fitted_metric_workspace, raw_metric_consumer,
          spectral_occupied ? &occupied->factors[0] : nullptr));
      if (gradient_copies > 1) {
        runtime::cuda_trace::TraceRegion reduction("gradient_probe_shard_reduction", arena.stream);
        // Each column is already a complete contracted atom gradient, not an
        // AO-element or nuclear-coordinate derivative tensor. The shared BLAS
        // provider sums these bounded copies on the same owning stream.
        const double alpha = 1.0, beta = 0.0;
        const auto status = generativeqc_tensor::submit_column_gemv(
            {reinterpret_cast<cublasHandle_t>(blas_handle), false, static_cast<int>(result.size()),
             static_cast<int>(gradient_copies), &alpha, derivative_output,
             static_cast<int>(result.size()), ones, 1, &beta, output, 1});
        if (status != CUBLAS_STATUS_SUCCESS) throw CudaDfResponseBlasFailure{status};
      }
    } else {
      const auto weight_tile =
          std::min({std::size_t{65536}, std::max(n * n * a, a * a),
                    (maximum_bytes - arena.stats.device_bytes) / sizeof(double)});
      if (!weight_tile) throw std::bad_alloc();
      auto* weights = static_cast<double*>(arena.allocate(weight_tile * sizeof(double)));
      arena.stats.weight_tile_elements = weight_tile;
      preparation.finish();
      runtime::cuda_trace::TraceRegion host_weights("host_response_weights", arena.stream);
      const auto weight_stats = contract_density_fitting_response_weights(
          n, a, metric, inverse, terms, relative_threshold, maximum_bytes - arena.stats.host_bytes,
          maximum_auxiliary_tile,
          [&](std::size_t p, std::span<double> values) {
            // Source-backed execution requires device_metric above. This
            // compatibility adapter can only read caller-owned host values.
            runtime::cuda_trace::TraceRegion gather("host_raw_three_center_gather", arena.stream);
            runtime::cuda_trace::trace_counter("raw_value_cache_hits", 1);
            runtime::cuda_trace::trace_counter("raw_value_reuse_bytes", n * n * sizeof(double));
            for (std::size_t ij = 0; ij < n * n; ++ij) values[ij] = raw_a[ij * a + p];
          },
          [&](unsigned kind, runtime::StridedRange range, std::span<const double> host_weights) {
            runtime::cuda_trace::TraceRegion weight_uploads(
                "host_response_uploads_and_synchronization", arena.stream);
            bool drained = false;
            auto drain = [&] {
              if (!drained) (void)cudaStreamSynchronize(arena.stream);
            };
            runtime::ResourceScopeExit drain_before_host_reuse(drain);
            for (std::size_t begin = 0; begin < host_weights.size(); begin += weight_tile) {
              const auto count = std::min(weight_tile, host_weights.size() - begin);
              check(cudaMemcpyAsync(weights, host_weights.data() + begin, count * sizeof(double),
                                    cudaMemcpyHostToDevice, arena.stream));
              arena.stats.host_to_device_bytes += count * sizeof(double);
              arena.stats.response_host_to_device_bytes += count * sizeof(double);
              ++arena.stats.uploads;
              runtime::cuda_trace::TraceRegion derivatives(
                  kind ? "metric_center_derivative_contraction"
                       : "three_center_derivative_contraction",
                  arena.stream);
              runtime::cuda_trace::trace_counter(
                  kind ? "metric_derivative_weight_bytes" : "three_center_derivative_weight_bytes",
                  count * sizeof(double));
              // One upload holding the complete metric uses the same shell kernel.
              const bool complete_metric =
                  kind == 1 && metric_shells && !schedule && !begin && count == a * a &&
                  !range.offset && range.column_stride == 1 && range.row_stride == range.row_length;
              if (kind == 1)
                runtime::cuda_trace::trace_counter("metric_derivative_shell_panels",
                                                   complete_metric ? 1 : 0);
              if (complete_metric)
                check(launch_df_metric_shell_derivative(metric_shells->view, metric_table, r,
                                                        weights, output, arena.stream));
              else
                check(launch_df_derivative_tile(o, x, r, kind, range, count, weights, schedule,
                                                output, arena.stream, begin, 0, 1, false,
                                                expansion_terms, false, range_omega));
              ++arena.stats.tiles;
            }
            // The adapter reuses this host span after returning. Drain all its
            // uploads before that mutation, even on pageable-memory CUDA paths.
            check(cudaStreamSynchronize(arena.stream));
            ++arena.stats.stream_synchronizations;
            drained = true;
          });
      arena.stats.host_bytes += weight_stats.host_peak_bytes;
      arena.stats.value_slices = weight_stats.value_slices;
      arena.stats.auxiliary_weight_tile = weight_stats.auxiliary_tile;
    }
    runtime::cuda_trace::TraceRegion output_transfer("response_output_and_synchronization",
                                                     arena.stream);
    arena.stats.device_to_host_bytes += detailed_shell_work.readback_bytes;
    arena.stats.stream_synchronizations += detailed_shell_work.stream_drains;
    if (precision_work) {
      check(cudaMemcpyAsync(observed_precision_work.data(), precision_work,
                            sizeof(observed_precision_work), cudaMemcpyDeviceToHost, arena.stream));
      arena.stats.device_to_host_bytes += sizeof(observed_precision_work);
    }
    if (shell_counters) {
      check(cudaMemcpyAsync(observed_shell_work.data(), shell_counters, sizeof(observed_shell_work),
                            cudaMemcpyDeviceToHost, arena.stream));
      arena.stats.device_to_host_bytes += sizeof(observed_shell_work);
    }
    if (screen_counters) {
      check(cudaMemcpyAsync(observed_screen_work.data(), screen_counters,
                            sizeof(observed_screen_work), cudaMemcpyDeviceToHost, arena.stream));
      arena.stats.device_to_host_bytes += sizeof(observed_screen_work);
    }
    if (shell_screen_counters) {
      check(cudaMemcpyAsync(observed_shell_screen_work.data(), shell_screen_counters,
                            sizeof(observed_shell_screen_work), cudaMemcpyDeviceToHost,
                            arena.stream));
      arena.stats.device_to_host_bytes += sizeof(observed_shell_screen_work);
    }
    if (resident_force) {
      resident_force->consume({resident_force->kind, CudaDerivativeConvention::EnergyGradient,
                               device, stream_handle, output, 3 * atoms, 1});
    } else {
      check(cudaMemcpyAsync(result.data(), output, result.size() * sizeof(double),
                            cudaMemcpyDeviceToHost, arena.stream));
      arena.stats.device_to_host_bytes += result.size() * sizeof(double);
    }
    check(cudaStreamSynchronize(arena.stream));
    ++arena.stats.stream_synchronizations;
    arena.completed = true;
    if (shell_counters) {
      constexpr const char* names[]{"shell_triples_visited",
                                    "shell_triples_nonzero",
                                    "shell_public_weights_nonzero",
                                    "shell_primitive_products",
                                    "shell_cartesian_component_products",
                                    "shell_public_weights_consumed"};
      for (unsigned i = 0; i < observed_shell_work.size(); ++i)
        runtime::cuda_trace::trace_counter(names[i], observed_shell_work[i]);
    }
    if (screen_counters) {
      runtime::cuda_trace::trace_counter("screening_000_primitives_considered",
                                         observed_screen_work[0]);
      runtime::cuda_trace::trace_counter("screening_000_primitives_skipped",
                                         observed_screen_work[1]);
      runtime::cuda_trace::trace_counter("screening_000_primitives_executed",
                                         observed_screen_work[0] - observed_screen_work[1]);
      runtime::cuda_trace::trace_counter("screening_000_shell_tasks_skipped",
                                         observed_screen_work[2]);
    }
    if (shell_screen_counters) {
      runtime::cuda_trace::trace_counter("screening_shell_tasks_considered",
                                         observed_shell_screen_work[0]);
      runtime::cuda_trace::trace_counter("screening_shell_tasks_skipped",
                                         observed_shell_screen_work[1]);
      runtime::cuda_trace::trace_counter("screening_shell_primitive_products_skipped",
                                         observed_shell_screen_work[2]);
    }
    runtime::cuda_trace::trace_counter("host_to_device_bytes", arena.stats.host_to_device_bytes);
    runtime::cuda_trace::trace_counter("tensor_host_to_device_bytes",
                                       arena.stats.tensor_host_to_device_bytes);
    runtime::cuda_trace::trace_counter("response_host_to_device_bytes",
                                       arena.stats.response_host_to_device_bytes);
    runtime::cuda_trace::trace_counter("device_to_host_bytes", arena.stats.device_to_host_bytes);
    runtime::cuda_trace::trace_counter("stream_synchronizations",
                                       arena.stats.stream_synchronizations);
    runtime::cuda_trace::trace_counter("atom_coordinates", 3 * atoms);
    if (!std::all_of(result.begin(), result.end(), [](double x) { return std::isfinite(x); }))
      throw std::runtime_error("nonfinite generated DF-HF gradient");
    if (precision_work) {
      arena.stats.precision_work_collected = true;
      std::copy(observed_precision_work.begin(), observed_precision_work.end(),
                arena.stats.precision_work.begin());
    }
    if (!resident_force) gradient.swap(result);
    if (resources) *resources = arena.stats;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const CudaFailure& error) {
    detail = std::string("generated DF-HF CUDA failure: ") + cudaGetErrorString(error.status);
    return error.status == cudaErrorMemoryAllocation ? GENERATIVEQC_STATUS_OUT_OF_MEMORY
                                                     : GENERATIVEQC_STATUS_CUDA_ERROR;
  } catch (const RawChargeFailure& error) {
    return error.status;
  } catch (const CudaDfResponseBlasFailure& error) {
    detail = "generated DF-HF metric response cuBLAS failure (status " +
             std::to_string(static_cast<int>(error.status)) + ")";
    return error.status == CUBLAS_STATUS_ALLOC_FAILED ? GENERATIVEQC_STATUS_OUT_OF_MEMORY
                                                      : GENERATIVEQC_STATUS_CUDA_ERROR;
  } catch (const std::bad_alloc&) {
    detail = "generated DF-HF response exceeded its allocation budget";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (const std::invalid_argument& error) {
    detail = error.what();
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  } catch (const std::exception& error) {
    detail = error.what();
    return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
  }
}
}  // namespace generativeqc::scf
