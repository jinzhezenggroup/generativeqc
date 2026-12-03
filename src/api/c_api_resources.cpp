#include <algorithm>
#include <array>
#include <cstdio>
#include <exception>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>

#include "api/error.hpp"
#include "api/handles.hpp"
#include "api/host_resources.hpp"
#include "api/ks_correction_resources.h"
#include "api/ks_cpu_df_host_budget.hpp"
#include "dft/cuda_stationary_capacity.hpp"
#include "dft/dispersion/d3_runtime.hpp"
#include "dft/dispersion/d4_resources.hpp"
#include "dft/dispersion/d4_runtime.hpp"
#include "dft/grid.hpp"
#include "dft/host_force_resources.hpp"
#include "dft/scf_diagnostic.hpp"
#include "generated_ecp_ao.cuh"
#include "integrals/ecp.hpp"
#include "integrals/s_integrals.hpp"
#include "methods/batch_capabilities.hpp"
#include "methods/dft_method.hpp"
#include "methods/dft_method_preparation.hpp"
#include "methods/method.hpp"
#include "molecule/basis.hpp"
#include "runtime/bounded_workspace.hpp"
#include "runtime/residency_boundaries.hpp"
#include "runtime/residency_df.hpp"
#include "runtime/residency_observer.hpp"
#include "runtime/resource_ledger.hpp"
#include "runtime/resource_usage.hpp"
#include "scf/cuda_batch.hpp"
#include "scf/density_fitting.hpp"
#include "scf/df_fock_capacity.hpp"
#include "scf/fleet.hpp"
#include "scf/hf_cuda_resources.hpp"
#include "scf/hf_df_resources.hpp"
#include "scf/hf_host_resources.hpp"
#include "scf/initial_guess/huckel_capacity.hpp"
#include "scf/ks_device_resources.hpp"
#include "scf/ks_direct_fock_host_capacity.hpp"
#include "scf/ks_host_resources.hpp"
#include "scf/preliminary_guess.hpp"

#if GENERATIVEQC_HAS_CUDA
#include "dft/cuda_ks.hpp"
#include "dft/cuda_xc.hpp"
#include "dft/nonlocal_correlation/vv10_runtime.hpp"
#include "generated_libxc_semilocal_cuda_registry.hpp"
#include "r2scan_cuda_domain.hpp"
#include "scf/cuda/matrix_library.hpp"
#include "scf/cuda_direct_jk.hpp"
#endif

namespace generativeqc::api {

void CpuKsHostAdmission::append_direct_d3(const core::System& system) {
  using namespace dft::dispersion;
  if (system.atoms.size() > kD3ReplayAtomLimit ||
      std::ranges::any_of(system.atoms, [](const auto& atom) {
        return atom.atomic_number < 1 || atom.atomic_number > 86;
      }))
    throw methods::MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                               "CPU Direct Hessian host admission excludes this D3 domain");
  const auto atoms = static_cast<std::uint32_t>(system.atoms.size());
  const auto layout =
      ks_d3_resource_usage(GENERATIVEQC_BACKEND_CPU_REFERENCE, std::span(&atoms, 1));
  // The retained correction can coexist with both primal and derivative scratch.
  fleet_.add_retained(runtime::size_add(layout.plan_host_bytes, layout.execution_host_bytes));
}

}  // namespace generativeqc::api

extern "C" {

generativeqc_status generativeqc_ks_d3_resource_query_v1(
    generativeqc_backend backend, const std::uint32_t* atom_counts, std::uint32_t system_count,
    generativeqc_d3_runtime_diagnostic* output) {
  if (!atom_counts || !system_count || !output) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(output)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  try {
    const auto r = generativeqc::dft::dispersion::ks_d3_resource_usage(
        backend, std::span(atom_counts, system_count));
    const generativeqc_d3_runtime_diagnostic candidate{
        output->struct_size,    output->abi_version, backend,        r.plan_host_bytes,
        r.execution_host_bytes, r.device_bytes,      r.table_bytes,  r.workspace_bytes,
        r.maximum_bytes,        r.total_atoms,       r.system_count, r.maximum_atoms};
    *output = candidate;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(nullptr);
  }
}

generativeqc_status generativeqc_ks_d4_resource_query_v1(
    generativeqc_backend backend, const std::uint32_t* atom_counts, std::uint32_t system_count,
    generativeqc_d4_runtime_diagnostic* output) {
  if (!atom_counts || !system_count || !output) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(output)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  try {
    const auto r = generativeqc::dft::dispersion::ks_d4_resource_usage(
        backend, std::span(atom_counts, system_count));
    generativeqc_d4_runtime_diagnostic candidate{};
    candidate.struct_size = output->struct_size;
    candidate.abi_version = output->abi_version;
    candidate.backend = backend;
    candidate.plan_host_bytes = r.plan_host_bytes;
    candidate.execution_host_bytes = r.execution_host_bytes;
    candidate.device_bytes = r.device_bytes;
    candidate.table_bytes = r.table_bytes;
    candidate.workspace_bytes = r.workspace_bytes;
    candidate.maximum_bytes = r.maximum_bytes;
    candidate.total_atoms = r.total_atoms;
    candidate.system_count = r.system_count;
    candidate.maximum_atoms = r.maximum_atoms;
    candidate.worker_blocks = r.worker_blocks;
    candidate.workspace_slots = r.workspace_slots;
    *output = candidate;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(nullptr);
  }
}

generativeqc_status generativeqc_resource_ks_r2scan3c_v1(generativeqc_backend backend,
                                                         const std::uint32_t* atom_counts,
                                                         std::uint32_t system_count,
                                                         std::uint64_t* output, std::size_t count) {
  if (!atom_counts || !system_count || !output || count != 8)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
#if !GENERATIVEQC_HAS_CUDA
  if (backend == GENERATIVEQC_BACKEND_CUDA) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
  try {
    const auto layout = generativeqc::dft::dispersion::ks_r2scan3c_resource_usage(
        backend, std::span(atom_counts, system_count));
    const std::array<std::uint64_t, 8> result{
        layout.d4.plan_host_bytes, layout.d4.execution_host_bytes, layout.d4.device_bytes,
        layout.d4.table_bytes,     layout.d4.workspace_bytes,      layout.gcp_host_bytes,
        layout.gcp_device_bytes,   layout.minimum_maximum_bytes};
    std::ranges::copy(result, output);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(nullptr);
  }
}

/** Private allocation-free standalone D4 schedule query, shared with prepare.
 * Six capacities followed by worker slots. Invalid/below-budget requests leave
 * every output unchanged; this is correction capacity, not method admission.
 */
int generativeqc_resource_d4_layout_v1(int backend, std::uint64_t systems, std::uint64_t atoms,
                                       std::uint64_t maximum_atoms, std::uint64_t maximum_bytes,
                                       std::uint64_t* values, std::size_t count) {
  if (!values || count != 7 || (backend != 0 && backend != 1)) return -1;
  try {
    const auto r = generativeqc::dft::dispersion::d4_resource_usage(
        static_cast<generativeqc_backend>(backend), systems, atoms, maximum_atoms, maximum_bytes);
    const std::array<std::uint64_t, 7> result{
        r.plan_host_bytes, r.execution_host_bytes,
        r.device_bytes,    r.table_bytes,
        r.workspace_bytes, r.plan_host_bytes + r.execution_host_bytes + r.device_bytes,
        r.workspace_slots};
    std::copy(result.begin(), result.end(), values);
    return 0;
  } catch (const std::exception&) {
    return -1;
  }
}

/** Private allocation-free compact topology query. Each row is an already
 * expanded contraction, not an element template. The scalar AO rules are the
 * same ones used by normalized systems; no coefficients, coordinates, provider
 * or scientific arrays are accessed. Output is transactional on invalid input
 * or count overflow. Results are public AOs, Cartesian AOs, shells, primitives
 * and maximum angular momentum, bounded by size_t and signed-int64 metadata.
 * Counts do not establish complete allocation authority. */
int generativeqc_resource_basis_shape_v1(const std::uint32_t* angular_momenta,
                                         const std::uint64_t* primitive_counts,
                                         std::size_t shell_count, int representation,
                                         std::uint64_t* output, std::size_t count) {
  if (!angular_momenta || !primitive_counts || !shell_count || !output || count != 5 ||
      (representation != GENERATIVEQC_BASIS_CARTESIAN &&
       representation != GENERATIVEQC_BASIS_SPHERICAL))
    return 1;
  std::array<std::uint64_t, 5> result{0, 0, shell_count, 0, 0};
  const auto maximum = std::min<std::uint64_t>(std::numeric_limits<std::size_t>::max(),
                                               std::numeric_limits<std::int64_t>::max());
  if (shell_count > maximum) return 1;
  for (std::size_t index = 0; index < shell_count; ++index) {
    const auto angular = angular_momenta[index];
    const auto aos = generativeqc::molecule::shell_ao_count(angular, representation);
    const auto cartesian = generativeqc::molecule::cartesian_count(angular);
    const auto primitives = primitive_counts[index];
    if (!aos || !cartesian || !primitives || aos > maximum - result[0] ||
        cartesian > maximum - result[1] || primitives > maximum - result[3])
      return 1;
    result[0] += aos;
    result[1] += cartesian;
    result[3] += primitives;
    result[4] = std::max(result[4], static_cast<std::uint64_t>(angular));
  }
  std::copy(result.begin(), result.end(), output);
  return 0;
}

/** Private allocation-free D3 layout query, shared with D3Plan::prepare().
 * Six outputs: plan host, execution host, device, tables, workspace and total
 * retained bytes. CUDA is a selector only, including in CPU-only libraries.
 * Invalid selectors, shapes and schemas leave the output untouched.
 */
int generativeqc_resource_d3_layout_v1(int backend, std::uint64_t systems, std::uint64_t atoms,
                                       std::uint64_t maximum_atoms, std::uint64_t* values,
                                       std::size_t value_count) {
  if (!values || value_count != 6 || (backend != 0 && backend != 1)) return -1;
  try {
    const auto usage = generativeqc::dft::dispersion::d3_resource_usage(
        static_cast<generativeqc_backend>(backend), systems, atoms, maximum_atoms);
    const std::array<std::uint64_t, 6> inventory{
        usage.plan_host_bytes,
        usage.execution_host_bytes,
        usage.device_bytes,
        usage.table_bytes,
        usage.workspace_bytes,
        usage.plan_host_bytes + usage.execution_host_bytes + usage.device_bytes};
    std::copy(inventory.begin(), inventory.end(), values);
    return 0;
  } catch (const std::exception&) {
    return -1;
  }
}

/** Read immutable source tags from this actual library, with no CUDA or heap
 * work. Null is an unknown tag, not an inferred role/payload classification. */
const char* generativeqc_residency_boundary_name_v1(std::uint64_t category, std::uint64_t value) {
  if (const auto* name = generativeqc::runtime::df_residency_boundary_name(category, value))
    return name;
  return generativeqc::runtime::residency_boundary_name(category, value);
}

/** Bind a private observation-only callback on the current submitting thread.
 * The caller keeps its callback/code/context alive through unbind. No CUDA or
 * allocation is performed, and a second observer cannot replace the first. */
int generativeqc_residency_observer_bind_v1(generativeqc::runtime::ResidencyObserver callback,
                                            void* context) {
  return generativeqc::runtime::bind_residency_observer(callback, context);
}

/** Only the matching owner can detach; retain dispatch errors for the receipt.
 * Exceptions or recursive callbacks are observation failures, not solver errors. */
int generativeqc_residency_observer_unbind_v1(generativeqc::runtime::ResidencyObserver callback,
                                              void* context, std::uint64_t* errors) {
  return generativeqc::runtime::unbind_residency_observer(callback, context, errors);
}

/** Private prepared-request ledger. Creating it performs no CUDA operation. */
void* generativeqc_resource_ledger_create_v1(std::size_t bytes, int device) {
  if (device < 0) return nullptr;
  try {
    auto ledger = std::make_shared<generativeqc::runtime::DeviceResourceLedger>();
    ledger->limit = bytes;
    ledger->device = device;
    ledger->declared_peak = bytes;
    return new std::shared_ptr<generativeqc::runtime::DeviceResourceLedger>(std::move(ledger));
  } catch (const std::bad_alloc&) {
    return nullptr;
  }
}

void generativeqc_resource_ledger_destroy_v1(void* handle) {
  delete static_cast<std::shared_ptr<generativeqc::runtime::DeviceResourceLedger>*>(handle);
}

/** Bind only within an active, synchronous observation. Reset the peak to
 * retained live state so warm replay measurements include pre-existing caches.
 */
int generativeqc_resource_ledger_bind_v1(void* handle) {
  using namespace generativeqc::runtime;
  if (!cpu_resource_observation.active || active_device_resource_ledger || handle == nullptr)
    return 1;
  return bind_device_resource_ledger(*static_cast<std::shared_ptr<DeviceResourceLedger>*>(handle))
             ? 0
             : 1;
}

int generativeqc_resource_ledger_read_v1(void* handle, std::uint64_t* values) {
  if (handle == nullptr || values == nullptr) return 1;
  const auto& ledger =
      *static_cast<std::shared_ptr<generativeqc::runtime::DeviceResourceLedger>*>(handle);
  std::lock_guard<std::mutex> lock(generativeqc::runtime::device_resource_mutex);
  values[0] = ledger->live;
  values[1] = ledger->peak;
  values[2] = ledger->allocations;
  values[3] = ledger->rejected;
  return 0;
}

/** Preserve the four-field v1 ABI; v2 adds successful cumulative requested bytes.
 * All five counters share one locked snapshot. An overflow is unobservable,
 * not a wrapped zero-byte replay or a reason to fail numerical execution. */
int generativeqc_resource_ledger_read_v2(void* handle, std::uint64_t* values, std::size_t count) {
  if (handle == nullptr || values == nullptr || count != 5) return 1;
  const auto& ledger =
      *static_cast<std::shared_ptr<generativeqc::runtime::DeviceResourceLedger>*>(handle);
  std::lock_guard<std::mutex> lock(generativeqc::runtime::device_resource_mutex);
  if (ledger->requested_bytes_overflow) return 1;
  values[0] = ledger->live;
  values[1] = ledger->peak;
  values[2] = ledger->allocations;
  values[3] = ledger->rejected;
  values[4] = ledger->requested_bytes;
  return 0;
}

/** Keep numeric v1/v2 observations unchanged. The separate v3 admission receipt
 * reports limit, numeric live/peak, retained-provider reserved/peak and their
 * simultaneously live admission peak. Reservations are not measured allocations. */
int generativeqc_resource_ledger_read_v3(void* handle, std::uint64_t* values, std::size_t count) {
  if (!handle || !values || count != 6) return 1;
  const auto& ledger =
      *static_cast<std::shared_ptr<generativeqc::runtime::DeviceResourceLedger>*>(handle);
  std::lock_guard<std::mutex> lock(generativeqc::runtime::device_resource_mutex);
  const std::array<std::uint64_t, 6> snapshot{ledger->limit,
                                              ledger->live,
                                              ledger->peak,
                                              ledger->provider_reserved,
                                              ledger->provider_reservation_peak,
                                              ledger->admission_peak};
  std::copy(snapshot.begin(), snapshot.end(), values);
  return 0;
}

/** Additional per-controller capacity, never a method/property admission bit.
 * Shape-only and CUDA-context-free, including unbuilt-profile rejection. Output
 * is grid numeric/provider allowance, stationary minimum/cached arenas, combined
 * minimum/cached admission, tile points, geometry lanes and geometry threads.
 * Callers retain the legacy plan for unsupported contexts until public cutover. */
int generativeqc_resource_stationary_cuda_v1(const char* profile, std::size_t atoms,
                                             std::size_t aos, std::size_t primitives,
                                             std::size_t points, std::size_t tile_points,
                                             std::uint64_t* values, std::size_t count) {
  if (!profile || !values || count != 9) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto* binding = generativeqc::dft::cuda_stationary_binding(profile);
  if (!binding) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  try {
    const auto capacity = generativeqc::dft::cuda_stationary_capacity(
        *binding, atoms, aos, primitives, points, tile_points);
    const auto snapshot = generativeqc::dft::cuda_stationary_capacity_values(capacity);
    std::copy(snapshot.begin(), snapshot.end(), values);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const std::bad_alloc&) {
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (const std::exception&) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
}

/** Allocation-free model discovery for clients that have no molecule yet.
 * This is an upper bound, not permission to bypass prepared-item admission. */
generativeqc_status generativeqc_ks_stationary_cuda_model_available_v1(
    const generativeqc_method_descriptor* descriptor, int* available) {
  if (!descriptor || !available) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(descriptor)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  try {
    *available = generativeqc::methods::detail::dft_cuda_stationary_model_available(*descriptor);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(nullptr);
  }
}

/** Private shape-only planner authority. Unlike the raw-profile query this
 * parses the production descriptor and shares prepared scientific admission.
 * Unsupported/invalid/unbuilt contexts never mutate the nine-field output. */
static generativeqc_status resource_ks_stationary_cuda(
    const generativeqc_method_descriptor* descriptor, const std::uint64_t* shape,
    std::size_t shape_count, std::uint64_t* values, std::size_t count,
    std::span<const std::uint32_t> elements,
    std::optional<generativeqc::core::BasisRepresentation> representation = std::nullopt) {
  if (!descriptor || !shape || shape_count != 7 || !values || count != 9)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(descriptor) ||
      (descriptor->initial_guess &&
       !generativeqc::api::valid_descriptor(descriptor->initial_guess)))
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  try {
    generativeqc::dft::CudaStationaryCapacity capacity;
    std::string detail;
    const auto status = generativeqc::methods::detail::dft_cuda_stationary_capacity(
        *descriptor, std::span<const std::uint64_t>(shape, shape_count), capacity, detail, elements,
        representation);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto snapshot = generativeqc::dft::cuda_stationary_capacity_values(capacity);
    std::copy(snapshot.begin(), snapshot.end(), values);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(nullptr);
  }
}

generativeqc_status generativeqc_resource_ks_stationary_cuda_v1(
    const generativeqc_method_descriptor* descriptor, const std::uint64_t* shape,
    std::size_t shape_count, std::uint64_t* values, std::size_t count) {
  return resource_ks_stationary_cuda(descriptor, shape, shape_count, values, count, {});
}

/** Exact ragged-grid receipt from metadata, without rebinding systems or CUDA. */
GENERATIVEQC_API generativeqc_status generativeqc_resource_ks_stationary_cuda_v2(
    const generativeqc_method_descriptor* descriptor, const std::uint64_t* shape,
    std::size_t shape_count, const std::uint32_t* elements, std::size_t element_count,
    std::uint64_t* values, std::size_t count) {
  if (!shape || shape_count != 7 || !elements || !element_count || element_count != shape[0])
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  return resource_ks_stationary_cuda(descriptor, shape, shape_count, values, count,
                                     {elements, element_count});
}

/** A topology receipt for layout-bound profiles, still without CUDA or SCF. */
GENERATIVEQC_API generativeqc_status generativeqc_resource_ks_stationary_cuda_v3(
    const generativeqc_method_descriptor* descriptor, const std::uint64_t* shape,
    std::size_t shape_count, const std::uint32_t* elements, std::size_t element_count,
    std::int32_t representation, std::uint64_t* values, std::size_t count) {
  if (!shape || shape_count != 7 || !elements || !element_count || element_count != shape[0] ||
      (representation != GENERATIVEQC_BASIS_CARTESIAN &&
       representation != GENERATIVEQC_BASIS_SPHERICAL))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  return resource_ks_stationary_cuda(descriptor, shape, shape_count, values, count,
                                     {elements, element_count}, representation);
}

/** Snapshot retained owners and reserve journal slots before a replay begins.
 * A capture handle survives ledger-handle destruction and cached-buffer frees.
 * This is observation-only storage; it never selects a resource/solver route. */
void* generativeqc_resource_journal_create_v1(void* handle, std::size_t capacity) {
  using namespace generativeqc::runtime;
  if (handle == nullptr || capacity == 0 || capacity > (1u << 20)) return nullptr;
  const auto& ledger = *static_cast<std::shared_ptr<DeviceResourceLedger>*>(handle);
  try {
    auto journal = std::make_shared<DeviceAllocationJournal>();
    journal->limit = capacity;
    journal->events.reserve(capacity);
    std::lock_guard<std::mutex> lock(device_resource_mutex);
    if (ledger->active || ledger->journal) return nullptr;
    const auto owners =
        std::count_if(device_allocation_owners.begin(), device_allocation_owners.end(),
                      [&](const auto& entry) { return entry.second.ledger == ledger; });
    if (static_cast<std::size_t>(owners) > capacity) return nullptr;
    journal->initial.reserve(owners);
    for (const auto& entry : device_allocation_owners) {
      if (entry.second.ledger == ledger)
        journal->initial.push_back({0, entry.second.generation, entry.second.bytes});
    }
    std::sort(
        journal->initial.begin(), journal->initial.end(),
        [](const auto& first, const auto& second) { return first.generation < second.generation; });
    auto* capture = new std::shared_ptr<DeviceAllocationJournal>(journal);
    ledger->journal = std::move(journal);
    return capture;
  } catch (const std::bad_alloc&) {
    return nullptr;
  }
}

/** Return initial-owner count, event count, dropped events and recording flag.
 * Records are triples (kind, allocation generation, requested bytes), initial
 * owners first. A null/zero record buffer queries the required size. A short
 * buffer returns 2 and leaves its records untouched; state is always atomic. */
int generativeqc_resource_journal_read_v1(void* handle, std::uint64_t* records, std::size_t count,
                                          std::uint64_t* state) {
  using namespace generativeqc::runtime;
  if (handle == nullptr || state == nullptr || (records == nullptr && count != 0)) return 1;
  const auto& journal = *static_cast<std::shared_ptr<DeviceAllocationJournal>*>(handle);
  std::lock_guard<std::mutex> lock(device_resource_mutex);
  state[0] = journal->initial.size();
  state[1] = journal->events.size();
  state[2] = journal->dropped;
  state[3] = journal->recording;
  if (records == nullptr) return 0;
  if (count < 3 * (journal->initial.size() + journal->events.size())) return 2;
  std::size_t index = 0;
  const auto copy = [&](const auto& events) {
    for (const auto& event : events) {
      records[index++] = event.kind;
      records[index++] = event.generation;
      records[index++] = event.bytes;
    }
  };
  copy(journal->initial);
  copy(journal->events);
  return 0;
}

/** Stop recording without changing allocation ownership or CUDA visibility. */
void generativeqc_resource_journal_destroy_v1(void* handle) {
  using namespace generativeqc::runtime;
  if (handle == nullptr) return;
  auto* capture = static_cast<std::shared_ptr<DeviceAllocationJournal>*>(handle);
  {
    std::lock_guard<std::mutex> lock(device_resource_mutex);
    (*capture)->recording = false;
  }
  delete capture;
}

/** Allocation-inventory contract implemented by resources_hf.py. Increment
 * when changing CPU allocation shapes/lifetimes beyond those documented
 * bounds. The current object-capacity allowance is validated on LP64 hosts.
 */
int generativeqc_cpu_resource_inventory_version_v1() { return sizeof(void*) == 8 ? 1 : 0; }

/** Simultaneously live numeric storage of the bounded CPU compatibility
 * force consumer, not an SCF reservation or a process RSS bound. The two
 * generated schedule extents are supplied by the consumer that owns them.
 * Publish the ordered block table only after every size check succeeds. */
GENERATIVEQC_API int generativeqc_resource_ks_cpu_compat_force_inventory_v1(
    std::size_t aos, std::size_t atoms, std::size_t primitives, std::size_t grid_points,
    std::size_t ecp_terms, std::size_t maximum_angular, unsigned sp_shells, std::size_t tile_points,
    std::size_t primitive_tile, std::size_t integral_terms, std::size_t range_sources, int fitted,
    int nonlocal_correlation, std::size_t dispatch_entries, std::size_t primitive_record_bytes,
    std::uint64_t* output, std::size_t count) {
  if (!output || count != 9 || sp_shells > 3 || (fitted != 0 && fitted != 1) ||
      (nonlocal_correlation != 0 && nonlocal_correlation != 1))
    return 1;
  if (range_sources > 2) return 2;
  if (maximum_angular > (fitted ? 3U : 2U)) return 3;
  if (grid_points > 1'000'000) return 5;

  using generativeqc::runtime::size_add;
  using generativeqc::runtime::size_mul;
  try {
    // Both ECP grids can coexist with one radial shell's AO samples.
    constexpr auto polar = generativeqc::generated::ecp_refined_polar_points;
    constexpr auto sphere = 2 * polar * polar;
    constexpr auto radial = generativeqc::generated::ecp_refined_radial_points;
    const auto square = size_mul(aos, aos);
    const auto packed =
        size_add(size_mul(3, atoms), size_add(size_mul(2, primitives), size_mul(16, aos)));
    const auto snapshot =
        size_add(size_add(size_add(256, size_mul(8, size_add(atoms, aos))), size_mul(20, square)),
                 size_add(packed, size_add(size_mul(6, grid_points), size_mul(5, ecp_terms))));
    std::uint64_t ecp = 0;
    if (ecp_terms) {
      // Reserve both the checked-grid compatibility lifetime and the native
      // analytic provider. This query cannot identify the radial operator.
      if (generativeqc_resource_ecp_workspace_v1(aos, aos, atoms, primitives, ecp_terms, 0, &ecp))
        return 6;
      const auto grid_metadata =
          size_add(size_add(sphere + radial, aos), size_add(primitives, ecp_terms));
      const auto panels = size_mul(32, size_mul(square, size_add(1, size_mul(3, atoms))));
      const auto radial_layer = size_mul(32 * (sphere + 16), aos);
      const auto checked_grid =
          size_add(size_add(panels, radial_layer), size_add(size_mul(384, grid_metadata), 4096));
      ecp = std::max(ecp, static_cast<std::uint64_t>(checked_grid));
      ecp = std::max(
          ecp, static_cast<std::uint64_t>(
                   generativeqc::integrals::checked_ecp_cpu_grid_derivative_capacity(aos, atoms)));
      // In the compact source the UKS density sum and the publication candidate
      // can coexist with the full provider lifetime.
      ecp = size_add(ecp, size_mul(sizeof(double), size_add(square, size_mul(12, atoms))));
    }

    // The generic provider is operator-frozen. Direct s/p AOT plans can
    // coexist with it; fitted shapes do not stage component-specific plans.
    auto range_bytes =
        range_sources
            ? size_mul(range_sources,
                       size_add(256U << 10, size_mul(8, size_add(12, size_mul(3, atoms)))))
            : 0;
    if (range_sources && !fitted && maximum_angular <= 1) {
      const unsigned labels = (sp_shells & 1U) + 3U * ((sp_shells >> 1U) & 1U);
      const auto staging = size_add(size_mul(primitive_tile, primitive_record_bytes),
                                    size_add(3 * 13 * 8, primitive_record_bytes));
      range_bytes = size_add(range_bytes,
                             size_mul(range_sources * labels * labels * labels * labels, staging));
    }

    std::size_t nonlocal_bytes = 0;
    if (nonlocal_correlation) {
      // The existing per-point allowance covers traversal arrays and the pair
      // plan. Also reserve the AO jet tile, its scratch, and the Becke workspace.
      const auto ao_tile = size_mul(10, size_mul(aos, std::min(tile_points, grid_points)));
      const auto becke = size_add(generativeqc::dft::partition_derivative_elements(atoms), 1);
      // Four native XYZ blocks, plus two copies of three published XYZ blocks
      // and the two-word caller receipt (see cpu_nonlocal_compat_gradient).
      const auto components = size_add(size_mul(30, atoms), 2);
      const auto geometry = size_add(size_add(size_mul(4, aos), becke), components);
      nonlocal_bytes = size_mul(
          sizeof(double),
          size_add(size_add(size_mul(40, grid_points), square), size_add(ao_tile, geometry)));
    }

    // Snapshot/export copies and previous XC tile stay live across phases.
    const std::array<std::uint64_t, 9> blocks{
        size_add(size_mul(64, snapshot),
                 size_mul(1024, size_add(size_add(1, atoms), size_add(aos, primitives)))),
        size_mul(8, size_add(size_mul(size_add(size_mul(128, aos), 256), tile_points),
                             size_mul(64, square))),
        size_mul(8, size_add(size_add(size_mul(40, primitive_tile), size_mul(128, integral_terms)),
                             size_mul(256, atoms))),
        range_bytes,
        fitted ? 0 : size_mul(3 * 8, size_add(dispatch_entries, size_add(size_mul(3, aos), 46))),
        32U << 20,
        ecp,
        size_mul(192, size_mul(atoms, size_add(square, integral_terms))),
        nonlocal_bytes};
    constexpr auto maximum_bytes =
        static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    if (std::ranges::any_of(blocks, [](auto bytes) { return bytes > maximum_bytes; })) return 6;
    std::copy(blocks.begin(), blocks.end(), output);
    return 0;
  } catch (const std::overflow_error&) {
    return 6;
  }
}

/** Shape-only ECP bound from the same generated policy as execution.
 * Output is transactional; neither grids, AO matrices nor a CUDA context are
 * constructed. CPU metadata cannot distinguish analytic from checked-grid
 * operators, so reserve the larger bound. CUDA retains its radial tile bound. */
int generativeqc_resource_ecp_workspace_v1(std::size_t nao, std::size_t cartesian_nao,
                                           std::size_t atoms, std::size_t primitives,
                                           std::size_t terms, int cuda, std::uint64_t* output) {
  if (!output || (cuda != 0 && cuda != 1)) return 1;
  if (!terms) {
    *output = 0;
    return 0;
  }
  if (!nao || !cartesian_nao || !atoms) return 1;
  try {
    using generativeqc::runtime::size_add;
    using generativeqc::runtime::size_mul;
    const auto polar = generativeqc::generated::ecp_refined_polar_points;
    const auto radial = generativeqc::generated::ecp_refined_radial_points;
    const auto points = size_mul(2, size_mul(polar, polar));
    const auto ordinal = nao > std::numeric_limits<unsigned>::max()
                             ? std::numeric_limits<unsigned>::max()
                             : static_cast<unsigned>(nao);
    const auto tile = cuda ? generativeqc::generated::ecp_cuda_radial_tile(ordinal, polar) : 1;
    auto bytes = size_mul(
        32, size_mul(size_mul(cartesian_nao, cartesian_nao), size_add(1, size_mul(3, atoms))));
    bytes = size_add(bytes,
                     size_mul(32, size_mul(size_mul(tile, cartesian_nao), size_add(points, 16))));
    auto metadata = size_add(points, radial);
    metadata = size_add(metadata, cartesian_nao);
    metadata = size_add(metadata, primitives);
    metadata = size_add(metadata, terms);
    bytes = size_add(bytes, size_add(size_mul(256, metadata), 4096));
    if (!cuda) {
      auto analytic = size_mul(
          48, size_mul(size_mul(cartesian_nao, cartesian_nao), size_add(1, size_mul(3, atoms))));
      analytic = size_add(analytic,
                          size_mul(8, generativeqc::generated::ecp_gaussian_max_scratch_doubles));
      analytic = size_add(analytic, 144 * (32 + 225 * 8));
      analytic = size_add(analytic, 2 * 43 * 100 * 16 + 100 * 6 * 8);
      analytic = size_add(analytic, size_mul(256, terms));
      analytic = size_add(analytic, size_mul(4096, std::min(primitives, cartesian_nao)));
      bytes = std::max(bytes, analytic);
    }
    if (bytes > static_cast<std::uint64_t>(INT64_MAX)) return 1;
    *output = bytes;
    return 0;
  } catch (const std::overflow_error&) {
    return 1;
  }
}

/** KS v1 host bounds use LP64 metadata and a 128-byte iteration-record
 * allowance. Keep this separate from HF's derivative-inclusive inventory. */
int generativeqc_ks_resource_inventory_version_v1() {
  return sizeof(void*) == 8 && sizeof(generativeqc::dft::ScfIteration) <= 128 ? 1 : 0;
}

/** Shape-only default envelopes for the bounded CUDA compatibility force
 * consumer. Also returns the expanded envelope and the Direct tile crossover
 * so an explicit caller budget can use the same policy without being raised.
 * Available in host-only builds: this query does not claim CUDA admission. */
GENERATIVEQC_API generativeqc_status generativeqc_resource_ks_cuda_force_limits_v1(
    std::size_t atoms, int fitted, int all_electron, std::uint64_t* output, std::size_t count) {
  if (!atoms || (fitted != 0 && fitted != 1) || (all_electron != 0 && all_electron != 1) ||
      !output || count != 5)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  constexpr std::uint64_t expanded_device = 1ULL << 30, expanded_host = 512ULL << 20;
  constexpr std::size_t direct_min_atoms = 96, fitted_min_atoms = 48;
  const bool direct_expanded = all_electron && atoms >= direct_min_atoms;
  const bool expanded = fitted ? all_electron && atoms >= fitted_min_atoms : direct_expanded;
  const std::array<std::uint64_t, 5> values{
      expanded ? expanded_device : 512ULL << 20, expanded ? expanded_host : 256ULL << 20,
      expanded_device, expanded_host, static_cast<std::uint64_t>(direct_expanded)};
  std::copy(values.begin(), values.end(), output);
  return GENERATIVEQC_STATUS_SUCCESS;
}

/** Point-program-aware inventory, including tau-dependent work/feature panels.
 * This shape-only query shares the allocator's actual layout and creates no
 * CUDA context. XC includes the borrowed-grid arena and retained MolecularGrid;
 * J/K uses the existing allocator-owned first-order provider storage.
 * The legacy v1 boolean selector remains a compatible adapter. */
#if GENERATIVEQC_HAS_CUDA
static std::size_t ks_cuda_xc_and_grid_bytes(std::size_t nao, std::size_t atoms,
                                             std::size_t primitives, std::size_t points,
                                             std::size_t spins, std::uint32_t functional,
                                             std::size_t tile_points) {
  const auto xc = generativeqc::dft::cuda_xc_layout_shape(
      atoms, primitives, nao, points, functional, spins == 2, tile_points, false,
      generativeqc::dft::CudaXcAoPrecision::Fp64, 1.0, 1.0, true);
  // The borrowed grid owns a fifth array (atomic weights) for derivatives.
  return generativeqc::runtime::size_add(
      xc.device_bytes, generativeqc::dft::cuda_resident_grid_bytes(points, atoms));
}
#endif

int generativeqc_resource_ks_cuda_v2(std::size_t nao, std::size_t atoms, std::size_t shells,
                                     std::size_t primitives, std::size_t points,
                                     std::size_t diis_history, std::size_t spins,
                                     std::size_t functional, std::size_t tile_points,
                                     std::uint64_t* output, std::size_t count) {
  if (!output || count != 3 || diis_history > 64 || (spins != 1 && spins != 2) ||
      functional > std::numeric_limits<std::uint32_t>::max())
    return 1;
#if GENERATIVEQC_HAS_CUDA
  try {
    const auto state = generativeqc::dft::cuda_ks_state_bytes(nao, spins, diis_history);
    const auto xc_and_grid = ks_cuda_xc_and_grid_bytes(
        nao, atoms, primitives, points, spins, static_cast<std::uint32_t>(functional), tile_points);
    // Match preparation exactly, including an explicitly bounded automatic
    // force package. Missing force artifacts retain the energy-only storage.
    const auto* automatic = generativeqc::dft::generated::automatic_cuda_point_entry(
        static_cast<std::uint32_t>(functional));
    const auto direct = generativeqc::scf::cuda_direct_coulomb_device_bytes(
        1, nao, atoms, shells, primitives,
        automatic ? generativeqc::dft::automatic_stationary_derivative_order(
                        static_cast<std::uint32_t>(functional), automatic->domain_version,
                        static_cast<std::uint32_t>(spins))
                  : 1U);
    output[0] = state;
    output[1] = xc_and_grid;
    output[2] = direct;
    return 0;
  } catch (...) {
    return 1;
  }
#else
  return 2;
#endif
}

/** Mutable rebuild state and shared-grid XC storage. Radial source capacity
 * is queried separately; neither K matrix implies how its integrals are built. */
int generativeqc_resource_ks_cuda_rebuild_v1(std::size_t nao, std::size_t atoms,
                                             std::size_t primitives, std::size_t points,
                                             std::size_t diis_history, std::size_t spins,
                                             std::size_t functional, std::size_t tile_points,
                                             std::size_t exchange, std::size_t range_correction,
                                             std::uint64_t* output, std::size_t count) {
  if (!output || count != 2 || diis_history > 64 || (spins != 1 && spins != 2) || exchange > 1 ||
      range_correction > 1 || functional > std::numeric_limits<std::uint32_t>::max())
    return 1;
#if GENERATIVEQC_HAS_CUDA
  try {
    const auto state = generativeqc::dft::cuda_ks_rebuild_state_bytes(
        nao, spins, diis_history, exchange != 0, range_correction != 0);
    const auto xc = ks_cuda_xc_and_grid_bytes(nao, atoms, primitives, points, spins,
                                              static_cast<std::uint32_t>(functional), tile_points);
    output[0] = state;
    output[1] = xc;
    return 0;
  } catch (...) {
    return 1;
  }
#else
  return 2;
#endif
}

/** Authoritative CPU VV10/rVV10 pair admission query matching Vv10Plan::prepare.
 * Returns [admission_bytes, retained_bytes] where admission_bytes is the exact
 * 12-array Vv10Plan::resource_usage requirement checked against nonlocal_limit
 * and retained_bytes is the 6-array persistent Vv10Plan footprint. */
GENERATIVEQC_API generativeqc_status generativeqc_resource_ks_cpu_nonlocal_v1(
    std::size_t points, std::size_t tile_points, std::uint64_t nonlocal_limit,
    std::uint64_t* output, std::size_t count) {
  if (!output || count != 2 || !points || points > std::numeric_limits<std::uint32_t>::max() / 3u ||
      !tile_points || tile_points > std::numeric_limits<std::uint32_t>::max() || !nonlocal_limit)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  try {
    using namespace generativeqc;
    const auto vv10 = dft::nlc::Vv10Plan::resource_usage(
        GENERATIVEQC_BACKEND_CPU_REFERENCE, static_cast<std::uint32_t>(points),
        static_cast<std::uint32_t>(tile_points), nonlocal_limit);
    if (vv10.workspace_bytes > nonlocal_limit) return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    const auto retained = runtime::size_mul(static_cast<std::uint64_t>(points), 48u);
    output[0] = vv10.workspace_bytes;
    output[1] = retained;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(nullptr);
  }
}

/** Nonlocal KS with an optional second grid. The VV10
 * provider bound covers the KS resident pair arena, not the grid/XC lease.
 * The optional extra quadrature peak includes the second retained grid. */
generativeqc_status generativeqc_resource_ks_cuda_nonlocal_v2(
    std::size_t nao, std::size_t atoms, std::size_t primitives, std::size_t points,
    std::size_t diis_history, std::size_t spins, std::size_t tile_points,
    std::size_t nonlocal_points, std::size_t separate_grid, std::size_t functional,
    std::size_t exchange, std::size_t range_correction, std::uint64_t nonlocal_limit,
    std::uint64_t* output, std::size_t count) {
  if (!output || count != 4 || diis_history > 64 || (spins != 1 && spins != 2) || !tile_points ||
      tile_points > std::numeric_limits<std::uint32_t>::max() || !nonlocal_points ||
      nonlocal_points > std::numeric_limits<std::uint32_t>::max() / 3u || separate_grid > 1 ||
      functional > std::numeric_limits<std::uint32_t>::max() || exchange > 1 ||
      range_correction > 1 || (!separate_grid && points != nonlocal_points) || !nonlocal_limit)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
#if GENERATIVEQC_HAS_CUDA
  using namespace generativeqc;
  try {
    const auto vv10 = dft::nlc::Vv10Plan::resource_usage(GENERATIVEQC_BACKEND_CUDA, nonlocal_points,
                                                         tile_points, nonlocal_limit);
    if (vv10.workspace_bytes > nonlocal_limit) return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    const auto state =
        runtime::size_add(dft::cuda_ks_rebuild_state_bytes(nao, spins, diis_history, exchange != 0,
                                                           range_correction != 0),
                          vv10.device_workspace_bytes);
    const auto xc = ks_cuda_xc_and_grid_bytes(nao, atoms, primitives, points, spins,
                                              static_cast<std::uint32_t>(functional), tile_points);
    const auto separate_xc =
        separate_grid ? ks_cuda_xc_and_grid_bytes(
                            nao, atoms, primitives, nonlocal_points, spins,
                            dft::semilocal_family_code(dft::SemilocalFamily::Pbe), tile_points)
                      : 0;
    const auto combined_xc = runtime::size_add(xc, separate_xc);
    const auto quadrature = separate_grid ? dft::cuda_quadrature_bytes(atoms, nonlocal_points) : 0;
    output[0] = state;
    output[1] = combined_xc;
    output[2] = quadrature;
    output[3] = vv10.host_workspace_bytes;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(nullptr);
  }
#else
  return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
}

generativeqc_status generativeqc_resource_ks_cuda_nonlocal_v1(
    std::size_t nao, std::size_t atoms, std::size_t primitives, std::size_t points,
    std::size_t diis_history, std::size_t spins, std::size_t tile_points,
    std::size_t nonlocal_points, std::size_t separate_grid, std::size_t wb97mv,
    std::uint64_t nonlocal_limit, std::uint64_t* output, std::size_t count) {
  if (wb97mv > 1) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
#if GENERATIVEQC_HAS_CUDA
  using namespace generativeqc;
  if (!wb97mv && !dft::kCudaR2scanVariational) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  const auto functional = wb97mv ? dft::semilocal_family_code(dft::SemilocalFamily::Wb97mv)
                                 : dft::kCudaR2scanVariationalDomain;
  return generativeqc_resource_ks_cuda_nonlocal_v2(
      nao, atoms, primitives, points, diis_history, spins, tile_points, nonlocal_points,
      separate_grid, functional, wb97mv, wb97mv, nonlocal_limit, output, count);
#else
  return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
}

/** Allocation-free radial Fock inventory for canonical nonlocal KS. Initial
 * Fock setup precedes both grids; late setup overlaps retained KS capacity.
 * Auto and its exact retry are exclusive transactions, not coexisting owners.
 * The final shape field is the orbital ECP term count for one-electron setup.
 * Returns [retained, initial setup, late excess, host envelope, LR policy]. */
generativeqc_status generativeqc_resource_ks_cuda_radial_fock_v1(const std::uint64_t* shape,
                                                                 std::size_t shape_count,
                                                                 std::uint64_t* values,
                                                                 std::size_t value_count) {
  constexpr std::size_t fields = 14, outputs = 5;
  if (!shape || shape_count != fields || !values || value_count != outputs ||
      generativeqc::runtime::ranges_overlap(shape, fields * sizeof(*shape), values,
                                            outputs * sizeof(*values)))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
#if GENERATIVEQC_HAS_CUDA
  using namespace generativeqc;
  using namespace methods::detail;
  using scf::cuda_ks_capacity::sum;
  using Capacity = std::array<std::uint64_t, 4>;
  try {
    for (std::size_t index = 0; index < fields; ++index)
      if (shape[index] > std::numeric_limits<std::size_t>::max() ||
          shape[index] > std::numeric_limits<std::int64_t>::max())
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    if (shape[11] > 1 || shape[12] > 3 || shape[10] > shape[1] ||
        (!shape[11] && (shape[9] || shape[10])) || (shape[11] && !shape[12]))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    const auto basis = [&](std::size_t offset) {
      return scf::df_source_capacity::shape(shape[0], shape[offset + 2], shape[offset + 3],
                                            shape[offset], shape[offset + 1]);
    };
    const auto orbital = basis(1);
    const auto auxiliary = basis(5);
    const bool fitted = shape[11] != 0;
    // Model defaults match preparation: no LR (0), WB97M-V (1), range-PBE (2),
    // and WB97X with an initial LR metric-response fallback (3).
    auto policy = KsRangeExchangePolicy::Exact;
    if (shape[12] == 3) {
      if (fitted) policy = KsRangeExchangePolicy::Automatic;
    } else if (shape[12]) {
      policy = ks_range_exchange_policy(
          fitted, shape[12] == 1 ? KsRangeExchangePolicy::Automatic : KsRangeExchangePolicy::Exact);
    }
    const auto bare_one_electron = scf::cuda_ks_one_electron_capacity(
        orbital.cartesian_aos, orbital.atoms, orbital.shells, orbital.primitives);
    std::uint64_t ecp_device{}, ecp_host{};
    if (generativeqc_resource_ecp_workspace_v1(orbital.public_aos, orbital.cartesian_aos,
                                               orbital.atoms, orbital.primitives, shape[13], 1,
                                               &ecp_device) ||
        generativeqc_resource_ecp_workspace_v1(orbital.public_aos, orbital.cartesian_aos,
                                               orbital.atoms, orbital.primitives, shape[13], 0,
                                               &ecp_host))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    // Each radial owner retires the S/T/V CUDA workspace before ECP, and
    // retires both before constructing its retained J/K source.
    const auto one_electron = std::max(bare_one_electron, ecp_device);
    const auto full_df = [&](std::size_t cap) {
      const auto device = scf::prepared_df_fock_device_capacity(
          orbital, auxiliary, cap, 0, shape[10], true, false,
          scf::requested_df_pair_storage_request() == scf::DfPairStorageRequest::Automatic);
      const auto host =
          scf::prepared_df_fock_host_capacity(orbital, auxiliary, device.retained_response_bytes);
      return std::array<std::uint64_t, 3>{
          device.retained_response_bytes,
          std::max({static_cast<std::uint64_t>(device.source_setup_bytes),
                    static_cast<std::uint64_t>(device.retained_response_bytes), one_electron}),
          sum({host, ecp_host})};
    };
    const auto exact = [&]() {
      const auto device = scf::cuda_direct_coulomb_device_bytes(
          1, orbital.public_aos, orbital.atoms, orbital.shells, orbital.primitives, 1, true);
      const auto host =
          scf::cuda_ks_direct_fock_host_capacity(orbital, device, bare_one_electron, ecp_host);
      return std::array<std::uint64_t, 3>{device, std::max<std::uint64_t>(device, one_electron),
                                          host};
    };
    const auto combine = [](auto primary, auto range) -> Capacity {
      return {sum({primary[0], range[0]}), primary[1], range[1] - range[0],
              sum({primary[2], range[2]})};
    };
    Capacity envelope{};
    if (!fitted) {
      // Range-separated Direct SCF reuses its full-range Fock plan for erf-K. The Hessian
      // separately charges its own generated full/LR derivative workspace.
      envelope = combine(exact(), std::array<std::uint64_t, 3>{});
    } else {
      const auto bytes = static_cast<std::size_t>(shape[9]);
      // WB97X must prepare both fits before it can observe a response refusal.
      if (shape[12] == 3 && bytes == 1) return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
      if (policy != KsRangeExchangePolicy::Fitted) envelope = combine(full_df(bytes), exact());
      // A one-byte explicit cap cannot be split but may take auto's retry.
      if (policy == KsRangeExchangePolicy::Fitted ||
          (policy == KsRangeExchangePolicy::Automatic && bytes != 1)) {
        const auto first = ks_fitted_radial_budget(bytes, true, false);
        const auto second = ks_fitted_radial_budget(bytes, true, true);
        const auto split = combine(full_df(first), full_df(second));
        for (std::size_t index = 0; index != envelope.size(); ++index)
          envelope[index] = std::max(envelope[index], split[index]);
      }
    }
    for (const auto capacity : envelope) (void)sum({capacity});
    std::copy(envelope.begin(), envelope.end(), values);
    values[4] = static_cast<unsigned>(policy);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const methods::MethodError& error) {
    return error.status();
  } catch (...) {
    return api::map_exception(nullptr);
  }
#else
  return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
}

/** Shape-only pageable envelope for selected-inventory Direct LDA/PBE.
 * Unlike the radial inventory, this contract cannot opt into MD-J. */
GENERATIVEQC_API int generativeqc_resource_ks_cuda_direct_host_fock_v1(
    std::size_t atoms, std::size_t shells, std::size_t primitives, std::size_t aos,
    std::size_t cartesian_aos, std::uint64_t* output) {
  if (!output) return -1;
#if GENERATIVEQC_HAS_CUDA
  try {
    using namespace generativeqc;
    const auto orbital =
        scf::df_source_capacity::shape(atoms, shells, primitives, aos, cartesian_aos);
    const auto device =
        scf::cuda_direct_coulomb_device_bytes(1, aos, atoms, shells, primitives, 1, false);
    const auto one_electron =
        scf::cuda_ks_one_electron_capacity(cartesian_aos, atoms, shells, primitives);
    *output = scf::cuda_ks_direct_fock_host_capacity(orbital, device, one_electron);
    return 0;
  } catch (...) {
    return -1;
  }
#else
  return -1;
#endif
}

/** Additive headroom for complete native D4/PBE capacity admission. A caller
 * must retain the ordinary selected inventory as its low-memory alternative.
 * This private shape query neither changes SelectedInventory authority nor
 * admits a method: the prepared NumericCap owner validates its full context.
 * Output is host and device headroom; errors leave both values unchanged. */
int generativeqc_resource_ks_d4_optional_cuda_v1(std::size_t nao, std::size_t atoms,
                                                 std::size_t primitives, std::size_t points,
                                                 std::size_t diis_history, std::size_t spins,
                                                 std::size_t functional, std::size_t tile_points,
                                                 std::uint64_t* output, std::size_t count) {
  if (!output || count != 2 || diis_history > 64 || (spins != 1 && spins != 2) ||
      functional > std::numeric_limits<std::uint32_t>::max())
    return 1;
#if GENERATIVEQC_HAS_CUDA
  const auto* family = generativeqc::dft::semilocal_family_metadata_from_code(functional);
  if (!family || family->family != generativeqc::dft::SemilocalFamily::Pbe) return 2;
  try {
    const auto xc = generativeqc::dft::cuda_xc_layout_shape(
        atoms, primitives, nao, points, static_cast<std::uint32_t>(functional), spins == 2,
        tile_points, false, generativeqc::dft::CudaXcAoPrecision::Fp64, 1.0, 1.0, true);
    const auto extra = generativeqc::dft::cuda_ks_optional_xc_capacity(xc);
    const auto coulomb = generativeqc::scf::cuda_direct_coulomb_optional_capacity(nao);
    // The complete promise also reserves the diagnostic history-square panel,
    // which can be activated on a later geometry rebuild.
    const auto device = generativeqc::runtime::size_add(
        generativeqc::runtime::size_add(extra[1], coulomb[1]),
        generativeqc::runtime::size_mul(
            sizeof(double), generativeqc::runtime::size_mul(diis_history, diis_history)));
    const auto host = generativeqc::runtime::size_add(extra[0], coulomb[0]);
    output[0] = host;
    output[1] = device;
    return 0;
  } catch (...) {
    return 1;
  }
#else
  return 2;
#endif
}

int generativeqc_resource_ks_cuda_v1(std::size_t nao, std::size_t atoms, std::size_t shells,
                                     std::size_t primitives, std::size_t points,
                                     std::size_t diis_history, std::size_t spins, std::size_t pbe,
                                     std::size_t tile_points, std::uint64_t* output,
                                     std::size_t count) {
  if (pbe > 1) return 1;
  return generativeqc_resource_ks_cuda_v2(nao, atoms, shells, primitives, points, diis_history,
                                          spins, pbe, tile_points, output, count);
}

/** Shape-only opaque matrix-provider reservation, separate from explicit arenas.
 * This additive query keeps the KS v1 three-output numeric inventory unchanged.
 * It never creates a CUDA context or provider handle. */
int generativeqc_resource_ks_matrix_provider_cuda_v1(std::size_t nao, std::uint64_t* bytes) {
  if (!bytes || !nao || nao > static_cast<std::size_t>(std::numeric_limits<int>::max())) return 1;
#if GENERATIVEQC_HAS_CUDA
  *bytes = generativeqc::scf::cuda_execution::MatrixLibraryOwner::provider_allowance(
      static_cast<int>(nao));
  return 0;
#else
  return 2;
#endif
}

/** Separate additive bridge preserves the KS v1 three-output ABI. For the
 * device-fused route this is the quadrature-preparation peak: bounded scratch
 * plus the full-grid points/weights that remain resident after preparation.
 * The KS v1 XC slot deliberately remains a combined XC+grid persistent bound,
 * so the legacy three-output planner neither undercounts nor double-charges
 * the retained grid. */
int generativeqc_resource_quadrature_cuda_v1(std::size_t atoms, std::size_t points,
                                             std::uint64_t* bytes) {
  if (!bytes) return 1;
#if GENERATIVEQC_HAS_CUDA
  try {
    *bytes = generativeqc::dft::cuda_quadrature_bytes(atoms, points);
    return 0;
  } catch (...) {
    return 1;
  }
#else
  return 2;
#endif
}

/** Private shape-only CUDA fleet composition, available in CPU-only builds.
 * Each input record has 13 slots in CudaKsDeviceResourceItem field order;
 * slot 10 is a canonical boolean. Existing leaf queries own the supplied
 * capacities. Nine aggregate outputs precede six diagnostic values per item.
 * Both passes use scalar/stack storage; aliasing, malformed later records and
 * overflow leave the complete output untouched. No device/provider is probed.
 */
static int resource_ks_cuda_fleet(const std::uint64_t* shapes, std::size_t shape_count,
                                  std::uint64_t* values, std::size_t value_count,
                                  bool include_fock_setup) {
  const std::size_t stride = include_fock_setup ? 15 : 13;
  if (!shapes || !shape_count || shape_count % stride || !values) return -1;
  const auto item_count = shape_count / stride;
  if (item_count > (std::numeric_limits<std::size_t>::max() - 9) / 6 ||
      value_count != 9 + 6 * item_count)
    return -1;
  try {
    using namespace generativeqc;
    if (runtime::ranges_overlap(shapes, runtime::size_mul(shape_count, sizeof(*shapes)), values,
                                runtime::size_mul(value_count, sizeof(*values))))
      return -1;
    const auto item_at = [&](std::size_t index) {
      const auto* shape = shapes + stride * index;
      if (shape[10] > 1) throw std::invalid_argument("CUDA KS fleet requires a canonical boolean");
      return scf::CudaKsDeviceResourceItem{shape[0],
                                           shape[1],
                                           shape[2],
                                           shape[3],
                                           shape[4],
                                           shape[5],
                                           shape[6],
                                           shape[7],
                                           shape[8],
                                           shape[9],
                                           shape[10] != 0,
                                           shape[11],
                                           shape[12],
                                           include_fock_setup ? shape[13] : 0,
                                           include_fock_setup ? shape[14] : 0};
    };
    scf::CudaKsDeviceFleetResources fleet;
    for (std::size_t index = 0; index < item_count; ++index) fleet.append(item_at(index));
    const auto aggregate = fleet.inventory();
    for (std::size_t index = 0; index < item_count; ++index) {
      const auto item = scf::cuda_ks_device_item_resources(item_at(index));
      std::copy(item.begin(), item.end(), values + 9 + 6 * index);
    }
    std::copy(aggregate.begin(), aggregate.end(), values);
    return 0;
  } catch (...) {
    return -1;
  }
}

int generativeqc_resource_ks_cuda_fleet_v1(const std::uint64_t* shapes, std::size_t shape_count,
                                           std::uint64_t* values, std::size_t value_count) {
  return resource_ks_cuda_fleet(shapes, shape_count, values, value_count, false);
}

/** CUDA KS fleet v2 appends the initial Fock construction peak and the late
 * setup allowance to each v1 item row. Retained Fock bytes stay in the Coulomb
 * slot; DF source temporaries and deferred replay must not be charged there. */
int generativeqc_resource_ks_cuda_fleet_v2(const std::uint64_t* shapes, std::size_t shape_count,
                                           std::uint64_t* values, std::size_t value_count) {
  return resource_ks_cuda_fleet(shapes, shape_count, values, value_count, true);
}

/** Private execution-scope bridge. The selected CPU plan can explicitly cap
 * fleet concurrency as well as collect samples. No device query/allocation.
 */
int generativeqc_resource_tracking_begin_v1(unsigned cpu_worker_limit) {
  auto& observation = generativeqc::runtime::cpu_resource_observation;
  if (observation.active || cpu_worker_limit > 1) return 1;
  const auto generation = generativeqc::runtime::next_cpu_resource_observation_generation();
  if (!generation) return 1;
  observation = {true, 0, 0, cpu_worker_limit};
  observation.generation = generation;
  return 0;
}

/** Return the observed scope even after failed solves; zero samples means
 * unavailable data, never evidence of a zero-byte scientific execution.
 */
int generativeqc_resource_tracking_end_v1(std::uint64_t* peak, std::uint64_t* samples) {
  auto& observation = generativeqc::runtime::cpu_resource_observation;
  if (peak == nullptr || samples == nullptr || !observation.active) return 1;
  *peak = observation.peak_bytes;
  *samples = observation.samples;
  observation.active = false;
  observation.cpu_worker_limit = 0;
  generativeqc::runtime::unbind_device_resource_ledger();
  return 0;
}

/** Read the optional CUDA arena samples before ending the synchronous scope. */
int generativeqc_resource_tracking_cuda_v1(std::uint64_t* peak, std::uint64_t* samples) {
  const auto& observation = generativeqc::runtime::cpu_resource_observation;
  if (peak == nullptr || samples == nullptr || !observation.active) return 1;
  *peak = observation.cuda_arena_peak_bytes;
  *samples = observation.cuda_arena_samples;
  return 0;
}

/** No runtime initialization, even in a CUDA-linked library. Status 2 means
 * the requested shape/provider is outside this allocation-inventory contract.
 */
int generativeqc_resource_small_hf_cuda_v1(std::size_t nbf, std::size_t direct_nbf,
                                           std::size_t atoms, std::size_t shells,
                                           std::size_t primitives, std::size_t diis_history,
                                           std::size_t spins, std::uint64_t* output) {
  if (output == nullptr) return 1;
#if GENERATIVEQC_HAS_CUDA
  std::size_t arena_bytes = 0;
  std::size_t plan_bytes = 0;
  if (!generativeqc::scf::small_hf_cuda_resource_layout(
          nbf, direct_nbf, atoms, shells, primitives, diis_history, spins, arena_bytes, plan_bytes))
    return 2;
  output[0] = arena_bytes;
  output[1] = plan_bytes;
  return 0;
#else
  return 2;
#endif
}

/** Topology-aware small-HF envelope. Unlike v1 this can account for the
 * quartet-direct force route while remaining a pure host-side shape query. */
int generativeqc_resource_small_hf_cuda_v2(
    std::size_t nbf, std::size_t direct_nbf, std::size_t atoms, std::size_t shells,
    const std::uint8_t* shell_angular, const std::size_t* shell_primitive_counts,
    std::size_t diis_history, std::size_t spins, int precision_mode, double energy_tolerance,
    double screening_tolerance, std::uint64_t* output, std::size_t count) {
  if (output == nullptr || count != 2 || shell_angular == nullptr ||
      shell_primitive_counts == nullptr) {
    return 1;
  }
#if GENERATIVEQC_HAS_CUDA
  std::size_t arena_bytes = 0;
  std::size_t plan_bytes = 0;
  if (!generativeqc::scf::small_hf_cuda_resource_layout_v2(
          nbf, direct_nbf, atoms, shell_angular, shell_primitive_counts, shells, diis_history,
          spins, precision_mode, energy_tolerance, screening_tolerance, arena_bytes, plan_bytes)) {
    return 2;
  }
  output[0] = arena_bytes;
  output[1] = plan_bytes;
  return 0;
#else
  return 2;
#endif
}

/** Shape-only adapter to the existing DF planner. No integrals, context or
 * workspace is allocated. Fixed source/other-provider bytes are supplied by
 * the composing planner, not independently spent again inside this budget.
 */
int generativeqc_resource_df_tiles_v3(std::size_t batch, std::size_t nbf, std::size_t naux,
                                      std::size_t occupied, std::size_t budget,
                                      std::size_t fixed_device_bytes, unsigned generated_source,
                                      std::size_t automatic_rhf_rank, std::uint64_t* output,
                                      std::size_t count, char* error, std::size_t error_size) {
  if (output == nullptr || (count != 6 && count != 7) || error == nullptr || error_size == 0 ||
      generated_source > 1)
    return 1;
  try {
    const auto plan = generativeqc::scf::plan_density_fitting_tiles(
        batch, nbf, naux, occupied, budget, fixed_device_bytes, generated_source != 0,
        automatic_rhf_rank);
    output[0] = plan.batch_tile;
    output[1] = plan.ao_pair_tile;
    output[2] = plan.auxiliary_tile;
    output[3] = plan.occupied_tile;
    output[4] = plan.peak_workspace_bytes;
    output[5] = plan.stores_full_three_center ? 1 : 0;
    if (count == 7) output[6] = plan.automatic_rhf_rank;
    error[0] = '\0';
    return 0;
  } catch (const std::exception& exception) {
    std::snprintf(error, error_size, "%s", exception.what());
    return 1;
  }
}

/** Legacy shape queries have no reference/occupation authorization. */
int generativeqc_resource_df_tiles_v2(std::size_t batch, std::size_t nbf, std::size_t naux,
                                      std::size_t occupied, std::size_t budget,
                                      std::size_t fixed_device_bytes, unsigned generated_source,
                                      std::uint64_t* output, std::size_t count, char* error,
                                      std::size_t error_size) {
  return generativeqc_resource_df_tiles_v3(batch, nbf, naux, occupied, budget, fixed_device_bytes,
                                           generated_source, 0, output, count, error, error_size);
}

/** Preserve the original host-tensor capacity query ABI. */
int generativeqc_resource_df_tiles_v1(std::size_t batch, std::size_t nbf, std::size_t naux,
                                      std::size_t occupied, std::size_t budget,
                                      std::size_t fixed_device_bytes, std::uint64_t* output,
                                      std::size_t count, char* error, std::size_t error_size) {
  return generativeqc_resource_df_tiles_v2(batch, nbf, naux, occupied, budget, fixed_device_bytes,
                                           0, output, count, error, error_size);
}

/** Explicit physical-source packed representation, without changing the dense
 * query ABI or inferring storage from environment variables. The final four
 * fields report one immutable factor's bytes, total mutable scratch bytes,
 * complete-projection capacity and each bounded panel's capacity in doubles.
 * Raw A and transformed B are distinct allocations of the same factor size.
 * rank_capacity=0 reserves no complete U, while exact bounded K still exists.
 */
int generativeqc_resource_df_packed_tiles_v2(std::size_t batch, std::size_t nbf, std::size_t naux,
                                             std::size_t rank_capacity, std::size_t budget,
                                             std::size_t fixed_device_bytes,
                                             std::size_t automatic_rhf_rank, std::uint64_t* output,
                                             std::size_t count, char* error,
                                             std::size_t error_size) {
  if (!output || (count != 10 && count != 11) || !error || !error_size) return 1;
  try {
    const auto plan = generativeqc::scf::plan_packed_density_fitting_tiles(
        batch, nbf, naux, rank_capacity, budget, fixed_device_bytes, automatic_rhf_rank);
    const auto capacity = generativeqc::scf::df_packed_value_capacity(
        batch, nbf, naux, rank_capacity, plan.auxiliary_tile);
    const std::uint64_t values[]{
        plan.batch_tile,         plan.ao_pair_tile,         plan.auxiliary_tile,
        plan.occupied_tile,      plan.peak_workspace_bytes, 1,
        capacity.factor_bytes,   capacity.scratch_bytes,    capacity.projection_elements,
        capacity.panel_elements, plan.automatic_rhf_rank};
    std::copy_n(values, count, output);
    error[0] = '\0';
    return 0;
  } catch (const std::exception& exception) {
    std::snprintf(error, error_size, "%s", exception.what());
    return 1;
  }
}

/** Preserve the packed shape ABI without guessing the method from rank capacity. */
int generativeqc_resource_df_packed_tiles_v1(std::size_t batch, std::size_t nbf, std::size_t naux,
                                             std::size_t rank_capacity, std::size_t budget,
                                             std::size_t fixed_device_bytes, std::uint64_t* output,
                                             std::size_t count, char* error,
                                             std::size_t error_size) {
  return generativeqc_resource_df_packed_tiles_v2(batch, nbf, naux, rank_capacity, budget,
                                                  fixed_device_bytes, 0, output, count, error,
                                                  error_size);
}

/** Private CUDA DF numeric fleet query; available without a CUDA runtime.
 * Thirteen slots per expanded/repeated item follow CudaDfResourceItem. A
 * three-slot output queries bucket count, candidate count and full wire length;
 * a full output appends each eight-slot candidate and its 66-slot buckets.
 * Both passes validate the entire fleet. Publication is transactional, including
 * late overflow/refusal. Input, output and error ranges must be disjoint. Only
 * linear topology/plan metadata is allocated, never scientific/GPU storage.
 * Status 2 preserves an unsupported-domain refusal; status 1 is invalid input,
 * overflow or insufficient budget. Neither status permits Python fallback. */
int generativeqc_resource_hf_df_cuda_fleet_v1(const std::uint64_t* shapes, std::size_t shape_count,
                                              unsigned diis_history, std::uint64_t requested_budget,
                                              unsigned storage, unsigned occupied_exchange,
                                              std::uint64_t* values, std::size_t value_count,
                                              char* error, std::size_t error_size) {
  using namespace generativeqc;
  if (!shapes || !shape_count || shape_count % scf::cuda_df_resource_item_width || !values ||
      value_count < 3 || !error || !error_size)
    return 1;
  try {
    const auto shape_bytes = runtime::size_mul(shape_count, sizeof(*shapes));
    const auto value_bytes = runtime::size_mul(value_count, sizeof(*values));
    if (runtime::ranges_overlap(shapes, shape_bytes, values, value_bytes) ||
        runtime::ranges_overlap(shapes, shape_bytes, error, error_size) ||
        runtime::ranges_overlap(values, value_bytes, error, error_size))
      return 1;
  } catch (const std::exception&) {
    return 1;
  }
  try {
    if (storage > 3 || occupied_exchange > 1)
      throw std::invalid_argument("invalid CUDA DF fleet selector");
    std::vector<scf::CudaDfResourceItem> items;
    items.reserve(shape_count / scf::cuda_df_resource_item_width);
    for (std::size_t offset = 0; offset < shape_count; offset += scf::cuda_df_resource_item_width) {
      const auto* item = shapes + offset;
      items.push_back({item[0], item[1], item[2], item[3], item[4], item[5], item[6], item[7],
                       item[8], item[9], item[10], item[11], item[12]});
    }
    const auto candidates = scf::cuda_df_fleet_resources(
        items, diis_history, requested_budget, static_cast<scf::DfPairStorageRequest>(storage),
        occupied_exchange != 0);
    const auto bucket_count = candidates.front().buckets.size();
    const auto candidate_size =
        runtime::size_add(scf::cuda_df_resource_candidate_width,
                          runtime::size_mul(bucket_count, scf::cuda_df_resource_bucket_width));
    const auto full_count =
        runtime::size_add(3, runtime::size_mul(candidates.size(), candidate_size));
    if (value_count != 3 && value_count != full_count)
      throw std::invalid_argument("invalid CUDA DF fleet output length");
    const std::array<std::uint64_t, 3> header{bucket_count, candidates.size(), full_count};
    std::copy(header.begin(), header.end(), values);
    if (value_count != 3) {
      auto* destination = values + 3;
      for (const auto& candidate : candidates) {
        const auto inventory = candidate.inventory();
        destination = std::copy(inventory.begin(), inventory.end(), destination);
        for (const auto& bucket : candidate.buckets) {
          destination = std::copy(bucket.values.begin(), bucket.values.end(), destination);
          destination =
              std::copy(bucket.energy_tiles.begin(), bucket.energy_tiles.end(), destination);
          destination =
              std::copy(bucket.force_tiles.begin(), bucket.force_tiles.end(), destination);
        }
      }
    }
    error[0] = '\0';
    return 0;
  } catch (const scf::CudaDfResourceUnsupported& exception) {
    std::snprintf(error, error_size, "%s", exception.what());
    return 2;
  } catch (const std::exception& exception) {
    std::snprintf(error, error_size, "%s", exception.what());
    return 1;
  }
}

int generativeqc_resource_df_source_bytes_v1(std::size_t batch, std::size_t atoms,
                                             std::size_t shells, std::size_t cartesian_aos,
                                             std::size_t primitives, std::size_t transforms,
                                             std::uint64_t* output) {
  if (output == nullptr) return 1;
  try {
    *output = generativeqc::scf::density_fitting_source_metadata_bytes(
        batch, atoms, shells, cartesian_aos, primitives, transforms);
    return 0;
  } catch (const std::overflow_error&) {
    return 1;
  }
}

/** Private prepared DF Fock capacity query. The row contains atom count,
 * (public AOs, Cartesian AOs, shells, primitives) for each of orbital and
 * auxiliary bases, then requested budget, exact-provider bound, restricted
 * projection rank, derivative retention, and rank-zero packed J permission.
 * Returns the retained Fock envelope and complete construction peak. A row
 * represents one radial owner and does not select a scientific strategy. */
int generativeqc_resource_prepared_df_fock_v1(const std::uint64_t* shape, std::size_t shape_count,
                                              std::uint64_t* values, std::size_t value_count) {
  constexpr std::size_t fields = 14;
  if (!shape || shape_count != fields || !values || value_count != 2) return 1;
  try {
    using namespace generativeqc::scf;
    if (generativeqc::runtime::ranges_overlap(shape, fields * sizeof(*shape), values,
                                              2 * sizeof(*values)))
      return 1;
    for (std::size_t index = 0; index < fields; ++index)
      if (shape[index] > std::numeric_limits<std::size_t>::max() ||
          shape[index] > std::numeric_limits<std::int64_t>::max())
        return 1;
    if (shape[12] > 1 || shape[13] > 1 || (shape[11] && shape[13])) return 1;
    const auto basis = [&](std::size_t offset) {
      return df_source_capacity::Shape{
          static_cast<std::size_t>(shape[0]), static_cast<std::size_t>(shape[offset + 2]),
          static_cast<std::size_t>(shape[offset + 3]), static_cast<std::size_t>(shape[offset]),
          static_cast<std::size_t>(shape[offset + 1])};
    };
    const auto capacity = prepared_df_fock_device_capacity(
        basis(1), basis(5), shape[9], shape[10], shape[11], shape[12] != 0, shape[13] != 0,
        requested_df_pair_storage_request() == DfPairStorageRequest::Automatic);
    const auto setup = std::max(capacity.retained_response_bytes, capacity.source_setup_bytes);
    if (setup > std::numeric_limits<std::int64_t>::max()) return 1;
    values[0] = capacity.retained_response_bytes;
    values[1] = setup;
    return 0;
  } catch (...) {
    return 1;
  }
}

/** Same singleton topology row as the device query. The additional result
 * includes the conservative pageable Fock envelope (not the outer KS host
 * inventory or an opaque library/driver allocation). */
int generativeqc_resource_prepared_df_fock_cuda_v1(const std::uint64_t* shape,
                                                   std::size_t shape_count, std::uint64_t* values,
                                                   std::size_t value_count) {
#if GENERATIVEQC_HAS_CUDA
  if (!shape || shape_count != 14 || !values || value_count != 3 ||
      generativeqc::runtime::ranges_overlap(shape, shape_count * sizeof(*shape), values,
                                            value_count * sizeof(*values)))
    return 1;
  std::array<std::uint64_t, 3> staged{};
  if (generativeqc_resource_prepared_df_fock_v1(shape, shape_count, staged.data(), 2)) return 1;
  try {
    const auto basis = [&](std::size_t offset) {
      return generativeqc::scf::df_source_capacity::shape(
          shape[0], shape[offset + 2], shape[offset + 3], shape[offset], shape[offset + 1]);
    };
    staged[2] = generativeqc::scf::prepared_df_fock_host_capacity(basis(1), basis(5), staged[0]);
    std::copy(staged.begin(), staged.end(), values);
    return 0;
  } catch (...) {
    return 1;
  }
#else
  return 2;
#endif
}

/** Private additive shape query for the exact native MINAO preparation bound.
 * Output is transactional; this does not construct a system, SCF or GPU state.
 * Old binaries simply lack the symbol and retain legacy Python planning. */
int generativeqc_resource_minao_numeric_capacity_v1(std::size_t target_aos,
                                                    const std::int32_t* atomic_numbers,
                                                    std::size_t atom_count, std::uint64_t* output) {
  if (!output) return 1;
  try {
    const auto value = generativeqc::scf::initial_guess::preliminary_minao_numeric_capacity(
        target_aos, atomic_numbers, atom_count);
    *output = value;
    return 0;
  } catch (const std::exception&) {
    return 1;
  }
}

/** Shape-only private query for a normalized CPU Direct RHF/RKS system. The
 * RHF-force bit describes the HF solve's own derivative mode, not the separate
 * stationary RKS force consumer. Output is unchanged on any refusal.
 */
generativeqc_status generativeqc_resource_preliminary_cpu_v1(
    generativeqc_context* context, const generativeqc_system* system,
    const generativeqc_initial_guess_options* request, std::uint32_t rhf_forces,
    std::uint64_t* values, std::size_t value_count) {
  if (!context || !system || !request || !values || value_count != 5 || rhf_forces > 1)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(request)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard lock(context->mutex);
  try {
    if (context->state.executed_backend != generativeqc::core::kCpuReferenceBackend)
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const auto policy = generativeqc::scf::initial_guess::preliminary_options(request);
    const auto result = generativeqc::scf::initial_guess::cpu_direct_preliminary_inventory(
        system->data, *policy, rhf_forces != 0);
    const std::array output{result.required_numeric_bytes, result.maximum_numeric_bytes,
                            result.seed_bytes, result.workspace_bytes,
                            static_cast<std::uint64_t>(result.disposition)};
    std::ranges::copy(output, values);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

static int resource_preliminary_cpu_shape(
    const generativeqc_initial_guess_options* request, const std::uint64_t* shape,
    std::size_t shape_count, const std::int32_t* numbers, std::size_t atom_count,
    const generativeqc::scf::initial_guess::HuckelShellShape* shells, std::size_t shell_count,
    int representation, std::int64_t electrons, std::uint32_t multiplicity, std::uint32_t has_ecp,
    std::uint32_t spin_channels, std::uint64_t* values, std::size_t value_count,
    bool with_automatic) {
  if (!generativeqc::api::valid_descriptor(request) || !shape || shape_count != 5 || !numbers ||
      !atom_count || atom_count > UINT32_MAX || (shell_count && !shells) || !values ||
      value_count != (with_automatic ? 6u : 5u) || has_ecp > 1 || shape[4] > UINT32_MAX ||
      std::any_of(shape, shape + 4, [](std::uint64_t value) {
        return value > std::numeric_limits<std::size_t>::max();
      }))
    return -1;
  try {
    using namespace generativeqc::scf::initial_guess;
    const CpuPreliminaryBasisShape basis{atom_count,
                                         static_cast<std::size_t>(shape[0]),
                                         static_cast<std::size_t>(shape[1]),
                                         static_cast<std::size_t>(shape[2]),
                                         static_cast<std::size_t>(shape[3]),
                                         static_cast<unsigned>(shape[4])};
    const auto policy = *preliminary_options(request);
    if (policy.automatic_cpu != with_automatic) return -1;
    const auto result = cpu_direct_preliminary_inventory(
        basis, policy, std::span(numbers, atom_count), std::span(shells, shell_count),
        representation, electrons, multiplicity, has_ecp != 0, spin_channels);
    const auto kind = result.disposition == CpuPreliminaryInventory::Disposition::TargetDeclined
                          ? 0u
                          : static_cast<std::uint32_t>(policy.kind);
    const std::array output{result.required_numeric_bytes,
                            result.maximum_numeric_bytes,
                            result.seed_bytes,
                            result.workspace_bytes,
                            static_cast<std::uint64_t>(result.disposition),
                            static_cast<std::uint64_t>(kind)};
    std::copy_n(output.begin(), value_count, values);
    return 0;
  } catch (...) {
    return -1;
  }
}

/** Explicit-policy inventory. The shape slots are public/Cartesian AOs,
 * shells, primitives and maximum angular momentum. Only Huckel needs rows. */
int generativeqc_resource_preliminary_cpu_shape_v1(
    const generativeqc_initial_guess_options* request, const std::uint64_t* shape,
    std::size_t shape_count, const std::int32_t* numbers, std::size_t atom_count,
    const generativeqc::scf::initial_guess::HuckelShellShape* shells, std::size_t shell_count,
    int representation, std::int64_t electrons, std::uint32_t multiplicity, std::uint32_t has_ecp,
    std::uint64_t* values, std::size_t value_count) {
  return resource_preliminary_cpu_shape(request, shape, shape_count, numbers, atom_count, shells,
                                        shell_count, representation, electrons, multiplicity,
                                        has_ecp, 1, values, value_count, false);
}

/** Automatic Direct FP64 CPU inventory. The caller supplies the immutable
 * model's spin channel count. A sixth slot publishes the resolved provider
 * or zero for a topology decline; local budget skips keep the provider ID.
 * Both query versions leave the entire output unchanged on error. */
int generativeqc_resource_preliminary_cpu_shape_v2(
    const generativeqc_initial_guess_options* request, const std::uint64_t* shape,
    std::size_t shape_count, const std::int32_t* numbers, std::size_t atom_count,
    const generativeqc::scf::initial_guess::HuckelShellShape* shells, std::size_t shell_count,
    int representation, std::int64_t electrons, std::uint32_t multiplicity, std::uint32_t has_ecp,
    std::uint32_t spin_channels, std::uint64_t* values, std::size_t value_count) {
  return resource_preliminary_cpu_shape(request, shape, shape_count, numbers, atom_count, shells,
                                        shell_count, representation, electrons, multiplicity,
                                        has_ecp, spin_channels, values, value_count, true);
}

/** Private compact-topology query for the native Huckel preparation allowance.
 * Atomic occupied-channel selection and the numeric polynomial are shared with
 * actual admission. Borrows immutable arrays, uses O(atoms) metadata scratch,
 * and never constructs scientific state. Failure leaves output unchanged.
 */
int generativeqc_resource_huckel_numeric_capacity_v1(
    const std::int32_t* atomic_numbers, std::size_t atom_count, const std::uint32_t* shell_atoms,
    const std::uint32_t* angular_momenta, const std::uint64_t* primitive_counts,
    std::size_t shell_count, int representation, std::uint32_t diis_history,
    std::uint64_t* output) {
  if (!atomic_numbers || !shell_atoms || !angular_momenta || !primitive_counts || !output ||
      !diis_history || diis_history > 16)
    return 1;
  try {
    using namespace generativeqc::scf::initial_guess;
    const auto shape = huckel_capacity_shape(
        atom_count, shell_count, representation,
        [&](std::size_t index) { return atomic_numbers[index]; },
        [&](std::size_t index) {
          if (primitive_counts[index] > std::numeric_limits<std::size_t>::max())
            throw std::overflow_error("Huckel primitive count exceeds size_t");
          return HuckelShellShape{shell_atoms[index], angular_momenta[index],
                                  static_cast<std::size_t>(primitive_counts[index])};
        });
    const auto value = huckel_numeric_capacity(shape, diis_history);
    *output = value;
    return 0;
  } catch (const std::exception&) {
    return 1;
  }
}

/** Shape-only private CPU HF inventory, without provider discovery or execution.
 * Ten shape slots follow CpuHfHostResourceShape; four outputs follow
 * cpu_hf_host_resource_keys. Invalid requests preserve the complete output.
 */
int generativeqc_resource_hf_cpu_host_v1(const std::uint64_t* shape, std::size_t shape_count,
                                         std::uint64_t* values, std::size_t value_count) {
  if (!shape || shape_count != 10 || !values || value_count != 4) return -1;
  try {
    const generativeqc::scf::CpuHfHostResourceShape request{shape[0], shape[1], shape[2], shape[3],
                                                            shape[4], shape[5], shape[6], shape[7],
                                                            shape[8], shape[9]};
    const auto inventory = generativeqc::scf::cpu_hf_host_resources(request);
    std::copy(inventory.begin(), inventory.end(), values);
    return 0;
  } catch (...) {
    return -1;
  }
}

/** Shape-only CPU HF fleet inventory with transactional publication.
 * Each 14-slot item is the ten phase-shape fields followed by orbital and
 * auxiliary shell/primitive counts. Output is retained/workspace/peak followed
 * by four phase capacities per item. Input must remain immutable and disjoint
 * from output. Two bounded scalar passes avoid O(items) native scratch: first
 * validate the entire fleet, then publish its already validated phase bounds.
 * No allocation/provider/scientific work occurs on successful requests.
 */
int generativeqc_resource_hf_cpu_fleet_v1(const std::uint64_t* shapes, std::size_t shape_count,
                                          std::uint64_t* values, std::size_t value_count) {
  if (!shapes || !shape_count || shape_count % 14 || !values) return -1;
  const auto item_count = shape_count / 14;
  if (item_count > (std::numeric_limits<std::size_t>::max() - 3) / 4 ||
      value_count != 3 + 4 * item_count)
    return -1;
  try {
    using namespace generativeqc;
    if (runtime::ranges_overlap(shapes, runtime::size_mul(shape_count, sizeof(*shapes)), values,
                                runtime::size_mul(value_count, sizeof(*values))))
      return -1;
    const auto item_at = [&](std::size_t index) {
      const auto* shape = shapes + 14 * index;
      return scf::CpuHfHostResourceItem{{shape[0], shape[1], shape[2], shape[3], shape[4], shape[5],
                                         shape[6], shape[7], shape[8], shape[9]},
                                        shape[10],
                                        shape[11],
                                        shape[12],
                                        shape[13]};
    };
    scf::CpuHfHostFleetResources fleet;
    for (std::size_t index = 0; index < item_count; ++index) fleet.append(item_at(index));
    const auto aggregate = fleet.inventory();
    for (std::size_t index = 0; index < item_count; ++index) {
      const auto phases = scf::cpu_hf_host_resources(item_at(index).shape);
      std::copy(phases.begin(), phases.end(), values + 3 + 4 * index);
    }
    std::copy(aggregate.begin(), aggregate.end(), values);
    return 0;
  } catch (...) {
    return -1;
  }
}

/** Direct CUDA HF fleet composition without CUDA/provider construction.
 * Each nine-slot item follows CudaHfResourceShape. Outputs are the four fleet
 * slots followed by arena/host/ECP for each item. Allocator/ECP leaf capacities
 * are inputs, not recomputed here. Disjoint buffers and two scalar passes make
 * publication transactional for malformed later items and aggregate overflow.
 */
int generativeqc_resource_hf_cuda_fleet_v1(const std::uint64_t* shapes, std::size_t shape_count,
                                           std::uint64_t* values, std::size_t value_count) {
  if (!shapes || !shape_count || shape_count % 9 || !values) return -1;
  const auto item_count = shape_count / 9;
  if (item_count > (std::numeric_limits<std::size_t>::max() - 4) / 3 ||
      value_count != 4 + 3 * item_count)
    return -1;
  try {
    using namespace generativeqc;
    if (runtime::ranges_overlap(shapes, runtime::size_mul(shape_count, sizeof(*shapes)), values,
                                runtime::size_mul(value_count, sizeof(*values))))
      return -1;
    const auto item_at = [&](std::size_t index) {
      const auto* shape = shapes + 9 * index;
      return scf::CudaHfResourceShape{shape[0], shape[1], shape[2], shape[3], shape[4],
                                      shape[5], shape[6], shape[7], shape[8]};
    };
    scf::CudaHfFleetResources fleet;
    for (std::size_t index = 0; index < item_count; ++index) fleet.append(item_at(index));
    const auto aggregate = fleet.inventory();
    for (std::size_t index = 0; index < item_count; ++index) {
      const auto item = scf::cuda_hf_item_resources(item_at(index));
      std::copy(item.begin(), item.end(), values + 4 + 3 * index);
    }
    std::copy(aggregate.begin(), aggregate.end(), values);
    return 0;
  } catch (...) {
    return -1;
  }
}

/** Quote a cold Direct CUDA HF fleet at its prepared topology. This can query
 * the live solver; never run it inside a leased execution, mutate the owner,
 * or publish a partial inventory. Opaque allowances are reported separately. */
GENERATIVEQC_API generativeqc_status generativeqc_resource_hf_cuda_prepared_quote_v1(
    const generativeqc_batch* batch, unsigned forces, std::uint64_t* output, std::size_t count) {
  if (!batch || !batch->context || !batch->plan || forces > 1 || !output || count != 7)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  try {
    using namespace generativeqc;
    std::lock_guard lock(batch->context->mutex);
    const auto& lifecycle = batch->plan->execution_lifecycle();
    if (lifecycle.running() || lifecycle.closed() || runtime::active_device_resource_ledger)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    const auto* owner = dynamic_cast<const methods::BatchHfProjection*>(batch->plan.get());
    if (!owner) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    scf::CudaDirectHfCapacity quote;
    const auto status = owner->projection_fleet().quote_cuda_direct_resources(
        forces != 0, std::nullopt, std::nullopt, quote);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const std::array result{quote.resident_host, quote.resident_device, quote.resident_allowance,
                            quote.retry_host,    quote.retry_device,    quote.host_peak,
                            quote.device_peak};
    std::copy(result.begin(), result.end(), output);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(nullptr);
  }
}

/** Shape-only private CPU host inventory, not an execution capability.
 * Successful queries use only scalar/stack storage, without heap/provider work.
 * Shape slots follow CpuKsHostResourceShape's field order (17 unsigned values);
 * boolean slots 14/15 must be 0/1. Output slots follow cpu_ks_host_resource_keys.
 * Wrong lengths, topology or overflow preserve the entire caller output.
 */
int generativeqc_resource_ks_cpu_host_v1(const std::uint64_t* shape, std::size_t shape_count,
                                         std::uint64_t* values, std::size_t value_count) {
  if (!shape || shape_count != 17 || !values || value_count != 16 || shape[14] > 1 || shape[15] > 1)
    return -1;
  try {
    const generativeqc::scf::CpuKsHostResourceShape request{
        shape[0],  shape[1],  shape[2],       shape[3],       shape[4],  shape[5],
        shape[6],  shape[7],  shape[8],       shape[9],       shape[10], shape[11],
        shape[12], shape[13], shape[14] != 0, shape[15] != 0, shape[16]};
    const auto inventory = generativeqc::scf::cpu_ks_host_resources(request);
    std::copy(inventory.begin(), inventory.end(), values);
    return 0;
  } catch (...) {
    return -1;
  }
}

/** Transactional CPU KS fleet capacity query, without allocation or providers.
 * Each input item has the existing 17-slot host shape. Output is twelve
 * persistent component totals, retained/workspace/peak, then sixteen diagnostic
 * capacities per item. The workspace floor is a caller-supplied consumer bound,
 * not a capability/admission bit. Immutable input must be disjoint from output.
 * Two scalar passes validate the full request before publishing with O(1)
 * native scratch; malformed later items or aggregate overflow preserve output.
 */
static int ks_cpu_fleet(
    const std::uint64_t* shapes, std::size_t shape_count, std::uint64_t workspace_floor,
    std::uint64_t packed_cap, std::uint64_t* values, std::size_t value_count, bool forces = false,
    bool fitted = false,
    std::uint64_t ao_cache_bytes = generativeqc::scf::defaults::legacy_cpu_rks_ao_cache_bytes,
    bool df_exchange = false) {
  const std::size_t item_width = fitted ? 22 : 17;
  if (!shapes || !shape_count || shape_count % item_width || !values) return -1;
  const auto item_count = shape_count / item_width;
  if (item_count > (std::numeric_limits<std::size_t>::max() - 15) / 16 ||
      value_count != 15 + 16 * item_count)
    return -1;
  try {
    using namespace generativeqc;
    if (runtime::ranges_overlap(shapes, runtime::size_mul(shape_count, sizeof(*shapes)), values,
                                runtime::size_mul(value_count, sizeof(*values))))
      return -1;
    const auto item_at = [&](std::size_t index) {
      const auto* shape = shapes + item_width * index;
      if (shape[14] > 1 || shape[15] > 1)
        throw std::invalid_argument("CPU KS fleet requires canonical boolean slots");
      scf::CpuKsHostResourceShape item{
          shape[0],  shape[1],  shape[2],       shape[3],       shape[4],  shape[5],
          shape[6],  shape[7],  shape[8],       shape[9],       shape[10], shape[11],
          shape[12], shape[13], shape[14] != 0, shape[15] != 0, shape[16]};
      if (fitted) {
        if (item.ecp_terms) {
          std::uint64_t workspace{};
          if (generativeqc_resource_ecp_workspace_v1(item.orbital_aos, item.cartesian_aos,
                                                     item.atoms, item.primitives, item.ecp_terms, 0,
                                                     &workspace) ||
              workspace != item.ecp_workspace)
            throw std::invalid_argument("CPU DF KS fleet requires the native ECP workspace");
        }
        item.cpu_df = scf::CpuKsDfHostShape{shape[17], shape[18], shape[19],
                                            shape[20], shape[21], df_exchange};
      }
      return item;
    };
    const auto execution = scf::cpu_ks_host_execution(packed_cap != 0, forces);
    scf::CpuKsHostFleetResources fleet(workspace_floor);
    auto remaining = packed_cap;
    bool insufficient = false;
    for (std::size_t index = 0; index < item_count; ++index) {
      const auto item = item_at(index);
      fleet.append(item, 1, execution, ao_cache_bytes);
      if (packed_cap) {
        const auto value_bytes = scf::cpu_ks_packed_value_bytes(item.orbital_aos);
        if (value_bytes > remaining)
          insufficient = true;
        else
          remaining -= value_bytes;
      }
    }
    if (insufficient) return 1;
    const auto aggregate = fleet.inventory();
    for (std::size_t index = 0; index < item_count; ++index) {
      const auto item = scf::ks_host_resources(item_at(index), execution, ao_cache_bytes);
      std::copy(item.begin(), item.end(), values + 15 + 16 * index);
    }
    std::copy(aggregate.begin(), aggregate.end(), values);
    return 0;
  } catch (...) {
    return -1;
  }
}

/** Quote an explicit CPU AO cache allowance without changing the v1 wire
 * shapes. Packed/DF and force capability gates match the individual v1 calls. */
GENERATIVEQC_API int generativeqc_resource_ks_cpu_fleet_v2(
    const std::uint64_t* shapes, std::size_t shape_count, std::uint64_t workspace_floor,
    std::uint64_t packed_cap, std::uint32_t native_forces, std::uint32_t fitted,
    std::uint64_t ao_cache_bytes, std::uint64_t* values, std::size_t value_count) {
  if (native_forces > 1 || fitted > 1 || (fitted && packed_cap) ||
      packed_cap > std::numeric_limits<std::size_t>::max() ||
      ao_cache_bytes > std::numeric_limits<std::size_t>::max())
    return -1;
  if (fitted && generativeqc::scf::cpu_materialized_df_derivatives_requested()) return 2;
  if (native_forces && !fitted &&
      !generativeqc::integrals::has_packaged_cpu_eri_shell_derivatives())
    return 2;
  return ks_cpu_fleet(shapes, shape_count, workspace_floor, packed_cap, values, value_count,
                      native_forces != 0, fitted != 0, ao_cache_bytes);
}

int generativeqc_resource_ks_cpu_fleet_v1(const std::uint64_t* shapes, std::size_t shape_count,
                                          std::uint64_t workspace_floor, std::uint64_t* values,
                                          std::size_t value_count) {
  return ks_cpu_fleet(shapes, shape_count, workspace_floor, 0, values, value_count);
}

/** CPU DF energy fleet capacity. Each 17-slot orbital/grid descriptor is
 * followed by auxiliary public AOs, Cartesian AOs, shells, primitives and
 * maximum angular momentum. Output retains the CPU fleet format. Return 2
 * without publication when diagnostic preparation can materialize dA/dM. */
int generativeqc_resource_ks_cpu_df_fleet_v1(const std::uint64_t* shapes, std::size_t shape_count,
                                             std::uint64_t workspace_floor, std::uint64_t* values,
                                             std::size_t value_count) {
  if (generativeqc::scf::cpu_materialized_df_derivatives_requested()) return 2;
  return ks_cpu_fleet(shapes, shape_count, workspace_floor, 0, values, value_count, false, true);
}

/** Same fitted topology as v1, with the serialized full-range J pullback.
 * The prepared endpoint must still authenticate the actual force provider.
 * Materialized derivatives are outside this inventory and publish nothing.
 */
int generativeqc_resource_ks_cpu_df_force_fleet_v1(const std::uint64_t* shapes,
                                                   std::size_t shape_count,
                                                   std::uint64_t workspace_floor,
                                                   std::uint64_t* values, std::size_t value_count) {
  if (generativeqc::scf::cpu_materialized_df_derivatives_requested()) return 2;
  return ks_cpu_fleet(shapes, shape_count, workspace_floor, 0, values, value_count, true, true);
}

/** Distinct CPU DF-JK hybrid fleet capacity (explicit PBE0 RKS/UKS).
 * Charges CPU exchange application and reverse-weight derivative scratch
 * without substituting DF-J or Direct ERIs. Return 2 when diagnostic
 * materialized DF derivatives are requested. */
GENERATIVEQC_API int generativeqc_resource_ks_cpu_df_jk_fleet_v1(
    const std::uint64_t* shapes, std::size_t shape_count, std::uint64_t workspace_floor,
    std::uint32_t native_forces, std::uint64_t ao_cache_bytes, std::uint64_t* values,
    std::size_t value_count) {
  if (native_forces > 1 || ao_cache_bytes > std::numeric_limits<std::size_t>::max()) return -1;
  if (generativeqc::scf::cpu_materialized_df_derivatives_requested()) return 2;
  return ks_cpu_fleet(shapes, shape_count, workspace_floor, 0, values, value_count,
                      native_forces != 0, true, ao_cache_bytes, true);
}

/** Same host shape and transactional output layout, for caller-validated
 * spherical s/p/d/f bases. A short whole-fleet packed cap returns 1 without
 * publication; invalid shape/capacity returns -1. No dense retry or sizing. */
int generativeqc_resource_ks_cpu_packed_fleet_v1(const std::uint64_t* shapes,
                                                 std::size_t shape_count, std::uint64_t packed_cap,
                                                 std::uint64_t* values, std::size_t value_count) {
  if (!packed_cap || packed_cap > std::numeric_limits<std::size_t>::max()) return -1;
  return ks_cpu_fleet(shapes, shape_count, 0, packed_cap, values, value_count);
}

/** Capacity only: the prepared calculation separately authenticates all force
 * providers. Only the native non-fitted, local, full-range lane consumes it.
 * Return 2 without publication when this build lacks the derivative package.
 */
int generativeqc_resource_ks_cpu_packed_force_fleet_v1(const std::uint64_t* shapes,
                                                       std::size_t shape_count,
                                                       std::uint64_t packed_cap,
                                                       std::uint64_t* values,
                                                       std::size_t value_count) {
  if (!packed_cap || packed_cap > std::numeric_limits<std::size_t>::max()) return -1;
  if (!generativeqc::integrals::has_packaged_cpu_eri_shell_derivatives()) return 2;
  return ks_cpu_fleet(shapes, shape_count, 0, packed_cap, values, value_count, true);
}

/** The dense variant of the local full-range CPU force fleet inventory.
 * A missing derivative package returns 2 without writing caller storage.
 */
int generativeqc_resource_ks_cpu_force_fleet_v1(const std::uint64_t* shapes,
                                                std::size_t shape_count, std::uint64_t* values,
                                                std::size_t value_count) {
  if (!generativeqc::integrals::has_packaged_cpu_eri_shell_derivatives()) return 2;
  return ks_cpu_fleet(shapes, shape_count, 0, 0, values, value_count, true);
}

/** Shape-only CUDA host lifetimes, including explicitly retained consumers.
 * Each item contains the CPU ABI's 17 shape slots plus host-unfused XC at 17.
 * Boolean slots 14/15/17 must be canonical. The 15 aggregate and 16/item output
 * slots match the host fleet vocabulary; aggregate retained additionally owns
 * retained_allowance. Neither allowance admits a force/provider capability.
 * Two scalar passes and disjoint buffers preserve all-or-nothing publication,
 * including malformed later items and aggregate signed-int64 overflow.
 */
int generativeqc_resource_ks_cuda_host_fleet_v1(const std::uint64_t* shapes,
                                                std::size_t shape_count,
                                                std::uint64_t retained_allowance,
                                                std::uint64_t workspace_floor,
                                                std::uint64_t* values, std::size_t value_count) {
  if (!shapes || !shape_count || shape_count % 18 || !values) return -1;
  const auto item_count = shape_count / 18;
  if (item_count > (std::numeric_limits<std::size_t>::max() - 15) / 16 ||
      value_count != 15 + 16 * item_count)
    return -1;
  try {
    using namespace generativeqc;
    if (runtime::ranges_overlap(shapes, runtime::size_mul(shape_count, sizeof(*shapes)), values,
                                runtime::size_mul(value_count, sizeof(*values))))
      return -1;
    const auto item_at = [&](std::size_t index) {
      const auto* shape = shapes + 18 * index;
      if (shape[14] > 1 || shape[15] > 1 || shape[17] > 1)
        throw std::invalid_argument("CUDA KS host fleet requires canonical boolean slots");
      return scf::KsHostResourceShape{
          shape[0],  shape[1],  shape[2],       shape[3],       shape[4],  shape[5],
          shape[6],  shape[7],  shape[8],       shape[9],       shape[10], shape[11],
          shape[12], shape[13], shape[14] != 0, shape[15] != 0, shape[16]};
    };
    const auto execution_at = [&](std::size_t index) {
      return shapes[18 * index + 17] ? scf::KsHostExecution::cuda_host_unfused
                                     : scf::KsHostExecution::cuda_fused;
    };
    scf::KsHostFleetResources fleet(workspace_floor, retained_allowance);
    for (std::size_t index = 0; index < item_count; ++index)
      fleet.append(item_at(index), 1, execution_at(index));
    const auto aggregate = fleet.inventory();
    for (std::size_t index = 0; index < item_count; ++index) {
      const auto item = scf::ks_host_resources(item_at(index), execution_at(index));
      std::copy(item.begin(), item.end(), values + 15 + 16 * index);
    }
    std::copy(aggregate.begin(), aggregate.end(), values);
    return 0;
  } catch (...) {
    return -1;
  }
}

/** Shape-only capacity of the shared device DIIS owner; never probes CUDA. */
int generativeqc_resource_df_diis_bytes_v1(std::size_t batch, std::size_t nbf, unsigned history,
                                           std::uint64_t* output) {
  if (!output || !batch || !nbf) return 1;
  const auto bytes = generativeqc::scf::density_fitting_scf_diis_device_bytes(batch, nbf, history);
  if (bytes == std::numeric_limits<std::size_t>::max()) return 1;
  *output = bytes;
  return 0;
}
}
