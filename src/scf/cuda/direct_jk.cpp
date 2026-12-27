#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "generativeqc/generativeqc.hpp"
#include "molecule/basis.hpp"
#include "runtime/bounded_workspace.hpp"
#include "runtime/cuda_component_trace.hpp"
#include "runtime/cuda_device_scope.hpp"
#include "runtime/cuda_stack_lease.hpp"
#include "runtime/df_progress_trace.hpp"
#include "runtime/resource_cuda.cuh"
#include "runtime/resource_usage.hpp"
#include "scf/cuda/basis_transform_kernels.hpp"
#include "scf/cuda/df_jk_kernels.hpp"
#include "scf/cuda/direct_density_bounds.hpp"
#include "scf/cuda/direct_jk_kernels.hpp"
#include "scf/cuda/direct_jk_plan.hpp"
#include "scf/cuda/direct_jk_source_policy.hpp"
#include "scf/cuda/direct_pair_cache.hpp"
#include "scf/cuda/direct_response_pair_kernels.hpp"
#include "scf/cuda/direct_response_row_capacity.hpp"
#include "scf/cuda/direct_rys_values.hpp"
#include "scf/cuda/metadata_upload.hpp"
#include "scf/cuda/topology.hpp"
#include "scf/cuda_direct_jk_device.hpp"
#include "scf/direct_task_layout.hpp"
#include "scf/md_transform_layout.hpp"
#include "tensor/cuda_vector_accumulation.hpp"

namespace generativeqc::scf {

namespace {
using namespace cuda_execution;

// Diagnostic opt-out for the strict FP64 through-f Rys quadrature value engine.
bool direct_rys_values_enabled_env() noexcept {
  const char* disabled = std::getenv("GENERATIVEQC_DISABLE_DIRECT_RYS_VALUES");
  return !disabled || std::strcmp(disabled, "1") != 0;
}
}  // namespace

DirectJkHostCache::~DirectJkHostCache() {
  if (consumer_stream) (void)cudaStreamSynchronize(consumer_stream);
  if (copy_stream) (void)cudaStreamSynchronize(copy_stream);
  for (unsigned slot = 0; slot < 2; ++slot) {
    if (ready[slot]) (void)cudaEventDestroy(ready[slot]);
    if (consumed[slot]) (void)cudaEventDestroy(consumed[slot]);
    if (device[slot]) (void)runtime::resource_cuda_free(device[slot]);
    if (pinned[slot]) (void)cudaFreeHost(pinned[slot]);
  }
  if (copy_stream) (void)cudaStreamDestroy(copy_stream);
}

CudaDirectJkPlan::~CudaDirectJkPlan() {
  std::optional<runtime::CudaDeviceScope> device_scope;
  if (device_id >= 0) device_scope.emplace(device_id, std::nothrow);
  if (stream) (void)cudaStreamSynchronize(stream);
  host_cache.reset();
  if (std::getenv("GENERATIVEQC_MD_J_COUNTS"))
    std::fprintf(stderr, "MD_J_NORMAL_COUNTS=%zu\nMD_J_RESIDUAL_CANDIDATES=%zu\n", md_j_calls,
                 md_j.residual_candidate_count);
  generated_exchange.reset();
  generated_coulomb.reset();  // Release borrowers before their stream/metadata.
  for (void* pointer : allocations) (void)runtime::resource_cuda_free(pointer);
  if (stream && owns_stream) (void)cudaStreamDestroy(stream);
}

namespace {

struct DirectJkFailure {
  generativeqc_status status;
  std::string detail;
};
void direct_jk_check(cudaError_t error) {
  if (error != cudaSuccess)
    throw DirectJkFailure{source_cuda_status(error), cudaGetErrorString(error)};
}
void direct_jk_require(bool condition, const char* message) {
  if (!condition) throw std::invalid_argument(message);
}

/** Only a complete native endpoint can authorize this optional source. */
bool direct_coulomb_optional_authorized() {
  const auto& promise = runtime::active_device_capacity_promise;
  if (!promise) return false;
  std::lock_guard<std::mutex> lock(runtime::device_resource_mutex);
  return promise->open && promise->optional_direct_coulomb;
}

/** Default to bounded shell ownership for retained derivatives, not SCF values.
 * The existing value-capability and bounded-value opt-in gates remain separate.
 * Value-only and borrowed resident-source plans do not acquire this resource. */
bool direct_shell_derivative_fallback_requested(unsigned derivative_order) {
  if (derivative_order == 0) return false;
  const char* selection = std::getenv("GENERATIVEQC_DIRECT_SHELL_DERIVATIVE_FALLBACK");
  if (!selection || std::strcmp(selection, "1") == 0) return true;
  if (std::strcmp(selection, "0") == 0) return false;
  throw std::invalid_argument("GENERATIVEQC_DIRECT_SHELL_DERIVATIVE_FALLBACK must be '0' or '1'");
}

std::size_t direct_jk_product(std::size_t a, std::size_t b) {
  std::size_t out;
  if (!generativeqc::runtime::checked_multiply(a, b, out)) throw std::bad_alloc();
  return out;
}
std::size_t direct_jk_sum(std::size_t first, std::size_t second) {
  std::size_t result;
  if (!runtime::checked_add(first, second, result)) throw std::bad_alloc();
  return result;
}

/** Dense Cartesian canonical source retained concurrently with through-f J/K.
 * CUB sort/scan storage is optional and must fit outside this inventory. */
struct CanonicalCartesianStorage {
  std::size_t elements, matrix_bytes, rectangular_elements, rectangular_bytes;
  std::size_t shell_bytes, projection_span_bytes, extra_bytes, total_bytes;
};

CanonicalCartesianStorage canonical_cartesian_storage(std::size_t batch, std::size_t nao,
                                                      std::size_t cart, std::size_t shells) {
  const auto elements = direct_jk_product(batch, direct_jk_product(cart, cart));
  const auto matrix_bytes = direct_jk_product(elements, sizeof(double));
  const auto rectangular = direct_jk_product(batch, direct_jk_product(nao, cart));
  const auto rectangular_bytes = direct_jk_product(rectangular, sizeof(double));
  const auto shell_bytes = direct_jk_product(direct_jk_sum(shells, 1U), sizeof(std::int64_t));
  const auto span_bytes = direct_jk_product(direct_jk_product(batch, direct_jk_sum(nao, cart)),
                                            2U * sizeof(std::int32_t));
  const auto metadata =
      direct_jk_product(direct_jk_product(batch, cart), sizeof(std::int32_t) + 3U + sizeof(double));
  auto extra = direct_jk_sum(matrix_bytes, direct_jk_sum(metadata, shell_bytes));
  if (nao != cart) {
    const auto public_bytes =
        direct_jk_product(direct_jk_product(batch, nao), direct_jk_product(nao, sizeof(double)));
    extra = direct_jk_sum(extra, direct_jk_product(public_bytes, 5U));
    extra = direct_jk_sum(extra, direct_jk_product(rectangular_bytes, 3U));
    extra = direct_jk_sum(extra, direct_jk_sum(span_bytes, batch));
  }
  const auto pairs =
      direct_jk_product(batch, direct_jk_product(cart, direct_jk_sum(cart, 1U)) / 2U);
  const auto total =
      direct_jk_sum(extra, direct_jk_sum(direct_jk_product(matrix_bytes, 6U),
                                         direct_jk_product(pairs, 2U * sizeof(std::int32_t))));
  return {elements,    matrix_bytes, rectangular, rectangular_bytes,
          shell_bytes, span_bytes,   extra,       total};
}

std::size_t canonical_bucket_values(std::size_t first, std::size_t second, bool same) {
  return same ? direct_jk_product(first, direct_jk_sum(first, 1)) / 2
              : direct_jk_product(first, second);
}
void direct_jk_require_disjoint(const void* a, std::size_t na, const void* b, std::size_t nb) {
  if (!a || !b) return;
  const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
  direct_jk_require(x <= std::numeric_limits<std::uintptr_t>::max() - na &&
                        y <= std::numeric_limits<std::uintptr_t>::max() - nb &&
                        (x + na <= y || y + nb <= x),
                    "device direct J/K writable buffers alias");
}
/** Optional descriptors admit MD only after retained normal owners are charged.
 * Geometry transforms stay on the owning CUDA stream; host preparation only
 * inventories shell/primitive metadata and enforces the owner's remaining
 * device capacity, after retained normal owners have already been charged. */
struct MdJHost {
  std::vector<MdJPair> pairs;
  std::vector<MdJPrimitive> primitives;
  std::vector<std::uint32_t> ordered;
  std::vector<std::uint16_t> transform_slots;
  std::array<std::size_t, 6> class_offsets{};
  std::size_t transforms{}, hermites{}, bytes{};
  bool work_counts{};
  bool reciprocal{};
  bool reference_engine{};
  bool primitive_engine{};
  std::size_t maximum_pair_primitives{};
  MdJHierarchyStorage hierarchy_layout{};
  std::array<std::size_t, 6> pair_loc_offsets{};
  std::size_t preparation_bytes{};

  bool prepare(const HostBatch& host, std::size_t available) {
    const char* disabled = std::getenv("GENERATIVEQC_DISABLE_MD_J");
    if ((disabled && std::strcmp(disabled, "1") == 0) || host.nbf < 8 ||
        std::any_of(
            host.shell_angular.begin(), host.shell_angular.end(),
            [](unsigned angular) { return angular > 2; }))
      return false;
    // The caller has already reserved mandatory owners and supplies this
    // plan's remaining budget. Do not clamp it again to the private KS
    // shape-estimate reservation: an explicit larger owner budget is usable.
    const char* counts = std::getenv("GENERATIVEQC_MD_J_WORK_COUNTS");
    work_counts = counts && std::strcmp(counts, "1") == 0;
    const char* reuse = std::getenv("GENERATIVEQC_MD_J_RECIPROCAL");
    if (reuse && std::strcmp(reuse, "0") != 0 && std::strcmp(reuse, "1") != 0)
      throw std::invalid_argument("GENERATIVEQC_MD_J_RECIPROCAL must be 0 or 1");
    reciprocal = !reuse || std::strcmp(reuse, "1") == 0;
    const char* engine = std::getenv("GENERATIVEQC_MD_J_ENGINE");
    if (engine && std::strcmp(engine, "incumbent") != 0 && std::strcmp(engine, "reference") != 0 &&
        std::strcmp(engine, "primitive") != 0)
      throw std::invalid_argument(
          "GENERATIVEQC_MD_J_ENGINE must be incumbent, reference or primitive");
    // Prefer complete primitive contraction after endpoint qualification. The
    // hierarchy remains optional: a capacity miss below retains incumbent MD.
    const bool request_primitive = !engine || std::strcmp(engine, "primitive") == 0;
    const bool request_reference =
        request_primitive || (engine && std::strcmp(engine, "reference") == 0);
    const auto total_pairs = host.shell_pair_first.size();
    if (total_pairs > std::numeric_limits<std::uint32_t>::max() ||
        host.shell_pair_primitive_offsets.back() > std::numeric_limits<std::int32_t>::max())
      return false;
    // A same-shell primitive pair has identical spatial products under
    // exchanging its two primitive indices. Store one triangular descriptor;
    // the cached E transform carries the off-diagonal multiplicity of two.
    // Distinct shells retain every ordered product, including coincident atoms.
    auto primitive_census = static_cast<std::size_t>(host.shell_pair_primitive_offsets.back());
    for (std::size_t pair = 0; pair < total_pairs; ++pair) {
      const auto shell = host.shell_pair_first[pair];
      if (shell != host.shell_pair_second[pair]) continue;
      const auto count = static_cast<std::size_t>(host.shell_primitive_offsets[shell + 1] -
                                                  host.shell_primitive_offsets[shell]);
      primitive_census -= count * (count - 1) / 2;
    }
    bytes = kMdSourceFixedBytes + (work_counts ? sizeof(MdJWorkCounts) : 0) +
            direct_jk_product(total_pairs,
                              sizeof(MdJPair) + 3 * sizeof(double) + sizeof(std::uint32_t));
    bytes += direct_jk_product(primitive_census, sizeof(MdJPrimitive) + sizeof(std::uint32_t));
    bytes += direct_jk_product(host.system_shell_offsets.size(), 3 * sizeof(std::int64_t));
    if (bytes > available) return false;
    std::map<MdTransformShell, std::size_t> signatures;
    std::vector<MdTransformShell> expansions;
    std::vector<std::size_t> shell_signatures;
    for (std::size_t shell = 0; shell < host.shell_angular.size(); ++shell) {
      MdTransformShell expansion;
      for (auto ao = host.shell_ao_offsets[shell]; ao < host.shell_ao_offsets[shell + 1]; ++ao) {
        MdTransformComponent component;
        for (unsigned term = 0; term < host.ao_term_counts[ao]; ++term) {
          const auto offset = (ao * molecule::kMaximumAoExpansionTerms + term) * 3;
          component.push_back({host.ao_term_angular[offset], host.ao_term_angular[offset + 1],
                               host.ao_term_angular[offset + 2]});
        }
        expansion.push_back(std::move(component));
      }
      const auto [signature, inserted] = signatures.emplace(expansion, expansions.size());
      if (inserted) expansions.push_back(std::move(expansion));
      shell_signatures.push_back(signature->second);
    }
    std::map<std::pair<std::size_t, std::size_t>, std::pair<std::uint32_t, std::uint32_t>> maps;
    for (std::size_t index = 0; index < total_pairs; ++index) {
      const auto first = host.shell_pair_first[index], second = host.shell_pair_second[index];
      const auto system = host.shell_pair_systems[index];
      const unsigned angular = host.shell_angular[first] + host.shell_angular[second];
      const auto count = md_j_hermite_count(angular);
      const auto first_count = host.shell_ao_offsets[first + 1] - host.shell_ao_offsets[first];
      const auto second_count = host.shell_ao_offsets[second + 1] - host.shell_ao_offsets[second];
      const auto signature = std::make_pair(shell_signatures[first], shell_signatures[second]);
      auto map = maps.find(signature);
      if (map == maps.end()) {
        const auto layout =
            md_transform_layout(expansions[signature.first], expansions[signature.second], angular);
        const auto map_bytes = direct_jk_product(layout.slots.size(), sizeof(std::uint16_t));
        if (map_bytes > available - bytes ||
            transform_slots.size() >
                std::numeric_limits<std::uint32_t>::max() - layout.slots.size())
          return false;
        const auto offset = static_cast<std::uint32_t>(transform_slots.size());
        bytes += map_bytes;
        transform_slots.insert(transform_slots.end(), layout.slots.begin(), layout.slots.end());
        map = maps.emplace(signature, std::make_pair(offset, layout.values)).first;
      }
      const auto shell_primitives =
          host.shell_primitive_offsets[first + 1] - host.shell_primitive_offsets[first];
      const auto primitive_count = first == second ? shell_primitives * (shell_primitives + 1) / 2
                                                   : host.shell_pair_primitive_offsets[index + 1] -
                                                         host.shell_pair_primitive_offsets[index];
      const auto pair_hermites = direct_jk_product(primitive_count, count);
      const auto pair_transforms = direct_jk_product(primitive_count, map->second.second);
      const auto extra_bytes =
          direct_jk_product(pair_transforms + 2 * pair_hermites, sizeof(double));
      if (extra_bytes > available - bytes) return false;
      bytes += extra_bytes;
      const auto ao_base = static_cast<std::int64_t>(system) * host.nbf;
      pairs.push_back(
          {system, first, second, static_cast<std::int32_t>(host.shell_ao_offsets[first] - ao_base),
           static_cast<std::int32_t>(host.shell_ao_offsets[second] - ao_base),
           static_cast<std::int32_t>(first_count), static_cast<std::int32_t>(second_count), angular,
           count, static_cast<std::uint32_t>(primitives.size()),
           static_cast<std::uint32_t>(primitives.size() + primitive_count), map->second.first});
      for (auto first_primitive = host.shell_primitive_offsets[first];
           first_primitive < host.shell_primitive_offsets[first + 1]; ++first_primitive) {
        for (auto second_primitive = host.shell_primitive_offsets[second];
             second_primitive < host.shell_primitive_offsets[second + 1]; ++second_primitive) {
          if (first == second && second_primitive > first_primitive) continue;
          primitives.push_back({static_cast<std::uint32_t>(index),
                                first_primitive,
                                second_primitive,
                                transforms,
                                hermites,
                                0.0,
                                {}});
          transforms += map->second.second;
          hermites += count;
        }
      }
    }
    for (unsigned angular = 0; angular <= 4; ++angular) {
      class_offsets[angular] = ordered.size();
      for (std::size_t index = 0; index < primitives.size(); ++index)
        if (pairs[primitives[index].pair].angular == angular)
          ordered.push_back(static_cast<std::uint32_t>(index));
    }
    class_offsets[5] = ordered.size();
    if (request_reference) {
      std::uint64_t counts[5]{};
      for (unsigned angular = 0; angular < 5; ++angular) {
        counts[angular] = class_offsets[angular + 1] - class_offsets[angular];
        pair_loc_offsets[angular + 1] =
            pair_loc_offsets[angular] + counts[angular] * md_j_hermite_count(angular);
      }
      // Charge the hierarchy to this same owner budget. Insufficient capacity
      // retains the admitted incumbent MD pipeline without another allocation.
      const auto primitive_bytes =
          request_primitive ? direct_jk_sum(direct_jk_product(primitives.size(), sizeof(double)),
                                            sizeof(MdJPrimitiveScreenState))
                            : 0;
      if (primitive_bytes > available - bytes) return true;
      hierarchy_layout = md_j_hierarchy_storage(counts, available - bytes - primitive_bytes);
      reference_engine = hierarchy_layout.valid;
      if (reference_engine) {
        primitive_engine = request_primitive;
        bytes += hierarchy_layout.bytes + primitive_bytes;
        preparation_bytes = direct_jk_product(
            primitive_engine ? primitives.size() : 2 * pairs.size(), sizeof(double));
        for (const auto& pair : pairs)
          maximum_pair_primitives = std::max(
              maximum_pair_primitives, std::size_t(pair.primitive_end - pair.primitive_begin));
      }
    }
    return true;
  }
};
void direct_jk_finite(const std::vector<double>& values) {
  for (double value : values) direct_jk_require(std::isfinite(value), "nonfinite direct J/K data");
}
void direct_jk_finite_result(const std::vector<double>& values) {
  for (double value : values)
    if (!std::isfinite(value))
      throw DirectJkFailure{GENERATIVEQC_STATUS_NUMERICAL_FAILURE, "nonfinite direct J/K result"};
}
/** Fence before local download buffers unwind on a CUDA exception. The outer
 * status guard alone runs too late to protect buffers owned inside its lambda.
 */
struct DirectJkDownloadFence {
  cudaStream_t stream;
  ~DirectJkDownloadFence() {
    if (stream) (void)cudaStreamSynchronize(stream);
  }
  void complete() {
    direct_jk_check(cudaStreamSynchronize(stream));
    stream = nullptr;
  }
};
/** Roll back an optional allocation group without releasing an earlier owner.
 * Preparation must fence its local upload/download staging before unwinding.
 * The second fence here also checks asynchronous errors before any device free.
 */
template <class Prepare, class Restore>
void direct_jk_optional_storage(CudaDirectJkPlan& plan, bool optional, std::string& detail,
                                Prepare prepare, Restore restore,
                                const int* numerical_failure = nullptr) {
  const auto retained_allocations = plan.allocations.size();
  const auto retained_bytes = plan.device_bytes;
  try {
    prepare();
    return;
  } catch (const DirectJkFailure& failure) {
    if (!optional || failure.status != GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw;
  } catch (const std::bad_alloc&) {
    if (!optional) throw;
  } catch (cudaError_t error) {
    if (!optional || error != cudaErrorMemoryAllocation) throw;
  }
  direct_jk_check(cudaStreamSynchronize(plan.stream));
  // A queued bound-status download can complete only while the failed
  // preparation unwinds. Allocation fallback must not hide that earlier fault.
  if (numerical_failure && *numerical_failure)
    throw DirectJkFailure{GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                          "nonfinite canonical Cartesian Schwarz bound"};
  while (plan.allocations.size() > retained_allocations) {
    direct_jk_check(runtime::resource_cuda_free(plan.allocations.back()));
    plan.allocations.pop_back();
  }
  plan.device_bytes = retained_bytes;
  restore();
  const auto error = cudaGetLastError();
  if (error != cudaErrorMemoryAllocation) direct_jk_check(error);
  detail.clear();
}
/** Always fence failed uploads too: caller-owned pageable buffers may die on return. */
template <class Function>
generativeqc_status direct_jk_guard(CudaDirectJkPlan* plan, std::string& detail,
                                    Function function) {
  detail.clear();
  try {
    function();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const DirectJkFailure& failure) {
    if (plan && plan->stream) (void)cudaStreamSynchronize(plan->stream);
    detail = failure.detail;
    return failure.status;
  } catch (const std::bad_alloc&) {
    if (plan && plan->stream) (void)cudaStreamSynchronize(plan->stream);
    detail = "direct J/K allocation exceeds available capacity";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (cudaError_t error) {
    if (plan && plan->stream) (void)cudaStreamSynchronize(plan->stream);
    detail = cudaGetErrorString(error);
    return source_cuda_status(error);
  } catch (const std::exception& error) {
    if (plan && plan->stream) (void)cudaStreamSynchronize(plan->stream);
    detail = error.what();
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
}

DirectCoulombRange direct_exchange_range(const FockTermSpec& term) {
  if (!term.present || term.op == FockOperator::FullRange) return DirectCoulombRange::Full;
  if (term.op == FockOperator::ShortRange) return DirectCoulombRange::Short;
  if (term.op == FockOperator::LongRange) return DirectCoulombRange::Long;
  throw std::invalid_argument("unknown exact-exchange radial operator");
}
/** A range lease cannot stand in for full Coulomb or another radial source. */
bool direct_jk_resident_operator_matches(const CudaDirectJkPlan* plan,
                                         FockBuildSpec spec) noexcept {
  if (!plan) return false;
  if (plan->resident_operator == FockOperator::FullRange)
    return !spec.exchange.present || spec.exchange.op == FockOperator::FullRange;
  return !spec.coulomb.present && spec.exchange.present &&
         spec.exchange.op == plan->resident_operator && spec.exchange.omega == plan->resident_omega;
}

bool direct_jk_resident_matches(const CudaDirectJkPlan* plan, FockBuildSpec spec) noexcept {
  return plan && plan->resident_values && direct_jk_resident_operator_matches(plan, spec);
}

FockBuildSpec direct_jk_strategy(const CudaDirectJkPlan* plan, FockBuildSpec spec,
                                 std::size_t begin, std::size_t count) {
  direct_jk_require(plan != nullptr, "null direct J/K plan");
  direct_jk_require(begin < plan->diagnostic.batch_size && count > 0 &&
                        count <= plan->diagnostic.batch_size - begin,
                    "direct J/K item range is invalid");
  spec = resolve_fock_build(spec, FockBackend::Cuda).spec;
  for (const auto* term : {&spec.coulomb, &spec.exchange})
    direct_jk_require(!term->present || term->approximation == FockApproximation::Exact,
                      "exact direct source cannot execute a fitted provider");
  direct_jk_require(!spec.coulomb.present || spec.coulomb.op == FockOperator::FullRange,
                    "direct CUDA Coulomb supports only the full-range operator");
  // The existing full-range Schwarz matrix is a conservative bound for both
  // erf(omega r)/r and erfc(omega r)/r: their Fourier multipliers are
  // nonnegative and bounded above by the full Coulomb multiplier.
  direct_jk_require(spec.derivative_order <= plan->derivative_order,
                    "direct source lacks requested derivative capability");
  return spec;
}
FockBuildSpec direct_jk_spec(const CudaDirectJkPlan* plan, FockBuildSpec spec,
                             const std::vector<double>& density, const std::vector<double>& beta,
                             std::size_t begin, std::size_t count) {
  spec = direct_jk_strategy(plan, spec, begin, count);
  direct_jk_require(
      density.size() == count * plan->diagnostic.nbf * plan->diagnostic.nbf &&
          (spec.spin == FockSpin::Unrestricted ? beta.size() == density.size() : beta.empty()),
      "direct J/K density/spin dimensions mismatch");
  direct_jk_finite(density);
  direct_jk_finite(beta);
  return spec;
}
void direct_jk_upload_density(CudaDirectJkPlan& plan, const std::vector<double>& density,
                              const std::vector<double>& beta, std::size_t offset) {
  const std::size_t bytes = density.size() * sizeof(double);
  direct_jk_check(cudaMemcpyAsync(plan.density + offset, density.data(), bytes,
                                  cudaMemcpyHostToDevice, plan.stream));
  if (!beta.empty())
    direct_jk_check(cudaMemcpyAsync(plan.beta + offset, beta.data(), bytes, cudaMemcpyHostToDevice,
                                    plan.stream));
}
}  // namespace

std::size_t cuda_direct_jk_device_bytes(std::size_t batch, std::size_t nao, std::size_t atoms,
                                        std::size_t shells, std::size_t primitives,
                                        unsigned derivative_order) {
  direct_jk_require(batch && nao && atoms && shells && primitives && derivative_order <= 1,
                    "invalid direct J/K resource shape");
  std::size_t bytes = sizeof(int);
  const auto add = [&](std::size_t count, std::size_t width) {
    const auto term = direct_jk_product(count, width);
    if (!generativeqc::runtime::checked_add(bytes, term, bytes)) throw std::bad_alloc();
  };
  const auto aos = direct_jk_product(batch, nao);
  const auto matrices = direct_jk_product(aos, nao);
  direct_jk_require(matrices <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
                        atoms <= static_cast<std::size_t>(std::numeric_limits<int>::max()) / 3,
                    "direct J/K resource shape exceeds launch dimensions");
  // These are the GENERATIVEQC_DIRECT_METADATA fields, with the packer's fixed
  // three-term public AO expansion. No Cartesian quartet task table uploads.
  add(batch, sizeof(std::int64_t));
  add(1, sizeof(std::int64_t));  // terminal atom offset
  // atom_systems + atomic_numbers + Cartesian positions.
  add(atoms, 2 * sizeof(std::int32_t) + 3 * sizeof(double));
  add(shells, sizeof(std::int32_t) + sizeof(std::uint8_t) + sizeof(std::int64_t));
  add(1, sizeof(std::int64_t));  // terminal primitive offset
  add(aos, sizeof(std::int32_t) + 10 * sizeof(std::uint8_t) + 3 * sizeof(double));
  add(primitives, 2 * sizeof(double));
  add(matrices, 6 * sizeof(double));
  if (derivative_order) add(atoms, 9 * sizeof(double));
  return bytes;
}

std::size_t cuda_direct_coulomb_device_bytes(std::size_t batch, std::size_t nao, std::size_t atoms,
                                             std::size_t shells, std::size_t primitives,
                                             unsigned derivative_order, bool reserve_optional_md,
                                             std::size_t cartesian_nao, bool reserve_canonical) {
  auto bytes = cuda_direct_jk_device_bytes(batch, nao, atoms, shells, primitives, derivative_order);
  const auto add = [&](std::size_t n, std::size_t width) {
    bytes = runtime::size_add(bytes, runtime::size_mul(n, width));
  };
  // Metadata-aware callers can avoid reserving four times the Cartesian
  // matrix storage for a nearly Cartesian public basis. This is still a dry
  // capacity query; no topology packing, CUDA work or allocation is needed.
  // Shape-only callers retain the existing through-f conservative envelope.
  direct_jk_require(!cartesian_nao || cartesian_nao >= nao,
                    "Cartesian direct J/K dimension is smaller than the public basis");
  const auto cart = cartesian_nao ? cartesian_nao : runtime::size_mul(nao, 2);
  const auto public_elements = runtime::size_mul(batch, runtime::size_mul(nao, nao));
  const auto cart_elements = runtime::size_mul(batch, runtime::size_mul(cart, cart));
  add(cart_elements, 4 * sizeof(double));    // Density, J, J correction and Schwarz.
  add(public_elements, 6 * sizeof(double));  // Two rectangular and two public matrices.
  add(runtime::size_mul(batch, cart), sizeof(std::int32_t) + 3 + sizeof(double));
  add(runtime::size_mul(shells, shells),
      3 * sizeof(std::int32_t) + sizeof(std::int64_t) + sizeof(std::uint32_t) + sizeof(double));
  // Generated J retains density-conditioned bounds even without a K/force
  // lease. Keep this shape-only envelope consistent with its optional owner.
  add(runtime::size_mul(shells, shells), sizeof(cuda_execution::ShellPairDensityBounds));
  add(batch, (1 + detail::kDirectShellPairClassCount) * sizeof(double));
  add(runtime::size_mul(primitives, primitives), sizeof(cuda_execution::PrimitivePairData));
  add(shells, sizeof(std::int64_t));
  // Generated shell topology also retains public shell AO offsets so
  // one-electron derivatives can borrow the same immutable geometry owner.
  add(shells + 1, sizeof(std::int64_t));
  add(batch + 1, 2 * sizeof(std::int64_t) + 10 * sizeof(std::uint32_t));
  add(batch, sizeof(std::uint8_t));
  add(1, sizeof(cuda_execution::GeneratedShellPairStream) + 2 * sizeof(std::int64_t) +
             detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t));
  if (derivative_order) {
    // Retain the generated full-range exchange owner as a stationary shell
    // derivative lease. Bounds use total shell counts as conservative shape-only
    // envelopes; no topology enumeration occurs in this query.
    const auto pairs = runtime::size_mul(shells, shells);
    const auto rectangular = runtime::size_mul(batch, runtime::size_mul(nao, cart));
    add(cart_elements, 4 * sizeof(double));
    add(public_elements, 4 * sizeof(double));
    add(rectangular, 4 * sizeof(double));
    add(pairs, 3 * sizeof(double) + sizeof(std::uint32_t) + sizeof(double));
    add(batch, 11 * sizeof(double));
    add(detail::kDirectQuartetShellClassCount, sizeof(std::uint32_t));
    add(atoms, 9 * sizeof(double));
    add(batch + 1, 2 * sizeof(std::int64_t));
    // The bounded force owner retains its cursor plus three qualification counters.
    add(1, sizeof(cuda_execution::GeneratedShellPairStream) + 4 * sizeof(unsigned long long));
  }
  if (reserve_canonical) {
    // This source is separate from generated Coulomb/exchange even though
    // both use the same Cartesian AO extent. Charge their simultaneous life.
    add(canonical_cartesian_storage(batch, nao, cart, shells).total_bytes, 1U);
    // Through-f also retains shell pair indices for its one-electron lease.
    add(runtime::size_add(shells, 1U), sizeof(std::int64_t));
    add(runtime::size_mul(shells, shells), 2U * sizeof(std::int32_t));
  }
  const char* disabled = std::getenv("GENERATIVEQC_DISABLE_MD_J");
  if (reserve_optional_md &&
      (!runtime::active_device_resource_ledger || direct_coulomb_optional_authorized()) &&
      nao >= 8 && (!disabled || std::strcmp(disabled, "1") != 0))
    add(1, cuda_execution::kMdJDefaultReservation);
  return bytes;
}

std::array<std::size_t, 2> cuda_direct_coulomb_optional_capacity(std::size_t nao) {
  if (nao < 8) return {};
  const auto device = cuda_execution::kMdJDefaultReservation;
  // Four copies cover descriptor-vector growth, upload metadata and bound
  // downloads. Through-d shell expansion/signature maps have at most nao
  // entries and nao^2 pair keys, each covered by 1024 value-metadata bytes.
  // Include the small ordered-Schwarz permutation in the same host envelope.
  const auto dimension = runtime::size_add(nao, 1);
  const auto metadata = runtime::size_mul(1024, runtime::size_mul(dimension, dimension));
  return {runtime::size_add(runtime::size_mul(4, device), metadata), device};
}

/** One authority for the retained row topology plus transient CUB inventory. */
static std::size_t direct_jk_pair_layout_bytes(std::size_t pairs, std::size_t segments,
                                               std::size_t workspace) {
  const auto rows = direct_jk_product(pairs, 7U * sizeof(std::uint64_t));
  const auto keys_and_order =
      direct_jk_product(pairs, 2U * (sizeof(double) + sizeof(std::int32_t)));
  const auto offsets = direct_jk_product(direct_jk_sum(segments, 1U), sizeof(int));
  return direct_jk_sum(direct_jk_sum(rows, workspace), direct_jk_sum(offsets, keys_and_order));
}

generativeqc_status cuda_direct_jk_resident_layout_device_bytes(std::size_t batch,
                                                                std::size_t direct_nbf,
                                                                std::size_t& bytes,
                                                                std::string& detail) {
  bytes = 0;
  if (!batch || !direct_nbf) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  return direct_jk_guard(nullptr, detail, [&] {
    const auto pairs_per_item = direct_jk_product(direct_nbf, direct_jk_sum(direct_nbf, 1U)) / 2U;
    const auto pairs = direct_jk_product(batch, pairs_per_item);
    const auto segments = direct_jk_product(batch, 7U);
    if (pairs > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        segments > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw DirectJkFailure{GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                            "screened resident layout exceeds CUB dimensions"};
    std::size_t workspace = 0;
    direct_jk_check(canonical_pair_workspace(static_cast<int>(pairs), static_cast<int>(segments),
                                             static_cast<int>(pairs_per_item), workspace));
    bytes = direct_jk_pair_layout_bytes(pairs, segments, workspace);
  });
}

static generativeqc_status create_cuda_direct_jk_plan_impl(
    int device_id, const std::vector<core::System>& systems, unsigned derivative_order,
    double screening_tolerance, std::size_t budget, CudaDirectJkPlan** output,
    CudaDirectJkDiagnostic& diagnostic, std::string& detail, cudaStream_t caller_stream,
    bool resident_source_only = false, bool shared_source_geometry = false) {
  if (output) *output = nullptr;
  diagnostic = {};
  return direct_jk_guard(nullptr, detail, [&] {
    direct_jk_require(output && device_id >= 0 && !systems.empty() && derivative_order <= 1 &&
                          std::isfinite(screening_tolerance) && screening_tolerance >= 0.0 &&
                          budget > 0,
                      "invalid direct J/K preparation request");
    const std::size_t coordinates = direct_jk_product(systems.front().atoms.size(), 3);
    direct_jk_require(coordinates > 0, "direct J/K source requires atoms");
    for (const auto& system : systems) {
      direct_jk_require(system.atoms.size() == systems.front().atoms.size(),
                        "direct J/K coordinate counts differ");
      direct_jk_require(system.basis_representation == GENERATIVEQC_BASIS_CARTESIAN ||
                            system.basis_representation == GENERATIVEQC_BASIS_SPHERICAL,
                        "unknown direct J/K AO representation");
      // Check direct C++ inputs before AO counting/packing or any CUDA work.
      for (const auto& atom : system.atoms)
        for (double coordinate : atom.position)
          direct_jk_require(std::isfinite(coordinate), "nonfinite direct J/K geometry");
      for (const auto& shell : system.shells) {
        direct_jk_require(shell.angular_momentum <= 3 && shell.atom_index < system.atoms.size() &&
                              !shell.primitives.empty(),
                          "invalid direct J/K shell");
        for (const auto& primitive : shell.primitives)
          direct_jk_require(std::isfinite(primitive.exponent) && primitive.exponent > 0.0 &&
                                std::isfinite(primitive.coefficient),
                            "invalid direct J/K primitive");
      }
    }
    HostBatch host;
    // This provider uploads AO/shell data and constructs its own generated or
    // bounded shell schedules. Building Direct-HF's unused PSSS catalog here
    // adds quartic setup work; skipping it must retain the direct AO transform.
    direct_jk_require(
        pack_host_batch(systems, std::vector<const std::vector<double>*>(systems.size()), host,
                        true, false, true, ResidentPsssPolicy::Skip),
        "direct J/K basis cannot be packed");
    const std::size_t matrix = direct_jk_product(host.nbf, host.nbf);
    (void)direct_jk_product(matrix, matrix);
    const std::size_t elements = direct_jk_product(matrix, systems.size());
    const std::size_t coord_elements = direct_jk_product(coordinates, systems.size());
    direct_jk_require(
        elements <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
            coord_elements <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
        "direct J/K launch dimensions exceed CUDA limits");
    std::size_t metadata = 0;
    auto count = [&](const auto& values) {
      const auto bytes = direct_jk_product(values.size(), sizeof(values[0]));
      if (!generativeqc::runtime::checked_add(metadata, bytes, metadata)) throw std::bad_alloc();
    };
#define GENERATIVEQC_DIRECT_METADATA(F) \
  F(atom_offsets);                      \
  F(atom_systems);                      \
  F(atomic_numbers);                    \
  F(positions);                         \
  F(shell_atoms);                       \
  F(shell_angular);                     \
  F(shell_primitive_offsets);           \
  F(ao_shells);                         \
  F(ao_term_counts);                    \
  F(ao_term_angular);                   \
  F(ao_term_coefficients);              \
  F(primitive_exponents);               \
  F(primitive_coefficients)
#define GENERATIVEQC_DIRECT_COUNT(field) count(host.field)
    GENERATIVEQC_DIRECT_METADATA(GENERATIVEQC_DIRECT_COUNT);
#undef GENERATIVEQC_DIRECT_COUNT
    const auto matrix_bytes = direct_jk_product(elements, sizeof(double));
    const auto gradient_bytes =
        derivative_order ? direct_jk_product(direct_jk_product(coord_elements, 3), sizeof(double))
                         : 0;
    std::size_t required = direct_jk_product(matrix_bytes, 6);
    if (!generativeqc::runtime::checked_add(required, gradient_bytes, required) ||
        !generativeqc::runtime::checked_add(required, sizeof(int), required) ||
        !generativeqc::runtime::checked_add(required, metadata, required) || required > budget)
      throw std::bad_alloc();
    direct_jk_require(
        required == cuda_direct_jk_device_bytes(systems.size(), host.nbf,
                                                host.atomic_numbers.size(), host.shell_atoms.size(),
                                                host.primitive_exponents.size(), derivative_order),
        "direct J/K allocation inventory drifted from packed storage");
    runtime::CudaDeviceScope device_scope(device_id, direct_jk_check);
    // The independent Schwarz bounds launch can grow the stack before the
    // optional generated owner is prepared. Capture the baseline before it.
    runtime::cuda_record_stack_baseline(device_id);
    auto plan = std::make_unique<CudaDirectJkPlan>();
    const bool optional_coulomb = direct_coulomb_optional_authorized();
    plan->device_id = device_id;
    plan->derivative_order = derivative_order;
    plan->matrix_elements = elements;
    plan->coordinate_elements = coord_elements;
    plan->coordinates_per_item = coordinates;
    plan->screening_tolerance = screening_tolerance;
    configure_direct_coulomb_recurrence(plan->batch);
    // Prove the complete angular-pass domain before selecting a kernel that
    // intentionally omits the generic per-AO recurrence and its private frame.
    if (!host.shell_angular.empty())
      plan->batch.direct_maximum_shell_angular =
          *std::max_element(host.shell_angular.begin(), host.shell_angular.end());
    plan->batch.batch_size = static_cast<std::int32_t>(systems.size());
    plan->batch.nbf = static_cast<std::int32_t>(host.nbf);
    plan->batch.direct_nbf = static_cast<std::int32_t>(host.direct_nbf);
    plan->batch.total_atoms = static_cast<std::int64_t>(host.atomic_numbers.size());
    plan->batch.total_shells = static_cast<std::int64_t>(host.shell_atoms.size());
    if (caller_stream) {
      plan->stream = caller_stream;
      plan->owns_stream = false;
    } else {
      direct_jk_check(cudaStreamCreateWithFlags(&plan->stream, cudaStreamNonBlocking));
    }
    auto upload = [&](const void* values, std::size_t bytes) -> void* {
      void* pointer{};
      const auto status = source_upload(*plan, values, bytes, &pointer, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) throw DirectJkFailure{status, detail};
      return pointer;
    };
#define GENERATIVEQC_DIRECT_UPLOAD(field)                       \
  plan->batch.field = static_cast<decltype(plan->batch.field)>( \
      upload(host.field.data(), host.field.size() * sizeof(host.field[0])))
    GENERATIVEQC_DIRECT_METADATA(GENERATIVEQC_DIRECT_UPLOAD);
#undef GENERATIVEQC_DIRECT_UPLOAD
#undef GENERATIVEQC_DIRECT_METADATA
    // source_upload is a shared metadata helper; scratch has no host initializer.
    auto scratch = [&](std::size_t bytes) -> double* {
      if (!bytes) return nullptr;
      void* pointer{};
      direct_jk_check(runtime::resource_cuda_malloc(&pointer, bytes));
      try {
        plan->allocations.push_back(pointer);
      } catch (...) {
        runtime::resource_cuda_free(pointer);
        throw;
      }
      plan->device_bytes += bytes;
      return static_cast<double*>(pointer);
    };
    plan->density = scratch(matrix_bytes);
    plan->beta = scratch(matrix_bytes);
    plan->coulomb = scratch(matrix_bytes);
    plan->alpha_exchange = scratch(matrix_bytes);
    plan->beta_exchange = scratch(matrix_bytes);
    plan->bounds = scratch(matrix_bytes);
    plan->derivative = scratch(gradient_bytes);
    plan->numerical_failure = reinterpret_cast<int*>(scratch(sizeof(int)));
    direct_jk_check(cudaMemsetAsync(plan->numerical_failure, 0, sizeof(int), plan->stream));
    std::vector<std::int32_t> bounds_order;
    const auto* order_choice = std::getenv("GENERATIVEQC_DIRECT_ORDERED_SCHWARZ");
    if ((!order_choice || std::strcmp(order_choice, "0") != 0) &&
        (!runtime::active_device_resource_ledger || optional_coulomb)) {
      try {
        bounds_order.resize(systems.size() * host.nbf);
        for (std::size_t item = 0; item < systems.size(); ++item) {
          auto begin = bounds_order.begin() + item * host.nbf;
          for (std::size_t ao = 0; ao < host.nbf; ++ao) begin[ao] = ao;
          const auto signature = [&](std::int32_t ao) {
            const auto index = item * host.nbf + ao;
            const auto shell = host.ao_shells[index];
            return std::array<std::int64_t, 4>{
                host.shell_angular[shell],
                host.shell_primitive_offsets[shell + 1] - host.shell_primitive_offsets[shell],
                host.ao_term_counts[index], ao};
          };
          // Neighboring lanes should have comparable primitive/expansion work.
          // Only output ownership is permuted: every oriented (ij|ij) keeps
          // its original evaluator and summation order, including signed AOs.
          std::sort(begin, begin + host.nbf,
                    [&](auto a, auto b) { return signature(a) < signature(b); });
        }
      } catch (const std::bad_alloc&) {
        bounds_order.clear();  // Optional host scheduling cannot refuse a plan.
      }
    }
    // The density is uninitialized until replay. Borrow its first B*N int32
    // slots for this preparation-only permutation; B*N^2 doubles always fit.
    // The existing synchronization below ends both host and device borrowing.
    DirectJkDownloadFence bounds_fence{plan->stream};
    const auto* device_order =
        bounds_order.empty() ? nullptr : reinterpret_cast<std::int32_t*>(plan->density);
    if (device_order)
      direct_jk_check(cudaMemcpyAsync(const_cast<std::int32_t*>(device_order), bounds_order.data(),
                                      bounds_order.size() * sizeof(std::int32_t),
                                      cudaMemcpyHostToDevice, plan->stream));
    const auto blocks =
        static_cast<unsigned>((elements + kIndependentJkThreads - 1) / kIndependentJkThreads);
    launch_independent_jk_bounds_kernel(blocks, kIndependentJkThreads, 0, plan->stream, plan->batch,
                                        plan->bounds, plan->numerical_failure, false, device_order);
    direct_jk_check(cudaGetLastError());
    int numerical_failure = 0;
    direct_jk_check(cudaMemcpyAsync(&numerical_failure, plan->numerical_failure, sizeof(int),
                                    cudaMemcpyDeviceToHost, plan->stream));
    direct_jk_check(cudaStreamSynchronize(plan->stream));
    bounds_fence.complete();
    if (numerical_failure)
      throw DirectJkFailure{GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                            "nonfinite direct J/K Schwarz bound"};
    // Derivative capability is orthogonal to the value schedule. When budgeted,
    // retain the same generated full-range exchange owner for stationary shell
    // derivatives; value-only plans keep its force scratch disabled.
    // Full-range SPD coverage does not cover SR/LR exchange. Reserve its
    // existing generated owner first, then use only the remaining budget for
    // canonical range sources. This keeps an optional range acceleration from
    // displacing the established full-range value/force provider.
    const bool through_f = std::any_of(host.shell_angular.begin(), host.shell_angular.end(),
                                       [](auto angular) { return angular == 3; });
    const bool protect_through_f_derivative = !resident_source_only && through_f &&
                                              derivative_order &&
                                              runtime::active_device_resource_ledger;
    const auto through_f_derivative_headroom = [&] {
      if (!protect_through_f_derivative) return std::size_t{0};
      const auto generated_and_base = cuda_direct_coulomb_device_bytes(
          systems.size(), host.nbf, host.atomic_numbers.size(), host.shell_atoms.size(),
          host.primitive_exponents.size(), derivative_order);
      // Only the generated owner and the borrowed one-electron shell indices
      // are still to come. The generic base has already been charged.
      const auto shell_offsets =
          direct_jk_product(host.shell_ao_offsets.size(), sizeof(std::int64_t));
      const auto shell_pairs =
          direct_jk_product(host.shell_pair_first.size(), 2U * sizeof(std::int32_t));
      return direct_jk_sum(generated_and_base - required,
                           direct_jk_sum(shell_offsets, shell_pairs));
    }();
    if (!resident_source_only && !through_f && budget > plan->device_bytes) {
      const auto optional_budget = budget - plan->device_bytes;
      // The bounded derivative program covers the complete shell domain even
      // when the streaming value portfolio covers only a subset. Its retained
      // owner must not activate that unqualified bounded value portfolio.
      const bool derivative_shell_fallback =
          direct_shell_derivative_fallback_requested(derivative_order);
      plan->generated_exchange = prepare_generated_exchange(
          host, plan->batch, plan->stream, device_id, screening_tolerance, optional_budget,
          derivative_order != 0, derivative_shell_fallback);
      if (!plan->generated_exchange)
        plan->generated_coulomb = prepare_generated_coulomb(
            host, plan->batch, plan->stream, device_id, screening_tolerance, optional_budget);
      // Generated owners account for their own allocations; diagnostic totals
      // add them below. Reduce this local allowance without double charging.
      if (plan->generated_exchange)
        budget -= plan->generated_exchange->device_bytes;
      else if (plan->generated_coulomb)
        budget -= plan->generated_coulomb->device_bytes;
    }
    std::size_t span_host_preparation_bytes = 0;
    std::size_t canonical_host_preparation_bytes = 0;
    const auto prepare_canonical = [&] {
      const auto cartesian = canonical_cartesian_storage(systems.size(), host.nbf, host.direct_nbf,
                                                         host.shell_atoms.size());
      const auto [cart_elements, cart_matrix_bytes, rectangular_elements, rectangular_bytes,
                  cart_shell_bytes, projection_span_bytes, cart_extra, cart_optional] = cartesian;
      const bool needs_projection = host.nbf != host.direct_nbf;
      plan->canonical_cartesian =
          cart_elements <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
          cart_optional <= budget - plan->device_bytes;
      const auto source_dimension = plan->canonical_cartesian ? host.direct_nbf : host.nbf;
      const auto source_matrix_bytes = plan->canonical_cartesian ? cart_matrix_bytes : matrix_bytes;
      const auto& source_shells =
          plan->canonical_cartesian ? host.direct_ao_shells : host.ao_shells;
      const auto pairs_per_item = direct_jk_product(source_dimension, source_dimension + 1U) / 2U;
      const auto pairs_count = direct_jk_product(systems.size(), pairs_per_item);
      const auto pairs_bytes = direct_jk_product(pairs_count, 2U * sizeof(std::int32_t));
      const auto scratch_bytes = direct_jk_product(source_matrix_bytes, 6U);
      const auto optional_bytes = runtime::size_add(
          pairs_bytes,
          runtime::size_add(scratch_bytes, plan->canonical_cartesian ? cart_extra : 0U));
      if (optional_bytes <= budget - plan->device_bytes) {
        std::vector<std::int32_t> pairs;
        pairs.reserve(direct_jk_product(pairs_count, 2U));
        canonical_host_preparation_bytes = sizeof(pairs) + runtime::vector_bytes(pairs);
        plan->canonical_pair_offsets.resize(systems.size());
        for (std::size_t item = 0; item < systems.size(); ++item) {
          auto& offsets = plan->canonical_pair_offsets[item];
          for (unsigned order = 0; order < 7U; ++order) {
            offsets[order] = pairs.size() / 2U;
            for (std::size_t first = 0; first < source_dimension; ++first)
              for (std::size_t second = 0; second <= first; ++second) {
                const auto first_shell = source_shells[item * source_dimension + first];
                const auto second_shell = source_shells[item * source_dimension + second];
                if (host.shell_angular[first_shell] + host.shell_angular[second_shell] != order)
                  continue;
                pairs.push_back(static_cast<std::int32_t>(first));
                pairs.push_back(static_cast<std::int32_t>(second));
              }
          }
          offsets[7] = pairs.size() / 2U;
        }
        direct_jk_require(pairs.size() == pairs_count * 2U,
                          "canonical J/K source-AO pair inventory drift");
        std::vector<std::int32_t> projection_spans;
        DirectJkDownloadFence staging_fence{plan->stream};
        plan->canonical_batch = plan->batch;
        plan->canonical_bounds = plan->bounds;
        if (plan->canonical_cartesian) {
          auto& source = plan->canonical_batch;
          source.nbf = static_cast<std::int32_t>(source_dimension);
          source.shell_direct_ao_offsets = static_cast<const std::int64_t*>(
              upload(host.shell_direct_ao_offsets.data(), cart_shell_bytes));
          source.direct_ao_shells = static_cast<const std::int32_t*>(upload(
              host.direct_ao_shells.data(), host.direct_ao_shells.size() * sizeof(std::int32_t)));
          source.direct_ao_angular = static_cast<const std::uint8_t*>(upload(
              host.direct_ao_angular.data(), host.direct_ao_angular.size() * sizeof(std::uint8_t)));
          source.direct_ao_coefficients = static_cast<const double*>(
              upload(host.direct_ao_coefficients.data(),
                     host.direct_ao_coefficients.size() * sizeof(double)));
          source.ao_shells = source.direct_ao_shells;
          if (needs_projection) {
            direct_jk_require(host.ao_to_direct_transform.size() == rectangular_elements,
                              "Cartesian source requires a complete HF projection transform");
            plan->canonical_transform = static_cast<const double*>(
                upload(host.ao_to_direct_transform.data(), rectangular_bytes));
            projection_spans.reserve(projection_span_bytes / sizeof(std::int32_t));
            span_host_preparation_bytes +=
                sizeof(projection_spans) + runtime::vector_bytes(projection_spans);
            for (bool public_rows : {true, false}) {
              const auto dimension = public_rows ? host.nbf : host.direct_nbf;
              const auto target_dimension = public_rows ? host.direct_nbf : host.nbf;
              const auto& ao_shells = public_rows ? host.ao_shells : host.direct_ao_shells;
              const auto& shell_offsets =
                  public_rows ? host.shell_direct_ao_offsets : host.shell_ao_offsets;
              for (std::size_t item = 0; item < systems.size(); ++item)
                for (std::size_t ao = 0; ao < dimension; ++ao) {
                  const auto shell = ao_shells[item * dimension + ao];
                  const auto begin = shell_offsets[shell] - item * target_dimension;
                  const auto end = shell_offsets[shell + 1U] - item * target_dimension;
                  direct_jk_require(begin < end && end <= target_dimension,
                                    "invalid shell-local canonical projection span");
                  projection_spans.push_back(static_cast<std::int32_t>(begin));
                  projection_spans.push_back(static_cast<std::int32_t>(end));
                }
            }
            plan->canonical_projection_spans = static_cast<const std::int32_t*>(
                upload(projection_spans.data(), projection_span_bytes));
            plan->canonical_active = reinterpret_cast<std::uint8_t*>(scratch(systems.size()));
            plan->canonical_public_density = scratch(direct_jk_product(matrix_bytes, 2U));
            plan->canonical_public_output = scratch(direct_jk_product(matrix_bytes, 2U));
            plan->canonical_projection = scratch(direct_jk_product(rectangular_bytes, 2U));
            plan->canonical_zero = scratch(matrix_bytes);
            direct_jk_check(
                cudaMemsetAsync(plan->canonical_active, 1, systems.size(), plan->stream));
            direct_jk_check(cudaMemsetAsync(plan->canonical_zero, 0, matrix_bytes, plan->stream));
          }
          plan->canonical_bounds = scratch(source_matrix_bytes);
          launch_independent_jk_bounds_kernel(
              static_cast<unsigned>((cart_elements + kIndependentJkThreads - 1U) /
                                    kIndependentJkThreads),
              kIndependentJkThreads, 0, plan->stream, source, plan->canonical_bounds,
              plan->numerical_failure, true);
          direct_jk_check(cudaGetLastError());
          direct_jk_check(cudaMemcpyAsync(&numerical_failure, plan->numerical_failure, sizeof(int),
                                          cudaMemcpyDeviceToHost, plan->stream));
        }
        plan->canonical_pairs = static_cast<const std::int32_t*>(upload(pairs.data(), pairs_bytes));
        plan->canonical_density = scratch(direct_jk_product(source_matrix_bytes, 2U));
        plan->canonical_coulomb = scratch(direct_jk_product(source_matrix_bytes, 2U));
        plan->canonical_exchange = scratch(direct_jk_product(source_matrix_bytes, 2U));
        staging_fence.complete();
        if (numerical_failure)
          throw DirectJkFailure{GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                                "nonfinite canonical Cartesian Schwarz bound"};

        // Sort/scan capacity is optional independently of canonical contraction.
        // Oversized CUB inventories and constrained budgets keep the dense path.
        if (pairs_count <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
            systems.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max() / 7)) {
          direct_jk_optional_storage(
              *plan, !through_f, detail,
              [&] {
                std::vector<int> segment_offsets;
                segment_offsets.reserve(systems.size() * 7U + 1U);
                std::size_t largest_bucket = 0;
                for (const auto& offsets : plan->canonical_pair_offsets)
                  for (unsigned order = 0; order < 7U; ++order) {
                    segment_offsets.push_back(static_cast<int>(offsets[order]));
                    largest_bucket = std::max(largest_bucket, offsets[order + 1U] - offsets[order]);
                  }
                segment_offsets.push_back(static_cast<int>(pairs_count));
                span_host_preparation_bytes +=
                    sizeof(segment_offsets) + runtime::vector_bytes(segment_offsets);
                std::size_t workspace_bytes = 0;
                direct_jk_check(canonical_pair_workspace(
                    static_cast<int>(pairs_count), static_cast<int>(systems.size() * 7U),
                    static_cast<int>(largest_bucket), workspace_bytes));
                const auto row_bytes = direct_jk_product(pairs_count, 7U * sizeof(std::uint64_t));
                const auto key_bytes = direct_jk_product(pairs_count, sizeof(double));
                const auto order_bytes = direct_jk_product(pairs_count, sizeof(std::int32_t));
                const auto offset_bytes = direct_jk_product(segment_offsets.size(), sizeof(int));
                const auto span_bytes =
                    direct_jk_pair_layout_bytes(pairs_count, systems.size() * 7U, workspace_bytes);
                const auto remaining = budget - plan->device_bytes;
                // CUB staging is not a substitute for the stationary force
                // lease. Keep the dense canonical contraction if they cannot
                // coexist within the provider's numeric cap.
                if (through_f_derivative_headroom <= remaining &&
                    span_bytes <= remaining - through_f_derivative_headroom) {
                  DirectJkDownloadFence sort_fence{plan->stream};
                  const auto* offsets =
                      static_cast<const int*>(upload(segment_offsets.data(), offset_bytes));
                  auto* input_keys = scratch(key_bytes);
                  auto* sorted_keys = scratch(key_bytes);
                  auto* input_order = reinterpret_cast<std::int32_t*>(scratch(order_bytes));
                  auto* sorted_order = reinterpret_cast<std::int32_t*>(scratch(order_bytes));
                  auto* prefix = reinterpret_cast<std::uint64_t*>(scratch(row_bytes));
                  auto* workspace = scratch(workspace_bytes);
                  direct_jk_check(prepare_canonical_pair_order(
                      plan->stream, plan->canonical_batch, plan->canonical_pairs,
                      plan->canonical_bounds, static_cast<int>(pairs_count),
                      static_cast<int>(systems.size() * 7U), offsets, input_keys, input_order,
                      sorted_keys, sorted_order, workspace, workspace_bytes));
                  for (const auto& item_offsets : plan->canonical_pair_offsets)
                    for (unsigned first = 0; first < 7U; ++first)
                      for (unsigned second = 0; second <= first; ++second)
                        direct_jk_check(prepare_canonical_pair_rows(
                            plan->stream, sorted_keys, item_offsets[first],
                            item_offsets[first + 1U] - item_offsets[first], item_offsets[second],
                            item_offsets[second + 1U] - item_offsets[second], first == second,
                            screening_tolerance,
                            prefix + second * pairs_count + item_offsets[first], workspace,
                            workspace_bytes));
                  sort_fence.complete();
                  plan->canonical_pair_order = sorted_order;
                  plan->canonical_row_prefix = prefix;
                  if (resident_source_only) {
                    // Immutable rows/order are the only replay borrowers.
                    // Sort keys, offsets and workspace are dead after the fence.
                    const auto release_staging = [&](void* pointer, std::size_t bytes) {
                      const auto allocation =
                          std::find(plan->allocations.begin(), plan->allocations.end(), pointer);
                      direct_jk_require(allocation != plan->allocations.end(),
                                        "resident sort staging ownership mismatch");
                      direct_jk_check(runtime::resource_cuda_free(pointer));
                      plan->allocations.erase(allocation);
                      plan->device_bytes -= bytes;
                    };
                    release_staging(const_cast<int*>(offsets), offset_bytes);
                    release_staging(input_keys, key_bytes);
                    release_staging(sorted_keys, key_bytes);
                    release_staging(input_order, order_bytes);
                    release_staging(workspace, workspace_bytes);
                  }
                }
              },
              [&] {
                plan->canonical_pair_order = nullptr;
                plan->canonical_row_prefix = nullptr;
              });
        }
      }
    };
    direct_jk_optional_storage(
        *plan, !through_f, detail, prepare_canonical,
        [&] {
          plan->canonical_pairs = nullptr;
          plan->canonical_cartesian = false;
          plan->canonical_batch = {};
          plan->canonical_bounds = nullptr;
          plan->canonical_transform = nullptr;
          plan->canonical_projection_spans = nullptr;
          plan->canonical_active = nullptr;
          plan->canonical_public_density = nullptr;
          plan->canonical_public_output = nullptr;
          plan->canonical_projection = nullptr;
          plan->canonical_zero = nullptr;
          plan->canonical_pair_offsets.clear();
          plan->canonical_pair_order = nullptr;
          plan->canonical_row_prefix = nullptr;
          plan->canonical_density = nullptr;
          plan->canonical_coulomb = nullptr;
          plan->canonical_exchange = nullptr;
        },
        &numerical_failure);
    if (plan->canonical_pairs && derivative_order) {
      const auto retained_batch = plan->batch;
      direct_jk_optional_storage(
          *plan, !through_f, detail,
          [&] {
            // HF's shell-warp one-electron consumer needs only three topology arrays.
            // Borrow the already packed public AO data and the retained force scratch,
            // not a second generated exchange owner or per-call metadata upload.
            const auto offsets_bytes =
                direct_jk_product(host.shell_ao_offsets.size(), sizeof(std::int64_t));
            const auto pair_bytes =
                direct_jk_product(host.shell_pair_first.size(), sizeof(std::int32_t));
            const auto one_electron_bytes =
                runtime::size_add(offsets_bytes, direct_jk_product(pair_bytes, 2U));
            if (one_electron_bytes <= budget - plan->device_bytes) {
              DirectJkDownloadFence metadata_fence{plan->stream};
              plan->batch.shell_ao_offsets = static_cast<const std::int64_t*>(
                  upload(host.shell_ao_offsets.data(), offsets_bytes));
              plan->batch.shell_pair_first = static_cast<const std::int32_t*>(
                  upload(host.shell_pair_first.data(), pair_bytes));
              plan->batch.shell_pair_second = static_cast<const std::int32_t*>(
                  upload(host.shell_pair_second.data(), pair_bytes));
              plan->batch.total_shell_pairs =
                  static_cast<std::int64_t>(host.shell_pair_first.size());
              metadata_fence.complete();
            }
          },
          [&] { plan->batch = retained_batch; });
    }
    if (!resident_source_only && through_f && budget > plan->device_bytes) {
      const auto optional_budget = budget - plan->device_bytes;
      // Generated/native streaming owns its qualified classes; through-f plans
      // retain HF's bounded shell dispatcher for the remaining higher-l value
      // classes and, when requested, for stationary derivatives.
      const bool bounded_through_f = through_f;
      plan->generated_exchange = prepare_generated_exchange(
          host, plan->batch, plan->stream, device_id, screening_tolerance, optional_budget,
          derivative_order != 0, bounded_through_f);
      if (!plan->generated_exchange)
        plan->generated_coulomb = prepare_generated_coulomb(
            host, plan->batch, plan->stream, device_id, screening_tolerance, optional_budget);
    }
    if (!resident_source_only && plan->canonical_cartesian && plan->canonical_pairs &&
        !direct_jk_generated_full_range_value_available(*plan) &&
        direct_shared_rsh_values_requested() && budget > plan->device_bytes) {
      // Through-f owners were admitted after canonical storage. Earlier SPD
      // owners already reduced budget. Preserve both before admitting another
      // optional matrix, including the no-room/allocation-failure fallback.
      const auto owner_bytes =
          through_f ? (plan->generated_exchange  ? plan->generated_exchange->device_bytes
                       : plan->generated_coulomb ? plan->generated_coulomb->device_bytes
                                                 : 0U)
                    : 0U;
      const auto available = budget - plan->device_bytes;
      const auto dimension = static_cast<std::size_t>(plan->canonical_batch.nbf);
      const auto range_bytes = direct_jk_product(
          direct_jk_product(systems.size(), direct_jk_product(dimension, dimension)),
          2U * sizeof(double));
      if (owner_bytes <= available && range_bytes <= available - owner_bytes)
        direct_jk_optional_storage(
            *plan, true, detail, [&] { plan->canonical_range_exchange = scratch(range_bytes); },
            [&] { plan->canonical_range_exchange = nullptr; });
    }
    // All mandatory retained owners have been prepared above. Optional MD and
    // component reuse share one explicit ceiling and cannot convert promise
    // credit reserved for later fleet items, forces or geometry replacement.
    const auto optional_begin = plan->device_bytes;
    std::optional<runtime::DeviceUnpromisedCapacityScope> optional_scope;
    if (optional_coulomb) optional_scope.emplace();
    const auto optional_available = [&] {
      auto available = budget > plan->device_bytes ? budget - plan->device_bytes : 0;
      if (optional_coulomb) {
        const auto spent = plan->device_bytes - optional_begin;
        const auto ceiling = cuda_execution::kMdJDefaultReservation;
        available = std::min({available, spent < ceiling ? ceiling - spent : 0,
                              runtime::device_resource_available(device_id)});
      }
      return available;
    };
    const auto prepare_materialized_values = [&] {
      auto* materialized_owner = plan->generated_exchange ? plan->generated_exchange->shared.get()
                                                          : plan->generated_coulomb.get();
      const auto* component_source = std::getenv("GENERATIVEQC_DIRECT_RESIDENT_COMPONENT_SOURCE");
      const bool source_geometry = resident_source_only && shared_source_geometry &&
                                   !(component_source && std::string_view(component_source) == "1");
      const bool has_materialized_order = std::any_of(
          plan->canonical_pair_offsets.begin(), plan->canonical_pair_offsets.end(),
          [](const auto& offsets) {
            for (unsigned order = 3; order <= 9; ++order)
              for (unsigned second = order > 6 ? order - 6 : 0; second <= order / 2; ++second) {
                const unsigned first = order - second;
                if (offsets[first + 1] > offsets[first] && offsets[second + 1] > offsets[second])
                  return true;
              }
            return false;
          });
      if (plan->canonical_cartesian && plan->canonical_pair_order &&
          (source_geometry ||
           (materialized_owner && materialized_owner->batch.shell_primitive_pairs)) &&
          has_materialized_order &&
          host.shell_pair_first.size() <=
              static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        // Automatically reuse an already charged immutable cache. This indexed
        // canonical consumer is independent of the legacy dense HF opt-in.
        // Never prepare a second geometry owner merely to admit this route.
        const auto retained_bytes = plan->device_bytes;
        direct_jk_optional_storage(
            *plan, true, detail,
            [&] {
              std::vector<std::int32_t> order;
              std::vector<int> segments;
              plan->materialized_pair_offsets.resize(systems.size());
              std::size_t largest = 0;
              for (std::size_t item = 0; item < systems.size(); ++item) {
                auto& offsets = plan->materialized_pair_offsets[item];
                for (unsigned angular = 0; angular < 7; ++angular) {
                  offsets[angular] = order.size();
                  segments.push_back(static_cast<int>(order.size()));
                  for (auto pair = host.system_shell_pair_offsets[item];
                       pair < host.system_shell_pair_offsets[item + 1]; ++pair)
                    if (host.shell_angular[host.shell_pair_first[pair]] +
                            host.shell_angular[host.shell_pair_second[pair]] ==
                        angular)
                      order.push_back(static_cast<std::int32_t>(pair));
                  largest = std::max(largest, order.size() - offsets[angular]);
                }
                offsets[7] = order.size();
              }
              segments.push_back(static_cast<int>(order.size()));
              span_host_preparation_bytes += sizeof(order) + runtime::vector_bytes(order) +
                                             sizeof(segments) + runtime::vector_bytes(segments);
              std::size_t workspace_bytes = 0;
              direct_jk_check(canonical_pair_workspace(static_cast<int>(order.size()),
                                                       static_cast<int>(systems.size() * 7),
                                                       static_cast<int>(largest), workspace_bytes));
              const auto key_bytes = direct_jk_product(order.size(), sizeof(double));
              const auto order_bytes = direct_jk_product(order.size(), sizeof(std::int32_t));
              const auto row_bytes = direct_jk_product(order.size(), 7 * sizeof(std::uint64_t));
              const auto offset_bytes = direct_jk_product(segments.size(), sizeof(int));
              const auto dimension = static_cast<std::size_t>(plan->canonical_batch.nbf);
              const auto matrix = direct_jk_product(dimension, dimension);
              const auto bound_bytes =
                  direct_jk_product(direct_jk_product(matrix, systems.size()), sizeof(double));
              const auto bytes = runtime::size_add(
                  runtime::size_add(runtime::size_add(row_bytes, workspace_bytes), bound_bytes),
                  runtime::size_add(offset_bytes, direct_jk_product(key_bytes + order_bytes, 2)));
              const auto primitive_bytes =
                  source_geometry
                      ? direct_jk_product(
                            static_cast<std::size_t>(host.shell_pair_primitive_offsets.back()),
                            sizeof(PrimitivePairData))
                      : 0;
              const auto pair_metadata_bytes =
                  source_geometry ? runtime::size_add(
                                        direct_jk_product(host.shell_pair_first.size(),
                                                          3 * sizeof(std::int32_t)),
                                        direct_jk_product(host.shell_pair_primitive_offsets.size(),
                                                          sizeof(std::int64_t)))
                                  : 0;
              const auto source_bytes = runtime::size_add(primitive_bytes, pair_metadata_bytes);
              const auto owner_bytes =
                  through_f && materialized_owner
                      ? (plan->generated_exchange ? plan->generated_exchange->device_bytes
                                                  : materialized_owner->device_bytes)
                      : 0;
              const auto available = optional_available();
              const auto required = runtime::size_add(bytes, source_bytes);
              if (owner_bytes > available || required > available - owner_bytes) return;
              DirectJkDownloadFence fence{plan->stream};
              auto materialized_batch =
                  materialized_owner ? materialized_owner->batch : plan->canonical_batch;
              if (source_geometry) {
                materialized_batch.total_shell_pairs = host.shell_pair_first.size();
                const auto pair_bytes = host.shell_pair_first.size() * sizeof(std::int32_t);
                materialized_batch.shell_pair_first = static_cast<const std::int32_t*>(
                    upload(host.shell_pair_first.data(), pair_bytes));
                materialized_batch.shell_pair_second = static_cast<const std::int32_t*>(
                    upload(host.shell_pair_second.data(), pair_bytes));
                materialized_batch.shell_pair_systems = static_cast<const std::int32_t*>(
                    upload(host.shell_pair_systems.data(), pair_bytes));
                materialized_batch.shell_pair_primitive_offsets = static_cast<const std::int64_t*>(
                    upload(host.shell_pair_primitive_offsets.data(),
                           host.shell_pair_primitive_offsets.size() * sizeof(std::int64_t)));
                auto* primitives = reinterpret_cast<PrimitivePairData*>(scratch(primitive_bytes));
                materialized_batch.shell_primitive_pairs = primitives;
                launch_build_shell_primitive_pair_cache_kernel(
                    static_cast<unsigned>(host.shell_pair_first.size()),
                    detail::kDirectQuartetThreads, 0, plan->stream, materialized_batch, primitives);
                direct_jk_check(cudaGetLastError());
              }
              const auto* input_order =
                  static_cast<const std::int32_t*>(upload(order.data(), order_bytes));
              const auto* device_segments =
                  static_cast<const int*>(upload(segments.data(), offset_bytes));
              auto* sorted_order = reinterpret_cast<std::int32_t*>(scratch(order_bytes));
              auto* input_keys = scratch(key_bytes);
              auto* sorted_keys = scratch(key_bytes);
              auto* prefix = reinterpret_cast<std::uint64_t*>(scratch(row_bytes));
              auto* workspace = scratch(workspace_bytes);
              auto* materialized_bounds = scratch(bound_bytes);
              // Canonical bounds are row-major; the shared HF consumer's gate
              // is column-major. A bit-preserving geometry-time transpose keeps
              // threshold-boundary decisions exact even when separately computed
              // (ij|ij) and (ji|ji) bounds are not bitwise symmetric.
              for (std::size_t item = 0; item < systems.size(); ++item)
                cuda_df::launch_transpose_density_kernel(
                    static_cast<unsigned>((matrix + 127) / 128), 128, 0, plan->stream, dimension,
                    plan->canonical_bounds + item * matrix, materialized_bounds + item * matrix);
              direct_jk_check(cudaGetLastError());
              direct_jk_check(prepare_materialized_pair_order(
                  plan->stream, materialized_batch, plan->canonical_bounds,
                  static_cast<int>(order.size()), static_cast<int>(systems.size() * 7),
                  device_segments, input_keys, input_order, sorted_keys, sorted_order, workspace,
                  workspace_bytes));
              // Every s/p/d/f angular bucket needs its own bounded prefix plane.
              // Compensated fixed-mask and mixed reuse cover orders 0--12.
              // Equal buckets retain only their sorted triangles.
              for (const auto& offsets : plan->materialized_pair_offsets)
                for (unsigned angular_order = 0; angular_order <= 12; ++angular_order)
                  for (unsigned second = angular_order > 6 ? angular_order - 6 : 0;
                       second <= angular_order / 2; ++second) {
                    const unsigned first = angular_order - second;
                    direct_jk_check(prepare_canonical_pair_rows(
                        plan->stream, sorted_keys, offsets[first],
                        offsets[first + 1] - offsets[first], offsets[second],
                        offsets[second + 1] - offsets[second], first == second, screening_tolerance,
                        prefix + second * order.size() + offsets[first], workspace,
                        workspace_bytes));
                  }
              fence.complete();
              plan->materialized_batch = materialized_batch;
              plan->materialized_pair_order = sorted_order;
              plan->materialized_row_prefix = prefix;
              plan->materialized_bounds = materialized_bounds;
              plan->materialized_device_bytes = plan->device_bytes - retained_bytes;
            },
            [&] {
              plan->materialized_batch = {};
              plan->materialized_pair_order = nullptr;
              plan->materialized_row_prefix = nullptr;
              plan->materialized_bounds = nullptr;
              plan->materialized_device_bytes = 0;
              plan->materialized_pair_offsets.clear();
            });
      }
    };
    MdJHost md_host;
    bool md_ready = false;
    try {
      // Complete D4 admission withholds its mandatory promise while allocating
      // this source. Other public owners retain their established generated J.
      md_ready = !resident_source_only &&
                 (!runtime::active_device_resource_ledger || optional_coulomb) &&
                 derivative_order <= 1 && optional_available() &&
                 md_host.prepare(host, optional_available());
    } catch (const std::bad_alloc&) {
    }
    if (md_ready) {
      direct_jk_optional_storage(
          *plan, true, detail,
          [&] {
            auto upload_vector = [&](const auto& values) {
              using Value = typename std::decay_t<decltype(values)>::value_type;
              return static_cast<Value*>(upload(values.data(), values.size() * sizeof(Value)));
            };
            auto& md = plan->md_j;
            md.pairs = upload_vector(md_host.pairs);
            md.primitives = upload_vector(md_host.primitives);
            md.ordered_primitives = upload_vector(md_host.ordered);
            md.transform_slots = upload_vector(md_host.transform_slots);
            md.shell_offsets = upload_vector(host.system_shell_offsets);
            md.pair_offsets = upload_vector(host.system_shell_pair_offsets);
            std::vector<std::int64_t> primitive_offsets;
            for (const auto pair_offset : host.system_shell_pair_offsets)
              primitive_offsets.push_back(host.shell_pair_primitive_offsets[pair_offset]);
            md.primitive_offsets = upload_vector(primitive_offsets);
            md.minimum_bounds = scratch(md_host.pairs.size() * sizeof(double));
            md.maximum_bounds = scratch(md_host.pairs.size() * sizeof(double));
            md.density_bounds = scratch(md_host.pairs.size() * sizeof(double));
            md.maximum_bound = scratch(sizeof(double));
            md.active_pairs = reinterpret_cast<std::uint32_t*>(
                scratch(md_host.pairs.size() * sizeof(std::uint32_t)));
            md.active_count = reinterpret_cast<std::uint32_t*>(scratch(sizeof(std::uint32_t)));
            md.source_cursor =
                reinterpret_cast<unsigned long long*>(scratch(sizeof(unsigned long long)));
            if (md_host.work_counts)
              md.work_counts = reinterpret_cast<MdJWorkCounts*>(scratch(sizeof(MdJWorkCounts)));
            md.reciprocal = md_host.reciprocal;
            md.reference_engine = md_host.reference_engine;
            if (md_host.primitive_engine) {
              md.primitive_bounds = scratch(md_host.primitives.size() * sizeof(double));
              md.primitive_screen = reinterpret_cast<MdJPrimitiveScreenState*>(
                  scratch(sizeof(MdJPrimitiveScreenState)));
              md.maximum_pair_primitives = md_host.maximum_pair_primitives;
            }
            if (md.reference_engine) {
              md.hierarchy_layout = md_host.hierarchy_layout;
              md.hierarchy = reinterpret_cast<MdJScreenBound*>(scratch(md.hierarchy_layout.bytes));
              std::copy(md_host.pair_loc_offsets.begin(), md_host.pair_loc_offsets.end(),
                        md.pair_loc_offsets);
            }
            md.transforms = scratch(md_host.transforms * sizeof(double));
            md.density = scratch(md_host.hermites * sizeof(double));
            md.potential = scratch(md_host.hermites * sizeof(double));
            md.pair_count = md_host.pairs.size();
            md.primitive_count = md_host.primitives.size();
            std::copy(md_host.class_offsets.begin(), md_host.class_offsets.end(), md.class_offsets);
            direct_jk_check(prepare_md_j(plan->stream, plan->batch, md, plan->bounds,
                                         plan->screening_tolerance));
            if (md.reference_engine) {
              // Sort decontracted pair descriptors by descending public-pair q
              // inside each angular bucket. This preparation-only metadata read
              // performs no integral work; replay remains entirely on device.
              std::vector<double> q(md.primitive_bounds ? md.primitive_count : md.pair_count);
              std::vector<double> minimum(md.primitive_bounds ? 0 : md.pair_count);
              DirectJkDownloadFence fence{plan->stream};
              direct_jk_check(cudaMemcpyAsync(
                  q.data(), md.primitive_bounds ? md.primitive_bounds : md.maximum_bounds,
                  q.size() * sizeof(double), cudaMemcpyDeviceToHost, plan->stream));
              if (!minimum.empty())
                direct_jk_check(cudaMemcpyAsync(minimum.data(), md.minimum_bounds,
                                                minimum.size() * sizeof(double),
                                                cudaMemcpyDeviceToHost, plan->stream));
              fence.complete();
              const auto maximum = *std::max_element(q.begin(), q.end());
              md.primitive_maximum_bound = maximum;
              const auto active = [&](std::uint32_t index) {
                return md.primitive_bounds || !(minimum[md_host.primitives[index].pair] * maximum <
                                                plan->screening_tolerance);
              };
              for (unsigned angular = 0; angular < 5; ++angular) {
                auto first = md_host.ordered.begin() + md.class_offsets[angular];
                auto last = md_host.ordered.begin() + md.class_offsets[angular + 1];
                std::sort(first, last, [&](std::uint32_t a, std::uint32_t b) {
                  if (active(a) != active(b)) return active(a);
                  const auto aq = q[md.primitive_bounds ? a : md_host.primitives[a].pair];
                  const auto bq = q[md.primitive_bounds ? b : md_host.primitives[b].pair];
                  return aq > bq || (aq == bq && a < b);
                });
                // Keep the incumbent's geometry-only active census. Storage
                // remains fully packed, but known-ineligible primitives do not
                // restore a quadratic source search in sparse systems.
                md.hierarchy_layout.buckets[angular].count =
                    static_cast<std::size_t>(std::count_if(first, last, active));
              }
              DirectJkDownloadFence upload_fence{plan->stream};
              direct_jk_check(cudaMemcpyAsync(md.ordered_primitives, md_host.ordered.data(),
                                              md_host.ordered.size() * sizeof(std::uint32_t),
                                              cudaMemcpyHostToDevice, plan->stream));
              direct_jk_check(prepare_md_j_engine_layout(plan->stream, md));
              upload_fence.complete();
            }
            plan->diagnostic.schedule =
                md.primitive_bounds   ? "md-j-primitive-cumulative-error-with-retained-k"
                : md.reference_engine ? "md-j-reference-public-ao-with-source-ordered-jk"
                                      : "md-j-hermite-public-ao-with-source-ordered-jk";
          },
          [&] { plan->md_j = {}; });
    }
    // Keep incumbent MD-J storage ahead of optional canonical component reuse.
    // Tight SPD budgets must not trade their established J source for this K route.
    prepare_materialized_values();
    optional_scope.reset();
    auto& info = plan->diagnostic;
    info.batch_size = systems.size();
    info.nbf = host.nbf;
    info.coordinates_per_item = coordinates;
    info.device_bytes = plan->device_bytes;
    info.host_bytes = sizeof(*plan) + plan->allocations.capacity() * sizeof(void*) +
                      runtime::vector_capacities(plan->canonical_pair_offsets) +
                      runtime::vector_capacities(plan->materialized_pair_offsets);
    // HostBatch may reserve direct-HF queue metadata while reusing the common packer.
    // Include those temporary capacities even though this provider uploads only AO data.
    info.direct_nbf = host.direct_nbf;
    info.host_preparation_bytes =
        info.host_bytes + sizeof(host) + sizeof(bounds_order) +
        runtime::vector_bytes(bounds_order) + span_host_preparation_bytes +
        canonical_host_preparation_bytes +
        runtime::vector_capacities(
            host.atom_offsets, host.atom_systems, host.atomic_numbers, host.positions,
            host.system_shell_offsets, host.shell_atoms, host.shell_angular, host.shell_ao_offsets,
            host.shell_direct_ao_offsets, host.shell_primitive_offsets,
            host.system_shell_pair_offsets, host.system_shell_quartet_offsets,
            host.system_shell_pair_block_offsets, host.system_shell_pair_block_quartet_offsets,
            host.shell_pair_systems, host.shell_pair_first, host.shell_pair_second,
            host.shell_pair_primitive_offsets, host.psss_resident_tasks,
            host.psss_resident_ket_pairs, host.ao_shells, host.ao_term_counts, host.ao_term_angular,
            host.ao_term_coefficients, host.direct_ao_shells, host.direct_ao_angular,
            host.direct_ao_coefficients, host.ao_to_direct_transform, host.primitive_exponents,
            host.primitive_coefficients, host.occupied, host.warm_mask, host.warm_density);
    if (plan->generated_exchange) {
      info.device_bytes += plan->generated_exchange->device_bytes;
      info.host_bytes += sizeof(GeneratedExchangePlan) +
                         runtime::vector_bytes(plan->generated_exchange->allocations) +
                         sizeof(GeneratedCoulombPlan) +
                         runtime::vector_bytes(plan->generated_exchange->shared->allocations);
      info.host_preparation_bytes += plan->generated_exchange->host_preparation_bytes;
      info.schedule =
          plan->generated_exchange->shared->value_capability
              ? (plan->canonical_pairs ? "generated-shell-coulomb+exchange/canonical-range-fallback"
                                       : "generated-shell-coulomb+exchange/generic-jk-fallback")
              : (direct_jk_bounded_value_enabled(*plan)
                     ? "generated-shell+bounded-through-f-jk/canonical-range-fallback"
                     : "retained-shell-owner/generic-jk-fallback");
    } else if (plan->generated_coulomb) {
      info.device_bytes += plan->generated_coulomb->device_bytes;
      info.host_bytes += sizeof(GeneratedCoulombPlan) +
                         runtime::vector_bytes(plan->generated_coulomb->allocations);
      info.host_preparation_bytes += plan->generated_coulomb->host_preparation_bytes;
      info.schedule = "generated-shell-coulomb/generic-jk-fallback";
    }
    if (plan->canonical_pairs && !direct_jk_generated_full_range_value_available(*plan))
      info.schedule = plan->canonical_cartesian
                          ? (plan->canonical_row_prefix
                                 ? "canonical-cartesian-jk/screened-rows/automatic"
                                 : "canonical-cartesian-jk/dense-angular-bucketed/automatic")
                          : (plan->canonical_row_prefix
                                 ? "canonical-public-ao-jk/screened-rows/automatic"
                                 : "canonical-public-ao-jk/dense-angular-bucketed/automatic");
    if (plan->md_j.minimum_bounds) {
      info.schedule = plan->md_j.primitive_bounds   ? "md-j-primitive/retained-k"
                      : plan->md_j.reference_engine ? "md-j-reference/retained-k"
                                                    : "md-j-hermite/retained-k";
      info.host_preparation_bytes +=
          sizeof(md_host) + md_host.preparation_bytes +
          runtime::vector_capacities(md_host.pairs, md_host.primitives, md_host.ordered,
                                     md_host.transform_slots);
    }
    info.derivative_order = derivative_order;
    info.screening_tolerance = screening_tolerance;
    diagnostic = info;
    *output = plan.release();
  });
}

generativeqc_status create_cuda_direct_jk_plan(
    int device_id, const std::vector<core::System>& systems, unsigned derivative_order,
    double screening_tolerance, std::size_t budget, CudaDirectJkPlan** output,
    CudaDirectJkDiagnostic& diagnostic, std::string& detail) {
  return create_cuda_direct_jk_plan_impl(device_id, systems, derivative_order, screening_tolerance,
                                         budget, output, diagnostic, detail, nullptr);
}

generativeqc_status create_cuda_direct_jk_plan_on_stream(
    int device_id, const std::vector<core::System>& systems, unsigned derivative_order,
    double screening_tolerance, std::size_t budget, cudaStream_t stream, CudaDirectJkPlan** output,
    CudaDirectJkDiagnostic& diagnostic, std::string& detail) {
  if (!stream) {
    if (output) *output = nullptr;
    diagnostic = {};
    detail = "borrowed Direct J/K stream must be non-null";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  return create_cuda_direct_jk_plan_impl(device_id, systems, derivative_order, screening_tolerance,
                                         budget, output, diagnostic, detail, stream);
}

generativeqc_status create_cuda_direct_jk_resident_plan_on_stream(
    int device_id, const std::vector<core::System>& systems, double screening_tolerance,
    std::size_t budget, cudaStream_t stream, CudaDirectJkPlan** output,
    CudaDirectJkDiagnostic& diagnostic, std::string& detail, bool shared_source_geometry) {
  if (!stream) {
    if (output) *output = nullptr;
    diagnostic = {};
    detail = "borrowed resident Direct J/K stream must be non-null";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  // A phase source consumes canonical values, not ordinary generated/MD/range
  // operators. Their optional storage must not displace its admitted topology.
  return create_cuda_direct_jk_plan_impl(device_id, systems, 0, screening_tolerance, budget, output,
                                         diagnostic, detail, stream, true, shared_source_geometry);
}

void destroy_cuda_direct_jk_plan(CudaDirectJkPlan* plan) noexcept { delete plan; }

cudaStream_t cuda_direct_jk_stream(const CudaDirectJkPlan* plan) {
  direct_jk_require(plan != nullptr, "null direct J/K plan");
  return plan->stream;
}
int cuda_direct_jk_device(const CudaDirectJkPlan* plan) noexcept {
  return plan ? plan->device_id : -1;
}

/** Each ket bucket owns one O(P) page; each bra bucket's scan starts at zero. */
static CanonicalPairRows direct_jk_pair_rows(const CudaDirectJkPlan* plan, unsigned second,
                                             std::size_t first_begin) {
  if (!plan->canonical_row_prefix) return {};
  const auto pairs = plan->canonical_pair_offsets.back()[7];
  return {plan->canonical_pair_order, plan->canonical_row_prefix + second * pairs + first_begin};
}

/** Compact source offsets and replay work share the same immutable layout. */
static std::size_t direct_jk_resident_bucket_count(const CudaDirectJkPlan* plan, std::size_t item,
                                                   unsigned first, unsigned second) {
  if (!plan->resident_bucket_counts.empty())
    return plan->resident_bucket_counts[item][first * (first + 1U) / 2U + second];
  const auto& offsets = plan->canonical_pair_offsets[item];
  return canonical_bucket_values(offsets[first + 1U] - offsets[first],
                                 offsets[second + 1U] - offsets[second], first == second);
}

/** Stage public spin blocks and reuse HF's D_cart = C^T D_public C projection.
 * An item-local force request must not read uninitialized densities elsewhere
 * in a batch. The active mask is restored for each request on the owning stream.
 */
static void direct_jk_canonical_density(CudaDirectJkPlan* plan, bool unrestricted,
                                        const double* density, const double* beta,
                                        std::size_t begin, std::size_t count) {
  const auto dimension = plan->diagnostic.nbf;
  const auto matrix = direct_jk_product(dimension, dimension);
  const auto bytes = direct_jk_product(matrix, sizeof(double));
  const auto spin_count = unrestricted ? 2U : 1U;
  auto* staged =
      plan->canonical_transform ? plan->canonical_public_density : plan->canonical_density;
  for (std::size_t item = begin; item < begin + count; ++item) {
    direct_jk_check(cudaMemcpyAsync(staged + item * spin_count * matrix, density + item * matrix,
                                    bytes, cudaMemcpyDeviceToDevice, plan->stream));
    if (unrestricted)
      direct_jk_check(cudaMemcpyAsync(staged + (item * spin_count + 1U) * matrix,
                                      beta + item * matrix, bytes, cudaMemcpyDeviceToDevice,
                                      plan->stream));
  }
  if (!plan->canonical_transform) return;
  const auto batch_size = plan->batch.batch_size;
  const auto source_dimension = plan->canonical_batch.nbf;
  const auto states = direct_jk_product(plan->diagnostic.batch_size, spin_count);
  const auto rectangular =
      direct_jk_product(states, direct_jk_product(dimension, source_dimension));
  const auto source_elements =
      direct_jk_product(states, direct_jk_product(source_dimension, source_dimension));
  const auto blocks = [](std::size_t elements) {
    return dim3(
        static_cast<unsigned>((elements + kIndependentJkThreads - 1U) / kIndependentJkThreads));
  };
  direct_jk_check(
      cudaMemsetAsync(plan->canonical_active, 0, plan->diagnostic.batch_size, plan->stream));
  direct_jk_check(cudaMemsetAsync(plan->canonical_active + begin, 1, count, plan->stream));
  launch_transform_density_to_direct_right_kernel(
      blocks(rectangular), kIndependentJkThreads, 0, plan->stream, batch_size, spin_count,
      plan->batch.nbf, source_dimension, plan->canonical_transform, staged, plan->canonical_active,
      plan->canonical_projection, plan->canonical_projection_spans);
  direct_jk_check(cudaGetLastError());
  launch_transform_density_to_direct_left_kernel(
      blocks(source_elements), kIndependentJkThreads, 0, plan->stream, batch_size, spin_count,
      plan->batch.nbf, source_dimension, plan->canonical_transform, plan->canonical_projection,
      plan->canonical_active, plan->canonical_density, plan->canonical_projection_spans);
  direct_jk_check(cudaGetLastError());
}

/** Project a whole batch once, then export separate public spin outputs.
 * HF's Fock projection adds hcore; a resident zero matrix makes this a pure
 * two-electron projection. J has identical spin blocks, so only one is exported.
 */
static void direct_jk_canonical_output(CudaDirectJkPlan* plan, bool unrestricted,
                                       const double* source, double* alpha, double* beta) {
  const auto dimension = plan->diagnostic.nbf;
  const auto matrix = direct_jk_product(dimension, dimension);
  const auto bytes = direct_jk_product(matrix, sizeof(double));
  const auto spin_count = unrestricted ? 2U : 1U;
  const double* projected = source;
  if (plan->canonical_transform) {
    const auto rectangular =
        direct_jk_product(direct_jk_product(plan->diagnostic.batch_size, spin_count),
                          direct_jk_product(dimension, plan->canonical_batch.nbf));
    const auto blocks = [](std::size_t elements) {
      return dim3(
          static_cast<unsigned>((elements + kIndependentJkThreads - 1U) / kIndependentJkThreads));
    };
    launch_transform_direct_fock_left_kernel(
        blocks(rectangular), kIndependentJkThreads, 0, plan->stream, plan->batch.batch_size,
        spin_count, plan->batch.nbf, plan->canonical_batch.nbf, plan->canonical_transform, source,
        plan->canonical_active, plan->canonical_projection, plan->canonical_projection_spans);
    direct_jk_check(cudaGetLastError());
    launch_transform_direct_fock_right_kernel(
        blocks(plan->matrix_elements * spin_count), kIndependentJkThreads, 0, plan->stream,
        plan->batch.batch_size, spin_count, plan->batch.nbf, plan->canonical_batch.nbf,
        plan->canonical_transform, plan->canonical_projection, plan->canonical_zero,
        plan->canonical_active, plan->canonical_public_output, plan->canonical_projection_spans);
    direct_jk_check(cudaGetLastError());
    projected = plan->canonical_public_output;
  }
  for (std::size_t item = 0; item < plan->diagnostic.batch_size; ++item) {
    direct_jk_check(cudaMemcpyAsync(alpha + item * matrix, projected + item * spin_count * matrix,
                                    bytes, cudaMemcpyDeviceToDevice, plan->stream));
    if (beta)
      direct_jk_check(cudaMemcpyAsync(beta + item * matrix,
                                      projected + (item * spin_count + 1U) * matrix, bytes,
                                      cudaMemcpyDeviceToDevice, plan->stream));
  }
}

generativeqc_status enqueue_cuda_direct_eri_tile(CudaDirectJkPlan* plan, std::size_t item,
                                                 const std::array<std::size_t, 4>& begin,
                                                 const std::array<std::size_t, 4>& count,
                                                 double* output, std::size_t elements,
                                                 cudaStream_t caller_stream, std::string& detail) {
  detail.clear();
  try {
    direct_jk_require(plan != nullptr, "null direct ERI source");
    direct_jk_require(output != nullptr && caller_stream != nullptr,
                      "direct ERI tile requires device output and stream");
    direct_jk_require(item < plan->diagnostic.batch_size, "direct ERI source item is out of range");
    const auto n = static_cast<std::size_t>(plan->diagnostic.nbf);
    std::size_t requested = 1;
    for (std::size_t axis = 0; axis < 4; ++axis) {
      direct_jk_require(count[axis] > 0 && begin[axis] <= n && count[axis] <= n - begin[axis],
                        "direct ERI tile is outside the public AO basis");
      requested = direct_jk_product(requested, count[axis]);
    }
    direct_jk_require(requested == elements, "direct ERI tile element count mismatch");

    runtime::CudaDeviceScope device_scope(plan->device_id, direct_jk_check);
    int current = -1;
    direct_jk_check(cudaGetDevice(&current));
    direct_jk_require(current == plan->device_id, "direct ERI current device mismatch");
    cudaPointerAttributes attributes{};
    direct_jk_check(cudaPointerGetAttributes(&attributes, output));
    direct_jk_require(attributes.type == cudaMemoryTypeDevice && attributes.device == current,
                      "direct ERI output is not on the prepared CUDA device");

    // A full public-basis tile contains every mate of each ERI orbit. Partial
    // rectangles do not, so retain their bounded independent producer. This
    // only changes evaluation work inside the caller's existing output buffer.
    const bool full_basis =
        std::all_of(begin.begin(), begin.end(), [](auto value) { return value == 0; }) &&
        std::all_of(count.begin(), count.end(), [n](auto value) { return value == n; });
    if (full_basis)
      cuda_execution::launch_build_eri_system_orbits(
          caller_stream, plan->batch, static_cast<std::int32_t>(item), elements, output);
    else
      cuda_execution::launch_independent_eri_tile(caller_stream, plan->batch,
                                                  static_cast<std::int32_t>(item), begin, count,
                                                  elements, output);
    direct_jk_check(cudaGetLastError());
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const DirectJkFailure& failure) {
    detail = failure.detail;
    return failure.status;
  } catch (const std::bad_alloc&) {
    detail = "direct ERI tile extent exceeds numeric capacity";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (cudaError_t error) {
    detail = cudaGetErrorString(error);
    return source_cuda_status(error);
  } catch (const std::exception& error) {
    detail = error.what();
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
}

static generativeqc_status enqueue_cuda_direct_jk_device_impl(
    CudaDirectJkPlan* plan, FockBuildSpec spec, const double* density, const double* beta,
    std::size_t elements, double* coulomb, double* alpha_exchange, double* beta_exchange,
    int* numerical_error, bool mixed_j, std::uint64_t* mixed_coulomb_work_count,
    double fixed_threshold, std::uint64_t* census, std::string& detail,
    double* correction = nullptr, std::size_t correction_elements = 0, bool allow_resident = true,
    bool allow_materialized_fixed = false, bool mixed_exchange = false, bool mixed_resident = false,
    double proposal_screening = -1.0, const MatrixLibraryResources* matrix_resources = nullptr,
    const DirectRysValueLaunch* geometry_lr = nullptr, bool* executed_geometry_rys = nullptr) {
  return direct_jk_guard(plan, detail, [&] {
    direct_jk_require(plan != nullptr, "null direct J/K plan");
    if (allow_resident && plan->host_cache) {
      cudaStreamCaptureStatus capture{};
      direct_jk_check(cudaStreamIsCapturing(plan->stream, &capture));
      direct_jk_require(capture == cudaStreamCaptureStatusNone,
                        "host ERI cache requires eager stream execution");
    }
    const bool fixed = fixed_threshold >= 0;
    const double screening =
        proposal_screening >= 0.0 ? proposal_screening : plan->screening_tolerance;
    direct_jk_require(
        !fixed || (plan->canonical_pairs && fixed_threshold >= plan->screening_tolerance &&
                   std::isfinite(fixed_threshold)),
        "invalid fixed J/K screening domain");
    spec = direct_jk_strategy(plan, spec, 0, plan->diagnostic.batch_size);
    direct_jk_require(spec.derivative_order == 0 && elements == plan->matrix_elements,
                      "device direct J/K requires full-plan value dimensions");
    const bool unrestricted = spec.spin == FockSpin::Unrestricted;
    // Diagnostic-only CUDA event/NVTX regions distinguish recurrence time from
    // GPU replay and host-staged replay for each physical full/LR action. Ordinary
    // endpoint runs keep DF_TRACE unset, preserving asynchronous execution.
    std::unique_ptr<runtime::cuda_trace::TraceOperation> source_profile;
    const bool long_range_action =
        spec.exchange.op == FockOperator::LongRange && !spec.coulomb.present;
    if (std::getenv("GENERATIVEQC_DF_TRACE") && spec.exchange.present &&
        (long_range_action || spec.exchange.op == FockOperator::FullRange))
      source_profile = std::make_unique<runtime::cuda_trace::TraceOperation>(
          long_range_action ? "cuda_lr_eri_action" : "cuda_full_eri_action", plan->stream,
          runtime::cuda_trace::TraceShape{plan->diagnostic.batch_size, plan->diagnostic.nbf, 0,
                                          plan->resident_values != nullptr,
                                          plan->host_cache != nullptr});
    if (source_profile && plan->host_cache)
      runtime::cuda_trace::trace_counter("host_device_staging_bytes",
                                         plan->host_cache->staging_bytes());
    struct ProfileCensus {
      cudaStream_t stream;
      std::uint64_t* values{};
      ~ProfileCensus() {
        if (values) {
          (void)cudaStreamSynchronize(stream);
          (void)runtime::resource_cuda_free(values);
        }
      }
    } profile_census{plan->stream};
    if (source_profile && !census && !geometry_lr) {
      cudaStreamCaptureStatus capture{};
      direct_jk_check(cudaStreamIsCapturing(plan->stream, &capture));
      if (capture == cudaStreamCaptureStatusNone) {
        direct_jk_check(runtime::resource_cuda_malloc(
            reinterpret_cast<void**>(&profile_census.values), 2 * sizeof(std::uint64_t)));
        census = profile_census.values;
      }
    }
    direct_jk_require(!mixed_resident || (allow_resident && !mixed_j && !unrestricted &&
                                          correction && plan->resident_mixed_values &&
                                          !plan->resident_values && plan->resident_bucket_mask &&
                                          direct_jk_resident_operator_matches(plan, spec)),
                      "mixed resident J/K source identity mismatch");
    direct_jk_require(!mixed_exchange || (mixed_j && !unrestricted && plan->canonical_pairs &&
                                          spec.exchange.present),
                      "mixed K requires restricted canonical value execution");
    direct_jk_require(
        (unrestricted ? beta != nullptr : beta == nullptr) &&
            (spec.coulomb.present ? coulomb != nullptr : coulomb == nullptr) &&
            (spec.exchange.present ? alpha_exchange != nullptr : alpha_exchange == nullptr) &&
            (spec.exchange.present && unrestricted ? beta_exchange != nullptr
                                                   : beta_exchange == nullptr),
        "device direct J/K spin or selected-output mismatch");
    int current = -1;
    direct_jk_check(cudaGetDevice(&current));
    direct_jk_require(current == plan->device_id, "device direct J/K current device mismatch");
    const auto pointer = [&](const void* value) {
      direct_jk_require(value != nullptr, "null device direct J/K buffer");
      cudaPointerAttributes attributes{};
      direct_jk_check(cudaPointerGetAttributes(&attributes, value));
      direct_jk_require(attributes.type == cudaMemoryTypeDevice && attributes.device == current,
                        "direct J/K requires buffers on the current CUDA device");
    };
    pointer(density);
    pointer(numerical_error);
    if (unrestricted) pointer(beta);
    if (mixed_coulomb_work_count) {
      pointer(mixed_coulomb_work_count);
      direct_jk_require(
          reinterpret_cast<std::uintptr_t>(mixed_coulomb_work_count) % alignof(std::uint64_t) == 0,
          "device direct J/K mixed-work counter is misaligned");
    }
    if (census) {
      pointer(census);
      direct_jk_require(reinterpret_cast<std::uintptr_t>(census) % alignof(std::uint64_t) == 0,
                        "misaligned fixed J/K census");
    }
    const auto bytes = direct_jk_product(elements, sizeof(double));
    const auto correction_bytes = direct_jk_product(correction_elements, sizeof(double));
    direct_jk_require(correction
                          ? (fixed && correction_elements == cuda_direct_jk_compensation_elements(
                                                                 plan, unrestricted ? 2U : 1U))
                          : correction_elements == 0,
                      "invalid canonical J/K compensation storage");
    if (correction) {
      pointer(correction);
      direct_jk_require(reinterpret_cast<std::uintptr_t>(correction) % alignof(double) == 0,
                        "misaligned canonical J/K compensation storage");
      direct_jk_require_disjoint(correction, correction_bytes, numerical_error, sizeof(int));
      direct_jk_require_disjoint(correction, correction_bytes, census, 2 * sizeof(std::uint64_t));
      direct_jk_require_disjoint(correction, correction_bytes, mixed_coulomb_work_count,
                                 sizeof(std::uint64_t));
      for (const auto* owned :
           {plan->canonical_density, plan->canonical_coulomb, plan->canonical_exchange})
        direct_jk_require_disjoint(correction, correction_bytes, owned,
                                   cuda_direct_jk_compensation_elements(plan) * sizeof(double));
    }
    const double* inputs[]{density, beta};
    double* outputs[]{coulomb, alpha_exchange, beta_exchange};
    for (const auto* input : inputs) {
      direct_jk_require_disjoint(input, bytes, correction, correction_bytes);
      direct_jk_require_disjoint(input, bytes, census, 2 * sizeof(std::uint64_t));
      direct_jk_require_disjoint(input, bytes, numerical_error, sizeof(int));
      direct_jk_require_disjoint(input, bytes, mixed_coulomb_work_count, sizeof(std::uint64_t));
    }
    direct_jk_require_disjoint(numerical_error, sizeof(int), census, 2 * sizeof(std::uint64_t));
    direct_jk_require_disjoint(census, 2 * sizeof(std::uint64_t), mixed_coulomb_work_count,
                               sizeof(std::uint64_t));
    direct_jk_require_disjoint(numerical_error, sizeof(int), mixed_coulomb_work_count,
                               sizeof(std::uint64_t));
    for (unsigned i = 0; i < 3; ++i) {
      if (!outputs[i]) continue;
      pointer(outputs[i]);
      direct_jk_require_disjoint(outputs[i], bytes, correction, correction_bytes);
      direct_jk_require_disjoint(outputs[i], bytes, census, 2 * sizeof(std::uint64_t));
      for (const auto* input : inputs) direct_jk_require_disjoint(input, bytes, outputs[i], bytes);
      direct_jk_require_disjoint(outputs[i], bytes, numerical_error, sizeof(int));
      direct_jk_require_disjoint(outputs[i], bytes, mixed_coulomb_work_count,
                                 sizeof(std::uint64_t));
      for (unsigned j = 0; j < i; ++j)
        direct_jk_require_disjoint(outputs[i], bytes, outputs[j], bytes);
    }
    direct_jk_check(cudaMemsetAsync(numerical_error, 0, sizeof(int), plan->stream));
    if (correction) direct_jk_check(cudaMemsetAsync(correction, 0, correction_bytes, plan->stream));
    if (census)
      direct_jk_check(cudaMemsetAsync(census, 0, 2 * sizeof(std::uint64_t), plan->stream));
    if (mixed_coulomb_work_count)
      direct_jk_check(
          cudaMemsetAsync(mixed_coulomb_work_count, 0, sizeof(std::uint64_t), plan->stream));
    if (plan->canonical_work_count)
      direct_jk_check(
          cudaMemsetAsync(plan->canonical_work_count, 0, 2U * sizeof(std::uint64_t), plan->stream));
    for (const auto* input : inputs)
      if (input) {
        launch_independent_jk_finite_kernel(plan->stream, input, elements, numerical_error);
        direct_jk_check(cudaGetLastError());
      }
    auto* generated_coulomb = plan->generated_exchange ? plan->generated_exchange->shared.get()
                                                       : plan->generated_coulomb.get();
    // The current generated mixed-Fock capability also narrows the
    // density-by-integral product (#1434). DFT AUTO Direct-J is qualified for a
    // narrower recurrence-only contract. Reuse angular-bucketed canonical
    // sources with MixedPrecisionFloat and the compiler's FP64 scatter instead
    // of expanding to ordered AO quartets. Optional-storage failure retains
    // the bounded independent fallback; generated mixed products remain barred.
    const bool generated_coulomb_available =
        !mixed_j && (plan->generated_exchange
                         ? direct_jk_generated_full_range_value_available(*plan)
                         : generated_coulomb != nullptr && generated_coulomb->value_capability);
    const bool generated_exchange_available =
        !mixed_exchange && direct_jk_generated_exchange_value_available(*plan, spec);
    const bool resident = mixed_resident || (allow_resident && (!fixed || correction) && !mixed_j &&
                                             direct_jk_resident_matches(plan, spec));
    const bool md_coulomb = plan->md_j.minimum_bounds && spec.coulomb.present && !fixed &&
                            !mixed_j && !census && spec.derivative_order == 0;
    const auto dispatch = direct_jk_value_dispatch(
        !fixed && !resident && generated_coulomb_available,
        !fixed && !resident && generated_exchange_available, spec.coulomb.present && !md_coulomb,
        spec.exchange.present, mixed_j, plan->canonical_pairs != nullptr);
    // The fixed-mask response requires canonical geometry-only screening and
    // its census even when a generated value provider is available.
    // Resolve and execute J/K independently over the same immutable ERI owner.
    // In particular, recurrence-only mixed J must not replace strict generated
    // K; a range-K fallback must not pull a qualified full-range J into it.
    if (md_coulomb) {
      ++plan->md_j_calls;
      if (plan->md_j.work_counts)
        direct_jk_check(
            cudaMemsetAsync(plan->md_j.work_counts, 0, sizeof(MdJWorkCounts), plan->stream));
      direct_jk_check(cudaMemsetAsync(coulomb, 0, bytes, plan->stream));
      if (!plan->md_j.primitive_bounds) {
        launch_md_j_density_bounds(plan->stream, plan->batch, plan->md_j, 0,
                                   plan->diagnostic.batch_size, unrestricted, density, beta);
        direct_jk_check(cudaGetLastError());
        launch_md_source_jk(plan->stream, plan->batch, plan->md_j, 0, plan->diagnostic.batch_size,
                            true, false, unrestricted, screening, plan->bounds, density, beta,
                            coulomb, nullptr, nullptr);
        direct_jk_check(cudaGetLastError());
      }
      // Only the explicit pure-J proposal facade may spend its requested
      // omission budget. Copy the view: the prepared physical owner, later
      // full-density closure and graph captures keep their original 1e-12 cap.
      // The existing finite KS proposal epoch requests at most 1e-9; larger
      // private requests cannot widen that qualified bound.
      auto md_invocation = plan->md_j;
      if (proposal_screening > plan->screening_tolerance && md_invocation.primitive_bounds &&
          !spec.exchange.present && !unrestricted)
        md_invocation.density_error_cap = std::min(proposal_screening, 1e-9);
      launch_md_j(plan->stream, plan->batch, md_invocation, 0, plan->diagnostic.batch_size,
                  unrestricted, screening, density, beta, coulomb);
      direct_jk_check(cudaGetLastError());
      if (plan->md_j.work_counts) {
        // This opt-in fence/download is explicitly diagnostic, not clean timing.
        MdJWorkCounts counts;
        direct_jk_check(cudaMemcpyAsync(&counts, plan->md_j.work_counts, sizeof(counts),
                                        cudaMemcpyDeviceToHost, plan->stream));
        MdJPrimitiveScreenState primitive_screen{};
        if (plan->md_j.primitive_screen)
          direct_jk_check(cudaMemcpyAsync(&primitive_screen, plan->md_j.primitive_screen,
                                          sizeof(primitive_screen), cudaMemcpyDeviceToHost,
                                          plan->stream));
        direct_jk_check(cudaStreamSynchronize(plan->stream));
        std::fprintf(stderr,
                     "MD_J_INVOCATION fock=%zu proposal_screening=%.17g omission_cap=%.17g\n",
                     plan->md_j_calls, proposal_screening, md_invocation.density_error_cap);
        for (unsigned angular = 0; angular < 25; ++angular)
          std::fprintf(stderr,
                       "MD_J_WORK fock=%zu bra=%u ket=%u uniform_roots=%llu "
                       "uniform_directions=%llu uniform_summands=%llu "
                       "residual_candidates=%llu residual_tasks=%llu residual_roots=%llu\n",
                       plan->md_j_calls, angular / 5, angular % 5, counts.uniform_roots[angular],
                       counts.uniform_directions[angular], counts.uniform_summands[angular],
                       counts.residual_candidates[angular], counts.residual_tasks[angular],
                       counts.residual_roots[angular]);
        if (plan->md_j.reference_engine)
          for (unsigned bra = 0; bra < 5; ++bra)
            for (unsigned ket = bra; ket < 5; ++ket) {
              const auto index = 5 * bra + ket;
              std::fprintf(
                  stderr,
                  "MD_J_ENGINE_WORK fock=%zu bra=%u ket=%u source_tiles=%llu "
                  "screened_tiles=%llu bra_active_primitives=%llu "
                  "ket_active_primitives=%llu\n",
                  plan->md_j_calls, bra, ket, counts.engine_tiles[index],
                  counts.engine_screened_tiles[index],
                  static_cast<unsigned long long>(
                      plan->md_j.primitive_screen ? primitive_screen.active[bra]
                                                  : plan->md_j.hierarchy_layout.buckets[bra].count),
                  static_cast<unsigned long long>(
                      plan->md_j.primitive_screen
                          ? primitive_screen.active[ket]
                          : plan->md_j.hierarchy_layout.buckets[ket].count));
            }
      }
    }
    if (dispatch.generated_coulomb) {
      if (plan->generated_exchange && !plan->generated_exchange->shared->value_capability)
        direct_jk_check(enqueue_generated_coulomb(*plan->generated_exchange, unrestricted, density,
                                                  beta, coulomb, matrix_resources));
      else
        direct_jk_check(enqueue_generated_coulomb(*generated_coulomb, density, beta, coulomb,
                                                  matrix_resources));
    }
    if (dispatch.generated_exchange)
      direct_jk_check(enqueue_generated_exchange(
          *plan->generated_exchange, unrestricted, density, beta, alpha_exchange, beta_exchange,
          direct_exchange_range(spec.exchange), spec.exchange.present ? spec.exchange.omega : 0.0,
          proposal_screening, matrix_resources));
    if (dispatch.canonical_coulomb || dispatch.canonical_exchange) {
      // Production strict-FP64 through-f (L_max <= 3) J/K values dispatch to
      // the shell-pair Rys quadrature engine when no canonical census,
      // fixed-mask, resident, compensation, or mixed-precision contract applies.
      // Keep zero-omega SR/LR range exchange on the canonical path because
      // enqueue_generated_exchange requires strictly positive omega for non-Full range.
      const bool valid_rys_exchange =
          !dispatch.canonical_exchange ||
          direct_exchange_range(spec.exchange) == DirectCoulombRange::Full ||
          (spec.exchange.present && std::isfinite(spec.exchange.omega) &&
           spec.exchange.omega > 0.0);
      const bool rys_direct_values =
          valid_rys_exchange && !mixed_j && !mixed_exchange && !fixed && !correction && !resident &&
          !mixed_resident && !census && !plan->canonical_work_count && plan->generated_exchange &&
          plan->generated_exchange->shared && plan->generated_exchange->bounded_value_capability &&
          plan->generated_exchange->shared->batch.direct_maximum_shell_angular <= 3U &&
          direct_rys_values_enabled_env();
      if (rys_direct_values) {
        if (dispatch.canonical_coulomb)
          direct_jk_check(enqueue_generated_coulomb(*plan->generated_exchange, unrestricted,
                                                    density, beta, coulomb, matrix_resources));
        if (dispatch.canonical_exchange)
          direct_jk_check(enqueue_generated_exchange(
              *plan->generated_exchange, unrestricted, density, beta, alpha_exchange, beta_exchange,
              direct_exchange_range(spec.exchange),
              spec.exchange.present ? spec.exchange.omega : 0.0, proposal_screening,
              matrix_resources));
      } else {
        const bool canonical_strict_j = dispatch.canonical_coulomb && !mixed_j;
        const auto dimension = static_cast<std::size_t>(plan->canonical_batch.nbf);
        const auto matrix = direct_jk_product(dimension, dimension);
        const auto spin_count = unrestricted ? 2U : 1U;
        const auto scratch_bytes =
            direct_jk_product(matrix * plan->diagnostic.batch_size * spin_count, sizeof(double));
        auto* exchange_correction = correction ? correction + correction_elements / 2 : nullptr;
        direct_jk_canonical_density(plan, unrestricted, density, beta, 0,
                                    plan->diagnostic.batch_size);
        // Rebuild bounds from this call's Cartesian density, not a previous J/K
        // traversal. Borrow the geometry owner's charged scratch on its stream;
        // missing optional storage retains the original geometry-only schedule.
        const bool mixed_shell_screening =
            mixed_j && !fixed && !correction && plan->materialized_pair_order && generated_coulomb;
        if (mixed_shell_screening) {
          constexpr unsigned threads = 128;
          launch_reduce_shell_pair_density_bounds_kernel(
              unrestricted, static_cast<unsigned>(plan->materialized_batch.total_shell_pairs),
              threads, 3U * threads * sizeof(double), plan->stream, plan->materialized_batch,
              plan->canonical_density, plan->canonical_active,
              generated_coulomb->shell_pair_density_bounds);
          direct_jk_check(cudaGetLastError());
        }
        if (dispatch.canonical_coulomb)
          direct_jk_check(cudaMemsetAsync(plan->canonical_coulomb, 0, scratch_bytes, plan->stream));
        if (dispatch.canonical_exchange)
          direct_jk_check(
              cudaMemsetAsync(plan->canonical_exchange, 0, scratch_bytes, plan->stream));
        if (geometry_lr) {
          direct_jk_require(long_range_action && dispatch.canonical_exchange && !unrestricted &&
                                !fixed && !resident && !census && !plan->canonical_work_count,
                            "geometry-only Rys LR does not match this Direct action");
          std::unique_ptr<runtime::cuda_trace::TraceRegion> rys_profile;
          if (source_profile) {
            rys_profile = std::make_unique<runtime::cuda_trace::TraceRegion>(
                "lr_geometry_rys_recompute", plan->stream);
            runtime::cuda_trace::trace_counter("geometry_rys_recompute_actions", 1);
          }
          auto rys = *geometry_lr;
          rys.spin_density = plan->canonical_density;
          rys.range_k_out = plan->canonical_exchange;
          rys.omega = spec.exchange.omega;
          direct_jk_check(launch_direct_rys_values(rys));
          if (executed_geometry_rys) *executed_geometry_rys = true;
        }
        std::size_t value_offset = 0;
        const auto canonical_items = geometry_lr ? 0U : plan->diagnostic.batch_size;
        for (std::size_t item = 0; item < canonical_items; ++item) {
          const auto& offsets = plan->canonical_pair_offsets[item];
          for (unsigned first = 0; first < 7U; ++first)
            for (unsigned second = 0; second <= first; ++second) {
              if ((dispatch.canonical_coulomb && mixed_j) ||
                  (dispatch.canonical_exchange && mixed_exchange)) {
                if (plan->materialized_pair_order && !correction && !fixed &&
                    (!mixed_exchange || !spec.coulomb.present ||
                     spec.exchange.op == FockOperator::FullRange)) {
                  const auto& shells = plan->materialized_pair_offsets[item];
                  const auto pairs = plan->materialized_pair_offsets.back()[7];
                  launch_materialized_canonical_mixed_j_kernel(
                      plan->stream, plan->materialized_batch, first + second,
                      {plan->materialized_pair_order,
                       plan->materialized_row_prefix + second * pairs + shells[first]},
                      shells[first], shells[first + 1] - shells[first], shells[second],
                      shells[second + 1] - shells[second], unrestricted, plan->screening_tolerance,
                      plan->materialized_bounds, plan->canonical_density, plan->canonical_active,
                      dispatch.canonical_coulomb ? plan->canonical_coulomb : nullptr,
                      census ? census : plan->canonical_work_count, mixed_coulomb_work_count,
                      mixed_exchange ? plan->canonical_exchange : nullptr,
                      mixed_exchange ? direct_exchange_range(spec.exchange)
                                     : DirectCoulombRange::Full,
                      mixed_exchange ? spec.exchange.omega : 0.0,
                      mixed_shell_screening ? generated_coulomb->shell_bounds : nullptr,
                      mixed_shell_screening ? generated_coulomb->shell_pair_density_bounds
                                            : nullptr);
                } else
                  launch_canonical_mixed_j_kernel(
                      plan->stream, plan->canonical_batch, plan->canonical_cartesian,
                      static_cast<std::int32_t>(item), first + second, plan->canonical_pairs,
                      direct_jk_pair_rows(plan, second, offsets[first]), offsets[first],
                      offsets[first + 1U] - offsets[first], offsets[second],
                      offsets[second + 1U] - offsets[second], first == second, unrestricted,
                      plan->screening_tolerance, plan->canonical_bounds, plan->canonical_density,
                      dispatch.canonical_coulomb ? plan->canonical_coulomb : nullptr,
                      census ? census : plan->canonical_work_count, mixed_coulomb_work_count,
                      correction, mixed_exchange ? plan->canonical_exchange : nullptr,
                      mixed_exchange ? exchange_correction : nullptr,
                      direct_exchange_range(spec.exchange),
                      spec.exchange.present ? spec.exchange.omega : 0.0);
                direct_jk_check(cudaGetLastError());
              }
              if (mixed_exchange || (!canonical_strict_j && !dispatch.canonical_exchange)) continue;
              const auto bucket = first * (first + 1U) / 2U + second;
              const auto cached_offset = !resident || plan->resident_bucket_offsets.empty()
                                             ? value_offset
                                             : plan->resident_bucket_offsets[item][bucket];
              const bool gpu_bucket =
                  resident && cached_offset != std::numeric_limits<std::size_t>::max();
              const bool host_bucket =
                  resident && plan->host_cache &&
                  plan->host_cache->offsets[bucket] != std::numeric_limits<std::size_t>::max();
              const bool disk_bucket =
                  resident && plan->host_cache && plan->host_cache->disk &&
                  plan->host_cache->disk_offsets[bucket] != std::numeric_limits<std::size_t>::max();
              std::unique_ptr<runtime::cuda_trace::TraceRegion> bucket_profile;
              if (source_profile) {
                const auto label = std::string(long_range_action ? "lr_" : "full_") +
                                   (gpu_bucket    ? "gpu_replay/"
                                    : host_bucket ? "host_replay/"
                                    : disk_bucket ? "disk_replay/"
                                                  : "direct_recompute/") +
                                   std::to_string(bucket);
                bucket_profile =
                    std::make_unique<runtime::cuda_trace::TraceRegion>(label.c_str(), plan->stream);
                const auto values = direct_jk_resident_bucket_count(plan, item, first, second);
                runtime::cuda_trace::trace_counter(gpu_bucket    ? "gpu_cached_values"
                                                   : host_bucket ? "host_cached_values"
                                                   : disk_bucket ? "disk_cached_values"
                                                                 : "direct_candidate_upper_bound",
                                                   values);
                if (host_bucket || disk_bucket)
                  runtime::cuda_trace::trace_counter("host_h2d_bytes", values * sizeof(double));
                if (disk_bucket)
                  runtime::cuda_trace::trace_counter("disk_read_bytes", values * sizeof(double));
              }
              if (mixed_resident && cached_offset != std::numeric_limits<std::size_t>::max())
                launch_mixed_resident_canonical_jk_kernel(
                    plan->stream, plan->canonical_batch, static_cast<std::int32_t>(item),
                    plan->canonical_pairs, direct_jk_pair_rows(plan, second, offsets[first]),
                    offsets[first], offsets[first + 1U] - offsets[first], offsets[second],
                    offsets[second + 1U] - offsets[second], first == second, canonical_strict_j,
                    dispatch.canonical_exchange, plan->resident_mixed_values + cached_offset,
                    plan->canonical_density, plan->canonical_coulomb, plan->canonical_exchange,
                    census ? census : plan->canonical_work_count, correction, exchange_correction,
                    fixed ? fixed_threshold : plan->screening_tolerance, plan->canonical_bounds,
                    direct_jk_resident_bucket_count(plan, item, first, second));
              else if (mixed_resident)
                launch_canonical_mixed_j_kernel(
                    plan->stream, plan->canonical_batch, plan->canonical_cartesian,
                    static_cast<std::int32_t>(item), first + second, plan->canonical_pairs,
                    direct_jk_pair_rows(plan, second, offsets[first]), offsets[first],
                    offsets[first + 1U] - offsets[first], offsets[second],
                    offsets[second + 1U] - offsets[second], first == second, false,
                    fixed ? fixed_threshold : plan->screening_tolerance, plan->canonical_bounds,
                    plan->canonical_density, canonical_strict_j ? plan->canonical_coulomb : nullptr,
                    census ? census : plan->canonical_work_count, nullptr, correction,
                    dispatch.canonical_exchange ? plan->canonical_exchange : nullptr,
                    exchange_correction, direct_exchange_range(spec.exchange),
                    spec.exchange.present ? spec.exchange.omega : 0.0);
              else if (resident && cached_offset != std::numeric_limits<std::size_t>::max())
                launch_resident_canonical_jk_kernel(
                    plan->stream, plan->canonical_batch, static_cast<std::int32_t>(item),
                    plan->canonical_pairs, direct_jk_pair_rows(plan, second, offsets[first]),
                    offsets[first], offsets[first + 1U] - offsets[first], offsets[second],
                    offsets[second + 1U] - offsets[second], first == second, canonical_strict_j,
                    dispatch.canonical_exchange, unrestricted,
                    plan->resident_values + cached_offset, plan->canonical_density,
                    plan->canonical_coulomb, plan->canonical_exchange,
                    census ? census : plan->canonical_work_count, correction, exchange_correction,
                    fixed ? fixed_threshold : plan->screening_tolerance, plan->canonical_bounds,
                    direct_jk_resident_bucket_count(plan, item, first, second));
              else if (host_bucket || disk_bucket) {
                auto& host = *plan->host_cache;
                const auto count = direct_jk_resident_bucket_count(plan, item, first, second);
                // Never overwrite pinned memory until its H2D finishes, nor a
                // device tile until its previous scatter completes. Separate
                // events allow CPU staging and next-tile H2D to overlap compute.
                for (std::size_t begin = 0; begin < count;) {
                  const auto tile = std::min(host.tile_elements, count - begin);
                  const auto slot = host.next_slot++ % 2;
                  if (host.used[slot]) {
                    direct_jk_check(cudaEventSynchronize(host.ready[slot]));
                    direct_jk_check(cudaStreamWaitEvent(host.copy_stream, host.consumed[slot], 0));
                  }
                  if (disk_bucket) {
                    if (!host.disk->read((host.disk_offsets[bucket] + begin) * sizeof(double),
                                         host.pinned[slot], tile * sizeof(double)))
                      throw DirectJkFailure{
                          GENERATIVEQC_STATUS_INTERNAL_ERROR,
                          "temporary ERI read failed; partial action was not published"};
                  } else {
                    std::memcpy(host.pinned[slot], host.values.get() + host.offsets[bucket] + begin,
                                tile * sizeof(double));
                  }
                  direct_jk_check(cudaMemcpyAsync(host.device[slot], host.pinned[slot],
                                                  tile * sizeof(double), cudaMemcpyHostToDevice,
                                                  host.copy_stream));
                  direct_jk_check(cudaEventRecord(host.ready[slot], host.copy_stream));
                  direct_jk_check(cudaStreamWaitEvent(plan->stream, host.ready[slot], 0));
                  launch_resident_canonical_jk_kernel(
                      plan->stream, plan->canonical_batch, static_cast<std::int32_t>(item),
                      plan->canonical_pairs, direct_jk_pair_rows(plan, second, offsets[first]),
                      offsets[first], offsets[first + 1U] - offsets[first], offsets[second],
                      offsets[second + 1U] - offsets[second], first == second, canonical_strict_j,
                      dispatch.canonical_exchange, unrestricted, host.device[slot],
                      plan->canonical_density, plan->canonical_coulomb, plan->canonical_exchange,
                      census ? census : plan->canonical_work_count, correction, exchange_correction,
                      fixed ? fixed_threshold : plan->screening_tolerance, plan->canonical_bounds,
                      tile, begin);
                  direct_jk_check(cudaGetLastError());
                  direct_jk_check(cudaEventRecord(host.consumed[slot], plan->stream));
                  host.used[slot] = true;
                  begin += tile;
                }
              } else if (plan->materialized_pair_order &&
                         ((fixed && allow_materialized_fixed &&
                           (!census || fixed_threshold == plan->screening_tolerance)) ||
                          (!fixed && !correction && first + second >= 3 && first + second <= 9)) &&
                         (!canonical_strict_j || !dispatch.canonical_exchange ||
                          spec.exchange.op == FockOperator::FullRange)) {
                // The prepared shell rows only prune candidates. Each AO still
                // applies the canonical geometry-only predicate, preserving a
                // linear signed-density operator at a fixed threshold. Every
                // writer shares the caller's compensation planes and final fold.
                // Admission rejects masks tighter than rows pruned at setup.
                // A stricter consumer still owes the immutable source-row census;
                // the AO path counts those rows before applying its tighter gate.
                const auto& shells = plan->materialized_pair_offsets[item];
                const auto pairs = plan->materialized_pair_offsets.back()[7];
                launch_materialized_canonical_jk_kernel(
                    plan->stream, plan->materialized_batch, first + second,
                    {plan->materialized_pair_order,
                     plan->materialized_row_prefix + second * pairs + shells[first]},
                    shells[first], shells[first + 1] - shells[first], shells[second],
                    shells[second + 1] - shells[second], unrestricted,
                    dispatch.canonical_exchange ? direct_exchange_range(spec.exchange)
                                                : DirectCoulombRange::Full,
                    dispatch.canonical_exchange ? spec.exchange.omega : 0.0,
                    fixed ? fixed_threshold : plan->screening_tolerance, plan->materialized_bounds,
                    plan->canonical_density, plan->canonical_active,
                    canonical_strict_j ? plan->canonical_coulomb : nullptr,
                    dispatch.canonical_exchange ? plan->canonical_exchange : nullptr,
                    census ? census : plan->canonical_work_count, correction, exchange_correction);
                ++plan->diagnostic.materialized_value_launches;
              } else
                launch_canonical_jk_kernel(
                    plan->stream, plan->canonical_batch, plan->canonical_cartesian,
                    static_cast<std::int32_t>(item), first + second, plan->canonical_pairs,
                    direct_jk_pair_rows(plan, second, offsets[first]), offsets[first],
                    offsets[first + 1U] - offsets[first], offsets[second],
                    offsets[second + 1U] - offsets[second], first == second, canonical_strict_j,
                    dispatch.canonical_exchange, unrestricted, direct_exchange_range(spec.exchange),
                    dispatch.canonical_exchange ? spec.exchange.omega : 0.0,
                    fixed ? fixed_threshold : plan->screening_tolerance, plan->canonical_bounds,
                    plan->canonical_density, plan->canonical_coulomb, plan->canonical_exchange,
                    census ? census : plan->canonical_work_count, nullptr, correction,
                    exchange_correction);
              direct_jk_check(cudaGetLastError());
              if (resident && plan->resident_bucket_offsets.empty())
                value_offset += direct_jk_resident_bucket_count(plan, item, first, second);
            }
        }
        if (correction) {
          const auto canonical_elements = correction_elements / 2;
          if (dispatch.canonical_coulomb)
            launch_jk_compensation_fold(plan->stream, plan->canonical_coulomb, correction,
                                        canonical_elements);
          if (dispatch.canonical_exchange)
            launch_jk_compensation_fold(plan->stream, plan->canonical_exchange, exchange_correction,
                                        canonical_elements);
          direct_jk_check(cudaGetLastError());
        }
        if (dispatch.canonical_coulomb)
          direct_jk_canonical_output(plan, unrestricted, plan->canonical_coulomb, coulomb, nullptr);
        if (dispatch.canonical_exchange)
          direct_jk_canonical_output(plan, unrestricted, plan->canonical_exchange, alpha_exchange,
                                     unrestricted ? beta_exchange : nullptr);
      }
    }
    if (dispatch.generic_coulomb || dispatch.generic_exchange) {
      launch_independent_jk_kernel(
          static_cast<unsigned>(elements), kIndependentJkThreads, 0, plan->stream, plan->batch, 0,
          dispatch.generic_coulomb, dispatch.generic_exchange, unrestricted, mixed_j,
          direct_exchange_range(spec.exchange), spec.exchange.present ? spec.exchange.omega : 0.0,
          plan->screening_tolerance, plan->bounds, density, beta, coulomb, alpha_exchange,
          beta_exchange, mixed_coulomb_work_count);
      direct_jk_check(cudaGetLastError());
    }
    if (source_profile && census && dispatch.canonical_exchange) {
      std::uint64_t work[2]{};
      DirectJkDownloadFence fence{plan->stream};
      direct_jk_check(
          cudaMemcpyAsync(work, census, sizeof(work), cudaMemcpyDeviceToHost, plan->stream));
      fence.complete();
      runtime::cuda_trace::trace_counter("canonical_values_visited", work[0]);
      runtime::cuda_trace::trace_counter("recurrence_evaluations", work[1]);
    }
    for (const auto* output : outputs)
      if (output) {
        launch_independent_jk_finite_kernel(plan->stream, output, elements, numerical_error);
        direct_jk_check(cudaGetLastError());
      }
  });
}

generativeqc_status enqueue_cuda_direct_rsh_values_device(
    CudaDirectJkPlan* plan, FockBuildSpec primary, FockBuildSpec correction, const double* density,
    const double* beta, std::size_t elements, double* coulomb, double* full_alpha_exchange,
    double* full_beta_exchange, double* range_alpha_exchange, double* range_beta_exchange,
    int* primary_error, int* range_error, std::string& detail) {
  const bool shared_canonical = plan && plan->canonical_cartesian && plan->canonical_pairs &&
                                plan->canonical_range_exchange &&
                                !direct_jk_generated_full_range_value_available(*plan);
  // Production through-f RSH SCF builds (no canonical census observer active)
  // fuse Full J + Full K + Range K in a single Rys pass over the shell-pair
  // stream while preserving the canonical census and opt-in test contracts.
  const bool rys_generated =
      plan && !shared_canonical && !plan->canonical_work_count && plan->generated_exchange &&
      plan->generated_exchange->shared && plan->generated_exchange->bounded_value_capability &&
      plan->generated_exchange->shared->batch.direct_maximum_shell_angular <= 3U &&
      direct_rys_values_enabled_env();
  if (plan == nullptr ||
      (!shared_canonical && !rys_generated && !direct_jk_bounded_value_enabled(*plan))) {
    detail = "prepared Direct joint range values are unavailable or not opted in";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return direct_jk_guard(plan, detail, [&] {
    primary = direct_jk_strategy(plan, primary, 0, plan->diagnostic.batch_size);
    correction = direct_jk_strategy(plan, correction, 0, plan->diagnostic.batch_size);
    const bool unrestricted = primary.spin == FockSpin::Unrestricted;
    direct_jk_require(
        primary.derivative_order == 0 && primary.coulomb.present &&
            primary.coulomb.approximation == FockApproximation::Exact &&
            primary.coulomb.op == FockOperator::FullRange && primary.exchange.present &&
            primary.exchange.approximation == FockApproximation::Exact &&
            primary.exchange.op == FockOperator::FullRange && correction.derivative_order == 0 &&
            correction.spin == primary.spin && !correction.coulomb.present &&
            correction.exchange.present &&
            correction.exchange.approximation == FockApproximation::Exact &&
            (correction.exchange.op == FockOperator::ShortRange ||
             correction.exchange.op == FockOperator::LongRange) &&
            std::isfinite(correction.exchange.omega) && correction.exchange.omega > 0.0,
        "resident fused RSH value request has incompatible scientific identity");
    direct_jk_require(elements == plan->matrix_elements && density != nullptr &&
                          coulomb != nullptr && full_alpha_exchange != nullptr &&
                          range_alpha_exchange != nullptr && primary_error != nullptr &&
                          range_error != nullptr &&
                          (unrestricted ? beta != nullptr && full_beta_exchange != nullptr &&
                                              range_beta_exchange != nullptr
                                        : beta == nullptr && full_beta_exchange == nullptr &&
                                              range_beta_exchange == nullptr),
                      "resident fused RSH value buffers or dimensions are invalid");

    int current = -1;
    direct_jk_check(cudaGetDevice(&current));
    direct_jk_require(current == plan->device_id, "resident fused RSH current device mismatch");
    const auto device_pointer = [&](const void* value) {
      cudaPointerAttributes attributes{};
      direct_jk_check(cudaPointerGetAttributes(&attributes, value));
      direct_jk_require(attributes.type == cudaMemoryTypeDevice && attributes.device == current,
                        "resident fused RSH requires current-device buffers");
    };
    const void* buffers[]{density,
                          beta,
                          coulomb,
                          full_alpha_exchange,
                          full_beta_exchange,
                          range_alpha_exchange,
                          range_beta_exchange};
    for (const auto* value : buffers)
      if (value) device_pointer(value);
    device_pointer(primary_error);
    device_pointer(range_error);

    const auto bytes = direct_jk_product(elements, sizeof(double));
    const double* inputs[]{density, beta};
    double* outputs[]{coulomb, full_alpha_exchange, full_beta_exchange, range_alpha_exchange,
                      range_beta_exchange};
    for (const auto* input : inputs) {
      direct_jk_require_disjoint(input, bytes, primary_error, sizeof(int));
      direct_jk_require_disjoint(input, bytes, range_error, sizeof(int));
    }
    direct_jk_require_disjoint(primary_error, sizeof(int), range_error, sizeof(int));
    for (unsigned i = 0; i < 5; ++i) {
      for (const auto* input : inputs) direct_jk_require_disjoint(input, bytes, outputs[i], bytes);
      direct_jk_require_disjoint(outputs[i], bytes, primary_error, sizeof(int));
      direct_jk_require_disjoint(outputs[i], bytes, range_error, sizeof(int));
      for (unsigned j = 0; j < i; ++j)
        direct_jk_require_disjoint(outputs[i], bytes, outputs[j], bytes);
    }

    direct_jk_check(cudaMemsetAsync(primary_error, 0, sizeof(int), plan->stream));
    direct_jk_check(cudaMemsetAsync(range_error, 0, sizeof(int), plan->stream));
    if (plan->canonical_work_count)
      direct_jk_check(
          cudaMemsetAsync(plan->canonical_work_count, 0, 2U * sizeof(std::uint64_t), plan->stream));
    launch_independent_jk_finite_kernel(plan->stream, density, elements, primary_error);
    direct_jk_check(cudaGetLastError());
    if (beta) {
      launch_independent_jk_finite_kernel(plan->stream, beta, elements, primary_error);
      direct_jk_check(cudaGetLastError());
    }

    if (shared_canonical) {
      const auto dimension = static_cast<std::size_t>(plan->canonical_batch.nbf);
      const auto matrix = direct_jk_product(dimension, dimension);
      const auto spin_count = unrestricted ? 2U : 1U;
      const auto scratch_bytes = direct_jk_product(
          direct_jk_product(matrix, plan->diagnostic.batch_size), spin_count * sizeof(double));
      direct_jk_canonical_density(plan, unrestricted, density, beta, 0,
                                  plan->diagnostic.batch_size);
      for (auto* output :
           {plan->canonical_coulomb, plan->canonical_exchange, plan->canonical_range_exchange})
        direct_jk_check(cudaMemsetAsync(output, 0, scratch_bytes, plan->stream));
      for (std::size_t item = 0; item < plan->diagnostic.batch_size; ++item) {
        const auto& offsets = plan->canonical_pair_offsets[item];
        for (unsigned first = 0; first < 7U; ++first)
          for (unsigned second = 0; second <= first; ++second) {
            launch_canonical_rsh_values_kernel(
                plan->stream, plan->canonical_batch, static_cast<std::int32_t>(item),
                first + second, plan->canonical_pairs,
                direct_jk_pair_rows(plan, second, offsets[first]), offsets[first],
                offsets[first + 1U] - offsets[first], offsets[second],
                offsets[second + 1U] - offsets[second], first == second, unrestricted,
                direct_exchange_range(correction.exchange), correction.exchange.omega,
                plan->screening_tolerance, plan->canonical_bounds, plan->canonical_density,
                plan->canonical_coulomb, plan->canonical_exchange, plan->canonical_range_exchange,
                plan->canonical_work_count);
            direct_jk_check(cudaGetLastError());
          }
      }
      direct_jk_canonical_output(plan, unrestricted, plan->canonical_coulomb, coulomb, nullptr);
      direct_jk_canonical_output(plan, unrestricted, plan->canonical_exchange, full_alpha_exchange,
                                 full_beta_exchange);
      direct_jk_canonical_output(plan, unrestricted, plan->canonical_range_exchange,
                                 range_alpha_exchange, range_beta_exchange);
    } else {
      direct_jk_check(enqueue_generated_rsh_values(
          *plan->generated_exchange, unrestricted, density, beta, coulomb, full_alpha_exchange,
          full_beta_exchange, range_alpha_exchange, range_beta_exchange,
          direct_exchange_range(correction.exchange), correction.exchange.omega));
    }

    for (const auto* output : {coulomb, full_alpha_exchange, full_beta_exchange})
      if (output) {
        launch_independent_jk_finite_kernel(plan->stream, output, elements, primary_error);
        direct_jk_check(cudaGetLastError());
      }
    for (const auto* output : {range_alpha_exchange, range_beta_exchange})
      if (output) {
        launch_independent_jk_finite_kernel(plan->stream, output, elements, range_error);
        direct_jk_check(cudaGetLastError());
      }
  });
}

struct CudaDirectGeometryLr {
  const CudaDirectJkPlan* owner{};
  DirectRysValueLaunch launch{};
  std::vector<void*> allocations;

  ~CudaDirectGeometryLr() {
    if (allocations.empty()) return;
    (void)cudaStreamSynchronize(launch.stream);
    for (auto* pointer : allocations) (void)runtime::resource_cuda_free(pointer);
  }

  template <class T>
  T* allocate(std::size_t count) {
    void* pointer{};
    direct_jk_check(runtime::resource_cuda_malloc(&pointer, direct_jk_product(count, sizeof(T))));
    try {
      allocations.push_back(pointer);
    } catch (...) {
      (void)runtime::resource_cuda_free(pointer);
      throw;
    }
    return static_cast<T*>(pointer);
  }

  template <class T>
  T* upload(std::span<const T> values) {
    auto* data = allocate<T>(values.size());
    DirectJkDownloadFence fence{launch.stream};
    direct_jk_check(cudaMemcpyAsync(data, values.data(), values.size_bytes(),
                                    cudaMemcpyHostToDevice, launch.stream));
    fence.complete();
    return data;
  }

  template <class T>
  std::vector<T> download(const T* data, std::size_t count) const {
    std::vector<T> values(count);
    DirectJkDownloadFence fence{launch.stream};
    direct_jk_check(cudaMemcpyAsync(values.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost,
                                    launch.stream));
    fence.complete();
    return values;
  }
};

generativeqc_status prepare_cuda_direct_geometry_lr(CudaDirectJkPlan* plan,
                                                    std::size_t maximum_bytes,
                                                    CudaDirectGeometryLr** output,
                                                    std::size_t& bytes, std::string& detail) {
  bytes = 0;
  return direct_jk_guard(plan, detail, [&] {
    direct_jk_require(output != nullptr && *output == nullptr, "invalid geometry LR lease output");
    if (!direct_rys_values_enabled_env() || !plan || !plan->canonical_cartesian ||
        !plan->canonical_pairs || plan->diagnostic.batch_size != 1 || !plan->generated_exchange ||
        !plan->generated_exchange->shared || plan->canonical_work_count || plan->resident_values ||
        plan->host_cache)
      return;
    const auto& shared = *plan->generated_exchange->shared;
    const auto& batch = shared.batch;
    const auto n = static_cast<std::size_t>(plan->canonical_batch.nbf);
    if (!shared.value_capability || !shared.topology || batch.direct_maximum_shell_angular > 2U ||
        n == 0 || n > 160 || n != static_cast<std::size_t>(batch.direct_nbf))
      return;
    const auto pairs = static_cast<std::size_t>(batch.total_shell_pairs);
    const auto shells = static_cast<std::size_t>(batch.total_shells);
    const auto required = n * n * sizeof(double) +
                          pairs * (sizeof(double) + sizeof(std::uint32_t)) +
                          sizeof(GeneratedShellPairStream) + sizeof(std::uint32_t);
    if (required > maximum_bytes) return;
    try {
      auto candidate = std::make_unique<CudaDirectGeometryLr>();
      candidate->owner = plan;
      auto& launch = candidate->launch;
      launch.stream = plan->stream;
      launch.batch = batch;
      launch.worker_blocks = shared.worker_blocks;
      launch.screening_tolerance = plan->screening_tolerance;
      launch.active = plan->canonical_active;
      launch.range_op = DirectCoulombRange::Long;
      launch.present_class_mask = shared.class_mask;
      launch.geometry_only = true;
      const auto original = candidate->download(plan->canonical_bounds, n * n);
      std::vector<double> bounds(n * n);
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j <= i; ++j)
          bounds[i * n + j] = bounds[j * n + i] = original[i * n + j];
      auto topology = candidate->download(shared.topology, 1).front();
      const auto starts = candidate->download(batch.shell_direct_ao_offsets, shells);
      const auto angular = candidate->download(batch.shell_angular, shells);
      const auto first = candidate->download(batch.shell_pair_first, pairs);
      const auto second = candidate->download(batch.shell_pair_second, pairs);
      constexpr auto pair_classes = detail::kDirectShellPairClassCount;
      const auto segments = candidate->download(topology.pair_class_offsets, 2 * pair_classes);
      auto order = candidate->download(topology.pair_order, pairs);
      std::vector<double> maxima(pairs);
      const auto width = [&](std::size_t shell) {
        return (angular[shell] + 1U) * (angular[shell] + 2U) / 2U;
      };
      for (std::size_t pair = 0; pair < pairs; ++pair) {
        const auto a = static_cast<std::size_t>(first[pair]),
                   b = static_cast<std::size_t>(second[pair]);
        direct_jk_require(a < shells && b < shells, "invalid geometry LR shell pair");
        const auto begin_a = static_cast<std::size_t>(starts[a]),
                   begin_b = static_cast<std::size_t>(starts[b]);
        const auto end_a = begin_a + width(a), end_b = begin_b + width(b);
        direct_jk_require(begin_a < end_a && end_a <= n && begin_b < end_b && end_b <= n,
                          "invalid geometry LR Cartesian shell extent");
        for (auto i = begin_a; i < end_a; ++i)
          for (auto j = begin_b; j < end_b; ++j)
            maxima[pair] = std::max(maxima[pair], bounds[i * n + j]);
      }
      direct_jk_require(std::ranges::all_of(order, [&](auto pair) { return pair < pairs; }),
                        "invalid geometry LR shell pair order");
      for (std::size_t cls = 0; cls < pair_classes; ++cls) {
        const auto first_pair = segments[2 * cls], last_pair = segments[2 * cls + 1];
        direct_jk_require(first_pair <= last_pair && last_pair <= pairs,
                          "invalid geometry LR shell class extent");
        std::stable_sort(order.begin() + first_pair, order.begin() + last_pair,
                         [&](auto a, auto b) { return maxima[a] > maxima[b]; });
      }
      // Both the shell tail and AO predicate are geometry-only. The shell
      // maxima are upper bounds over the same mirrored AO values.
      topology.pair_order = candidate->upload<std::uint32_t>(order);
      topology.shell_pair_bounds = candidate->upload<double>(maxima);
      topology.shell_pair_density_bounds = nullptr;
      topology.system_density_bounds = nullptr;
      topology.system_pair_density_bounds = nullptr;
      launch.class_heads = candidate->allocate<std::uint32_t>(1);
      launch.topology = candidate->upload<GeneratedShellPairStream>({&topology, 1});
      launch.schwarz_bounds = candidate->upload<double>(bounds);
      bytes = required;
      *output = candidate.release();
    } catch (const DirectJkFailure& error) {
      if (error.status != GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw;
      const auto pending = cudaGetLastError();
      if (pending != cudaErrorMemoryAllocation) direct_jk_check(pending);
    } catch (const std::bad_alloc&) {
      // An optional host or device metadata owner must not displace the
      // ordinary exact recurrence.
    }
  });
}

void destroy_cuda_direct_geometry_lr(CudaDirectGeometryLr* source) noexcept { delete source; }

generativeqc_status enqueue_cuda_direct_geometry_lr(const CudaDirectGeometryLr& source,
                                                    CudaDirectJkPlan* plan, FockBuildSpec spec,
                                                    const double* density, std::size_t elements,
                                                    double* exchange, int* numerical_error,
                                                    std::string& detail,
                                                    bool* executed_geometry_rys) {
  if (executed_geometry_rys) *executed_geometry_rys = false;
  if (source.owner != plan || spec.spin != FockSpin::Restricted || spec.coulomb.present ||
      !spec.exchange.present || spec.exchange.op != FockOperator::LongRange ||
      spec.exchange.approximation != FockApproximation::Exact || !(spec.exchange.omega > 0.0) ||
      !std::isfinite(spec.exchange.omega)) {
    detail = "geometry LR topology is incompatible with the active owner or radial operator";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  return enqueue_cuda_direct_jk_device_impl(
      plan, spec, density, nullptr, elements, nullptr, exchange, nullptr, numerical_error, false,
      nullptr, -1.0, nullptr, detail, nullptr, 0, false, false, false, false, -1.0, nullptr,
      direct_rys_values_enabled_env() ? &source.launch : nullptr, executed_geometry_rys);
}

generativeqc_status enqueue_cuda_direct_jk_device(
    CudaDirectJkPlan* plan, FockBuildSpec spec, const double* density, const double* beta,
    std::size_t elements, double* coulomb, double* alpha_exchange, double* beta_exchange,
    int* numerical_error, std::string& detail, std::uint64_t* census,
    const cuda_execution::MatrixLibraryResources* matrix_resources) {
  return enqueue_cuda_direct_jk_device_impl(plan, spec, density, beta, elements, coulomb,
                                            alpha_exchange, beta_exchange, numerical_error, false,
                                            nullptr, -1.0, census, detail, nullptr, 0, true, false,
                                            false, false, -1.0, matrix_resources);
}

generativeqc_status enqueue_cuda_direct_jk_proposal_device(CudaDirectJkPlan* plan,
                                                           FockBuildSpec spec,
                                                           const double* density,
                                                           std::size_t elements, double* coulomb,
                                                           double* exchange, int* numerical_error,
                                                           double screening, std::string& detail) {
  if (!plan || !std::isfinite(screening) || screening < plan->screening_tolerance) {
    detail = "invalid provisional J/K screening tolerance";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  // Optional density screening changes no immutable geometry/source identity.
  // Fail before touching outputs when a consumer cannot honor the override.
  if (spec.spin != FockSpin::Restricted || spec.derivative_order != 0 || !spec.coulomb.present ||
      spec.coulomb.op != FockOperator::FullRange || !plan->md_j.minimum_bounds ||
      (spec.exchange.present && (spec.exchange.op != FockOperator::FullRange ||
                                 !direct_jk_generated_exchange_value_available(*plan, spec)))) {
    detail = "provisional screening requires full-range MD-J and generated K";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return enqueue_cuda_direct_jk_device_impl(
      plan, spec, density, nullptr, elements, coulomb, exchange, nullptr, numerical_error, false,
      nullptr, -1.0, nullptr, detail, nullptr, 0, false, false, false, false, screening);
}

bool cuda_direct_jk_generated_coulomb_available(const CudaDirectJkPlan* plan,
                                                FockBuildSpec spec) noexcept {
  if (!plan || !spec.coulomb.present || spec.coulomb.op != FockOperator::FullRange ||
      spec.derivative_order != 0)
    return false;
  return direct_jk_generated_full_range_value_available(*plan) ||
         (!plan->generated_exchange && plan->generated_coulomb &&
          plan->generated_coulomb->value_capability);
}

bool cuda_direct_jk_value_census_available(const CudaDirectJkPlan* plan,
                                           FockBuildSpec spec) noexcept {
  if (!plan || !plan->canonical_pairs ||
      (spec.coulomb.present && spec.coulomb.op != FockOperator::FullRange))
    return false;
  if (direct_jk_resident_matches(plan, spec)) return true;
  const bool generated_j = direct_jk_generated_full_range_value_available(*plan) ||
                           (!plan->generated_exchange && plan->generated_coulomb &&
                            plan->generated_coulomb->value_capability);
  return (!spec.coulomb.present || !generated_j) &&
         (!spec.exchange.present || !direct_jk_generated_exchange_value_available(*plan, spec));
}

generativeqc_status prepare_cuda_direct_jk_resident_layout(CudaDirectJkPlan* plan,
                                                           std::string& detail) {
  if (!plan || !plan->canonical_pairs ||
      (plan->screening_tolerance > 0.0 && !plan->canonical_row_prefix)) {
    detail = "compact resident values require the prepared Schwarz rows";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  if (plan->screening_tolerance == 0.0 || !plan->resident_bucket_counts.empty())
    return GENERATIVEQC_STATUS_SUCCESS;
  return direct_jk_guard(plan, detail, [&] {
    std::vector<std::array<std::uint64_t, 28>> counts(plan->diagnostic.batch_size);
    DirectJkDownloadFence fence{plan->stream};
    const auto pairs = plan->canonical_pair_offsets.back()[7];
    for (std::size_t item = 0; item < counts.size(); ++item) {
      const auto& offsets = plan->canonical_pair_offsets[item];
      for (unsigned first = 0; first < 7U; ++first)
        for (unsigned second = 0; second <= first; ++second)
          if (offsets[first] != offsets[first + 1U])
            direct_jk_check(cudaMemcpyAsync(
                &counts[item][first * (first + 1U) / 2U + second],
                plan->canonical_row_prefix + second * pairs + offsets[first + 1U] - 1U,
                sizeof(std::uint64_t), cudaMemcpyDeviceToHost, plan->stream));
    }
    fence.complete();
    for (std::size_t item = 0; item < counts.size(); ++item) {
      const auto& offsets = plan->canonical_pair_offsets[item];
      for (unsigned first = 0; first < 7U; ++first)
        for (unsigned second = 0; second <= first; ++second)
          direct_jk_require(
              counts[item][first * (first + 1U) / 2U + second] <=
                  canonical_bucket_values(offsets[first + 1U] - offsets[first],
                                          offsets[second + 1U] - offsets[second], first == second),
              "invalid compact resident row extent");
    }
    const auto bytes = runtime::vector_bytes(counts);
    plan->resident_bucket_counts = std::move(counts);
    plan->diagnostic.host_bytes += bytes;
    plan->diagnostic.host_preparation_bytes += bytes;
  });
}

std::size_t cuda_direct_jk_resident_value_bytes(const CudaDirectJkPlan* plan) {
  if (!plan || !plan->canonical_pairs ||
      (plan->screening_tolerance > 0.0 && plan->resident_bucket_counts.empty()))
    return 0;
  std::size_t count = 0;
  for (std::size_t item = 0; item < plan->diagnostic.batch_size; ++item)
    for (unsigned first = 0; first < 7U; ++first)
      for (unsigned second = 0; second <= first; ++second)
        count = direct_jk_sum(count, direct_jk_resident_bucket_count(plan, item, first, second));
  return direct_jk_product(count, sizeof(double));
}

generativeqc_status prepare_cuda_direct_jk_resident_values(
    CudaDirectJkPlan* plan, std::size_t maximum_bytes, std::string& detail,
    std::span<const double> certified_norms) {
  const auto layout = prepare_cuda_direct_jk_resident_layout(plan, detail);
  if (layout != GENERATIVEQC_STATUS_SUCCESS) return layout;
  return direct_jk_guard(plan, detail, [&] {
    const auto required = cuda_direct_jk_resident_value_bytes(plan);
    if (!required || required > maximum_bytes) throw std::bad_alloc();
    int current = -1;
    direct_jk_check(cudaGetDevice(&current));
    direct_jk_require(current == plan->device_id, "resident Direct source device mismatch");
    direct_jk_require(!plan->resident_mixed_values, "resident Direct precision is immutable");
    if (plan->resident_values) {
      direct_jk_require(plan->resident_bucket_mask == (1U << 28) - 1 &&
                            plan->resident_operator == FockOperator::FullRange,
                        "resident Direct selection is immutable");
      return;
    }
    const auto total = direct_jk_sum(plan->device_bytes, required);
    const auto diagnostic_total = direct_jk_sum(plan->diagnostic.device_bytes, required);
    struct Lease {
      cudaStream_t stream;
      double *values{}, *certificate{};
      ~Lease() {
        if (values || certificate) {
          (void)cudaStreamSynchronize(stream);
          if (certificate) (void)runtime::resource_cuda_free(certificate);
          if (values) (void)runtime::resource_cuda_free(values);
        }
      }
    } lease{plan->stream};
    const double* bounds = plan->canonical_bounds;
    double screening = plan->screening_tolerance;
    std::size_t omitted{};
    if (!certified_norms.empty()) {
      const auto order = plan->diagnostic.nbf;
      direct_jk_require(
          certified_norms.size() == direct_jk_product(order, order) &&
              std::all_of(certified_norms.begin(), certified_norms.end(),
                          [](double norm) { return norm >= 0 && std::isfinite(norm); }),
          "invalid dense Coulomb response omission certificate");
      const auto certificate_bytes = certified_norms.size_bytes();
      const auto pairs = canonical_bucket_values(order, order, true);
      // An unscreened sorted source is only a permutation. Verify that its
      // row prefix still describes the full canonical inventory.
      const bool complete =
          required / sizeof(double) == canonical_bucket_values(pairs, pairs, true);
      if (plan->diagnostic.batch_size == 1 && plan->canonical_cartesian &&
          !plan->canonical_transform && complete && !screening &&
          std::cmp_equal(plan->canonical_batch.nbf, order) &&
          certificate_bytes <= maximum_bytes - required) {
        const auto allocated = runtime::resource_cuda_malloc(
            reinterpret_cast<void**>(&lease.certificate), certificate_bytes);
        if (allocated == cudaErrorMemoryAllocation)
          (void)cudaGetLastError();
        else
          direct_jk_check(allocated);
      }
      if (lease.certificate) {
        bounds = lease.certificate;
        screening = direct_response_zero_bound(order);
        direct_jk_check(cudaMemcpyAsync(lease.certificate, certified_norms.data(),
                                        certified_norms.size_bytes(), cudaMemcpyHostToDevice,
                                        plan->stream));
        // Count the same FP64 product predicate used by the producer. The
        // complete layout contains each lower-triangle pair product once;
        // sorting pair norms makes the count O(P log P), not O(P²).
        std::vector<double> ordered_norms;
        try {
          ordered_norms.reserve(pairs);
        } catch (const std::bad_alloc&) {
          bounds = plan->canonical_bounds;
          screening = plan->screening_tolerance;
        }
        if (screening) {
          for (std::size_t row = 0; row < order; ++row)
            for (std::size_t column = 0; column <= row; ++column)
              ordered_norms.push_back(certified_norms[row * order + column]);
          std::sort(ordered_norms.begin(), ordered_norms.end());
          for (auto pair = ordered_norms.begin(); pair != ordered_norms.end(); ++pair) {
            const auto first_kept =
                std::partition_point(ordered_norms.begin(), pair + 1,
                                     [&](double other) { return *pair * other < screening; });
            omitted += first_kept - ordered_norms.begin();
          }
        }
      }
    }
    const auto allocation =
        runtime::resource_cuda_malloc(reinterpret_cast<void**>(&lease.values), required);
    if (allocation == cudaErrorMemoryAllocation) {
      // Optional allocation refusal must not leave a sticky OOM for a later
      // exact fallback launch; unrelated CUDA faults must still propagate.
      const auto pending = cudaGetLastError();
      if (pending != cudaErrorMemoryAllocation) direct_jk_check(pending);
    }
    direct_jk_check(allocation);
    // This dense lease keeps even skipped slots so replay and pair reordering
    // share their exact original inventory. The producer need not write them.
    if (lease.certificate && bounds == lease.certificate)
      direct_jk_check(cudaMemsetAsync(lease.values, 0, required, plan->stream));
    direct_jk_check(cudaMemsetAsync(plan->numerical_failure, 0, sizeof(int), plan->stream));
    std::size_t value_offset = 0;
    plan->diagnostic.resident_values_submitted = 0;
    plan->diagnostic.resident_values_completed = 0;
    for (std::size_t item = 0; item < plan->diagnostic.batch_size; ++item) {
      const auto& offsets = plan->canonical_pair_offsets[item];
      for (unsigned first = 0; first < 7U; ++first)
        for (unsigned second = 0; second <= first; ++second) {
          launch_canonical_jk_kernel(
              plan->stream, plan->canonical_batch, plan->canonical_cartesian,
              static_cast<std::int32_t>(item), first + second, plan->canonical_pairs,
              direct_jk_pair_rows(plan, second, offsets[first]), offsets[first],
              offsets[first + 1U] - offsets[first], offsets[second],
              offsets[second + 1U] - offsets[second], first == second, false, true, false,
              DirectCoulombRange::Full, 0.0, screening, bounds, nullptr, nullptr, nullptr, nullptr,
              lease.values + value_offset, nullptr, nullptr,
              direct_jk_resident_bucket_count(plan, item, first, second));
          direct_jk_check(cudaGetLastError());
          value_offset += direct_jk_resident_bucket_count(plan, item, first, second);
          plan->diagnostic.resident_values_submitted = value_offset;
        }
    }
    direct_jk_require(value_offset == required / sizeof(double), "resident Direct inventory drift");
    launch_independent_jk_finite_kernel(plan->stream, lease.values, value_offset,
                                        plan->numerical_failure);
    direct_jk_check(cudaGetLastError());
    int failure = 0;
    DirectJkDownloadFence fence{plan->stream};
    direct_jk_check(cudaMemcpyAsync(&failure, plan->numerical_failure, sizeof(int),
                                    cudaMemcpyDeviceToHost, plan->stream));
    fence.complete();
    direct_jk_require(omitted <= value_offset, "certified Coulomb response source inventory drift");
    plan->diagnostic.resident_values_completed = value_offset - omitted;
    if (failure)
      throw DirectJkFailure{GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                            "nonfinite resident Direct source values"};
    const auto old_capacity = plan->allocations.capacity();
    plan->allocations.push_back(lease.values);
    plan->resident_values = lease.values;
    plan->resident_value_count = value_offset;
    lease.values = nullptr;
    plan->device_bytes = total;
    plan->diagnostic.device_bytes = diagnostic_total;
    plan->diagnostic.resident_value_count = value_offset;
    plan->diagnostic.resident_value_bytes = required;
    const auto host_growth = (plan->allocations.capacity() - old_capacity) * sizeof(void*);
    plan->diagnostic.host_bytes += host_growth;
    plan->diagnostic.host_preparation_bytes += host_growth;
  });
}

namespace {
struct ResponsePairLayout {
  std::size_t order{}, pairs{}, stride{}, values{}, bytes{}, products{};
};

ResponsePairLayout response_pair_layout(const CudaDirectJkPlan* plan, bool include_exchange,
                                        std::size_t max_bytes, std::size_t max_products) noexcept {
  if (!plan || !plan->canonical_pairs || plan->diagnostic.batch_size != 1 ||
      plan->screening_tolerance != 0.0 || plan->canonical_batch.nbf <= 0)
    return {};
  using runtime::checked_multiply;
  ResponsePairLayout layout;
  layout.order = plan->canonical_batch.nbf;
  std::size_t twice_pairs{}, square{}, twice_values{};
  if (!checked_multiply(layout.order, layout.order + 1, twice_pairs)) return {};
  layout.pairs = twice_pairs / 2;
  // The symmetric K writer uses one grid.y entry per output pair.
  if (include_exchange && layout.pairs > cuda_execution::exchange_pair_grid_y_limit) return {};
  layout.stride = (layout.pairs + 31) / 32 * 32;
  if (!checked_multiply(layout.pairs, layout.pairs, square) ||
      !checked_multiply(square, include_exchange ? 3 : 1, layout.products) ||
      layout.products > max_products ||
      !checked_multiply(layout.pairs, layout.pairs + 1, twice_values) ||
      !checked_multiply(layout.pairs, layout.stride, square) ||
      !checked_multiply(square, sizeof(double) * (include_exchange ? 2 : 1), layout.bytes) ||
      layout.bytes > max_bytes)
    return {};
  layout.values = twice_values / 2;
  return layout;
}
}  // namespace

std::size_t cuda_direct_jk_response_pair_order(const CudaDirectJkPlan* plan, bool include_exchange,
                                               std::size_t max_bytes,
                                               std::size_t max_products) noexcept {
  const auto layout = response_pair_layout(plan, include_exchange, max_bytes, max_products);
  return layout.order && layout.values <= (max_bytes - layout.bytes) / sizeof(double) ? layout.order
                                                                                      : 0;
}

generativeqc_status prepare_cuda_direct_jk_response_pairs(
    CudaDirectJkPlan* plan, bool include_exchange, std::size_t maximum_bytes,
    std::size_t maximum_products, std::size_t& bytes, std::size_t& product_bound,
    std::string& detail) {
  bytes = product_bound = 0;
  detail.clear();
  if (!plan || !plan->resident_values || plan->resident_coulomb_pairs ||
      plan->resident_operator != FockOperator::FullRange || plan->resident_omega != 0.0 ||
      plan->resident_bucket_mask != (1U << 28) - 1 || !plan->resident_bucket_offsets.empty())
    return GENERATIVEQC_STATUS_SUCCESS;
  return direct_jk_guard(plan, detail, [&] {
    const auto layout =
        response_pair_layout(plan, include_exchange, maximum_bytes, maximum_products);
    if (!layout.order) return;
    const auto stride = layout.stride, required = layout.bytes;
    direct_jk_require(plan->resident_value_count == layout.values,
                      "response pair layout requires a complete canonical source");
    const auto total = direct_jk_sum(plan->device_bytes, required);
    const auto diagnostic_total = direct_jk_sum(plan->diagnostic.device_bytes, required);
    struct PairLease {
      cudaStream_t stream;
      double* data{};
      ~PairLease() {
        if (!data) return;
        (void)cudaStreamSynchronize(stream);
        (void)runtime::resource_cuda_free(data);
      }
    } lease{plan->stream};
    const auto allocated =
        runtime::resource_cuda_malloc(reinterpret_cast<void**>(&lease.data), required);
    if (allocated == cudaErrorMemoryAllocation) {
      const auto pending = cudaGetLastError();
      if (pending != cudaErrorMemoryAllocation) direct_jk_check(pending);
    }
    direct_jk_check(allocated);
    std::size_t value_offset = 0;
    const auto& offsets = plan->canonical_pair_offsets[0];
    for (unsigned first = 0; first < 7; ++first)
      for (unsigned second = 0; second <= first; ++second) {
        const auto count = direct_jk_resident_bucket_count(plan, 0, first, second);
        launch_store_coulomb_pair_rows(
            plan->stream, plan->canonical_pairs, direct_jk_pair_rows(plan, second, offsets[first]),
            offsets[first], offsets[first + 1] - offsets[first], offsets[second],
            offsets[second + 1] - offsets[second], first == second, count,
            plan->resident_values + value_offset, lease.data, stride);
        direct_jk_check(cudaGetLastError());
        value_offset += count;
      }
    direct_jk_require(value_offset == plan->resident_value_count,
                      "Coulomb pair layout did not consume the full canonical source");
    auto* exchange = include_exchange ? lease.data + layout.pairs * stride : nullptr;
    if (exchange)
      direct_jk_check(
          prepare_exchange_pair_rows(plan->stream, lease.data, exchange, stride, layout.order));
    direct_jk_check(cudaStreamSynchronize(plan->stream));
    const auto old_capacity = plan->allocations.capacity();
    plan->allocations.push_back(lease.data);
    plan->resident_coulomb_pairs = lease.data;
    plan->resident_exchange_pairs = exchange;
    plan->resident_pair_stride = stride;
    lease.data = nullptr;
    plan->device_bytes = total;
    plan->diagnostic.device_bytes = diagnostic_total;
    const auto host_growth = (plan->allocations.capacity() - old_capacity) * sizeof(void*);
    plan->diagnostic.host_bytes += host_growth;
    plan->diagnostic.host_preparation_bytes += host_growth;
    bytes = required;
    product_bound = layout.products;
  });
}

generativeqc_status prepare_cuda_direct_jk_windowed_response_rows(
    CudaDirectJkPlan* plan, std::size_t maximum_bytes, std::size_t maximum_products,
    std::span<const double> certified_norms, std::size_t& bytes, std::size_t& product_bound,
    std::string& detail) {
  bytes = product_bound = 0;
  detail.clear();
  if (!plan || plan->resident_values || plan->resident_mixed_values ||
      plan->resident_coulomb_pairs || plan->diagnostic.batch_size != 1 ||
      !plan->canonical_cartesian || plan->canonical_transform || plan->screening_tolerance != 0 ||
      certified_norms.empty())
    return GENERATIVEQC_STATUS_SUCCESS;
  DirectResponseRowCapacity capacity;
  const auto order = plan->diagnostic.nbf;
  if (!direct_response_row_capacity(order, maximum_bytes, maximum_products, capacity) ||
      !std::cmp_equal(plan->canonical_batch.nbf, order) ||
      cuda_direct_jk_resident_value_bytes(plan) != capacity.canonical_values * sizeof(double))
    return GENERATIVEQC_STATUS_SUCCESS;
  return direct_jk_guard(plan, detail, [&] {
    int device = -1;
    direct_jk_check(cudaGetDevice(&device));
    direct_jk_require(device == plan->device_id, "windowed Direct response device mismatch");
    direct_jk_require(certified_norms.size_bytes() == capacity.certificate_bytes &&
                          std::all_of(certified_norms.begin(), certified_norms.end(),
                                      [](double norm) { return norm >= 0 && std::isfinite(norm); }),
                      "invalid windowed Coulomb response omission certificate");
    const auto threshold = direct_response_zero_bound(order);
    std::vector<double> ordered_norms;
    ordered_norms.reserve(capacity.pairs);
    for (std::size_t row = 0; row < order; ++row)
      for (std::size_t column = 0; column <= row; ++column)
        ordered_norms.push_back(certified_norms[row * order + column]);
    std::sort(ordered_norms.begin(), ordered_norms.end());
    std::size_t omitted{};
    for (auto pair = ordered_norms.begin(); pair != ordered_norms.end(); ++pair)
      omitted += std::partition_point(ordered_norms.begin(), pair + 1,
                                      [&](double other) { return *pair * other < threshold; }) -
                 ordered_norms.begin();
    struct Lease {
      cudaStream_t stream;
      double *rows{}, *window{}, *certificate{};
      ~Lease() {
        if (rows || window || certificate) (void)cudaStreamSynchronize(stream);
        for (auto* data : {rows, window, certificate})
          if (data) (void)runtime::resource_cuda_free(data);
      }
    } lease{plan->stream};
    auto allocate = [](double*& pointer, std::size_t size) {
      const auto error = runtime::resource_cuda_malloc(reinterpret_cast<void**>(&pointer), size);
      if (error == cudaErrorMemoryAllocation) {
        const auto pending = cudaGetLastError();
        if (pending != cudaErrorMemoryAllocation) direct_jk_check(pending);
      }
      direct_jk_check(error);
    };
    allocate(lease.rows, capacity.row_bytes);
    allocate(lease.window, capacity.window_values * sizeof(double));
    allocate(lease.certificate, capacity.certificate_bytes);
    const auto total_bytes = direct_jk_sum(plan->device_bytes, capacity.row_bytes);
    const auto diagnostic_bytes = direct_jk_sum(plan->diagnostic.device_bytes, capacity.row_bytes);
    direct_jk_check(cudaMemcpyAsync(lease.certificate, certified_norms.data(),
                                    capacity.certificate_bytes, cudaMemcpyHostToDevice,
                                    plan->stream));
    direct_jk_check(cudaMemsetAsync(plan->numerical_failure, 0, sizeof(int), plan->stream));
    const auto& offsets = plan->canonical_pair_offsets[0];
    std::size_t submitted{};
    for (unsigned first = 0; first < 7; ++first)
      for (unsigned second = 0; second <= first; ++second) {
        const auto first_count = offsets[first + 1] - offsets[first];
        const auto second_count = offsets[second + 1] - offsets[second];
        const auto rows = direct_jk_pair_rows(plan, second, offsets[first]);
        const auto work = direct_jk_resident_bucket_count(plan, 0, first, second);
        for (std::size_t begin = 0; begin < work;) {
          const auto count = std::min(work - begin, capacity.window_values);
          // Certified omissions leave their tile-local entries untouched.
          direct_jk_check(cudaMemsetAsync(lease.window, 0, count * sizeof(double), plan->stream));
          launch_canonical_jk_kernel(
              plan->stream, plan->canonical_batch, true, 0, first + second, plan->canonical_pairs,
              rows, offsets[first], first_count, offsets[second], second_count, first == second,
              false, true, false, DirectCoulombRange::Full, 0, threshold, lease.certificate,
              nullptr, nullptr, nullptr, nullptr, lease.window, nullptr, nullptr, count, begin);
          direct_jk_check(cudaGetLastError());
          launch_independent_jk_finite_kernel(plan->stream, lease.window, count,
                                              plan->numerical_failure);
          launch_store_coulomb_pair_rows(plan->stream, plan->canonical_pairs, rows, offsets[first],
                                         first_count, offsets[second], second_count,
                                         first == second, count, lease.window, lease.rows,
                                         capacity.stride, begin);
          direct_jk_check(cudaGetLastError());
          begin += count;
          submitted += count;
        }
        if (work) direct_jk_check(cudaStreamSynchronize(plan->stream));
      }
    int failure{};
    DirectJkDownloadFence fence{plan->stream};
    direct_jk_check(cudaMemcpyAsync(&failure, plan->numerical_failure, sizeof(int),
                                    cudaMemcpyDeviceToHost, plan->stream));
    fence.complete();
    direct_jk_require(submitted == capacity.canonical_values && omitted <= submitted,
                      "windowed Coulomb response source inventory drift");
    if (failure)
      throw DirectJkFailure{GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                            "nonfinite windowed Coulomb response values"};
    direct_jk_check(runtime::resource_cuda_free(lease.window));
    lease.window = nullptr;
    direct_jk_check(runtime::resource_cuda_free(lease.certificate));
    lease.certificate = nullptr;
    const auto old_capacity = plan->allocations.capacity();
    plan->allocations.push_back(lease.rows);
    const auto host_growth = (plan->allocations.capacity() - old_capacity) * sizeof(void*);
    plan->diagnostic.host_bytes += host_growth;
    plan->diagnostic.host_preparation_bytes += host_growth;
    plan->resident_coulomb_pairs = std::exchange(lease.rows, nullptr);
    plan->resident_pair_stride = capacity.stride;
    plan->device_bytes = total_bytes;
    plan->diagnostic.device_bytes = diagnostic_bytes;
    plan->diagnostic.resident_values_submitted = submitted;
    plan->diagnostic.resident_values_completed = submitted - omitted;
    bytes = capacity.row_bytes;
    product_bound = capacity.products;
  });
}

CudaDirectResponseRows cuda_direct_response_rows(const CudaDirectJkPlan* plan,
                                                 cudaStream_t stream) noexcept {
  if (!plan || plan->stream != stream || !plan->resident_coulomb_pairs) return {};
  return {plan->resident_coulomb_pairs, plan->resident_exchange_pairs, plan->canonical_transform,
          static_cast<std::size_t>(plan->canonical_batch.nbf), plan->resident_pair_stride};
}

generativeqc_status retire_cuda_direct_jk_response_values(CudaDirectJkPlan* plan,
                                                          std::string& detail) {
  return direct_jk_guard(plan, detail, [&] {
    direct_jk_require(plan && plan->resident_coulomb_pairs && !plan->resident_exchange_pairs &&
                          plan->resident_values,
                      "retiring resident Direct values requires a complete Coulomb row lease");
    const auto allocation =
        std::find(plan->allocations.begin(), plan->allocations.end(), plan->resident_values);
    const auto bytes = plan->diagnostic.resident_value_bytes;
    direct_jk_require(allocation != plan->allocations.end() && bytes &&
                          bytes <= plan->device_bytes && bytes <= plan->diagnostic.device_bytes,
                      "resident Direct value allocation accounting drift");
    // Row publication fenced on this stream. Do not change either ledger or
    // destructor ownership unless the physical release succeeds.
    direct_jk_check(runtime::resource_cuda_free(*allocation));
    plan->allocations.erase(allocation);
    plan->resident_values = nullptr;
    plan->resident_value_count = 0;
    plan->diagnostic.resident_value_count = 0;
    plan->diagnostic.resident_value_bytes = 0;
    plan->device_bytes -= bytes;
    plan->diagnostic.device_bytes -= bytes;
  });
}

cudaError_t enqueue_cuda_direct_jk_response_pairs(CudaDirectJkPlan* plan, const double* density,
                                                  double* coulomb, double* exchange) noexcept {
  if (!plan || !plan->resident_coulomb_pairs || plan->canonical_transform || !density || !coulomb ||
      static_cast<bool>(plan->resident_exchange_pairs) != static_cast<bool>(exchange))
    return cudaErrorInvalidValue;
  if (exchange)
    return enqueue_hybrid_pair_rows(plan->stream, plan->resident_coulomb_pairs,
                                    plan->resident_exchange_pairs, plan->resident_pair_stride,
                                    plan->diagnostic.nbf, density, plan->canonical_density, coulomb,
                                    exchange);
  launch_coulomb_pair_action(plan->stream, plan->resident_coulomb_pairs, plan->resident_pair_stride,
                             plan->diagnostic.nbf, density, plan->canonical_density, coulomb);
  return cudaGetLastError();
}

generativeqc_status prepare_cuda_direct_jk_mixed_resident_values(
    CudaDirectJkPlan* plan, std::size_t maximum_bytes, std::string& detail,
    FockOperator source_operator, double omega, std::uint32_t bucket_mask) {
  if (!plan || !bucket_mask || bucket_mask >= (1U << 28) || !std::isfinite(omega) || omega < 0.0 ||
      (source_operator != FockOperator::FullRange && source_operator != FockOperator::ShortRange &&
       source_operator != FockOperator::LongRange) ||
      (source_operator == FockOperator::FullRange && omega != 0.0)) {
    detail = "invalid mixed resident source identity";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const auto layout = prepare_cuda_direct_jk_resident_layout(plan, detail);
  if (layout != GENERATIVEQC_STATUS_SUCCESS) return layout;
  return direct_jk_guard(plan, detail, [&] {
    // The through-d source has no density-dependent pruning. Its
    // precision is immutable even if a later consumer asks for strict J/K.
    direct_jk_require(!plan->resident_values, "resident Direct precision is immutable");
    for (const auto& offsets : plan->canonical_pair_offsets)
      if (offsets[5] != offsets[7])
        throw DirectJkFailure{GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                              "mixed resident Direct source supports through-d shells"};
    const auto required = cuda_direct_jk_selected_resident_value_bytes(plan, bucket_mask) /
                          sizeof(double) * sizeof(float);
    if (!required || required > maximum_bytes) throw std::bad_alloc();
    int current = -1;
    direct_jk_check(cudaGetDevice(&current));
    direct_jk_require(current == plan->device_id, "mixed resident Direct source device mismatch");
    if (plan->resident_mixed_values) {
      direct_jk_require(plan->resident_operator == source_operator &&
                            plan->resident_omega == omega &&
                            plan->resident_bucket_mask == bucket_mask,
                        "resident Direct selection is immutable");
      return;
    }
    const auto total = direct_jk_sum(plan->device_bytes, required);
    const auto diagnostic_total = direct_jk_sum(plan->diagnostic.device_bytes, required);
    std::vector<std::array<std::size_t, 28>> bucket_offsets(plan->diagnostic.batch_size);
    for (auto& offsets : bucket_offsets) offsets.fill(std::numeric_limits<std::size_t>::max());
    struct Lease {
      cudaStream_t stream;
      float* values{};
      ~Lease() {
        if (values) {
          (void)cudaStreamSynchronize(stream);
          (void)runtime::resource_cuda_free(values);
        }
      }
    } lease{plan->stream};
    const auto allocation =
        runtime::resource_cuda_malloc(reinterpret_cast<void**>(&lease.values), required);
    if (allocation == cudaErrorMemoryAllocation) {
      const auto pending = cudaGetLastError();
      if (pending != cudaErrorMemoryAllocation) direct_jk_check(pending);
    }
    direct_jk_check(allocation);
    direct_jk_check(cudaMemsetAsync(plan->numerical_failure, 0, sizeof(int), plan->stream));
    std::size_t value_offset = 0;
    plan->diagnostic.resident_values_submitted = 0;
    plan->diagnostic.resident_values_completed = 0;
    for (std::size_t item = 0; item < plan->diagnostic.batch_size; ++item) {
      const auto& offsets = plan->canonical_pair_offsets[item];
      for (unsigned first = 0; first < 7U; ++first)
        for (unsigned second = 0; second <= first; ++second) {
          const auto bucket = first * (first + 1U) / 2U + second;
          if (!(bucket_mask & (1U << bucket))) continue;
          const auto count = direct_jk_resident_bucket_count(plan, item, first, second);
          if (!count) continue;
          bucket_offsets[item][bucket] = value_offset;
          launch_canonical_mixed_resident_values_kernel(
              plan->stream, plan->canonical_batch, plan->canonical_cartesian,
              static_cast<std::int32_t>(item), first + second, plan->canonical_pairs,
              direct_jk_pair_rows(plan, second, offsets[first]), offsets[first],
              offsets[first + 1U] - offsets[first], offsets[second],
              offsets[second + 1U] - offsets[second], first == second, plan->screening_tolerance,
              plan->canonical_bounds, lease.values + value_offset, count,
              source_operator == FockOperator::FullRange   ? DirectCoulombRange::Full
              : source_operator == FockOperator::LongRange ? DirectCoulombRange::Long
                                                           : DirectCoulombRange::Short,
              omega);
          direct_jk_check(cudaGetLastError());
          value_offset += count;
          plan->diagnostic.resident_values_submitted = value_offset;
        }
    }
    direct_jk_require(value_offset == required / sizeof(float), "mixed resident inventory drift");
    launch_independent_jk_mixed_finite_kernel(plan->stream, lease.values, value_offset,
                                              plan->numerical_failure);
    direct_jk_check(cudaGetLastError());
    int failure = 0;
    DirectJkDownloadFence fence{plan->stream};
    direct_jk_check(cudaMemcpyAsync(&failure, plan->numerical_failure, sizeof(int),
                                    cudaMemcpyDeviceToHost, plan->stream));
    fence.complete();
    plan->diagnostic.resident_values_completed = value_offset;
    if (failure)
      throw DirectJkFailure{GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                            "nonfinite mixed resident Direct source values"};
    const auto old_capacity = plan->allocations.capacity();
    plan->allocations.push_back(lease.values);
    plan->resident_bucket_offsets = std::move(bucket_offsets);
    plan->resident_bucket_mask = bucket_mask;
    plan->resident_operator = source_operator;
    plan->resident_omega = omega;
    plan->resident_mixed_values = lease.values;
    plan->resident_value_count = value_offset;
    lease.values = nullptr;
    plan->device_bytes = total;
    plan->diagnostic.device_bytes = diagnostic_total;
    plan->diagnostic.resident_value_count = value_offset;
    plan->diagnostic.resident_value_bytes = required;
    const auto host_growth = (plan->allocations.capacity() - old_capacity) * sizeof(void*) +
                             runtime::vector_capacities(plan->resident_bucket_offsets);
    plan->diagnostic.host_bytes += host_growth;
    plan->diagnostic.host_preparation_bytes += host_growth;
  });
}

std::size_t cuda_direct_jk_selected_resident_value_bytes(const CudaDirectJkPlan* plan,
                                                         std::uint32_t bucket_mask) {
  direct_jk_require(bucket_mask < (1U << 28), "invalid resident Direct bucket mask");
  if (!plan || !plan->canonical_pairs ||
      (plan->screening_tolerance > 0.0 && plan->resident_bucket_counts.empty()))
    return 0;
  std::size_t count = 0;
  for (std::size_t item = 0; item < plan->diagnostic.batch_size; ++item)
    for (unsigned first = 0; first < 7U; ++first)
      for (unsigned second = 0; second <= first; ++second)
        if (bucket_mask & (1U << (first * (first + 1U) / 2U + second)))
          count = direct_jk_sum(count, direct_jk_resident_bucket_count(plan, item, first, second));
  return direct_jk_product(count, sizeof(double));
}

static generativeqc_status prepare_cuda_direct_jk_range_resident_values_impl(
    CudaDirectJkPlan* plan, std::size_t maximum_bytes, std::uint32_t bucket_mask,
    FockOperator source_operator, double omega, std::string& detail, double full_scale,
    bool composite_producer = false, bool require_shared_lr_population = false) {
  if ((source_operator != FockOperator::FullRange && source_operator != FockOperator::ShortRange &&
       source_operator != FockOperator::LongRange) ||
      !std::isfinite(omega) || omega < 0.0 ||
      (source_operator == FockOperator::FullRange && omega != 0.0)) {
    detail = "invalid resident radial operator";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (bucket_mask >= (1U << 28) || !std::isfinite(full_scale) ||
      (require_shared_lr_population && (source_operator != FockOperator::LongRange ||
                                        full_scale != 0.0 || bucket_mask != (1U << 28) - 1)) ||
      (composite_producer && (full_scale == 0.0 || source_operator != FockOperator::LongRange ||
                              bucket_mask != (1U << 28) - 1))) {
    detail = "invalid resident Direct bucket mask";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (full_scale == 0.0 && bucket_mask == (1U << 28) - 1 &&
      source_operator == FockOperator::FullRange)
    return prepare_cuda_direct_jk_resident_values(plan, maximum_bytes, detail);
  const auto preparation = prepare_cuda_direct_jk_resident_layout(plan, detail);
  if (preparation != GENERATIVEQC_STATUS_SUCCESS) return preparation;
  return direct_jk_guard(plan, detail, [&] {
    int current = -1;
    direct_jk_check(cudaGetDevice(&current));
    direct_jk_require(current == plan->device_id, "resident Direct source device mismatch");
    direct_jk_require(!plan->resident_mixed_values, "resident Direct precision is immutable");
    if (composite_producer)
      direct_jk_require(!plan->resident_values && plan->canonical_cartesian && !plan->host_cache,
                        "composite source requires an unpublished complete Cartesian LR lease");
    if (plan->resident_values && full_scale == 0.0) {
      direct_jk_require(
          plan->resident_bucket_mask == bucket_mask && plan->resident_operator == source_operator &&
              plan->resident_omega == omega && plan->resident_full_exchange_scale == 0.0,
          "resident Direct selection is immutable");
      if (plan->diagnostic.resident_value_bytes > maximum_bytes) throw std::bad_alloc();
      return;
    }
    const auto required = cuda_direct_jk_selected_resident_value_bytes(plan, bucket_mask);
    if (!required) return;
    if (required > maximum_bytes) throw std::bad_alloc();
    // Refuse shared-only erf population before allocating GPU values or launching
    // component kernels when no eligible shared angular bucket is populated.
    if (require_shared_lr_population) {
      bool has_shared_bucket = false;
      for (std::size_t item = 0; item < plan->diagnostic.batch_size && !has_shared_bucket; ++item)
        for (unsigned first = 0; first < 7U && !has_shared_bucket; ++first)
          for (unsigned second = 0; second <= first && !has_shared_bucket; ++second)
            if (first + second >= 3 && first + second <= 9 &&
                direct_jk_resident_bucket_count(plan, item, first, second) > 0)
              has_shared_bucket = true;
      if (!has_shared_bucket)
        throw DirectJkFailure{GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                              "shared erf population has no eligible angular bucket"};
    }
    if (full_scale != 0.0 && !composite_producer)
      direct_jk_require(plan->resident_values &&
                            plan->resident_operator == FockOperator::LongRange &&
                            plan->resident_bucket_mask == bucket_mask &&
                            plan->diagnostic.resident_value_bytes == required &&
                            plan->resident_full_exchange_scale == 0.0 && !plan->host_cache,
                        "combined exchange requires an unused complete GPU LR source");
    const auto total = direct_jk_sum(plan->device_bytes, required);
    const auto diagnostic_total = direct_jk_sum(plan->diagnostic.device_bytes, required);
    std::vector<std::array<std::size_t, 28>> layout(plan->diagnostic.batch_size);
    for (auto& offsets : layout) offsets.fill(std::numeric_limits<std::size_t>::max());
    struct Lease {
      cudaStream_t stream;
      double* values{};
      std::int32_t* inverse{};
      ~Lease() {
        if (values || inverse) {
          (void)cudaStreamSynchronize(stream);
          if (values) (void)runtime::resource_cuda_free(values);
          if (inverse) (void)runtime::resource_cuda_free(inverse);
        }
      }
    } lease{plan->stream};
    const auto allocation =
        runtime::resource_cuda_malloc(reinterpret_cast<void**>(&lease.values), required);
    if (allocation == cudaErrorMemoryAllocation) {
      const auto pending = cudaGetLastError();
      if (pending != cudaErrorMemoryAllocation) direct_jk_check(pending);
    }
    direct_jk_check(allocation);
    const auto inverse_elements =
        direct_jk_product(direct_jk_product(plan->diagnostic.batch_size, plan->canonical_batch.nbf),
                          plan->canonical_batch.nbf);
    const auto inverse_bytes = direct_jk_product(inverse_elements, sizeof(std::int32_t));
    const auto* component_source = std::getenv("GENERATIVEQC_DIRECT_RESIDENT_COMPONENT_SOURCE");
    if (plan->materialized_pair_order && plan->canonical_cartesian && plan->canonical_pair_order &&
        plan->canonical_row_prefix &&
        !(component_source && std::string_view(component_source) == "1") &&
        inverse_bytes <= maximum_bytes - required) {
      const auto inverse_allocation =
          runtime::resource_cuda_malloc(reinterpret_cast<void**>(&lease.inverse), inverse_bytes);
      if (inverse_allocation == cudaErrorMemoryAllocation) {
        lease.inverse = nullptr;
        const auto pending = cudaGetLastError();
        if (pending != cudaErrorMemoryAllocation) direct_jk_check(pending);
      } else {
        direct_jk_check(inverse_allocation);
        launch_canonical_pair_inverse(plan->stream, plan->canonical_batch, plan->canonical_pairs,
                                      plan->canonical_pair_order,
                                      plan->canonical_pair_offsets.back()[7], lease.inverse);
        direct_jk_check(cudaGetLastError());
        direct_jk_check(cudaMemsetAsync(lease.values, 0xff, required, plan->stream));
      }
    }
    if (require_shared_lr_population && !lease.inverse)
      throw DirectJkFailure{GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                            "shared erf population lacks a quoted canonical inverse"};
    direct_jk_check(cudaMemsetAsync(plan->numerical_failure, 0, sizeof(int), plan->stream));
    std::size_t value_offset = 0;
    std::size_t shared_source_values = 0;
    plan->diagnostic.resident_values_submitted = 0;
    plan->diagnostic.resident_values_completed = 0;
    for (std::size_t item = 0; item < plan->diagnostic.batch_size; ++item) {
      const auto& offsets = plan->canonical_pair_offsets[item];
      for (unsigned first = 0; first < 7U; ++first)
        for (unsigned second = 0; second <= first; ++second) {
          const auto bucket = first * (first + 1U) / 2U + second;
          if (!(bucket_mask & (1U << bucket))) continue;
          // Both retained and Direct buckets use the incumbent immutable
          // Schwarz rows. Dense counts would leave holes in a screened lease.
          const auto count = direct_jk_resident_bucket_count(plan, item, first, second);
          if (!count) continue;
          layout[item][bucket] = value_offset;
          if (lease.inverse && first + second >= 3 && first + second <= 9) {
            shared_source_values += count;
            const auto& shells = plan->materialized_pair_offsets[item];
            const auto shell_pairs = plan->materialized_pair_offsets.back()[7];
            const auto dimension = static_cast<std::size_t>(plan->canonical_batch.nbf);
            const CanonicalDirectSourceSink sink{
                lease.values + value_offset,
                lease.inverse + item * dimension * dimension,
                direct_jk_pair_rows(plan, second, offsets[first]).prefix,
                dimension,
                offsets[first],
                offsets[second],
                first == second,
                composite_producer ? full_scale : 0.0};
            launch_materialized_canonical_jk_kernel(
                plan->stream, plan->materialized_batch, first + second,
                {plan->materialized_pair_order,
                 plan->materialized_row_prefix + second * shell_pairs + shells[first]},
                shells[first], shells[first + 1] - shells[first], shells[second],
                shells[second + 1] - shells[second], false,
                source_operator == FockOperator::FullRange   ? DirectCoulombRange::Full
                : source_operator == FockOperator::LongRange ? DirectCoulombRange::Long
                                                             : DirectCoulombRange::Short,
                omega, plan->screening_tolerance, plan->materialized_bounds, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, sink);
          } else {
            launch_canonical_jk_kernel(
                plan->stream, plan->canonical_batch, plan->canonical_cartesian,
                static_cast<std::int32_t>(item), first + second, plan->canonical_pairs,
                direct_jk_pair_rows(plan, second, offsets[first]), offsets[first],
                offsets[first + 1U] - offsets[first], offsets[second],
                offsets[second + 1U] - offsets[second], first == second, false, true, false,
                source_operator == FockOperator::FullRange   ? DirectCoulombRange::Full
                : source_operator == FockOperator::LongRange ? DirectCoulombRange::Long
                                                             : DirectCoulombRange::Short,
                omega, plan->screening_tolerance, plan->canonical_bounds, nullptr, nullptr, nullptr,
                nullptr, lease.values + value_offset, nullptr, nullptr, count, 0,
                composite_producer ? full_scale : 0.0);
          }
          direct_jk_check(cudaGetLastError());
          value_offset += count;
          plan->diagnostic.resident_values_submitted = value_offset;
        }
    }
    runtime::df_progress::Scope::number("resident_shared_shell_source_values",
                                        shared_source_values);
    runtime::df_progress::Scope::number("resident_component_source_values",
                                        value_offset - shared_source_values);
    runtime::df_progress::Scope::number("resident_source_inverse_bytes",
                                        lease.inverse ? inverse_bytes : 0);
    if (require_shared_lr_population && shared_source_values == 0)
      throw DirectJkFailure{GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                            "shared erf population has no eligible angular bucket"};
    direct_jk_require(value_offset == required / sizeof(double), "resident Direct inventory drift");
    launch_independent_jk_finite_kernel(plan->stream, lease.values, value_offset,
                                        plan->numerical_failure);
    direct_jk_check(cudaGetLastError());
    int failure = 0;
    DirectJkDownloadFence fence{plan->stream};
    direct_jk_check(cudaMemcpyAsync(&failure, plan->numerical_failure, sizeof(int),
                                    cudaMemcpyDeviceToHost, plan->stream));
    fence.complete();
    plan->diagnostic.resident_values_completed = value_offset;
    if (failure)
      throw DirectJkFailure{GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                            "nonfinite resident Direct source values"};
    if (full_scale != 0.0 && !composite_producer) {
      tensor::CudaVectorAccumulation combination;
      const auto created = combination.prepare(plan->stream);
      if (created == CUBLAS_STATUS_ALLOC_FAILED) throw std::bad_alloc();
      direct_jk_require(created == CUBLAS_STATUS_SUCCESS,
                        "combined exchange BLAS preparation failed");
      // Both producers use this plan's identical immutable rows: no cross-owner
      // sorting, coordinate identity or source-index equivalence is assumed.
      // Refusal after the first write cannot reuse the original raw LR data.
      plan->resident_full_exchange_scale = std::numeric_limits<double>::quiet_NaN();
      for (std::size_t offset = 0; offset < value_offset;) {
        const auto count = static_cast<int>(
            std::min<std::size_t>(value_offset - offset, std::numeric_limits<int>::max()));
        if (combination.enqueue(count, full_scale, lease.values + offset,
                                plan->resident_values + offset) != CUBLAS_STATUS_SUCCESS)
          throw DirectJkFailure{GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                                "combined exchange source mutation failed"};
        offset += static_cast<std::size_t>(count);
      }
      direct_jk_check(cudaMemsetAsync(plan->numerical_failure, 0, sizeof(int), plan->stream));
      launch_independent_jk_finite_kernel(plan->stream, plan->resident_values, value_offset,
                                          plan->numerical_failure);
      direct_jk_check(cudaGetLastError());
      DirectJkDownloadFence combined_fence{plan->stream};
      direct_jk_check(cudaMemcpyAsync(&failure, plan->numerical_failure, sizeof(int),
                                      cudaMemcpyDeviceToHost, plan->stream));
      combined_fence.complete();
      if (failure)
        throw DirectJkFailure{GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                              "nonfinite combined exchange source"};
      plan->resident_full_exchange_scale = full_scale;
      return;
    }
    const auto old_capacity = plan->allocations.capacity();
    plan->allocations.push_back(lease.values);
    plan->resident_bucket_offsets = std::move(layout);
    plan->resident_bucket_mask = bucket_mask;
    plan->resident_values = lease.values;
    plan->resident_operator = source_operator;
    plan->resident_omega = omega;
    plan->resident_full_exchange_scale = composite_producer ? full_scale : 0.0;
    plan->resident_value_count = value_offset;
    lease.values = nullptr;
    plan->device_bytes = total;
    plan->diagnostic.device_bytes = diagnostic_total;
    plan->diagnostic.resident_value_count = value_offset;
    plan->diagnostic.resident_value_bytes = required;
    const auto host_growth = (plan->allocations.capacity() - old_capacity) * sizeof(void*) +
                             runtime::vector_capacities(plan->resident_bucket_offsets);
    plan->diagnostic.host_bytes += host_growth;
    plan->diagnostic.host_preparation_bytes += host_growth;
  });
}

generativeqc_status prepare_cuda_direct_jk_range_resident_values(
    CudaDirectJkPlan* plan, std::size_t maximum_bytes, std::uint32_t bucket_mask,
    FockOperator source_operator, double omega, std::string& detail, double full_range_scale,
    bool require_shared_lr_population) {
  return prepare_cuda_direct_jk_range_resident_values_impl(
      plan, maximum_bytes, bucket_mask, source_operator, omega, detail, full_range_scale,
      full_range_scale != 0.0, require_shared_lr_population);
}

generativeqc_status prepare_cuda_direct_jk_combined_range_values(
    CudaDirectJkPlan* plan, double full_scale, std::size_t maximum_transient_bytes,
    std::string& detail) {
  if (!plan || !std::isfinite(full_scale) || full_scale == 0.0) {
    detail = "invalid combined exchange source request";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (plan->resident_full_exchange_scale != 0.0) {
    detail = "combined exchange source identity is immutable";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  plan->diagnostic.resident_values_submitted = 0;
  plan->diagnostic.resident_values_completed = 0;
  // A compact mask can cover every nonempty bucket without matching the
  // all-bucket temporary producer's identity. Keep that valid raw LR lease
  // rather than turning an optional optimization into an endpoint failure.
  if (plan->resident_bucket_mask != (1U << 28) - 1) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  const auto status = prepare_cuda_direct_jk_range_resident_values_impl(
      plan, maximum_transient_bytes, (1U << 28) - 1, FockOperator::FullRange, 0.0, detail,
      full_scale);
  if (status != GENERATIVEQC_STATUS_SUCCESS && plan->resident_full_exchange_scale != 0.0)
    return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
  return status;
}

std::size_t cuda_direct_jk_host_value_bytes(const CudaDirectJkPlan* plan) noexcept {
  return plan && plan->host_cache ? plan->host_cache->count * sizeof(double) : 0;
}

std::size_t cuda_direct_jk_host_capacity_bytes(const CudaDirectJkPlan* plan) noexcept {
  return plan && plan->host_cache
             ? cuda_direct_jk_host_value_bytes(plan) + 2 * plan->host_cache->staging_bytes() +
                   sizeof(DirectJkHostCache) +
                   (plan->host_cache->disk ? sizeof(runtime::TemporaryCacheFile) : 0)
             : 0;
}

namespace {
/** One staging owner is shared by pageable and temporary-file buckets. */
std::unique_ptr<DirectJkHostCache> direct_jk_host_staging(CudaDirectJkPlan* plan, std::size_t count,
                                                          std::size_t tile_elements) {
  auto host = std::make_unique<DirectJkHostCache>();
  host->consumer_stream = plan->stream;
  host->count = count;
  host->tile_elements = tile_elements;
  host->offsets.fill(std::numeric_limits<std::size_t>::max());
  host->disk_offsets.fill(std::numeric_limits<std::size_t>::max());
  if (count) host->values = std::make_unique<double[]>(count);
  direct_jk_check(cudaStreamCreateWithFlags(&host->copy_stream, cudaStreamNonBlocking));
  const auto bytes = tile_elements * sizeof(double);
  for (unsigned slot = 0; slot < 2; ++slot) {
    direct_jk_check(cudaMallocHost(reinterpret_cast<void**>(&host->pinned[slot]), bytes));
    direct_jk_check(
        runtime::resource_cuda_malloc(reinterpret_cast<void**>(&host->device[slot]), bytes));
    direct_jk_check(cudaEventCreateWithFlags(&host->ready[slot], cudaEventDisableTiming));
    direct_jk_check(cudaEventCreateWithFlags(&host->consumed[slot], cudaEventDisableTiming));
  }
  return host;
}
}  // namespace

generativeqc_status prepare_cuda_direct_jk_host_values(
    CudaDirectJkPlan* plan, std::size_t maximum_bytes, std::size_t device_budget,
    std::size_t tile_bytes, std::uint32_t bucket_mask, std::string& detail) {
  return direct_jk_guard(plan, detail, [&] {
    direct_jk_require(plan && plan->resident_values && !plan->resident_mixed_values &&
                          (plan->resident_operator == FockOperator::LongRange ||
                           plan->resident_operator == FockOperator::FullRange) &&
                          plan->diagnostic.batch_size == 1 && !plan->host_cache &&
                          bucket_mask < (1U << 28),
                      "host values require an immutable single-system strict full/LR source");
    int current = -1;
    direct_jk_check(cudaGetDevice(&current));
    direct_jk_require(current == plan->device_id, "host source device mismatch");
    if (!maximum_bytes || !bucket_mask) return;
    if (sizeof(DirectJkHostCache) > maximum_bytes) throw std::bad_alloc();
    // GPU buckets have already won admission. Treat the configured tile size
    // as a ceiling so a small residual VRAM allowance still supports streaming
    // without evicting those values. The hard byte ceilings remain unchanged.
    tile_bytes =
        std::min({tile_bytes, device_budget / 2, (maximum_bytes - sizeof(DirectJkHostCache)) / 2});
    tile_bytes -= tile_bytes % sizeof(double);
    if (!tile_bytes) throw std::bad_alloc();
    std::array<std::size_t, 28> bytes{};
    for (unsigned bucket = 0; bucket < 28; ++bucket)
      bytes[bucket] = cuda_direct_jk_selected_resident_value_bytes(plan, 1U << bucket);
    // GPU selection is already published and cannot be displaced by staging.
    const auto mask = direct_jk_fit_resident_buckets(
        bytes, maximum_bytes - sizeof(DirectJkHostCache) - 2 * tile_bytes,
        bucket_mask & ~plan->resident_bucket_mask);
    std::size_t count = 0;
    for (unsigned bucket = 0; bucket < 28; ++bucket)
      if (mask & (1U << bucket)) count = direct_jk_sum(count, bytes[bucket] / sizeof(double));
    if (!count) return;
    auto host = direct_jk_host_staging(plan, count, std::min(count, tile_bytes / sizeof(double)));
    direct_jk_check(cudaMemsetAsync(plan->numerical_failure, 0, sizeof(int), plan->stream));
    std::size_t offset = 0;
    const auto& pairs = plan->canonical_pair_offsets[0];
    for (unsigned first = 0; first < 7; ++first)
      for (unsigned second = 0; second <= first; ++second) {
        const auto bucket = first * (first + 1U) / 2U + second;
        if (!(mask & (1U << bucket)) || !bytes[bucket]) continue;
        host->offsets[bucket] = offset;
        const auto bucket_count = bytes[bucket] / sizeof(double);
        for (std::size_t begin = 0; begin < bucket_count;) {
          const auto tile = std::min(host->tile_elements, bucket_count - begin);
          launch_canonical_jk_kernel(
              plan->stream, plan->canonical_batch, plan->canonical_cartesian, 0, first + second,
              plan->canonical_pairs, direct_jk_pair_rows(plan, second, pairs[first]), pairs[first],
              pairs[first + 1U] - pairs[first], pairs[second], pairs[second + 1U] - pairs[second],
              first == second, false, true, false,
              plan->resident_operator == FockOperator::FullRange ? DirectCoulombRange::Full
                                                                 : DirectCoulombRange::Long,
              plan->resident_omega, plan->screening_tolerance, plan->canonical_bounds, nullptr,
              nullptr, nullptr, nullptr, host->device[0], nullptr, nullptr, tile, begin);
          direct_jk_check(cudaGetLastError());
          plan->diagnostic.resident_values_submitted += tile;
          launch_independent_jk_finite_kernel(plan->stream, host->device[0], tile,
                                              plan->numerical_failure);
          direct_jk_check(cudaGetLastError());
          direct_jk_check(cudaMemcpyAsync(host->pinned[0], host->device[0], tile * sizeof(double),
                                          cudaMemcpyDeviceToHost, plan->stream));
          direct_jk_check(cudaStreamSynchronize(plan->stream));
          plan->diagnostic.resident_values_completed += tile;
          std::memcpy(host->values.get() + offset + begin, host->pinned[0], tile * sizeof(double));
          begin += tile;
        }
        offset += bucket_count;
      }
    int failure = 0;
    DirectJkDownloadFence fence{plan->stream};
    direct_jk_check(cudaMemcpyAsync(&failure, plan->numerical_failure, sizeof(int),
                                    cudaMemcpyDeviceToHost, plan->stream));
    fence.complete();
    if (failure)
      throw DirectJkFailure{GENERATIVEQC_STATUS_NUMERICAL_FAILURE, "nonfinite host ERI source"};
    direct_jk_require(offset == count, "host ERI inventory drift");
    plan->device_bytes = direct_jk_sum(plan->device_bytes, host->staging_bytes());
    plan->diagnostic.device_bytes =
        direct_jk_sum(plan->diagnostic.device_bytes, host->staging_bytes());
    plan->diagnostic.host_bytes =
        direct_jk_sum(plan->diagnostic.host_bytes,
                      count * sizeof(double) + host->staging_bytes() + sizeof(*host));
    plan->host_cache = std::move(host);
  });
}

std::size_t cuda_direct_jk_disk_value_bytes(const CudaDirectJkPlan* plan) noexcept {
  return plan && plan->host_cache ? plan->host_cache->disk_count * sizeof(double) : 0;
}

generativeqc_status prepare_cuda_direct_jk_disk_values(
    CudaDirectJkPlan* plan, std::size_t maximum_bytes, std::size_t device_budget,
    std::size_t host_staging_budget, std::size_t tile_bytes, std::uint32_t bucket_mask,
    const std::string& directory, std::string& detail) {
  return direct_jk_guard(plan, detail, [&] {
    direct_jk_require(
        plan && plan->resident_values && !plan->resident_mixed_values &&
            (plan->resident_operator == FockOperator::LongRange ||
             plan->resident_operator == FockOperator::FullRange) &&
            plan->diagnostic.batch_size == 1 && bucket_mask < (1U << 28) &&
            (!plan->host_cache || (!plan->host_cache->disk && !plan->host_cache->next_slot)),
        "disk backing requires an unpublished strict full/LR source");
    int device = -1;
    direct_jk_check(cudaGetDevice(&device));
    direct_jk_require(device == plan->device_id, "disk source device mismatch");
    if (!maximum_bytes || !bucket_mask) return;
    if (host_staging_budget < sizeof(runtime::TemporaryCacheFile)) throw std::bad_alloc();
    host_staging_budget -= sizeof(runtime::TemporaryCacheFile);
    const auto allowance =
        std::min(maximum_bytes, runtime::TemporaryCacheFile::allowance(directory));
    auto candidates = bucket_mask & ~plan->resident_bucket_mask;
    std::array<std::size_t, 28> bytes{}, offsets{};
    offsets.fill(std::numeric_limits<std::size_t>::max());
    for (unsigned bucket = 0; bucket < 28; ++bucket) {
      bytes[bucket] = cuda_direct_jk_selected_resident_value_bytes(plan, 1U << bucket);
      if (plan->host_cache &&
          plan->host_cache->offsets[bucket] != std::numeric_limits<std::size_t>::max())
        candidates &= ~(1U << bucket);
    }
    const auto mask = direct_jk_fit_resident_buckets(bytes, allowance, candidates);
    std::size_t count = 0;
    for (unsigned bucket = 0; bucket < 28; ++bucket)
      if (mask & (1U << bucket)) count = direct_jk_sum(count, bytes[bucket] / sizeof(double));
    if (!count) return;
    auto file = std::make_unique<runtime::TemporaryCacheFile>();
    if (!file->reserve(directory, count * sizeof(double)))
      throw DirectJkFailure{GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                            "temporary ERI file reservation refused"};
    std::unique_ptr<DirectJkHostCache> staged;
    auto* host = plan->host_cache.get();
    if (!host) {
      if (host_staging_budget <= sizeof(DirectJkHostCache)) throw std::bad_alloc();
      tile_bytes = std::min(
          {tile_bytes, device_budget / 2, (host_staging_budget - sizeof(DirectJkHostCache)) / 4});
      tile_bytes -= tile_bytes % sizeof(double);
      if (!tile_bytes) throw std::bad_alloc();
      staged = direct_jk_host_staging(plan, 0, std::min(count, tile_bytes / sizeof(double)));
      host = staged.get();
    }
    direct_jk_check(cudaMemsetAsync(plan->numerical_failure, 0, sizeof(int), plan->stream));
    const auto& pairs = plan->canonical_pair_offsets[0];
    std::size_t offset = 0;
    for (unsigned first = 0; first < 7; ++first)
      for (unsigned second = 0; second <= first; ++second) {
        const auto bucket = first * (first + 1U) / 2U + second;
        if (!(mask & (1U << bucket)) || !bytes[bucket]) continue;
        offsets[bucket] = offset;
        const auto bucket_count = bytes[bucket] / sizeof(double);
        for (std::size_t begin = 0; begin < bucket_count;) {
          const auto tile = std::min(host->tile_elements, bucket_count - begin);
          launch_canonical_jk_kernel(
              plan->stream, plan->canonical_batch, plan->canonical_cartesian, 0, first + second,
              plan->canonical_pairs, direct_jk_pair_rows(plan, second, pairs[first]), pairs[first],
              pairs[first + 1U] - pairs[first], pairs[second], pairs[second + 1U] - pairs[second],
              first == second, false, true, false,
              plan->resident_operator == FockOperator::FullRange ? DirectCoulombRange::Full
                                                                 : DirectCoulombRange::Long,
              plan->resident_omega, plan->screening_tolerance, plan->canonical_bounds, nullptr,
              nullptr, nullptr, nullptr, host->device[0], nullptr, nullptr, tile, begin);
          direct_jk_check(cudaGetLastError());
          plan->diagnostic.resident_values_submitted += tile;
          launch_independent_jk_finite_kernel(plan->stream, host->device[0], tile,
                                              plan->numerical_failure);
          direct_jk_check(cudaGetLastError());
          direct_jk_check(cudaMemcpyAsync(host->pinned[0], host->device[0], tile * sizeof(double),
                                          cudaMemcpyDeviceToHost, plan->stream));
          direct_jk_check(cudaStreamSynchronize(plan->stream));
          plan->diagnostic.resident_values_completed += tile;
          if (!file->write((offset + begin) * sizeof(double), host->pinned[0],
                           tile * sizeof(double))) {
            // Resource fallback must not hide a numerical failure in the tile
            // whose write failed. The stream has already completed its audit.
            int failed = 0;
            direct_jk_check(
                cudaMemcpy(&failed, plan->numerical_failure, sizeof(int), cudaMemcpyDeviceToHost));
            if (failed)
              throw DirectJkFailure{GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                                    "nonfinite disk ERI source"};
            throw DirectJkFailure{GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                  "temporary ERI file write refused"};
          }
          begin += tile;
        }
        offset += bucket_count;
      }
    int failure = 0;
    DirectJkDownloadFence fence{plan->stream};
    direct_jk_check(cudaMemcpyAsync(&failure, plan->numerical_failure, sizeof(int),
                                    cudaMemcpyDeviceToHost, plan->stream));
    fence.complete();
    if (failure)
      throw DirectJkFailure{GENERATIVEQC_STATUS_NUMERICAL_FAILURE, "nonfinite disk ERI source"};
    direct_jk_require(offset == count, "disk ERI inventory drift");
    if (!file->finish_writes())
      throw DirectJkFailure{GENERATIVEQC_STATUS_OUT_OF_MEMORY, "temporary ERI file flush refused"};
    if (staged) {
      plan->device_bytes = direct_jk_sum(plan->device_bytes, staged->staging_bytes());
      plan->diagnostic.device_bytes =
          direct_jk_sum(plan->diagnostic.device_bytes, staged->staging_bytes());
      plan->diagnostic.host_bytes =
          direct_jk_sum(plan->diagnostic.host_bytes, staged->staging_bytes() + sizeof(*staged));
    }
    plan->diagnostic.host_bytes =
        direct_jk_sum(plan->diagnostic.host_bytes, sizeof(runtime::TemporaryCacheFile));
    host->disk_offsets = offsets;
    host->disk_count = count;
    host->disk = std::move(file);
    if (staged) plan->host_cache = std::move(staged);
  });
}

generativeqc_status prepare_cuda_direct_jk_selected_resident_values(CudaDirectJkPlan* plan,
                                                                    std::size_t maximum_bytes,
                                                                    std::uint32_t bucket_mask,
                                                                    std::string& detail) {
  return prepare_cuda_direct_jk_range_resident_values(plan, maximum_bytes, bucket_mask,
                                                      FockOperator::FullRange, 0.0, detail);
}

bool cuda_direct_jk_linear_available(const CudaDirectJkPlan* plan) noexcept {
  return plan && plan->canonical_pairs;
}

bool cuda_direct_jk_bilinear_preferred(const CudaDirectJkPlan* plan) noexcept {
  // Only the reuse-preserving shell consumer is a qualified default. Generic
  // canonical residency alone must not displace the bounded quadratic path.
  return plan && plan->generated_exchange && plan->generated_exchange->force_capability &&
         plan->numerical_failure && plan->diagnostic.batch_size == 1 &&
         plan->screening_tolerance == 0.0;
}

generativeqc_status execute_cuda_direct_shell_bilinear_derivative_device(
    CudaDirectJkPlan* plan, const double* density, const double* seed, std::size_t matrix_elements,
    std::vector<double>& gradient, std::string& detail) {
  if (!plan || !plan->generated_exchange || !plan->generated_exchange->force_capability ||
      !plan->numerical_failure) {
    detail = "prepared Direct owner has no retained shell bilinear derivative lease";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return direct_jk_guard(plan, detail, [&] {
    direct_jk_require(plan->diagnostic.batch_size == 1 && plan->diagnostic.derivative_order >= 1 &&
                          plan->screening_tolerance == 0.0 &&
                          matrix_elements == plan->matrix_elements,
                      "shell bilinear derivative requires one unscreened derivative item");
    runtime::CudaDeviceScope device_scope(plan->device_id, direct_jk_check);
    for (const auto* input : {density, seed}) {
      direct_jk_require(input != nullptr, "null shell bilinear derivative input");
      cudaPointerAttributes attributes{};
      direct_jk_check(cudaPointerGetAttributes(&attributes, input));
      direct_jk_require(
          attributes.type == cudaMemoryTypeDevice && attributes.device == plan->device_id,
          "shell bilinear derivative requires prepared-device buffers");
    }
    int failure = 0;
    DirectJkDownloadFence fence{plan->stream};
    direct_jk_check(cudaMemsetAsync(plan->numerical_failure, 0, sizeof(int), plan->stream));
    for (const auto* input : {density, seed})
      launch_independent_jk_finite_kernel(plan->stream, input, matrix_elements,
                                          plan->numerical_failure);
    direct_jk_check(cudaGetLastError());
    direct_jk_check(cudaMemcpyAsync(&failure, plan->numerical_failure, sizeof(int),
                                    cudaMemcpyDeviceToHost, plan->stream));
    fence.complete();
    direct_jk_require(failure == 0, "nonfinite shell bilinear derivative input");
    std::vector<double> result;
    direct_jk_check(cuda_execution::execute_generated_full_range_energy_derivatives(
        *plan->generated_exchange, false, density, seed, 1.0, -0.5, result, false, false, true));
    direct_jk_finite_result(result);
    gradient = std::move(result);
  });
}

generativeqc_status execute_cuda_direct_bilinear_derivative_device(
    CudaDirectJkPlan* plan, const double* density, const double* seed, std::size_t elements,
    std::vector<double>& gradient, std::uint64_t* census, std::string& detail) {
  if (!cuda_direct_jk_linear_available(plan)) {
    detail = "canonical bilinear derivative storage is unavailable";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return direct_jk_guard(plan, detail, [&] {
    direct_jk_require(plan->diagnostic.batch_size == 1 && plan->diagnostic.derivative_order >= 1 &&
                          plan->screening_tolerance == 0.0 && elements == plan->matrix_elements,
                      "bilinear derivative requires one unscreened derivative item");
    runtime::CudaDeviceScope device_scope(plan->device_id, direct_jk_check);
    const auto pointer = [&](const void* value) {
      direct_jk_require(value != nullptr, "null bilinear derivative input");
      cudaPointerAttributes attributes{};
      direct_jk_check(cudaPointerGetAttributes(&attributes, value));
      direct_jk_require(
          attributes.type == cudaMemoryTypeDevice && attributes.device == plan->device_id,
          "bilinear derivative requires prepared-device buffers");
    };
    pointer(density);
    pointer(seed);
    if (census) {
      pointer(census);
      direct_jk_require(reinterpret_cast<std::uintptr_t>(census) % alignof(std::uint64_t) == 0,
                        "misaligned bilinear derivative census");
      for (const auto* input : {density, seed})
        direct_jk_require_disjoint(input, direct_jk_product(elements, sizeof(double)), census,
                                   2 * sizeof(std::uint64_t));
    }
    std::vector<double> result(plan->coordinates_per_item);
    int failure = 0;
    DirectJkDownloadFence fence{plan->stream};
    direct_jk_check(cudaMemsetAsync(plan->numerical_failure, 0, sizeof(int), plan->stream));
    direct_jk_check(
        cudaMemsetAsync(plan->derivative, 0, result.size() * sizeof(double), plan->stream));
    if (census)
      direct_jk_check(cudaMemsetAsync(census, 0, 2 * sizeof(std::uint64_t), plan->stream));
    for (const auto* input : {density, seed}) {
      launch_independent_jk_finite_kernel(plan->stream, input, elements, plan->numerical_failure);
      direct_jk_check(cudaGetLastError());
    }
    // Reuse the two admitted density slots and the existing public-to-Cartesian
    // projection for D and P. They are bilinear operands, not physical spin blocks.
    direct_jk_canonical_density(plan, true, density, seed, 0, 1);
    const auto n = static_cast<std::size_t>(plan->canonical_batch.nbf);
    const auto matrix = direct_jk_product(n, n);
    launch_independent_jk_finite_kernel(plan->stream, plan->canonical_density, 2 * matrix,
                                        plan->numerical_failure);
    direct_jk_check(cudaGetLastError());
    const auto& offsets = plan->canonical_pair_offsets[0];
    for (unsigned first = 0; first < 7U; ++first)
      for (unsigned second = 0; second <= first; ++second) {
        launch_canonical_rsh_derivative_kernel(
            plan->stream, plan->canonical_batch, plan->canonical_cartesian, 0, first + second,
            plan->canonical_pairs, direct_jk_pair_rows(plan, second, offsets[first]),
            offsets[first], offsets[first + 1U] - offsets[first], offsets[second],
            offsets[second + 1U] - offsets[second], first == second, plan->coordinate_elements, 1.0,
            0.0, 0.0, false, 0.0, 0.0, plan->canonical_bounds, plan->canonical_density,
            plan->canonical_density + matrix, plan->derivative, census, true,
            plan->numerical_failure);
        direct_jk_check(cudaGetLastError());
      }
    direct_jk_check(cudaMemcpyAsync(result.data(), plan->derivative, result.size() * sizeof(double),
                                    cudaMemcpyDeviceToHost, plan->stream));
    direct_jk_check(cudaMemcpyAsync(&failure, plan->numerical_failure, sizeof(int),
                                    cudaMemcpyDeviceToHost, plan->stream));
    fence.complete();
    direct_jk_require(failure == 0, "nonfinite bilinear derivative arithmetic");
    direct_jk_finite_result(result);
    gradient = std::move(result);
  });
}

generativeqc_status enqueue_cuda_direct_jk_linear_device(CudaDirectJkPlan* plan, FockBuildSpec spec,
                                                         const double* density,
                                                         std::size_t elements, double* coulomb,
                                                         double* exchange, int* numerical_error,
                                                         double threshold, std::uint64_t* census,
                                                         std::string& detail) {
  if (!std::isfinite(threshold) || threshold < 0 || spec.spin != FockSpin::Restricted ||
      (spec.exchange.present && direct_exchange_range(spec.exchange) != DirectCoulombRange::Full)) {
    detail = "invalid fixed full-range restricted J/K request";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!cuda_direct_jk_linear_available(plan)) {
    detail = "canonical linear J/K storage is unavailable";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return enqueue_cuda_direct_jk_device_impl(plan, spec, density, nullptr, elements, coulomb,
                                            exchange, nullptr, numerical_error, false, nullptr,
                                            threshold, census, detail);
}

std::size_t cuda_direct_jk_compensation_elements(const CudaDirectJkPlan* plan, unsigned spins) {
  if (spins != 1 && spins != 2) return 0;
  if (!cuda_direct_jk_linear_available(plan)) return 0;
  const auto dimension = static_cast<std::size_t>(plan->canonical_batch.nbf);
  return direct_jk_product(2U * spins, direct_jk_product(plan->diagnostic.batch_size,
                                                         direct_jk_product(dimension, dimension)));
}

generativeqc_status enqueue_cuda_direct_jk_compensated_device(
    CudaDirectJkPlan* plan, FockBuildSpec spec, const double* density, std::size_t elements,
    double* coulomb, double* exchange, double* correction, std::size_t correction_elements,
    int* numerical_error, double threshold, std::uint64_t* census, std::string& detail,
    bool allow_resident, const double* beta, double* beta_exchange, bool allow_materialized) {
  if (!std::isfinite(threshold) || threshold < 0 || !correction ||
      (spec.spin != FockSpin::Restricted && spec.spin != FockSpin::Unrestricted) ||
      (spec.coulomb.present && spec.coulomb.op != FockOperator::FullRange)) {
    detail = "invalid compensated J/K request";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!cuda_direct_jk_linear_available(plan)) {
    detail = "canonical compensated J/K storage is unavailable";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return enqueue_cuda_direct_jk_device_impl(
      plan, spec, density, beta, elements, coulomb, exchange, beta_exchange, numerical_error, false,
      nullptr, threshold, census, detail, correction, correction_elements, allow_resident,
      allow_materialized);
}

generativeqc_status enqueue_cuda_direct_jk_mixed_resident_device(
    CudaDirectJkPlan* plan, FockBuildSpec spec, const double* density, std::size_t elements,
    double* coulomb, double* exchange, double* correction, std::size_t correction_elements,
    int* numerical_error, double threshold, std::uint64_t* census, std::string& detail) {
  if (!std::isfinite(threshold) || threshold < 0 || !correction || !census ||
      spec.spin != FockSpin::Restricted ||
      (spec.coulomb.present && spec.coulomb.op != FockOperator::FullRange)) {
    detail = "invalid mixed resident restricted J/K request";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!cuda_direct_jk_linear_available(plan)) {
    detail = "canonical mixed resident J/K storage is unavailable";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return enqueue_cuda_direct_jk_device_impl(plan, spec, density, nullptr, elements, coulomb,
                                            exchange, nullptr, numerical_error, false, nullptr,
                                            threshold, census, detail, correction,
                                            correction_elements, true, false, false, true);
}

generativeqc_status enqueue_cuda_direct_jk_device_mixed_j(
    CudaDirectJkPlan* plan, FockBuildSpec spec, const double* density, const double* beta,
    std::size_t elements, double* coulomb, double* alpha_exchange, double* beta_exchange,
    int* numerical_error, std::string& detail, std::uint64_t* mixed_coulomb_work_count,
    bool mixed_exchange) {
  return enqueue_cuda_direct_jk_device_impl(plan, spec, density, beta, elements, coulomb,
                                            alpha_exchange, beta_exchange, numerical_error, true,
                                            mixed_coulomb_work_count, -1.0, nullptr, detail,
                                            nullptr, 0, true, false, mixed_exchange);
}

static generativeqc_status execute_cuda_direct_jk_range(
    CudaDirectJkPlan* plan, std::size_t begin, std::size_t count, FockBuildSpec spec,
    const std::vector<double>& density, const std::vector<double>& beta,
    std::vector<double>& coulomb, std::vector<double>& alpha_exchange,
    std::vector<double>& beta_exchange, std::string& detail) {
  return direct_jk_guard(plan, detail, [&] {
    spec = direct_jk_spec(plan, spec, density, beta, begin, count);
    const auto offset = begin * plan->diagnostic.nbf * plan->diagnostic.nbf;
    const bool unrestricted = spec.spin == FockSpin::Unrestricted;
    std::vector<double> j(spec.coulomb.present ? density.size() : 0);
    std::vector<double> ka(spec.exchange.present ? density.size() : 0);
    std::vector<double> kb(spec.exchange.present && unrestricted ? density.size() : 0);
    if (spec.coulomb.present || spec.exchange.present) {
      runtime::CudaDeviceScope device_scope(plan->device_id, direct_jk_check);
      DirectJkDownloadFence fence{plan->stream};
      direct_jk_upload_density(*plan, density, beta, offset);
      int numerical_failure = 0;
      const bool use_prepared_device_dispatch =
          begin == 0 && count == plan->diagnostic.batch_size && plan->numerical_failure != nullptr;
      if (use_prepared_device_dispatch) {
        // Route full-plan host J/K builds through the prepared CUDA direct
        // dispatcher (MD-J, compiler-generated J/K, Rys, resident/canonical
        // pairs) rather than unconditionally dropping into independent_jk_kernel.
        // Clear derivative_order on the local value spec because this entry
        // point computes J/K values only.
        auto value_spec = spec;
        value_spec.derivative_order = 0;
        std::string enqueue_detail;
        const auto enqueue_status = enqueue_cuda_direct_jk_device_impl(
            plan, value_spec, plan->density, unrestricted ? plan->beta : nullptr, density.size(),
            spec.coulomb.present ? plan->coulomb : nullptr,
            spec.exchange.present ? plan->alpha_exchange : nullptr,
            (spec.exchange.present && unrestricted) ? plan->beta_exchange : nullptr,
            plan->numerical_failure, false, nullptr, -1.0, nullptr, enqueue_detail);
        if (enqueue_status != GENERATIVEQC_STATUS_SUCCESS)
          throw DirectJkFailure{enqueue_status, enqueue_detail};
        direct_jk_check(cudaMemcpyAsync(&numerical_failure, plan->numerical_failure, sizeof(int),
                                        cudaMemcpyDeviceToHost, plan->stream));
      } else {
        launch_independent_jk_kernel(
            static_cast<unsigned>(density.size()), kIndependentJkThreads, 0, plan->stream,
            plan->batch, begin, spec.coulomb.present, spec.exchange.present, unrestricted, false,
            direct_exchange_range(spec.exchange), spec.exchange.present ? spec.exchange.omega : 0.0,
            plan->screening_tolerance, plan->bounds, plan->density, plan->beta, plan->coulomb,
            plan->alpha_exchange, plan->beta_exchange, nullptr);
        direct_jk_check(cudaGetLastError());
      }
      auto download = [&](std::vector<double>& out, const double* input) {
        if (!out.empty())
          direct_jk_check(cudaMemcpyAsync(out.data(), input + offset, out.size() * sizeof(double),
                                          cudaMemcpyDeviceToHost, plan->stream));
      };
      download(j, plan->coulomb);
      download(ka, plan->alpha_exchange);
      download(kb, plan->beta_exchange);
      fence.complete();
      if (numerical_failure)
        throw DirectJkFailure{GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                              "non-finite direct J/K input or output"};
      direct_jk_finite_result(j);
      direct_jk_finite_result(ka);
      direct_jk_finite_result(kb);
    }
    coulomb = std::move(j);
    alpha_exchange = std::move(ka);
    beta_exchange = std::move(kb);
  });
}

static generativeqc_status execute_cuda_direct_energy_derivative_range(
    CudaDirectJkPlan* plan, std::size_t begin, std::size_t count, FockBuildSpec spec,
    const std::vector<double>& density, const std::vector<double>& beta,
    std::vector<double>& derivative, std::string& detail) {
  return direct_jk_guard(plan, detail, [&] {
    spec = direct_jk_spec(plan, spec, density, beta, begin, count);
    const auto offset = begin * plan->diagnostic.nbf * plan->diagnostic.nbf;
    direct_jk_require(spec.derivative_order == 1,
                      "direct J/K first derivatives were not requested");
    std::vector<double> result(count * plan->coordinates_per_item);
    const double cj = spec.coulomb.present ? spec.coulomb.coefficient : 0.0;
    const double ck = spec.exchange.present ? spec.exchange.coefficient : 0.0;
    if (cj != 0.0 || ck != 0.0) {
      runtime::CudaDeviceScope device_scope(plan->device_id, direct_jk_check);
      DirectJkDownloadFence fence{plan->stream};
      direct_jk_upload_density(*plan, density, beta, offset);
      direct_jk_check(cudaMemsetAsync(plan->derivative + begin * plan->coordinates_per_item, 0,
                                      result.size() * sizeof(double), plan->stream));
      launch_independent_jk_derivative_kernel(
          static_cast<unsigned>(result.size()), kIndependentJkThreads, 0, plan->stream, plan->batch,
          plan->coordinates_per_item, begin, cj, ck, spec.spin == FockSpin::Unrestricted,
          direct_exchange_range(spec.exchange), spec.exchange.present ? spec.exchange.omega : 0.0,
          plan->screening_tolerance, plan->bounds, plan->density, plan->beta, plan->derivative);
      direct_jk_check(cudaGetLastError());
      direct_jk_check(
          cudaMemcpyAsync(result.data(), plan->derivative + begin * plan->coordinates_per_item,
                          result.size() * sizeof(double), cudaMemcpyDeviceToHost, plan->stream));
      fence.complete();
      direct_jk_finite_result(result);
    }
    derivative = std::move(result);
  });
}

CudaDirectJkDiagnostic cuda_direct_jk_plan_diagnostic(const CudaDirectJkPlan* plan) noexcept {
  return plan ? plan->diagnostic : CudaDirectJkDiagnostic{};
}
generativeqc_status execute_cuda_direct_jk(CudaDirectJkPlan* plan, FockBuildSpec spec,
                                           const std::vector<double>& density,
                                           const std::vector<double>& beta, std::vector<double>& j,
                                           std::vector<double>& ka, std::vector<double>& kb,
                                           std::string& detail) {
  return execute_cuda_direct_jk_range(plan, 0, plan ? plan->diagnostic.batch_size : 0, spec,
                                      density, beta, j, ka, kb, detail);
}
generativeqc_status execute_cuda_direct_jk_item(CudaDirectJkPlan* plan, std::size_t item,
                                                FockBuildSpec spec,
                                                const std::vector<double>& density,
                                                const std::vector<double>& beta,
                                                std::vector<double>& j, std::vector<double>& ka,
                                                std::vector<double>& kb, std::string& detail) {
  return execute_cuda_direct_jk_range(plan, item, 1, spec, density, beta, j, ka, kb, detail);
}
generativeqc_status execute_cuda_direct_energy_derivative(
    CudaDirectJkPlan* plan, FockBuildSpec spec, const std::vector<double>& density,
    const std::vector<double>& beta, std::vector<double>& derivative, std::string& detail) {
  return execute_cuda_direct_energy_derivative_range(
      plan, 0, plan ? plan->diagnostic.batch_size : 0, spec, density, beta, derivative, detail);
}
generativeqc_status execute_cuda_direct_energy_derivative_item(CudaDirectJkPlan* plan,
                                                               std::size_t item, FockBuildSpec spec,
                                                               const std::vector<double>& density,
                                                               const std::vector<double>& beta,
                                                               std::vector<double>& derivative,
                                                               std::string& detail) {
  return execute_cuda_direct_energy_derivative_range(plan, item, 1, spec, density, beta, derivative,
                                                     detail);
}

generativeqc_status execute_cuda_direct_shell_full_range_derivatives_device(
    CudaDirectJkPlan* plan, FockSpin spin, double coulomb_coefficient, double exchange_coefficient,
    const double* density, const double* beta, std::size_t matrix_elements,
    std::vector<double>& derivatives, std::string& detail, bool separate_sources,
    bool allow_spatial_default, DirectForcePrecisionRequest* precision) {
  if (plan == nullptr || plan->generated_exchange == nullptr ||
      !plan->generated_exchange->force_capability) {
    // The optional shell owner can be refused when its recurrence-stack
    // reservation does not fit, even though the canonical Direct owner and
    // first-derivative scratch remain valid. Reuse that retained GPU provider
    // at omega=0 (SR equals full range; LR is absent). This is a bounded,
    // slower fallback, with no new integral definition or CPU evaluation.
    if (plan && plan->canonical_pairs && plan->diagnostic.derivative_order >= 1) {
      std::vector<double> channels;
      const auto status = execute_cuda_direct_rsh_energy_derivatives_device(
          plan, spin, coulomb_coefficient, exchange_coefficient, 0.0, 0.0, density, beta,
          matrix_elements, channels, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      const auto coordinates = plan->coordinates_per_item;
      if (separate_sources) {
        channels.resize(2 * coordinates);
      } else {
        for (std::size_t coordinate = 0; coordinate < coordinates; ++coordinate) {
          channels[coordinate] += channels[coordinates + coordinate];
          if (!std::isfinite(channels[coordinate])) {
            detail = "nonfinite combined canonical Direct force";
            return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
          }
        }
        channels.resize(coordinates);
      }
      derivatives = std::move(channels);
      return GENERATIVEQC_STATUS_SUCCESS;
    }
    detail = "prepared Direct owner has no retained shell derivative lease";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return direct_jk_guard(plan, detail, [&] {
    direct_jk_require(plan->diagnostic.batch_size == 1,
                      "resident shell derivative requires one prepared item");
    direct_jk_require(plan->diagnostic.derivative_order >= 1,
                      "direct shell first derivatives were not retained");
    direct_jk_require(std::isfinite(coulomb_coefficient) && std::isfinite(exchange_coefficient),
                      "nonfinite resident shell derivative coefficient");
    const auto n = plan->diagnostic.nbf;
    direct_jk_require(density != nullptr && matrix_elements == n * n,
                      "resident shell derivative density shape is invalid");
    const bool unrestricted = spin == FockSpin::Unrestricted;
    direct_jk_require(unrestricted ? beta != nullptr : beta == nullptr,
                      "resident shell derivative spin storage is invalid");
    runtime::CudaDeviceScope device_scope(plan->device_id, direct_jk_check);
    direct_jk_check(cuda_execution::execute_generated_full_range_energy_derivatives(
        *plan->generated_exchange, unrestricted, density, beta, coulomb_coefficient,
        exchange_coefficient, derivatives, separate_sources, allow_spatial_default, false,
        precision));
    direct_jk_finite_result(derivatives);
  });
}

generativeqc_status consume_cuda_direct_shell_full_range_derivatives_device(
    CudaDirectJkPlan* plan, FockSpin spin, double coulomb_coefficient, double exchange_coefficient,
    const double* density, const double* beta, std::size_t matrix_elements,
    const CudaDerivativeSourceConsumer& consumer, std::string& detail, bool separate_sources,
    bool allow_spatial_default, DirectForcePrecisionRequest* precision) {
  if (plan == nullptr || plan->generated_exchange == nullptr ||
      !plan->generated_exchange->force_capability) {
    detail = "prepared Direct owner has no retained shell derivative lease";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  if (!separate_sources && spin == FockSpin::Unrestricted) {
    detail = "total-only resident shell derivatives require restricted spin";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  // Reject capture before entering the failure drain: synchronizing a captured
  // stream would invalidate the caller's graph even though no work was submitted.
  runtime::CudaDeviceScope device_scope(plan->device_id, std::nothrow);
  auto capture_error = device_scope.status();
  cudaStreamCaptureStatus capture{};
  if (capture_error == cudaSuccess) capture_error = cudaStreamIsCapturing(plan->stream, &capture);
  if (capture_error != cudaSuccess) {
    detail = cudaGetErrorString(capture_error);
    return source_cuda_status(capture_error);
  }
  if (capture != cudaStreamCaptureStatusNone) {
    detail = "resident shell derivatives require an ordinary noncapturing stream";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  return direct_jk_guard(plan, detail, [&] {
    direct_jk_require(consumer && plan->diagnostic.batch_size == 1,
                      "resident shell derivative requires one prepared item and a consumer");
    direct_jk_require(plan->diagnostic.derivative_order >= 1,
                      "direct shell first derivatives were not retained");
    const auto extent = plan->diagnostic.nbf;
    direct_jk_require(density != nullptr && matrix_elements == extent * extent,
                      "resident shell derivative density shape is invalid");
    const bool unrestricted = spin == FockSpin::Unrestricted;
    direct_jk_require(unrestricted ? beta != nullptr : beta == nullptr,
                      "resident shell derivative spin storage is invalid");
    try {
      direct_jk_check(cuda_execution::consume_generated_full_range_energy_derivatives(
          *plan->generated_exchange, unrestricted, density, beta, coulomb_coefficient,
          exchange_coefficient, consumer, separate_sources, allow_spatial_default, precision));
    } catch (const generativeqc::Error& error) {
      // Preserve the callback's typed status through the existing provider
      // guard and its failure drain; driver failures are not bad seed input.
      throw DirectJkFailure{error.status(), error.what()};
    }
  });
}

generativeqc_status execute_cuda_direct_shell_rsh_energy_derivatives_device(
    CudaDirectJkPlan* plan, FockSpin spin, double coulomb_coefficient,
    double short_exchange_coefficient, double long_exchange_coefficient, double omega,
    const double* density, const double* beta, std::size_t matrix_elements,
    std::vector<double>& derivatives, std::string& detail) {
  // The non-default shell RSH exchange jets failed independent CPU controls
  // (#2901). Preserve exact omega through the retained general CUDA owner.
  if (omega != 0.3) {
    if (!std::isfinite(omega) || omega <= 0.0) {
      detail = "resident shell RSH derivatives require finite positive omega";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    return execute_cuda_direct_rsh_energy_derivatives_device(
        plan, spin, coulomb_coefficient, short_exchange_coefficient, long_exchange_coefficient,
        omega, density, beta, matrix_elements, derivatives, detail);
  }
  if (plan == nullptr || plan->generated_exchange == nullptr ||
      !plan->generated_exchange->force_capability) {
    detail = "prepared Direct owner has no retained shell derivative lease";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  return direct_jk_guard(plan, detail, [&] {
    direct_jk_require(plan->diagnostic.batch_size == 1,
                      "resident shell RSH derivative requires one prepared item");
    direct_jk_require(plan->diagnostic.derivative_order >= 1,
                      "direct shell first derivatives were not retained");
    direct_jk_require(
        std::isfinite(coulomb_coefficient) && std::isfinite(short_exchange_coefficient) &&
            std::isfinite(long_exchange_coefficient) && std::isfinite(omega) && omega > 0.0,
        "nonfinite resident shell RSH derivative coefficient");
    const auto n = plan->diagnostic.nbf;
    direct_jk_require(density != nullptr && matrix_elements == n * n,
                      "resident shell RSH derivative density shape is invalid");
    const bool unrestricted = spin == FockSpin::Unrestricted;
    direct_jk_require(unrestricted ? beta != nullptr : beta == nullptr,
                      "resident shell RSH derivative spin storage is invalid");
    runtime::CudaDeviceScope device_scope(plan->device_id, direct_jk_check);
    direct_jk_check(cuda_execution::execute_generated_rsh_energy_derivatives(
        *plan->generated_exchange, unrestricted, density, beta, coulomb_coefficient,
        short_exchange_coefficient, long_exchange_coefficient, omega, derivatives));
    direct_jk_finite_result(derivatives);
  });
}
generativeqc_status consume_cuda_direct_shell_rsh_energy_derivatives_device(
    CudaDirectJkPlan* plan, FockSpin spin, double coulomb_coefficient,
    double short_exchange_coefficient, double long_exchange_coefficient, double omega,
    const double* density, const double* beta, std::size_t matrix_elements,
    const CudaDerivativeSourceConsumer& consumer, std::string& detail) {
  // The default composed provider submits full J/K separately and borrows only
  // this qualified isolated LR shell row. General fused shell RSH sources
  // remain unqualified; publish the general provider's gradient convention.
  if (omega != 0.3 || coulomb_coefficient != 0.0 || short_exchange_coefficient != 0.0)
    return consume_cuda_direct_rsh_energy_derivatives_device(
        plan, spin, coulomb_coefficient, short_exchange_coefficient, long_exchange_coefficient,
        omega, density, beta, matrix_elements, consumer, detail);
  if (plan == nullptr || plan->generated_exchange == nullptr ||
      !plan->generated_exchange->force_capability) {
    detail = "prepared Direct owner has no retained shell derivative lease";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  // Reject capture before entering the failure drain: synchronizing a captured
  // stream would invalidate the caller's graph even though no work was submitted.
  runtime::CudaDeviceScope device_scope(plan->device_id, std::nothrow);
  auto capture_error = device_scope.status();
  cudaStreamCaptureStatus capture{};
  if (capture_error == cudaSuccess) capture_error = cudaStreamIsCapturing(plan->stream, &capture);
  if (capture_error != cudaSuccess) {
    detail = cudaGetErrorString(capture_error);
    return source_cuda_status(capture_error);
  }
  if (capture != cudaStreamCaptureStatusNone) {
    detail = "resident shell derivatives require an ordinary noncapturing stream";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  return direct_jk_guard(plan, detail, [&] {
    direct_jk_require(plan->diagnostic.batch_size == 1,
                      "resident shell RSH derivative requires one prepared item");
    direct_jk_require(plan->diagnostic.derivative_order >= 1,
                      "direct shell first derivatives were not retained");
    direct_jk_require(
        std::isfinite(coulomb_coefficient) && std::isfinite(short_exchange_coefficient) &&
            std::isfinite(long_exchange_coefficient) && std::isfinite(omega) && omega > 0.0,
        "nonfinite resident shell RSH derivative coefficient");
    const auto n = plan->diagnostic.nbf;
    direct_jk_require(density != nullptr && matrix_elements == n * n,
                      "resident shell RSH derivative density shape is invalid");
    const bool unrestricted = spin == FockSpin::Unrestricted;
    direct_jk_require(unrestricted ? beta != nullptr : beta == nullptr,
                      "resident shell RSH derivative spin storage is invalid");
    try {
      direct_jk_check(cuda_execution::consume_generated_rsh_energy_derivatives(
          *plan->generated_exchange, unrestricted, density, beta, coulomb_coefficient,
          short_exchange_coefficient, long_exchange_coefficient, omega, consumer));
    } catch (const generativeqc::Error& error) {
      // Keep callback driver/status failures distinct from invalid source input.
      throw DirectJkFailure{error.status(), error.what()};
    }
  });
}

/** Values and RSH forces share the same geometry-only admission schedule. */
static void direct_rsh_derivatives(CudaDirectJkPlan* plan, std::size_t item, double cj,
                                   double short_ck, double long_ck, bool unrestricted, double omega,
                                   const double* density, const double* beta) {
  if (plan->canonical_pairs) {
    if (plan->canonical_cartesian) {
      direct_jk_canonical_density(plan, unrestricted, density, beta, item, 1U);
      const auto source_dimension = static_cast<std::size_t>(plan->canonical_batch.nbf);
      const auto matrix = direct_jk_product(source_dimension, source_dimension);
      // The derivative helper adds item*matrix. UKS storage is interleaved,
      // so this additional item offset selects the correct alpha/beta blocks.
      density = plan->canonical_density + (unrestricted ? item * matrix : 0U);
      beta = unrestricted ? density + matrix : nullptr;
    }
    if (plan->canonical_work_count)
      direct_jk_check(
          cudaMemsetAsync(plan->canonical_work_count, 0, 2U * sizeof(std::uint64_t), plan->stream));
    const auto& offsets = plan->canonical_pair_offsets[item];
    for (unsigned first = 0; first < 7U; ++first)
      for (unsigned second = 0; second <= first; ++second) {
        launch_canonical_rsh_derivative_kernel(
            plan->stream, plan->canonical_batch, plan->canonical_cartesian,
            static_cast<std::int32_t>(item), first + second, plan->canonical_pairs,
            direct_jk_pair_rows(plan, second, offsets[first]), offsets[first],
            offsets[first + 1U] - offsets[first], offsets[second],
            offsets[second + 1U] - offsets[second], first == second, plan->coordinate_elements, cj,
            short_ck, long_ck, unrestricted, omega, plan->screening_tolerance,
            plan->canonical_bounds, density, beta, plan->derivative, plan->canonical_work_count);
        direct_jk_check(cudaGetLastError());
      }
  } else {
    launch_independent_rsh_derivative_kernel(
        static_cast<unsigned>(plan->coordinates_per_item), kIndependentJkThreads, 0, plan->stream,
        plan->batch, plan->coordinates_per_item, item, plan->coordinate_elements, cj, short_ck,
        long_ck, unrestricted, omega, plan->screening_tolerance, plan->bounds, density, beta,
        plan->derivative);
    direct_jk_check(cudaGetLastError());
  }
}

generativeqc_status consume_cuda_direct_rsh_energy_derivatives_device(
    CudaDirectJkPlan* plan, FockSpin spin, double coulomb_coefficient,
    double short_exchange_coefficient, double long_exchange_coefficient, double omega,
    const double* density, const double* beta, std::size_t matrix_elements,
    const CudaDerivativeSourceConsumer& consumer, std::string& detail) {
  if (plan == nullptr || !consumer) {
    detail = "resident general RSH derivatives require an owner and consumer";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  runtime::CudaDeviceScope device_scope(plan->device_id, std::nothrow);
  auto capture_error = device_scope.status();
  cudaStreamCaptureStatus capture{};
  if (capture_error == cudaSuccess) capture_error = cudaStreamIsCapturing(plan->stream, &capture);
  if (capture_error != cudaSuccess) {
    detail = cudaGetErrorString(capture_error);
    return source_cuda_status(capture_error);
  }
  if (capture != cudaStreamCaptureStatusNone) {
    detail = "resident general RSH derivatives require an ordinary noncapturing stream";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  return direct_jk_guard(plan, detail, [&] {
    direct_jk_require(plan->diagnostic.batch_size == 1 && plan->diagnostic.derivative_order >= 1 &&
                          plan->derivative != nullptr,
                      "resident general RSH derivative capability is unavailable");
    direct_jk_require(
        std::isfinite(coulomb_coefficient) && std::isfinite(short_exchange_coefficient) &&
            std::isfinite(long_exchange_coefficient) && std::isfinite(omega) && omega > 0.0,
        "nonfinite resident general RSH derivative coefficient");
    const auto n = plan->diagnostic.nbf;
    direct_jk_require(density != nullptr && matrix_elements == n * n,
                      "resident general RSH derivative density shape is invalid");
    const bool unrestricted = spin == FockSpin::Unrestricted;
    direct_jk_require(unrestricted ? beta != nullptr : beta == nullptr,
                      "resident general RSH derivative spin storage is invalid");
    const auto coordinates = plan->coordinates_per_item;
    direct_jk_require(plan->coordinate_elements == coordinates,
                      "resident general RSH derivative rows are not contiguous");
    runtime::cuda_trace::TraceOperation trace("direct_rsh_force_general_fallback", plan->stream,
                                              {1, n, 0, true, true});
    for (unsigned source = 0; source < 3; ++source)
      direct_jk_check(cudaMemsetAsync(plan->derivative + source * coordinates, 0,
                                      coordinates * sizeof(double), plan->stream));
    if (coulomb_coefficient != 0.0 || short_exchange_coefficient != 0.0 ||
        long_exchange_coefficient != 0.0)
      direct_rsh_derivatives(plan, 0, coulomb_coefficient, short_exchange_coefficient,
                             long_exchange_coefficient, unrestricted, omega, density, beta);
    runtime::cuda_trace::trace_counter("source_channels", 3);
    runtime::cuda_trace::trace_counter("device_to_host_bytes", 0);
    runtime::cuda_trace::trace_counter("host_to_device_bytes", 0);
    try {
      consumer({CudaDerivativeSourceKind::RangeSeparatedJk,
                CudaDerivativeConvention::EnergyGradient, plan->device_id,
                reinterpret_cast<void*>(plan->stream), plan->derivative, coordinates, 3});
    } catch (const generativeqc::Error& error) {
      throw DirectJkFailure{error.status(), error.what()};
    }
  });
}

generativeqc_status execute_cuda_direct_rsh_energy_derivatives_device(
    CudaDirectJkPlan* plan, FockSpin spin, double coulomb_coefficient,
    double short_exchange_coefficient, double long_exchange_coefficient, double omega,
    const double* density, const double* beta, std::size_t matrix_elements,
    std::vector<double>& derivatives, std::string& detail) {
  return direct_jk_guard(plan, detail, [&] {
    direct_jk_require(plan != nullptr && plan->diagnostic.batch_size == 1,
                      "resident fused RSH derivative requires one prepared item");
    direct_jk_require(
        std::isfinite(coulomb_coefficient) && std::isfinite(short_exchange_coefficient) &&
            std::isfinite(long_exchange_coefficient) && std::isfinite(omega) && omega >= 0.0,
        "nonfinite resident fused RSH derivative coefficient");
    direct_jk_require(plan->diagnostic.derivative_order >= 1,
                      "direct J/K first derivatives were not retained");
    const auto n = plan->diagnostic.nbf;
    direct_jk_require(density != nullptr && matrix_elements == n * n,
                      "resident fused RSH derivative density shape is invalid");
    const bool unrestricted = spin == FockSpin::Unrestricted;
    direct_jk_require(unrestricted ? beta != nullptr : beta == nullptr,
                      "resident fused RSH derivative spin storage is invalid");

    const auto coordinates = plan->coordinates_per_item;
    std::vector<double> result(3 * coordinates);
    if (coulomb_coefficient != 0.0 || short_exchange_coefficient != 0.0 ||
        long_exchange_coefficient != 0.0) {
      runtime::CudaDeviceScope device_scope(plan->device_id, direct_jk_check);
      DirectJkDownloadFence fence{plan->stream};
      for (unsigned source = 0; source < 3; ++source)
        direct_jk_check(cudaMemsetAsync(plan->derivative + source * plan->coordinate_elements, 0,
                                        coordinates * sizeof(double), plan->stream));
      direct_rsh_derivatives(plan, 0, coulomb_coefficient, short_exchange_coefficient,
                             long_exchange_coefficient, unrestricted, omega, density, beta);
      for (unsigned source = 0; source < 3; ++source)
        direct_jk_check(cudaMemcpyAsync(result.data() + source * coordinates,
                                        plan->derivative + source * plan->coordinate_elements,
                                        coordinates * sizeof(double), cudaMemcpyDeviceToHost,
                                        plan->stream));
      fence.complete();
      direct_jk_finite_result(result);
    }
    derivatives = std::move(result);
  });
}

generativeqc_status execute_cuda_direct_rsh_energy_derivatives_item(
    CudaDirectJkPlan* plan, std::size_t item, FockSpin spin, double coulomb_coefficient,
    double short_exchange_coefficient, double long_exchange_coefficient, double omega,
    const std::vector<double>& density, const std::vector<double>& beta,
    std::vector<double>& derivatives, std::string& detail) {
  return direct_jk_guard(plan, detail, [&] {
    direct_jk_require(plan != nullptr && item < plan->diagnostic.batch_size,
                      "invalid fused RSH derivative item");
    direct_jk_require(
        std::isfinite(coulomb_coefficient) && std::isfinite(short_exchange_coefficient) &&
            std::isfinite(long_exchange_coefficient) && std::isfinite(omega) && omega >= 0.0,
        "nonfinite fused RSH derivative coefficient");
    FockBuildSpec spec;
    spec.spin = spin;
    spec.derivative_order = 1;
    spec.coulomb = {true, coulomb_coefficient};
    spec.exchange = {true, short_exchange_coefficient, FockOperator::ShortRange, omega,
                     FockApproximation::Exact};
    spec = direct_jk_spec(plan, spec, density, beta, item, 1);
    direct_jk_require(spec.derivative_order == 1,
                      "direct J/K first derivatives were not requested");
    const std::size_t n = plan->diagnostic.nbf;
    for (const auto* spin_density : {&density, &beta}) {
      if (spin_density->empty()) continue;
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < i; ++j)
          direct_jk_require(
              std::abs((*spin_density)[i * n + j] - (*spin_density)[j * n + i]) <= 1e-10,
              "symmetry-reduced RSH derivatives require symmetric densities");
    }

    const std::size_t coordinates = plan->coordinates_per_item;
    const std::size_t coordinate_offset = item * coordinates;
    const std::size_t matrix_offset = item * plan->diagnostic.nbf * plan->diagnostic.nbf;
    std::vector<double> result(3 * coordinates);
    if (coulomb_coefficient != 0.0 || short_exchange_coefficient != 0.0 ||
        long_exchange_coefficient != 0.0) {
      runtime::CudaDeviceScope device_scope(plan->device_id, direct_jk_check);
      DirectJkDownloadFence fence{plan->stream};
      direct_jk_upload_density(*plan, density, beta, matrix_offset);
      for (unsigned source = 0; source < 3; ++source)
        direct_jk_check(cudaMemsetAsync(
            plan->derivative + source * plan->coordinate_elements + coordinate_offset, 0,
            coordinates * sizeof(double), plan->stream));
      direct_rsh_derivatives(plan, item, coulomb_coefficient, short_exchange_coefficient,
                             long_exchange_coefficient, spec.spin == FockSpin::Unrestricted, omega,
                             plan->density, plan->beta);
      for (unsigned source = 0; source < 3; ++source)
        direct_jk_check(cudaMemcpyAsync(
            result.data() + source * coordinates,
            plan->derivative + source * plan->coordinate_elements + coordinate_offset,
            coordinates * sizeof(double), cudaMemcpyDeviceToHost, plan->stream));
      fence.complete();
      direct_jk_finite_result(result);
    }
    derivatives = std::move(result);
  });
}

}  // namespace generativeqc::scf
