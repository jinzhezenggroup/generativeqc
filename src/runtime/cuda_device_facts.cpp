#include "runtime/cuda_device_facts.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <utility>

#include "runtime/cuda_provider_identity.hpp"
#include "runtime/cuda_stack_lease.hpp"
#include "runtime/loaded_provider_identity.hpp"

#if defined(__linux__) && !GENERATIVEQC_CUDA_PROVIDER_CUMETAL
#include <cuda.h>
#include <dlfcn.h>
#endif

namespace generativeqc::runtime {

CudaProviderIdentityObservation observe_cuda_provider_identity(
    std::uint8_t providers, const std::array<const void*, 3>& execution_symbols) {
  CudaProviderIdentityObservation result;
#if defined(__linux__) && !GENERATIVEQC_CUDA_PROVIDER_CUMETAL
  if (providers > 3) return result;
  constexpr const char* libraries[]{"libcudart.so.12", "libcublas.so.12", "libcusolver.so.11",
                                    "libcuda.so.1"};
  constexpr const char* symbols[]{"cudaRuntimeGetVersion", "cublasCreate_v2", "cusolverDnCreate",
                                  "cuCtxGetId"};
  CudaProviderIdentity identity;
  identity.provider = CudaProviderKind::Nvidia;
  identity.providers = providers;
  for (unsigned index = 0; index != 4; ++index) {
    if ((index == 1 && !(providers & 1)) || (index == 2 && !(providers & 2))) continue;
    if (index != 3 && !execution_symbols[index]) return result;
    auto loaded = loaded_provider_identity(libraries[index], symbols[index],
                                           index == 3 ? nullptr : execution_symbols[index]);
    result.loaded_status = loaded.status;
    if (loaded.status != LoadedIdentityStatus::available) return result;
    identity.build_ids[index] = std::move(loaded.build_id);
    result.library_pins[index] = std::move(loaded.library_pin);
  }
  // Compile against the selected SDK's real declarations, but keep these driver
  // capabilities optional/lazy. Taking a decltype creates no static driver link.
  struct Queries {
    decltype(&cuCtxGetCurrent) current{};
    decltype(&cuCtxGetId) id{};
    decltype(&cuCtxGetDevice) device{};
    decltype(&cuDeviceGetUuid_v2) uuid{};
    decltype(&cuDriverGetVersion) driver_version{};
    decltype(&cudaRuntimeGetVersion) runtime_version{};
  } query;
  void* driver = result.library_pins[3].get();
  query.current = reinterpret_cast<decltype(query.current)>(dlsym(driver, "cuCtxGetCurrent"));
  query.id = reinterpret_cast<decltype(query.id)>(dlsym(driver, "cuCtxGetId"));
  query.device = reinterpret_cast<decltype(query.device)>(dlsym(driver, "cuCtxGetDevice"));
  query.uuid = reinterpret_cast<decltype(query.uuid)>(dlsym(driver, "cuDeviceGetUuid_v2"));
  query.driver_version =
      reinterpret_cast<decltype(query.driver_version)>(dlsym(driver, "cuDriverGetVersion"));
  query.runtime_version = reinterpret_cast<decltype(query.runtime_version)>(
      dlsym(result.library_pins[0].get(), "cudaRuntimeGetVersion"));
  if (!query.current || !query.id || !query.device || !query.uuid || !query.driver_version ||
      !query.runtime_version) {
    result.loaded_status = LoadedIdentityStatus::missing_symbol;
    return result;
  }
  const std::pair<const char*, const void*> driver_bindings[]{
      {"cuCtxGetCurrent", reinterpret_cast<const void*>(query.current)},
      {"cuCtxGetId", reinterpret_cast<const void*>(query.id)},
      {"cuCtxGetDevice", reinterpret_cast<const void*>(query.device)},
      {"cuDeviceGetUuid_v2", reinterpret_cast<const void*>(query.uuid)},
      {"cuDriverGetVersion", reinterpret_cast<const void*>(query.driver_version)}};
  for (const auto& [name, address] : driver_bindings) {
    const auto owner = loaded_provider_identity("libcuda.so.1", name, address);
    if (owner.status != LoadedIdentityStatus::available || owner.library_pin.get() != driver ||
        owner.build_id != *identity.build_ids[3]) {
      result.loaded_status = owner.status == LoadedIdentityStatus::available
                                 ? LoadedIdentityStatus::wrong_symbol_owner
                                 : owner.status;
      return result;
    }
  }
  const CurrentContextQueries access{
      &query,
      [](void* state, std::uintptr_t& context) {
        CUcontext value{};
        const auto status = static_cast<Queries*>(state)->current(&value);
        context = reinterpret_cast<std::uintptr_t>(value);
        return static_cast<std::uint32_t>(status);
      },
      [](void* state, std::uintptr_t context, std::uint64_t& id) {
        unsigned long long value{};
        const auto status =
            static_cast<Queries*>(state)->id(reinterpret_cast<CUcontext>(context), &value);
        id = value;
        return static_cast<std::uint32_t>(status);
      },
      [](void* state, int& device) {
        CUdevice value{};
        const auto status = static_cast<Queries*>(state)->device(&value);
        device = value;
        return static_cast<std::uint32_t>(status);
      },
      [](void* state, int device, std::array<unsigned char, 16>& uuid) {
        CUuuid value{};
        const auto status = static_cast<Queries*>(state)->uuid(&value, device);
        std::memcpy(uuid.data(), value.bytes, uuid.size());
        return static_cast<std::uint32_t>(status);
      },
      [](void* state, int& version) {
        return static_cast<std::uint32_t>(static_cast<Queries*>(state)->driver_version(&version));
      },
      [](void* state, int& version) {
        return static_cast<std::uint32_t>(static_cast<Queries*>(state)->runtime_version(&version));
      }};
  const auto before = observe_current_context(access);
  result.status = before.status;
  result.error_domain = before.error_domain;
  result.error_status = before.error_status;
  if (!before.identity) return result;
  const auto after = observe_current_context(access);
  result.status = after.status;
  result.error_domain = after.error_domain;
  result.error_status = after.error_status;
  if (!after.identity) return result;
  if (*before.identity != *after.identity) {
    result.status = ContextIdentityStatus::changed;
    return result;
  }
  identity.context = *after.identity;
  result.identity = std::move(identity);
#else
  (void)providers;
  (void)execution_symbols;
#endif
  return result;
}

namespace {

#if defined(__linux__) && !GENERATIVEQC_CUDA_PROVIDER_CUMETAL
// These optional, stable driver ABI functions supply the two facts absent
// from cudaDeviceGetAttribute. Retain only their library/function lifetime,
// never a device handle, ordinal mapping, memory size or capability record.
struct DriverMetadata {
  int (*device)(int*, int) = nullptr;
  int (*name)(char*, int, int) = nullptr;
  int (*memory)(std::size_t*, int) = nullptr;
};

const DriverMetadata& driver_metadata() noexcept {
  static const DriverMetadata functions = [] {
    DriverMetadata result;
    // Attribute queries have already initialized the selected CUDA provider.
    // Do not introduce an NVIDIA driver into another provider's process. Keep
    // this reference alive with the function pointers until process exit.
    void* library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
    if (library) {
      result.device = reinterpret_cast<decltype(result.device)>(dlsym(library, "cuDeviceGet"));
      result.name = reinterpret_cast<decltype(result.name)>(dlsym(library, "cuDeviceGetName"));
      result.memory =
          reinterpret_cast<decltype(result.memory)>(dlsym(library, "cuDeviceTotalMem_v2"));
    }
    return result;
  }();
  return functions;
}

cudaError_t selected_facts(int device, CudaTargetInfo& target, char (&name)[256],
                           bool& qualified) noexcept {
  // A fallback may consume only its own unsupported-attribute diagnostic.
  // Preserve an earlier runtime/launch failure before issuing a new probe.
  const auto pending = cudaPeekAtLastError();
  if (pending != cudaSuccess) return pending;
  const cudaDeviceAttr attributes[] = {cudaDevAttrComputeCapabilityMajor,
                                       cudaDevAttrComputeCapabilityMinor,
                                       cudaDevAttrWarpSize,
                                       cudaDevAttrMaxThreadsPerBlock,
                                       cudaDevAttrMaxThreadsPerMultiProcessor,
                                       cudaDevAttrMaxBlocksPerMultiprocessor,
                                       cudaDevAttrMaxRegistersPerMultiprocessor,
                                       cudaDevAttrMaxSharedMemoryPerBlock,
                                       cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                       cudaDevAttrMaxSharedMemoryPerMultiprocessor,
                                       cudaDevAttrMultiProcessorCount,
                                       cudaDevAttrSingleToDoublePrecisionPerfRatio,
                                       cudaDevAttrClockRate,
                                       cudaDevAttrMemoryClockRate,
                                       cudaDevAttrGlobalMemoryBusWidth};
  int values[std::size(attributes)]{};
  for (unsigned i = 0; i < std::size(attributes); ++i) {
    const auto error = cudaDeviceGetAttribute(&values[i], attributes[i], device);
    if (error == cudaErrorInvalidValue || error == cudaErrorNotSupported) {
      // Successful property queries do not reset the runtime's last-error slot.
      // Clear the handled probe error so it cannot poison a later launch check,
      // but propagate any different asynchronous failure observed during cleanup.
      const auto cleared = cudaGetLastError();
      return cleared == cudaSuccess || cleared == error ? cudaSuccess : cleared;
    }
    if (error != cudaSuccess) return error;
  }
  const auto& driver = driver_metadata();
  int driver_device = 0;
  std::size_t memory = 0;
  if (!driver.device || !driver.name || !driver.memory || driver.device(&driver_device, device) ||
      driver.name(name, sizeof(name), driver_device) || driver.memory(&memory, driver_device))
    return cudaSuccess;
  target.compute_capability_major = values[0];
  target.compute_capability_minor = values[1];
  target.warp_size = static_cast<unsigned>(values[2]);
  target.maximum_threads_per_block = static_cast<unsigned>(values[3]);
  target.maximum_threads_per_sm = static_cast<unsigned>(values[4]);
  target.maximum_blocks_per_sm = static_cast<unsigned>(values[5]);
  target.registers_per_sm = static_cast<std::size_t>(values[6]);
  target.shared_memory_per_block = static_cast<std::size_t>(values[7]);
  target.shared_memory_per_block_optin = static_cast<std::size_t>(values[8]);
  target.shared_memory_per_sm = static_cast<std::size_t>(values[9]);
  target.multiprocessor_count = static_cast<unsigned>(values[10]);
  target.total_global_memory = memory;
  target.fp32_fp64_ratio = values[11];
  target.clock_rate_khz = static_cast<unsigned>(values[12]);
  target.memory_clock_rate_khz = static_cast<unsigned>(values[13]);
  target.memory_bus_width_bits = static_cast<unsigned>(values[14]);
  qualified = true;
  return cudaSuccess;
}
#else
cudaError_t selected_facts(int, CudaTargetInfo&, char (&)[256], bool&) noexcept {
  return cudaSuccess;
}
#endif

struct StackContextKey {
  int device{-1};
  bool has_context_id{false};
  std::uint64_t context_id{};

  bool operator<(const StackContextKey& other) const noexcept {
    return std::tie(device, has_context_id, context_id) <
           std::tie(other.device, other.has_context_id, other.context_id);
  }
  bool operator==(const StackContextKey& other) const noexcept {
    return std::tie(device, has_context_id, context_id) ==
           std::tie(other.device, other.has_context_id, other.context_id);
  }
  bool operator!=(const StackContextKey& other) const noexcept { return !(*this == other); }
};

// Query the active CUDA context's monotonic driver ID when libcuda is loaded
// so leases and baselines remain isolated across distinct or recreated contexts
// on the same device ordinal. Falls back to device-ordinal keying otherwise.
StackContextKey current_stack_context(int device) noexcept {
  StackContextKey key{device, false, 0};
#if defined(__linux__) && !GENERATIVEQC_CUDA_PROVIDER_CUMETAL
  struct ContextDriver {
    decltype(&cuCtxGetCurrent) current{};
    decltype(&cuCtxGetId) id{};
    bool resolved{false};
  };
  static std::mutex driver_mutex;
  static ContextDriver driver;
  decltype(&cuCtxGetCurrent) current_fn{};
  decltype(&cuCtxGetId) id_fn{};
  {
    std::lock_guard<std::mutex> lock(driver_mutex);
    if (!driver.resolved) {
      if (void* handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD)) {
        driver.current =
            reinterpret_cast<decltype(driver.current)>(dlsym(handle, "cuCtxGetCurrent"));
        driver.id = reinterpret_cast<decltype(driver.id)>(dlsym(handle, "cuCtxGetId"));
        if (driver.current && driver.id) driver.resolved = true;
      }
    }
    current_fn = driver.current;
    id_fn = driver.id;
  }
  if (current_fn && id_fn) {
    CUcontext ctx{};
    unsigned long long id{};
    if (current_fn(&ctx) == 0 && ctx != nullptr && id_fn(ctx, &id) == 0) {
      key.has_context_id = true;
      key.context_id = static_cast<std::uint64_t>(id);
    }
  }
#endif
  return key;
}

struct DeviceStack {
  std::size_t baseline{};
  std::multiset<std::size_t> leases;
  // Track concurrent growth scopes so overlapping non-LIFO scopes do not lock
  // in launch-induced growth introduced by an earlier live scope.
  std::size_t active_growth_scopes{};
  std::size_t pre_growth_external_floor{};
};

struct StackRegistry {
  // Keep driver get/set transactions and lease changes atomic without taking
  // the allocation-ledger lock. Never hold this lock across a kernel launch.
  std::mutex mutex;
  std::map<StackContextKey, DeviceStack> contexts;
};

StackRegistry& stack_registry() {
  // Plan owners may outlive other static objects during process teardown.
  static auto* const registry = new StackRegistry;
  return *registry;
}

void stack_cleanup_status(int device, const char* operation, cudaError_t status) noexcept {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "GenerativeQC CUDA stack management on device %d: %s returned %d\n", device,
               operation, static_cast<int>(status));
  // Recoverable cleanup errors must not poison the caller's next launch check.
  // Leave asynchronous execution failures available to their normal checks.
  if ((status == cudaErrorInvalidValue || status == cudaErrorNotSupported ||
       status == cudaErrorMemoryAllocation) &&
      cudaPeekAtLastError() == status)
    (void)cudaGetLastError();
}

// Called with the registry lock held, after the retiring owner's work drains.
void lower_stack(const StackContextKey& key, const DeviceStack& stack,
                 std::size_t recorded = 0) noexcept {
  const auto largest_lease = stack.leases.empty() ? 0 : *stack.leases.rbegin();
  const auto floor = std::max({recorded, stack.baseline, largest_lease});
  int previous = -1;
  auto status = cudaGetDevice(&previous);
  if (status != cudaSuccess) {
    stack_cleanup_status(key.device, "get device", status);
    return;
  }
  if (previous != key.device) {
    status = cudaSetDevice(key.device);
    if (status != cudaSuccess) {
      stack_cleanup_status(key.device, "select device", status);
      return;
    }
  }
  // Only modify the stack limit if the owning CUDA context is still current on
  // this device; never lower a different or recreated context's stack limit.
  const bool same_context = !key.has_context_id || current_stack_context(key.device) == key;
  if (same_context) {
    std::size_t current{};
    status = cudaDeviceGetLimit(&current, cudaLimitStackSize);
    stack_cleanup_status(key.device, "query limit", status);
    if (status == cudaSuccess && current > floor)
      stack_cleanup_status(key.device, "lower limit",
                           cudaDeviceSetLimit(cudaLimitStackSize, floor));
  }
  if (previous != key.device)
    stack_cleanup_status(key.device, "restore device", cudaSetDevice(previous));
}

}  // namespace

void cuda_record_stack_baseline(int device) {
  auto& registry = stack_registry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  std::size_t current{};
  const auto status = cudaDeviceGetLimit(&current, cudaLimitStackSize);
  if (status != cudaSuccess) {
    stack_cleanup_status(device, "record baseline", status);
    return;
  }
  const auto key = current_stack_context(device);
  registry.contexts.try_emplace(key, DeviceStack{current, {}, 0, 0});
}

CudaStackLease::~CudaStackLease() noexcept { reset(); }

CudaStackLease::CudaStackLease(CudaStackLease&& other) noexcept
    : device_(std::exchange(other.device_, -1)),
      has_context_id_(std::exchange(other.has_context_id_, false)),
      context_id_(std::exchange(other.context_id_, 0)),
      minimum_bytes_(other.minimum_bytes_) {}

CudaStackLease& CudaStackLease::operator=(CudaStackLease&& other) noexcept {
  if (this != &other) {
    reset();
    device_ = std::exchange(other.device_, -1);
    has_context_id_ = std::exchange(other.has_context_id_, false);
    context_id_ = std::exchange(other.context_id_, 0);
    minimum_bytes_ = other.minimum_bytes_;
  }
  return *this;
}

cudaError_t CudaStackLease::acquire(std::size_t minimum_bytes) {
  int device = -1;
  auto status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  auto& registry = stack_registry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  std::size_t current{};
  status = cudaDeviceGetLimit(&current, cudaLimitStackSize);
  if (status != cudaSuccess) return status;
  const auto key = current_stack_context(device);
  if (device_ >= 0) {
    const StackContextKey owned{device_, has_context_id_, context_id_};
    if (key != owned || minimum_bytes != minimum_bytes_) return cudaErrorInvalidValue;
    return current >= minimum_bytes ? cudaSuccess
                                    : cudaDeviceSetLimit(cudaLimitStackSize, minimum_bytes);
  }
  auto& stack = registry.contexts.try_emplace(key, DeviceStack{current, {}, 0, 0}).first->second;
  const auto lease = stack.leases.insert(minimum_bytes);
  if (current < minimum_bytes) {
    status = cudaDeviceSetLimit(cudaLimitStackSize, minimum_bytes);
    if (status != cudaSuccess) {
      stack.leases.erase(lease);
      return status;
    }
  }
  device_ = key.device;
  has_context_id_ = key.has_context_id;
  context_id_ = key.context_id;
  minimum_bytes_ = minimum_bytes;
  return cudaSuccess;
}

void CudaStackLease::reset() noexcept {
  if (device_ < 0) return;
  const StackContextKey key{std::exchange(device_, -1), std::exchange(has_context_id_, false),
                            std::exchange(context_id_, 0)};
  auto& registry = stack_registry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  auto it = registry.contexts.find(key);
  if (it == registry.contexts.end()) return;
  auto& stack = it->second;
  auto lease_it = stack.leases.find(minimum_bytes_);
  if (lease_it != stack.leases.end()) stack.leases.erase(lease_it);
  // Preserve any active growth scope's pre-growth external floor so releasing
  // a lease during a live growth scope never lowers below the pre-launch limit.
  const std::size_t floor_hint =
      stack.active_growth_scopes == 0 ? 0 : stack.pre_growth_external_floor;
  lower_stack(key, stack, floor_hint);
}

cudaError_t CudaStackGrowthScope::begin() {
  if (device_ >= 0) return cudaErrorInvalidValue;
  int device = -1;
  auto status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  auto& registry = stack_registry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  status = cudaDeviceGetLimit(&recorded_bytes_, cudaLimitStackSize);
  if (status != cudaSuccess) return status;
  const auto key = current_stack_context(device);
  auto& stack =
      registry.contexts.try_emplace(key, DeviceStack{recorded_bytes_, {}, 0, 0}).first->second;
  if (stack.active_growth_scopes == 0) {
    const auto largest_lease = stack.leases.empty() ? 0 : *stack.leases.rbegin();
    const auto managed_floor = std::max(stack.baseline, largest_lease);
    stack.pre_growth_external_floor = recorded_bytes_ > managed_floor ? recorded_bytes_ : 0;
  }
  ++stack.active_growth_scopes;
  device_ = key.device;
  has_context_id_ = key.has_context_id;
  context_id_ = key.context_id;
  return cudaSuccess;
}

CudaStackGrowthScope::~CudaStackGrowthScope() noexcept {
  if (device_ < 0) return;
  const StackContextKey key{std::exchange(device_, -1), std::exchange(has_context_id_, false),
                            std::exchange(context_id_, 0)};
  auto& registry = stack_registry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  auto it = registry.contexts.find(key);
  if (it == registry.contexts.end()) return;
  auto& stack = it->second;
  if (stack.active_growth_scopes > 0) --stack.active_growth_scopes;
  const std::size_t floor_hint = stack.active_growth_scopes == 0
                                     ? std::exchange(stack.pre_growth_external_floor, 0)
                                     : recorded_bytes_;
  lower_stack(key, stack, floor_hint);
}

cudaError_t cuda_device_facts(int device, CudaTargetInfo& target, char (&name)[256]) noexcept {
  target = {};
  std::memset(name, 0, sizeof(name));
  CudaTargetInfo candidate{};
  char candidate_name[256]{};
  bool qualified = false;
  const auto status = selected_facts(device, candidate, candidate_name, qualified);
  if (status != cudaSuccess) return status;
  if (!qualified) {
    // Unsupported attributes and unavailable driver metadata
    // all retain the provider's complete, authoritative property query.
    cudaDeviceProp properties{};
    const auto error = cudaGetDeviceProperties(&properties, device);
    if (error != cudaSuccess) return error;
    candidate = cuda_target_info_from_properties(properties);
    std::memcpy(candidate_name, properties.name, sizeof(candidate_name));
  }
  candidate_name[sizeof(candidate_name) - 1] = '\0';
  target = candidate;
  std::memcpy(name, candidate_name, sizeof(name));
  return cudaSuccess;
}

}  // namespace generativeqc::runtime
