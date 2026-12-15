// Exercise the actual C API publisher and resource owner with metadata-only factories.
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include "api/device_resources.hpp"
#include "api/handles.hpp"
#include "api/ks_cpu_df_host_budget.hpp"
#include "api/provider_initialization_intent.hpp"
#include "dft/dispersion/d4_resources.hpp"
#include "dft/grid.hpp"
#include "integrals/ecp.hpp"
#include "methods/dft_method_preparation.hpp"
#include "methods/named_ks_catalog.hpp"
#include "methods/provider_initialization_intent.hpp"
#include "methods/provider_initialization_lifetime.hpp"
#include "molecule/basis.hpp"
#include "runtime/resource_ledger.hpp"
#include "scf/density_fitting.hpp"
#include "scf/preliminary_guess.hpp"
#include "scf/stationary_integral_gradient.hpp"

namespace {
std::weak_ptr<generativeqc::runtime::DeviceResourceLedger> ledger_witness;
unsigned created{}, destroyed{};
bool destructor_had_live_ledger{};
constexpr std::size_t reservation = 64;
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
struct MetadataPlan : generativeqc::methods::PreparedCalculation,
                      generativeqc::methods::ProviderInitializationCloseable {
  generativeqc::runtime::DeviceProviderAllowance allowance{0, reservation};
  MetadataPlan() {
    ++created;
    require(generativeqc::runtime::active_device_resource_ledger == ledger_witness.lock(),
            "factory did not borrow the selected native owner");
  }
  ~MetadataPlan() override {
    ++destroyed;
    auto ledger = ledger_witness.lock();
    destructor_had_live_ledger = ledger && ledger->provider_reserved == reservation;
  }
  std::size_t atom_count() const noexcept override { return 0; }
  const generativeqc::methods::Capabilities& capabilities() const noexcept override {
    static const generativeqc::methods::Capabilities capabilities{};
    return capabilities;
  }
  generativeqc::methods::Result execute_impl(bool) override {
    throw std::runtime_error("metadata probe must never execute a method");
  }
  generativeqc_status close_provider_initialization_current(std::string&) override {
    return GENERATIVEQC_STATUS_SUCCESS;
  }
};

generativeqc_device_resources* make_resources() {
  const generativeqc_device_resource_buffer_v1 row{4096, 4, 0, 0, 0, 0};
  const generativeqc_device_resource_descriptor descriptor{
      sizeof(descriptor), GENERATIVEQC_ABI_VERSION, &row, 1,
      GENERATIVEQC_DEVICE_RESOURCE_NUMERIC_CAP};
  generativeqc_device_resources* result{};
  require(generativeqc_device_resources_create(&descriptor, &result) == GENERATIVEQC_STATUS_SUCCESS,
          "public metadata owner creation failed");
  ledger_witness = generativeqc::api::device_resource_owner(result);
  return result;
}
}  // namespace

namespace generativeqc::methods {
std::unique_ptr<PreparedCalculation> prepare_calculation(
    core::ContextState&, const core::System&, const generativeqc_method_descriptor&,
    const core::System*, const named_ks::Dispersion* dispersion, std::uint64_t dispersion_bytes,
    std::uint64_t packed_eri_bytes, std::uint64_t shell_eri_cache_bytes, const core::System*,
    const named_ks::Pt2Correlation* pt2) {
  require(!dispersion && !dispersion_bytes && !packed_eri_bytes && !shell_eri_cache_bytes && !pt2,
          "legacy metadata factory received named KS resources");
  return std::make_unique<MetadataPlan>();
}
void prepare_calculation_with_provider_initialization_intent_into(
    core::ContextState& context, const core::System& system,
    const generativeqc_method_descriptor& descriptor, const core::System*,
    scf::ProviderInitializationIntent, std::unique_ptr<PreparedCalculation>& destination) {
  require_provider_initialization_intent_scope(context, system, descriptor);
  destination = std::make_unique<MetadataPlan>();
}
const Capabilities* find_capabilities(generativeqc_method) noexcept { return nullptr; }
namespace named_ks {
// This fixture covers legacy/pending publisher ownership; actual named models
// have their own native catalog and SDK qualification tests.
const Method* find_method(std::string_view) noexcept { std::abort(); }
const Method* cpu_df_energy_program(std::string_view) noexcept { std::abort(); }
const Method* cpu_df_jk_program(std::string_view) noexcept { std::abort(); }
void electronic_options(const Method&, generativeqc_ks_options&) noexcept { std::abort(); }
void validate_bound_basis(const Method&, const core::System&) { std::abort(); }
const Method* cpu_r2scan3c_host_program(std::string_view) noexcept { std::abort(); }
}  // namespace named_ks
namespace detail {
// Any entry into the DF host admission path violates this metadata-only probe.
scf::ScfOptions dft_options(const generativeqc_method_descriptor&, generativeqc_backend,
                            NativeKsExecutionPlan&,
                            std::shared_ptr<const dft::SemilocalPointProgram>) {
  std::abort();
}
dft::GridSpec ks_grid_options(const generativeqc_method_descriptor&, scf::ScfOptions&,
                              const NativeKsExecutionPlan&) {
  std::abort();
}
}  // namespace detail
}  // namespace generativeqc::methods

namespace generativeqc::api {
// The metadata-only publisher must not enter the scientific host planner.
void CpuKsHostAdmission::append_direct_d3(const core::System&) { std::abort(); }
void validate_host_hessian_system(const core::System&, std::string_view) { std::abort(); }
}  // namespace generativeqc::api

extern "C" int generativeqc_resource_ecp_workspace_v1(std::size_t, std::size_t, std::size_t,
                                                      std::size_t, std::size_t, int,
                                                      std::uint64_t*) {
  std::abort();
}

namespace generativeqc::scf {
bool cpu_materialized_df_derivatives_requested() noexcept { std::abort(); }
std::size_t cpu_stationary_direct_integral_gradient_capacity(const core::System&, bool, bool,
                                                             bool) {
  std::abort();
}
namespace initial_guess {
// The fake CUDA context must not enter CPU Direct initial-guess planning.
std::optional<PreliminaryOptions> preliminary_options(const generativeqc_initial_guess_options*) {
  std::abort();
}
void resolve_automatic_preliminary_guess(const core::System&, const ResolvedFockBuild&,
                                         ScfOptions&) {
  std::abort();
}
CpuPreliminaryInventory cpu_direct_preliminary_inventory(const core::System&,
                                                         const PreliminaryOptions&, bool) {
  std::abort();
}
CpuPreliminaryInventory cpu_direct_preliminary_inventory(const CpuPreliminaryBasisShape&,
                                                         const PreliminaryOptions&,
                                                         std::span<const std::int32_t>,
                                                         std::span<const HuckelShellShape>, int,
                                                         std::int64_t, unsigned, bool, unsigned) {
  std::abort();
}
}  // namespace initial_guess
}  // namespace generativeqc::scf

namespace generativeqc::integrals {
std::size_t ecp_workspace_capacity(const core::System&) { std::abort(); }
}  // namespace generativeqc::integrals

namespace generativeqc::dft {
std::size_t grid_point_count(const core::System&, const GridSpec&) { std::abort(); }
namespace dispersion {
// This metadata-only probe must never size the real D4/gCP correction workspace.
R2scan3cCorrectionResourceUsage ks_r2scan3c_resource_usage(generativeqc_backend,
                                                           std::span<const std::uint32_t>) {
  std::abort();
}
}  // namespace dispersion
}  // namespace generativeqc::dft

namespace generativeqc::molecule {
std::size_t ao_count(const core::System&) noexcept { std::abort(); }
std::size_t cartesian_ao_count(const core::System&) noexcept { std::abort(); }
}  // namespace generativeqc::molecule

int main(int argc, char** argv) {
  using namespace generativeqc;
  try {
    require(argc == 2, "integration mode required");
    const std::string mode = argv[1];
    generativeqc_context context;
    context.state.requested_backend = context.state.executed_backend = core::kCudaBackend;
    context.state.device_id = mode == "resource-device-refusal" ? 1 : 0;
    generativeqc_system system;
    system.data.multiplicity = 1;
    generativeqc_method_descriptor descriptor{};
    descriptor.struct_size = sizeof(descriptor);
    descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
    descriptor.method = GENERATIVEQC_METHOD_MP2;
    auto* resources = make_resources();
    generativeqc_calculation* calculation{};
    if (mode == "resource-retention") {
      require(generativeqc_calculation_prepare_with_device_resources(&context, &system, &descriptor,
                                                                     resources, &calculation) ==
                  GENERATIVEQC_STATUS_SUCCESS,
              "shared resource preparation failed");
      require(calculation && calculation->resource_ledger == ledger_witness.lock() &&
                  !runtime::active_device_resource_ledger &&
                  !context.provider_initialization_calculation,
              "shared publisher or native scope ownership changed");
      generativeqc_device_resources_destroy(resources);
      generativeqc_device_resources* reopened{};
      require(generativeqc_calculation_get_device_resources(calculation, &reopened) ==
                  GENERATIVEQC_STATUS_SUCCESS,
              "prepared owner did not survive initial metadata close");
      generativeqc_device_resource_diagnostic diagnostic{};
      diagnostic.struct_size = sizeof(diagnostic);
      diagnostic.abi_version = GENERATIVEQC_ABI_VERSION;
      require(generativeqc_device_resources_read(reopened, &diagnostic) ==
                      GENERATIVEQC_STATUS_SUCCESS &&
                  diagnostic.provider_reserved_bytes == reservation,
              "actual provider allowance was lost after metadata close");
      generativeqc_device_resources_destroy(reopened);
      require(!ledger_witness.expired(), "calculation lost its native owner");
      generativeqc_calculation_destroy(calculation);
      require(destructor_had_live_ledger && ledger_witness.expired(),
              "plan/allowance did not retire before the retained native ledger");
    } else if (mode == "pending-unknown-ledger") {
      {
        runtime::DeviceResourceScope outer(api::device_resource_owner(resources));
        const auto status = api::prepare_calculation_with_provider_initialization_intent(
            &context, &system, &descriptor, scf::ProviderInitializationIntent(512ULL << 20),
            &calculation);
        require(status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED && !calculation &&
                    !context.provider_initialization_calculation && created == 0 &&
                    runtime::active_device_resource_ledger == ledger_witness.lock() &&
                    ledger_witness.lock()->provider_reserved == 0 &&
                    context.last_detail.find("unknown active ledger accounting basis") !=
                        std::string::npos,
                "unknown ledger basis was accepted, reclassified or silently unbound");
      }
      require(!runtime::active_device_resource_ledger, "outer native binding leaked");
      generativeqc_device_resources_destroy(resources);
      require(ledger_witness.expired(), "rejected candidate retained an empty ledger");
    } else if (mode == "resource-device-refusal") {
      require(generativeqc_calculation_prepare_with_device_resources(&context, &system, &descriptor,
                                                                     resources, &calculation) ==
                      GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
                  !calculation && !runtime::active_device_resource_ledger,
              "device mismatch reached a factory or leaked a binding");
      generativeqc_named_ks_descriptor named{};
      named.struct_size = sizeof(named);
      named.abi_version = GENERATIVEQC_ABI_VERSION;
      require(generativeqc_calculation_prepare_named_ks_with_device_resources_v1(
                  &context, &system, &descriptor, &named, resources, &calculation) ==
                      GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
                  !calculation && !runtime::active_device_resource_ledger && created == 0,
              "named preparation bypassed resource admission or leaked a binding");
      generativeqc_device_resources_destroy(resources);
      require(ledger_witness.expired(), "refused resource metadata was retained");
    } else {
      throw std::runtime_error("unknown integration mode");
    }
    require(api::provider_initialization_intent_capabilities() == 0,
            "optional capability was enabled");
    std::cout << "RECONCILED_PREPARED_RESOURCE_HOST_PASS " << mode << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}
