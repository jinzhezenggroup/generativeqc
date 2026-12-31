#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

#include "generativeqc/generativeqc.h"
#include "generativeqc/generativeqc.hpp"

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#if GENERATIVEQC_HAS_CUDA
extern "C" void ks_cuda_fail_next_runtime_for_test_v1();
extern "C" void xc_cuda_fail_next_runtime_for_test_v1();
extern "C" void xc_cuda_fail_next_allocation_for_test_v1();
#endif

extern "C" generativeqc_status generativeqc_ks_batch_supported_properties_v1(
    const generativeqc_batch* batch, std::uint32_t index, generativeqc_property_flags* output);

namespace {
// Fail exactly one grid-coordinate allocation after warm-state import. This
// executable-only interposition exercises real constructor unwinding without
// adding fault controls to the production API or exhausting machine memory.
thread_local std::size_t fail_allocation_bytes = 0;
thread_local std::exception_ptr fail_allocation_error;
thread_local unsigned fail_allocation_skip = 0;

}  // namespace

void* operator new(std::size_t bytes) {
  if (bytes && bytes == fail_allocation_bytes &&
      (fail_allocation_skip == 0 || --fail_allocation_skip == 0)) {
    fail_allocation_bytes = 0;
    if (fail_allocation_error) std::rethrow_exception(fail_allocation_error);
    throw std::bad_alloc();
  }
  if (void* pointer = std::malloc(bytes ? bytes : 1)) return pointer;
  throw std::bad_alloc();
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }

namespace {

// Independent PySCF 2.14.0 / Libxc 7.0.0, the exact Fixture basis below,
// H2 at +/-0.7 Bohr, level 3 Treutler-Ahlrichs/NWChem, original Becke with
// Treutler radii adjustment, no density pruning, conv_tol=1e-14 and
// conv_tol_grad=1e-11. Each H contributes 9808 grid points.
constexpr std::size_t kDefaultH2GridPoints = 2 * 9808;
constexpr double kDefaultH2LdaEnergy = -1.1210178610540238;
constexpr double kDefaultH2PbeEnergy = -1.1520643724196136;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct Fixture {
  generativeqc_context* context{};
  generativeqc_system* system{};

  explicit Fixture(generativeqc_backend backend = GENERATIVEQC_BACKEND_CPU_REFERENCE,
                   int charge = 0, std::uint32_t multiplicity = 1) {
    generativeqc_context_descriptor context_descriptor{sizeof(generativeqc_context_descriptor),
                                                       GENERATIVEQC_ABI_VERSION, 0, backend};
    require(
        generativeqc_context_create(&context_descriptor, &context) == GENERATIVEQC_STATUS_SUCCESS,
        "DFT context creation failed");
    system = create_system(context, charge, multiplicity);
  }

  static generativeqc_system* create_system(generativeqc_context* context, int charge = 0,
                                            std::uint32_t multiplicity = 1) {
    const std::array<generativeqc_atom, 2> atoms{{
        {1, 0.0, 0.0, -0.7},
        {1, 0.0, 0.0, 0.7},
    }};
    const std::array<generativeqc_primitive, 6> primitives{{
        {3.425250914, 0.1543289673},
        {0.6239137298, 0.5353281423},
        {0.168855404, 0.4446345422},
        {3.425250914, 0.1543289673},
        {0.6239137298, 0.5353281423},
        {0.168855404, 0.4446345422},
    }};
    const std::array<generativeqc_shell, 2> shells{{{0, 0, 0, 3}, {1, 0, 3, 3}}};
    generativeqc_system_descriptor descriptor{sizeof(generativeqc_system_descriptor),
                                              GENERATIVEQC_ABI_VERSION,
                                              atoms.data(),
                                              static_cast<uint32_t>(atoms.size()),
                                              shells.data(),
                                              static_cast<uint32_t>(shells.size()),
                                              primitives.data(),
                                              static_cast<uint32_t>(primitives.size()),
                                              charge,
                                              multiplicity,
                                              GENERATIVEQC_BASIS_CARTESIAN};
    generativeqc_system* created = nullptr;
    require(
        generativeqc_system_create(context, &descriptor, &created) == GENERATIVEQC_STATUS_SUCCESS,
        "DFT system creation failed");
    return created;
  }

  ~Fixture() {
    generativeqc_system_destroy(system);
    generativeqc_context_destroy(context);
  }
};

generativeqc_method_descriptor lda_method() {
  return {sizeof(generativeqc_method_descriptor),
          GENERATIVEQC_ABI_VERSION,
          GENERATIVEQC_METHOD_LDA_RKS,
          200,
          8,
          1.0e-12,
          1.0e-10,
          1.0e-12,
          GENERATIVEQC_DENSITY_FITTING_NONE,
          nullptr,
          1.0e-10,
          0};
}

void ks_short_method_descriptor_rejected() {
#if defined(__unix__) || defined(__APPLE__)
  // Validation must reject a short allocation from its advertised size before
  // any current-layout suffix is read.
  const auto page_size = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
  require(page_size > sizeof(generativeqc_method_descriptor), "invalid system page size");
  struct Pages {
    void* address;
    std::size_t bytes;
    ~Pages() { munmap(address, bytes); }
  };
  void* address =
      mmap(nullptr, 2 * page_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(address != MAP_FAILED, "cannot allocate guarded descriptor pages");
  Pages pages{address, 2 * page_size};
  auto* boundary = static_cast<unsigned char*>(address) + page_size;
  require(mprotect(boundary, page_size, PROT_NONE) == 0,
          "cannot protect the absent descriptor suffix");
  Fixture fixture;
  for (const auto size : {offsetof(generativeqc_method_descriptor, density_fitting_mode),
                          offsetof(generativeqc_method_descriptor, precision_mode)}) {
    auto method = lda_method();
    method.struct_size = static_cast<std::uint32_t>(size);
    auto* truncated = reinterpret_cast<generativeqc_method_descriptor*>(boundary - size);
    std::memcpy(truncated, &method, size);
    generativeqc_calculation* calculation = nullptr;
    require(generativeqc_calculation_prepare(fixture.context, fixture.system, truncated,
                                             &calculation) == GENERATIVEQC_STATUS_ABI_MISMATCH,
            "short method descriptor was accepted");
    generativeqc_system* systems[]{fixture.system};
    generativeqc_batch* batch = nullptr;
    require(generativeqc_batch_prepare(fixture.context, systems, 1, truncated, 0, &batch) ==
                GENERATIVEQC_STATUS_ABI_MISMATCH,
            "short batch method descriptor was accepted");
  }
#endif
}

void ks_option_snapshot() {
  require(generativeqc_ks_options_version() == 1, "semantic KS option ABI unavailable");
  Fixture fixture;
  auto method = lda_method();
  std::array<double, 119> radii;
  radii.fill(1.0);
  radii[1] = 1.3;
  const std::array<generativeqc_ks_semilocal_component, 2> components{
      {{"LDA_X", 1.0}, {"LDA_C_PW", 1.0}}};
  generativeqc_ks_options options{};
  options.struct_size = sizeof(options);
  options.abi_version = GENERATIVEQC_ABI_VERSION;
  options.scf_domain = "semilocal-scaled-v1/pbe-spin-c2-1e-18";
  options.grid_version = 1;
  options.radial_points = 32;
  options.angular_polar = 10;
  options.angular_azimuth = 20;
  options.partition_iterations = 2;
  options.coincident_tolerance = 1e-12;
  options.tile_points = 31;
  options.element_radii = radii.data();
  options.element_radius_count = radii.size();
  options.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED;
  options.spin_channels = 1;
  options.semilocal_components = components.data();
  options.semilocal_component_count = components.size();
  method.ks_options = &options;
  generativeqc_calculation* calculation = nullptr;
  require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                           &calculation) == GENERATIVEQC_STATUS_SUCCESS,
          "custom semantic KS preparation failed");
  options.radial_points = 0;
  radii[1] = std::numeric_limits<double>::quiet_NaN();
  generativeqc_result_descriptor result{
      sizeof(generativeqc_result_descriptor), GENERATIVEQC_ABI_VERSION, 0, nullptr, 0, 0, 0, 0, 0,
      GENERATIVEQC_BACKEND_CPU_REFERENCE};
  require(generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS,
          "KS consumed caller options after prepare");
  const double energy = result.energy;
  require(generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS &&
              std::abs(result.energy - energy) < 1e-11,
          "KS snapshot replay changed");
  generativeqc_calculation_destroy(calculation);
  options.struct_size = 8;
  calculation = nullptr;
  require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                           &calculation) == GENERATIVEQC_STATUS_ABI_MISMATCH,
          "truncated semantic KS snapshot accepted");
  options.struct_size = sizeof(options);
  options.scf_domain = "not-a-qualified-domain";
  require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                           &calculation) == GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "unknown KS domain policy accepted");
  method.method = GENERATIVEQC_METHOD_RHF;
  options.scf_domain = "semilocal-scaled-v1/pbe-spin-c2-1e-18";
  require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                           &calculation) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "HF ignored a KS model option");
}

void ks_option_semantic_plan() {
  Fixture fixture;
  auto method = lda_method();
  method.method = GENERATIVEQC_METHOD_PBE_RKS;
  const std::array<generativeqc_ks_semilocal_component, 2> components{
      {{"GGA_X_PBE", 1.0}, {"GGA_C_PBE", 1.0}}};
  std::array<generativeqc_ks_exchange_term, 2> exchange{{
      {GENERATIVEQC_KS_EXCHANGE_SHORT_RANGE, 0.2, 0.3, -0.1},
      {GENERATIVEQC_KS_EXCHANGE_LONG_RANGE, 0.8, 0.3, -0.4},
  }};
  generativeqc_ks_options options{};
  options.struct_size = sizeof(options);
  options.abi_version = GENERATIVEQC_ABI_VERSION;
  options.scf_domain = "semilocal-scaled-v1/pbe-spin-c2-1e-18";
  options.grid_version = 1;
  options.radial_points = 32;
  options.angular_polar = 10;
  options.angular_azimuth = 20;
  options.partition_iterations = 2;
  options.coincident_tolerance = 1e-12;
  options.tile_points = 31;
  options.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED;
  options.spin_channels = 1;
  options.semilocal_components = components.data();
  options.semilocal_component_count = components.size();
  options.exchange_terms = exchange.data();
  options.exchange_term_count = exchange.size();
  method.ks_options = &options;
  generativeqc_calculation* calculation = nullptr;
  require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                           &calculation) == GENERATIVEQC_STATUS_SUCCESS,
          "semantic range exchange did not attach the native two-Fock consumer");
  generativeqc_result_descriptor result{
      sizeof(generativeqc_result_descriptor), GENERATIVEQC_ABI_VERSION, 0, nullptr, 0, 0, 0, 0, 0,
      GENERATIVEQC_BACKEND_CPU_REFERENCE};
  require(generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS &&
              std::isfinite(result.energy),
          "semantic range exchange failed through the native two-Fock endpoint");
  generativeqc_calculation_destroy(calculation);
  calculation = nullptr;
  exchange[0].fock_coefficient = -0.2;
  require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                           &calculation) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "semantic range exchange accepted an inconsistent K coefficient");
  exchange[0].fock_coefficient = -0.1;
  exchange[1].omega = 0.31;
  require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                           &calculation) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "semantic range exchange accepted mismatched SR/LR omega");
}

void automatic_libxc_semilocal_plan() {
  Fixture fixture;
  auto method = lda_method();
  // The public method ID selects the DFT provider; the compiler-owned KS
  // descriptor below carries the actual semilocal scientific identity.
  method.method = GENERATIVEQC_METHOD_PBE_RKS;
  std::array<generativeqc_ks_semilocal_component, 1> components{{{"GGA_X_APBE", 1.0}}};
  generativeqc_ks_options options{};
  options.struct_size = sizeof(options);
  options.abi_version = GENERATIVEQC_ABI_VERSION;
  options.scf_domain = "libxc-7.0/work-semilocal-v1";
  options.grid_version = 1;
  options.radial_points = 1;
  options.angular_polar = 2;
  options.angular_azimuth = 4;
  options.partition_iterations = 3;
  options.coincident_tolerance = 1e-12;
  options.tile_points = 8;
  options.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_HOST_UNFUSED;
  options.spin_channels = 1;
  options.semilocal_components = components.data();
  options.semilocal_component_count = components.size();
  method.ks_options = &options;

  generativeqc_calculation* calculation = nullptr;
  const auto prepare =
      generativeqc_calculation_prepare(fixture.context, fixture.system, &method, &calculation);
  const char* prepare_detail = generativeqc_context_get_last_detail(fixture.context);
  require(prepare == GENERATIVEQC_STATUS_SUCCESS && calculation != nullptr,
          (std::string("automatic APBE CPU preparation failed: ") +
           (prepare_detail ? prepare_detail : ""))
              .c_str());
  generativeqc_result_descriptor result{sizeof(generativeqc_result_descriptor),
                                        GENERATIVEQC_ABI_VERSION,
                                        0.0,
                                        nullptr,
                                        0,
                                        0,
                                        0.0,
                                        0.0,
                                        0,
                                        GENERATIVEQC_BACKEND_CPU_REFERENCE};
  const auto execute = generativeqc_calculation_execute(calculation, &result);
  const char* execute_detail = generativeqc_context_get_last_detail(fixture.context);
  require(execute == GENERATIVEQC_STATUS_SUCCESS && result.converged &&
              result.executed_backend == GENERATIVEQC_BACKEND_CPU_REFERENCE &&
              std::isfinite(result.energy),
          (std::string("automatic APBE CPU SCF failed: ") + (execute_detail ? execute_detail : ""))
              .c_str());
  generativeqc_calculation_destroy(calculation);

  for (const char* boundary_name : {"GGA_C_AM05", "GGA_X_AK13"}) {
    components[0] = {boundary_name, 1.0};
    calculation = nullptr;
    const auto boundary_prepare =
        generativeqc_calculation_prepare(fixture.context, fixture.system, &method, &calculation);
    const char* boundary_detail = generativeqc_context_get_last_detail(fixture.context);
    require(boundary_prepare == GENERATIVEQC_STATUS_SUCCESS && calculation != nullptr,
            (std::string("shared-boundary automatic Libxc preparation failed for ") +
             boundary_name + ": " + (boundary_detail ? boundary_detail : ""))
                .c_str());
    generativeqc_calculation_destroy(calculation);
  }
}

void pbe0_composition_snapshot() {
  Fixture fixture;
  auto method = lda_method();
  method.method = GENERATIVEQC_METHOD_PBE_RKS;
  const std::array<generativeqc_ks_semilocal_component, 2> components{
      {{"GGA_C_PBE", 1.0}, {"GGA_X_PBE", 0.75}}};
  std::array<generativeqc_ks_exchange_term, 1> exchange{
      {{GENERATIVEQC_KS_EXCHANGE_FULL_RANGE, 0.25, 0.0, -0.125}}};
  generativeqc_ks_options options{};
  options.struct_size = sizeof(options);
  options.abi_version = GENERATIVEQC_ABI_VERSION;
  options.scf_domain = "semilocal-scaled-v1/pbe-spin-c2-1e-18";
  options.grid_version = 1;
  options.radial_points = 64;
  options.angular_polar = 12;
  options.angular_azimuth = 24;
  options.partition_iterations = 3;
  options.coincident_tolerance = 1e-12;
  options.tile_points = 256;
  options.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED;
  options.spin_channels = 1;
  options.semilocal_components = components.data();
  options.semilocal_component_count = components.size();
  options.exchange_terms = exchange.data();
  options.exchange_term_count = exchange.size();
  method.ks_options = &options;

  generativeqc_calculation* calculation = nullptr;
  require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                           &calculation) == GENERATIVEQC_STATUS_SUCCESS,
          "PBE0 RKS semantic composition preparation failed");
  generativeqc_result_descriptor result{sizeof(generativeqc_result_descriptor),
                                        GENERATIVEQC_ABI_VERSION,
                                        0.0,
                                        nullptr,
                                        0,
                                        0,
                                        0.0,
                                        0.0,
                                        0,
                                        GENERATIVEQC_BACKEND_CPU_REFERENCE};
  require(generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS &&
              result.converged && std::abs(result.energy - (-1.1543107969377155)) < 2e-12,
          "PBE0 RKS semantic composition energy changed");
  generativeqc_calculation_destroy(calculation);

  method.ks_options = nullptr;
  calculation = nullptr;
  require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                           &calculation) == GENERATIVEQC_STATUS_SUCCESS &&
              calculation != nullptr,
          "plain PBE carrier preparation failed without a semantic plan");
  result = {sizeof(generativeqc_result_descriptor),
            GENERATIVEQC_ABI_VERSION,
            0.0,
            nullptr,
            0,
            0,
            0.0,
            0.0,
            0,
            GENERATIVEQC_BACKEND_CPU_REFERENCE};
  require(generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS &&
              result.converged && std::abs(result.energy - kDefaultH2PbeEnergy) < 2e-12,
          "plain PBE carrier inferred a hybrid composition without a semantic plan");
  generativeqc_calculation_destroy(calculation);
  // Explicit v1 grids retain the historical LDA/PBE independent snapshots;
  // changing the omitted default must not erase legacy numerical coverage.
  auto legacy_options = options;
  legacy_options.radial_points = 48;
  legacy_options.angular_polar = 16;
  legacy_options.angular_azimuth = 32;
  legacy_options.exchange_terms = nullptr;
  legacy_options.exchange_term_count = 0;
  for (bool pbe : {false, true}) {
    const std::array<generativeqc_ks_semilocal_component, 2> legacy_components{
        {{pbe ? "GGA_X_PBE" : "LDA_X", 1.0}, {pbe ? "GGA_C_PBE" : "LDA_C_PW", 1.0}}};
    legacy_options.semilocal_components = legacy_components.data();
    method.method = pbe ? GENERATIVEQC_METHOD_PBE_RKS : GENERATIVEQC_METHOD_LDA_RKS;
    method.ks_options = &legacy_options;
    calculation = nullptr;
    require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                             &calculation) == GENERATIVEQC_STATUS_SUCCESS,
            "legacy v1 semilocal preparation failed");
    const double expected = pbe ? -1.1520643753396715 : -1.121017859421488;
    require(generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS &&
                result.converged && std::abs(result.energy - expected) < 2e-12,
            "explicit legacy v1 semilocal energy changed");
    generativeqc_calculation_destroy(calculation);
  }
  calculation = nullptr;
  method.ks_options = &options;
  exchange[0].fock_coefficient = -0.25;
  require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                           &calculation) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "PBE0 RKS accepted an unrestricted exchange coefficient");
}

void force_preparation_failure_recovery() {
  Fixture fixture;
  auto method = lda_method();
  method.method = GENERATIVEQC_METHOD_PBE_RKS;
  method.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
  method.density_fitting_relative_threshold = 1.0e-10;
  generativeqc_system* systems[]{fixture.system, fixture.system};
  generativeqc_batch* batch = nullptr;
  require(generativeqc_batch_prepare(fixture.context, systems, 2, &method,
                                     GENERATIVEQC_BATCH_ENABLE_WARM_STARTS,
                                     &batch) == GENERATIVEQC_STATUS_SUCCESS,
          "force recovery batch preparation failed");
  std::unique_ptr<generativeqc_batch, decltype(&generativeqc_batch_destroy)> owner(
      batch, &generativeqc_batch_destroy);
  std::array<std::array<double, 6>, 2> forces{};
  std::array<generativeqc_batch_item_result_descriptor, 2> results{};
  const auto execute = [&](const generativeqc_batch_input_descriptor* inputs = nullptr) {
    for (std::size_t i = 0; i < results.size(); ++i) {
      results[i] = {};
      results[i].struct_size = sizeof(results[i]);
      results[i].abi_version = GENERATIVEQC_ABI_VERSION;
      results[i].forces = forces[i].data();
      results[i].force_count = forces[i].size();
      forces[i].fill(1234.0);
    }
    return generativeqc_batch_execute(batch, inputs, inputs ? 2 : 0, results.data(),
                                      results.size());
  };
  require(execute() == GENERATIVEQC_STATUS_SUCCESS &&
              results[0].status == GENERATIVEQC_STATUS_SUCCESS &&
              results[1].status == GENERATIVEQC_STATUS_SUCCESS,
          "force recovery initial batch execution failed");
  const auto expected = forces;
  const std::array<double, 6> changed{0.0, 0.0, -0.7, 0.0, 0.0, 0.705};
  std::array<generativeqc_batch_input_descriptor, 2> inputs{};
  for (auto& input : inputs) {
    input.struct_size = sizeof(input);
    input.abi_version = GENERATIVEQC_ABI_VERSION;
  }
  inputs[1].coordinates = changed.data();
  inputs[1].coordinate_count = changed.size();
  fail_allocation_bytes = 3 * kDefaultH2GridPoints * sizeof(double);
  require(execute(inputs.data()) == GENERATIVEQC_STATUS_SUCCESS && !fail_allocation_bytes &&
              results[0].status == GENERATIVEQC_STATUS_SUCCESS &&
              results[1].status == GENERATIVEQC_STATUS_OUT_OF_MEMORY,
          "force geometry preparation failure was not isolated");
  for (double force : forces[1])
    require(force == 1234.0, "failed force geometry published a partial result");
  generativeqc_property_flags properties{};
  require(generativeqc_ks_batch_supported_properties_v1(batch, 1, &properties) ==
                  GENERATIVEQC_STATUS_SUCCESS &&
              (properties & GENERATIVEQC_PROPERTY_FORCES),
          "transient geometry failure revoked the Python native force capability");
  require(execute() == GENERATIVEQC_STATUS_SUCCESS &&
              results[0].status == GENERATIVEQC_STATUS_SUCCESS &&
              results[1].status == GENERATIVEQC_STATUS_SUCCESS,
          "force replay could not recover a missing geometry owner");
  for (std::size_t i = 0; i < forces.size(); ++i)
    for (std::size_t coordinate = 0; coordinate < forces[i].size(); ++coordinate)
      require(std::isfinite(forces[i][coordinate]) &&
                  std::abs(forces[i][coordinate] - expected[i][coordinate]) < 1e-4,
              "recovered force differs from the last good geometry");
}

void warm_preparation_failure(bool retained_plan) {
  Fixture fixture;
  auto method = lda_method();
  generativeqc_system* systems[]{fixture.system, fixture.system};
  generativeqc_batch *source = nullptr, *target = nullptr;
  require(generativeqc_batch_prepare(fixture.context, systems, 2, &method,
                                     GENERATIVEQC_BATCH_ENABLE_WARM_STARTS,
                                     &source) == GENERATIVEQC_STATUS_SUCCESS,
          "warm failure source preparation failed");
  std::unique_ptr<generativeqc_batch, decltype(&generativeqc_batch_destroy)> source_owner(
      source, &generativeqc_batch_destroy);
  require(generativeqc_batch_prepare(fixture.context, systems, 2, &method,
                                     GENERATIVEQC_BATCH_ENABLE_WARM_STARTS,
                                     &target) == GENERATIVEQC_STATUS_SUCCESS,
          "warm failure target preparation failed");
  std::unique_ptr<generativeqc_batch, decltype(&generativeqc_batch_destroy)> target_owner(
      target, &generativeqc_batch_destroy);
  const std::array<double, 6> changed{0.0, 0.0, -0.9, 0.0, 0.0, 0.9};
  std::array<generativeqc_batch_input_descriptor, 2> inputs;
  for (auto& input : inputs)
    input = {sizeof(input), GENERATIVEQC_ABI_VERSION, changed.data(), changed.size()};
  std::array<generativeqc_batch_item_result_descriptor, 2> results{};
  const auto execute = [&](generativeqc_batch* batch, bool moved) {
    for (auto& result : results) {
      result = {};
      result.struct_size = sizeof(result);
      result.abi_version = GENERATIVEQC_ABI_VERSION;
    }
    return generativeqc_batch_execute(batch, moved ? inputs.data() : nullptr,
                                      moved ? inputs.size() : 0, results.data(), results.size());
  };
  require(execute(source, true) == GENERATIVEQC_STATUS_SUCCESS && results[0].converged,
          "warm failure source did not converge");
  const double expected = results[0].energy;
  if (retained_plan)
    require(execute(target, false) == GENERATIVEQC_STATUS_SUCCESS && results[0].converged,
            "warm failure target's original geometry did not converge");
  std::array<std::array<double, 4>, 2> densities{};
  std::array<std::array<double, 6>, 2> coordinates{};
  std::array<generativeqc_hf_warm_state, 2> seeds{};
  for (std::size_t i = 0; i < seeds.size(); ++i) {
    seeds[i].struct_size = sizeof(seeds[i]);
    seeds[i].abi_version = GENERATIVEQC_ABI_VERSION;
    seeds[i].density = densities[i].data();
    seeds[i].density_count = densities[i].size();
    seeds[i].coordinates = coordinates[i].data();
    seeds[i].coordinate_count = coordinates[i].size();
    require(
        generativeqc_batch_get_hf_warm_state(source, i, &seeds[i]) == GENERATIVEQC_STATUS_SUCCESS &&
            seeds[i].present,
        "warm failure seed export failed");
  }
  require(generativeqc_batch_restore_hf_warm_states(target, seeds.data(), seeds.size()) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "warm failure seed import failed");
  // The default H2 xyz vector is allocated inside preparation, after the
  // imported seed is ready. Keep the independent point-count oracle above.
  fail_allocation_bytes = 3 * kDefaultH2GridPoints * sizeof(double);
  const auto status = execute(target, true);
  const bool injected = fail_allocation_bytes == 0;
  fail_allocation_bytes = 0;
  require(injected, "warm preparation allocation fault was not reached");
  require(status == GENERATIVEQC_STATUS_SUCCESS &&
              results[0].status == GENERATIVEQC_STATUS_OUT_OF_MEMORY && !results[0].converged &&
              !results[0].warm_start_fallback,
          "failed warm preparation retried a missing or stale calculation");
  require(results[1].status == GENERATIVEQC_STATUS_SUCCESS && results[1].warm_start_used &&
              std::abs(results[1].energy - expected) < 2e-10,
          "warm preparation failure corrupted its neighbor");
  require(execute(target, true) == GENERATIVEQC_STATUS_SUCCESS && results[0].converged &&
              results[0].warm_start_used && results[0].iterations > 1 &&
              std::abs(results[0].energy - expected) < 2e-10,
          "warm preparation failure lost the imported seed or target geometry");
}

void warm_execution_allocation_failure() {
  Fixture fixture;
  auto method = lda_method();
  generativeqc_system* systems[]{fixture.system, fixture.system};
  generativeqc_batch* batch = nullptr;
  require(generativeqc_batch_prepare(fixture.context, systems, 2, &method,
                                     GENERATIVEQC_BATCH_ENABLE_WARM_STARTS,
                                     &batch) == GENERATIVEQC_STATUS_SUCCESS,
          "warm execution failure preparation failed");
  std::unique_ptr<generativeqc_batch, decltype(&generativeqc_batch_destroy)> owner(
      batch, &generativeqc_batch_destroy);
  std::array<generativeqc_batch_item_result_descriptor, 2> results{};
  const auto execute = [&] {
    for (auto& item : results) {
      item = {};
      item.struct_size = sizeof(item);
      item.abi_version = GENERATIVEQC_ABI_VERSION;
    }
    return generativeqc_batch_execute(batch, nullptr, 0, results.data(), results.size());
  };
  require(execute() == GENERATIVEQC_STATUS_SUCCESS && results[0].converged && results[1].converged,
          "warm execution failure source did not converge");
  const auto energy = results[0].energy;
  // Geometry and owners are already prepared. Fail the first 2x2 SCF matrix
  // allocation, then prove that a cold retry cannot hide this resource error.
  fail_allocation_bytes = 4 * sizeof(double);
  const auto status = execute();
  const bool injected = fail_allocation_bytes == 0;
  fail_allocation_bytes = 0;
  require(injected && status == GENERATIVEQC_STATUS_SUCCESS &&
              results[0].status == GENERATIVEQC_STATUS_OUT_OF_MEMORY &&
              results[0].warm_start_used && !results[0].warm_start_fallback && results[1].converged,
          "warm SCF allocation failure was hidden by a cold retry or affected its neighbor");
  require(execute() == GENERATIVEQC_STATUS_SUCCESS && results[0].converged &&
              results[0].warm_start_used && std::abs(results[0].energy - energy) < 2e-10,
          "warm SCF allocation failure lost its last-good density/energy pair");
}

void single_execution_allocation_failure() {
  // The scalar facade must preserve a scheduler item's exact exception/status,
  // revoke old diagnostics, and recover without publishing a partial result.
  Fixture fixture;
  const auto method = lda_method();
  generativeqc_calculation* calculation = nullptr;
  require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                           &calculation) == GENERATIVEQC_STATUS_SUCCESS,
          "single allocation failure preparation failed");
  std::unique_ptr<generativeqc_calculation, decltype(&generativeqc_calculation_destroy)> owner(
      calculation, &generativeqc_calculation_destroy);
  generativeqc_result_descriptor result{};
  result.struct_size = sizeof(result);
  result.abi_version = GENERATIVEQC_ABI_VERSION;
  require(generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS,
          "single allocation failure source did not converge");
  const auto energy = result.energy;
  result.energy = 123.0;
  fail_allocation_bytes = 4 * sizeof(double);
  const auto status = generativeqc_calculation_execute(calculation, &result);
  const bool injected = fail_allocation_bytes == 0;
  fail_allocation_bytes = 0;
  require(injected && status == GENERATIVEQC_STATUS_OUT_OF_MEMORY && result.energy == 123.0,
          "single prepared scheduler hid an allocation failure or published partial energy");
  require(generativeqc_calculation_get_precision_provenance(calculation, nullptr) ==
              GENERATIVEQC_STATUS_PRECISION_UNAVAILABLE,
          "single failed scheduler retained stale precision diagnostics");
  require(generativeqc_context_get_last_detail(fixture.context) != nullptr,
          "single failed scheduler lost its exception detail");
  require(generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS &&
              result.converged && std::abs(result.energy - energy) < 2e-10,
          "single prepared scheduler did not recover after allocation failure");
}

void single_execution_retry_errors() {
  // Inject at a real warm SCF allocation, after scheduler preparation. Untyped
  // failures include CUDA graph launch errors and must not be mistaken for a
  // numerical seed rejection, consumed by a cold retry, or replaced by success.
  Fixture fixture;
  const auto method = lda_method();
  generativeqc_calculation* calculation = nullptr;
  require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                           &calculation) == GENERATIVEQC_STATUS_SUCCESS,
          "single retry-error preparation failed");
  std::unique_ptr<generativeqc_calculation, decltype(&generativeqc_calculation_destroy)> owner(
      calculation, &generativeqc_calculation_destroy);
  generativeqc_result_descriptor result{};
  result.struct_size = sizeof(result);
  result.abi_version = GENERATIVEQC_ABI_VERSION;
  require(generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS,
          "single retry-error source did not converge");
  const auto energy = result.energy;
  unsigned failure_site = 1;
  const auto injected = [&](std::exception_ptr error) {
    result.energy = 123.0;
    fail_allocation_error = std::move(error);
    fail_allocation_skip = failure_site;
    fail_allocation_bytes = 4 * sizeof(double);
    const auto status = generativeqc_calculation_execute(calculation, &result);
    const bool consumed = fail_allocation_bytes == 0;
    fail_allocation_bytes = 0;
    fail_allocation_error = nullptr;
    fail_allocation_skip = 0;
    require(consumed, "single retry-error injection did not reach the SCF solve");
    return status;
  };
  // Locate an allocation inside the retryable solve rather than depending on
  // the number of scheduler setup allocations preceding it. A typed numerical
  // failure in setup is terminal; the first successful injected call proves
  // that this site exercised the real seeded solve and its cold fallback.
  for (;; ++failure_site) {
    const auto status = injected(std::make_exception_ptr(
        generativeqc::Error(GENERATIVEQC_STATUS_NUMERICAL_FAILURE, "locate numerical retry site")));
    if (status == GENERATIVEQC_STATUS_SUCCESS) break;
    require(status == GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
            "numerical retry-site discovery lost its exact status");
    require(generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS,
            "numerical retry-site discovery did not recover");
  }
  const char* detail = "injected untyped launch failure";
  require(injected(std::make_exception_ptr(std::runtime_error(detail))) ==
                  GENERATIVEQC_STATUS_NUMERICAL_FAILURE &&
              result.energy == 123.0,
          "single scheduler retried an untyped failure or published partial energy");
  const auto* actual_detail = generativeqc_context_get_last_detail(fixture.context);
  require(actual_detail && std::strcmp(actual_detail, detail) == 0,
          "single scheduler replaced the original untyped failure detail");
  require(generativeqc_calculation_get_precision_provenance(calculation, nullptr) ==
              GENERATIVEQC_STATUS_PRECISION_UNAVAILABLE,
          "single untyped failure retained stale precision diagnostics");
  require(generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS &&
              std::abs(result.energy - energy) < 2e-10,
          "single scheduler did not recover after an untyped failure");
  require(injected(std::make_exception_ptr(generativeqc::Error(GENERATIVEQC_STATUS_CUDA_ERROR,
                                                               "injected typed device failure"))) ==
                  GENERATIVEQC_STATUS_CUDA_ERROR &&
              result.energy == 123.0,
          "single scheduler retried a typed device failure");
  require(generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS,
          "single scheduler did not recover after a typed device failure");
  require(injected(std::make_exception_ptr(generativeqc::Error(
              GENERATIVEQC_STATUS_NUMERICAL_FAILURE, "injected numerical seed failure"))) ==
                  GENERATIVEQC_STATUS_SUCCESS &&
              result.converged && std::abs(result.energy - energy) < 2e-10,
          "single scheduler lost the explicitly numerical cold retry");
}

void mixed_df_rsh_cpu_endpoints_for_mode(const char* range_mode) {
  for (const bool wb97mv : {false, true}) {
    double restricted_energy = 0.0;
    for (unsigned spin_case = 0; spin_case < 3; ++spin_case) {
      const bool unrestricted = spin_case != 0;
      const bool open_shell = spin_case == 2;
      Fixture fixture(GENERATIVEQC_BACKEND_CPU_REFERENCE, open_shell ? -1 : 0, open_shell ? 2 : 1);
      const std::array<generativeqc_ks_semilocal_component, 2> components{{
          {wb97mv ? "MGGA_X_WB97M_V" : "GGA_X_PBE", 1.0},
          {wb97mv ? "MGGA_C_WB97M_V" : "GGA_C_PBE", 1.0},
      }};
      const double short_exchange = wb97mv ? 0.15 : 0.2;
      const double long_exchange = wb97mv ? 1.0 : 0.8;
      const double divisor = unrestricted ? 1.0 : 2.0;
      const std::array<generativeqc_ks_exchange_term, 2> exchange{{
          {GENERATIVEQC_KS_EXCHANGE_SHORT_RANGE, short_exchange, 0.3, -short_exchange / divisor},
          {GENERATIVEQC_KS_EXCHANGE_LONG_RANGE, long_exchange, 0.3, -long_exchange / divisor},
      }};
      generativeqc_ks_options ks{};
      ks.struct_size = sizeof(ks);
      ks.abi_version = GENERATIVEQC_ABI_VERSION;
      ks.scf_domain = wb97mv ? "libxc-7.0/work-mgga-v1/smooth-lr-a1.35-order16"
                             : "semilocal-scaled-v1/pbe-spin-c2-1e-18";
      ks.grid_version = 1;
      ks.radial_points = 12;
      ks.angular_polar = 4;
      ks.angular_azimuth = 8;
      ks.partition_iterations = 3;
      ks.coincident_tolerance = 1e-12;
      ks.tile_points = 64;
      ks.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED;
      ks.spin_channels = unrestricted ? 2 : 1;
      ks.semilocal_components = components.data();
      ks.semilocal_component_count = components.size();
      ks.semilocal_range_omega = wb97mv ? 0.3 : 0.0;
      ks.exchange_terms = exchange.data();
      ks.exchange_term_count = exchange.size();
      ks.has_nonlocal_correlation = wb97mv;
      ks.nonlocal_variant = GENERATIVEQC_NONLOCAL_VV10;
      ks.nonlocal_b = 6.0;
      ks.nonlocal_c = 0.01;
      ks.nonlocal_coefficient = 1.0;
      ks.nonlocal_maximum_bytes = 1 << 24;
      auto method = lda_method();
      method.method = unrestricted ? GENERATIVEQC_METHOD_PBE_UKS : GENERATIVEQC_METHOD_PBE_RKS;
      method.ks_options = &ks;
      method.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
      if (wb97mv) {
        // An explicit LR-DF request cannot become an exact Hamiltonian merely
        // because the primary provider has density fitting disabled.
        auto exact_method = method;
        exact_method.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
        generativeqc_calculation* exact_calculation = nullptr;
        const auto status = generativeqc_calculation_prepare(fixture.context, fixture.system,
                                                             &exact_method, &exact_calculation);
        const std::unique_ptr<generativeqc_calculation, decltype(&generativeqc_calculation_destroy)>
            exact_owner(exact_calculation, &generativeqc_calculation_destroy);
        if (range_mode && std::strcmp(range_mode, "df") == 0)
          require(status == GENERATIVEQC_STATUS_INVALID_ARGUMENT && !exact_calculation,
                  "explicit LR-DF silently accepted a non-DF primary");
        else
          require(status == GENERATIVEQC_STATUS_SUCCESS && exact_calculation,
                  "default/direct LR rejected a valid non-DF primary");
      }
      // The implicit auxiliary basis is the orbital basis for this bounded gate.
      // Explicit GENERATIVEQC_DF_RANGE_EXCHANGE=df must fail closed on CPU
      // PBE-RSH rather than silently switching to an exact-LR Hamiltonian.
      generativeqc_calculation* calculation = nullptr;
      const auto prepare_status =
          generativeqc_calculation_prepare(fixture.context, fixture.system, &method, &calculation);
      if (!wb97mv && range_mode && std::strcmp(range_mode, "df") == 0) {
        require(prepare_status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED && !calculation,
                "explicit LR-DF silently accepted unsupported CPU PBE-RSH");
        continue;
      }
      require(prepare_status == GENERATIVEQC_STATUS_SUCCESS && calculation,
              "mixed-DF CPU RSH preparation failed");
      const std::unique_ptr<generativeqc_calculation, decltype(&generativeqc_calculation_destroy)>
          owner(calculation, &generativeqc_calculation_destroy);
      generativeqc_result_descriptor result{};
      result.struct_size = sizeof(result);
      result.abi_version = GENERATIVEQC_ABI_VERSION;
      require(
          generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS &&
              result.converged && std::isfinite(result.energy) && result.density_rms < 1e-9 &&
              result.executed_backend == GENERATIVEQC_BACKEND_CPU_REFERENCE,
          "mixed-DF CPU RSH execution failed");
      const double cold = result.energy;
      // Independently reconverged PySCF 2.14.0 / Libxc 7.0.0 on this exact
      // basis/grid: DF full-range J/K with the orbital basis as auxiliary.
      // This bounded WB97M-V metric admits fitted LR for default/auto/df;
      // direct retains exact get_k(omega=0.3). The fitted oracle
      // independently whitens libcint LR tensors in normalized auxiliary
      // coordinates with relative eigenvalue cutoff 1e-10. Generic CPU PBE-RSH
      // rejects explicit df and remains exact-LR under default/auto/direct;
      // WB97M-V retains complete VV10.
      // Match rho >= 1e-10 via tools/verify_mixed_df_rsh_cpu.py
      // --vv10-density-cutoff 1e-10 (H2 and H2- doublet).
      const bool fitted_range = wb97mv && (!range_mode || std::strcmp(range_mode, "direct") != 0);
      const double oracle =
          wb97mv ? (fitted_range ? (open_shell ? -0.8133366861625834 : -1.284926849692006)
                                 : (open_shell ? -0.8191434237585024 : -1.2886176657015223))
                 : (open_shell ? -1.3309273866316103 : -1.6049305975627170);
      require(std::abs(cold - oracle) < 2e-10,
              "mixed-DF CPU RSH differs from its independent matched-grid oracle");
      if (!unrestricted) restricted_energy = cold;
      if (unrestricted && !open_shell)
        require(std::abs(cold - restricted_energy) < 2e-10,
                "mixed-DF CPU RSH closed-shell RKS/UKS spin accounting differs");
      require(
          generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS &&
              result.converged && std::abs(result.energy - cold) < 1e-10,
          "mixed-DF CPU RSH warm replay changed the endpoint");
      std::array<double, 6> forces{};
      result.forces = forces.data();
      result.force_count = forces.size();
      const auto force_status = generativeqc_calculation_execute(calculation, &result);
      require(force_status ==
                  (wb97mv ? GENERATIVEQC_STATUS_SUCCESS : GENERATIVEQC_STATUS_NOT_IMPLEMENTED),
              "mixed-DF CPU range force disagrees with the complete graph capability");
      if (wb97mv) {
        require(std::abs(result.energy - cold) < 1e-10,
                "mixed-DF WB97M-V force changed the energy");
        for (std::size_t axis = 0; axis < 3; ++axis)
          require(std::isfinite(forces[axis]) && std::abs(forces[axis] + forces[3 + axis]) < 1e-7,
                  "mixed-DF WB97M-V force violates translation invariance");
      }
      method.precision_mode = GENERATIVEQC_PRECISION_AUTO;
      generativeqc_calculation* rejected = nullptr;
      require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                               &rejected) == GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
                  !rejected,
              "mixed-DF CPU RSH accepted unsupported AUTO precision");
      std::cout << "mixed DF " << (range_mode ? range_mode : "default") << ' '
                << (wb97mv ? "WB97M-V" : "PBE-RSH") << ' ' << spin_case
                << " E=" << std::setprecision(17) << cold << '\n';
    }
  }
}

void mixed_df_rsh_cpu_endpoints() {
  // This CPU-only gate must run even when no CUDA compiler/device is present.
  // Exercise default/auto and both explicit Hamiltonians without inheriting the
  // caller's environment or leaking the selected mode into subsequent tests.
  struct RestoreRangeMode {
    const bool present = std::getenv("GENERATIVEQC_DF_RANGE_EXCHANGE") != nullptr;
    const std::string value = present ? std::getenv("GENERATIVEQC_DF_RANGE_EXCHANGE") : "";
    ~RestoreRangeMode() {
      if (present)
        setenv("GENERATIVEQC_DF_RANGE_EXCHANGE", value.c_str(), 1);
      else
        unsetenv("GENERATIVEQC_DF_RANGE_EXCHANGE");
    }
  } restore_range_mode;
  for (const char* range_mode : {static_cast<const char*>(nullptr), "auto", "df", "direct"}) {
    require(range_mode ? setenv("GENERATIVEQC_DF_RANGE_EXCHANGE", range_mode, 1) == 0
                       : unsetenv("GENERATIVEQC_DF_RANGE_EXCHANGE") == 0,
            "cannot select the mixed-DF CPU RSH Hamiltonian");
    mixed_df_rsh_cpu_endpoints_for_mode(range_mode);
  }
}

}  // namespace

int main() {
  try {
    ks_short_method_descriptor_rejected();
    ks_option_snapshot();
    ks_option_semantic_plan();
    automatic_libxc_semilocal_plan();
    pbe0_composition_snapshot();
    mixed_df_rsh_cpu_endpoints();
    force_preparation_failure_recovery();
    warm_preparation_failure(false);
    warm_preparation_failure(true);
    warm_execution_allocation_failure();
    single_execution_allocation_failure();
    single_execution_retry_errors();
    generativeqc_method_capabilities_descriptor capabilities{
        sizeof(generativeqc_method_capabilities_descriptor),
        GENERATIVEQC_ABI_VERSION,
        0,
        0,
        0,
        0,
        0};
    for (generativeqc_method registered :
         {GENERATIVEQC_METHOD_LDA_RKS, GENERATIVEQC_METHOD_PBE_RKS, GENERATIVEQC_METHOD_R2SCAN_RKS,
          GENERATIVEQC_METHOD_LDA_UKS, GENERATIVEQC_METHOD_PBE_UKS, GENERATIVEQC_METHOD_R2SCAN_UKS,
          GENERATIVEQC_METHOD_PBE_D4_RKS}) {
      require(generativeqc_method_get_capabilities(registered, &capabilities) ==
                      GENERATIVEQC_STATUS_SUCCESS &&
                  capabilities.family == GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL &&
                  capabilities.supported_properties == GENERATIVEQC_PROPERTY_ENERGY &&
                  capabilities.available == 1 && capabilities.supports_batch == 1,
              "registered KS capabilities are incorrect");
    }

    Fixture fixture;
    auto method = lda_method();
    generativeqc_calculation* calculation = nullptr;
    require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                             &calculation) == GENERATIVEQC_STATUS_SUCCESS,
            "LDA RKS preparation failed");
    generativeqc_result_descriptor result{sizeof(generativeqc_result_descriptor),
                                          GENERATIVEQC_ABI_VERSION,
                                          0.0,
                                          nullptr,
                                          0,
                                          0,
                                          0.0,
                                          0.0,
                                          0,
                                          GENERATIVEQC_BACKEND_CPU_REFERENCE};
    require(generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS &&
                result.converged == 1 && std::isfinite(result.energy) &&
                result.executed_backend == GENERATIVEQC_BACKEND_CPU_REFERENCE,
            "LDA RKS energy-only execution failed");
    require(std::abs(result.energy - kDefaultH2LdaEnergy) < 2.0e-12,
            "LDA RKS H2 regression energy changed");

    std::array<double, 6> forces{};
    result.forces = forces.data();
    result.force_count = static_cast<uint32_t>(forces.size());
    generativeqc_property_flags lda_properties{};
    require(generativeqc_calculation_get_supported_properties_v1(calculation, &lda_properties) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "LDA RKS prepared capability query failed");
    const bool lda_force = lda_properties & GENERATIVEQC_PROPERTY_FORCES;
    forces.fill(1234.0);
    require(generativeqc_calculation_execute(calculation, &result) ==
                (lda_force ? GENERATIVEQC_STATUS_SUCCESS : GENERATIVEQC_STATUS_NOT_IMPLEMENTED),
            "LDA RKS force execution disagrees with the prepared capability");
    if (lda_force) {
      require(result.converged && std::abs(result.energy - kDefaultH2LdaEnergy) < 2e-12,
              "LDA RKS force execution changed the stationary energy");
      for (std::size_t axis = 0; axis < 3; ++axis)
        require(std::isfinite(forces[axis]) && std::abs(forces[axis] + forces[3 + axis]) < 2e-5,
                "LDA RKS forces violate translation invariance");
    } else {
      require(std::all_of(forces.begin(), forces.end(), [](double x) { return x == 1234.0; }),
              "unavailable LDA derivatives published partial forces");
    }
    generativeqc_calculation_destroy(calculation);

    method = lda_method();
    method.method = GENERATIVEQC_METHOD_PBE_RKS;
    calculation = nullptr;
    require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                             &calculation) == GENERATIVEQC_STATUS_SUCCESS,
            "PBE RKS preparation failed");
    result = {sizeof(generativeqc_result_descriptor),
              GENERATIVEQC_ABI_VERSION,
              0.0,
              nullptr,
              0,
              0,
              0.0,
              0.0,
              0,
              GENERATIVEQC_BACKEND_CPU_REFERENCE};
    require(generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS &&
                result.converged == 1 && std::isfinite(result.energy) &&
                result.executed_backend == GENERATIVEQC_BACKEND_CPU_REFERENCE,
            "PBE RKS energy-only execution failed");
    require(std::abs(result.energy - kDefaultH2PbeEnergy) < 2.0e-12,
            "PBE RKS H2 implementation regression energy changed");
    const double pbe_energy = result.energy;
    std::cout << std::setprecision(17) << "PBE RKS H2 energy: " << result.energy << "\n";
    generativeqc_calculation_destroy(calculation);

    const std::array<std::int32_t, 2> d4_z{1, 1};
    const std::array<double, 6> d4_xyz{0.0, 0.0, -0.7, 0.0, 0.0, 0.7};
    generativeqc_d4_system_descriptor d4_system{sizeof(generativeqc_d4_system_descriptor),
                                                GENERATIVEQC_ABI_VERSION,
                                                d4_z.data(),
                                                d4_xyz.data(),
                                                static_cast<std::uint32_t>(d4_z.size()),
                                                0.0};
    generativeqc_d4_bj_eeq_descriptor d4_model{sizeof(generativeqc_d4_bj_eeq_descriptor),
                                               GENERATIVEQC_ABI_VERSION,
                                               GENERATIVEQC_D4_PROFILE_STANDARD_EEQ,
                                               1.0,
                                               0.95948085,
                                               1.0,
                                               0.38574991,
                                               4.80688534,
                                               3.0,
                                               2.0,
                                               30.0,
                                               60.0,
                                               40.0,
                                               64u << 20};
    {
      auto inaccessible = d4_system;
      inaccessible.atomic_numbers =
          reinterpret_cast<const std::int32_t*>(static_cast<std::uintptr_t>(1));
      inaccessible.coordinates = reinterpret_cast<const double*>(static_cast<std::uintptr_t>(1));
      generativeqc_d4_batch* rejected =
          reinterpret_cast<generativeqc_d4_batch*>(static_cast<std::uintptr_t>(1));

      auto invalid_budget = d4_model;
      invalid_budget.maximum_bytes = 0;
      require(generativeqc_d4_batch_prepare(fixture.context, &inaccessible, 1, &invalid_budget,
                                            &rejected) == GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
                  rejected == nullptr,
              "D4 zero-budget admission touched caller arrays or published a batch");

      rejected = reinterpret_cast<generativeqc_d4_batch*>(static_cast<std::uintptr_t>(1));
      invalid_budget.maximum_bytes = 1;
      require(generativeqc_d4_batch_prepare(fixture.context, &inaccessible, 1, &invalid_budget,
                                            &rejected) == GENERATIVEQC_STATUS_OUT_OF_MEMORY &&
                  rejected == nullptr,
              "D4 impossible-budget admission touched caller arrays or published a batch");

      rejected = reinterpret_cast<generativeqc_d4_batch*>(static_cast<std::uintptr_t>(1));
      auto oversized = inaccessible;
      oversized.atom_count = std::numeric_limits<std::uint32_t>::max();
      require(generativeqc_d4_batch_prepare(fixture.context, &oversized, 1, &d4_model, &rejected) ==
                      GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
                  rejected == nullptr,
              "D4 oversized-system admission touched caller arrays or published a batch");
    }
    generativeqc_d4_batch* d4_batch = nullptr;
    require(generativeqc_d4_batch_prepare(fixture.context, &d4_system, 1, &d4_model, &d4_batch) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "standalone public D4 preparation failed");
    generativeqc_d4_batch_item_result_descriptor d4_result{};
    d4_result.struct_size = sizeof(d4_result);
    d4_result.abi_version = GENERATIVEQC_ABI_VERSION;
    require(generativeqc_d4_batch_execute(d4_batch, nullptr, 0, &d4_result, 1) ==
                    GENERATIVEQC_STATUS_SUCCESS &&
                d4_result.status == GENERATIVEQC_STATUS_SUCCESS && std::isfinite(d4_result.energy),
            "standalone public D4 execution failed");
    const double d4_energy = d4_result.energy;
    generativeqc_d4_batch_destroy(d4_batch);

    method = lda_method();
    method.method = GENERATIVEQC_METHOD_PBE_D4_RKS;
    calculation = nullptr;
    require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                             &calculation) == GENERATIVEQC_STATUS_SUCCESS,
            "PBE-D4 RKS preparation failed");
    result = {sizeof(generativeqc_result_descriptor),
              GENERATIVEQC_ABI_VERSION,
              0.0,
              nullptr,
              0,
              0,
              0.0,
              0.0,
              0,
              GENERATIVEQC_BACKEND_CPU_REFERENCE};
    require(generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS &&
                result.converged == 1 && std::isfinite(result.energy) &&
                std::abs(result.energy - (pbe_energy + d4_energy)) < 2e-12,
            "PBE-D4 public named method did not add the production D4 correction");
    result.forces = forces.data();
    result.force_count = static_cast<uint32_t>(forces.size());
    generativeqc_property_flags corrected_properties{};
    require(generativeqc_calculation_get_supported_properties_v1(
                calculation, &corrected_properties) == GENERATIVEQC_STATUS_SUCCESS,
            "PBE-D4 force capability query failed");
    const bool corrected_force = corrected_properties & GENERATIVEQC_PROPERTY_FORCES;
    require(
        generativeqc_calculation_execute(calculation, &result) ==
            (corrected_force ? GENERATIVEQC_STATUS_SUCCESS : GENERATIVEQC_STATUS_NOT_IMPLEMENTED),
        "PBE-D4 force execution disagrees with prepared capability");
    if (corrected_force)
      require(
          std::abs(result.energy - (pbe_energy + d4_energy)) < 2e-12 &&
              std::all_of(forces.begin(), forces.end(), [](double x) { return std::isfinite(x); }),
          "PBE-D4 force execution changed its energy or published nonfinite forces");
    generativeqc_calculation_destroy(calculation);

    method = lda_method();
    method.method = GENERATIVEQC_METHOD_R2SCAN_RKS;
    calculation = nullptr;
    require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                             &calculation) == GENERATIVEQC_STATUS_SUCCESS,
            "r2SCAN RKS preparation failed");
    result = {sizeof(generativeqc_result_descriptor),
              GENERATIVEQC_ABI_VERSION,
              0.0,
              nullptr,
              0,
              0,
              0.0,
              0.0,
              0,
              GENERATIVEQC_BACKEND_CPU_REFERENCE};
    require(generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS &&
                result.converged == 1 && std::isfinite(result.energy) &&
                result.executed_backend == GENERATIVEQC_BACKEND_CPU_REFERENCE,
            "r2SCAN RKS energy-only execution failed");
    const double r2scan_rks_energy = result.energy;
    result.forces = forces.data();
    result.force_count = static_cast<uint32_t>(forces.size());
    generativeqc_property_flags r2scan_properties{};
    require(generativeqc_calculation_get_supported_properties_v1(calculation, &r2scan_properties) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "r2SCAN RKS prepared force capability query failed");
    const bool r2scan_force_eligible = r2scan_properties & GENERATIVEQC_PROPERTY_FORCES;
    forces.fill(1234.0);
    require(generativeqc_calculation_execute(calculation, &result) ==
                (r2scan_force_eligible ? GENERATIVEQC_STATUS_SUCCESS
                                       : GENERATIVEQC_STATUS_NOT_IMPLEMENTED),
            "r2SCAN RKS force execution disagrees with its prepared capability");
    if (r2scan_force_eligible) {
      require(result.converged && std::abs(result.energy - r2scan_rks_energy) < 2e-12 &&
                  std::all_of(forces.begin(), forces.end(),
                              [](double value) { return std::isfinite(value); }),
              "native r2SCAN RKS forces changed the energy or published nonfinite values");
      for (std::size_t axis = 0; axis < 3; ++axis)
        require(std::abs(forces[axis] + forces[3 + axis]) < 2e-5,
                "native r2SCAN RKS forces violate translation invariance");
    } else {
      require(
          std::all_of(forces.begin(), forces.end(), [](double value) { return value == 1234.0; }),
          "unqualified r2SCAN RKS context published partial forces");
    }
    generativeqc_calculation_destroy(calculation);

    method = lda_method();
    method.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
    calculation = nullptr;
    require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                             &calculation) == GENERATIVEQC_STATUS_SUCCESS,
            "LDA RKS density-fitting preparation failed");
    result.forces = nullptr;
    result.force_count = 0;
    require(generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS &&
                result.converged == 1 && std::isfinite(result.energy),
            "LDA RKS density-fitted energy failed");
    result.forces = forces.data();
    result.force_count = static_cast<uint32_t>(forces.size());
    require(
        generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS &&
            result.converged &&
            std::all_of(forces.begin(), forces.end(), [](double x) { return std::isfinite(x); }),
        "LDA DF did not publish a complete native force");
    generativeqc_calculation_destroy(calculation);

    method = lda_method();
    method.density_fitting_mode = static_cast<generativeqc_density_fitting_mode>(99);
    require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                             &calculation) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "LDA RKS misclassified an unknown density-fitting mode");

    for (double generativeqc_method_descriptor::* field : {
             &generativeqc_method_descriptor::energy_tolerance,
             &generativeqc_method_descriptor::density_tolerance,
             &generativeqc_method_descriptor::screening_tolerance,
         }) {
      method = lda_method();
      method.*field = std::numeric_limits<double>::quiet_NaN();
      require(
          generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                           &calculation) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "LDA RKS accepted a NaN tolerance");
    }

    method = lda_method();
    method.precision_mode = GENERATIVEQC_PRECISION_AUTO;
    require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                             &calculation) == GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "LDA RKS silently accepted automatic precision");
    method.precision_mode = static_cast<generativeqc_precision_mode>(99);
    require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                             &calculation) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "LDA RKS misclassified an unknown precision mode");

    for (const auto [charge, multiplicity] :
         {std::pair{1, std::uint32_t{2}}, std::pair{0, std::uint32_t{3}}}) {
      Fixture invalid_spin(GENERATIVEQC_BACKEND_CPU_REFERENCE, charge, multiplicity);
      method = lda_method();
      calculation = nullptr;
      require(
          generativeqc_calculation_prepare(invalid_spin.context, invalid_spin.system, &method,
                                           &calculation) == GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              calculation == nullptr,
          "LDA RKS accepted an odd-electron or non-singlet system");
      const char* detail = generativeqc_context_get_last_detail(invalid_spin.context);
      require(detail != nullptr && std::string(detail).find("multiplicity 1") != std::string::npos,
              "LDA RKS spin rejection omitted its closed-shell boundary");
    }

    for (generativeqc_method spin_method :
         {GENERATIVEQC_METHOD_LDA_UKS, GENERATIVEQC_METHOD_PBE_UKS,
          GENERATIVEQC_METHOD_R2SCAN_UKS}) {
      method = lda_method();
      method.method = spin_method;
      calculation = nullptr;
      require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                               &calculation) == GENERATIVEQC_STATUS_SUCCESS &&
                  calculation != nullptr,
              "UKS singlet preparation failed");
      result = {sizeof(generativeqc_result_descriptor),
                GENERATIVEQC_ABI_VERSION,
                0.0,
                nullptr,
                0,
                0,
                0.0,
                0.0,
                0,
                GENERATIVEQC_BACKEND_CPU_REFERENCE};
      require(
          generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS &&
              result.converged == 1 && result.density_rms < 1.0e-9,
          "UKS singlet execution failed");
      const double expected =
          spin_method == GENERATIVEQC_METHOD_LDA_UKS
              ? kDefaultH2LdaEnergy
              : (spin_method == GENERATIVEQC_METHOD_PBE_UKS ? kDefaultH2PbeEnergy
                                                            : r2scan_rks_energy);
      require(std::abs(result.energy - expected) < 2.0e-12,
              "equal-spin UKS and RKS energies disagree");
      generativeqc_property_flags available{};
      require(generativeqc_calculation_get_supported_properties_v1(calculation, &available) ==
                  GENERATIVEQC_STATUS_SUCCESS,
              "UKS prepared force capability query failed");
      const bool eligible = available & GENERATIVEQC_PROPERTY_FORCES;

      forces.fill(1234.0);
      result.forces = forces.data();
      result.force_count = static_cast<uint32_t>(forces.size());
      require(generativeqc_calculation_execute(calculation, &result) ==
                  (eligible ? GENERATIVEQC_STATUS_SUCCESS : GENERATIVEQC_STATUS_NOT_IMPLEMENTED),
              "UKS force execution disagrees with its prepared capability");
      if (eligible) {
        require(result.converged && std::abs(result.energy - expected) < 2e-12,
                "native UKS force execution changed the equal-spin energy");
        for (std::size_t axis = 0; axis < 3; ++axis)
          require(std::isfinite(forces[axis]) && std::abs(forces[axis] + forces[3 + axis]) < 2e-5,
                  "equal-spin UKS forces violate translation invariance");
      } else {
        require(
            std::all_of(forces.begin(), forces.end(), [](double value) { return value == 1234.0; }),
            "unqualified UKS context published partial forces");
      }
      generativeqc_calculation_destroy(calculation);
    }

    Fixture open_shell(GENERATIVEQC_BACKEND_CPU_REFERENCE, -1, 2);
    method = lda_method();
    method.method = GENERATIVEQC_METHOD_LDA_UKS;
    calculation = nullptr;
    require(generativeqc_calculation_prepare(open_shell.context, open_shell.system, &method,
                                             &calculation) == GENERATIVEQC_STATUS_SUCCESS &&
                calculation != nullptr,
            "LDA UKS preparation rejected a valid doublet");
    result = {sizeof(generativeqc_result_descriptor),
              GENERATIVEQC_ABI_VERSION,
              0.0,
              nullptr,
              0,
              0,
              0.0,
              0.0,
              0,
              GENERATIVEQC_BACKEND_CPU_REFERENCE};
    const generativeqc_status uks_status = generativeqc_calculation_execute(calculation, &result);
    if (uks_status != GENERATIVEQC_STATUS_SUCCESS) {
      const char* uks_detail = generativeqc_context_get_last_detail(open_shell.context);
      throw std::runtime_error(std::string("LDA UKS execution failed: ") +
                               (uks_detail == nullptr ? "no detail" : uks_detail));
    }
    require(result.converged == 1 && std::isfinite(result.energy) &&
                std::isfinite(result.density_rms) && result.density_rms < 1.0e-8 &&
                result.executed_backend == GENERATIVEQC_BACKEND_CPU_REFERENCE,
            "LDA UKS energy-only result is invalid");
    generativeqc_calculation_destroy(calculation);

    method.method = GENERATIVEQC_METHOD_PBE_UKS;
    calculation = nullptr;
    require(generativeqc_calculation_prepare(open_shell.context, open_shell.system, &method,
                                             &calculation) == GENERATIVEQC_STATUS_SUCCESS &&
                calculation != nullptr,
            "PBE UKS preparation rejected a valid doublet");
    result = {sizeof(generativeqc_result_descriptor),
              GENERATIVEQC_ABI_VERSION,
              0.0,
              nullptr,
              0,
              0,
              0.0,
              0.0,
              0,
              GENERATIVEQC_BACKEND_CPU_REFERENCE};
    const generativeqc_status pbe_uks_status =
        generativeqc_calculation_execute(calculation, &result);
    if (pbe_uks_status != GENERATIVEQC_STATUS_SUCCESS) {
      const char* pbe_uks_detail = generativeqc_context_get_last_detail(open_shell.context);
      throw std::runtime_error(std::string("PBE UKS execution failed: ") +
                               (pbe_uks_detail == nullptr ? "no detail" : pbe_uks_detail));
    }
    require(result.converged == 1 && std::isfinite(result.energy) &&
                std::isfinite(result.density_rms) && result.density_rms < 1.0e-8,
            "PBE UKS energy-only result is invalid");
    generativeqc_calculation_destroy(calculation);

    method = lda_method();
    method.max_iterations = 1;
    calculation = nullptr;
    require(generativeqc_calculation_prepare(fixture.context, fixture.system, &method,
                                             &calculation) == GENERATIVEQC_STATUS_SUCCESS,
            "one-iteration LDA RKS preparation failed");
    generativeqc_result_descriptor unconverged{sizeof(generativeqc_result_descriptor),
                                               GENERATIVEQC_ABI_VERSION,
                                               0.0,
                                               nullptr,
                                               0,
                                               0,
                                               0.0,
                                               0.0,
                                               0,
                                               GENERATIVEQC_BACKEND_CPU_REFERENCE};
    require(generativeqc_calculation_execute(calculation, &unconverged) ==
                    GENERATIVEQC_STATUS_NOT_CONVERGED &&
                unconverged.converged == 0 && unconverged.iterations == 1 &&
                std::isfinite(unconverged.energy),
            "LDA RKS nonconvergence status or diagnostics are incorrect");
    generativeqc_calculation_destroy(calculation);

    generativeqc_system* systems[]{fixture.system};
    method = lda_method();
    generativeqc_batch* batch = nullptr;
    require(generativeqc_batch_prepare(fixture.context, systems, 1, &method, 0, &batch) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "LDA RKS batch preparation failed");
    generativeqc_batch_item_result_descriptor item{};
    item.struct_size = sizeof(item);
    item.abi_version = GENERATIVEQC_ABI_VERSION;
    require(generativeqc_batch_get_scf_diagnostic(batch, 0, nullptr) ==
                GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "unexecuted KS batch exposed stale diagnostics");
    require(
        generativeqc_batch_execute(batch, nullptr, 0, &item, 1) == GENERATIVEQC_STATUS_SUCCESS &&
            item.status == GENERATIVEQC_STATUS_SUCCESS && item.converged,
        "LDA RKS native batch energy failed");
    generativeqc_scf_diagnostic diagnostic{sizeof(generativeqc_scf_diagnostic),
                                           GENERATIVEQC_ABI_VERSION};
    require(generativeqc_batch_get_scf_diagnostic(batch, 0, &diagnostic) ==
                    GENERATIVEQC_STATUS_SUCCESS &&
                diagnostic.physical_residual_rms < 1e-9 &&
                diagnostic.density_rms == item.density_rms,
            "KS batch physical diagnostic is missing or inconsistent");
    item.forces = forces.data();
    item.force_count = forces.size();
    generativeqc_property_flags batch_properties{};
    require(generativeqc_ks_batch_supported_properties_v1(batch, 0, &batch_properties) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "LDA batch force capability query failed");
    const bool batch_force = batch_properties & GENERATIVEQC_PROPERTY_FORCES;
    const auto expected_force_status =
        batch_force ? GENERATIVEQC_STATUS_SUCCESS : GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    require(generativeqc_batch_execute(batch, nullptr, 0, &item, 1) == expected_force_status &&
                generativeqc_batch_get_scf_diagnostic(batch, 0, nullptr) == expected_force_status,
            "LDA batch force execution/diagnostics disagree with its prepared capability");
    generativeqc_batch_destroy(batch);

#if GENERATIVEQC_HAS_CUDA
    generativeqc_context_descriptor cuda_descriptor{sizeof(generativeqc_context_descriptor),
                                                    GENERATIVEQC_ABI_VERSION, 0,
                                                    GENERATIVEQC_BACKEND_CUDA};
    generativeqc_context* cuda_context = nullptr;
    if (generativeqc_context_create(&cuda_descriptor, &cuda_context) ==
        GENERATIVEQC_STATUS_SUCCESS) {
      struct KsEndpoint {
        generativeqc_method carrier;
        bool uks;
        bool pbe0;
        bool b3lyp;
      };
      const std::array<KsEndpoint, 10> ks_endpoints{{
          {GENERATIVEQC_METHOD_LDA_RKS, false, false, false},
          {GENERATIVEQC_METHOD_PBE_RKS, false, false, false},
          {GENERATIVEQC_METHOD_R2SCAN_RKS, false, false, false},
          {GENERATIVEQC_METHOD_PBE_RKS, false, true, false},
          {GENERATIVEQC_METHOD_PBE_RKS, false, false, true},
          {GENERATIVEQC_METHOD_LDA_UKS, true, false, false},
          {GENERATIVEQC_METHOD_PBE_UKS, true, false, false},
          {GENERATIVEQC_METHOD_R2SCAN_UKS, true, false, false},
          {GENERATIVEQC_METHOD_PBE_UKS, true, true, false},
          {GENERATIVEQC_METHOD_PBE_UKS, true, false, true},
      }};
      for (const auto& endpoint : ks_endpoints) {
        const auto ks = endpoint.carrier;
        const bool uks = endpoint.uks;
        const bool pbe0 = endpoint.pbe0;
        const bool b3lyp = endpoint.b3lyp;
        Fixture cpu_fixture(GENERATIVEQC_BACKEND_CPU_REFERENCE, uks ? 1 : 0, uks ? 2 : 1);
        generativeqc_system* cuda_system =
            Fixture::create_system(cuda_context, uks ? 1 : 0, uks ? 2 : 1);
        method = lda_method();
        method.method = ks;
        const std::array<generativeqc_ks_semilocal_component, 2> pbe0_components{{
            {"GGA_C_PBE", 1.0},
            {"GGA_X_PBE", 0.75},
        }};
        const std::array<generativeqc_ks_semilocal_component, 4> b3lyp_components{{
            {"LDA_X", 0.08},
            {"GGA_X_B88", 0.72},
            {"LDA_C_VWN_RPA", 0.19},
            {"GGA_C_LYP", 0.81},
        }};
        std::array<generativeqc_ks_exchange_term, 1> hybrid_exchange{{
            {GENERATIVEQC_KS_EXCHANGE_FULL_RANGE, b3lyp ? 0.20 : 0.25, 0.0,
             b3lyp ? (uks ? -0.20 : -0.10) : (uks ? -0.25 : -0.125)},
        }};
        generativeqc_ks_options hybrid_options{};
        if (pbe0 || b3lyp) {
          hybrid_options.struct_size = sizeof(hybrid_options);
          hybrid_options.abi_version = GENERATIVEQC_ABI_VERSION;
          hybrid_options.scf_domain = b3lyp ? "b3lyp-vwn-rpa-tail-v1/density-vacuum-1e-18"
                                            : "semilocal-scaled-v1/pbe-spin-c2-1e-18";
          hybrid_options.grid_version = 1;
          hybrid_options.radial_points = 64;
          hybrid_options.angular_polar = 12;
          hybrid_options.angular_azimuth = 24;
          hybrid_options.partition_iterations = 3;
          hybrid_options.coincident_tolerance = 1e-12;
          hybrid_options.tile_points = 256;
          hybrid_options.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED;
          hybrid_options.spin_channels = uks ? 2 : 1;
          hybrid_options.semilocal_components =
              b3lyp ? b3lyp_components.data() : pbe0_components.data();
          hybrid_options.semilocal_component_count =
              b3lyp ? b3lyp_components.size() : pbe0_components.size();
          hybrid_options.exchange_terms = hybrid_exchange.data();
          hybrid_options.exchange_term_count = hybrid_exchange.size();
          method.ks_options = &hybrid_options;
        }
        generativeqc_calculation *cpu_calculation = nullptr, *cuda_calculation = nullptr;
        require(
            generativeqc_calculation_prepare(cpu_fixture.context, cpu_fixture.system, &method,
                                             &cpu_calculation) == GENERATIVEQC_STATUS_SUCCESS &&
                generativeqc_calculation_prepare(cuda_context, cuda_system, &method,
                                                 &cuda_calculation) == GENERATIVEQC_STATUS_SUCCESS,
            "CPU/CUDA KS preparation failed");
        auto cpu_result = unconverged, cuda_result = unconverged;
        const auto cpu_status = generativeqc_calculation_execute(cpu_calculation, &cpu_result);
        const auto cuda_status = generativeqc_calculation_execute(cuda_calculation, &cuda_result);
        const char* cuda_detail = generativeqc_context_get_last_detail(cuda_context);
        require(cpu_status == GENERATIVEQC_STATUS_SUCCESS &&
                    cuda_status == GENERATIVEQC_STATUS_SUCCESS &&
                    cuda_result.executed_backend == GENERATIVEQC_BACKEND_CUDA &&
                    cuda_result.density_rms < 1e-9 &&
                    std::abs(cuda_result.energy - cpu_result.energy) < 1e-10,
                ("public native CUDA KS energy/residual/backend differs from CPU: method=" +
                 std::to_string(ks) + " CPU status=" + std::to_string(cpu_status) +
                 " CUDA status=" + std::to_string(cuda_status) +
                 " detail=" + (cuda_detail ? cuda_detail : ""))
                    .c_str());
        const auto cold = cuda_result;
        require(generativeqc_calculation_execute(cuda_calculation, &cuda_result) ==
                        GENERATIVEQC_STATUS_SUCCESS &&
                    cuda_result.iterations <= cold.iterations &&
                    std::abs(cuda_result.energy - cold.energy) < 1e-11,
                "public CUDA KS compatible replay changed the endpoint");
        if (!uks)
          require(cuda_result.iterations == 1,
                  "same-geometry CUDA RKS warm replay did not reuse its validated energy baseline");

        auto auto_method = method;
        auto_method.precision_mode = GENERATIVEQC_PRECISION_AUTO;
        generativeqc_calculation* auto_calculation = nullptr;
        const auto auto_status = generativeqc_calculation_prepare(cuda_context, cuda_system,
                                                                  &auto_method, &auto_calculation);
        // AUTO is component-wise: Direct Coulomb J may use mixed arithmetic for every
        // admitted direct method, qualified LDA/PBE/r2SCAN density contractions may
        // additionally use FP32 products, while exact K/tau/final audits remain FP64.
        require(auto_status == GENERATIVEQC_STATUS_SUCCESS && auto_calculation != nullptr,
                "CUDA KS automatic-precision preparation failed");
        auto auto_result = unconverged;
        const char* saved_chunk = std::getenv("GENERATIVEQC_CUDA_KS_CHUNK");
        const std::string saved_chunk_value = saved_chunk ? saved_chunk : "";
        require(setenv("GENERATIVEQC_CUDA_KS_CHUNK", "2", 1) == 0,
                "cannot enable the CUDA KS chunk integration regression");
        require(generativeqc_calculation_execute(auto_calculation, &auto_result) ==
                        GENERATIVEQC_STATUS_SUCCESS &&
                    auto_result.converged == 1 && std::abs(auto_result.energy - cold.energy) < 2e-8,
                "CUDA KS component-wise AUTO target refinement changed the FP64 endpoint");
        generativeqc_precision_provenance precision{sizeof(generativeqc_precision_provenance),
                                                    GENERATIVEQC_ABI_VERSION};
        require(generativeqc_calculation_get_precision_provenance(auto_calculation, &precision) ==
                        GENERATIVEQC_STATUS_SUCCESS &&
                    precision.requested_mode == GENERATIVEQC_PRECISION_AUTO &&
                    precision.effective_bits == 32U && precision.strict_refinement_applied == 1 &&
                    precision.refinement_iterations >= 1U,
                ("CUDA KS AUTO provenance omitted actual FP32 work or FP64 refinement: method=" +
                 std::to_string(ks) + " bits=" + std::to_string(precision.effective_bits) +
                 " strict=" + std::to_string(precision.strict_refinement_applied) +
                 " iterations=" + std::to_string(precision.refinement_iterations))
                    .c_str());
        require(saved_chunk
                    ? setenv("GENERATIVEQC_CUDA_KS_CHUNK", saved_chunk_value.c_str(), 1) == 0
                    : unsetenv("GENERATIVEQC_CUDA_KS_CHUNK") == 0,
                "cannot restore the CUDA KS chunk integration regression environment");
        generativeqc_calculation_destroy(auto_calculation);

        if (ks == GENERATIVEQC_METHOD_LDA_RKS) {
          // Cover both the owner and generated-XC error boundaries. Neither
          // runtime nor allocation failure may be hidden by a cold warm retry.
          using fail_function = void (*)();
          const std::array<std::pair<fail_function, generativeqc_status>, 3> failures{{
              {&ks_cuda_fail_next_runtime_for_test_v1, GENERATIVEQC_STATUS_CUDA_ERROR},
              {&xc_cuda_fail_next_runtime_for_test_v1, GENERATIVEQC_STATUS_CUDA_ERROR},
              {&xc_cuda_fail_next_allocation_for_test_v1, GENERATIVEQC_STATUS_OUT_OF_MEMORY},
          }};
          for (const auto& [fail, expected_status] : failures) {
            fail();
            require(
                generativeqc_calculation_execute(cuda_calculation, &cuda_result) == expected_status,
                "CUDA KS runtime failure lost its public status");
            require(generativeqc_calculation_execute(cuda_calculation, &cuda_result) ==
                        GENERATIVEQC_STATUS_SUCCESS,
                    "CUDA KS runtime failure prevented single-point recovery");
            generativeqc_system* cuda_systems[]{cuda_system};
            generativeqc_batch* cuda_batch = nullptr;
            require(generativeqc_batch_prepare(cuda_context, cuda_systems, 1, &method,
                                               GENERATIVEQC_BATCH_ENABLE_WARM_STARTS,
                                               &cuda_batch) == GENERATIVEQC_STATUS_SUCCESS &&
                        cuda_batch != nullptr,
                    "LDA RKS CUDA warm batch preparation failed");
            generativeqc_batch_item_result_descriptor cuda_item{};
            cuda_item.struct_size = sizeof(cuda_item);
            cuda_item.abi_version = GENERATIVEQC_ABI_VERSION;
            require(generativeqc_batch_execute(cuda_batch, nullptr, 0, &cuda_item, 1) ==
                            GENERATIVEQC_STATUS_SUCCESS &&
                        cuda_item.status == GENERATIVEQC_STATUS_SUCCESS,
                    "LDA RKS CUDA warm batch did not establish a seed");
            cuda_item = {};
            cuda_item.struct_size = sizeof(cuda_item);
            cuda_item.abi_version = GENERATIVEQC_ABI_VERSION;
            fail();
            require(generativeqc_batch_execute(cuda_batch, nullptr, 0, &cuda_item, 1) ==
                            GENERATIVEQC_STATUS_SUCCESS &&
                        cuda_item.status == expected_status && cuda_item.warm_start_used &&
                        !cuda_item.warm_start_fallback,
                    "CUDA warm replay retried or misclassified a device failure");
            cuda_item = {};
            cuda_item.struct_size = sizeof(cuda_item);
            cuda_item.abi_version = GENERATIVEQC_ABI_VERSION;
            require(generativeqc_batch_execute(cuda_batch, nullptr, 0, &cuda_item, 1) ==
                            GENERATIVEQC_STATUS_SUCCESS &&
                        cuda_item.status == GENERATIVEQC_STATUS_SUCCESS &&
                        cuda_item.warm_start_used,
                    "CUDA warm replay did not recover after a device failure");
            generativeqc_batch_destroy(cuda_batch);
          }
        }
        cuda_result.forces = forces.data();
        cuda_result.force_count = static_cast<uint32_t>(forces.size());
        generativeqc_property_flags cuda_properties{};
        require(generativeqc_calculation_get_supported_properties_v1(
                    cuda_calculation, &cuda_properties) == GENERATIVEQC_STATUS_SUCCESS,
                "CUDA force capability query failed");
        require(generativeqc_calculation_execute(cuda_calculation, &cuda_result) ==
                    ((cuda_properties & GENERATIVEQC_PROPERTY_FORCES)
                         ? GENERATIVEQC_STATUS_SUCCESS
                         : GENERATIVEQC_STATUS_NOT_IMPLEMENTED),
                "public CUDA KS force request disagrees with its prepared capability");
        generativeqc_calculation_destroy(cpu_calculation);
        generativeqc_calculation_destroy(cuda_calculation);
        generativeqc_system_destroy(cuda_system);
      }
      struct RshEndpoint {
        generativeqc_method carrier;
        bool unrestricted;
      };
      // The semantic graph owns RSH eligibility. Exercise the exact same
      // PBE-SR/LR graph through two historical carrier IDs for each spin.
      const std::array<RshEndpoint, 4> rsh_endpoints{{
          {GENERATIVEQC_METHOD_LDA_RKS, false},
          {GENERATIVEQC_METHOD_PBE_RKS, false},
          {GENERATIVEQC_METHOD_LDA_UKS, true},
          {GENERATIVEQC_METHOD_PBE_UKS, true},
      }};
      for (const auto& endpoint : rsh_endpoints) {
        const auto charge = endpoint.unrestricted ? 1 : 0;
        const auto multiplicity = endpoint.unrestricted ? 2 : 1;
        Fixture cpu_fixture(GENERATIVEQC_BACKEND_CPU_REFERENCE, charge, multiplicity);
        generativeqc_system* cuda_system =
            Fixture::create_system(cuda_context, charge, multiplicity);
        method = lda_method();
        method.method = endpoint.carrier;

        const std::array<generativeqc_ks_semilocal_component, 2> components{{
            {"GGA_X_PBE", 1.0},
            {"GGA_C_PBE", 1.0},
        }};
        const double divisor = endpoint.unrestricted ? 1.0 : 2.0;
        std::array<generativeqc_ks_exchange_term, 2> exchange{{
            {GENERATIVEQC_KS_EXCHANGE_SHORT_RANGE, 0.2, 0.3, -0.2 / divisor},
            {GENERATIVEQC_KS_EXCHANGE_LONG_RANGE, 0.8, 0.3, -0.8 / divisor},
        }};
        generativeqc_ks_options rsh_options{};
        rsh_options.struct_size = sizeof(rsh_options);
        rsh_options.abi_version = GENERATIVEQC_ABI_VERSION;
        rsh_options.scf_domain = "semilocal-scaled-v1/pbe-spin-c2-1e-18";
        rsh_options.grid_version = 1;
        rsh_options.radial_points = 64;
        rsh_options.angular_polar = 12;
        rsh_options.angular_azimuth = 24;
        rsh_options.partition_iterations = 3;
        rsh_options.coincident_tolerance = 1e-12;
        rsh_options.tile_points = 256;
        rsh_options.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED;
        rsh_options.spin_channels = endpoint.unrestricted ? 2 : 1;
        rsh_options.semilocal_components = components.data();
        rsh_options.semilocal_component_count = components.size();
        rsh_options.exchange_terms = exchange.data();
        rsh_options.exchange_term_count = exchange.size();
        method.ks_options = &rsh_options;

        generativeqc_calculation *cpu_calculation = nullptr, *cuda_calculation = nullptr;
        const auto cpu_prepare = generativeqc_calculation_prepare(
            cpu_fixture.context, cpu_fixture.system, &method, &cpu_calculation);
        const auto cuda_prepare =
            generativeqc_calculation_prepare(cuda_context, cuda_system, &method, &cuda_calculation);
        const char* cuda_prepare_detail = generativeqc_context_get_last_detail(cuda_context);
        require(cpu_prepare == GENERATIVEQC_STATUS_SUCCESS &&
                    cuda_prepare == GENERATIVEQC_STATUS_SUCCESS && cpu_calculation &&
                    cuda_calculation,
                ("generic RSH CPU/CUDA preparation failed: carrier=" +
                 std::to_string(endpoint.carrier) +
                 " CUDA detail=" + (cuda_prepare_detail ? cuda_prepare_detail : ""))
                    .c_str());

        auto cpu_result = unconverged, cuda_result = unconverged;
        const auto cpu_status = generativeqc_calculation_execute(cpu_calculation, &cpu_result);
        const auto cuda_status = generativeqc_calculation_execute(cuda_calculation, &cuda_result);
        const char* cuda_detail = generativeqc_context_get_last_detail(cuda_context);
        require(cpu_status == GENERATIVEQC_STATUS_SUCCESS &&
                    cuda_status == GENERATIVEQC_STATUS_SUCCESS && cpu_result.converged &&
                    cuda_result.converged &&
                    cuda_result.executed_backend == GENERATIVEQC_BACKEND_CUDA &&
                    cuda_result.density_rms < 1e-9 &&
                    std::abs(cuda_result.energy - cpu_result.energy) < 1e-10,
                ("generic RSH CUDA endpoint differs from CPU: carrier=" +
                 std::to_string(endpoint.carrier) + " CPU status=" + std::to_string(cpu_status) +
                 " CUDA status=" + std::to_string(cuda_status) +
                 " detail=" + (cuda_detail ? cuda_detail : ""))
                    .c_str());
        const auto cold = cuda_result;
        require(generativeqc_calculation_execute(cuda_calculation, &cuda_result) ==
                        GENERATIVEQC_STATUS_SUCCESS &&
                    cuda_result.converged && cuda_result.iterations <= cold.iterations &&
                    std::abs(cuda_result.energy - cold.energy) < 1e-11,
                "generic RSH compatible CUDA replay changed the endpoint");

        auto cpu_df_method = method;
        cpu_df_method.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
        auto cuda_df_method = method;
        cuda_df_method.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CUDA;
        generativeqc_calculation *cpu_df = nullptr, *cuda_df = nullptr;
        const auto cpu_df_prepare = generativeqc_calculation_prepare(
            cpu_fixture.context, cpu_fixture.system, &cpu_df_method, &cpu_df);
        const auto cuda_df_prepare =
            generativeqc_calculation_prepare(cuda_context, cuda_system, &cuda_df_method, &cuda_df);
        const char* cuda_df_detail = generativeqc_context_get_last_detail(cuda_context);
        require(cpu_df_prepare == GENERATIVEQC_STATUS_SUCCESS &&
                    cuda_df_prepare == GENERATIVEQC_STATUS_SUCCESS && cpu_df && cuda_df,
                ("generic mixed-DF RSH preparation failed: carrier=" +
                 std::to_string(endpoint.carrier) +
                 " CUDA detail=" + (cuda_df_detail ? cuda_df_detail : ""))
                    .c_str());
        auto cpu_df_result = unconverged, cuda_df_result = unconverged;
        const auto cpu_df_status = generativeqc_calculation_execute(cpu_df, &cpu_df_result);
        const auto cuda_df_status = generativeqc_calculation_execute(cuda_df, &cuda_df_result);
        cuda_df_detail = generativeqc_context_get_last_detail(cuda_context);
        require(
            cpu_df_status == GENERATIVEQC_STATUS_SUCCESS &&
                cuda_df_status == GENERATIVEQC_STATUS_SUCCESS && cpu_df_result.converged &&
                cuda_df_result.converged &&
                std::abs(cuda_df_result.energy - cpu_df_result.energy) < 1e-10,
            ("generic mixed-DF RSH CUDA endpoint differs from CPU: carrier=" +
             std::to_string(endpoint.carrier) + " detail=" + (cuda_df_detail ? cuda_df_detail : ""))
                .c_str());
        generativeqc_calculation_destroy(cpu_df);
        generativeqc_calculation_destroy(cuda_df);

        generativeqc_calculation_destroy(cpu_calculation);
        generativeqc_calculation_destroy(cuda_calculation);
        generativeqc_system_destroy(cuda_system);
      }

      struct SplitHybridEndpoint {
        generativeqc_method method;
        bool unrestricted;
        const char* exchange_component;
        const char* correlation_component;
        double exact_exchange;
      };
      const std::array<SplitHybridEndpoint, 4> split_hybrids{{
          {GENERATIVEQC_METHOD_PBE_RKS, false, "HYB_MGGA_X_M06_2X", "MGGA_C_M06_2X", 0.54},
          {GENERATIVEQC_METHOD_PBE_UKS, true, "HYB_MGGA_X_M06_2X", "MGGA_C_M06_2X", 0.54},
          {GENERATIVEQC_METHOD_PBE_RKS, false, "HYB_MGGA_X_MN15", "MGGA_C_MN15", 0.44},
          {GENERATIVEQC_METHOD_PBE_UKS, true, "HYB_MGGA_X_MN15", "MGGA_C_MN15", 0.44},
      }};
      for (const auto& endpoint : split_hybrids) {
        const auto charge = endpoint.unrestricted ? 1 : 0;
        const auto multiplicity = endpoint.unrestricted ? 2 : 1;
        Fixture cpu_fixture(GENERATIVEQC_BACKEND_CPU_REFERENCE, charge, multiplicity);
        generativeqc_system* cuda_system =
            Fixture::create_system(cuda_context, charge, multiplicity);
        method = lda_method();
        method.method = endpoint.method;

        const std::array<generativeqc_ks_semilocal_component, 2> components{{
            {endpoint.exchange_component, 1.0},
            {endpoint.correlation_component, 1.0},
        }};
        std::array<generativeqc_ks_exchange_term, 1> exchange{{
            {GENERATIVEQC_KS_EXCHANGE_FULL_RANGE, endpoint.exact_exchange, 0.0,
             -endpoint.exact_exchange / (endpoint.unrestricted ? 1.0 : 2.0)},
        }};
        generativeqc_ks_options split_options{};
        split_options.struct_size = sizeof(split_options);
        split_options.abi_version = GENERATIVEQC_ABI_VERSION;
        split_options.scf_domain = "libxc-7.0/split-global-hybrid-v1";
        split_options.grid_version = 1;
        split_options.radial_points = 64;
        split_options.angular_polar = 12;
        split_options.angular_azimuth = 24;
        split_options.partition_iterations = 3;
        split_options.coincident_tolerance = 1e-12;
        split_options.tile_points = 256;
        split_options.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED;
        split_options.spin_channels = endpoint.unrestricted ? 2 : 1;
        split_options.semilocal_components = components.data();
        split_options.semilocal_component_count = components.size();
        split_options.exchange_terms = exchange.data();
        split_options.exchange_term_count = exchange.size();
        method.ks_options = &split_options;

        generativeqc_calculation* cpu_calculation = nullptr;
        require(generativeqc_calculation_prepare(cpu_fixture.context, cpu_fixture.system, &method,
                                                 &cpu_calculation) ==
                        GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
                    cpu_calculation == nullptr,
                "split-global-hybrid public selector unexpectedly admitted CPU execution");

        generativeqc_calculation* cuda_calculation = nullptr;
        const auto prepare_status =
            generativeqc_calculation_prepare(cuda_context, cuda_system, &method, &cuda_calculation);
        const char* prepare_detail = generativeqc_context_get_last_detail(cuda_context);
        require(prepare_status == GENERATIVEQC_STATUS_SUCCESS && cuda_calculation != nullptr,
                ("split-global-hybrid public CUDA preparation failed: method=" +
                 std::to_string(endpoint.method) + " status=" + std::to_string(prepare_status) +
                 " detail=" + (prepare_detail ? prepare_detail : ""))
                    .c_str());
        auto result = unconverged;
        const auto execute_status = generativeqc_calculation_execute(cuda_calculation, &result);
        const char* execute_detail = generativeqc_context_get_last_detail(cuda_context);
        require(execute_status == GENERATIVEQC_STATUS_SUCCESS && result.converged &&
                    result.executed_backend == GENERATIVEQC_BACKEND_CUDA &&
                    std::isfinite(result.energy) && result.density_rms < 1e-9,
                ("split-global-hybrid public CUDA endpoint failed: method=" +
                 std::to_string(endpoint.method) + " status=" + std::to_string(execute_status) +
                 " detail=" + (execute_detail ? execute_detail : ""))
                    .c_str());

        auto auto_method = method;
        auto_method.precision_mode = GENERATIVEQC_PRECISION_AUTO;
        generativeqc_calculation* auto_calculation = nullptr;
        require(
            generativeqc_calculation_prepare(cuda_context, cuda_system, &auto_method,
                                             &auto_calculation) == GENERATIVEQC_STATUS_SUCCESS &&
                auto_calculation != nullptr,
            "split-global-hybrid public CUDA endpoint lost shared AUTO admission");
        auto auto_result = unconverged;
        require(generativeqc_calculation_execute(auto_calculation, &auto_result) ==
                        GENERATIVEQC_STATUS_SUCCESS &&
                    auto_result.converged &&
                    auto_result.executed_backend == GENERATIVEQC_BACKEND_CUDA &&
                    std::abs(auto_result.energy - result.energy) < 2e-8,
                "split-global-hybrid AUTO endpoint differs from strict physical energy");
        generativeqc_calculation_destroy(auto_calculation);

        auto bad_exchange = exchange;
        bad_exchange[0].coefficient -= 0.01;
        bad_exchange[0].fock_coefficient =
            -bad_exchange[0].coefficient / (endpoint.unrestricted ? 1.0 : 2.0);
        auto bad_options = split_options;
        bad_options.exchange_terms = bad_exchange.data();
        auto bad_method = method;
        bad_method.ks_options = &bad_options;
        generativeqc_calculation* bad_calculation = nullptr;
        require(generativeqc_calculation_prepare(cuda_context, cuda_system, &bad_method,
                                                 &bad_calculation) ==
                        GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
                    bad_calculation == nullptr,
                "split-global-hybrid CUDA admission accepted the wrong exact-exchange fraction");

        generativeqc_calculation_destroy(cuda_calculation);
        generativeqc_system_destroy(cuda_system);
      }
      generativeqc_context_destroy(cuda_context);
    }
#endif
    std::cout << "Context-qualified native KS energy and force contract passed\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "test failure: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
