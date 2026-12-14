#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#include "api/handles.hpp"
#include "api/ks_snapshot.hpp"
#include "generativeqc/generativeqc.h"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"

extern "C" generativeqc_status generativeqc_ks_batch_supported_properties_v1(
    const generativeqc_batch* batch, std::uint32_t index, generativeqc_property_flags* output);

namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct Environment {
  generativeqc_context* context{};
  generativeqc_system* system{};
  generativeqc_calculation* calculation{};
  bool unrestricted{};

  explicit Environment(double displacement = 0.0, bool polarized = false)
      : unrestricted(polarized) {
    const generativeqc_context_descriptor context_options{sizeof(generativeqc_context_descriptor),
                                                          GENERATIVEQC_ABI_VERSION, 0,
                                                          GENERATIVEQC_BACKEND_CPU_REFERENCE};
    require(generativeqc_context_create(&context_options, &context) == GENERATIVEQC_STATUS_SUCCESS,
            "failed to create native CPU context");
    const std::array<generativeqc_atom, 2> atoms{
        {{1, 0.0, 0.0, -0.7}, {1, 0.0, 0.0, 0.7 + displacement}}};
    const std::array<generativeqc_primitive, 6> primitives{{
        {3.425250914, 0.1543289673},
        {0.6239137298, 0.5353281423},
        {0.168855404, 0.4446345422},
        {3.425250914, 0.1543289673},
        {0.6239137298, 0.5353281423},
        {0.168855404, 0.4446345422},
    }};
    const std::array<generativeqc_shell, 2> shells{{{0, 0, 0, 3}, {1, 0, 3, 3}}};
    const generativeqc_system_descriptor system_options{sizeof(generativeqc_system_descriptor),
                                                        GENERATIVEQC_ABI_VERSION,
                                                        atoms.data(),
                                                        2,
                                                        shells.data(),
                                                        2,
                                                        primitives.data(),
                                                        6,
                                                        unrestricted ? 1 : 0,
                                                        unrestricted ? 2u : 1u,
                                                        GENERATIVEQC_BASIS_CARTESIAN};
    require(generativeqc_system_create(context, &system_options, &system) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "failed to create H2/STO-3G native system");
  }
  ~Environment() {
    generativeqc_calculation_destroy(calculation);
    generativeqc_system_destroy(system);
    generativeqc_context_destroy(context);
  }
  Environment(const Environment&) = delete;
  Environment& operator=(const Environment&) = delete;

  void prepare(generativeqc_density_fitting_mode fitting, bool pbe0 = false,
               std::uint32_t max_iterations = 200) {
    generativeqc_calculation_destroy(calculation);
    calculation = nullptr;
    generativeqc_method_descriptor method{};
    method.struct_size = sizeof(method);
    method.abi_version = GENERATIVEQC_ABI_VERSION;
    method.method = unrestricted ? GENERATIVEQC_METHOD_PBE_UKS : GENERATIVEQC_METHOD_PBE_RKS;
    method.max_iterations = max_iterations;
    method.diis_history = 8;
    method.energy_tolerance = 1.0e-12;
    method.density_tolerance = 1.0e-10;
    method.screening_tolerance = 1.0e-14;
    method.density_fitting_mode = fitting;
    method.density_fitting_relative_threshold = 1.0e-10;
    method.precision_mode = GENERATIVEQC_PRECISION_FP64;
    method.ks_options = pbe0 ? pbe0_options(unrestricted) : nullptr;
    require(generativeqc_calculation_prepare(context, system, &method, &calculation) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "failed to prepare native PBE integral source owner");
  }

  /** Match the native semantic PBE0 contract, not an independent force model. */
  static const generativeqc_ks_options* pbe0_options(bool unrestricted = false) {
    static const std::array<generativeqc_ks_semilocal_component, 2> components{
        {{"GGA_C_PBE", 1.0}, {"GGA_X_PBE", 0.75}}};
    static const std::array<generativeqc_ks_exchange_term, 1> exchange{
        {{GENERATIVEQC_KS_EXCHANGE_FULL_RANGE, 0.25, 0.0, -0.125}}};
    static const auto options = [&] {
      generativeqc_ks_options value{};
      value.struct_size = sizeof(value);
      value.abi_version = GENERATIVEQC_ABI_VERSION;
      value.scf_domain = "semilocal-scaled-v1/pbe-spin-c2-1e-18";
      value.grid_version = 1;
      value.radial_points = 64;
      value.angular_polar = 12;
      value.angular_azimuth = 24;
      value.partition_iterations = 3;
      value.coincident_tolerance = 1e-12;
      value.tile_points = 256;
      value.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED;
      value.spin_channels = 1;
      value.semilocal_components = components.data();
      value.semilocal_component_count = components.size();
      value.exchange_terms = exchange.data();
      value.exchange_term_count = exchange.size();
      return value;
    }();
    static const std::array<generativeqc_ks_exchange_term, 1> uks_exchange{
        {{GENERATIVEQC_KS_EXCHANGE_FULL_RANGE, 0.25, 0.0, -0.25}}};
    static const auto uks_options = [&] {
      auto value = options;
      value.spin_channels = 2;
      value.exchange_terms = uks_exchange.data();
      return value;
    }();
    return unrestricted ? &uks_options : &options;
  }

  double execute_energy() const {
    generativeqc_result_descriptor result{};
    result.struct_size = sizeof(result);
    result.abi_version = GENERATIVEQC_ABI_VERSION;
    require(generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS &&
                result.converged && std::isfinite(result.energy),
            "native PBE SCF did not converge before stationary source read");
    return result.energy;
  }
};

constexpr std::size_t kSourceCount = 4 * 3 * 2;
constexpr std::size_t kWorkCount = 9;
constexpr std::size_t kBudget = 8u << 20;

void test_single_prepared_stationary_sources(generativeqc_density_fitting_mode fitting, bool pbe0,
                                             bool unrestricted) {
  Environment environment(0.0, unrestricted);
  environment.prepare(fitting, pbe0);
  std::array<double, kSourceCount> sources;
  std::array<std::uint64_t, kWorkCount> work;
  sources.fill(1234.0);
  work.fill(4321);

  auto read = [&](std::size_t size = kSourceCount, std::size_t budget = kBudget) {
    return generativeqc_ks_calculation_integral_sources_v1(environment.calculation, sources.data(),
                                                           size, budget, work.data(), work.size());
  };

  require(read() == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "native stationary source read accepted an unexecuted SCF frame");
  require(std::all_of(sources.begin(), sources.end(), [](double x) { return x == 1234.0; }),
          "failed stationary source preflight modified output");

  environment.execute_energy();
  require(read(kSourceCount - 1) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "native stationary source accepted an incorrectly sized output");
  require(read(kSourceCount, 32) == GENERATIVEQC_STATUS_OUT_OF_MEMORY,
          "stationary source ignored its compact publication budget");
  require(sources.front() == 1234.0 && work.front() == 4321,
          "failed native stationary source check wrote to user buffers");

  require(read() == GENERATIVEQC_STATUS_SUCCESS,
          "verified native single-system CPU DF stationary sources failed");
  require(std::all_of(sources.begin(), sources.end(), [](double x) { return std::isfinite(x); }),
          "stationary integral sources contain nonfinite entries");
  require(std::any_of(sources.begin() + 12, sources.begin() + 18,
                      [](double x) { return std::abs(x) > 1.0e-9; }),
          "PBE DF Coulomb nuclear derivative is unexpectedly absent");
  require(pbe0
              ? std::any_of(sources.begin() + 18, sources.end(),
                            [](double x) { return std::abs(x) > 1e-9; })
              : std::all_of(sources.begin() + 18, sources.end(), [](double x) { return x == 0.0; }),
          "stationary exact-exchange derivative disagrees with the composition");
  if (fitting == GENERATIVEQC_DENSITY_FITTING_NONE) {
    const auto exact_budget = work[3];
    sources.fill(1234.0);
    work.fill(4321);
    require(read(kSourceCount, exact_budget - 1) == GENERATIVEQC_STATUS_OUT_OF_MEMORY,
            "Direct stationary sources ignored the workspace boundary");
    require(sources.front() == 1234.0 && work.front() == 4321,
            "Direct workspace rejection published partial results");
    require(read(kSourceCount, exact_budget) == GENERATIVEQC_STATUS_SUCCESS,
            "Direct stationary sources rejected their exact workspace budget");
  }
  const auto original = sources;
  require(read() == GENERATIVEQC_STATUS_SUCCESS,
          "prepared native stationary integral source replay failed");
  for (std::size_t i = 0; i < kSourceCount; ++i)
    require(std::abs(sources[i] - original[i]) <= 1.0e-9,
            "single-system stationary integral response replay changed");

  // Attempted execution invalidates the final-state generation even if the
  // public C result descriptor itself is rejected before any SCF iteration.
  generativeqc_result_descriptor bad{};
  require(generativeqc_calculation_execute(environment.calculation, &bad) ==
              GENERATIVEQC_STATUS_ABI_MISMATCH,
          "invalid result descriptor unexpectedly accepted");
  sources.fill(1234.0);
  work.fill(4321);
  require(read() == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "native stationary sources read through a revoked final-state token");
  require(sources.front() == 1234.0 && work.front() == 4321,
          "stale final-state rejection wrote partial stationary sources");

  environment.execute_energy();
  require(read() == GENERATIVEQC_STATUS_SUCCESS,
          "native stationary source read failed after a fresh SCF replay");
}

/** Nonconverged SCF is not a stationary force lease, even when its prepared
 * model is supported. Neither full nor partial force outputs may be written. */
void test_nonconverged_direct_sources(bool unrestricted) {
  Environment environment(0.0, unrestricted);
  environment.prepare(GENERATIVEQC_DENSITY_FITTING_NONE, true, 1);
  std::array<double, 6> forces;
  forces.fill(1234.0);
  generativeqc_result_descriptor result{};
  result.struct_size = sizeof(result);
  result.abi_version = GENERATIVEQC_ABI_VERSION;
  result.forces = forces.data();
  result.force_count = forces.size();
  require(generativeqc_calculation_execute(environment.calculation, &result) ==
                  GENERATIVEQC_STATUS_NOT_CONVERGED &&
              !result.converged,
          "one-iteration Direct KS control unexpectedly converged");
  require(std::all_of(forces.begin(), forces.end(), [](double value) { return value == 1234.0; }),
          "nonconverged Direct KS published partial forces");
  std::array<double, kSourceCount> sources;
  std::array<std::uint64_t, kWorkCount> work;
  sources.fill(1234.0);
  work.fill(4321);
  require(generativeqc_ks_calculation_integral_sources_v1(
              environment.calculation, sources.data(), sources.size(), kBudget, work.data(),
              work.size()) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "nonconverged Direct KS granted a stationary source lease");
  require(sources.front() == 1234.0 && work.front() == 4321,
          "nonconverged source rejection modified caller buffers");
}

void test_prepared_cpu_pbe_analytic_forces(generativeqc_density_fitting_mode fitting, bool pbe0,
                                           bool unrestricted) {
  Environment environment(0.0, unrestricted);
  environment.prepare(fitting, pbe0);
  generativeqc_property_flags available{};
  require(generativeqc_calculation_get_supported_properties_v1(
              environment.calculation, &available) == GENERATIVEQC_STATUS_SUCCESS &&
              (available & GENERATIVEQC_PROPERTY_FORCES),
          "CPU DF-PBE prepared force capability is missing");
  std::array<double, 6> forces;
  forces.fill(1234.0);
  generativeqc_result_descriptor result{};
  result.struct_size = sizeof(result);
  result.abi_version = GENERATIVEQC_ABI_VERSION;
  result.forces = forces.data();
  result.force_count = static_cast<std::uint32_t>(forces.size());
  require(generativeqc_calculation_execute(environment.calculation, &result) ==
                  GENERATIVEQC_STATUS_SUCCESS &&
              result.converged && std::isfinite(result.energy),
          "CPU DF-PBE analytic E+F did not converge");
  for (double force : forces)
    require(std::isfinite(force) && force != 1234.0, "nonfinite/missing native PBE force");
  for (unsigned axis = 0; axis < 3; ++axis)
    require(std::abs(forces[axis] + forces[3 + axis]) < 2e-5,
            "native DFT complete force violates translation invariance");

  // Independent displaced *reconverged* molecular energies, not the AO/grid
  // fixed-density derivative test in test_dft.cpp. Both include nuclear,
  // Pulay, J/K, PBE XC and the same moving Becke grid.
  constexpr double step = 5e-4;
  Environment positive(step, unrestricted), negative(-step, unrestricted);
  positive.prepare(fitting, pbe0);
  negative.prepare(fitting, pbe0);
  const double fd = -(positive.execute_energy() - negative.execute_energy()) / (2.0 * step);
  if (!std::isfinite(fd) || std::abs(fd - forces[5]) >= 2e-3)
    throw std::runtime_error("native CPU DF-PBE force disagrees with reconverged FD: FD=" +
                             std::to_string(fd) + " force=" + std::to_string(forces[5]));
}

/** Match the native batch endpoint to the already-qualified single owner;
 * unsupported providers and invalid neighbors must not receive forces. */
void test_prepared_cpu_pbe_batch_forces(generativeqc_density_fitting_mode fitting, bool pbe0,
                                        bool unrestricted) {
  Environment baseline(0.0, unrestricted);
  baseline.prepare(fitting, pbe0);
  std::array<double, 6> single_forces{};
  generativeqc_result_descriptor single{};
  single.struct_size = sizeof(single);
  single.abi_version = GENERATIVEQC_ABI_VERSION;
  single.forces = single_forces.data();
  single.force_count = single_forces.size();
  require(generativeqc_calculation_execute(baseline.calculation, &single) ==
                  GENERATIVEQC_STATUS_SUCCESS &&
              single.converged,
          "single-system native DF-PBE force oracle failed");

  generativeqc_method_descriptor method{};
  method.struct_size = sizeof(method);
  method.abi_version = GENERATIVEQC_ABI_VERSION;
  method.method = unrestricted ? GENERATIVEQC_METHOD_PBE_UKS : GENERATIVEQC_METHOD_PBE_RKS;
  method.max_iterations = 200;
  method.diis_history = 8;
  method.energy_tolerance = 1.0e-12;
  method.density_tolerance = 1.0e-10;
  method.screening_tolerance = 1.0e-14;
  method.density_fitting_mode = fitting;
  method.density_fitting_relative_threshold = 1.0e-10;
  method.precision_mode = GENERATIVEQC_PRECISION_FP64;
  method.ks_options = pbe0 ? Environment::pbe0_options(unrestricted) : nullptr;

  const generativeqc_system* systems[]{baseline.system, baseline.system};
  generativeqc_batch* batch = nullptr;
  require(generativeqc_batch_prepare(baseline.context, systems, 2, &method,
                                     GENERATIVEQC_BATCH_ENABLE_WARM_STARTS,
                                     &batch) == GENERATIVEQC_STATUS_SUCCESS &&
              batch != nullptr,
          "failed to prepare CPU DF-PBE native batch for forces");

  generativeqc_property_flags prepared_properties = 0;
  require(generativeqc_ks_batch_supported_properties_v1(batch, 0, &prepared_properties) ==
                  GENERATIVEQC_STATUS_SUCCESS &&
              (prepared_properties & GENERATIVEQC_PROPERTY_FORCES),
          "native prepared CPU DF-PBE batch did not expose its real force capability");
  require(generativeqc_ks_batch_supported_properties_v1(batch, 1, &prepared_properties) ==
                  GENERATIVEQC_STATUS_SUCCESS &&
              (prepared_properties & GENERATIVEQC_PROPERTY_FORCES),
          "second prepared native DF-PBE item unexpectedly lacks analytic forces");
  const auto before_invalid = prepared_properties;
  require(generativeqc_ks_batch_supported_properties_v1(batch, 2, &prepared_properties) ==
                  GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              prepared_properties == before_invalid,
          "invalid prepared native property query wrote to output");

  std::array<double, 6> first{}, second{};
  std::array<generativeqc_batch_item_result_descriptor, 2> outputs{};
  const auto reset_outputs = [&] {
    outputs = {};
    for (auto& output : outputs) {
      output.struct_size = sizeof(output);
      output.abi_version = GENERATIVEQC_ABI_VERSION;
    }
    outputs[0].forces = first.data();
    outputs[0].force_count = first.size();
    outputs[1].forces = second.data();
    outputs[1].force_count = second.size();
  };
  const auto execute = [&](const generativeqc_batch_input_descriptor* inputs = nullptr,
                           std::uint32_t count = 0) {
    reset_outputs();
    return generativeqc_batch_execute(batch, inputs, count, outputs.data(), outputs.size());
  };
  const auto compare_reference = [&](std::size_t item, const double* forces, double energy) {
    require(outputs[item].status == GENERATIVEQC_STATUS_SUCCESS && outputs[item].converged &&
                std::isfinite(outputs[item].energy) &&
                std::abs(outputs[item].energy - energy) < 1e-7,
            "native CPU DF-PBE batch energy differs from the single owner");
    const auto& actual = item == 0 ? first : second;
    for (std::size_t k = 0; k < actual.size(); ++k)
      require(std::isfinite(actual[k]) && std::abs(actual[k] - forces[k]) < 1e-4,
              "native CPU DF-PBE batch force differs from the single owner");
  };

  require(execute() == GENERATIVEQC_STATUS_SUCCESS, "native CPU DF-PBE batch E+F execution failed");
  compare_reference(0, single_forces.data(), single.energy);
  compare_reference(1, single_forces.data(), single.energy);
  require(execute() == GENERATIVEQC_STATUS_SUCCESS,
          "native CPU DF-PBE repeated warm batch E+F failed");
  compare_reference(0, single_forces.data(), single.energy);
  compare_reference(1, single_forces.data(), single.energy);

  constexpr double displacement = 0.005;
  Environment moved(displacement, unrestricted);
  moved.prepare(fitting, pbe0);
  std::array<double, 6> moved_forces{};
  generativeqc_result_descriptor moved_result{};
  moved_result.struct_size = sizeof(moved_result);
  moved_result.abi_version = GENERATIVEQC_ABI_VERSION;
  moved_result.forces = moved_forces.data();
  moved_result.force_count = moved_forces.size();
  require(generativeqc_calculation_execute(moved.calculation, &moved_result) ==
                  GENERATIVEQC_STATUS_SUCCESS &&
              moved_result.converged,
          "native moved single-system DF-PBE force reference failed");
  std::array<double, 6> moved_coordinates{{0., 0., -0.7, 0., 0., 0.7 + displacement}};
  std::array<generativeqc_batch_input_descriptor, 2> inputs{};
  for (auto& input : inputs) {
    input.struct_size = sizeof(input);
    input.abi_version = GENERATIVEQC_ABI_VERSION;
  }
  inputs[1].coordinates = moved_coordinates.data();
  inputs[1].coordinate_count = moved_coordinates.size();
  require(execute(inputs.data(), inputs.size()) == GENERATIVEQC_STATUS_SUCCESS,
          "native moved-geometry batch E+F execution failed");
  compare_reference(0, single_forces.data(), single.energy);
  compare_reference(1, moved_forces.data(), moved_result.energy);

  // The second item's bad shape is a local failure, never a partial force
  // publication or a reason to poison the valid neighbor's warm state.
  std::array<double, 1> invalid{{0.0}};
  inputs[1].coordinates = invalid.data();
  inputs[1].coordinate_count = invalid.size();
  first.fill(1111.);
  second.fill(2222.);
  require(execute(inputs.data(), inputs.size()) == GENERATIVEQC_STATUS_SUCCESS,
          "one invalid native DFT item incorrectly failed the whole batch");
  compare_reference(0, single_forces.data(), single.energy);
  require(
      outputs[1].status == GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
          std::all_of(second.begin(), second.end(), [](double value) { return value == 2222.; }),
      "invalid native DFT batch neighbor published partial forces");
  require(execute() == GENERATIVEQC_STATUS_SUCCESS,
          "valid replay after a failed DFT batch neighbor did not recover");
  compare_reference(0, single_forces.data(), single.energy);
  compare_reference(1, single_forces.data(), single.energy);
  generativeqc_batch_destroy(batch);

  // The CPU batch returns per-item refusals, even when no force slot qualifies.
  // Arbitrary full-range scaled PBE hybrids are now force-eligible on CPU; use
  // an unqualified long-range hybrid (omega > 0) as the energy-only negative control.
  method.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
  method.method = unrestricted ? GENERATIVEQC_METHOD_PBE_UKS : GENERATIVEQC_METHOD_PBE_RKS;
  auto unqualified = *Environment::pbe0_options(unrestricted);
  const std::array<generativeqc_ks_semilocal_component, 2> components{
      {{"GGA_C_PBE", 1.0}, {"GGA_X_PBE", 0.63}}};
  const std::array<generativeqc_ks_exchange_term, 2> exchange{{
      {GENERATIVEQC_KS_EXCHANGE_SHORT_RANGE, 0.10, 0.4, unrestricted ? -0.10 : -0.05},
      {GENERATIVEQC_KS_EXCHANGE_LONG_RANGE, 0.37, 0.4, unrestricted ? -0.37 : -0.185},
  }};
  unqualified.semilocal_components = components.data();
  unqualified.exchange_terms = exchange.data();
  unqualified.exchange_term_count = exchange.size();
  method.ks_options = &unqualified;
  batch = nullptr;
  require(generativeqc_batch_prepare(baseline.context, systems, 2, &method, 0, &batch) ==
                  GENERATIVEQC_STATUS_SUCCESS &&
              batch != nullptr,
          "CPU Direct DFT batch negative-control preparation failed");
  for (std::uint32_t index = 0; index < outputs.size(); ++index) {
    prepared_properties = 0;
    require(generativeqc_ks_batch_supported_properties_v1(batch, index, &prepared_properties) ==
                    GENERATIVEQC_STATUS_SUCCESS &&
                (prepared_properties & GENERATIVEQC_PROPERTY_ENERGY) &&
                !(prepared_properties & GENERATIVEQC_PROPERTY_FORCES),
            "unqualified range-separated PBE graph did not report energy-only capability");
  }
  first.fill(1111.);
  second.fill(2222.);
  require(execute() == GENERATIVEQC_STATUS_SUCCESS,
          "unqualified CPU Direct batch did not return per-item force statuses");
  for (const auto& output : outputs)
    require(output.status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "unqualified CPU Direct item forces were admitted");
  require(std::all_of(first.begin(), first.end(), [](double x) { return x == 1111.; }) &&
              std::all_of(second.begin(), second.end(), [](double x) { return x == 2222.; }),
          "unqualified batch request published partial DFT forces");

  reset_outputs();
  for (auto& output : outputs) {
    output.forces = nullptr;
    output.force_count = 0;
  }
  require(generativeqc_batch_execute(batch, nullptr, 0, outputs.data(), outputs.size()) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "energy-only CPU Direct replay failed after force refusal");
  for (const auto& output : outputs)
    require(output.status == GENERATIVEQC_STATUS_SUCCESS && output.converged &&
                std::isfinite(output.energy),
            "CPU Direct item did not publish a converged energy after force refusal");
  generativeqc_batch_destroy(batch);
}

/** Native preparation has no opaque ABI auxiliary handle. Prove that both
 * prepared consumers honor its decoded System, while unresolved ABI requests
 * still fail rather than silently fitting in the orbital basis. */
void test_decoded_native_auxiliary(bool unrestricted) {
  using namespace generativeqc;
  Environment environment(0.0, unrestricted);
  auto auxiliary = environment.system->data;
  auxiliary.shells = {{0, 0, {{0.8, 1.0}}}, {0, 2, {{0.6, 1.0}}}, {1, 0, {{0.65, 1.0}}}};
  std::string detail;
  require(molecule::validate_and_normalize(auxiliary, detail) == GENERATIVEQC_STATUS_SUCCESS,
          "invalid independent native auxiliary fixture");
  generativeqc_system opaque_auxiliary{auxiliary};
  generativeqc_method_descriptor descriptor{};
  descriptor.struct_size = sizeof(descriptor);
  descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
  descriptor.method = unrestricted ? GENERATIVEQC_METHOD_PBE_UKS : GENERATIVEQC_METHOD_PBE_RKS;
  descriptor.max_iterations = 200;
  descriptor.diis_history = 8;
  descriptor.energy_tolerance = 1e-12;
  descriptor.density_tolerance = 1e-10;
  descriptor.precision_mode = GENERATIVEQC_PRECISION_FP64;
  descriptor.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
  descriptor.density_fitting_relative_threshold = 1e-10;
  auto& context = environment.context->state;
  const auto& system = environment.system->data;
  auto default_plan = methods::prepare_calculation(context, system, descriptor);
  const auto default_result = default_plan->execute(false);
  auto native_plan = methods::prepare_calculation(context, system, descriptor, &auxiliary);
  const auto native_result = native_plan->execute(false);
  descriptor.density_fitting_auxiliary_basis = &opaque_auxiliary;
  auto abi_plan = methods::prepare_calculation(context, system, descriptor, &auxiliary);
  const auto abi_result = abi_plan->execute(false);
  require(default_result.convergence.converged && native_result.convergence.converged &&
              abi_result.convergence.converged,
          "native auxiliary SCF did not converge");
  require(std::abs(native_result.energy - abi_result.energy) < 1e-11 &&
              std::abs(native_result.energy - default_result.energy) > 1e-5,
          "decoded native auxiliary did not select the independent fit basis");
  descriptor.density_fitting_auxiliary_basis = nullptr;
  auto batch = methods::prepare_batch(context, {system}, descriptor, 0, &auxiliary);
  const auto results = batch->execute(methods::Coordinates(1), false);
  require(results.size() == 1 && results[0].status == GENERATIVEQC_STATUS_SUCCESS &&
              results[0].calculation.convergence.converged &&
              std::abs(results[0].calculation.energy - abi_result.energy) < 1e-11,
          "native batch ignored the decoded auxiliary");
  descriptor.density_fitting_auxiliary_basis = &opaque_auxiliary;
  for (const bool batched : {false, true}) {
    bool rejected = false;
    try {
      if (batched)
        (void)methods::prepare_batch(context, {system}, descriptor, 0);
      else
        (void)methods::prepare_calculation(context, system, descriptor);
    } catch (const methods::MethodError& error) {
      rejected = error.status() == GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    require(rejected, "unresolved ABI auxiliary silently selected a default basis");
  }
}

}  // namespace

int main() {
  try {
    for (const bool unrestricted : {false, true}) test_decoded_native_auxiliary(unrestricted);
    for (const auto fitting :
         {GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE, GENERATIVEQC_DENSITY_FITTING_NONE})
      for (const bool pbe0 : {false, true}) {
        if (fitting == GENERATIVEQC_DENSITY_FITTING_NONE &&
            !generativeqc::integrals::has_packaged_cpu_eri_shell_derivatives())
          continue;
        for (const bool unrestricted : {false, true}) {
          test_single_prepared_stationary_sources(fitting, pbe0, unrestricted);
          test_prepared_cpu_pbe_analytic_forces(fitting, pbe0, unrestricted);
          test_prepared_cpu_pbe_batch_forces(fitting, pbe0, unrestricted);
        }
      }
    if (generativeqc::integrals::has_packaged_cpu_eri_shell_derivatives())
      for (const bool unrestricted : {false, true}) test_nonconverged_direct_sources(unrestricted);
    std::cout << "Native single-system and batch stationary forces: PASS\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "test failure: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
