#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>

#include "generativeqc/cbs_execution.h"

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void test_native_cbs_transaction() {
  const generativeqc_context_descriptor context_descriptor{sizeof(generativeqc_context_descriptor),
                                                           GENERATIVEQC_ABI_VERSION, 0,
                                                           GENERATIVEQC_BACKEND_CPU_REFERENCE};
  generativeqc_context* raw_context{};
  require(
      generativeqc_context_create(&context_descriptor, &raw_context) == GENERATIVEQC_STATUS_SUCCESS,
      "CBS context creation failed");
  const std::unique_ptr<generativeqc_context, decltype(&generativeqc_context_destroy)> context(
      raw_context, generativeqc_context_destroy);

  const std::array<generativeqc_atom, 2> atoms{{{1, 0, 0, -0.7}, {1, 0, 0, 0.7}}};
  const std::array<generativeqc_primitive, 4> primitives{
      {{1.0, 1.0}, {1.0, 1.0}, {0.3, 1.0}, {0.3, 1.0}}};
  const std::array<generativeqc_shell, 4> shells{
      generativeqc_shell{0, 0, 0, 1}, generativeqc_shell{1, 0, 1, 1},
      generativeqc_shell{0, 0, 2, 1}, generativeqc_shell{1, 0, 3, 1}};
  const auto make_system = [&](std::uint32_t shell_count) {
    const generativeqc_system_descriptor descriptor{sizeof(generativeqc_system_descriptor),
                                                    GENERATIVEQC_ABI_VERSION,
                                                    atoms.data(),
                                                    static_cast<std::uint32_t>(atoms.size()),
                                                    shells.data(),
                                                    shell_count,
                                                    primitives.data(),
                                                    shell_count,
                                                    0,
                                                    1,
                                                    GENERATIVEQC_BASIS_CARTESIAN};
    generativeqc_system* raw{};
    require(
        generativeqc_system_create(context.get(), &descriptor, &raw) == GENERATIVEQC_STATUS_SUCCESS,
        "CBS system creation failed");
    return std::unique_ptr<generativeqc_system, decltype(&generativeqc_system_destroy)>(
        raw, generativeqc_system_destroy);
  };
  const auto low = make_system(2);
  const auto high = make_system(4);

  generativeqc_method_descriptor correction{};
  correction.struct_size = sizeof(correction);
  correction.abi_version = GENERATIVEQC_ABI_VERSION;
  correction.method = GENERATIVEQC_METHOD_RCCSD_T;
  correction.max_iterations = 100;
  correction.diis_history = 6;
  correction.energy_tolerance = 1e-12;
  correction.density_tolerance = 1e-11;
  correction.precision_mode = GENERATIVEQC_PRECISION_FP64;
  auto mp2 = correction;
  mp2.method = GENERATIVEQC_METHOD_MP2;

  constexpr auto low_identity = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
  constexpr auto high_identity = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
  const generativeqc_cbs_extrapolation_descriptor_v1 extrapolation{
      sizeof(generativeqc_cbs_extrapolation_descriptor_v1),
      GENERATIVEQC_ABI_VERSION,
      2,
      3,
      0,
      0,
      3.0,
      1.63};
  generativeqc_cbs_extrapolation_plan_v1 plan{};
  plan.struct_size = sizeof(plan);
  plan.abi_version = GENERATIVEQC_ABI_VERSION;
  require(
      generativeqc_cbs_extrapolation_query_v1(&extrapolation, &plan) == GENERATIVEQC_STATUS_SUCCESS,
      "CBS extrapolation planning failed");
  const generativeqc_cbs_schedule_descriptor_v1 schedule{
      sizeof(generativeqc_cbs_schedule_descriptor_v1),
      GENERATIVEQC_ABI_VERSION,
      {low_identity, high_identity, low_identity},
      1,
      0,
      0};
  std::array<generativeqc_cbs_group_input_v1, 2> groups{
      {{low.get(), &correction}, {high.get(), &mp2}}};

  constexpr std::size_t coordinates = 6;
  constexpr std::size_t force_values = 10 * coordinates;
  constexpr auto staging_bytes = 14 * coordinates * sizeof(double);
  std::array<double, force_values + 1> forces;
  forces.fill(42.0);
  generativeqc_cbs_execution_descriptor_v1 request{
      sizeof(generativeqc_cbs_execution_descriptor_v1),
      GENERATIVEQC_ABI_VERSION,
      &schedule,
      &plan,
      groups.data(),
      groups.size(),
      GENERATIVEQC_PROPERTY_ENERGY | GENERATIVEQC_PROPERTY_FORCES,
      staging_bytes,
      nullptr};
  generativeqc_cbs_execution_result_v1 result{};
  result.struct_size = sizeof(result);
  result.abi_version = GENERATIVEQC_ABI_VERSION;
  result.force_blocks = forces.data();
  result.force_capacity = force_values;
  result.energy[0] = 123.0;

  const auto require_unchanged = [&](generativeqc_status expected) {
    std::array<unsigned char, sizeof(result)> snapshot{};
    std::memcpy(snapshot.data(), &result, sizeof(result));
    const auto force_snapshot = forces;
    const auto status = generativeqc_cbs_execute_v1(context.get(), &request, &result);
    require(status == expected, "CBS transaction returned an unexpected failure status");
    require(std::memcmp(snapshot.data(), &result, sizeof(result)) == 0 && forces == force_snapshot,
            "failed CBS transaction published partial scientific output");
  };

  --request.maximum_staging_bytes;
  require_unchanged(GENERATIVEQC_STATUS_OUT_OF_MEMORY);
  ++request.maximum_staging_bytes;

  mp2.correlation_memory_budget_bytes = 1;
  require_unchanged(GENERATIVEQC_STATUS_OUT_OF_MEMORY);
  mp2.correlation_memory_budget_bytes = 0;

  require(
      generativeqc_cbs_execute_v1(context.get(), &request, &result) == GENERATIVEQC_STATUS_SUCCESS,
      "native CBS energy/force transaction failed");
  require(result.group_count == 2 && result.staging_bytes == staging_bytes && forces.back() == 42.0,
          "CBS result omitted groups, staging, or the output tail");
  require(result.groups[0].primary_correlation.struct_size != 0 &&
              result.groups[0].mp2_companion.struct_size != 0 &&
              result.groups[1].primary_correlation.struct_size != 0 &&
              result.groups[1].mp2_companion.struct_size == 0,
          "CBS did not preserve separate primary and companion diagnostics");
  require(result.components[2].energy == result.components[5].energy,
          "shared MP2 CBS roles differ");
  for (std::size_t coordinate = 0; coordinate < coordinates; ++coordinate) {
    require(std::isfinite(forces[coordinate]), "composite CBS force is nonfinite");
    require(forces[6 * coordinates + coordinate] == forces[9 * coordinates + coordinate],
            "shared MP2 CBS force roles differ");
  }
  require(generativeqc_cbs_execution_result_release_v1(&result) == GENERATIVEQC_STATUS_SUCCESS,
          "CBS diagnostic rows were not releasable");

  request.properties = GENERATIVEQC_PROPERTY_ENERGY;
  request.maximum_staging_bytes = 0;
  result.force_blocks = nullptr;
  result.force_capacity = 0;
  require(
      generativeqc_cbs_execute_v1(context.get(), &request, &result) == GENERATIVEQC_STATUS_SUCCESS,
      "native CBS energy-only transaction failed");
  require(result.staging_bytes == 0 && std::isfinite(result.energy[0]),
          "energy-only CBS execution allocated force staging or returned invalid energy");
  require(generativeqc_cbs_execution_result_release_v1(&result) == GENERATIVEQC_STATUS_SUCCESS,
          "energy-only CBS diagnostic rows were not releasable");
}

}  // namespace

int main() {
  try {
    test_native_cbs_transaction();
    std::cout << "native CBS transaction tests passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
