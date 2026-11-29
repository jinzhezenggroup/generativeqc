#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "generativeqc/generativeqc.h"

namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void test_cbs_schedule() {
  const std::array<const char*, 3> identities{
      "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
      "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"};
  const generativeqc_cbs_extrapolation_plan_v1 plan{
      sizeof(plan), GENERATIVEQC_ABI_VERSION, {0, 1}, {1, 0}, {-1, 1, 1, 0, 1, -1}};
  generativeqc_cbs_schedule_descriptor_v1 descriptor{sizeof(descriptor),
                                                     GENERATIVEQC_ABI_VERSION,
                                                     {identities[0], identities[1], identities[0]},
                                                     1,
                                                     0,
                                                     0};
  generativeqc_cbs_schedule_v1 output{sizeof(output), GENERATIVEQC_ABI_VERSION};

  for (std::uint32_t correction = 0; correction < identities.size(); ++correction) {
    descriptor.basis_identity[2] = identities[correction];
    for (const std::uint32_t spin : {1U, 2U}) {
      descriptor.spin_channels = spin;
      for (std::uint32_t fitting = 0; fitting < 3; ++fitting) {
        descriptor.fitted = fitting > 0;
        descriptor.fitted_reference = fitting == 2;
        require(generativeqc_cbs_schedule_query_v1(&descriptor, &plan, &output) ==
                    GENERATIVEQC_STATUS_SUCCESS,
                "CBS schedule rejected a supported grouping");
        require(output.correction_slot == correction &&
                    output.group_count == (correction < 2 ? 2U : 3U),
                "CBS correction basis was not canonicalized");

        const auto hf = spin == 1 ? GENERATIVEQC_METHOD_RHF : GENERATIVEQC_METHOD_UHF;
        const auto mp2 = spin == 1 ? GENERATIVEQC_METHOD_MP2 : GENERATIVEQC_METHOD_UMP2;
        const auto ccsdt = spin == 2     ? GENERATIVEQC_METHOD_UCCSD_T
                           : fitting > 0 ? GENERATIVEQC_METHOD_DF_RCCSD_T
                                         : GENERATIVEQC_METHOD_RCCSD_T;
        const std::array role_slots{0U, 1U, 0U, 1U, correction, correction};
        const std::array role_methods{hf, hf, mp2, mp2, ccsdt, mp2};
        std::uint32_t occupied_roles = 0;
        for (std::uint32_t slot = 0; slot < output.group_count; ++slot) {
          const auto& group = output.groups[slot];
          generativeqc_density_fitting_mode expected_fitting{};
          if (fitting == 0) {
            expected_fitting = GENERATIVEQC_DENSITY_FITTING_NONE;
          } else if (fitting == 2) {
            expected_fitting = GENERATIVEQC_DENSITY_FITTING_FULL_CUDA;
          } else if (slot == correction && spin == 1) {
            expected_fitting = GENERATIVEQC_DENSITY_FITTING_CUDA;
          } else {
            expected_fitting = GENERATIVEQC_DENSITY_FITTING_CORRELATION_CUDA;
          }
          require(group.basis_slot == slot && group.density_fitting == expected_fitting,
                  "CBS group changed its native fitting owner");
          const auto primary = slot == correction ? ccsdt : mp2;
          require(group.components[0].method == primary,
                  "CBS group did not place the primary method first");
          for (std::uint32_t index = 0; index < group.component_count; ++index) {
            const auto& component = group.components[index];
            require(component.role_mask && !(occupied_roles & component.role_mask),
                    "CBS assigned one observable role to multiple components");
            occupied_roles |= component.role_mask;
            double coefficient = 0;
            std::uint32_t expected_mask = 0;
            for (std::size_t role = 0; role < role_methods.size(); ++role) {
              if (role_slots[role] != slot || role_methods[role] != component.method) continue;
              expected_mask |= 1U << role;
              coefficient += plan.coefficients[role];
            }
            require(component.role_mask == expected_mask && component.coefficient == coefficient,
                    "CBS component roles or combined coefficient changed");
          }
        }
        require(occupied_roles == 63, "CBS schedule omitted an observable role");
        if (correction == 0) {
          const auto& group = output.groups[0];
          const auto component =
              std::find_if(group.components, group.components + group.component_count,
                           [mp2](const auto& candidate) { return candidate.method == mp2; });
          require(component != group.components + group.component_count &&
                      component->role_mask == ((1U << 2) | (1U << 5)) &&
                      component->coefficient == 0,
                  "CBS dropped a zero-weight shared MP2 role");
        }
      }
    }
  }

  std::array<unsigned char, sizeof(output)> before{};
  std::memcpy(before.data(), &output, sizeof(output));
  descriptor.basis_identity[1] = identities[0];
  require(generativeqc_cbs_schedule_query_v1(&descriptor, &plan, &output) ==
                  GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              std::memcmp(before.data(), &output, sizeof(output)) == 0,
          "invalid CBS schedule published a partial result");
  descriptor.basis_identity[1] = identities[1];
  auto inconsistent_plan = plan;
  inconsistent_plan.coefficients[0] = 0;
  require(generativeqc_cbs_schedule_query_v1(&descriptor, &inconsistent_plan, &output) ==
                  GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              std::memcmp(before.data(), &output, sizeof(output)) == 0,
          "inconsistent CBS coefficients published a partial result");
  auto nonfinite_plan = plan;
  nonfinite_plan.coefficients[0] = std::numeric_limits<double>::infinity();
  require(generativeqc_cbs_schedule_query_v1(&descriptor, &nonfinite_plan, &output) ==
                  GENERATIVEQC_STATUS_NUMERICAL_FAILURE &&
              std::memcmp(before.data(), &output, sizeof(output)) == 0,
          "nonfinite CBS coefficients published a partial result");
}

generativeqc_correlation_limits_v1 query(double energy, double force, double rms) {
  generativeqc_correlation_budget_v1 input{sizeof(input), GENERATIVEQC_ABI_VERSION, energy, force,
                                           rms};
  generativeqc_correlation_limits_v1 output{sizeof(output), GENERATIVEQC_ABI_VERSION};
  require(
      generativeqc_correlation_convergence_query_v1(&input, &output) == GENERATIVEQC_STATUS_SUCCESS,
      "valid policy query failed");
  require(output.struct_size == sizeof(output) && output.abi_version == GENERATIVEQC_ABI_VERSION,
          "invalid output header");
  return output;
}

void run() {
  test_cbs_schedule();
  const auto strict = query(0, 0, 0);
  require(strict.scale == 0 && strict.energy_tolerance == 1e-11 &&
              strict.density_tolerance == 1e-11 && strict.ccsd_energy_tolerance == 1e-8 &&
              strict.ccsd_residual_tolerance == 1e-9 && strict.lambda_residual_tolerance == 1e-9 &&
              strict.response_absolute_tolerance == 1e-12 &&
              strict.orbital_residual_tolerance == 1e-10 && strict.stationarity_tolerance == 1e-8,
          "strict solver contract changed");
  const auto relaxed = query(1e-5, 1e-4, 3e-5);
  require(relaxed.scale == 1 && relaxed.energy_tolerance == 1e-8 &&
              relaxed.density_tolerance == 1e-9 && relaxed.ccsd_energy_tolerance == 1e-8 &&
              relaxed.ccsd_residual_tolerance == 1e-6 &&
              relaxed.lambda_residual_tolerance == 1e-7 &&
              relaxed.response_absolute_tolerance == 1e-8 &&
              relaxed.orbital_residual_tolerance == 1e-7 && relaxed.stationarity_tolerance == 1e-6,
          "relaxed solver contract changed");
  require(query(1e-5, 1e-4, 0).scale == 1, "omitted RMS became a zero-error request");
  require(query(1e-5, 1e-4, 1.5e-5).scale == 0.5, "RMS did not constrain the policy");
  require(query(1e-5, 5e-5, 3e-5).scale == 0.5, "force did not constrain the policy");
  require(query(5e-6, 1e-4, 3e-5).scale == 0.5, "energy did not constrain the policy");
  require(query(1e-8, 1e-4, 0).scale == 1e-3, "exact bracket was rejected");
  require(query(std::nextafter(1e-8, 0.0), 1e-4, 0).scale == 0,
          "below-bracket allowance relaxed the solver");
  require(
      query(std::numeric_limits<double>::max(), std::numeric_limits<double>::max(), 0).scale == 1,
      "large finite allowances exceeded the cap");

  for (int test = 0; test < 15; ++test) {
    generativeqc_correlation_budget_v1 input{sizeof(input), GENERATIVEQC_ABI_VERSION, 1e-5, 1e-4,
                                             3e-5};
    auto output = relaxed;
    if (test < 9) {
      const double invalid[] = {-1, std::numeric_limits<double>::infinity(),
                                std::numeric_limits<double>::quiet_NaN()};
      if (test / 3 == 0) input.energy_abs = invalid[test % 3];
      if (test / 3 == 1) input.force_max_abs = invalid[test % 3];
      if (test / 3 == 2) input.force_rms = invalid[test % 3];
    }
    if (test == 9) input.energy_abs = 0;
    if (test == 10) input.force_max_abs = 0;
    if (test == 11) input.struct_size -= 1;
    if (test == 12) input.abi_version += 1;
    if (test == 13) output.struct_size -= 1;
    if (test == 14) output.abi_version += 1;
    const auto original = output;
    require(
        generativeqc_correlation_convergence_query_v1(&input, &output) ==
            (test >= 11 ? GENERATIVEQC_STATUS_ABI_MISMATCH : GENERATIVEQC_STATUS_INVALID_ARGUMENT),
        "malformed query was accepted");
    require(!std::memcmp(&output, &original, sizeof(output)), "error changed output");
  }
  // A union provides enough aligned storage for either public layout. The shared
  // header advertises the larger capacity; input is consumed before publication.
  union Storage {
    generativeqc_correlation_budget_v1 input;
    generativeqc_correlation_limits_v1 output;
  } storage{};
  storage.input = {sizeof(storage), GENERATIVEQC_ABI_VERSION, 1e-5, 1e-4, 3e-5};
  require(generativeqc_correlation_convergence_query_v1(&storage.input, &storage.output) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "overlapping query failed");
  require(storage.output.scale == 1 && storage.output.ccsd_residual_tolerance == 1e-6,
          "overlap changed policy");
  require(generativeqc_correlation_convergence_query_v1(nullptr, &storage.output) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "null input was admitted");
  require(generativeqc_correlation_convergence_query_v1(&storage.input, nullptr) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "null output was admitted");
}
}  // namespace

int main() {
  try {
    run();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
