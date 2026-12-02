#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "dft/dispersion/d3_model.hpp"
#include "dft/dispersion/d3_zero.hpp"
#include "generativeqc/generativeqc.h"

namespace {

constexpr std::array<std::int32_t, 4> kZeroNumbers{6, 8, 1, 17};
constexpr std::array<double, 12> kZeroCoordinates{0.1,  0.3, -0.2, 2.4, -0.6, 0.8,
                                                  -1.7, 0.8, 0.0,  3.7, 2.1,  1.3};
constexpr double kZeroOracleEnergy = -4.742941049083972e-04;
constexpr std::array<double, 12> kZeroOracleGradient{
    7.264892589154373e-05,   3.3364010522326386e-05,  3.071926911995039e-05,
    -1.1415410870098772e-04, 4.7324964067888234e-05,  -2.2581043945442164e-05,
    3.1066772795464696e-05,  -5.9017428411558095e-05, 2.0461347070702326e-06,
    1.0438410013979293e-05,  -2.167154617865652e-05,  -1.0184359881578459e-05};

constexpr std::array<std::int32_t, 4> kAtmNumbers{6, 8, 7, 1};
constexpr std::array<double, 12> kAtmCoordinates{0.0, 0.0, 0.0, 2.5,  0.1, 0.0,
                                                 0.6, 2.7, 0.2, -1.2, 0.8, 2.4};
constexpr double kAtmOracleEnergy = 3.3280853885481534e-08;
constexpr std::array<double, 12> kAtmOracleGradient{
    3.72472344498586336e-09,  -1.85479558309227088e-08, -3.61045307549533526e-08,
    2.60708265967875448e-08,  -2.63615669102038128e-08, 2.56660793687209677e-09,
    -3.96599503356355378e-09, 5.05725536818215585e-08,  -1.60861908260602298e-08,
    -2.58295550081963018e-08, -5.66303094069503694e-09, 4.96241136441330152e-08};

struct Context {
  generativeqc_context* value{};
  Context() {
    generativeqc_context_descriptor descriptor{sizeof(generativeqc_context_descriptor),
                                               GENERATIVEQC_ABI_VERSION, 0,
                                               GENERATIVEQC_BACKEND_CPU_REFERENCE};
    if (generativeqc_context_create(&descriptor, &value) != GENERATIVEQC_STATUS_SUCCESS)
      throw std::runtime_error("D3 public-test context creation failed");
  }
  ~Context() { generativeqc_context_destroy(value); }
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
};

struct PublicResult {
  double energy{};
  std::array<double, 12> gradient{};
  std::string variant;
};

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void require_close(double actual, double expected, double tolerance, const char* message) {
  if (std::abs(actual - expected) > tolerance) {
    std::cerr << message << ": expected " << expected << ", got " << actual << '\n';
    throw std::runtime_error(message);
  }
}

template <std::size_t N>
PublicResult execute_public(Context& context, const std::array<std::int32_t, N>& numbers,
                            const std::array<double, 3 * N>& prepared,
                            const generativeqc_d3_bj_descriptor& model,
                            const std::array<double, 3 * N>* changed = nullptr,
                            bool want_gradient = true) {
  generativeqc_d3_system_descriptor system{
      sizeof(generativeqc_d3_system_descriptor), GENERATIVEQC_ABI_VERSION, numbers.data(),
      prepared.data(), static_cast<std::uint32_t>(numbers.size())};
  generativeqc_d3_batch* batch{};
  const auto prepare_status =
      generativeqc_d3_batch_prepare(context.value, &system, 1, &model, &batch);
  if (prepare_status != GENERATIVEQC_STATUS_SUCCESS) {
    const auto* detail = generativeqc_context_get_last_detail(context.value);
    throw std::runtime_error(detail ? detail : "D3 public prepare failed");
  }
  const char* raw_variant = generativeqc_d3_batch_variant_identity(batch);
  require(raw_variant != nullptr, "D3 public variant identity is missing");

  std::array<double, 3 * N> gradient{};
  generativeqc_d3_batch_item_result_descriptor result{
      sizeof(generativeqc_d3_batch_item_result_descriptor),
      GENERATIVEQC_ABI_VERSION,
      GENERATIVEQC_STATUS_INTERNAL_ERROR,
      0.0,
      want_gradient ? gradient.data() : nullptr,
      want_gradient ? static_cast<std::uint32_t>(gradient.size()) : 0u,
      GENERATIVEQC_BACKEND_CPU_REFERENCE};
  generativeqc_d3_batch_input_descriptor input{
      sizeof(generativeqc_d3_batch_input_descriptor), GENERATIVEQC_ABI_VERSION,
      changed ? changed->data() : nullptr,
      changed ? static_cast<std::uint32_t>(changed->size()) : 0u};
  const auto status = generativeqc_d3_batch_execute(batch, changed ? &input : nullptr,
                                                    changed ? 1u : 0u, &result, 1u);
  std::string variant(raw_variant);
  generativeqc_d3_batch_destroy(batch);
  require(status == GENERATIVEQC_STATUS_SUCCESS && result.status == GENERATIVEQC_STATUS_SUCCESS,
          "D3 public execution failed");
  require(result.executed_backend == GENERATIVEQC_BACKEND_CPU_REFERENCE,
          "D3 public execution reported the wrong backend");

  PublicResult output{};
  output.energy = result.energy;
  output.gradient = gradient;
  output.variant = std::move(variant);
  return output;
}

generativeqc_d3_bj_descriptor zero_model(std::uint64_t maximum_bytes = 64u << 20) {
  return {sizeof(generativeqc_d3_bj_descriptor),
          GENERATIVEQC_ABI_VERSION,
          GENERATIVEQC_D3_DAMPING_ZERO,
          1.0,
          0.722,
          0.0,
          0.0,
          0.0,
          0.0,
          0.0,
          0.0,
          maximum_bytes,
          1.217,
          1.0,
          14.0,
          0.0,
          0.0};
}

generativeqc_d3_bj_descriptor bj_model(double s9) {
  return {sizeof(generativeqc_d3_bj_descriptor),
          GENERATIVEQC_ABI_VERSION,
          GENERATIVEQC_D3_DAMPING_BJ,
          1.0,
          0.7875,
          0.4289,
          4.4407,
          s9,
          0.0,
          0.0,
          0.0,
          64u << 20,
          0.0,
          0.0,
          0.0,
          0.0,
          0.0};
}

void test_identities() {
  require(std::strcmp(generativeqc_d3_provider_identity(), "generativeqc-native-d3-v2") == 0,
          "unexpected D3 provider identity");
  require(
      std::strcmp(generativeqc_d3_scheduler_identity(), "ragged-system-cooperative-pair-v1") == 0,
      "unexpected D3 scheduler identity");
  require(std::strlen(generativeqc_d3_table_sha256()) == 64, "missing D3 table identity");
  require(std::strlen(generativeqc_d3_radii_sha256()) == 64, "missing D3 radii identity");
}

void test_zero_public_oracle_and_replay(Context& context) {
  const auto model = zero_model();
  const auto result = execute_public(context, kZeroNumbers, kZeroCoordinates, model);
  require(result.variant == "d3.zero-two-body", "zero-damping variant identity mismatch");
  require_close(result.energy, kZeroOracleEnergy, 3.0e-15, "public zero oracle energy mismatch");
  for (std::size_t q = 0; q < result.gradient.size(); ++q)
    require_close(result.gradient[q], kZeroOracleGradient[q], 3.0e-13,
                  "public zero oracle gradient mismatch");

  auto changed = kZeroCoordinates;
  changed[0] += 0.031;
  changed[7] -= 0.019;
  const auto replay = execute_public(context, kZeroNumbers, kZeroCoordinates, model, &changed);

  using namespace generativeqc::dft::dispersion;
  std::vector<double> workspace(d3_workspace_elements(kZeroNumbers.size()));
  double reference_energy{};
  std::array<double, 12> reference_gradient{};
  const auto zero = D3ZeroParameters{1.0, 0.722, 1.217, 1.0, 14.0, 0.0, 0.0, 0.0};
  require(evaluate_d3_zero(kZeroNumbers.size(), kZeroNumbers.data(), changed.data(), zero,
                           d3_host_tables(), workspace.data(), workspace.size(), &reference_energy,
                           reference_gradient.data()) == D3Status::success,
          "zero changed-geometry reference failed");
  require_close(replay.energy, reference_energy, 3.0e-15, "zero changed-geometry energy mismatch");
  for (std::size_t q = 0; q < replay.gradient.size(); ++q)
    require_close(replay.gradient[q], reference_gradient[q], 3.0e-13,
                  "zero changed-geometry gradient mismatch");

  const auto energy_only =
      execute_public(context, kZeroNumbers, kZeroCoordinates, model, nullptr, false);
  require_close(energy_only.energy, kZeroOracleEnergy, 3.0e-15,
                "zero energy-only publication mismatch");
}

void test_atm_exactly_once(Context& context) {
  const auto two_body = execute_public(context, kAtmNumbers, kAtmCoordinates, bj_model(0.0));
  const auto with_atm = execute_public(context, kAtmNumbers, kAtmCoordinates, bj_model(1.0));
  require(two_body.variant == "d3.bj-two-body", "BJ variant identity mismatch");
  require(with_atm.variant == "d3.bj-atm", "BJ+ATM variant identity mismatch");
  require_close(with_atm.energy - two_body.energy, kAtmOracleEnergy, 2.0e-18,
                "ATM public composition is missing or duplicated");
  for (std::size_t q = 0; q < kAtmOracleGradient.size(); ++q)
    require_close(with_atm.gradient[q] - two_body.gradient[q], kAtmOracleGradient[q], 3.0e-17,
                  "ATM public gradient composition is missing or duplicated");
}

void test_fail_closed_and_resources(Context& context) {
  generativeqc_d3_system_descriptor system{
      sizeof(generativeqc_d3_system_descriptor), GENERATIVEQC_ABI_VERSION, kZeroNumbers.data(),
      kZeroCoordinates.data(), static_cast<std::uint32_t>(kZeroNumbers.size())};
  generativeqc_d3_batch* batch{};

  auto unsupported = zero_model();
  unsupported.s9 = 1.0;
  require(generativeqc_d3_batch_prepare(context.value, &system, 1, &unsupported, &batch) ==
                  GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
              batch == nullptr,
          "zero+ATM must fail closed");

  unsupported = zero_model();
  unsupported.damping = 99;
  require(generativeqc_d3_batch_prepare(context.value, &system, 1, &unsupported, &batch) ==
                  GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
              batch == nullptr,
          "unknown D3 damping must fail closed");

  auto tiny = zero_model(1);
  require(generativeqc_d3_batch_prepare(context.value, &system, 1, &tiny, &batch) ==
                  GENERATIVEQC_STATUS_OUT_OF_MEMORY &&
              batch == nullptr,
          "D3 maximum_bytes must fail closed");

  auto truncated = bj_model(0.0);
  truncated.struct_size = static_cast<std::uint32_t>(offsetof(generativeqc_d3_bj_descriptor, rs6));
  require(generativeqc_d3_batch_prepare(context.value, &system, 1, &truncated, &batch) ==
                  GENERATIVEQC_STATUS_ABI_MISMATCH &&
              batch == nullptr,
          "truncated D3 model descriptor was accepted");
}

extern "C" {
std::uint64_t generativeqc_d3_bj_hvp_workspace_bytes_v1(std::uint32_t atom_count);
generativeqc_status generativeqc_d3_bj_hvp_v1(
    const std::int32_t* atomic_numbers, std::uint32_t atom_count, const double* coordinates,
    std::uint32_t coordinate_count, const double* direction, std::uint32_t direction_count,
    double s6, double s8, double a1, double a2, std::uint64_t max_workspace_bytes, double* output,
    std::uint32_t output_count, std::uint64_t* workspace_bytes_out);
}

void test_d3_bj_hvp_c_api() {
  using namespace generativeqc::dft::dispersion;
  constexpr std::size_t kCoords = kAtmCoordinates.size();
  const std::uint32_t atoms = static_cast<std::uint32_t>(kAtmNumbers.size());
  const std::uint64_t required = generativeqc_d3_bj_hvp_workspace_bytes_v1(atoms);
  require(required > 0 && generativeqc_d3_bj_hvp_workspace_bytes_v1(0) == 0,
          "D3 BJ HVP workspace byte query failed");

  std::array<double, kCoords> direction{};
  for (std::size_t i = 0; i < kCoords; ++i) direction[i] = 0.05 * std::sin(0.7 * i + 0.3);
  std::array<double, kCoords> action{};
  std::uint64_t reported = 0;
  require(
      generativeqc_d3_bj_hvp_v1(kAtmNumbers.data(), atoms, kAtmCoordinates.data(), kCoords,
                                direction.data(), kCoords, 1.0, 0.7875, 0.4289, 4.4407, required,
                                action.data(), kCoords, &reported) == GENERATIVEQC_STATUS_SUCCESS &&
          reported == required,
      "D3 BJ HVP C API failed at exact workspace budget");

  // Cross-check against Richardson-extrapolated central differences of evaluate_d3_model.
  D3ModelParameters model{};
  model.damping = D3Damping::bj;
  model.bj = {1.0, 0.7875, 0.4289, 4.4407, 0.0, 0.0, 0.0, 0.0};
  model.atm_enabled = false;
  const auto gradient = [&](double step) {
    auto xyz = kAtmCoordinates;
    for (std::size_t i = 0; i < kCoords; ++i) xyz[i] += step * direction[i];
    std::vector<double> ws(d3_workspace_elements(atoms));
    double energy = 0.0;
    std::array<double, kCoords> grad{};
    require(evaluate_d3_model(atoms, kAtmNumbers.data(), xyz.data(), model, d3_host_tables(),
                              ws.data(), ws.size(), &energy, grad.data()) == D3Status::success,
            "D3 primal gradient reference failed");
    return grad;
  };
  const auto stencil = [&](double h) {
    const auto plus = gradient(h), minus = gradient(-h);
    std::array<double, kCoords> fd{};
    for (std::size_t i = 0; i < kCoords; ++i) fd[i] = (plus[i] - minus[i]) / (2.0 * h);
    return fd;
  };
  const auto coarse = stencil(1e-4), fine = stencil(5e-5);
  for (std::size_t i = 0; i < kCoords; ++i)
    require_close(action[i], (4.0 * fine[i] - coarse[i]) / 3.0, 1e-10,
                  "D3 BJ HVP C API mismatched Richardson finite difference");

  // One byte short must refuse without mutating output.
  std::array<double, kCoords> sentinel;
  sentinel.fill(-77.0);
  require(generativeqc_d3_bj_hvp_v1(kAtmNumbers.data(), atoms, kAtmCoordinates.data(), kCoords,
                                    direction.data(), kCoords, 1.0, 0.7875, 0.4289, 4.4407,
                                    required - 1, sentinel.data(), kCoords,
                                    &reported) == GENERATIVEQC_STATUS_OUT_OF_MEMORY &&
              std::all_of(sentinel.begin(), sentinel.end(), [](double v) { return v == -77.0; }),
          "D3 BJ HVP C API mutated output on workspace refusal");

  // Isolated atom produces exact zero curvature.
  const std::array<std::int32_t, 1> one_z{28};
  const std::array<double, 3> one_xyz{0.0, 0.0, 0.0};
  const std::array<double, 3> one_dir{1.0, 2.0, 3.0};
  std::array<double, 3> one_out{5.0, 5.0, 5.0};
  require(generativeqc_d3_bj_hvp_v1(one_z.data(), 1, one_xyz.data(), 3, one_dir.data(), 3, 1.0,
                                    0.7875, 0.4289, 4.4407, 0, one_out.data(), 3,
                                    nullptr) == GENERATIVEQC_STATUS_SUCCESS &&
              one_out[0] == 0.0 && one_out[1] == 0.0 && one_out[2] == 0.0,
          "D3 BJ HVP isolated atom did not return zero");
}

}  // namespace

int main() {
  try {
    test_identities();
    Context context;
    test_zero_public_oracle_and_replay(context);
    test_atm_exactly_once(context);
    test_fail_closed_and_resources(context);
    test_d3_bj_hvp_c_api();
    std::cout << "D3 public zero/ATM capability, replay, provenance, exactly-once and "
                 "fail-closed tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
