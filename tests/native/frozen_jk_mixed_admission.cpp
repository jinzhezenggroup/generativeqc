#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <iterator>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#define __host__
#define __device__
#define __forceinline__ inline
using std::isfinite;

#include "dft/contracted_coulomb.hpp"
#include "dft/cuda_ks_wb97mv_hessian.hpp"
#include "dft/factorized_hessian_integral.hpp"
#include "dft/factorized_hessian_radial_pair.hpp"
#include "dft/frozen_jk_owner_segments.hpp"
#include "dft/hessian_aot.hpp"
#include "integrals/coulomb_derivative_envelope.hpp"
#include "integrals/eri_geometry.hpp"
#include "response/wb97mv_nuclear_jk.cuh"

// The extracted planner uses the types above.
#include "exact_jk_host_planner.hpp"

#undef __forceinline__
#undef __device__
#undef __host__

namespace {
using namespace generativeqc::dft;
namespace aot = hessian_aot;
using Admission = FrozenMixedAdmission;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

// HORM 6482 has six heavy atoms followed by six hydrogens. 24151 has
// five heavy atoms followed by ten hydrogens. C, N, and O share this
// 6-31G* spherical shell shape, with no need for geometry or coefficients.
std::vector<Shell> horm_shells(std::size_t heavy, CudaWb97mvJkShape& shape) {
  std::vector<Shell> shells;
  for (std::size_t atom = 0; atom < shape.atoms; ++atom) {
    const auto add_shell = [&](unsigned angular, std::size_t primitives) {
      const auto aos = 2U * angular + 1;
      shells.push_back({atom, angular, shape.primitives, primitives, shape.nao, aos});
      shape.primitives += primitives;
      shape.nao += aos;
    };
    const bool hydrogen = atom >= heavy;
    add_shell(0, hydrogen ? 3 : 6);
    add_shell(0, hydrogen ? 1 : 3);
    if (hydrogen) continue;
    add_shell(0, 1);
    add_shell(1, 3);
    add_shell(1, 1);
    add_shell(2, 1);
  }
  return shells;
}

int never_integral(const double*, std::size_t, const long long*, const double*, double*, int*,
                   cudaStream_t) {
  throw std::logic_error("host planner launched an integral");
}
int never_batch(double, const aot::FactorizedIntegralBatch*, std::size_t, const double*, long long,
                int*, cudaStream_t) {
  throw std::logic_error("host planner launched a batch");
}
int never_mixed(const aot::FactorizedMixedSource*, std::size_t, std::size_t, const double*, double*,
                unsigned, int*, cudaStream_t) {
  throw std::logic_error("host planner launched a mixed batch");
}

void check_horm(std::size_t atoms, std::size_t heavy, std::size_t expected_aos,
                std::size_t expected_mixed, std::size_t expected_cap, std::size_t expected_visits) {
  CudaWb97mvJkShape shape{.atoms = atoms, .spins = 1};
  const auto shells = horm_shells(heavy, shape);
  require(shape.nao == expected_aos, "spherical AO count");
  for (const bool legacy : {true, false}) {
    CudaKsWb97mvHessianOptions hessian;
    auto& options = hessian.exact;
    options.part = CudaWb97mvJkPart::full_hybrid;
    options.full_exchange_fraction = .2;
    options.max_workspace_bytes = 16ULL << 30;
    options.prefer_fresh_direction_batches = true;
    if (legacy) options.max_frozen_multi_right_bytes = 256ULL << 20;
    Schedule result;
    const auto status = admit_cuda_hessian_exact_jk(
        options, false, true,
        [&](const auto& selected, CudaWb97mvJkAdmissionFailure*) -> generativeqc_status {
          result = {};
          return schedule(shape, shells, selected, result) == cudaSuccess
                     ? GENERATIVEQC_STATUS_SUCCESS
                     : GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        },
        [](const auto&) -> generativeqc_status {
          throw std::logic_error("unscreened shape requested a certificate");
        });
    require(status == GENERATIVEQC_STATUS_SUCCESS, result.refusal);
    require(result.windows.size() == expected_mixed + expected_cap + 1, "window census");
    std::size_t inactive{}, rejected{}, admitted{}, visits{};
    for (const auto& window : result.windows) {
      require(
          static_cast<bool>(window.mixed.launch) == (window.mixed.admission == Admission::admitted),
          "mixed admission disagrees with executable route");
      switch (window.mixed.admission) {
        case Admission::inactive:
          ++inactive;
          break;
        case Admission::footprint_limit:
          ++rejected;
          break;
        case Admission::admitted:
          ++admitted;
          visits += window.mixed.primitive_components;
          break;
        default:
          throw std::runtime_error("unexpected frozen window admission reason");
      }
    }
    require(inactive == 1 && rejected == (legacy ? expected_cap : 0) &&
                admitted == expected_mixed + (legacy ? 0 : expected_cap),
            "frozen windows by admission reason");
    if (!legacy) require(visits == expected_visits, "full mixed primitive census");
    std::cout << shape.nao << " AOs, " << (legacy ? "legacy" : "wide") << " cap: " << admitted
              << " admitted, " << rejected << " footprint-limited, " << inactive
              << " inactive, mixed primitive visits=" << visits << '\n';
  }
}

void check_compact_one_short_lease() {
  // Match the CUDA d/d witness. Inactive one-site sources have no mixed work.
  const CudaWb97mvJkShape shape{2, 5, 10, 1};
  const std::array<Shell, 2> shells{{{0, 2, 0, 3, 0, 5}, {1, 2, 3, 2, 5, 5}}};
  CudaWb97mvJkOptions options;
  options.part = CudaWb97mvJkPart::full_hybrid;
  options.full_exchange_fraction = .25;
  options.prefer_fresh_direction_batches = true;
  options.max_resident_integral_bytes = 1;
  options.max_retained_window_source_bytes = 0;
  options.max_frozen_owner_bytes = 0;
  options.max_batch_projection_bytes = 512ULL << 10;
  options.source_tile = 8;
  const auto quote = [&](Admission reason) {
    Schedule result;
    const auto status = schedule(shape, shells, options, result);
    require(status == cudaSuccess, result.refusal);
    require(result.windows.size() == 2 && result.windows[0].mixed.admission == reason &&
                result.windows[1].mixed.admission == Admission::inactive,
            "compact window admission reason");
    require(result.plan.bytes <= options.max_workspace_bytes, "compact arena exceeded lease");
    return result.plan.bytes;
  };
  options.max_frozen_multi_right_bytes = 1ULL << 20;
  const auto directional = quote(Admission::footprint_limit);
  options.max_frozen_multi_right_bytes = options.max_batch_workspace_bytes;
  options.max_workspace_bytes = quote(Admission::admitted);
  require(quote(Admission::admitted) == options.max_workspace_bytes, "exact mixed lease");
  --options.max_workspace_bytes;
  require(quote(Admission::arena_lease) == directional, "one-short lease changed fallback layout");
}
}  // namespace

namespace generativeqc::dft::hessian_aot {
std::span<const Program> programs() noexcept {
  static const auto angular = [] {
    std::array<std::array<unsigned, 4>, 81> values{};
    for (unsigned index = 0; index < values.size(); ++index)
      for (unsigned slot = 0, code = index; slot < 4; ++slot, code /= 3)
        values[index][slot] = code % 3;
    return values;
  }();
  static const auto components = [] {
    std::array<std::uint32_t, 1296> values{};
    std::iota(values.begin(), values.end(), 0);
    return values;
  }();
  static const auto inventory = [] {
    std::vector<Program> programs;
    for (const auto& orders : angular) {
      std::size_t count = 1;
      for (const auto order : orders) count *= (order + 1) * (order + 2) / 2;
      for (std::size_t begin = 0; begin < count; begin += 16) {
        Program program{};
        program.kind = Kind::integral;
        program.integral = never_integral;
        program.integral_batch = never_batch;
        program.integral_mixed = never_mixed;
        program.signature = {"eri", orders, "full_range", 0.};
        program.components =
            std::span(components).subspan(begin, std::min<std::size_t>(16, count - begin));
        program.centers = 4;
        program.record_stride = 17;
        program.outputs = 25;
        programs.push_back(program);
      }
    }
    return programs;
  }();
  return inventory;
}
}  // namespace generativeqc::dft::hessian_aot

int main() {
  try {
    check_compact_one_short_lease();
    check_horm(12, 6, 96, 174, 2, 179'649'873);
    check_horm(15, 5, 90, 207, 0, 138'732'315);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
