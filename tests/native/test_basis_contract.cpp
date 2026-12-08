#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "api/handles.hpp"
#include "core/types.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "posthf/raw_source.hpp"

namespace {
generativeqc::core::System system() {
  generativeqc::core::System result;
  result.atoms = {{26, {0, 0, 0}}};
  result.shells = {{0, 0, {{80, 1}, {5, 0}}}};
  result.charge = 24;
  return result;
}
void require(bool condition, const char* text) {
  if (!condition) throw std::runtime_error(text);
}

template <typename Exception, typename Function>
void require_error(Function operation, const char* detail) {
  try {
    operation();
  } catch (const Exception& error) {
    require(std::string(error.what()).find(detail) != std::string::npos,
            "capability failure must identify its boundary");
    return;
  }
  throw std::runtime_error("unsupported input was unexpectedly accepted");
}

void source_capability_boundaries() {
  for (unsigned l : {7U, std::numeric_limits<unsigned>::max()}) {
    require_error<std::invalid_argument>(
        [=] { (void)generativeqc::molecule::cartesian_components(l); }, "l<=6");
    for (auto representation : {GENERATIVEQC_BASIS_CARTESIAN, GENERATIVEQC_BASIS_SPHERICAL}) {
      require_error<std::invalid_argument>(
          [=] { (void)generativeqc::molecule::ao_expansions(l, representation); }, "l<=6");
    }
  }
  for (auto representation : {GENERATIVEQC_BASIS_CARTESIAN, GENERATIVEQC_BASIS_SPHERICAL}) {
    auto orbital = system();
    orbital.basis_representation = representation;
    orbital.shells[0].angular_momentum = 4;
    std::string detail;
    require(generativeqc::molecule::validate_and_normalize(orbital, detail) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "valid g source must normalize");
    auto auxiliary = orbital;
    generativeqc::posthf::RawSource source(orbital, &auxiliary);
    const std::size_t expected = representation == GENERATIVEQC_BASIS_CARTESIAN ? 15 : 9;
    require(source.nbf() == expected && source.naux() == expected,
            "raw orbital and auxiliary sources must retain every public g AO");
    auxiliary.shells[0].angular_momentum = 5;
    require_error<std::invalid_argument>(
        [&] { generativeqc::posthf::RawSource rejected(orbital, &auxiliary); },
        "raw auxiliary source supports through g");
    orbital.shells[0].angular_momentum = 5;
    require_error<std::invalid_argument>([&] { generativeqc::posthf::RawSource rejected(orbital); },
                                         "raw post-HF source supports through g");
  }
}

void representation_dimensions() {
  const std::size_t cartesian[]{1, 3, 6, 10, 15, 21, 28};
  const std::size_t spherical[]{1, 3, 5, 7, 9, 11, 13};
  auto basis = system();
  for (unsigned angular = 0; angular <= 6; ++angular) {
    basis.shells[0].angular_momentum = angular;
    basis.basis_representation = GENERATIVEQC_BASIS_CARTESIAN;
    require(generativeqc::molecule::ao_count(basis) == cartesian[angular],
            "normalized system must retain each Cartesian shell dimension");
    basis.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
    require(generativeqc::molecule::ao_count(basis) == spherical[angular],
            "normalized system must retain each real-spherical shell dimension");
    require(generativeqc::molecule::cartesian_ao_count(basis) == cartesian[angular],
            "spherical systems must retain the distinct Cartesian work dimension");
    const auto expansions =
        generativeqc::molecule::ao_expansions(angular, GENERATIVEQC_BASIS_SPHERICAL);
    require(expansions.size() == spherical[angular], "spherical shell inventory is incomplete");
    const std::size_t max_terms = angular <= 5
                                      ? generativeqc::molecule::kMaximumAuxiliaryAoExpansionTerms
                                      : generativeqc::molecule::kMaximumF12AoExpansionTerms;
    for (const auto& expansion : expansions)
      require(!expansion.empty() && expansion.size() <= max_terms,
              "auxiliary expansion exceeds the bounded metadata stride");
  }
}

void tensor_extent_boundary() {
  auto oversized = system();
  // O(65536) small shell records on 64-bit hosts, but nbf^4 overflows size_t.
  // The guard must throw before any dense tensor or AO recurrence allocation.
  constexpr unsigned exponent = (std::numeric_limits<std::size_t>::digits + 3) / 4;
  oversized.shells.resize(std::size_t{1} << exponent, oversized.shells.front());
  for (bool derivatives : {false, true}) {
    require_error<std::overflow_error>(
        [&] { generativeqc::integrals::build_integrals(oversized, derivatives); },
        "CPU integral tensor extent overflows size_t");
  }
}

void system_backend_boundary() {
  // This is the host-side ABI preflight only: no device or CUDA execution is
  // initialized. Orbital g metadata is shared with the full-DF route;
  // operator-specific Direct-HF rejection is covered by the host packer test.
  generativeqc_context context;
  generativeqc_atom atom{2, 0, 0, 0};
  generativeqc_primitive primitive{1, 1};
  generativeqc_shell shell{0, 4, 0, 1};
  generativeqc_system_descriptor descriptor{
      sizeof(descriptor), GENERATIVEQC_ABI_VERSION, &atom, 1, &shell, 1, &primitive, 1, 0, 1};
  for (auto representation : {GENERATIVEQC_BASIS_CARTESIAN, GENERATIVEQC_BASIS_SPHERICAL}) {
    descriptor.basis_representation = representation;
    for (auto backend : {GENERATIVEQC_BACKEND_CPU_REFERENCE, GENERATIVEQC_BACKEND_CUDA}) {
      context.state.executed_backend = backend;
      for (unsigned l : {3U, 4U, 5U}) {
        shell.angular_momentum = l;
        generativeqc_system sentinel;
        auto* result = &sentinel;
        const auto status = generativeqc_system_create(&context, &descriptor, &result);
        const bool supported = l <= 4U;
        if (supported) {
          require(status == GENERATIVEQC_STATUS_SUCCESS && result != nullptr && result != &sentinel,
                  "supported shell must publish a system");
          generativeqc_system_destroy(result);
        } else {
          require(status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED && result == nullptr,
                  "unsupported shell must fail without publishing a system");
          if (backend == GENERATIVEQC_BACKEND_CUDA)
            require(context.last_detail.find("CUDA orbital metadata supports l<=4") !=
                        std::string::npos,
                    "CUDA rejection must identify its backend capability boundary");
        }
      }
    }
  }
}
}  // namespace
int main() {
  try {
    source_capability_boundaries();
    representation_dimensions();
    tensor_extent_boundary();
    system_backend_boundary();
    std::string detail;
    auto valid = system();
    require(generativeqc::molecule::validate_and_normalize(valid, detail) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "all-electron Fe ion with explicit small basis must be accepted");
    require(valid.electron_count == 2, "ionic charge must remain distinct from nuclear Z");
    require(
        valid.shells[0].primitives.size() == 2 && valid.shells[0].primitives[1].coefficient == 0,
        "zero primitives must be retained");
    for (double exponent : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                            std::numeric_limits<double>::quiet_NaN()}) {
      auto input = system();
      input.shells[0].primitives[0].exponent = exponent;
      require(generativeqc::molecule::validate_and_normalize(input, detail) ==
                  GENERATIVEQC_STATUS_INVALID_ARGUMENT,
              "nonpositive or nonfinite exponent must fail before normalization");
    }
    auto overflow = system();
    overflow.charge = std::numeric_limits<int>::min();
    require(generativeqc::molecule::validate_and_normalize(overflow, detail) ==
                GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "electron count must not overflow signed ABI storage");
    auto underflow = system();
    underflow.shells[0].primitives[1] = {0.01, std::numeric_limits<double>::denorm_min()};
    require(generativeqc::molecule::validate_and_normalize(underflow, detail) ==
                GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
            "native normalization must not silently erase a nonzero primitive");
    auto spin_overflow = system();
    spin_overflow.multiplicity = std::numeric_limits<unsigned>::max();
    require(generativeqc::molecule::validate_and_normalize(spin_overflow, detail) ==
                GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "multiplicity must not wrap signed native occupation storage");
    spin_overflow.charge = 26 - std::numeric_limits<int>::max();
    spin_overflow.multiplicity = 2;
    require(generativeqc::molecule::validate_and_normalize(spin_overflow, detail) ==
                GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "electron plus spin occupation intermediate must not overflow");
    auto unsupported = system();
    auto g = system();
    g.shells[0].angular_momentum = 4;
    require(
        generativeqc::molecule::validate_and_normalize(g, detail) == GENERATIVEQC_STATUS_SUCCESS,
        "CPU g normalization must be accepted");
    require(generativeqc::molecule::cartesian_components(4).size() == 15,
            "g shell must have all fifteen Cartesian components");
    const auto harmonics = generativeqc::molecule::ao_expansions(4, GENERATIVEQC_BASIS_SPHERICAL);
    require(harmonics.size() == 9 && harmonics[4].size() == 6,
            "g spherical expansion must retain all nine AOs and six m=0 terms");
    unsupported.shells[0].angular_momentum = 5;
    require(generativeqc::molecule::validate_and_normalize(unsupported, detail) ==
                    GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
                detail.find("l=5") != std::string::npos,
            "high angular momentum must identify the missing shell");
    auto invalid_atom = system();
    invalid_atom.atoms[0].atomic_number = 119;
    require(generativeqc::molecule::validate_and_normalize(invalid_atom, detail) ==
                GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "invalid atomic number must not become a nuclear charge");
    auto invalid_position = system();
    invalid_position.atoms[0].position[1] = std::numeric_limits<double>::infinity();
    require(generativeqc::molecule::validate_and_normalize(invalid_position, detail) ==
                GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "nonfinite coordinates must fail before integral execution");
    std::cout << "basis contract gates passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
