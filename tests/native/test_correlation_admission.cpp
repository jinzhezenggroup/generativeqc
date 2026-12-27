#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

#include "api/error.hpp"
#include "cc/uccsd_force.hpp"
#include "cc/uccsd_solver.hpp"
#include "core/work_budget.hpp"
#include "hf/df_reference_status.hpp"
#include "hf/reference.hpp"
#include "methods/unrestricted_df.hpp"
#include "molecule/scalar_hamiltonian_identity.hpp"
#include "scf/fock_symmetry.hpp"

namespace {
constexpr const char* variable = "GENERATIVEQC_CORRELATION_MAX_SCALAR_WORK";

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

/** Restore the invoking process policy even when an assertion throws. */
class WorkPolicy {
 public:
  WorkPolicy() {
    if (const auto* value = std::getenv(variable)) previous_ = value;
    unsetenv(variable);
  }
  ~WorkPolicy() {
    if (previous_)
      setenv(variable, previous_->c_str(), 1);
    else
      unsetenv(variable);
  }

 private:
  std::optional<std::string> previous_;
};

void work_admission() {
  WorkPolicy policy;
  require(generativeqc::core::correlation_work_limit() == 100000000000ULL,
          "default scalar-work policy changed");
  generativeqc::cc::SolverOptions options;
  options.max_iterations = 150;
  options.max_bytes = 64ULL << 30;
  try {
    generativeqc::cc::unrestricted_capacity(28, 8, 7, options, true, 1024);
    throw std::runtime_error("NO/DZ default work policy unexpectedly admitted");
  } catch (const generativeqc::core::WorkLimitError& error) {
    const std::string message(error.what());
    for (const auto* field :
         {"phase=uccsd_primal", "nbf=28", "nocc_alpha=8", "nocc_beta=7", "iteration_ceiling=150",
          "estimated_work=", "allowed_work=", "numeric_storage_bytes="})
      require(message.find(field) != std::string::npos, "missing admission diagnostic");
    std::string detail;
    require(generativeqc::api::map_exception(&detail) == GENERATIVEQC_STATUS_RESOURCE_LIMIT,
            "work refusal was mislabeled as memory/numerical failure");
    require(detail == message, "work diagnostic lost at public boundary");
  }
  setenv(variable, "1000000000000", 1);
  require(
      generativeqc::cc::unrestricted_capacity(28, 8, 7, options, true, 1024) < options.max_bytes,
      "explicit finite work policy did not admit NO/DZ");
  options.max_bytes = 1;
  try {
    generativeqc::cc::unrestricted_capacity(28, 8, 7, options, true, 1024);
    throw std::runtime_error("work override bypassed numeric memory admission");
  } catch (const std::length_error&) {
  }
  for (const auto* invalid : {"", "0", "-1", "+1", " 1", "1x", "18446744073709551616"}) {
    setenv(variable, invalid, 1);
    try {
      generativeqc::core::correlation_work_limit();
      throw std::runtime_error("malformed work policy accepted");
    } catch (const std::invalid_argument&) {
    }
  }
}

void reference_status() {
  using generativeqc::hf::require_df_reference_result;
  std::vector<generativeqc::scf::RhfBucketItem> results(1);
  for (const auto status : {GENERATIVEQC_STATUS_OUT_OF_MEMORY, GENERATIVEQC_STATUS_CUDA_ERROR,
                            GENERATIVEQC_STATUS_NOT_IMPLEMENTED, GENERATIVEQC_STATUS_NOT_CONVERGED,
                            GENERATIVEQC_STATUS_INVALID_ARGUMENT}) {
    results[0].status = status;
    results[0].detail = "injected provider failure";
    try {
      require_df_reference_result(results);
      throw std::runtime_error("failed DF reference accepted");
    } catch (const generativeqc::Error& error) {
      require(error.status() == status, "DF provider status was overwritten");
      require(std::string(error.what()).find(results[0].detail) != std::string::npos,
              "DF provider detail was discarded");
    }
  }
  results[0].status = GENERATIVEQC_STATUS_SUCCESS;
  for (const bool converged : {false, true}) {
    results[0].scf.converged = converged;
    try {
      require_df_reference_result(results);
      throw std::runtime_error("invalid DF export accepted");
    } catch (const generativeqc::Error& error) {
      require(error.status() == (converged ? GENERATIVEQC_STATUS_NUMERICAL_FAILURE
                                           : GENERATIVEQC_STATUS_NOT_CONVERGED),
              "DF convergence/export failures were conflated");
    }
  }
  results[0].scf.reference = std::make_shared<generativeqc::hf::PhysicalReference>();
  require_df_reference_result(results);
  try {
    require_df_reference_result({});
    throw std::runtime_error("missing DF backend record accepted");
  } catch (const generativeqc::Error& error) {
    require(error.status() == GENERATIVEQC_STATUS_INTERNAL_ERROR, "invalid DF cardinality status");
  }
}

void fock_symmetry() {
  std::vector<double> first{1.0, 0.1 + 2e-13, 0.1, 2.0};
  std::vector<double> second{1.2, 0.2, 0.2 + 3e-13, 2.1};
  require(std::abs(1e5 * (first[1] - first[2]) - 99999 * (second[1] - second[2])) > 1e-9,
          "fixture does not amplify raw Fock roundoff");
  generativeqc::scf::preserve_fock_symmetry(first, 2);
  generativeqc::scf::preserve_fock_symmetry(second, 2);
  for (std::size_t entry = 0; entry < first.size(); ++entry)
    first[entry] = 1e5 * first[entry] - 99999 * second[entry];
  require(first[1] == first[2], "Pulay mixing amplified Hermitian roundoff");
  generativeqc::scf::preserve_fock_symmetry(first, 2);
  // High-norm Fock matrix (#3528): 2e-12 off-diagonal roundoff is 1e-14 * max|F| and must be
  // accepted and symmetrized, while a 1e-9 asymmetry (> 1e-12 * 200) must still be rejected.
  std::vector<double> high_norm{200.0, 1e-4 + 2e-12, 1e-4, 150.0};
  generativeqc::scf::preserve_fock_symmetry(high_norm, 2);
  require(high_norm[1] == high_norm[2], "high-norm Fock roundoff was not symmetrized");
  std::vector<double> high_norm_bad{200.0, 1e-4 + 1e-9, 1e-4, 150.0};
  bool high_norm_rejected = false;
  try {
    generativeqc::scf::preserve_fock_symmetry(high_norm_bad, 2);
  } catch (const std::invalid_argument&) {
    high_norm_rejected = true;
  }
  require(high_norm_rejected, "real asymmetry on high-norm Fock must still be rejected");
  for (auto invalid : {std::vector<double>{1.0, 0.1, 0.2, 2.0},
                       std::vector<double>{1.0, 0.0, 0.0, std::numeric_limits<double>::infinity()},
                       std::vector<double>{1.0, 0.0, 2.0}}) {
    try {
      generativeqc::scf::preserve_fock_symmetry(invalid, 2);
      throw std::runtime_error("invalid Fock source was silently repaired");
    } catch (const std::invalid_argument&) {
    }
  }
}

void unrestricted_df_energy_capacity() {
  generativeqc::core::System orbital;
  orbital.atoms = {{8, {0.0, 0.0, 0.0}}, {1, {0.0, 0.0, 1.8}}};
  orbital.shells = {{0, 0, {{1.0, 1.0}}}, {0, 4, {{0.8, 1.0}}}, {1, 0, {{0.5, 1.0}}}};
  orbital.charge = 0;
  orbital.multiplicity = 2;
  orbital.electron_count = 9;
  orbital.basis_representation = generativeqc::core::kSphericalBasis;

  generativeqc::core::System aux;
  aux.atoms = orbital.atoms;
  aux.shells = {{0, 0, {{1.0, 1.0}}}, {0, 5, {{0.7, 1.0}}}, {1, 0, {{0.5, 1.0}}}};
  aux.charge = 0;
  aux.multiplicity = 1;
  aux.electron_count = 0;
  aux.basis_representation = generativeqc::core::kSphericalBasis;

  // Energy-only unrestricted full-DF reference capacity must not inflate by
  // 1 + 3 * natoms derivative coordinate blocks (#3168).
  generativeqc::methods::detail::UnrestrictedFitting fitting;
  fitting.auxiliary = aux;
  fitting.full_reference = true;
  fitting.budget = 64ULL << 30;
  const auto energy_bytes = fitting.reference_capacity(orbital, 8, false);
  const auto force_bytes = fitting.reference_capacity(orbital, 8, true);
  require(energy_bytes < force_bytes,
          "energy-only unrestricted DF reference_capacity was not smaller than force capacity");
}

void scalar_hamiltonian_identity_binds_embedding_and_periodic() {
  generativeqc::core::System base;
  base.atoms = {{8, {0.0, 0.0, 0.0}, 0}, {1, {0.0, 0.0, 1.8}, 0}};
  base.shells = {{0, 0, {{1.0, 1.0}}}, {1, 0, {{0.5, 1.0}}}};
  base.charge = 0;
  base.multiplicity = 1;
  base.electron_count = 9;
  base.basis_representation = generativeqc::core::kSphericalBasis;

  const generativeqc::molecule::ScalarHamiltonianIdentity base_id(base);
  require(base_id.matches(base), "ScalarHamiltonianIdentity must match identical system");
  require(base_id.storage_bytes() >=
              generativeqc::molecule::ScalarHamiltonianIdentity::required_storage_bytes(base),
          "ScalarHamiltonianIdentity storage accounting must cover required bytes");

  auto with_mm = base;
  with_mm.external_electrostatics.point_charges.push_back({{3.0, 0.0, 0.0}, 0.5});
  require(!base_id.matches(with_mm), "ScalarHamiltonianIdentity must distinguish MM point charges");
  const generativeqc::molecule::ScalarHamiltonianIdentity mm_id(with_mm);
  require(mm_id.matches(with_mm), "ScalarHamiltonianIdentity must match identical MM system");
  auto with_shifted_mm = with_mm;
  with_shifted_mm.external_electrostatics.point_charges[0].charge = -0.5;
  require(!mm_id.matches(with_shifted_mm),
          "ScalarHamiltonianIdentity must distinguish changed MM point-charge magnitude");

  auto with_mm_shift = base;
  with_mm_shift.external_electrostatics.periodic_mm_shift = {0.1, -0.1};
  require(!base_id.matches(with_mm_shift),
          "ScalarHamiltonianIdentity must distinguish periodic_mm_shift");

  auto with_mm_resp = base;
  with_mm_resp.external_electrostatics.periodic_image_response = {1.0, 0.0, 0.0, 1.0};
  require(!base_id.matches(with_mm_resp),
          "ScalarHamiltonianIdentity must distinguish periodic_image_response");

  auto periodic = base;
  periodic.periodic.enabled = true;
  periodic.periodic.pbc = {true, true, true};
  periodic.periodic.lattice = {10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0};
  require(!base_id.matches(periodic),
          "ScalarHamiltonianIdentity must distinguish periodic from molecular");
  const generativeqc::molecule::ScalarHamiltonianIdentity periodic_id(periodic);
  require(periodic_id.matches(periodic),
          "ScalarHamiltonianIdentity must match identical periodic system");

  auto periodic_diff_k = periodic;
  periodic_diff_k.periodic.kpoints.push_back({{0.25, 0.25, 0.25}, 1.0});
  require(!periodic_id.matches(periodic_diff_k),
          "ScalarHamiltonianIdentity must distinguish periodic k-point meshes");

  auto periodic_smeared = periodic;
  periodic_smeared.periodic.occupation_scheme =
      generativeqc::core::PeriodicOccupationScheme::FermiDirac;
  periodic_smeared.periodic.smearing_width_eh = 0.01;
  require(!periodic_id.matches(periodic_smeared),
          "ScalarHamiltonianIdentity must distinguish periodic smearing");
}

void uccsd_option_and_force_workspace_validation() {
  WorkPolicy policy;
  setenv(variable, "100000000000000", 1);
  auto expect_invalid = [](const generativeqc::cc::SolverOptions& bad, const char* label) {
    try {
      (void)generativeqc::cc::unrestricted_capacity(8, 2, 2, bad, false, 0);
      throw std::runtime_error(std::string("accepted invalid UCCSD option: ") + label);
    } catch (const std::invalid_argument&) {
    }
  };
  {
    generativeqc::cc::SolverOptions bad;
    bad.denominator_threshold = std::numeric_limits<double>::quiet_NaN();
    expect_invalid(bad, "NaN denominator_threshold");
  }
  {
    generativeqc::cc::SolverOptions bad;
    bad.level_shift = -0.1;
    expect_invalid(bad, "negative level_shift");
  }
  {
    generativeqc::cc::SolverOptions bad;
    bad.damping = 1.0;
    expect_invalid(bad, "damping == 1.0");
  }
  {
    generativeqc::cc::SolverOptions bad;
    bad.diis_size = 1;
    expect_invalid(bad, "diis_size == 1");
  }
  {
    generativeqc::cc::SolverOptions bad;
    bad.max_iterations = 0;
    expect_invalid(bad, "max_iterations == 0");
  }
  // Verify unrestricted_force_capacity propagates options.max_bytes to the
  // GMRES workspace planner instead of capping at the 64 MiB default.
  // For nbf=48, alpha=beta=12, the packed amplitude dimension is ~270k, whose
  // GMRES Krylov workspace exceeds 64 MiB while staying well inside 16 GiB.
  generativeqc::cc::SolverOptions large_budget;
  large_budget.max_bytes = 16ULL << 30;
  const auto bytes =
      generativeqc::cc::unrestricted_force_capacity(48, 12, 12, large_budget, false, 0, false, 0);
  require(bytes > (64ULL << 20) && bytes <= large_budget.max_bytes,
          "unrestricted_force_capacity failed to propagate options.max_bytes to GMRES workspace");
}
}  // namespace

int main() {
  try {
    work_admission();
    reference_status();
    fock_symmetry();
    unrestricted_df_energy_capacity();
    scalar_hamiltonian_identity_binds_embedding_and_periodic();
    uccsd_option_and_force_workspace_validation();
    std::cout << "correlation admission/status contracts passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
