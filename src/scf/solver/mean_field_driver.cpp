#include "scf/solver/mean_field_driver.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "integrals/external_electrostatics.hpp"
#include "runtime/host_component_trace.hpp"
#include "runtime/resource_usage.hpp"
#include "runtime/web_job_progress.hpp"
#include "runtime/web_solvation_hook.hpp"
#include "scf/fock_prepared.hpp"
#include "scf/gradient/hf_gradient.hpp"
#include "scf/initial_guess/density.hpp"
#include "scf/reference/mean_field.hpp"
#include "scf/solver/cpu_target_eigen.hpp"
#include "scf/solver/diis.hpp"
#include "scf/solver/final_state.hpp"
#include "scf/solver/orbital_preview.hpp"
#include "scf/solver/proposal_control.hpp"
#include "scf/solver/spin_squared.hpp"
#include "scf/solver/validation_products.hpp"
#include "solver/self_consistent.hpp"

namespace generativeqc::scf::solver {
namespace {
using initial_guess::prepare_initial_density;
using initial_guess::prepare_initial_uhf_density;
using initial_guess::spin_occupations;
using reference::commutator_residual;
using reference::concatenate;
using reference::density_from_orbitals;
using reference::density_rms;
using reference::EigenResult;
using reference::electronic_energy;
using reference::generalized_eigen;
using reference::Matrix;
using reference::multiply;
using reference::residual_rms;
using reference::split_spin_matrices;
using reference::uhf_electronic_energy;

// Mirror scf/fock_symmetry.hpp locally so scf/solver/ preserves its downward
// dependency direction (check_scf_structure.py forbids scf/solver -> scf/fock_symmetry.hpp).
void preserve_fock_symmetry(Matrix& matrix, std::size_t nbf) {
  if (!nbf || matrix.size() / nbf != nbf || matrix.size() % nbf ||
      !std::all_of(matrix.begin(), matrix.end(), [](double value) { return std::isfinite(value); }))
    throw std::invalid_argument("DF Fock requires a finite square AO matrix");
  for (std::size_t row = 0; row < nbf; ++row)
    for (std::size_t column = row + 1; column < nbf; ++column) {
      auto& upper = matrix[row * nbf + column];
      auto& lower = matrix[column * nbf + row];
      if (std::abs(upper - lower) > 1e-12 * std::max({1.0, std::abs(upper), std::abs(lower)}))
        throw std::invalid_argument("DF Fock source violates AO symmetry before DIIS");
      upper = lower = 0.5 * upper + 0.5 * lower;
    }
}

template <class... Vectors>
void sample_scf_buffers(const PreparedFockPlan& plan, const Diis& diis,
                        const Vectors&... vectors) noexcept {
  if (!runtime::cpu_resource_observation.active) return;
  runtime::sample_cpu_capacity(runtime::add_capacity(
      plan.cpu_observation_capacity(),
      runtime::add_capacity(diis.numeric_capacity(), runtime::vector_capacities(vectors...))));
}

void add_jk_in_place(DirectJkMatrices& target, const DirectJkMatrices& base) {
  if (target.nbf != base.nbf) throw std::logic_error("incremental J/K AO dimension mismatch");
  const auto add = [](std::vector<double>& values, const std::vector<double>& anchor) {
    if (values.size() != anchor.size())
      throw std::logic_error("incremental J/K selected-output mismatch");
    for (std::size_t i = 0; i < values.size(); ++i) values[i] += anchor[i];
  };
  add(target.coulomb, base.coulomb);
  add(target.exchange_alpha, base.exchange_alpha);
  add(target.exchange_beta, base.exchange_beta);
}

/** Exact accepted-iterate incremental J/K baseline for #990.
 *
 * Only the main SCF trajectory mutates the anchor. Proposal/audit builds and
 * final physical-state rebuilds use PreparedFockPlan directly, so a rejected
 * trial can never become the next anchor. This CPU lower declares exact-linear
 * execution with no density-weighted quartet skipping; activation and refresh
 * cadence come from the shared pre-lowering policy.
 */
class ExactIncrementalDirectJk {
 public:
  ExactIncrementalDirectJk(const PreparedFockPlan& plan, const ScfOptions& options,
                           IncrementalDirectJkDiagnostic& diagnostic)
      : plan_(plan),
        policy_(resolve_incremental_direct_jk_policy(
            options, {direct_jk_incremental_exact_eligible(plan.strategy()), false, false})),
        diagnostic_(diagnostic) {
    diagnostic_.requested = policy_.requested;
    diagnostic_.active = policy_.active;
  }

  DirectJkMatrices build(const Matrix& density, const Matrix& beta = {}) {
    if (!diagnostic_.active) return plan_.build(density, beta);
    const runtime::CpuRetainedCapacity anchor_capacity(numeric_capacity());
    if (direct_jk_incremental_requires_full_build(anchored_, delta_updates_since_full_, policy_)) {
      const bool refresh = anchored_;
      auto current = plan_.build(density, beta);
      anchor_density_ = density;
      anchor_beta_ = beta;
      anchor_jk_ = current;
      anchored_ = true;
      delta_updates_since_full_ = 0;
      ++diagnostic_.anchor_full_builds;
      if (refresh) ++diagnostic_.periodic_rebuilds;
      return current;
    }
    if (density.size() != anchor_density_.size() || beta.size() != anchor_beta_.size())
      throw std::logic_error("incremental J/K density shape changed within one SCF solve");
    Matrix delta(density.size());
    Matrix delta_beta(beta.size());
    const runtime::CpuRetainedCapacity delta_capacity(
        runtime::vector_capacities(delta, delta_beta));
    for (std::size_t i = 0; i < density.size(); ++i) {
      delta[i] = density[i] - anchor_density_[i];
      diagnostic_.max_abs_delta_density =
          std::max(diagnostic_.max_abs_delta_density, std::abs(delta[i]));
    }
    for (std::size_t i = 0; i < beta.size(); ++i) {
      delta_beta[i] = beta[i] - anchor_beta_[i];
      diagnostic_.max_abs_delta_density =
          std::max(diagnostic_.max_abs_delta_density, std::abs(delta_beta[i]));
    }
    auto current = plan_.build(delta, delta_beta);
    add_jk_in_place(current, anchor_jk_);
    anchor_density_ = density;
    anchor_beta_ = beta;
    anchor_jk_ = current;
    ++delta_updates_since_full_;
    ++diagnostic_.delta_builds;
    ++diagnostic_.anchor_updates;
    return current;
  }

  std::size_t numeric_capacity() const noexcept {
    return runtime::vector_capacities(anchor_density_, anchor_beta_, anchor_jk_.coulomb,
                                      anchor_jk_.exchange_alpha, anchor_jk_.exchange_beta);
  }

  void note_bypass_full_build() noexcept {
    if (diagnostic_.active) ++diagnostic_.bypass_full_builds;
  }
  void note_post_scf_full_builds(std::uint64_t count) noexcept {
    if (diagnostic_.active) diagnostic_.post_scf_full_builds += count;
  }

 private:
  const PreparedFockPlan& plan_;
  IncrementalDirectJkPolicy policy_{};
  IncrementalDirectJkDiagnostic& diagnostic_;
  bool anchored_{};
  unsigned delta_updates_since_full_{};
  Matrix anchor_density_;
  Matrix anchor_beta_;
  DirectJkMatrices anchor_jk_;
};

std::pair<Matrix, Matrix> build_uhf_focks(const PreparedFockPlan& plan, const Matrix& hcore,
                                          const Matrix& alpha_density, const Matrix& beta_density,
                                          double* extra_energy = nullptr) {
  auto fock = assemble_fock(plan.strategy(), hcore, plan.build(alpha_density, beta_density));
  if (extra_energy) *extra_energy = 0.0;
  Matrix total;
  const bool need_total =
#ifdef __EMSCRIPTEN__
      runtime::web_solvation::active_ao() ||
#endif
      plan.system().external_electrostatics.has_periodic_mulliken();
  if (need_total) {
    total.resize(alpha_density.size());
    for (std::size_t i = 0; i < total.size(); ++i) total[i] = alpha_density[i] + beta_density[i];
  }
#ifdef __EMSCRIPTEN__
  if (runtime::web_solvation::active_ao()) {
    const std::size_t n = plan.one_electron().nbf;
    Matrix v_cpcm(total.size(), 0.0);
    double e_pol = 0.0;
    double e_nuc_pol = 0.0;
    runtime::web_solvation::evaluate_ao(total.data(), n, v_cpcm.data(), e_pol, e_nuc_pol);
    for (std::size_t i = 0; i < total.size(); ++i) {
      fock.alpha[i] += v_cpcm[i];
      fock.beta[i] += v_cpcm[i];
    }
    if (extra_energy) *extra_energy += e_nuc_pol;
  }
#endif
  if (plan.system().external_electrostatics.has_periodic_mulliken()) {
    const auto per = integrals::evaluate_periodic_mulliken(
        plan.system(), total, plan.one_electron().overlap, fock.alpha, fock.beta);
    if (extra_energy) *extra_energy += per.energy - 0.5 * per.fock_density_dot;
  }
  return {std::move(fock.alpha), std::move(fock.beta)};
}

Matrix build_fock(const PreparedFockPlan& plan, const Matrix& hcore, const Matrix& density,
                  double* extra_energy = nullptr) {
  Matrix fock = assemble_fock(plan.strategy(), hcore, plan.build(density)).alpha;
  if (extra_energy) *extra_energy = 0.0;
#ifdef __EMSCRIPTEN__
  if (runtime::web_solvation::active_ao()) {
    double e_pol = 0.0;
    double e_nuc_pol = 0.0;
    runtime::web_solvation::evaluate_ao(density.data(), plan.one_electron().nbf, fock.data(), e_pol,
                                        e_nuc_pol);
    if (extra_energy) *extra_energy += e_nuc_pol;
  }
#endif
  if (plan.system().external_electrostatics.has_periodic_mulliken()) {
    const auto per = integrals::evaluate_periodic_mulliken(plan.system(), density,
                                                           plan.one_electron().overlap, fock);
    if (extra_energy) *extra_energy += per.energy - 0.5 * per.fock_density_dot;
  }
  return fock;
}

void attach_hf_external_electrostatics(const core::System& system,
                                       const integrals::IntegralData& ints,
                                       std::span<const double> total_density, bool compute_forces,
                                       ScfResult& result) {
  if (!system.external_electrostatics.active()) return;
  const auto per = integrals::evaluate_periodic_mulliken(system, total_density, ints.overlap);
  result.mulliken_charges = per.mulliken_charges;
  if (!compute_forces) return;
  const std::size_t ncoord = 3 * system.atoms.size();
  std::vector<double> ext_qm_grad(ncoord, 0.0);
  std::vector<double> ext_mm_grad;
  if (system.external_electrostatics.has_point_charges()) {
    integrals::evaluate_external_point_charge_gradients_cpu(system, total_density, ext_qm_grad,
                                                            ext_mm_grad);
  }
  if (system.external_electrostatics.has_periodic_mulliken()) {
    integrals::add_periodic_mulliken_nuclear_gradient(system, total_density, ints.overlap,
                                                      per.atom_potential, ext_qm_grad);
  }
  for (std::size_t k = 0; k < ncoord; ++k) {
    if (!std::isfinite(ext_qm_grad[k])) {
      throw std::runtime_error("nonfinite external electrostatics QM nuclear gradient");
    }
    result.forces[k] -= ext_qm_grad[k];
  }
  result.external_point_forces.resize(ext_mm_grad.size());
  for (std::size_t k = 0; k < ext_mm_grad.size(); ++k) {
    if (!std::isfinite(ext_mm_grad[k])) {
      throw std::runtime_error("nonfinite external electrostatics MM point force");
    }
    result.external_point_forces[k] = -ext_mm_grad[k];
  }
}

/** Substitute only the provider of this actual matrix. Iterative matrices may
 * be DIIS-extrapolated, so their frames never authorize physical-state reuse. */
EigenResult diagonalize(const PreparedFockPlan& plan, const Matrix& matrix,
                        const integrals::IntegralData& ints, const Matrix& orthogonalizer,
                        PreparedFockPlan::EigenUse use,
                        const initial_guess::EigenOperation& target_eigen) {
  namespace trace = runtime::host_trace;
  trace::Reason reason(use == PreparedFockPlan::EigenUse::Iteration
                           ? trace::EigenReason::iteration
                           : trace::EigenReason::final_fock);
  // Select on the actual provider backend. An internal CPU target callback must
  // never replace the existing CUDA ordinary-eigen callback.
  const auto operation = plan.strategy().backend == FockBackend::Cpu && target_eigen
                             ? target_eigen
                             : plan.eigen_operation(use);
  return operation ? operation(matrix, &ints.overlap, &orthogonalizer, ints.nbf)
                   : generalized_eigen(matrix, orthogonalizer, ints.nbf);
}

void finalize_scf(const PreparedFockPlan& plan, const integrals::IntegralData& ints,
                  const Matrix& orthogonalizer, std::size_t occupied, Matrix& density,
                  bool compute_forces, ScfResult& result,
                  const initial_guess::EigenOperation& target_eigen) {
  const std::size_t n = ints.nbf;
  runtime::host_trace::Region final_trace("host_finalization", n);
  Matrix final_fock = build_fock(plan, ints.hcore, density);
  EigenResult orbitals = diagonalize(plan, final_fock, ints, orthogonalizer,
                                     PreparedFockPlan::EigenUse::Finalization, target_eigen);
  density = density_from_orbitals(orbitals.vectors, n, occupied);
  double cpcm_nuc_energy = 0.0;
  final_fock = build_fock(plan, ints.hcore, density, &cpcm_nuc_energy);
  result.energy =
      electronic_energy(density, ints.hcore, final_fock) + ints.nuclear_repulsion + cpcm_nuc_energy;
  if (compute_forces) {
    runtime::web_job_progress::report(runtime::web_job_progress::Phase::Forces);
    Matrix weighted;
    if (n >= 16) {
      const ValidationProducts multiply_mat({}, /*prefer_provider=*/true);
      weighted = multiply_mat(multiply_mat(density, final_fock, n), density, n);
      for (double& value : weighted) value *= 0.5;
    } else {
      weighted = reference::physical_weighted_density(density, final_fock, n, 2.0);
    }
    result.forces =
        gradient::analytic_forces(ints, density, weighted, plan.energy_derivative(density));
#ifdef __EMSCRIPTEN__
    if (runtime::web_solvation::active_ao()) {
      std::vector<double> cpcm_grad(result.forces.size(), 0.0);
      runtime::web_solvation::add_ao_gradient(density.data(), n, cpcm_grad.data(),
                                              cpcm_grad.size());
      for (std::size_t i = 0; i < result.forces.size(); ++i) result.forces[i] -= cpcm_grad[i];
    }
#endif
  }
  attach_hf_external_electrostatics(plan.system(), ints, density, compute_forces, result);
  result.density = density;
  orbital_preview::record(plan.system(), {occupied}, [&] {
    return std::array{diagonalize(plan, final_fock, ints, orthogonalizer,
                                  PreparedFockPlan::EigenUse::Finalization, target_eigen)};
  });
}

std::uint64_t next_host_final_state_epoch() {
  static std::atomic<std::uint64_t> next{1};
  const auto epoch = next.fetch_add(1, std::memory_order_relaxed);
  if (epoch == 0 || epoch == std::numeric_limits<std::uint64_t>::max())
    throw std::runtime_error("host final-state epoch exhausted");
  return epoch;
}

unsigned finalize_uhf(const PreparedFockPlan& plan, const integrals::IntegralData& ints,
                      const Matrix& orthogonalizer, std::size_t alpha_occupied,
                      std::size_t beta_occupied, Matrix& alpha_density, Matrix& beta_density,
                      const ScfOptions& options, ScfResult& result,
                      const initial_guess::EigenOperation& target_eigen) {
  const std::size_t n = ints.nbf;
  runtime::host_trace::Region final_trace("host_finalization", n);
  auto [alpha_fock, beta_fock] = build_uhf_focks(plan, ints.hcore, alpha_density, beta_density);
  EigenResult alpha_orbitals = diagonalize(plan, alpha_fock, ints, orthogonalizer,
                                           PreparedFockPlan::EigenUse::Finalization, target_eigen);
  EigenResult beta_orbitals = diagonalize(plan, beta_fock, ints, orthogonalizer,
                                          PreparedFockPlan::EigenUse::Finalization, target_eigen);
  unsigned physical_fock_builds = 1;

  if (options.compute_forces || options.export_physical_reference) {
    const auto epoch = next_host_final_state_epoch();
    FinalStateIdentity identity{
        {epoch, epoch, 2, 1}, epoch, plan.strategy(), {alpha_occupied, beta_occupied}};
    FinalFrameCandidate candidate{identity, 1, true, {alpha_orbitals, beta_orbitals}};
    const PhysicalFockOperation physical = [&](const auto& current, const auto& densities) {
      if (densities.size() != 2)
        throw std::runtime_error("UHF final-state provider lost a spin density");
      auto [alpha, beta] = build_uhf_focks(plan, ints.hcore, densities[0], densities[1]);
      return PhysicalFockFrame{current, true, {std::move(alpha), std::move(beta)}};
    };
    const initial_guess::EigenOperation eigen = [&](const auto& fock, const auto*, const auto*,
                                                    auto) {
      return diagonalize(plan, fock, ints, orthogonalizer, PreparedFockPlan::EigenUse::Finalization,
                         target_eigen);
    };
    // Validate the converged determinant before adopting a new projector.
    // Pre-projecting here can amplify a slow or unstable spin fixed-point
    // mode even when the retained determinant already passes the physical
    // proof. Rejected candidates still receive the same bounded correction:
    // at most 33 selector evaluations plus the initial physical Fock above.
    auto selected = select_final_state(identity, ints.overlap, ints.hcore, orthogonalizer,
                                       ints.nuclear_repulsion, {alpha_density, beta_density},
                                       &candidate, physical, eigen,
                                       {options.density_tolerance, options.energy_tolerance, 32,
                                        options.export_physical_reference, false},
                                       options.compute_forces);
    physical_fock_builds += selected.fock_evaluations;
    if (!selected.state)
      throw std::runtime_error("CPU UHF final-state correction failed: " + selected.detail);

    alpha_density = std::move(selected.state->density[0]);
    beta_density = std::move(selected.state->density[1]);
    alpha_fock = std::move(selected.state->fock[0]);
    beta_fock = std::move(selected.state->fock[1]);
    result.energy = selected.state->diagnostic.energy;
#ifdef __EMSCRIPTEN__
    if (runtime::web_solvation::active_ao()) {
      Matrix total(alpha_density.size());
      for (std::size_t i = 0; i < total.size(); ++i) total[i] = alpha_density[i] + beta_density[i];
      Matrix unused_v(total.size(), 0.0);
      double e_pol = 0.0;
      double e_nuc_pol = 0.0;
      runtime::web_solvation::evaluate_ao(total.data(), n, unused_v.data(), e_pol, e_nuc_pol);
      result.energy += e_nuc_pol;
    }
#endif
    if (plan.system().external_electrostatics.has_periodic_mulliken()) {
      Matrix total(alpha_density.size());
      for (std::size_t i = 0; i < total.size(); ++i) total[i] = alpha_density[i] + beta_density[i];
      const auto per = integrals::evaluate_periodic_mulliken(plan.system(), total, ints.overlap);
      result.energy += per.energy - 0.5 * per.fock_density_dot;
    }
    if (!options.export_physical_reference) {
      orbital_preview::record(plan.system(), {alpha_occupied, beta_occupied}, [&] {
        return std::array{std::move(selected.state->orbitals[0]),
                          std::move(selected.state->orbitals[1])};
      });
    } else {
      auto reference = std::make_shared<hf::UnrestrictedPhysicalReference>();
      reference->nbf = n;
      reference->nocc = {alpha_occupied, beta_occupied};
      reference->overlap = ints.overlap;
      reference->hcore = ints.hcore;
      reference->density = {alpha_density, beta_density};
      reference->fock = {alpha_fock, beta_fock};
      for (std::size_t spin = 0; spin < 2; ++spin) {
        reference->coefficients[spin] = std::move(selected.state->orbitals[spin].vectors);
        reference->orbital_energies[spin] = std::move(selected.state->orbitals[spin].values);
      }
      reference->energy = result.energy;
      reference->commutator_residual = selected.state->diagnostic.maximum_commutator;
      reference->canonical_density_drift = selected.state->diagnostic.maximum_density_error;
      reference->canonical_error = selected.state->diagnostic.maximum_canonical_error;
      reference->source_identity.emplace(plan.system());
      reference->source_charge = plan.system().charge;
      reference->source_electrons = plan.system().electron_count;
      reference->source_multiplicity = plan.system().multiplicity;
      core::validate_electronic_reference_shape(reference->electronic_reference());
      result.unrestricted_reference = std::move(reference);
    }
    if (options.compute_forces) {
      runtime::web_job_progress::report(runtime::web_job_progress::Phase::Forces);
      result.forces = gradient::analytic_uhf_forces(
          ints, alpha_density, beta_density, selected.state->weighted_density[0],
          selected.state->weighted_density[1], plan.energy_derivative(alpha_density, beta_density));
#ifdef __EMSCRIPTEN__
      if (runtime::web_solvation::active_ao()) {
        Matrix total(alpha_density.size());
        for (std::size_t i = 0; i < total.size(); ++i)
          total[i] = alpha_density[i] + beta_density[i];
        std::vector<double> cpcm_grad(result.forces.size(), 0.0);
        runtime::web_solvation::add_ao_gradient(total.data(), n, cpcm_grad.data(),
                                                cpcm_grad.size());
        for (std::size_t i = 0; i < result.forces.size(); ++i) result.forces[i] -= cpcm_grad[i];
      }
#endif
    }
  } else {
    alpha_density = density_from_orbitals(alpha_orbitals.vectors, n, alpha_occupied, 1.0);
    beta_density = density_from_orbitals(beta_orbitals.vectors, n, beta_occupied, 1.0);
    double cpcm_nuc_energy = 0.0;
    std::tie(alpha_fock, beta_fock) =
        build_uhf_focks(plan, ints.hcore, alpha_density, beta_density, &cpcm_nuc_energy);
    ++physical_fock_builds;
    result.energy =
        uhf_electronic_energy(alpha_density, beta_density, ints.hcore, alpha_fock, beta_fock) +
        ints.nuclear_repulsion + cpcm_nuc_energy;
    orbital_preview::record(plan.system(), {alpha_occupied, beta_occupied}, [&] {
      return std::array{diagonalize(plan, alpha_fock, ints, orthogonalizer,
                                    PreparedFockPlan::EigenUse::Finalization, target_eigen),
                        diagonalize(plan, beta_fock, ints, orthogonalizer,
                                    PreparedFockPlan::EigenUse::Finalization, target_eigen)};
    });
  }
  {
    Matrix total(alpha_density.size());
    for (std::size_t i = 0; i < total.size(); ++i) total[i] = alpha_density[i] + beta_density[i];
    attach_hf_external_electrostatics(plan.system(), ints, total, options.compute_forces, result);
  }
  result.density = concatenate(alpha_density, beta_density);
  result.spin_squared = unrestricted_spin_squared(n, alpha_occupied, beta_occupied, alpha_density,
                                                  beta_density, ints.overlap);
  return physical_fock_builds;
}

}  // namespace

ScfResult run_rhf_host_plan(const core::System& system, const ScfOptions& options,
                            const integrals::IntegralData& ints, const PreparedFockPlan& plan,
                            const std::vector<double>* initial_density,
                            initial_guess::OverlapOrthogonalizer* overlap_cache,
                            const initial_guess::EigenOperation& target_eigen) {
  const std::size_t n = ints.nbf;
  const std::size_t occupied = static_cast<std::size_t>(system.electron_count / 2);
  if (occupied > n) {
    throw std::runtime_error("basis has fewer orbitals than occupied electron pairs");
  }
  const bool fast_cpu_setup =
      plan.strategy().backend == FockBackend::Cpu && static_cast<bool>(target_eigen) && n >= 16;
  const Matrix orthogonalizer = fast_cpu_setup ? cpu_symmetric_orthogonalizer(ints.overlap, n)
                                               : plan.overlap_orthogonalizer(overlap_cache);
  const auto setup_eigen =
      fast_cpu_setup ? target_eigen : plan.eigen_operation(PreparedFockPlan::EigenUse::Setup);
  std::optional<EigenResult> initial_orbitals;
  Matrix density = prepare_initial_density(
      system, ints, orthogonalizer, occupied, initial_density, initial_orbitals,
      initial_guess::InitialOrbitalRequest::ColdDensityOnly, setup_eigen);
  // Only a cold seed carries a core frame. Warm consumers solve their first
  // target Fock before reading orbitals; RKS packs its initial factor cold-only.
  EigenResult orbitals = std::move(initial_orbitals).value_or(EigenResult{});
  if (options.strict_initial_density && initial_density) {
    validate_seed(ints.overlap, *initial_density, n, {static_cast<unsigned>(system.electron_count)},
                  2.0, plan.eigen_operation(PreparedFockPlan::EigenUse::Setup));
    density = *initial_density;
  }
  const bool cuda_df =
      plan.strategy().backend == FockBackend::Cuda &&
      (plan.strategy().spec.coulomb.approximation == FockApproximation::DensityFitted ||
       plan.strategy().spec.exchange.approximation == FockApproximation::DensityFitted);
  Diis diis(options.diis_history, cuda_df);
  const auto generation = new_scf_generation(options);
  unsigned proposal_failures = 0;

  ScfResult result;
  result.initial_density_used = initial_density != nullptr;
  ExactIncrementalDirectJk incremental_jk(plan, options, result.incremental_direct_jk);
  const bool require_residual = options.hooks && options.hooks->propose;

  struct RhfEvaluation {
    Matrix fock;
    Matrix residual;
    Matrix next_density;
    double energy{};
    double state_rms{};
    double residual_rms{};
  };

  const ::generativeqc::solver::SelfConsistentPolicy policy{
      options.max_iterations, options.energy_tolerance, options.density_tolerance,
      options.density_tolerance, require_residual};
  auto outcome = ::generativeqc::solver::run_self_consistent(
      std::move(density), policy,
      [&](const Matrix& current_density, unsigned) {
        ++result.fock_builds;
        Matrix fock =
            assemble_fock(plan.strategy(), ints.hcore, incremental_jk.build(current_density)).alpha;
        if (cuda_df) preserve_fock_symmetry(fock, n);
        double cpcm_nuc_energy = 0.0;
#ifdef __EMSCRIPTEN__
        if (runtime::web_solvation::active_ao()) {
          double e_pol = 0.0;
          runtime::web_solvation::evaluate_ao(current_density.data(), n, fock.data(), e_pol,
                                              cpcm_nuc_energy);
        }
#endif
        if (system.external_electrostatics.has_periodic_mulliken()) {
          const auto per =
              integrals::evaluate_periodic_mulliken(system, current_density, ints.overlap, fock);
          cpcm_nuc_energy += per.energy - 0.5 * per.fock_density_dot;
        }
        const runtime::CpuRetainedCapacity anchor_capacity(incremental_jk.numeric_capacity());
        const double energy = electronic_energy(current_density, ints.hcore, fock) +
                              ints.nuclear_repulsion + cpcm_nuc_energy;
        Matrix residual = n >= 16 ? cpu_commutator_residual(fock, current_density, ints.overlap, n)
                                  : commutator_residual(fock, current_density, ints.overlap, n);
        const Matrix effective_fock = diis.update(fock, residual);
        orbitals = diagonalize(plan, effective_fock, ints, orthogonalizer,
                               PreparedFockPlan::EigenUse::Iteration, target_eigen);
        Matrix next_density = density_from_orbitals(orbitals.vectors, n, occupied);

        sample_scf_buffers(plan, diis, orthogonalizer, current_density, fock, residual,
                           effective_fock, orbitals.values, orbitals.vectors, next_density);

        const double state_rms = density_rms(next_density, current_density);
        const double physical_residual_rms = require_residual ? residual_rms(residual) : 0.0;
        return RhfEvaluation{std::move(fock), std::move(residual), std::move(next_density),
                             energy,          state_rms,           physical_residual_rms};
      },
      [&](const Matrix& current_density, RhfEvaluation evaluation,
          const ::generativeqc::solver::SelfConsistentProgress& progress) {
        Matrix next_density = std::move(evaluation.next_density);
        if (options.hooks) {
          next_density = safeguarded_update(
              options, generation, progress.iteration, ints.overlap, current_density,
              evaluation.fock, evaluation.residual, std::move(next_density),
              {static_cast<unsigned>(system.electron_count)}, 2.0, result, diis, proposal_failures,
              progress.converged, [&](const Matrix& trial) {
                const runtime::CpuRetainedCapacity anchor_capacity(
                    incremental_jk.numeric_capacity());
                incremental_jk.note_bypass_full_build();
                double trial_extra_energy = 0.0;
                const Matrix trial_fock = build_fock(plan, ints.hcore, trial, &trial_extra_energy);
                return std::make_pair(
                    electronic_energy(trial, ints.hcore, trial_fock) + ints.nuclear_repulsion +
                        trial_extra_energy,
                    n >= 16 ? cpu_commutator_residual(trial_fock, trial, ints.overlap, n)
                            : commutator_residual(trial_fock, trial, ints.overlap, n));
              });
        }
        return next_density;
      },
      [&](const ::generativeqc::solver::SelfConsistentProgress& progress, const RhfEvaluation&) {
        result.iterations = progress.iteration;
        runtime::web_job_progress::report(runtime::web_job_progress::Phase::ScfIteration,
                                          progress.iteration);
        result.energy = progress.energy;
        result.energy_change = progress.energy_change;
        result.density_rms = progress.state_rms;
      });
  density = std::move(outcome.state);
  result.converged = outcome.converged;

  if (!result.converged) {
    // Failed traces retain the last iterate, never a converged reference.
    result.density = density;
    return result;
  }
  result.fock_builds += 2;  // Physical rebuilds performed by finalization.
  incremental_jk.note_post_scf_full_builds(2);
  const runtime::CpuRetainedCapacity anchor_capacity(incremental_jk.numeric_capacity());

  // Rebuild and diagonalize the un-extrapolated converged Fock matrix. The
  // resulting orbitals define the energy-weighted density in the Pulay term.
  finalize_scf(plan, ints, orthogonalizer, occupied, density, options.compute_forces, result,
               target_eigen);
  result.spin_squared = 0.0;
  return result;
}

ScfResult run_uhf_host_plan(const core::System& system, const ScfOptions& options,
                            const integrals::IntegralData& ints, const PreparedFockPlan& plan,
                            const std::vector<double>* initial_density,
                            initial_guess::OverlapOrthogonalizer* overlap_cache,
                            const initial_guess::EigenOperation& target_eigen) {
  const std::size_t n = ints.nbf;
  const auto [alpha_occupied, beta_occupied] = spin_occupations(system);
  if (alpha_occupied > n || beta_occupied > n) {
    throw std::runtime_error("basis has fewer orbitals than required UHF spin occupations");
  }
  const bool fast_cpu_setup =
      plan.strategy().backend == FockBackend::Cpu && static_cast<bool>(target_eigen) && n >= 16;
  const Matrix orthogonalizer = fast_cpu_setup ? cpu_symmetric_orthogonalizer(ints.overlap, n)
                                               : plan.overlap_orthogonalizer(overlap_cache);
  const auto setup_eigen =
      fast_cpu_setup ? target_eigen : plan.eigen_operation(PreparedFockPlan::EigenUse::Setup);
  std::optional<EigenResult> initial_alpha, initial_beta;
  auto [alpha_density, beta_density] = prepare_initial_uhf_density(
      ints, orthogonalizer, alpha_occupied, beta_occupied, initial_density, initial_alpha,
      initial_beta, initial_guess::InitialOrbitalRequest::ColdDensityOnly, setup_eigen);
  EigenResult alpha_orbitals = std::move(initial_alpha).value_or(EigenResult{});
  EigenResult beta_orbitals = std::move(initial_beta).value_or(EigenResult{});
  if (options.strict_initial_density && initial_density) {
    validate_seed(ints.overlap, *initial_density, n,
                  {static_cast<unsigned>(alpha_occupied), static_cast<unsigned>(beta_occupied)},
                  1.0, plan.eigen_operation(PreparedFockPlan::EigenUse::Setup));
    std::tie(alpha_density, beta_density) = split_spin_matrices(*initial_density, n * n);
  }
  const bool cuda_df =
      plan.strategy().backend == FockBackend::Cuda &&
      (plan.strategy().spec.coulomb.approximation == FockApproximation::DensityFitted ||
       plan.strategy().spec.exchange.approximation == FockApproximation::DensityFitted);
  Diis diis(options.diis_history, cuda_df);
  const auto generation = new_scf_generation(options);
  unsigned proposal_failures = 0;

  ScfResult result;
  result.initial_density_used = initial_density != nullptr;
  ExactIncrementalDirectJk incremental_jk(plan, options, result.incremental_direct_jk);
  const bool require_residual = options.hooks && options.hooks->propose;

  struct UhfState {
    Matrix alpha;
    Matrix beta;
  };
  struct UhfEvaluation {
    Matrix physical_fock;
    Matrix physical_residual;
    Matrix next_alpha;
    Matrix next_beta;
    double energy{};
    double state_rms{};
    double residual_rms{};
  };

  const ::generativeqc::solver::SelfConsistentPolicy policy{
      options.max_iterations, options.energy_tolerance, options.density_tolerance,
      options.density_tolerance, require_residual};
  auto outcome = ::generativeqc::solver::run_self_consistent(
      UhfState{std::move(alpha_density), std::move(beta_density)}, policy,
      [&](const UhfState& state, unsigned) {
        auto fock = assemble_fock(plan.strategy(), ints.hcore,
                                  incremental_jk.build(state.alpha, state.beta));
        const runtime::CpuRetainedCapacity anchor_capacity(incremental_jk.numeric_capacity());
        auto alpha_fock = std::move(fock.alpha);
        auto beta_fock = std::move(fock.beta);
        if (cuda_df) {
          preserve_fock_symmetry(alpha_fock, n);
          preserve_fock_symmetry(beta_fock, n);
        }
        double cpcm_nuc_energy = 0.0;
#ifdef __EMSCRIPTEN__
        if (runtime::web_solvation::active_ao()) {
          Matrix total(state.alpha.size());
          for (std::size_t i = 0; i < total.size(); ++i) total[i] = state.alpha[i] + state.beta[i];
          Matrix v_cpcm(total.size(), 0.0);
          double e_pol = 0.0;
          runtime::web_solvation::evaluate_ao(total.data(), n, v_cpcm.data(), e_pol,
                                              cpcm_nuc_energy);
          for (std::size_t i = 0; i < total.size(); ++i) {
            alpha_fock[i] += v_cpcm[i];
            beta_fock[i] += v_cpcm[i];
          }
        }
#endif
        if (system.external_electrostatics.has_periodic_mulliken()) {
          Matrix total(state.alpha.size());
          for (std::size_t i = 0; i < total.size(); ++i) total[i] = state.alpha[i] + state.beta[i];
          const auto per = integrals::evaluate_periodic_mulliken(system, total, ints.overlap,
                                                                 alpha_fock, beta_fock);
          cpcm_nuc_energy += per.energy - 0.5 * per.fock_density_dot;
        }
        ++result.fock_builds;
        const double energy =
            uhf_electronic_energy(state.alpha, state.beta, ints.hcore, alpha_fock, beta_fock) +
            ints.nuclear_repulsion + cpcm_nuc_energy;
        const Matrix alpha_residual =
            n >= 16 ? cpu_commutator_residual(alpha_fock, state.alpha, ints.overlap, n)
                    : commutator_residual(alpha_fock, state.alpha, ints.overlap, n);
        const Matrix beta_residual =
            n >= 16 ? cpu_commutator_residual(beta_fock, state.beta, ints.overlap, n)
                    : commutator_residual(beta_fock, state.beta, ints.overlap, n);
        Matrix physical_fock = concatenate(alpha_fock, beta_fock);
        Matrix physical_residual = concatenate(alpha_residual, beta_residual);
        const Matrix effective_joined = diis.update(physical_fock, physical_residual);
        std::tie(alpha_fock, beta_fock) = split_spin_matrices(effective_joined, n * n);
        alpha_orbitals = diagonalize(plan, alpha_fock, ints, orthogonalizer,
                                     PreparedFockPlan::EigenUse::Iteration, target_eigen);
        beta_orbitals = diagonalize(plan, beta_fock, ints, orthogonalizer,
                                    PreparedFockPlan::EigenUse::Iteration, target_eigen);
        Matrix next_alpha = density_from_orbitals(alpha_orbitals.vectors, n, alpha_occupied, 1.0);
        Matrix next_beta = density_from_orbitals(beta_orbitals.vectors, n, beta_occupied, 1.0);

        sample_scf_buffers(plan, diis, orthogonalizer, state.alpha, state.beta, alpha_fock,
                           beta_fock, alpha_residual, beta_residual, physical_fock,
                           physical_residual, effective_joined, alpha_orbitals.values,
                           alpha_orbitals.vectors, beta_orbitals.values, beta_orbitals.vectors,
                           next_alpha, next_beta);

        const double state_rms =
            density_rms(concatenate(next_alpha, next_beta), concatenate(state.alpha, state.beta));
        const double physical_residual_rms =
            require_residual ? residual_rms(physical_residual) : 0.0;
        return UhfEvaluation{std::move(physical_fock),
                             std::move(physical_residual),
                             std::move(next_alpha),
                             std::move(next_beta),
                             energy,
                             state_rms,
                             physical_residual_rms};
      },
      [&](const UhfState& state, UhfEvaluation evaluation,
          const ::generativeqc::solver::SelfConsistentProgress& progress) {
        if (!options.hooks) {
          return UhfState{std::move(evaluation.next_alpha), std::move(evaluation.next_beta)};
        }

        const Matrix next = safeguarded_update(
            options, generation, progress.iteration, ints.overlap,
            concatenate(state.alpha, state.beta), evaluation.physical_fock,
            evaluation.physical_residual, concatenate(evaluation.next_alpha, evaluation.next_beta),
            {static_cast<unsigned>(alpha_occupied), static_cast<unsigned>(beta_occupied)}, 1.0,
            result, diis, proposal_failures, progress.converged, [&](const Matrix& trial) {
              const auto [a, b] = split_spin_matrices(trial, n * n);
              const runtime::CpuRetainedCapacity anchor_capacity(incremental_jk.numeric_capacity());
              incremental_jk.note_bypass_full_build();
              double trial_extra_energy = 0.0;
              const auto [fa, fb] = build_uhf_focks(plan, ints.hcore, a, b, &trial_extra_energy);
              return std::make_pair(
                  uhf_electronic_energy(a, b, ints.hcore, fa, fb) + ints.nuclear_repulsion +
                      trial_extra_energy,
                  concatenate(n >= 16 ? cpu_commutator_residual(fa, a, ints.overlap, n)
                                      : commutator_residual(fa, a, ints.overlap, n),
                              n >= 16 ? cpu_commutator_residual(fb, b, ints.overlap, n)
                                      : commutator_residual(fb, b, ints.overlap, n)));
            });
        auto [next_alpha, next_beta] = split_spin_matrices(next, n * n);
        return UhfState{std::move(next_alpha), std::move(next_beta)};
      },
      [&](const ::generativeqc::solver::SelfConsistentProgress& progress, const UhfEvaluation&) {
        result.iterations = progress.iteration;
        runtime::web_job_progress::report(runtime::web_job_progress::Phase::ScfIteration,
                                          progress.iteration);
        result.energy = progress.energy;
        result.energy_change = progress.energy_change;
        result.density_rms = progress.state_rms;
      },
      [&](const ::generativeqc::solver::SelfConsistentProgress&, const UhfEvaluation& evaluation) {
        // Loose density controls cannot hand a nonstationary spin determinant
        // to the bounded final selector. Refine under the same SCF budget
        // until its existing physical commutator ceiling can pass; the full
        // canonical/fixed-point proof remains owned by finalization.
        return reference::residual_max_abs(evaluation.physical_residual) <=
               std::min(1e-8, options.density_tolerance);
      });
  alpha_density = std::move(outcome.state.alpha);
  beta_density = std::move(outcome.state.beta);
  result.converged = outcome.converged;

  if (!result.converged) {
    // Failed traces retain the last iterate, never a converged reference.
    result.density = concatenate(alpha_density, beta_density);
    return result;
  }
  const runtime::CpuRetainedCapacity anchor_capacity(incremental_jk.numeric_capacity());

  // Rebuild from the un-extrapolated converged spin Fock matrices. Force
  // publication then uses the shared bounded physical final-state correction,
  // preserving the requested SCF controls while rejecting a nonstationary D/F
  // pair before constructing Pulay weights.
  const unsigned post_scf_builds =
      finalize_uhf(plan, ints, orthogonalizer, alpha_occupied, beta_occupied, alpha_density,
                   beta_density, options, result, target_eigen);
  result.fock_builds += post_scf_builds;
  incremental_jk.note_post_scf_full_builds(post_scf_builds);
  return result;
}

}  // namespace generativeqc::scf::solver
