#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <tuple>

#include "core/finite_reductions.hpp"
#include "dft/ao_grid.hpp"
#if GENERATIVEQC_HAS_CUDA
#include "dft/cosx_ks_model.hpp"
#include "dft/cosx_scf.hpp"
#endif
#include "dft/grid.hpp"
#include "dft/nonlocal_correlation/vv10_integration.hpp"
#include "dft/nonlocal_correlation/vv10_runtime.hpp"
#include "dft/semilocal_family.hpp"
#include "dft/xc.hpp"
#include "integrals/external_electrostatics.hpp"
#include "runtime/df_progress_trace.hpp"
#include "runtime/resource_usage.hpp"
#include "runtime/web_job_progress.hpp"
#include "runtime/web_solvation_hook.hpp"
#include "scf/fock_prepared.hpp"
#include "scf/initial_guess/density.hpp"
#include "scf/mean_field.hpp"
#include "scf/reference/mean_field.hpp"
#include "scf/solver/cpu_target_eigen.hpp"
#include "scf/solver/diis.hpp"
#include "scf/solver/orbital_preview.hpp"
#include "scf/solver/proposal_control.hpp"
#include "scf/solver/root_following.hpp"
#include "scf/solver/spin_squared.hpp"
#include "solver/self_consistent.hpp"
#include "tensor/cpu_linalg.hpp"
#include "xc_cpu_generated.hpp"

namespace generativeqc::scf {
namespace {
using namespace reference;

bool resolve_fp32_xc_proposal_allowed_uks(std::size_t n, const ScfOptions& options) {
  if (options.strict_initial_density || runtime::cpu_resource_observation.active) return false;
  if (!std::isfinite(options.density_tolerance) || !std::isfinite(options.energy_tolerance) ||
      options.density_tolerance > 1.0e-5 || options.energy_tolerance > 1.0e-5)
    return false;
  if (const char* env = std::getenv("GENERATIVEQC_CPU_XC_FP32_PROPOSAL")) {
    if (std::strcmp(env, "0") == 0) return false;
    if (std::strcmp(env, "1") == 0) return n >= 32;
  }
  return n >= 48;
}

struct SpinEvaluation {
  FockMatrices fock;
  dft::EnergyComponents components;
  CoulombExchangeWork coulomb_exchange_work{};
};

struct SpinXcEvaluator {
  using Direct = dft::SpinXcIntegral (*)(const dft::AoBasis&, const dft::MolecularGrid&,
                                         const Matrix&, const Matrix&, std::size_t, double, double);
  Direct direct{};
  const dft::SemilocalPointProgram* program{};
  const dft::SemilocalFamilyMetadata* metadata{};

  SpinXcEvaluator(Direct value) : direct(value) {}
  SpinXcEvaluator(Direct value, dft::SemilocalFamily family)
      : direct(value), metadata(&dft::semilocal_family_metadata(family)) {}
  SpinXcEvaluator(const dft::SemilocalPointProgram& value) : program(&value) {}

  [[nodiscard]] unsigned ao_order() const noexcept {
    if (program) return program->ingredient_mask == 1U ? 0U : 1U;
    return metadata && !metadata->requires_gradient ? 0U : 1U;
  }

  [[nodiscard]] std::uint32_t domain_version() const noexcept {
    if (program) return program->domain_version;
    return metadata ? metadata->domain_version : 1U;
  }

  dft::SpinXcIntegral operator()(const dft::AoBasis& basis, const dft::MolecularGrid& grid,
                                 const Matrix& alpha, const Matrix& beta, std::size_t tile,
                                 double exchange_scale, double correlation_scale) const {
    if (program) {
      if (exchange_scale != 1.0 || correlation_scale != 1.0)
        throw std::invalid_argument("generic semilocal UKS does not accept legacy XC scaling");
      return dft::integrate_semilocal_uks(basis, grid, alpha, beta, *program, tile);
    }
    if (!direct) throw std::logic_error("UKS XC evaluator is empty");
    return direct(basis, grid, alpha, beta, tile, exchange_scale, correlation_scale);
  }
};

dft::SpinXcIntegral evaluate_lda_xc_uks(const dft::AoBasis& basis, const dft::MolecularGrid& grid,
                                        const Matrix& alpha, const Matrix& beta, std::size_t tile,
                                        double exchange_scale, double correlation_scale) {
  if (exchange_scale != 1.0 || correlation_scale != 1.0)
    throw std::invalid_argument("scaled LDA UKS is not qualified");
  return dft::integrate_lda_xc_pw_uks(basis, grid, alpha, beta, tile);
}

dft::SpinXcIntegral evaluate_pbe_xc_uks(const dft::AoBasis& basis, const dft::MolecularGrid& grid,
                                        const Matrix& alpha, const Matrix& beta, std::size_t tile,
                                        double exchange_scale, double correlation_scale) {
  return dft::integrate_pbe_uks_scaled(basis, grid, alpha, beta, tile, exchange_scale,
                                       correlation_scale);
}

dft::SpinXcIntegral evaluate_r2scan_xc_uks(const dft::AoBasis& basis,
                                           const dft::MolecularGrid& grid, const Matrix& alpha,
                                           const Matrix& beta, std::size_t tile,
                                           double exchange_scale, double correlation_scale) {
  if (exchange_scale != 1.0 || correlation_scale != 1.0)
    throw std::invalid_argument("scaled r2SCAN UKS is not qualified");
  return dft::integrate_r2scan_uks(basis, grid, alpha, beta, tile);
}

dft::SpinXcIntegral evaluate_b3lyp_xc_uks(const dft::AoBasis& basis, const dft::MolecularGrid& grid,
                                          const Matrix& alpha, const Matrix& beta, std::size_t tile,
                                          double exchange_scale, double correlation_scale) {
  if (exchange_scale != 1.0 || correlation_scale != 1.0)
    throw std::invalid_argument("scaled B3LYP UKS is not qualified");
  return dft::integrate_b3lyp_uks(basis, grid, alpha, beta, tile);
}

dft::SpinXcIntegral evaluate_wb97mv_xc_uks(const dft::AoBasis& basis,
                                           const dft::MolecularGrid& grid, const Matrix& alpha,
                                           const Matrix& beta, std::size_t tile,
                                           double exchange_scale, double correlation_scale) {
  if (exchange_scale != 1.0 || correlation_scale != 1.0)
    throw std::invalid_argument("scaled WB97M-V semilocal execution is not qualified");
  return dft::integrate_wb97mv_uks(basis, grid, alpha, beta, tile);
}

dft::SpinXcIntegral evaluate_gqc_rxn3c_xc_uks(const dft::AoBasis& basis,
                                              const dft::MolecularGrid& grid, const Matrix& alpha,
                                              const Matrix& beta, std::size_t tile,
                                              double exchange_scale, double correlation_scale) {
  if (exchange_scale != 1.0 || correlation_scale != 1.0)
    throw std::invalid_argument("scaled GQC-Rxn-3c semilocal execution is not qualified");
  return dft::integrate_gqc_rxn3c_uks(basis, grid, alpha, beta, tile);
}

dft::SpinXcIntegral evaluate_cam_b3lyp_xc_uks(const dft::AoBasis& basis,
                                              const dft::MolecularGrid& grid, const Matrix& alpha,
                                              const Matrix& beta, std::size_t tile,
                                              double exchange_scale, double correlation_scale) {
  if (exchange_scale != 1.0 || correlation_scale != 1.0)
    throw std::invalid_argument("scaled CAM-B3LYP UKS is not qualified");
  return dft::integrate_cam_b3lyp_uks(basis, grid, alpha, beta, tile);
}

/** The physical operator is independent of extrapolation and occupations.
 * The common Fock plans own J/K dispatch; RSH adds a structurally separate
 * long-range exchange correction without changing proposal semantics. */
template <class PrimaryPlan>
SpinEvaluation evaluate(PrimaryPlan& plan, const PreparedFockPlan* long_range_correction,
                        const dft::AoBasis& basis, const dft::MolecularGrid& grid,
                        const Matrix& alpha, const Matrix& beta, SpinXcEvaluator evaluate_xc,
                        const ScfOptions& options, dft::nlc::Vv10Plan* nonlocal_correlation,
                        dft::nlc::Vv10DensityDomain nonlocal_domain) {
  runtime::df_progress::Scope trace("uks_physical_evaluation");
  const auto& ints = plan.one_electron();
  const auto jk = [&] {
    runtime::df_progress::Scope build_trace("uks_primary_jk");
    return plan.build(alpha, beta);
  }();
  SpinEvaluation out;
  out.coulomb_exchange_work = jk.coulomb_exchange_work;
  out.fock = assemble_fock(plan.strategy(), ints.hcore, jk);
  const auto primary_energy = contract_fock_energy_components(plan.strategy(), jk, alpha, beta);
  double exact_exchange = primary_energy.exchange;
  if (long_range_correction) {
    const auto correction_jk = long_range_correction->build(alpha, beta);
    out.coulomb_exchange_work.add(correction_jk.coulomb_exchange_work);
    const auto& correction_strategy = long_range_correction->strategy();
    if (correction_jk.exchange_alpha.size() != out.fock.alpha.size() ||
        correction_jk.exchange_beta.size() != out.fock.beta.size())
      throw std::runtime_error(
          "RSH spin correction exchange dimensions do not match the Fock matrix");
    for (std::size_t i = 0; i < alpha.size(); ++i) {
      out.fock.alpha[i] +=
          correction_strategy.spec.exchange.coefficient * correction_jk.exchange_alpha[i];
      out.fock.beta[i] +=
          correction_strategy.spec.exchange.coefficient * correction_jk.exchange_beta[i];
    }
    exact_exchange +=
        contract_fock_energy_components(correction_strategy, correction_jk, alpha, beta).exchange;
  }
  const auto xc = [&] {
    runtime::df_progress::Scope xc_trace("uks_semilocal_xc");
    xc_trace.number("grid_points", grid.point_count());
    xc_trace.number("tile_points", options.xc_tile_points);
    return evaluate_xc(basis, grid, alpha, beta, options.xc_tile_points,
                       options.semilocal_exchange_scale, options.semilocal_correlation_scale);
  }();
  dft::nlc::SpinVv10Integral nonlocal;
  if (nonlocal_correlation)
    nonlocal = dft::nlc::integrate_vv10_uks(
        basis, options.nonlocal_grid ? *options.nonlocal_grid : grid, alpha, beta,
        *nonlocal_correlation, options.xc_tile_points, nonlocal_domain);
  if (xc.potential[0].size() != out.fock.alpha.size() ||
      xc.potential[1].size() != out.fock.beta.size() ||
      (nonlocal_correlation && (nonlocal.potential[0].size() != out.fock.alpha.size() ||
                                nonlocal.potential[1].size() != out.fock.beta.size())))
    throw std::runtime_error("UKS XC potential dimensions do not match the Fock matrix");
  for (std::size_t i = 0; i < alpha.size(); ++i) {
    out.fock.alpha[i] += xc.potential[0][i];
    out.fock.beta[i] += xc.potential[1][i];
    if (nonlocal_correlation) {
      out.fock.alpha[i] += nonlocal.potential[0][i];
      out.fock.beta[i] += nonlocal.potential[1][i];
    }
  }
  double cpcm_energy = 0.0;
#ifdef __EMSCRIPTEN__
  if (runtime::web_solvation::active_ao()) {
    Matrix total_density(alpha.size());
    for (std::size_t i = 0; i < alpha.size(); ++i) total_density[i] = alpha[i] + beta[i];
    Matrix v_cpcm(alpha.size(), 0.0);
    double cpcm_nuc_energy = 0.0;
    runtime::web_solvation::evaluate_ao(total_density.data(), ints.nbf, v_cpcm.data(), cpcm_energy,
                                        cpcm_nuc_energy);
    for (std::size_t i = 0; i < alpha.size(); ++i) {
      out.fock.alpha[i] += v_cpcm[i];
      out.fock.beta[i] += v_cpcm[i];
    }
  }
#endif
  double periodic_energy = 0.0;
  if (plan.system().external_electrostatics.has_periodic_mulliken()) {
    Matrix total_density(alpha.size());
    for (std::size_t i = 0; i < alpha.size(); ++i) total_density[i] = alpha[i] + beta[i];
    const auto per = integrals::evaluate_periodic_mulliken(
        plan.system(), total_density, ints.overlap, out.fock.alpha, out.fock.beta);
    periodic_energy = per.energy;
  }
  if (nonlocal_correlation)
    runtime::sample_cpu_capacity(runtime::add_capacity(
        nonlocal.owned_numeric_bytes, runtime::vector_capacities(out.fock.alpha, out.fock.beta)));
  out.components = {ints.nuclear_repulsion + cpcm_energy + periodic_energy,
                    dot(alpha, ints.hcore) + dot(beta, ints.hcore), primary_energy.coulomb,
                    xc.energy + (nonlocal_correlation ? nonlocal.energy : 0.0), exact_exchange};
  if (!std::isfinite(out.components.total())) throw std::runtime_error("nonfinite UKS energy");
  return out;
}
/** A virtual-space level shift stabilizes an integer-occupation proposal in
 * a stationary spin-flip cycle. In the AO metric the virtual projector is
 * S-SDS for a unit-occupation spin density. Only the proposal is shifted;
 * energies and commutators always use the unshifted physical operator. */
EigenResult stabilized_uks_orbitals(Matrix fock, const Matrix& density, const Matrix& overlap,
                                    const Matrix& orthogonalizer, std::size_t n) {
  Matrix occupied(n * n);
  if (n >= 16) {
    const tensor::CpuLinalgPlan plan{tensor::CpuLinalgProvider::automatic,
                                     tensor::CpuLinalgThreadOwnership::task_parallel, 1};
    Matrix tmp(n * n);
    tensor::cpu_gemm('N', 'N', n, n, n, overlap.data(), density.data(), tmp.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', n, n, n, tmp.data(), overlap.data(), occupied.data(), 1.0, 0.0,
                     plan);
  } else {
    occupied = multiply(multiply(overlap, density, n), overlap, n);
  }
  constexpr double shift = 0.1;  // Hartree; numerical occupation stabilization.
  for (std::size_t i = 0; i < fock.size(); ++i) fock[i] += shift * (overlap[i] - occupied[i]);
  return n >= 16 ? solver::cpu_preliminary_eigen(fock, &overlap, &orthogonalizer, n)
                 : generalized_eigen(fock, orthogonalizer, n);
}

}  // namespace

template <class PrimaryPlan>
ScfResult run_uks_impl(
    PrimaryPlan& plan, const PreparedFockPlan* long_range_correction, const dft::AoBasis& basis,
    const dft::MolecularGrid& grid, const ScfOptions& options, SpinXcEvaluator evaluate_xc,
    const char* method_name, const std::vector<double>* initial_density,
    dft::nlc::Vv10Plan* nonlocal_correlation,
    dft::nlc::Vv10DensityDomain nonlocal_domain = dft::nlc::Vv10DensityDomain::StrictPositive) {
  using namespace reference;
  runtime::df_progress::Scope trace("uks_scf");
  runtime::df_progress::number("basis_dimension", basis.nao);
  runtime::df_progress::number("grid_points", grid.point_count());
  const auto& strategy = plan.strategy();
  validate_resolved_fock_build(strategy);
  if (options.compute_forces)
    throw std::invalid_argument(std::string(method_name) + " UKS forces are not implemented");
  const bool ordinary_primary =
      strategy.backend == FockBackend::Cpu &&
      (!strategy.spec.exchange.present ||
       (strategy.spec.exchange.op == FockOperator::FullRange &&
        (strategy.spec.exchange.approximation == FockApproximation::Exact ||
         strategy.spec.exchange.approximation == FockApproximation::DensityFitted)));
  const bool cosx_primary =
      strategy.backend == FockBackend::Cuda && strategy.spec.exchange.present &&
      strategy.spec.exchange.op == FockOperator::FullRange && strategy.spec.exchange.omega == 0.0 &&
      strategy.spec.exchange.approximation == FockApproximation::SeminumericalCosx;
  if (strategy.spec.spin != FockSpin::Unrestricted ||
      (strategy.spec.derivative_order != 0 &&
       !(cosx_primary && strategy.spec.derivative_order == 1)) ||
      !strategy.spec.coulomb.present || strategy.spec.coulomb.coefficient != 1.0 ||
      (!ordinary_primary && !cosx_primary))
    throw std::invalid_argument(
        "UKS requires a CPU exact/DF or explicit CUDA COSX full-range J/K Fock strategy");
  if (long_range_correction) {
    const auto& correction = long_range_correction->strategy();
    validate_resolved_fock_build(correction);
    const bool primary_exchange =
        strategy.spec.exchange.present &&
        (strategy.spec.exchange.approximation == FockApproximation::Exact ||
         strategy.spec.exchange.approximation == FockApproximation::DensityFitted) &&
        strategy.spec.exchange.op == FockOperator::FullRange && strategy.spec.exchange.omega == 0.0;
    const bool correction_exchange =
        correction.backend == FockBackend::Cpu && correction.spec.spin == FockSpin::Unrestricted &&
        correction.spec.derivative_order == 0 && !correction.spec.coulomb.present &&
        correction.spec.exchange.present &&
        (correction.spec.exchange.approximation == FockApproximation::Exact ||
         (correction.spec.exchange.approximation == FockApproximation::DensityFitted &&
          strategy.spec.exchange.approximation == FockApproximation::DensityFitted)) &&
        correction.spec.exchange.op == FockOperator::LongRange;
    const bool no_short_range = !strategy.spec.exchange.present &&
                                strategy.backend == FockBackend::Cpu &&
                                correction.spec.exchange.approximation == FockApproximation::Exact;
    if ((!primary_exchange && !no_short_range) || !correction_exchange)
      throw std::invalid_argument("RSH UKS requires a matched primary and LR owner");
  }
  if (options.xc_density_route != dft::XcDensityRoute::DensityMatrix)
    throw std::invalid_argument("UKS occupied-factor XC has not been implemented");
  const auto& system = plan.system();
  const auto& ints = plan.one_electron();
  const std::size_t n = ints.nbf;
  if (basis.nao != n || basis.natom != system.atoms.size() || grid.point_count() == 0)
    throw std::invalid_argument("UKS grid/basis binding is inconsistent");
  // The source already owns its auxiliary basis. Comparing against a null
  // auxiliary request would incorrectly replace it with the orbital basis.
  if (!plan.matches_system(grid.system()) || basis.packed != dft::AoBasis(system).packed)
    throw std::invalid_argument("UKS refuses a stale geometry, basis, charge or spin binding");
  if (long_range_correction && (!long_range_correction->matches_system(system) ||
                                long_range_correction->one_electron().nbf != ints.nbf))
    throw std::invalid_argument("RSH correction refuses a stale or incompatible source binding");
  const auto [na, nb] = initial_guess::spin_occupations(system);
  if (na > n || nb > n || system.electron_count <= 0)
    throw std::invalid_argument("UKS occupations exceed the orbital space");
  const Matrix x = n >= 16 ? solver::cpu_symmetric_orthogonalizer(ints.overlap, n)
                           : symmetric_orthogonalizer(ints.overlap, n);
  std::optional<EigenResult> initial_alpha, initial_beta;
  auto [alpha, beta] = initial_guess::prepare_initial_uhf_density(
      ints, x, na, nb, initial_density, initial_alpha, initial_beta,
      initial_guess::InitialOrbitalRequest::ColdDensityOnly,
      n >= 16 ? initial_guess::EigenOperation(solver::cpu_preliminary_eigen)
              : initial_guess::EigenOperation{});
  const auto solve_eigen = [&](const Matrix& fock) {
    return n >= 16 ? solver::cpu_preliminary_eigen(fock, &ints.overlap, &x, n)
                   : generalized_eigen(fock, x, n);
  };
  const auto compute_residual = [&](const Matrix& fock, const Matrix& density) {
    return n >= 16 ? solver::cpu_commutator_residual(fock, density, ints.overlap, n)
                   : commutator_residual(fock, density, ints.overlap, n);
  };
  // Warm seeds omit the unused core solve; each spin obtains its first frame
  // from the physical target Fock before the proposal consumes its orbitals.
  EigenResult ca = std::move(initial_alpha).value_or(EigenResult{});
  EigenResult cb = std::move(initial_beta).value_or(EigenResult{});
  if (options.strict_initial_density && initial_density) {
    solver::validate_seed(ints.overlap, *initial_density, n,
                          {static_cast<unsigned>(na), static_cast<unsigned>(nb)}, 1.0);
    std::tie(alpha, beta) = split_spin_matrices(*initial_density, n * n);
  }
  solver::Diis diis(options.diis_history, true);
  ScfResult result;
  result.dft_diagnostic.coulomb_exchange_work = CoulombExchangeWork::empty();
  result.initial_density_used = initial_density != nullptr;
  auto& diagnostic = result.dft_diagnostic;
  diagnostic.occupations = {na, nb};
  diagnostic.grid_points = grid.point_count();
  diagnostic.tile_points = std::min(options.xc_tile_points, grid.point_count());
  diagnostic.ao_order = evaluate_xc.ao_order();
  diagnostic.scf_domain_version = evaluate_xc.domain_version();
  const double residual_gate = std::min(1.0e-9, options.density_tolerance);
  constexpr double kFp32XcPolishSwitchThreshold = 5.0e-5;
  const bool fp32_xc_allowed = resolve_fp32_xc_proposal_allowed_uks(n, options);
  bool fp32_xc_latched_off = !fp32_xc_allowed;
  bool fp32_xc_proposal_active = fp32_xc_allowed && (initial_density == nullptr);
  bool fp32_warm_probe_pending = fp32_xc_allowed && (initial_density != nullptr);
  bool stabilize_occupations = false;
  solver::OpenShellRootFollowing root_following;
  const auto root_orbitals = [&](const Matrix& fock, const Matrix& density, std::size_t occupied) {
    auto frame = solve_eigen(fock);
    return root_following.active()
               ? solver::follow_occupied_root(std::move(frame), density, ints.overlap, occupied)
               : std::move(frame);
  };

  struct UksState {
    Matrix alpha;
    Matrix beta;
  };
  struct UksLoopEvaluation {
    FockMatrices physical_fock;
    Matrix alpha_residual;
    Matrix beta_residual;
    Matrix effective_alpha;
    Matrix effective_beta;
    Matrix next_alpha;
    Matrix next_beta;
    dft::EnergyComponents components;
    double energy{};
    double state_rms{};
    double residual_rms{};
    double joined_density_rms{};
    double joined_residual_rms{};
    double alpha_electrons{};
    double beta_electrons{};
    bool stabilized{};
    bool canonical_density_converged = true;
    double frontier_gap{};
  };

  unsigned used_iterations = 0;
  while (used_iterations < options.max_iterations) {
    const unsigned remaining_iterations = options.max_iterations - used_iterations;
    const ::generativeqc::solver::SelfConsistentPolicy policy{
        remaining_iterations, options.energy_tolerance, options.density_tolerance, residual_gate,
        true};
    auto outcome = ::generativeqc::solver::run_self_consistent(
        UksState{std::move(alpha), std::move(beta)}, policy,
        [&](const UksState& state, unsigned) {
          const bool shifted = stabilize_occupations;
          const bool use_fp32_now = fp32_xc_proposal_active && !fp32_xc_latched_off;
          auto physical = [&] {
            dft::ScopedXcFp32Proposal fp32_xc_scope(use_fp32_now);
            return evaluate(plan, long_range_correction, basis, grid, state.alpha, state.beta,
                            evaluate_xc, options, nonlocal_correlation, nonlocal_domain);
          }();
          ++result.fock_builds;
          diagnostic.coulomb_exchange_work.add(physical.coulomb_exchange_work);
          Matrix ra = compute_residual(physical.fock.alpha, state.alpha);
          Matrix rb = compute_residual(physical.fock.beta, state.beta);
          const double residual_a = residual_rms(ra), residual_b = residual_rms(rb);
          auto effective =
              split_spin_matrices(diis.update(concatenate(physical.fock.alpha, physical.fock.beta),
                                              concatenate(ra, rb)),
                                  n * n);
          ca = shifted ? stabilized_uks_orbitals(effective.first, state.alpha, ints.overlap, x, n)
                       : root_orbitals(effective.first, state.alpha, na);
          cb = shifted ? stabilized_uks_orbitals(effective.second, state.beta, ints.overlap, x, n)
                       : root_orbitals(effective.second, state.beta, nb);
          const double frontier_gap =
              std::min(na && na < n ? ca.values[na] - ca.values[na - 1]
                                    : std::numeric_limits<double>::infinity(),
                       nb && nb < n ? cb.values[nb] - cb.values[nb - 1]
                                    : std::numeric_limits<double>::infinity());
          Matrix next_a = density_from_orbitals(ca.vectors, n, na, 1.0);
          Matrix next_b = density_from_orbitals(cb.vectors, n, nb, 1.0);
          const double change_a = density_rms(next_a, state.alpha);
          const double change_b = density_rms(next_b, state.beta);
          if (!fp32_xc_latched_off) {
            const double max_res = std::max(residual_a, residual_b);
            const double max_chg = std::max(change_a, change_b);
            if (fp32_warm_probe_pending) {
              fp32_warm_probe_pending = false;
              if (!std::isfinite(max_res) || !std::isfinite(max_chg) ||
                  max_res <= kFp32XcPolishSwitchThreshold ||
                  max_chg <= kFp32XcPolishSwitchThreshold) {
                fp32_xc_latched_off = true;
                fp32_xc_proposal_active = false;
              } else {
                fp32_xc_proposal_active = true;
              }
            } else if (use_fp32_now && (!std::isfinite(max_res) || !std::isfinite(max_chg) ||
                                        max_res <= kFp32XcPolishSwitchThreshold ||
                                        (max_chg <= kFp32XcPolishSwitchThreshold &&
                                         max_res <= 5.0 * kFp32XcPolishSwitchThreshold))) {
              fp32_xc_latched_off = true;
              fp32_xc_proposal_active = false;
            }
          }
          // Fail-closed: an FP32-proposal XC iteration is never eligible to
          // declare canonical convergence (exact FP64 polish must follow).
          bool canonical_density_converged = !use_fp32_now;
          if (!use_fp32_now && ordinary_primary &&
              (evaluate_xc.program || options.certify_ks_export) &&
              std::max(change_a, change_b) < options.density_tolerance &&
              std::max(residual_a, residual_b) < residual_gate) {
            // Certify the current DIIS state before leaving its stable iteration.
            // A tiny physical residual need not make undamped F[D] iteration
            // contractive, especially for kinetic-energy-density functionals.
            const auto canonical_a = root_orbitals(physical.fock.alpha, state.alpha, na);
            const auto canonical_b = root_orbitals(physical.fock.beta, state.beta, nb);
            const Matrix projected_a = density_from_orbitals(canonical_a.vectors, n, na, 1.0);
            const Matrix projected_b = density_from_orbitals(canonical_b.vectors, n, nb, 1.0);
            runtime::sample_cpu_capacity(runtime::add_capacity(
                runtime::add_capacity(
                    runtime::add_capacity(plan.cpu_observation_capacity(),
                                          long_range_correction
                                              ? long_range_correction->cpu_observation_capacity()
                                              : 0),
                    diis.numeric_capacity()),
                runtime::vector_capacities(
                    basis.packed, grid.points(), grid.weights(), grid.owners(), x, state.alpha,
                    state.beta, ca.values, ca.vectors, cb.values, cb.vectors, physical.fock.alpha,
                    physical.fock.beta, ra, rb, effective.first, effective.second, next_a, next_b,
                    canonical_a.values, canonical_a.vectors, canonical_b.values,
                    canonical_b.vectors, projected_a, projected_b, diagnostic.history)));
            double maximum_change = 0.0;
            for (std::size_t index = 0; index < state.alpha.size(); ++index) {
              (void)core::update_finite_max_abs(maximum_change,
                                                projected_a[index] - state.alpha[index]);
              (void)core::update_finite_max_abs(maximum_change,
                                                projected_b[index] - state.beta[index]);
            }
            const double canonical_tolerance = options.certify_ks_export
                                                   ? residual_gate
                                                   : std::min(1.0e-8, options.density_tolerance);
            canonical_density_converged =
                std::max(density_rms(projected_a, state.alpha),
                         density_rms(projected_b, state.beta)) < canonical_tolerance &&
                maximum_change <= canonical_tolerance;
          }
          return UksLoopEvaluation{std::move(physical.fock),
                                   std::move(ra),
                                   std::move(rb),
                                   std::move(effective.first),
                                   std::move(effective.second),
                                   std::move(next_a),
                                   std::move(next_b),
                                   physical.components,
                                   physical.components.total(),
                                   std::max(change_a, change_b),
                                   std::max(residual_a, residual_b),
                                   std::hypot(change_a, change_b) / std::sqrt(2.0),
                                   std::hypot(residual_a, residual_b) / std::sqrt(2.0),
                                   dot(state.alpha, ints.overlap),
                                   dot(state.beta, ints.overlap),
                                   shifted || root_following.active(),
                                   canonical_density_converged,
                                   frontier_gap};
        },
        [&](UksState& state, UksLoopEvaluation evaluation,
            const ::generativeqc::solver::SelfConsistentProgress& progress) {
          runtime::sample_cpu_capacity(runtime::add_capacity(
              runtime::add_capacity(
                  runtime::add_capacity(plan.cpu_observation_capacity(),
                                        long_range_correction
                                            ? long_range_correction->cpu_observation_capacity()
                                            : 0),
                  diis.numeric_capacity()),
              runtime::vector_capacities(basis.packed, grid.points(), grid.weights(), grid.owners(),
                                         x, state.alpha, state.beta, ca.values, ca.vectors,
                                         cb.values, cb.vectors, evaluation.physical_fock.alpha,
                                         evaluation.physical_fock.beta, evaluation.alpha_residual,
                                         evaluation.beta_residual, evaluation.effective_alpha,
                                         evaluation.effective_beta, evaluation.next_alpha,
                                         evaluation.next_beta, diagnostic.history)));

          // Preserve #305's occupation-cycle policy: only subsequent proposals
          // are shifted, while every physical convergence gate remains unshifted.
          if (!progress.converged && !root_following.active() && progress.iteration > 1 &&
              progress.energy_change < options.energy_tolerance &&
              progress.residual_rms < residual_gate &&
              progress.state_rms >= options.density_tolerance)
            stabilize_occupations = true;

          if (!stabilize_occupations && !progress.converged &&
              root_following.observe(
                  used_iterations + progress.iteration,
                  result.initial_density_used && used_iterations == 0 && progress.iteration == 1,
                  progress.residual_rms < residual_gate, evaluation.frontier_gap,
                  progress.state_rms, progress.residual_rms)) {
            diis.clear();
            return UksState{std::move(state.alpha), std::move(state.beta)};
          }

          // UKS convergence certifies the CURRENT physical state. The DIIS/level-
          // shifted proposal is only a check and must never replace that state.
          if (progress.converged || progress.iteration == remaining_iterations)
            return UksState{std::move(state.alpha), std::move(state.beta)};
          return UksState{std::move(evaluation.next_alpha), std::move(evaluation.next_beta)};
        },
        [&](const ::generativeqc::solver::SelfConsistentProgress& progress,
            const UksLoopEvaluation& evaluation) {
          result.energy = progress.energy;
          result.iterations = used_iterations + progress.iteration;
          runtime::web_job_progress::report(runtime::web_job_progress::Phase::ScfIteration,
                                            result.iterations);
          result.energy_change = progress.energy_change;
          result.density_rms = evaluation.joined_density_rms;
          diagnostic.physical_residual = progress.residual_rms;
          result.physical_residual_rms = evaluation.joined_residual_rms;
          diagnostic.components = evaluation.components;
          diagnostic.electrons = {evaluation.alpha_electrons, evaluation.beta_electrons};
          diagnostic.density_change = progress.state_rms;
          // A restarted stage has no preceding within-stage energy. Match the
          // existing RKS unavailable-baseline marker without changing arithmetic.
          const bool unavailable_stage_baseline = progress.iteration == 1 && used_iterations > 0 &&
                                                  std::isinf(progress.energy_change) &&
                                                  progress.energy_change > 0.0;
          const double history_energy_change =
              unavailable_stage_baseline ? -1.0 : progress.energy_change;
          diagnostic.history.push_back({used_iterations + progress.iteration, evaluation.components,
                                        history_energy_change, progress.state_rms,
                                        progress.residual_rms, diagnostic.electrons,
                                        evaluation.stabilized});
          runtime::df_progress::number("completed_iteration", result.iterations);
          runtime::df_progress::number("completed_fock_builds", result.fock_builds);
        },
        [&](const ::generativeqc::solver::SelfConsistentProgress&,
            const UksLoopEvaluation& evaluation) {
          // Keep DIIS active until the CURRENT physical state also meets the
          // maximum-entry gate required by the bounded final closure.
          return evaluation.canonical_density_converged &&
                 (strategy.backend != FockBackend::Cpu ||
                  std::max(residual_max_abs(evaluation.alpha_residual),
                           residual_max_abs(evaluation.beta_residual)) <=
                      std::min(1.0e-8, options.density_tolerance));
        });
    alpha = std::move(outcome.state.alpha);
    beta = std::move(outcome.state.beta);
    used_iterations += outcome.progress.iteration;
    result.converged = outcome.converged;

    if (!result.converged) {
      result.density = concatenate(alpha, beta);
      runtime::df_progress::number("terminal_iterations", result.iterations);
      runtime::df_progress::number("terminal_fock_builds", result.fock_builds);
      runtime::df_progress::number("terminal_converged", result.converged);
      return result;
    }

    // Close the successful UKS state on the actual unshifted physical operator.
    // DIIS/stabilized proposal orbitals are only a convergence device and must
    // never become the derivative-state proof. A small bounded fixed-point
    // correction mirrors the shared final-state policy without another SCF loop.
    // Closure builds must always run in strict FP64 even if an outer caller
    // entered run_pbe_uks under ScopedXcFp32Proposal(true).
    auto final = [&] {
      dft::ScopedXcFp32Proposal fp32_closure_scope(false);
      return evaluate(plan, long_range_correction, basis, grid, alpha, beta, evaluate_xc, options,
                      nonlocal_correlation, nonlocal_domain);
    }();
    ++result.fock_builds;
    diagnostic.coulomb_exchange_work.add(final.coulomb_exchange_work);
    double previous_physical_energy = result.energy;
    result.converged = false;
    constexpr unsigned maximum_final_corrections = 4;
    for (unsigned correction = 0; correction < maximum_final_corrections; ++correction) {
      // A degenerate occupied/virtual boundary must retain the already qualified
      // occupation choice. Only the proposal is shifted; next remains F[D].
      ca = stabilize_occupations
               ? stabilized_uks_orbitals(final.fock.alpha, alpha, ints.overlap, x, n)
               : root_orbitals(final.fock.alpha, alpha, na);
      cb = stabilize_occupations
               ? stabilized_uks_orbitals(final.fock.beta, beta, ints.overlap, x, n)
               : root_orbitals(final.fock.beta, beta, nb);
      Matrix projected_a = density_from_orbitals(ca.vectors, n, na, 1.0);
      Matrix projected_b = density_from_orbitals(cb.vectors, n, nb, 1.0);
      const double change_a = density_rms(projected_a, alpha);
      const double change_b = density_rms(projected_b, beta);
      const double density_change = std::max(change_a, change_b);
      result.density_rms = std::hypot(change_a, change_b) / std::sqrt(2.0);
      auto next = [&] {
        dft::ScopedXcFp32Proposal fp32_closure_scope(false);
        return evaluate(plan, long_range_correction, basis, grid, projected_a, projected_b,
                        evaluate_xc, options, nonlocal_correlation, nonlocal_domain);
      }();
      ++result.fock_builds;
      diagnostic.coulomb_exchange_work.add(next.coulomb_exchange_work);
      Matrix ra = compute_residual(next.fock.alpha, projected_a);
      Matrix rb = compute_residual(next.fock.beta, projected_b);
      runtime::sample_cpu_capacity(runtime::add_capacity(
          runtime::add_capacity(
              runtime::add_capacity(
                  plan.cpu_observation_capacity(),
                  long_range_correction ? long_range_correction->cpu_observation_capacity() : 0),
              diis.numeric_capacity()),
          runtime::vector_capacities(
              basis.packed, grid.points(), grid.weights(), grid.owners(), x, alpha, beta, ca.values,
              ca.vectors, cb.values, cb.vectors, final.fock.alpha, final.fock.beta, next.fock.alpha,
              next.fock.beta, projected_a, projected_b, ra, rb, diagnostic.history)));
      // Keep beneficial physical polishing (including nonlocal force states),
      // but do not replace a certified DIIS state with a less stationary trial.
      // Rejected trial work still belongs in the endpoint's semantic counters.
      if (ordinary_primary && (evaluate_xc.program || options.certify_ks_export) &&
          std::max(residual_rms(ra), residual_rms(rb)) > diagnostic.physical_residual) {
        next = std::move(final);
        ra = compute_residual(next.fock.alpha, alpha);
        rb = compute_residual(next.fock.beta, beta);
      } else {
        alpha = std::move(projected_a);
        beta = std::move(projected_b);
      }
      const double residual_a = residual_rms(ra), residual_b = residual_rms(rb);
      diagnostic.physical_residual = std::max(residual_a, residual_b);
      result.physical_residual_rms = std::hypot(residual_a, residual_b) / std::sqrt(2.0);
      diagnostic.components = next.components;
      diagnostic.electrons = {dot(alpha, ints.overlap), dot(beta, ints.overlap)};
      diagnostic.density_change = density_change;
      result.energy = next.components.total();
      result.energy_change = std::abs(result.energy - previous_physical_energy);
      final = std::move(next);
      if (result.energy_change < options.energy_tolerance &&
          density_change < options.density_tolerance &&
          diagnostic.physical_residual < residual_gate &&
          (strategy.backend != FockBackend::Cpu ||
           std::max(residual_max_abs(ra), residual_max_abs(rb)) <=
               std::min(1.0e-8, options.density_tolerance))) {
        result.converged = true;
        // Keeping F[D] alone must not change the stabilized-occupation root.
        // Export owners explicitly request this stronger unshifted certificate,
        // even when the ordinary SCF proposal used occupation stabilization.
        if (evaluate_xc.program || options.certify_ks_export) {
          // The physical export reconstructs occupations from the final F[D].
          // A small commutator alone does not certify that last projector.
          ca = root_orbitals(final.fock.alpha, alpha, na);
          cb = root_orbitals(final.fock.beta, beta, nb);
          projected_a = density_from_orbitals(ca.vectors, n, na, 1.0);
          projected_b = density_from_orbitals(cb.vectors, n, nb, 1.0);
          const double canonical_a = density_rms(projected_a, alpha);
          const double canonical_b = density_rms(projected_b, beta);
          const double canonical_tolerance = options.certify_ks_export
                                                 ? residual_gate
                                                 : std::min(1.0e-8, options.density_tolerance);
          double maximum_change = 0.0;
          for (std::size_t index = 0; index < alpha.size(); ++index) {
            (void)core::update_finite_max_abs(maximum_change, projected_a[index] - alpha[index]);
            (void)core::update_finite_max_abs(maximum_change, projected_b[index] - beta[index]);
          }
          if (ints.overlap.size() == n * n && x.size() == n * n) {
            // Certify canonical density error in the S^{1/2}-orthonormal metric
            // for all basis sizes (including n < 16) so small bases with
            // lambda_max(S) > 1 cannot pass AO max-abs yet fail stationary export.
            Matrix root(n * n, 0.0);
            const tensor::CpuLinalgPlan plan{tensor::CpuLinalgProvider::automatic,
                                             tensor::CpuLinalgThreadOwnership::task_parallel, 1};
            tensor::cpu_gemm('N', 'N', n, n, n, ints.overlap.data(), x.data(), root.data(), 1.0,
                             0.0, plan);
            auto orthonormal_max = [&](const Matrix& a, const Matrix& b) {
              Matrix delta(n * n), tmp(n * n), out(n * n);
              for (std::size_t i = 0; i < delta.size(); ++i) delta[i] = a[i] - b[i];
              tensor::cpu_gemm('N', 'N', n, n, n, root.data(), delta.data(), tmp.data(), 1.0, 0.0,
                               plan);
              tensor::cpu_gemm('N', 'T', n, n, n, tmp.data(), root.data(), out.data(), 1.0, 0.0,
                               plan);
              double worst = 0.0;
              for (double value : out)
                worst = std::isfinite(value) ? std::max(worst, std::abs(value))
                                             : std::numeric_limits<double>::infinity();
              return worst;
            };
            maximum_change = std::max(maximum_change, orthonormal_max(projected_a, alpha));
            maximum_change = std::max(maximum_change, orthonormal_max(projected_b, beta));
          }
          diagnostic.density_change = std::max(density_change, std::max(canonical_a, canonical_b));
          result.density_rms =
              std::max(result.density_rms, std::hypot(canonical_a, canonical_b) / std::sqrt(2.0));
          result.converged = std::max(canonical_a, canonical_b) < canonical_tolerance &&
                             maximum_change <= canonical_tolerance;
          runtime::sample_cpu_capacity(runtime::add_capacity(
              runtime::add_capacity(plan.cpu_observation_capacity(), diis.numeric_capacity()),
              runtime::vector_capacities(basis.packed, grid.points(), grid.weights(), grid.owners(),
                                         x, alpha, beta, ca.values, ca.vectors, cb.values,
                                         cb.vectors, final.fock.alpha, final.fock.beta, projected_a,
                                         projected_b, ra, rb, diagnostic.history)));
        }
        if (result.converged) break;
      }
      previous_physical_energy = result.energy;
    }
    if (result.converged) {
      orbital_preview::record(system, {na, nb}, [&] {
        if (!evaluate_xc.program && !options.certify_ks_export) {
          ca = solve_eigen(final.fock.alpha);
          cb = solve_eigen(final.fock.beta);
        }
        return std::array{std::move(ca), std::move(cb)};
      });
    }
    if (result.converged && options.retain_ks_state)
      result.ks_physical_fock = concatenate(final.fock.alpha, final.fock.beta);
    // An ordinary CPU owner can exhaust the short physical closure before its
    // SCF budget. Resume from that rejected physical state with fresh DIIS,
    // preserving every gate, iteration/Fock count and the original budget.
    if (result.converged || !ordinary_primary || options.max_iterations - used_iterations < 2)
      break;
    diis.clear();
  }
  if (result.converged) {
    result.spin_squared = solver::unrestricted_spin_squared(n, na, nb, alpha, beta, ints.overlap);
  }
  result.density = concatenate(alpha, beta);
  diagnostic.root_followed = root_following.active();
  runtime::df_progress::number("terminal_iterations", result.iterations);
  runtime::df_progress::number("terminal_fock_builds", result.fock_builds);
  runtime::df_progress::number("terminal_converged", result.converged);
  return result;
}
// The registered CPU slice and the extended CPU/CUDA adapter share one UKS
// driver; compatibility entry points do not retain a second iteration loop.
ScfResult run_uks(const PreparedFockPlan& plan, const dft::AoBasis& basis,
                  const dft::MolecularGrid& grid, const ScfOptions& options, bool pbe,
                  const std::vector<double>* initial_density) {
  return run_uks_impl(plan, nullptr, basis, grid, options,
                      pbe ? SpinXcEvaluator(evaluate_pbe_xc_uks, dft::SemilocalFamily::Pbe)
                          : SpinXcEvaluator(evaluate_lda_xc_uks, dft::SemilocalFamily::Lda),
                      pbe ? "PBE" : "LDA", initial_density, nullptr);
}
ScfResult run_semilocal_uks(const PreparedFockPlan& plan, const dft::AoBasis& basis,
                            const dft::MolecularGrid& grid, const ScfOptions& options,
                            const dft::SemilocalPointProgram& program,
                            const std::vector<double>* initial_density,
                            const PreparedFockPlan* long_range_correction,
                            dft::nlc::Vv10Plan* nonlocal) {
  dft::validate_semilocal_point_program(program);
  return run_uks_impl(plan, long_range_correction, basis, grid, options, SpinXcEvaluator(program),
                      program.identifier, initial_density, nonlocal,
                      dft::nlc::Vv10DensityDomain::MolecularV1);
}

ScfResult run_lda_uks(const PreparedFockPlan& plan, const dft::AoBasis& basis,
                      const dft::MolecularGrid& grid, const ScfOptions& options,
                      const std::vector<double>* initial_density) {
  return run_uks_impl(plan, nullptr, basis, grid, options,
                      SpinXcEvaluator(evaluate_lda_xc_uks, dft::SemilocalFamily::Lda), "LDA",
                      initial_density, nullptr);
}
ScfResult run_pbe_uks(const PreparedFockPlan& plan, const dft::AoBasis& basis,
                      const dft::MolecularGrid& grid, const ScfOptions& options,
                      const std::vector<double>* initial_density) {
  return run_uks_impl(plan, nullptr, basis, grid, options,
                      SpinXcEvaluator(evaluate_pbe_xc_uks, dft::SemilocalFamily::Pbe), "PBE",
                      initial_density, nullptr);
}

#if GENERATIVEQC_HAS_CUDA
ScfResult run_global_hybrid_cosx_uks(dft::PreparedCosxFockPlan& plan, const dft::AoBasis& basis,
                                     const dft::MolecularGrid& grid, const ScfOptions& options,
                                     dft::SemilocalFamily family,
                                     const std::vector<double>* initial_density) {
  if (!dft::cosx_ks_fock_matches(plan.strategy(), family, 2, options.semilocal_exchange_scale,
                                 options.semilocal_correlation_scale))
    throw std::invalid_argument("COSX UKS Fock strategy does not match the XC composition");
  switch (family) {
    case dft::SemilocalFamily::Pbe:
      return run_uks_impl(plan, nullptr, basis, grid, options,
                          SpinXcEvaluator(evaluate_pbe_xc_uks, family), "PBE0-COSX",
                          initial_density, nullptr);
    case dft::SemilocalFamily::B3lyp:
      return run_uks_impl(plan, nullptr, basis, grid, options,
                          SpinXcEvaluator(evaluate_b3lyp_xc_uks, family), "B3LYP-COSX",
                          initial_density, nullptr);
    default:
      throw std::logic_error("no native COSX UKS XC binding for this family");
  }
}

ScfResult run_program_cosx_uks(dft::PreparedCosxFockPlan& plan, const dft::AoBasis& basis,
                               const dft::MolecularGrid& grid, const ScfOptions& options,
                               std::uint32_t functional, const dft::SemilocalPointProgram& program,
                               const std::vector<double>* initial_density) {
  if (!dft::cosx_ks_fock_matches(plan.strategy(), functional, 2, options.semilocal_exchange_scale,
                                 options.semilocal_correlation_scale))
    throw std::invalid_argument("COSX UKS Fock strategy does not match the XC composition");
  dft::validate_semilocal_point_program(program);
  return run_uks_impl(plan, nullptr, basis, grid, options, SpinXcEvaluator(program),
                      program.identifier, initial_density, nullptr);
}

#endif

ScfResult run_pbe_uks_nonlocal(const PreparedFockPlan& plan, const dft::AoBasis& basis,
                               const dft::MolecularGrid& grid, const ScfOptions& options,
                               const std::vector<double>* initial_density,
                               dft::nlc::Vv10Plan& nonlocal_correlation) {
  return run_uks_impl(plan, nullptr, basis, grid, options,
                      SpinXcEvaluator(evaluate_pbe_xc_uks, dft::SemilocalFamily::Pbe), "PBE",
                      initial_density, &nonlocal_correlation);
}

ScfResult run_pbe_rsh_uks(const PreparedFockPlan& primary,
                          const PreparedFockPlan& long_range_correction, const dft::AoBasis& basis,
                          const dft::MolecularGrid& grid, const ScfOptions& options,
                          const std::vector<double>* initial_density,
                          dft::nlc::Vv10Plan* nonlocal_correlation) {
  return run_uks_impl(primary, &long_range_correction, basis, grid, options,
                      SpinXcEvaluator(evaluate_pbe_xc_uks, dft::SemilocalFamily::Pbe), "PBE-RSH",
                      initial_density, nonlocal_correlation);
}
ScfResult run_r2scan_uks(const PreparedFockPlan& plan, const dft::AoBasis& basis,
                         const dft::MolecularGrid& grid, const ScfOptions& options,
                         const std::vector<double>* initial_density) {
  return run_uks_impl(plan, nullptr, basis, grid, options,
                      SpinXcEvaluator(evaluate_r2scan_xc_uks, dft::SemilocalFamily::R2scan),
                      "R2SCAN", initial_density, nullptr);
}

ScfResult run_r2scan_uks_nonlocal(const PreparedFockPlan& plan, const dft::AoBasis& basis,
                                  const dft::MolecularGrid& grid, const ScfOptions& options,
                                  const std::vector<double>* initial_density,
                                  dft::nlc::Vv10Plan& nonlocal_correlation) {
  return run_uks_impl(plan, nullptr, basis, grid, options,
                      SpinXcEvaluator(evaluate_r2scan_xc_uks, dft::SemilocalFamily::R2scan),
                      "R2SCAN", initial_density, &nonlocal_correlation,
                      dft::nlc::Vv10DensityDomain::MolecularV1);
}
ScfResult run_b3lyp_uks(const PreparedFockPlan& plan, const dft::AoBasis& basis,
                        const dft::MolecularGrid& grid, const ScfOptions& options,
                        double exact_exchange, const std::vector<double>* initial_density) {
  auto spec = make_global_hybrid_fock_spec(FockSpin::Unrestricted, exact_exchange);
  spec.exchange.present = exact_exchange != 0.0;
  if (options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE) {
    spec.coulomb.approximation = FockApproximation::DensityFitted;
    spec.exchange.approximation = FockApproximation::DensityFitted;
  }
  const auto expected = resolve_fock_build(spec, FockBackend::Cpu, options.screening_tolerance,
                                           options.density_fitting_relative_threshold);
  if (plan.strategy() != expected)
    throw std::invalid_argument("B3LYP plan does not match the generated MethodIR composition");
  return run_uks_impl(plan, nullptr, basis, grid, options,
                      SpinXcEvaluator(evaluate_b3lyp_xc_uks, dft::SemilocalFamily::B3lyp), "B3LYP",
                      initial_density, nullptr);
}

ScfResult run_wb97mv_uks(const PreparedFockPlan& primary, const PreparedFockPlan& correction,
                         const dft::AoBasis& basis, const dft::MolecularGrid& grid,
                         const ScfOptions& options, dft::nlc::Vv10Plan& nonlocal,
                         const std::vector<double>* initial_density) {
  require_wb97mv_composition(primary.strategy(), correction.strategy(), nonlocal.parameters());
  if (nonlocal.backend() != GENERATIVEQC_BACKEND_CPU_REFERENCE ||
      nonlocal.resources().point_count !=
          (options.nonlocal_grid ? options.nonlocal_grid->point_count() : grid.point_count()))
    throw std::invalid_argument("WB97M-V nonlocal owner is incompatible with the KS grid/backend");
  return run_uks_impl(primary, &correction, basis, grid, options,
                      SpinXcEvaluator(evaluate_wb97mv_xc_uks, dft::SemilocalFamily::Wb97mv),
                      "WB97M-V", initial_density, &nonlocal,
                      dft::nlc::Vv10DensityDomain::MolecularV1);
}

ScfResult run_gqc_rxn3c_uks(const PreparedFockPlan& primary, const PreparedFockPlan& correction,
                            const dft::AoBasis& basis, const dft::MolecularGrid& grid,
                            const ScfOptions& options, const std::vector<double>* initial_density) {
  require_gqc_rxn3c_composition(primary.strategy(), correction.strategy());
  return run_uks_impl(primary, &correction, basis, grid, options,
                      SpinXcEvaluator(evaluate_gqc_rxn3c_xc_uks, dft::SemilocalFamily::GqcRxn3c),
                      "GQC-Rxn-3c", initial_density, nullptr);
}

ScfResult run_cam_b3lyp_uks(const PreparedFockPlan& primary,
                            const PreparedFockPlan& long_range_correction,
                            const dft::AoBasis& basis, const dft::MolecularGrid& grid,
                            const ScfOptions& options, const std::vector<double>* initial_density) {
  const auto expected_primary = resolve_fock_build(
      make_rsh_primary_fock_spec(FockSpin::Unrestricted, dft::generated::kCamB3lypShortExchange),
      FockBackend::Cpu);
  const auto expected_correction =
      resolve_fock_build(make_rsh_correction_fock_spec(
                             FockSpin::Unrestricted, dft::generated::kCamB3lypShortExchange,
                             dft::generated::kCamB3lypLongExchange, dft::generated::kCamB3lypOmega),
                         FockBackend::Cpu);
  if (primary.strategy() != expected_primary ||
      long_range_correction.strategy() != expected_correction)
    throw std::invalid_argument("CAM-B3LYP plans do not match the generated MethodIR composition");
  return run_uks_impl(primary, &long_range_correction, basis, grid, options,
                      evaluate_cam_b3lyp_xc_uks, "CAM-B3LYP", initial_density, nullptr);
}
}  // namespace generativeqc::scf
