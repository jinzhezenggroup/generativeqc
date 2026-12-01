#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "dft/cosx_reference.hpp"
#include "dft/cosx_scf.hpp"
#include "dft/xc.hpp"
#include "generativeqc/ks.hpp"
#include "molecule/basis.hpp"
#include "scf/fock_prepared.hpp"
#include "scf/mean_field.hpp"
#include "scf/reference/mean_field.hpp"

namespace {

using generativeqc::scf::reference::Matrix;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

generativeqc::core::System hydrogen_dimer(int charge, int multiplicity) {
  generativeqc::core::System system;
  system.atoms = {{1, {0.0, 0.0, -0.7}}, {1, {0.0, 0.0, 0.7}}};
  system.shells = {
      {0,
       0,
       {{3.425250914, 0.1543289673}, {0.6239137298, 0.5353281423}, {0.168855404, 0.4446345422}}},
      {1,
       0,
       {{3.425250914, 0.1543289673}, {0.6239137298, 0.5353281423}, {0.168855404, 0.4446345422}}},
  };
  system.charge = charge;
  system.multiplicity = multiplicity;
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(system, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "COSX SCF hydrogen fixture normalization failed");
  return system;
}

generativeqc::scf::ResolvedFockBuild mixed_strategy(generativeqc::scf::FockSpin spin,
                                                    unsigned derivative_order = 0) {
  using namespace generativeqc::scf;
  auto spec = make_hf_fock_spec(spin);
  spec.derivative_order = derivative_order;
  spec.coulomb.approximation = FockApproximation::DensityFitted;
  spec.exchange.approximation = FockApproximation::SeminumericalCosx;
  spec.exchange.cosx = make_cosx_v1_spec(6, 4, 8, 3, 1.0e-12);
  return resolve_fock_build(spec, FockBackend::Cuda, 1.0e-12, 1.0e-10);
}

generativeqc::scf::ResolvedFockBuild hybrid_strategy(generativeqc::scf::FockSpin spin,
                                                     double exact_exchange) {
  using namespace generativeqc::scf;
  auto spec = make_global_hybrid_fock_spec(spin, exact_exchange);
  spec.coulomb.approximation = FockApproximation::DensityFitted;
  spec.exchange.approximation = FockApproximation::SeminumericalCosx;
  spec.exchange.cosx = make_cosx_v1_spec(6, 4, 8, 3, 1.0e-12);
  return resolve_fock_build(spec, FockBackend::Cuda, 1.0e-12, 1.0e-10);
}

generativeqc::dft::GridSpec pbe_grid_spec() {
  generativeqc::dft::GridSpec grid;
  grid.radial_points = 12;
  grid.angular_polar = 6;
  grid.angular_azimuth = 12;
  return grid;
}

generativeqc::scf::ResolvedFockBuild cpu_j_strategy(
    const generativeqc::scf::ResolvedFockBuild& mixed) {
  auto spec = mixed.spec;
  spec.exchange.present = false;
  return generativeqc::scf::resolve_fock_build(spec, generativeqc::scf::FockBackend::Cpu,
                                               mixed.screening_tolerance,
                                               mixed.metric_relative_threshold);
}

struct PhysicalCheck {
  double energy{};
  double residual{};
};

PhysicalCheck independent_rhf(const generativeqc::core::System& system,
                              const generativeqc::dft::PreparedCosxFockPlan& gpu,
                              const std::vector<double>& density) {
  using namespace generativeqc;
  scf::PreparedFockPlan cpu_j(system, &system, cpu_j_strategy(gpu.strategy()));
  auto jk = cpu_j.build(density);
  jk.exchange_alpha =
      dft::build_cosx_reference(system, gpu.grid().points(), gpu.grid().weights(), density,
                                dft::CosxDensityConvention::rhf_spin_summed)
          .exchange;
  const auto fock = scf::assemble_fock(gpu.strategy(), gpu.one_electron().hcore, jk).alpha;
  const auto residual = scf::reference::commutator_residual(
      fock, density, gpu.one_electron().overlap, gpu.one_electron().nbf);
  return {scf::reference::electronic_energy(density, gpu.one_electron().hcore, fock) +
              gpu.one_electron().nuclear_repulsion,
          scf::reference::residual_rms(residual)};
}

PhysicalCheck independent_uhf(const generativeqc::core::System& system,
                              const generativeqc::dft::PreparedCosxFockPlan& gpu,
                              const std::vector<double>& joined) {
  using namespace generativeqc;
  const auto n = gpu.one_electron().nbf;
  auto [alpha, beta] = scf::reference::split_spin_matrices(joined, n * n);
  scf::PreparedFockPlan cpu_j(system, &system, cpu_j_strategy(gpu.strategy()));
  auto jk = cpu_j.build(alpha, beta);
  jk.exchange_alpha = dft::build_cosx_reference(system, gpu.grid().points(), gpu.grid().weights(),
                                                alpha, dft::CosxDensityConvention::spin_resolved)
                          .exchange;
  jk.exchange_beta = dft::build_cosx_reference(system, gpu.grid().points(), gpu.grid().weights(),
                                               beta, dft::CosxDensityConvention::spin_resolved)
                         .exchange;
  const auto fock = scf::assemble_fock(gpu.strategy(), gpu.one_electron().hcore, jk);
  const auto ra =
      scf::reference::commutator_residual(fock.alpha, alpha, gpu.one_electron().overlap, n);
  const auto rb =
      scf::reference::commutator_residual(fock.beta, beta, gpu.one_electron().overlap, n);
  const double residual_a = scf::reference::residual_rms(ra);
  const double residual_b = scf::reference::residual_rms(rb);
  return {scf::reference::uhf_electronic_energy(alpha, beta, gpu.one_electron().hcore, fock.alpha,
                                                fock.beta) +
              gpu.one_electron().nuclear_repulsion,
          std::hypot(residual_a, residual_b) / std::sqrt(2.0)};
}

generativeqc::scf::ScfOptions options() {
  generativeqc::scf::ScfOptions out;
  out.compute_forces = false;
  out.max_iterations = 100;
  out.diis_history = 8;
  out.energy_tolerance = 1.0e-10;
  out.density_tolerance = 1.0e-8;
  return out;
}

void verify_hybrid_rks(int device, bool b3lyp) {
  using namespace generativeqc;
  const auto family = b3lyp ? dft::SemilocalFamily::B3lyp : dft::SemilocalFamily::Pbe;
  const auto system = hydrogen_dimer(0, 1);
  const auto strategy = hybrid_strategy(scf::FockSpin::Restricted, b3lyp ? 0.20 : 0.25);
  dft::PreparedCosxFockPlan plan(system, &system, strategy, 16, device);
  const dft::AoBasis basis(system);
  const dft::MolecularGrid grid(system, pbe_grid_spec());

  auto control = options();
  control.semilocal_exchange_scale = b3lyp ? 1.0 : 0.75;
  control.semilocal_correlation_scale = 1.0;
  control.xc_tile_points = 31;
  const auto result = scf::run_global_hybrid_cosx_rks(plan, basis, grid, control, family);
  require(result.converged && result.iterations > 1 && result.forces.empty(),
          "COSX hybrid RKS did not converge");

  const auto jk = plan.build(result.density);
  auto fock = scf::assemble_fock(strategy, plan.one_electron().hcore, jk).alpha;
  const auto two = scf::contract_fock_energy_components(strategy, jk, result.density);
  const auto xc =
      b3lyp ? dft::integrate_b3lyp_rks(basis, grid, result.density, control.xc_tile_points)
            : dft::integrate_pbe_rks_with_tail_scaled(basis, grid, result.density,
                                                      control.xc_tile_points, {}, 0.75, 1.0);
  require(xc.potential.size() == fock.size(), "COSX hybrid RKS XC/Fock shape mismatch");
  for (std::size_t i = 0; i < fock.size(); ++i) fock[i] += xc.potential[i];
  const auto residual = scf::reference::commutator_residual(
      fock, result.density, plan.one_electron().overlap, plan.one_electron().nbf);
  const double independent_energy = plan.one_electron().nuclear_repulsion +
                                    scf::reference::dot(result.density, plan.one_electron().hcore) +
                                    two.coulomb + two.exchange + xc.energy;
  require(std::abs(independent_energy - result.energy) < 5.0e-9 &&
              scf::reference::residual_rms(residual) < 1.0e-8,
          "COSX hybrid RKS endpoint disagrees with independent XC + RI-J/COSX-K assembly");

  const auto warm =
      scf::run_global_hybrid_cosx_rks(plan, basis, grid, control, family, &result.density);
  require(
      warm.converged && warm.initial_density_used && std::abs(warm.energy - result.energy) < 5.0e-9,
      "COSX hybrid RKS warm replay changed the endpoint");
}

void verify_hybrid_uks(int device, bool b3lyp) {
  using namespace generativeqc;
  const auto family = b3lyp ? dft::SemilocalFamily::B3lyp : dft::SemilocalFamily::Pbe;
  const auto system = hydrogen_dimer(1, 2);
  const auto strategy = hybrid_strategy(scf::FockSpin::Unrestricted, b3lyp ? 0.20 : 0.25);
  dft::PreparedCosxFockPlan plan(system, &system, strategy, 16, device);
  const dft::AoBasis basis(system);
  const dft::MolecularGrid grid(system, pbe_grid_spec());

  auto control = options();
  control.semilocal_exchange_scale = b3lyp ? 1.0 : 0.75;
  control.semilocal_correlation_scale = 1.0;
  control.xc_tile_points = 31;
  const auto result = scf::run_global_hybrid_cosx_uks(plan, basis, grid, control, family);
  require(result.converged && result.iterations > 1 && result.forces.empty(),
          "COSX hybrid UKS did not converge");

  const auto n = plan.one_electron().nbf;
  auto [alpha, beta] = scf::reference::split_spin_matrices(result.density, n * n);
  const auto jk = plan.build(alpha, beta);
  auto fock = scf::assemble_fock(strategy, plan.one_electron().hcore, jk);
  const auto two = scf::contract_fock_energy_components(strategy, jk, alpha, beta);
  const auto xc = b3lyp ? dft::integrate_b3lyp_uks(basis, grid, alpha, beta, control.xc_tile_points)
                        : dft::integrate_pbe_uks_scaled(basis, grid, alpha, beta,
                                                        control.xc_tile_points, 0.75, 1.0);
  require(xc.potential[0].size() == fock.alpha.size() && xc.potential[1].size() == fock.beta.size(),
          "COSX hybrid UKS XC/Fock shape mismatch");
  for (std::size_t i = 0; i < fock.alpha.size(); ++i) {
    fock.alpha[i] += xc.potential[0][i];
    fock.beta[i] += xc.potential[1][i];
  }
  const auto ra =
      scf::reference::commutator_residual(fock.alpha, alpha, plan.one_electron().overlap, n);
  const auto rb =
      scf::reference::commutator_residual(fock.beta, beta, plan.one_electron().overlap, n);
  const double independent_energy = plan.one_electron().nuclear_repulsion +
                                    scf::reference::dot(alpha, plan.one_electron().hcore) +
                                    scf::reference::dot(beta, plan.one_electron().hcore) +
                                    two.coulomb + two.exchange + xc.energy;
  require(std::abs(independent_energy - result.energy) < 5.0e-9 &&
              std::max(scf::reference::residual_rms(ra), scf::reference::residual_rms(rb)) < 1.0e-8,
          "COSX hybrid UKS endpoint disagrees with independent XC + RI-J/COSX-K assembly");
}

void verify_public_hybrid(int device, bool unrestricted, bool b3lyp) {
  using namespace generativeqc;
  const auto family = b3lyp ? dft::SemilocalFamily::B3lyp : dft::SemilocalFamily::Pbe;
  const int charge = unrestricted ? 1 : 0;
  const unsigned multiplicity = unrestricted ? 2 : 1;
  const auto reference_system = hydrogen_dimer(charge, multiplicity);
  const auto strategy = hybrid_strategy(
      unrestricted ? scf::FockSpin::Unrestricted : scf::FockSpin::Restricted, b3lyp ? 0.20 : 0.25);
  dft::PreparedCosxFockPlan reference(reference_system, &reference_system, strategy, 16, device);
  const dft::AoBasis basis(reference_system);
  const dft::MolecularGrid grid(reference_system, pbe_grid_spec());
  auto controls = options();
  controls.semilocal_exchange_scale = b3lyp ? 1.0 : 0.75;
  controls.xc_tile_points = 31;
  const auto expected =
      unrestricted ? scf::run_global_hybrid_cosx_uks(reference, basis, grid, controls, family)
                   : scf::run_global_hybrid_cosx_rks(reference, basis, grid, controls, family);
  require(expected.converged, "internal COSX value reference did not converge");

  generativeqc_context_descriptor context_options{};
  context_options.struct_size = sizeof(context_options);
  context_options.abi_version = GENERATIVEQC_ABI_VERSION;
  context_options.backend = GENERATIVEQC_BACKEND_CUDA;
  context_options.device_id = device;
  Context context(context_options);
  generativeqc_method_descriptor method{};
  method.struct_size = sizeof(method);
  method.abi_version = GENERATIVEQC_ABI_VERSION;
  method.method = unrestricted ? GENERATIVEQC_METHOD_PBE_UKS : GENERATIVEQC_METHOD_PBE_RKS;
  method.max_iterations = controls.max_iterations;
  method.diis_history = controls.diis_history;
  method.energy_tolerance = controls.energy_tolerance;
  method.density_tolerance = controls.density_tolerance;
  method.precision_mode = GENERATIVEQC_PRECISION_FP64;
  method.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CUDA;
  const KsGrid public_grid{1, 12, 6, 12, 3, 1e-12, controls.xc_tile_points};
  const auto solve = [&](double separation, generativeqc_property_flags properties) {
    const std::array<generativeqc_atom, 2> atoms{{{1, 0, 0, -0.7}, {1, 0, 0, separation - 0.7}}};
    System system(context, atoms, "sto-3g", charge, multiplicity, GENERATIVEQC_BASIS_CARTESIAN);
    method.density_fitting_auxiliary_basis = system.get();
    auto calculation = prepare_named_ks(context, system, method,
                                        b3lyp ? (unrestricted ? "b3lyp-uks" : "b3lyp-rks")
                                              : (unrestricted ? "pbe0-uks" : "pbe0-rks"),
                                        public_grid, 0, 0, nullptr, std::nullopt, 0, 0, 0, nullptr,
                                        0, GENERATIVEQC_KS_EXCHANGE_PROVIDER_COSX_V1);
    auto result = calculation.execute(properties);
    // Calculation::execute throws on nonconvergence.
    require(result.executed_backend == GENERATIVEQC_BACKEND_CUDA,
            "public COSX solve did not execute on CUDA");
    return result;
  };
  const auto actual = solve(1.4, GENERATIVEQC_PROPERTY_ENERGY | GENERATIVEQC_PROPERTY_FORCES);
  require(std::abs(actual.energy - expected.energy) < 5e-9 && actual.forces &&
              actual.forces->size() == 6,
          "public COSX energy differs from the existing model or lacks forces");
  const double step = 1e-3;
  const double derivative = (solve(1.4 + step, GENERATIVEQC_PROPERTY_ENERGY).energy -
                             solve(1.4 - step, GENERATIVEQC_PROPERTY_ENERGY).energy) /
                            (2 * step);
  require(std::abs(actual.forces->at(5) + derivative) < 4e-6,
          "public COSX analytic force differs from same-model energy finite differences");
}

void verify_rhf(int device) {
  using namespace generativeqc;
  const auto system = hydrogen_dimer(0, 1);
  const auto strategy = mixed_strategy(scf::FockSpin::Restricted);
  dft::PreparedCosxFockPlan plan(system, &system, strategy, 16, device);

  auto control = options();
  const auto cold = dft::run_cosx_rhf(plan, control);
  require(cold.converged && cold.forces.empty() && cold.iterations > 1 &&
              cold.fock_builds == cold.iterations + 2 && cold.physical_residual_rms < 1.0e-8,
          "COSX RHF cold SCF did not return a converged physical state");
  const auto check = independent_rhf(system, plan, cold.density);
  require(std::abs(check.energy - cold.energy) < 5.0e-9 && check.residual < 1.0e-8,
          "COSX RHF returned E/D do not match independent DF-J/COSX-K physics");

  const auto warm = dft::run_cosx_rhf(plan, control, &cold.density);
  require(
      warm.converged && warm.initial_density_used && std::abs(warm.energy - cold.energy) < 5.0e-9,
      "COSX RHF warm replay changed the physical endpoint");

  auto strict = control;
  strict.strict_initial_density = true;
  const auto strict_warm = dft::run_cosx_rhf(plan, strict, &cold.density);
  require(strict_warm.converged && std::abs(strict_warm.energy - cold.energy) < 5.0e-9,
          "COSX RHF strict warm replay rejected its own determinant");

  auto forces = control;
  forces.compute_forces = true;
  const auto force_strategy = mixed_strategy(scf::FockSpin::Restricted, 1);
  dft::PreparedCosxFockPlan force_plan(system, &system, force_strategy, 16, device);
  const auto forced = dft::run_cosx_rhf(force_plan, forces, &cold.density);
  require(forced.converged && forced.forces.size() == 3 * system.atoms.size() &&
              std::abs(forced.energy - cold.energy) < 5.0e-9,
          "COSX RHF force endpoint changed the value semantics");
  for (unsigned axis = 0; axis < 3; ++axis) {
    double translation = 0.0;
    for (std::size_t atom = 0; atom < system.atoms.size(); ++atom)
      translation += forced.forces[3 * atom + axis];
    require(std::abs(translation) < 2.0e-7,
            "COSX RHF analytic force violates translational invariance");
  }
  const auto displaced_energy = [&](double displacement) {
    auto displaced = system;
    displaced.atoms[1].position[2] += displacement;
    dft::PreparedCosxFockPlan displaced_plan(displaced, &displaced,
                                             mixed_strategy(scf::FockSpin::Restricted), 16, device);
    const auto endpoint = dft::run_cosx_rhf(displaced_plan, control);
    require(endpoint.converged, "displaced COSX RHF finite-difference endpoint did not converge");
    return endpoint.energy;
  };
  const auto central = [&](double step) {
    return (displaced_energy(step) - displaced_energy(-step)) / (2.0 * step);
  };
  const double coarse = central(2.0e-4), fine = central(1.0e-4);
  const double extrapolated = (4.0 * fine - coarse) / 3.0;
  require(std::abs(forced.forces[5] + extrapolated) < 4.0e-5,
          "COSX RHF analytic force disagrees with multi-step SCF energy finite differences");

  auto one = control;
  one.max_iterations = 1;
  const auto failed = dft::run_cosx_rhf(plan, one);
  require(!failed.converged && failed.iterations == 1 && failed.fock_builds == 1 &&
              failed.density.size() == plan.one_electron().nbf * plan.one_electron().nbf,
          "failed COSX RHF published a converged/finalized state");
  const auto failed_check = independent_rhf(system, plan, failed.density);
  require(std::abs(failed_check.energy - failed.energy) < 5.0e-9 &&
              std::abs(failed_check.residual - failed.physical_residual_rms) < 5.0e-9,
          "failed COSX RHF returned diagnostics from a different density");
}

void verify_uhf(int device) {
  using namespace generativeqc;
  const auto system = hydrogen_dimer(1, 2);
  const auto strategy = mixed_strategy(scf::FockSpin::Unrestricted);
  dft::PreparedCosxFockPlan plan(system, &system, strategy, 16, device);

  auto control = options();
  const auto cold = dft::run_cosx_uhf(plan, control);
  require(cold.converged && cold.forces.empty() && cold.iterations > 1 &&
              cold.fock_builds == cold.iterations + 2 && cold.physical_residual_rms < 1.0e-8,
          "COSX UHF cold SCF did not return a converged physical state");
  const auto check = independent_uhf(system, plan, cold.density);
  require(std::abs(check.energy - cold.energy) < 5.0e-9 && check.residual < 1.0e-8,
          "COSX UHF returned E/D do not match independent DF-J/COSX-K physics");

  const auto warm = dft::run_cosx_uhf(plan, control, &cold.density);
  require(
      warm.converged && warm.initial_density_used && std::abs(warm.energy - cold.energy) < 5.0e-9,
      "COSX UHF warm replay changed the physical endpoint");

  auto forces = control;
  forces.compute_forces = true;
  const auto force_strategy = mixed_strategy(scf::FockSpin::Unrestricted, 1);
  dft::PreparedCosxFockPlan force_plan(system, &system, force_strategy, 16, device);
  const auto forced = dft::run_cosx_uhf(force_plan, forces, &cold.density);
  require(forced.converged && forced.forces.size() == 3 * system.atoms.size() &&
              std::abs(forced.energy - cold.energy) < 5.0e-9,
          "COSX UHF force endpoint changed the value semantics");
  for (unsigned axis = 0; axis < 3; ++axis) {
    double translation = 0.0;
    for (std::size_t atom = 0; atom < system.atoms.size(); ++atom)
      translation += forced.forces[3 * atom + axis];
    require(std::abs(translation) < 2.0e-7,
            "COSX UHF analytic force violates translational invariance");
  }
  const auto displaced_energy = [&](double displacement) {
    auto displaced = system;
    displaced.atoms[1].position[2] += displacement;
    dft::PreparedCosxFockPlan displaced_plan(
        displaced, &displaced, mixed_strategy(scf::FockSpin::Unrestricted), 16, device);
    const auto endpoint = dft::run_cosx_uhf(displaced_plan, control);
    require(endpoint.converged, "displaced COSX UHF finite-difference endpoint did not converge");
    return endpoint.energy;
  };
  const auto central = [&](double step) {
    return (displaced_energy(step) - displaced_energy(-step)) / (2.0 * step);
  };
  const double coarse = central(2.0e-4), fine = central(1.0e-4);
  const double extrapolated = (4.0 * fine - coarse) / 3.0;
  require(std::abs(forced.forces[5] + extrapolated) < 4.0e-5,
          "COSX UHF analytic force disagrees with multi-step SCF energy finite differences");

  auto one = control;
  one.max_iterations = 1;
  const auto failed = dft::run_cosx_uhf(plan, one);
  require(!failed.converged && failed.iterations == 1 && failed.fock_builds == 1 &&
              failed.density.size() == 2 * plan.one_electron().nbf * plan.one_electron().nbf,
          "failed COSX UHF published a converged/finalized state");
  const auto failed_check = independent_uhf(system, plan, failed.density);
  require(std::abs(failed_check.energy - failed.energy) < 5.0e-9 &&
              std::abs(failed_check.residual - failed.physical_residual_rms) < 5.0e-9,
          "failed COSX UHF returned diagnostics from a different density");
}

}  // namespace

int main() {
  try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    verify_rhf(0);
    verify_uhf(0);
    for (const bool b3lyp : {false, true}) {
      verify_hybrid_rks(0, b3lyp);
      verify_hybrid_uks(0, b3lyp);
      verify_public_hybrid(0, false, b3lyp);
      verify_public_hybrid(0, true, b3lyp);
    }
    std::cout << "prepared COSX HF/PBE0/B3LYP value and analytic-force SCF PASS\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
