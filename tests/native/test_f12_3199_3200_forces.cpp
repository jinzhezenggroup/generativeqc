#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "integrals/ecp_f12_catalog.hpp"
#include "posthf/f12_molecular.hpp"

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_f12_3199_3200_forces failure: " + message);
  }
}

generativeqc::core::System make_system(std::vector<generativeqc::core::Atom> atoms,
                                       std::vector<generativeqc::core::Shell> shells,
                                       generativeqc::core::BasisRepresentation rep) {
  generativeqc::core::System sys{};
  sys.atoms = std::move(atoms);
  sys.shells = std::move(shells);
  sys.basis_representation = rep;
  sys.charge = 0;
  sys.multiplicity = 1;
  return sys;
}

void shift_coord(generativeqc::core::System& sys, std::size_t coord, double delta) {
  sys.atoms[coord / 3].position[coord % 3] += delta;
}

struct FdForces {
  double hf{0.0};
  double cabs{0.0};
  double mp2{0.0};
  double f12{0.0};
  double total{0.0};
};

// 4-point Richardson finite difference (-dE/dR) for all DF-MP2-F12/3C(FIX) energy components.
FdForces richardson_fd_force(const generativeqc::core::System& obs,
                             const generativeqc::core::System& cabs,
                             const generativeqc::core::System& aux,
                             const generativeqc::core::System* jk_aux, std::size_t coord, double h,
                             generativeqc::f12::MolecularDfMp2F12Options opts) {
  opts.compute_forces = false;
  auto eval = [&](double delta) {
    auto o = obs, c = cabs, a = aux;
    shift_coord(o, coord, delta);
    shift_coord(c, coord, delta);
    shift_coord(a, coord, delta);
    generativeqc::core::System j;
    if (jk_aux != nullptr) {
      j = *jk_aux;
      shift_coord(j, coord, delta);
      opts.df_jk_aux_system = &j;
    } else {
      opts.df_jk_aux_system = nullptr;
    }
    return generativeqc::f12::compute_molecular_df_mp2_f12_cpu(o, c, a, opts);
  };
  const auto em2 = eval(-2.0 * h);
  const auto em1 = eval(-h);
  const auto ep1 = eval(h);
  const auto ep2 = eval(2.0 * h);
  auto diff = [h](double fm2, double fm1, double fp1, double fp2) {
    return -(fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h);
  };
  return FdForces{
      diff(em2.hf_energy, em1.hf_energy, ep1.hf_energy, ep2.hf_energy),
      diff(em2.cabs_singles_energy, em1.cabs_singles_energy, ep1.cabs_singles_energy,
           ep2.cabs_singles_energy),
      diff(em2.mp2_ordinary_energy, em1.mp2_ordinary_energy, ep1.mp2_ordinary_energy,
           ep2.mp2_ordinary_energy),
      diff(em2.f12_correction_energy, em1.f12_correction_energy, ep1.f12_correction_energy,
           ep2.f12_correction_energy),
      diff(em2.total_energy, em1.total_energy, ep1.total_energy, ep2.total_energy),
  };
}

void verify_molecule_forces(const std::string& label, const generativeqc::core::System& obs,
                            const generativeqc::core::System& cabs,
                            const generativeqc::core::System& aux,
                            const generativeqc::core::System* jk_aux,
                            const std::vector<std::size_t>& coords, double h, double tol,
                            double metric_relative_threshold = 1.0e-10) {
  generativeqc::f12::MolecularDfMp2F12Options opts{};
  opts.slater_beta = 1.0;
  opts.metric_relative_threshold = metric_relative_threshold;
  opts.compute_forces = true;
  opts.df_jk_aux_system = jk_aux;
  const auto res = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, opts);

  auto checked_err = [&](double ana, double fd_val, const char* comp, std::size_t coord) {
    const double err = std::abs(ana - fd_val);
    require(std::isfinite(ana) && std::isfinite(fd_val) && std::isfinite(err),
            label + " non-finite force error for " + comp + " at coord " + std::to_string(coord));
    return err;
  };

  double max_hf = 0.0, max_cabs = 0.0, max_mp2 = 0.0, max_f12 = 0.0, max_tot = 0.0;
  for (std::size_t coord : coords) {
    const auto fd = richardson_fd_force(obs, cabs, aux, jk_aux, coord, h, opts);
    max_hf = std::max(max_hf, checked_err(res.hf_forces[coord], fd.hf, "HF", coord));
    max_cabs =
        std::max(max_cabs, checked_err(res.cabs_singles_forces[coord], fd.cabs, "CABS", coord));
    max_mp2 = std::max(max_mp2, checked_err(res.mp2_ordinary_forces[coord], fd.mp2, "MP2", coord));
    max_f12 =
        std::max(max_f12, checked_err(res.f12_correction_forces[coord], fd.f12, "F12", coord));
    max_tot = std::max(max_tot, checked_err(res.total_forces[coord], fd.total, "TOT", coord));
  }
  std::cout << "[INFO] " << label << " force FD max_err: HF=" << max_hf << " CABS=" << max_cabs
            << " MP2=" << max_mp2 << " F12=" << max_f12 << " TOT=" << max_tot << " Eh/bohr\n";
  require(max_hf < tol && max_cabs < tol && max_mp2 < tol && max_f12 < tol && max_tot < tol,
          label + " analytic force exceeded FD tolerance");
  std::cout << "[PASS] " << label << " all components verified to <" << tol << " Eh/bohr\n";
}

void test_h2_degenerate_cabs_forces() {
  const std::vector<generativeqc::core::Atom> atoms{{1, {0.0, 0.0, 0.0}, 0},
                                                    {1, {0.0, 0.0, 1.40}, 0}};
  const auto obs = make_system(atoms,
                               {{0, 0, {{3.42525, 0.5}, {0.62391, 0.5}}},
                                {0, 0, {{0.16885, 1.0}}},
                                {1, 0, {{3.42525, 0.5}, {0.62391, 0.5}}},
                                {1, 0, {{0.16885, 1.0}}}},
                               generativeqc::core::kSphericalBasis);
  const auto cabs = make_system(
      atoms,
      {{0, 0, {{1.8, 1.0}}}, {0, 1, {{0.95, 1.0}}}, {1, 0, {{1.8, 1.0}}}, {1, 1, {{0.95, 1.0}}}},
      generativeqc::core::kSphericalBasis);
  const auto aux = make_system(atoms,
                               {{0, 0, {{6.0, 1.0}}},
                                {0, 0, {{1.5, 1.0}}},
                                {0, 0, {{0.35, 1.0}}},
                                {0, 1, {{1.2, 1.0}}},
                                {0, 2, {{1.5, 1.0}}},
                                {1, 0, {{6.0, 1.0}}},
                                {1, 0, {{1.5, 1.0}}},
                                {1, 0, {{0.35, 1.0}}},
                                {1, 1, {{1.2, 1.0}}},
                                {1, 2, {{1.5, 1.0}}}},
                               generativeqc::core::kSphericalBasis);
  verify_molecule_forces("#3199/#3200 H2 (degenerate p CABS)", obs, cabs, aux, nullptr,
                         {0, 1, 2, 3, 4, 5}, 5.0e-4, 1.0e-8);
}

void test_lih_separate_jk_and_corr_df_forces() {
  const std::vector<generativeqc::core::Atom> atoms{{3, {0.0, 0.0, 0.0}, 0},
                                                    {1, {0.0, 0.0, 3.02}, 0}};
  const auto obs = make_system(atoms,
                               {{0, 0, {{16.119, 0.4}, {2.936, 0.6}}},
                                {0, 0, {{0.636, 1.0}}},
                                {0, 0, {{0.074, 1.0}}},
                                {0, 1, {{0.35, 1.0}}},
                                {1, 0, {{3.425, 0.5}, {0.624, 0.5}}},
                                {1, 0, {{0.169, 1.0}}}},
                               generativeqc::core::kSphericalBasis);
  const auto cabs = make_system(
      atoms,
      {{0, 0, {{4.5, 1.0}}}, {0, 1, {{1.3, 1.0}}}, {1, 0, {{1.7, 1.0}}}, {1, 1, {{0.85, 1.0}}}},
      generativeqc::core::kSphericalBasis);
  const auto corr_aux = make_system(atoms,
                                    {{0, 0, {{20.0, 1.0}}},
                                     {0, 0, {{5.0, 1.0}}},
                                     {0, 0, {{1.2, 1.0}}},
                                     {0, 0, {{0.25, 1.0}}},
                                     {0, 1, {{2.0, 1.0}}},
                                     {0, 1, {{0.5, 1.0}}},
                                     {0, 2, {{1.4, 1.0}}},
                                     {1, 0, {{6.0, 1.0}}},
                                     {1, 0, {{1.4, 1.0}}},
                                     {1, 0, {{0.35, 1.0}}},
                                     {1, 1, {{1.1, 1.0}}}},
                                    generativeqc::core::kSphericalBasis);
  const auto jk_aux = make_system(atoms,
                                  {{0, 0, {{24.0, 1.0}}},
                                   {0, 0, {{6.5, 1.0}}},
                                   {0, 0, {{1.6, 1.0}}},
                                   {0, 0, {{0.32, 1.0}}},
                                   {0, 1, {{2.5, 1.0}}},
                                   {0, 1, {{0.6, 1.0}}},
                                   {1, 0, {{8.0, 1.0}}},
                                   {1, 0, {{1.8, 1.0}}},
                                   {1, 0, {{0.4, 1.0}}},
                                   {1, 1, {{1.3, 1.0}}}},
                                  generativeqc::core::kSphericalBasis);

  verify_molecule_forces("#3199/#3200 LiH (shared DF aux, n_occ=2)", obs, cabs, corr_aux, nullptr,
                         {0, 1, 2, 3, 4, 5}, 5.0e-4, 1.0e-8);
  verify_molecule_forces("#3199/#3200 LiH (separate JK + corr DF aux)", obs, cabs, corr_aux,
                         &jk_aux, {2, 5}, 5.0e-4, 1.0e-8);
  // Deliberately high relative metric cutoff discarding positive auxiliary eigenvalues to verify
  // the cutoff-aware Daleckii-Krein metric subspace rotation pullback on all force components.
  verify_molecule_forces("#3199/#3200 LiH (truncated Coulomb metric)", obs, cabs, corr_aux, nullptr,
                         {2, 5}, 5.0e-4, 1.0e-8, 0.05);
}

void test_hbr_ecp_f12_forces() {
  const std::vector<generativeqc::core::Atom> atoms{{35, {0.0, 0.0, 0.0}, 0},
                                                    {1, {0.0, 0.0, 2.67}, 0}};
  auto obs = make_system(atoms,
                         {{0, 0, {{18.5, 0.4}, {6.2, 0.6}}},
                          {0, 0, {{1.8, 1.0}}},
                          {0, 0, {{0.42, 1.0}}},
                          {0, 1, {{12.4, 0.5}, {3.8, 0.5}}},
                          {0, 1, {{1.15, 1.0}}},
                          {0, 1, {{0.31, 1.0}}},
                          {0, 2, {{5.2, 0.6}, {1.65, 0.4}}},
                          {0, 2, {{0.55, 1.0}}},
                          {1, 0, {{3.42, 0.5}, {0.62, 0.5}}},
                          {1, 0, {{0.17, 1.0}}}},
                         generativeqc::core::kSphericalBasis);
  const auto cabs = make_system(
      atoms,
      {{0, 0, {{0.9, 1.0}}}, {0, 1, {{0.65, 1.0}}}, {1, 0, {{1.6, 1.0}}}, {1, 1, {{0.9, 1.0}}}},
      generativeqc::core::kSphericalBasis);
  const auto aux = make_system(atoms,
                               {{0, 0, {{24.0, 1.0}}},
                                {0, 0, {{7.0, 1.0}}},
                                {0, 0, {{2.0, 1.0}}},
                                {0, 0, {{0.5, 1.0}}},
                                {0, 1, {{10.0, 1.0}}},
                                {0, 1, {{2.6, 1.0}}},
                                {0, 1, {{0.7, 1.0}}},
                                {0, 2, {{4.0, 1.0}}},
                                {0, 2, {{1.1, 1.0}}},
                                {1, 0, {{8.0, 1.0}}},
                                {1, 0, {{1.8, 1.0}}},
                                {1, 0, {{0.4, 1.0}}},
                                {1, 1, {{1.2, 1.0}}}},
                               generativeqc::core::kSphericalBasis);
  require(generativeqc::integrals::attach_small_core_mdf_ecp(obs) == 1, "must attach Br ECP10MDF");
  verify_molecule_forces("#3199/#3200/#3204 HBr (ECP10MDF)", obs, cabs, aux, nullptr, {5}, 5.0e-4,
                         1.0e-7);
}

}  // namespace

int main() {
  test_h2_degenerate_cabs_forces();
  test_lih_separate_jk_and_corr_df_forces();
  test_hbr_ecp_f12_forces();
  std::cout << "All #3199/#3200 analytic F12 nuclear force tests passed!\n";
  return 0;
}
