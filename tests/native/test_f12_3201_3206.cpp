#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "generativeqc/f12.h"
#include "generativeqc/generativeqc.h"
#include "molecule/basis.hpp"
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_focal.hpp"
#include "posthf/f12_molecular.hpp"

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_f12_3201_3206 failure: " + message);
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
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(sys, detail, 4) == GENERATIVEQC_STATUS_SUCCESS,
      "validate_and_normalize failed: " + detail);
  return sys;
}

void build_h2o_systems(generativeqc::core::System& obs, generativeqc::core::System& obs_hi,
                       generativeqc::core::System& cabs, generativeqc::core::System& aux) {
  const std::vector<generativeqc::core::Atom> atoms{
      {8, {0.0, 0.0, 0.0}, 0},
      {1, {0.0, 1.43, 1.11}, 0},
      {1, {0.0, -1.43, 1.11}, 0},
  };
  const std::vector<generativeqc::core::Shell> obs_shells{
      {0, 0, {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}}},
      {0, 0, {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}, {0.3803890, 0.70011547}}},
      {0, 1, {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}, {0.3803890, 0.39195739}}},
      {1, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
      {1, 0, {{0.45, 1.0}}},
      {2, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
      {2, 0, {{0.45, 1.0}}},
  };
  std::vector<generativeqc::core::Shell> obs_hi_shells = obs_shells;
  obs_hi_shells.push_back({0, 1, {{0.22, 1.0}}});
  obs_hi_shells.push_back({1, 1, {{0.80, 1.0}}});
  obs_hi_shells.push_back({2, 1, {{0.80, 1.0}}});

  const std::vector<generativeqc::core::Shell> cabs_shells{
      {0, 0, {{2.2, 1.0}}},
      {0, 1, {{1.8, 1.0}}},
      {1, 0, {{1.6, 1.0}}},
      {2, 0, {{1.6, 1.0}}},
  };
  const std::vector<generativeqc::core::Shell> aux_shells{
      {0, 0, {{80.0, 1.0}}}, {0, 0, {{16.0, 1.0}}}, {0, 0, {{3.2, 1.0}}}, {0, 0, {{0.65, 1.0}}},
      {0, 1, {{6.0, 1.0}}},  {0, 1, {{1.5, 1.0}}},  {0, 1, {{0.4, 1.0}}}, {0, 2, {{2.5, 1.0}}},
      {0, 2, {{0.7, 1.0}}},  {1, 0, {{8.0, 1.0}}},  {1, 0, {{1.8, 1.0}}}, {1, 0, {{0.4, 1.0}}},
      {1, 1, {{1.2, 1.0}}},  {2, 0, {{8.0, 1.0}}},  {2, 0, {{1.8, 1.0}}}, {2, 0, {{0.4, 1.0}}},
      {2, 1, {{1.2, 1.0}}},
  };

  obs = make_system(atoms, obs_shells, generativeqc::core::kSphericalBasis);
  obs_hi = make_system(atoms, obs_hi_shells, generativeqc::core::kSphericalBasis);
  cabs = make_system(atoms, cabs_shells, generativeqc::core::kSphericalBasis);
  aux = make_system(atoms, aux_shells, generativeqc::core::kSphericalBasis);
}

void test_3201_df_ccsd_pyscf_oracle_and_f12b() {
  generativeqc::core::System obs, obs_hi, cabs, aux;
  build_h2o_systems(obs, obs_hi, cabs, aux);

  // 1. Exact PySCF DF-RCCSD(T) parity (enable_f12 = false) with multi-chunk AOT ladder tiling.
  generativeqc::f12::MolecularDfCcsdF12Options conv_opts{};
  conv_opts.enable_f12 = false;
  conv_opts.triples_model = generativeqc::f12::F12TriplesModel::ConventionalT;
  conv_opts.ladder_aux_tile = 4;  // force multi-chunk bounded streaming!
  conv_opts.v_tile_size = 2;
  const auto conv =
      generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, conv_opts);

  constexpr double kPyscfHf = -74.98068759890894;
  constexpr double kPyscfCcsd = -0.05099202672725;
  constexpr double kPyscfT = -0.00007297956845;
  const double err_hf = std::abs(conv.hf_energy - kPyscfHf);
  const double err_cc = std::abs(conv.ccsd_conventional_corr_energy - kPyscfCcsd);
  const double err_t = std::abs(conv.triples_energy - kPyscfT);
  std::cout << "[INFO] #3201 H2O DF-RCCSD(T) vs PySCF: err_HF=" << err_hf << " err_CCSD=" << err_cc
            << " err_(T)=" << err_t << " Ha\n";
  require(err_hf < 1.0e-10 && err_cc < 1.0e-10 && err_t < 1.0e-10,
          "DF-RCCSD(T) zero-geminal parity against PySCF exceeded 1e-10 Ha");
  std::cout << "[PASS] #3201 H2O DF-RCCSD(T) matches PySCF oracle to <1e-10 Ha (iters="
            << conv.ccsd_iterations << ", work=" << conv.contraction_work << ")\n";

  // 2. Native DF-CCSD-F12b + (T) / (T+) / Köhn (T)-F12 on shared reference/CABS/DF space.
  const auto mp2_ref = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux);

  generativeqc::f12::MolecularDfCcsdF12Options f12b_opts{};
  f12b_opts.enable_f12 = true;
  f12b_opts.ladder_aux_tile = 5;
  f12b_opts.v_tile_size = 2;

  f12b_opts.triples_model = generativeqc::f12::F12TriplesModel::ConventionalT;
  const auto res_t =
      generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, f12b_opts);
  f12b_opts.triples_model = generativeqc::f12::F12TriplesModel::TPlus;
  const auto res_tp =
      generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, f12b_opts);
  f12b_opts.triples_model = generativeqc::f12::F12TriplesModel::KohnTf12EnergyOnly;
  const auto res_kohn =
      generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, f12b_opts);

  require(std::abs(res_t.mp2_ordinary_energy - mp2_ref.mp2_ordinary_energy) < 1.0e-12 &&
              std::abs(res_t.mp2_f12_correction_energy - mp2_ref.f12_correction_energy) < 1.0e-12,
          "CCSD-F12b must reuse identical MP2-F12 reference/CABS/DF energies");
  require(res_t.ccsd_f12b_corr_energy - conv.ccsd_conventional_corr_energy < -1.0e-3,
          "CCSD-F12b must produce substantial F12 correlation lowering over bare CCSD");
  require(std::abs(res_tp.triples_energy - res_t.triples_energy) > 1.0e-7,
          "(T+) must differ from conventional (T) via F12/MP2 scaling");
  require(std::abs(res_kohn.triples_energy - res_t.triples_energy) > 1.0e-9,
          "Köhn (T)-F12 must include nonzero virtual-CABS coupling");

  // Guard: direct DF-CCSD-F12b entry point must reject analytic force requests for every
  // unsupported triples mode (including None and Köhn (T)-F12).
  for (auto tm :
       {generativeqc::f12::F12TriplesModel::None, generativeqc::f12::F12TriplesModel::ConventionalT,
        generativeqc::f12::F12TriplesModel::TPlus,
        generativeqc::f12::F12TriplesModel::KohnTf12EnergyOnly}) {
    auto force_opts = f12b_opts;
    force_opts.triples_model = tm;
    force_opts.mp2_f12.compute_forces = true;
    bool threw_force = false;
    try {
      (void)generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, force_opts);
    } catch (const std::invalid_argument&) {
      threw_force = true;
    }
    require(threw_force, "DF-CCSD-F12b must reject unsupported analytic force requests");
  }

  std::cout << "[PASS] #3201/#3202 H2O DF-CCSD-F12b E_corr=" << res_t.ccsd_f12b_corr_energy
            << " Δ(CCSD-F12b - MP2-F12)=" << res_t.delta_ccsd_f12b_energy
            << " E_(T)=" << res_t.triples_energy << " E_(T+)=" << res_tp.triples_energy
            << " E_Kohn=" << res_kohn.triples_energy << " Ha\n";
}

void test_3206_focal_cbs_analytic_forces_and_same_root_fd() {
  generativeqc::core::System obs_lo, obs_hi, cabs, aux;
  build_h2o_systems(obs_lo, obs_hi, cabs, aux);

  // 1. Full two-point CBS (n=2 -> n=3, exp(-1.63 n) HF+CABS, n^-3 MP2-F12) + ΔCV + ΔSR (DLU-X2C)
  //    analytic forces via build-time AOT f12_focal_combine verified against Richardson FD!
  generativeqc::f12::F12FocalRequest req{};
  req.primary_slot = {obs_lo, cabs, aux, std::nullopt, 2, 1.0};
  req.high_cardinal_slot = generativeqc::f12::F12BasisSlot{obs_hi, cabs, aux, std::nullopt, 3, 1.1};
  req.hf_cbs_alpha = 1.63;
  req.corr_cbs_exponent = 3.0;
  generativeqc::f12::F12CorrectionOptions cv_opts{};
  cv_opts.n_frozen_valence = 1;
  req.delta_cv_slot = generativeqc::f12::F12AdditiveSlot{obs_lo, aux, cv_opts};
  generativeqc::f12::F12CorrectionOptions sr_opts{};
  sr_opts.n_frozen_valence = 1;
  sr_opts.x2c.dlu = true;
  sr_opts.x2c.uncontract = true;
  req.delta_sr_slot = generativeqc::f12::F12AdditiveSlot{obs_lo, aux, sr_opts};
  req.compute_forces = true;

  const auto ana = generativeqc::f12::execute_f12_focal_cpu(req);
  require(ana.components.size() == 6, "expected 6 linear focal components");
  const auto fd =
      generativeqc::f12::evaluate_focal_richardson_fd_forces_cpu(req, {2, 4, 5}, 5.0e-4, 0.99);
  double max_err = 0.0;
  for (std::size_t coord : {std::size_t{2}, std::size_t{4}, std::size_t{5}}) {
    const double err = std::abs(ana.total_forces[coord] - fd.forces[coord]);
    require(std::isfinite(ana.total_forces[coord]) && std::isfinite(fd.forces[coord]) &&
                std::isfinite(err),
            "Focal CBS + ΔCV + ΔSR force comparison encountered non-finite value");
    max_err = std::max(max_err, err);
  }
  require(max_err < 1.0e-8,
          "Focal CBS + ΔCV + ΔSR analytic force FD mismatch: " + std::to_string(max_err));
  require(fd.min_observed_singular_value > 0.999,
          "same-root SVD overlap should remain >0.999 across 5e-4 bohr displacements");
  std::cout << "[PASS] #3206 Two-point CBS (n=2,3) + ΔCV + ΔSR focal E=" << ana.total_energy
            << " Ha, analytic vs Richardson FD max_err=" << max_err
            << " Eh/bohr, min_sigma=" << fd.min_observed_singular_value << "\n";

  // 2. Energy-only displacement mode with DF-CCSD-F12b + Köhn (T)-F12 + same-root guards.
  generativeqc::f12::F12FocalRequest cc_req{};
  cc_req.primary_slot = {obs_lo, cabs, aux, std::nullopt, 2, 1.0};
  cc_req.ccsd_slot = generativeqc::f12::F12BasisSlot{obs_lo, cabs, aux, std::nullopt, 2, 1.0};
  cc_req.ccsd_enable_f12 = true;
  cc_req.triples_model = generativeqc::f12::F12TriplesModel::KohnTf12EnergyOnly;
  cc_req.compute_forces = true;
  bool threw_analytic_kohn = false;
  try {
    (void)generativeqc::f12::execute_f12_focal_cpu(cc_req);
  } catch (const std::invalid_argument&) {
    threw_analytic_kohn = true;
  }
  require(threw_analytic_kohn, "Focal transaction must reject analytic forces with Köhn (T)-F12");

  // Guard: mismatched ordered geometry across slots must be rejected before running any slot.
  {
    auto bad_geom = req;
    bad_geom.compute_forces = false;
    bad_geom.high_cardinal_slot->obs_system.atoms[0].position[2] += 0.25;
    bool threw_geom = false;
    try {
      (void)generativeqc::f12::execute_f12_focal_cpu(bad_geom);
    } catch (const std::invalid_argument&) {
      threw_geom = true;
    }
    require(threw_geom, "Focal transaction must reject mismatched slot geometry");

    auto bad_card = req;
    bad_card.compute_forces = false;
    bad_card.primary_slot.cardinal = -2;
    bool threw_card = false;
    try {
      (void)generativeqc::f12::execute_f12_focal_cpu(bad_card);
    } catch (const std::invalid_argument&) {
      threw_card = true;
    }
    require(threw_card, "Focal transaction must reject nonpositive primary CBS cardinal");
  }

  cc_req.compute_forces = false;
  const auto cc_fd =
      generativeqc::f12::evaluate_focal_richardson_fd_forces_cpu(cc_req, {2}, 5.0e-4, 0.99);
  require(std::isfinite(cc_fd.forces[2]) && cc_fd.min_observed_singular_value > 0.999 &&
              cc_fd.displacement_evaluations == 4,
          "Energy-only CCSD-F12b + Köhn (T)-F12 Richardson FD failed");
  std::cout << "[PASS] #3206 Energy-only CCSD-F12b + Köhn (T)-F12 focal E="
            << cc_fd.reference_energy << " Ha, O-z FD force=" << cc_fd.forces[2]
            << " Eh/bohr, min_sigma=" << cc_fd.min_observed_singular_value << "\n";

  // 3. Same-root continuity negative tests: CABS rank mismatch & orthogonalized root switch.
  const auto diag_rank = generativeqc::f12::check_same_root_continuity_cpu(
      obs_lo, ana.primary_mo_coefficients_obs, ana.primary_n_occ, ana.primary_n_cabs, obs_lo,
      ana.primary_mo_coefficients_obs, ana.primary_n_cabs - 1, 0.99, false);
  require(!diag_rank.cabs_rank_matched && !diag_rank.passed,
          "CABS rank change must fail same-root check");

  std::vector<double> switched_mo = ana.primary_mo_coefficients_obs;
  const std::size_t n_mo = switched_mo.size() / ana.primary_n_obs_ao;
  for (std::size_t mu = 0; mu < ana.primary_n_obs_ao; ++mu) {
    // Swap HOMO (n_occ - 1) with LUMO (n_occ) to simulate an orbital root switch!
    std::swap(switched_mo[mu * n_mo + (ana.primary_n_occ - 1)],
              switched_mo[mu * n_mo + ana.primary_n_occ]);
  }
  const auto diag_switch = generativeqc::f12::check_same_root_continuity_cpu(
      obs_lo, ana.primary_mo_coefficients_obs, ana.primary_n_occ, ana.primary_n_cabs, obs_lo,
      switched_mo, ana.primary_n_cabs, 0.99, false);
  require(diag_switch.min_occupied_singular_value < 1.0e-6 && !diag_switch.passed,
          "HOMO/LUMO root switch must drop sigma_min to ~0 and fail same-root check");
  std::cout << "[PASS] #3206 Same-root continuity guards verified (rank-drop & root-switch sigma="
            << diag_switch.min_occupied_singular_value << ")\n";
}

void test_c_api_f12_forces_v1() {
  generativeqc_context_descriptor cdesc{};
  cdesc.struct_size = sizeof(cdesc);
  cdesc.abi_version = GENERATIVEQC_ABI_VERSION;
  cdesc.device_id = 0;
  cdesc.backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
  generativeqc_context* ctx = nullptr;
  require(
      generativeqc_context_create(&cdesc, &ctx) == GENERATIVEQC_STATUS_SUCCESS && ctx != nullptr,
      "context create");

  const std::vector<generativeqc_atom> atoms{{1, 0.0, 0.0, 0.0}, {1, 0.0, 0.0, 1.40}};
  auto make_c_sys =
      [&](const std::vector<std::tuple<uint32_t, uint32_t, std::vector<std::pair<double, double>>>>&
              shell_specs) {
        std::vector<generativeqc_shell> shells;
        std::vector<generativeqc_primitive> prims;
        for (const auto& [atom_idx, l, ps] : shell_specs) {
          generativeqc_shell sh{};
          sh.atom_index = atom_idx;
          sh.angular_momentum = l;
          sh.primitive_offset = static_cast<uint32_t>(prims.size());
          sh.primitive_count = static_cast<uint32_t>(ps.size());
          shells.push_back(sh);
          for (const auto& [e, c] : ps) {
            prims.push_back(generativeqc_primitive{e, c});
          }
        }
        generativeqc_system_descriptor sdesc{};
        sdesc.struct_size = sizeof(sdesc);
        sdesc.abi_version = GENERATIVEQC_ABI_VERSION;
        sdesc.atoms = atoms.data();
        sdesc.atom_count = static_cast<uint32_t>(atoms.size());
        sdesc.shells = shells.data();
        sdesc.shell_count = static_cast<uint32_t>(shells.size());
        sdesc.primitives = prims.data();
        sdesc.primitive_count = static_cast<uint32_t>(prims.size());
        sdesc.charge = 0;
        sdesc.multiplicity = 1;
        sdesc.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
        generativeqc_system* s = nullptr;
        require(generativeqc_system_create(ctx, &sdesc, &s) == GENERATIVEQC_STATUS_SUCCESS &&
                    s != nullptr,
                "system create");
        return s;
      };

  auto* c_obs = make_c_sys({
      {0, 0, {{3.42525, 0.5}, {0.62391, 0.5}}},
      {0, 0, {{0.16885, 1.0}}},
      {1, 0, {{3.42525, 0.5}, {0.62391, 0.5}}},
      {1, 0, {{0.16885, 1.0}}},
  });
  auto* c_cabs = make_c_sys({
      {0, 0, {{1.8, 1.0}}},
      {0, 1, {{0.95, 1.0}}},
      {1, 0, {{1.8, 1.0}}},
      {1, 1, {{0.95, 1.0}}},
  });
  auto* c_aux = make_c_sys({
      {0, 0, {{6.0, 1.0}}},
      {0, 0, {{1.5, 1.0}}},
      {0, 0, {{0.35, 1.0}}},
      {0, 1, {{1.2, 1.0}}},
      {1, 0, {{6.0, 1.0}}},
      {1, 0, {{1.5, 1.0}}},
      {1, 0, {{0.35, 1.0}}},
      {1, 1, {{1.2, 1.0}}},
  });

  generativeqc_df_mp2_f12_descriptor_v1 desc{};
  desc.struct_size = sizeof(desc);
  desc.abi_version = GENERATIVEQC_ABI_VERSION;
  desc.orbital_system = c_obs;
  desc.cabs_system = c_cabs;
  desc.auxiliary_system = c_aux;
  desc.slater_beta = 1.0;

  generativeqc_df_mp2_f12_result_v1 out{};
  out.struct_size = sizeof(out);
  out.abi_version = GENERATIVEQC_ABI_VERSION;
  std::array<double, 6> tot_f{}, hf_f{}, cabs_f{}, mp2_f{}, f12_f{};
  require(generativeqc_df_mp2_f12_forces_v1(ctx, &desc, 6, &out, tot_f.data(), hf_f.data(),
                                            cabs_f.data(), mp2_f.data(),
                                            f12_f.data()) == GENERATIVEQC_STATUS_SUCCESS,
          "generativeqc_df_mp2_f12_forces_v1 failed");

  // Guard: overlapping non-NULL force output buffers must be rejected before writing outputs.
  const double sentinel_e = -999.0;
  out.total_energy = sentinel_e;
  tot_f[0] = 123.0;
  require(
      generativeqc_df_mp2_f12_forces_v1(ctx, &desc, 6, &out, tot_f.data(), tot_f.data(), nullptr,
                                        nullptr, nullptr) == GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
          out.total_energy == sentinel_e && tot_f[0] == 123.0,
      "C API must reject overlapping force output buffers without modifying outputs");
  require(generativeqc_df_mp2_f12_forces_v1(ctx, &desc, 6, &out, tot_f.data(), hf_f.data(),
                                            cabs_f.data(), mp2_f.data(),
                                            f12_f.data()) == GENERATIVEQC_STATUS_SUCCESS,
          "generativeqc_df_mp2_f12_forces_v1 failed on disjoint buffers");

  // Verify translational invariance sum_A F_A = 0 and component additivity.
  for (std::size_t axis = 0; axis < 3; ++axis) {
    require(std::abs(tot_f[axis] + tot_f[3 + axis]) < 1.0e-12,
            "C API total force translational invariance failed");
  }
  for (std::size_t k = 0; k < 6; ++k) {
    require(std::abs(tot_f[k] - (hf_f[k] + cabs_f[k] + mp2_f[k] + f12_f[k])) < 1.0e-14,
            "C API component force sum mismatch");
  }
  std::cout << "[PASS] C API generativeqc_df_mp2_f12_forces_v1 H2 E_tot=" << out.total_energy
            << " Ha, F_z=" << tot_f[5] << " Eh/bohr\n";

  generativeqc_system_destroy(c_obs);
  generativeqc_system_destroy(c_cabs);
  generativeqc_system_destroy(c_aux);
  generativeqc_context_destroy(ctx);
}

}  // namespace

int main() {
  test_3201_df_ccsd_pyscf_oracle_and_f12b();
  test_3206_focal_cbs_analytic_forces_and_same_root_fd();
  test_c_api_f12_forces_v1();
  std::cout << "All #3201 and #3206 native DF-CCSD-F12b & focal-point tests passed!\n";
  return 0;
}
