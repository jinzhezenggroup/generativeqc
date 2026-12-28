#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "integrals/ecp.hpp"
#include "integrals/ecp_f12_catalog.hpp"
#include "integrals/ecp_workers.hpp"
#include "integrals/x2c_1e.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_bar_q.hpp"
#include "posthf/f12_cabs_response.hpp"
#include "posthf/f12_canonical_response.hpp"
#include "posthf/f12_corrections.hpp"
#include "posthf/f12_molecular.hpp"
#include "response/resident_krylov.hpp"
#include "response/resident_minres.hpp"
#include "tensor/cpu_linalg.hpp"

#if GENERATIVEQC_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_f12_3531 failure: " + message);
  }
}

void require_near(double actual, double ref, double tol, const std::string& label) {
  require(std::isfinite(actual) && std::isfinite(ref), label + " contains non-finite value");
  const double err = std::abs(actual - ref);
  require(std::isfinite(err) && err <= tol, label + " mismatch: actual=" + std::to_string(actual) +
                                                " ref=" + std::to_string(ref) +
                                                " err=" + std::to_string(err));
}

generativeqc::core::System make_normalized_system(std::vector<generativeqc::core::Atom> atoms,
                                                  std::vector<generativeqc::core::Shell> shells,
                                                  int charge, unsigned multiplicity,
                                                  generativeqc::core::BasisRepresentation rep) {
  generativeqc::core::System sys;
  sys.atoms = std::move(atoms);
  sys.shells = std::move(shells);
  sys.charge = charge;
  sys.multiplicity = multiplicity;
  sys.basis_representation = rep;
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(sys, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "validate_and_normalize failed: " + detail);
  return sys;
}

struct F12Fixture {
  generativeqc::core::System obs;
  generativeqc::core::System cabs;
  generativeqc::core::System aux;
  generativeqc::core::System jk_aux;
};

F12Fixture make_h2o_fixture(double oh_z = 1.107157) {
  const std::vector<generativeqc::core::Atom> atoms{
      {8, {0.0, 0.0, 0.0}, 0},
      {1, {0.0, 1.430428, oh_z}, 0},
      {1, {0.0, -1.430428, oh_z}, 0},
  };
  std::vector<generativeqc::core::Shell> obs_shells{
      {0, 0, {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}}},
      {0, 0, {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}}},
      {0, 0, {{0.380389, 1.0}}},
      {0, 1, {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}}},
      {0, 1, {{0.380389, 1.0}}},
      {1, 0, {{13.01, 0.019685}, {1.962, 0.137977}, {0.4446, 0.478148}}},
      {1, 0, {{0.1220, 1.0}}},
      {2, 0, {{13.01, 0.019685}, {1.962, 0.137977}, {0.4446, 0.478148}}},
      {2, 0, {{0.1220, 1.0}}},
  };
  std::vector<generativeqc::core::Shell> cabs_shells{
      {0, 0, {{0.95, 1.0}}}, {0, 1, {{2.2, 1.0}}}, {0, 2, {{1.15, 1.0}}}, {1, 0, {{1.1, 1.0}}},
      {1, 1, {{0.85, 1.0}}}, {2, 0, {{1.1, 1.0}}}, {2, 1, {{0.85, 1.0}}},
  };
  std::vector<generativeqc::core::Shell> aux_shells;
  for (double e : {80.0, 24.0, 7.5, 2.4, 0.78, 0.25}) aux_shells.push_back({0, 0, {{e, 1.0}}});
  for (double e : {14.0, 4.0, 1.2, 0.35}) aux_shells.push_back({0, 1, {{e, 1.0}}});
  for (double e : {3.2, 0.85}) aux_shells.push_back({0, 2, {{e, 1.0}}});
  for (uint32_t h = 1; h <= 2; ++h) {
    for (double e : {12.0, 3.2, 0.9, 0.25}) aux_shells.push_back({h, 0, {{e, 1.0}}});
    for (double e : {2.2, 0.6}) aux_shells.push_back({h, 1, {{e, 1.0}}});
  }
  std::vector<generativeqc::core::Shell> jk_shells = aux_shells;
  jk_shells.push_back({0, 0, {{160.0, 1.0}}});

  return {
      make_normalized_system(atoms, obs_shells, 0, 1, generativeqc::core::kSphericalBasis),
      make_normalized_system(atoms, cabs_shells, 0, 1, generativeqc::core::kSphericalBasis),
      make_normalized_system(atoms, aux_shells, 0, 1, generativeqc::core::kSphericalBasis),
      make_normalized_system(atoms, jk_shells, 0, 1, generativeqc::core::kSphericalBasis),
  };
}

std::pair<generativeqc::core::System, generativeqc::core::System> make_hbr_ecp_fixture(
    double bond = 2.673) {
  const std::vector<generativeqc::core::Atom> atoms{{35, {0.0, 0.0, 0.0}, 0},
                                                    {1, {0.0, 0.0, bond}, 0}};
  std::vector<generativeqc::core::Shell> obs_shells{
      {0, 0, {{18.5, 0.35}, {6.2, 0.65}}},
      {0, 0, {{2.1, 1.0}}},
      {0, 0, {{0.55, 1.0}}},
      {0, 0, {{0.16, 1.0}}},
      {0, 1, {{12.4, 0.4}, {4.1, 0.6}}},
      {0, 1, {{1.35, 1.0}}},
      {0, 1, {{0.35, 1.0}}},
      {0, 2, {{6.8, 0.45}, {2.1, 0.55}}},
      {0, 2, {{0.62, 1.0}}},
      {1, 0, {{13.01, 0.019685}, {1.962, 0.137977}, {0.4446, 0.478148}}},
      {1, 0, {{0.1220, 1.0}}},
      {1, 1, {{0.727, 1.0}}},
  };
  std::vector<generativeqc::core::Shell> aux_shells;
  for (double e : {36.0, 11.0, 3.4, 1.0, 0.28}) aux_shells.push_back({0, 0, {{e, 1.0}}});
  for (double e : {16.0, 4.8, 1.4, 0.38}) aux_shells.push_back({0, 1, {{e, 1.0}}});
  for (double e : {10.0, 3.0, 0.85}) aux_shells.push_back({0, 2, {{e, 1.0}}});
  for (double e : {4.2, 1.2}) aux_shells.push_back({0, 3, {{e, 1.0}}});
  for (double e : {14.0, 3.5, 0.85, 0.22}) aux_shells.push_back({1, 0, {{e, 1.0}}});
  for (double e : {2.4, 0.65}) aux_shells.push_back({1, 1, {{e, 1.0}}});
  aux_shells.push_back({1, 2, {{1.5, 1.0}}});

  auto obs = make_normalized_system(atoms, obs_shells, 0, 1, generativeqc::core::kSphericalBasis);
  auto aux = make_normalized_system(atoms, aux_shells, 0, 1, generativeqc::core::kSphericalBasis);
  require(generativeqc::integrals::attach_small_core_mdf_ecp(obs) == 1, "attach Br ECP10MDF");
  return {obs, aux};
}

// Test 1: Deterministic fixed-stride CPU ECP radial partitioning & bitwise determinism (#3531).
void test_ecp_strided_workers_and_determinism() {
  using generativeqc::integrals::detail::run_ecp_workers;
  using generativeqc::integrals::detail::strided_radial_partition;

  for (std::size_t total :
       {std::size_t{0}, std::size_t{1}, std::size_t{7}, std::size_t{64}, std::size_t{127}}) {
    for (unsigned nthreads : {1U, 2U, 3U, 8U}) {
      std::vector<unsigned> hits(total, 0U);
      std::size_t min_count = total + 1U;
      std::size_t max_count = 0U;
      for (unsigned tid = 0; tid < nthreads; ++tid) {
        const auto part = strided_radial_partition(total, nthreads, tid);
        std::size_t count = 0;
        if (!part.empty()) {
          require(part.start == tid && part.end == total && part.step == nthreads,
                  "strided_radial_partition returned unexpected parameters");
          for (std::size_t r = part.start; r < part.end; r += part.step) {
            require(r % nthreads == tid, "strided_radial_partition misaligned index");
            ++hits[r];
            ++count;
          }
        }
        min_count = std::min(min_count, count);
        max_count = std::max(max_count, count);
      }
      require(max_count - min_count <= 1U, "strided_radial_partition must be load-balanced");
      for (std::size_t r = 0; r < total; ++r) {
        require(hits[r] == 1U, "strided_radial_partition must cover [0, total) exactly once");
      }
    }
  }

  // Zero workers must be a clean no-op, and every logical tid in [0, nthreads) must run once.
  bool zero_ran = false;
  run_ecp_workers(0U, [&](unsigned, const std::atomic<bool>&) { zero_ran = true; });
  require(!zero_ran, "run_ecp_workers(0) must not invoke callback");
  for (unsigned nthreads : {1U, 2U, 5U, 12U}) {
    std::vector<unsigned> seen(nthreads, 0U);
    run_ecp_workers(nthreads, [&](unsigned tid, const std::atomic<bool>&) {
      require(tid < nthreads, "run_ecp_workers tid out of bounds");
      seen[tid] += 1U;
    });
    for (unsigned tid = 0; tid < nthreads; ++tid) {
      require(seen[tid] == 1U, "run_ecp_workers must execute every logical tid exactly once");
    }
  }

  // Worker exception propagation test.
  bool caught = false;
  try {
    run_ecp_workers(4U, [](unsigned tid, const std::atomic<bool>&) {
      if (tid == 2U) throw std::runtime_error("synthetic worker error");
    });
  } catch (const std::runtime_error&) {
    caught = true;
  }
  require(caught, "run_ecp_workers must propagate worker exceptions");

  // Bitwise determinism across repeated multithreaded CPU ECP runs on HBr (ECP10MDF).
  const auto [hbr_obs, _hbr_aux] = make_hbr_ecp_fixture();
  const auto ecp1 = generativeqc::integrals::ecp_integrals(hbr_obs, 32, 16, true);
  const auto ecp2 = generativeqc::integrals::ecp_integrals(hbr_obs, 32, 16, true);
  require(ecp1.local.size() == ecp2.local.size() && !ecp1.local.empty(), "ECP local size");
  require(
      std::memcmp(ecp1.local.data(), ecp2.local.data(), ecp1.local.size() * sizeof(double)) == 0,
      "ECP local must be bitwise deterministic");
  require(std::memcmp(ecp1.nonlocal.data(), ecp2.nonlocal.data(),
                      ecp1.nonlocal.size() * sizeof(double)) == 0,
          "ECP nonlocal must be bitwise deterministic");
  require(std::memcmp(ecp1.nonlocal_derivative.data(), ecp2.nonlocal_derivative.data(),
                      ecp1.nonlocal_derivative.size() * sizeof(double)) == 0,
          "ECP nonlocal derivative must be bitwise deterministic");
  std::cout << "[PASS] #3531 deterministic fixed-stride CPU ECP workers & bitwise determinism\n";
}

// Test 2: Hard host_budget_mib adaptive auxiliary row tiling & HostBudgetCapacityError (#3531).
void test_host_budget_tiling_and_capacity_error() {
  const auto fix = make_h2o_fixture();

  // 2a. Shared JK/corr auxiliary: untiled vs tiled (max_aux_tile_rows = 8) E+F parity.
  generativeqc::f12::MolecularDfMp2F12Options untiled_opts{};
  untiled_opts.compute_forces = true;
  const auto untiled =
      generativeqc::f12::compute_molecular_df_mp2_f12_cpu(fix.obs, fix.cabs, fix.aux, untiled_opts);
  require(untiled.aux_tile_count_jk == 1 && untiled.aux_tile_count_corr == 1,
          "default untiled run must use 1 tile");

  generativeqc::f12::MolecularDfMp2F12Options tiled_opts = untiled_opts;
  tiled_opts.max_aux_tile_rows = 8;
  const auto tiled =
      generativeqc::f12::compute_molecular_df_mp2_f12_cpu(fix.obs, fix.cabs, fix.aux, tiled_opts);
  require(tiled.aux_tile_count_jk > 1 && tiled.aux_tile_count_corr > 1,
          "tiled run must split auxiliary shells into multiple tiles");
  require_near(tiled.hf_energy, untiled.hf_energy, 1.0e-13, "tiled HF energy");
  require_near(tiled.cabs_singles_energy, untiled.cabs_singles_energy, 1.0e-13,
               "tiled CABS energy");
  require_near(tiled.mp2_ordinary_energy, untiled.mp2_ordinary_energy, 1.0e-13, "tiled MP2 energy");
  require_near(tiled.f12_correction_energy, untiled.f12_correction_energy, 1.0e-13,
               "tiled F12 energy");
  for (std::size_t c = 0; c < untiled.total_forces.size(); ++c) {
    require_near(tiled.total_forces[c], untiled.total_forces[c], 1.0e-12,
                 "tiled total force coord " + std::to_string(c));
    require_near(tiled.cabs_singles_forces[c], untiled.cabs_singles_forces[c], 1.0e-12,
                 "tiled CABS force coord " + std::to_string(c));
    require_near(tiled.f12_correction_forces[c], untiled.f12_correction_forces[c], 1.0e-12,
                 "tiled F12 force coord " + std::to_string(c));
  }

  // This budget fits the regular frame's one AO response matrix and a panel.
  // Reserving a second matrix unconditionally rejects the force calculation.
  auto regular_opts = untiled_opts;
  regular_opts.host_memory_budget_bytes = 773000;
  const auto regular =
      generativeqc::f12::compute_molecular_df_mp2_f12_cpu(fix.obs, fix.cabs, fix.aux, regular_opts);
  require(regular.aux_tile_count_jk > 1 && regular.aux_tile_count_corr > 1,
          "tight regular RHF budget must select auxiliary tiling");
  require_near(regular.total_energy, untiled.total_energy, 1.0e-13,
               "regular RHF tight-budget energy");
  for (std::size_t c = 0; c < untiled.total_forces.size(); ++c) {
    require_near(regular.total_forces[c], untiled.total_forces[c], 1.0e-12,
                 "regular RHF tight-budget force");
  }

  // A weak projected CABS mode requires two words. The budget admits one
  // matrix and a panel, so the frame-dependent check must reject the force call.
  auto stiff_cabs = fix.cabs;
  stiff_cabs.shells.push_back({0, 0, {{0.376, 1.0}}});
  auto stiff_opts = untiled_opts;
  stiff_opts.host_memory_budget_bytes = 805000;
  bool rejected_stiff = false;
  try {
    (void)generativeqc::f12::compute_molecular_df_mp2_f12_cpu(fix.obs, stiff_cabs, fix.aux,
                                                              stiff_opts);
  } catch (const generativeqc::f12::HostBudgetCapacityError& exc) {
    rejected_stiff = exc.status() == GENERATIVEQC_STATUS_OUT_OF_MEMORY &&
                     exc.required_bytes() > exc.allowed_bytes();
  }
  require(rejected_stiff, "tight stiff RHF budget must account for both AO response words");

  // 2b. Separate JK auxiliary: untiled vs tiled E+F parity.
  untiled_opts.df_jk_aux_system = &fix.jk_aux;
  tiled_opts.df_jk_aux_system = &fix.jk_aux;
  const auto untiled_sep =
      generativeqc::f12::compute_molecular_df_mp2_f12_cpu(fix.obs, fix.cabs, fix.aux, untiled_opts);
  const auto tiled_sep =
      generativeqc::f12::compute_molecular_df_mp2_f12_cpu(fix.obs, fix.cabs, fix.aux, tiled_opts);
  require(tiled_sep.aux_tile_count_jk > 1 && tiled_sep.aux_tile_count_corr > 1,
          "separate-JK tiled run must split both JK and corr tiles");
  require_near(tiled_sep.total_energy, untiled_sep.total_energy, 1.0e-13,
               "separate-JK tiled total energy");
  for (std::size_t c = 0; c < untiled_sep.total_forces.size(); ++c) {
    require_near(tiled_sep.total_forces[c], untiled_sep.total_forces[c], 1.0e-12,
                 "separate-JK tiled total force coord " + std::to_string(c));
  }

  // 2c. Typed HostBudgetCapacityError when budget is below 1 minimum auxiliary shell tile.
  // Construct a wider CABS basis so n_ri_ao >= 120 and widest aux shell = 7 (f shell):
  // min_tile_bytes = 16 * 120^2 * 7 = 1.61 MiB > 0.8 * 1 MiB.
  auto wide_cabs = fix.cabs;
  for (int k = 0; k < 20; ++k) {
    wide_cabs.shells.push_back({0, 2, {{0.4 + 0.25 * static_cast<double>(k), 1.0}}});
  }
  auto wide_aux = fix.aux;
  wide_aux.shells.push_back({0, 3, {{1.5, 1.0}}});  // f shell: width = 7
  generativeqc::f12::MolecularDfMp2F12Options tight_opts{};
  tight_opts.host_budget_mib = 1;
  bool threw_capacity = false;
  try {
    (void)generativeqc::f12::compute_molecular_df_mp2_f12_cpu(fix.obs, wide_cabs, wide_aux,
                                                              tight_opts);
  } catch (const generativeqc::f12::HostBudgetCapacityError& exc) {
    threw_capacity = (exc.status() == GENERATIVEQC_STATUS_OUT_OF_MEMORY) &&
                     (exc.required_bytes() > exc.allowed_bytes());
  }
  require(threw_capacity,
          "host_budget_mib below minimum shell tile must throw typed HostBudgetCapacityError");

  std::cout << "[PASS] #3531 host_budget_mib adaptive auxiliary tiling (" << tiled.aux_tile_count_jk
            << " tiles, exact E+F parity) & typed HostBudgetCapacityError\n";
}

// Test 2b: Open-shell UHF auxiliary-shell tiling (forward + reverse E+F) & honest MO budget
// accounting.
void test_uhf_auxiliary_shell_tiling_and_budget() {
  auto fix = make_h2o_fixture();
  auto make_open_shell = [](generativeqc::core::System s) {
    s.charge = 1;
    s.multiplicity = 2;
    s.electron_count = 9;
    return s;
  };
  const auto obs = make_open_shell(fix.obs);
  const auto cabs = make_open_shell(fix.cabs);
  const auto aux = make_open_shell(fix.aux);
  const auto jk_aux = make_open_shell(fix.jk_aux);

  // Compute exact whole-panel AO bytes & resident MO bytes to pick a narrow
  // host_memory_budget_bytes that triggers multi-tile auxiliary shell streaming purely from
  // host_memory_budget_bytes (without setting max_aux_tile_rows).
  const std::size_t n_ri_ao =
      generativeqc::molecule::ao_count(obs) + generativeqc::molecule::ao_count(cabs);
  const std::size_t n_aux = generativeqc::molecule::ao_count(aux);
  const std::size_t whole_panel_bytes = 2 * sizeof(double) * n_ri_ao * n_ri_ao * n_aux;
  const std::size_t resident_mo_bytes = 9 * n_aux * 9 * n_ri_ao * sizeof(double);
  const std::size_t wide_budget = (resident_mo_bytes + whole_panel_bytes) * 4;
  // Choose allowed = resident_mo_bytes + ~35% of whole_panel_bytes (so 3-4 shell tiles).
  const std::size_t narrow_allowed = resident_mo_bytes + (whole_panel_bytes / 3);
  const std::size_t narrow_budget = (narrow_allowed * 5) / 4;

  // 1. Shared JK/corr auxiliary: wide (untiled) vs narrow (multi-tile) E+F parity.
  generativeqc::f12::MolecularDfMp2F12Options wide_opts{};
  wide_opts.unrestricted = true;
  wide_opts.compute_forces = true;
  wide_opts.host_memory_budget_bytes = wide_budget;
  const auto u_wide =
      generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, wide_opts);
  require(u_wide.aux_tile_count_jk == 1 && u_wide.aux_tile_count_corr == 1,
          "UHF wide budget must execute untiled (1 tile)");
  require(std::abs(u_wide.mp2_ordinary_energy) > 1.0e-3 &&
              std::abs(u_wide.f12_correction_energy) > 1.0e-3,
          "UHF H2O+ fixture must have non-zero correlation energy");

  generativeqc::f12::MolecularDfMp2F12Options narrow_opts = wide_opts;
  narrow_opts.host_memory_budget_bytes = narrow_budget;
  const auto u_narrow =
      generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, narrow_opts);
  require(u_narrow.aux_tile_count_jk > 1 && u_narrow.aux_tile_count_corr > 1,
          "UHF narrow host_memory_budget_bytes must trigger multi-tile streaming");
  require_near(u_narrow.hf_energy, u_wide.hf_energy, 1.0e-12, "UHF tiled HF energy");
  require_near(u_narrow.cabs_singles_energy, u_wide.cabs_singles_energy, 1.0e-12,
               "UHF tiled CABS energy");
  require_near(u_narrow.mp2_ordinary_energy, u_wide.mp2_ordinary_energy, 1.0e-12,
               "UHF tiled MP2 energy");
  require_near(u_narrow.f12_correction_energy, u_wide.f12_correction_energy, 1.0e-12,
               "UHF tiled F12 energy");
  require_near(u_narrow.total_energy, u_wide.total_energy, 1.0e-12, "UHF tiled total energy");
  for (std::size_t c = 0; c < u_wide.total_forces.size(); ++c) {
    require_near(u_narrow.total_forces[c], u_wide.total_forces[c], 1.0e-11,
                 "UHF tiled total force coord " + std::to_string(c));
    require_near(u_narrow.cabs_singles_forces[c], u_wide.cabs_singles_forces[c], 1.0e-11,
                 "UHF tiled CABS force coord " + std::to_string(c));
    require_near(u_narrow.mp2_ordinary_forces[c], u_wide.mp2_ordinary_forces[c], 1.0e-11,
                 "UHF tiled MP2 force coord " + std::to_string(c));
    require_near(u_narrow.f12_correction_forces[c], u_wide.f12_correction_forces[c], 1.0e-11,
                 "UHF tiled F12 force coord " + std::to_string(c));
  }

  // 2. Separate JK auxiliary: wide vs narrow (multi-tile) E+F parity.
  wide_opts.df_jk_aux_system = &jk_aux;
  narrow_opts.df_jk_aux_system = &jk_aux;
  narrow_opts.max_aux_tile_rows = 8;
  const auto u_sep_wide =
      generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, wide_opts);
  const auto u_sep_narrow =
      generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, narrow_opts);
  require(u_sep_narrow.aux_tile_count_jk > 1 && u_sep_narrow.aux_tile_count_corr > 1,
          "UHF separate-JK tiled run must split both JK and corr tiles");
  require_near(u_sep_narrow.total_energy, u_sep_wide.total_energy, 1.0e-12,
               "UHF separate-JK tiled total energy");
  for (std::size_t c = 0; c < u_sep_wide.total_forces.size(); ++c) {
    require_near(u_sep_narrow.total_forces[c], u_sep_wide.total_forces[c], 1.0e-11,
                 "UHF separate-JK tiled force coord " + std::to_string(c));
  }

  // 3. Budget below resident MO + 1 auxiliary shell must throw typed HostBudgetCapacityError.
  generativeqc::f12::MolecularDfMp2F12Options tiny_opts{};
  tiny_opts.unrestricted = true;
  tiny_opts.host_memory_budget_bytes = 1024;
  bool threw = false;
  try {
    static_cast<void>(
        generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, tiny_opts));
  } catch (const generativeqc::f12::HostBudgetCapacityError& exc) {
    threw = (exc.status() == GENERATIVEQC_STATUS_OUT_OF_MEMORY) &&
            (exc.required_bytes() > exc.allowed_bytes());
  }
  require(threw, "UHF budget below resident MO + min tile must throw HostBudgetCapacityError");

  std::cout << "[PASS] UHF auxiliary-shell tiling (jk_tiles=" << u_narrow.aux_tile_count_jk
            << ", corr_tiles=" << u_narrow.aux_tile_count_corr
            << ", exact E+F parity & honest MO budget accounting)\n";
}

// Test 3: Condition-gated Ozaki-4 full-rank CABS overlap cotangent (#3531).
void test_ozaki_cabs_overlap_condition_gating() {
  using generativeqc::f12::cabs_overlap_cotangent_needs_ozaki_cpu;
  using generativeqc::f12::compute_full_rank_cabs_overlap_cotangent_cpu;

  // Build synthetic full-rank SPD overlap S [n, n] with controlled min eigenvalue, exact
  // orthonormal CABS complement C [n, rank], and subspace-invariant cotangent bar_C = 2 u u^T C.
  auto check_synthetic = [](std::size_t n, std::size_t obs, double min_eig, bool expect_ozaki,
                            double slope_rtol) {
    const std::size_t rank = n - obs;
    // Deterministic orthogonal matrix Q via Householder reflections.
    std::vector<double> q(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) q[i * n + i] = 1.0;
    for (std::size_t step = 0; step < 3; ++step) {
      std::vector<double> v(n, 0.0);
      double v2 = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        v[i] = std::sin(1.7 * static_cast<double>(i + 1) + 0.9 * static_cast<double>(step));
        v2 += v[i] * v[i];
      }
      // Q <- Q (I - 2 v v^T / v2)
      for (std::size_t r = 0; r < n; ++r) {
        double qv = 0.0;
        for (std::size_t c = 0; c < n; ++c) qv += q[r * n + c] * v[c];
        const double factor = 2.0 * qv / v2;
        for (std::size_t c = 0; c < n; ++c) q[r * n + c] -= factor * v[c];
      }
    }
    std::vector<double> s(n * n, 0.0);
    for (std::size_t k = 0; k < n; ++k) {
      const double t = static_cast<double>(k) / static_cast<double>(n - 1);
      const double lam = min_eig * std::pow(4.0 / min_eig, t);
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          s[i * n + j] += lam * q[i * n + k] * q[j * n + k];
        }
      }
    }
    // Build full-rank CABS complement C = [-S_oo^{-1} S_ox V; V], V = S_perp^{-1/2}.
    std::vector<double> s_oo(obs * obs, 0.0), s_ox(obs * rank, 0.0), s_xx(rank * rank, 0.0);
    for (std::size_t i = 0; i < obs; ++i) {
      for (std::size_t j = 0; j < obs; ++j) s_oo[i * obs + j] = s[i * n + j];
      for (std::size_t j = 0; j < rank; ++j) s_ox[i * rank + j] = s[i * n + (obs + j)];
    }
    for (std::size_t i = 0; i < rank; ++i) {
      for (std::size_t j = 0; j < rank; ++j) s_xx[i * rank + j] = s[(obs + i) * n + (obs + j)];
    }
    const auto eig_oo = generativeqc::tensor::cpu_symmetric_eigen(s_oo, obs);
    std::vector<double> s_oo_inv(obs * obs, 0.0);
    for (std::size_t k = 0; k < obs; ++k) {
      for (std::size_t i = 0; i < obs; ++i) {
        for (std::size_t j = 0; j < obs; ++j) {
          s_oo_inv[i * obs + j] +=
              eig_oo.vectors[i * obs + k] * eig_oo.vectors[j * obs + k] / eig_oo.values[k];
        }
      }
    }
    std::vector<double> x_lift(obs * rank, 0.0);
    generativeqc::tensor::cpu_gemm('N', 'N', obs, rank, obs, s_oo_inv.data(), s_ox.data(),
                                   x_lift.data(), -1.0, 0.0);
    std::vector<double> s_perp = s_xx;
    generativeqc::tensor::cpu_gemm('T', 'N', rank, rank, obs, s_ox.data(), x_lift.data(),
                                   s_perp.data(), 1.0, 1.0);
    for (std::size_t i = 0; i < rank; ++i) {
      for (std::size_t j = i + 1; j < rank; ++j) {
        const double sym = 0.5 * (s_perp[i * rank + j] + s_perp[j * rank + i]);
        s_perp[i * rank + j] = sym;
        s_perp[j * rank + i] = sym;
      }
    }
    const auto eig_p = generativeqc::tensor::cpu_symmetric_eigen(s_perp, rank);
    std::vector<double> v_mat(rank * rank, 0.0);
    for (std::size_t i = 0; i < rank; ++i) {
      for (std::size_t k = 0; k < rank; ++k) {
        v_mat[i * rank + k] = eig_p.vectors[i * rank + k] / std::sqrt(eig_p.values[k]);
      }
    }
    std::vector<double> top(obs * rank, 0.0);
    generativeqc::tensor::cpu_gemm('N', 'N', obs, rank, rank, x_lift.data(), v_mat.data(),
                                   top.data());
    std::vector<double> frame(n * rank, 0.0);
    for (std::size_t i = 0; i < obs; ++i) {
      for (std::size_t c = 0; c < rank; ++c) frame[i * rank + c] = top[i * rank + c];
    }
    for (std::size_t i = 0; i < rank; ++i) {
      for (std::size_t c = 0; c < rank; ++c) frame[(obs + i) * rank + c] = v_mat[i * rank + c];
    }

    // Choose u = S * w so bar_C = 2 u (u^T C), exact objective f(S) = ||C^T u||^2 = u^T (S^{-1} -
    // O) u, whose exact derivative is df = -w^T dS w + (S_oo^{-1} u_o)^T dS_oo (S_oo^{-1} u_o).
    std::vector<double> w(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) w[i] = 0.1 * std::cos(1.1 * static_cast<double>(i + 1));
    std::vector<double> u(n, 0.0);
    generativeqc::tensor::cpu_gemv('N', n, n, s.data(), w.data(), u.data());
    std::vector<double> ut_c(rank, 0.0);
    generativeqc::tensor::cpu_gemv('T', n, rank, frame.data(), u.data(), ut_c.data());
    std::vector<double> bar_c(n * rank, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t c = 0; c < rank; ++c) bar_c[i * rank + c] = 2.0 * u[i] * ut_c[c];
    }

    const bool needs = cabs_overlap_cotangent_needs_ozaki_cpu(s, obs, n, frame, rank);
    require(needs == expect_ozaki, "Ozaki gate prediction mismatch");
    bool used_ozaki = !expect_ozaki;
    const auto bar_s = compute_full_rank_cabs_overlap_cotangent_cpu(
        s, obs, n, frame, bar_c, rank, generativeqc::f12::kOzakiCabsFrameColNormThreshold,
        generativeqc::f12::kOzakiCabsOverlapCondThreshold, &used_ozaki);
    require(used_ozaki == expect_ozaki, "Ozaki dispatch mismatch");

    // Check exact directional slope along a symmetric perturbation dS = S * R * S.
    std::vector<double> rmat(n * n, 0.0), ds_tmp(n * n, 0.0), ds(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = i; j < n; ++j) {
        const double v =
            0.05 * std::sin(0.7 * static_cast<double>(i + 1) + 1.3 * static_cast<double>(j + 1));
        rmat[i * n + j] = v;
        rmat[j * n + i] = v;
      }
    }
    generativeqc::tensor::cpu_gemm('N', 'N', n, n, n, s.data(), rmat.data(), ds_tmp.data());
    generativeqc::tensor::cpu_gemm('N', 'N', n, n, n, ds_tmp.data(), s.data(), ds.data());

    double actual_slope = 0.0;
    for (std::size_t k = 0; k < n * n; ++k) actual_slope += bar_s[k] * ds[k];
    std::vector<double> ds_w(n, 0.0);
    generativeqc::tensor::cpu_gemv('N', n, n, ds.data(), w.data(), ds_w.data());
    double term1 = 0.0;
    for (std::size_t i = 0; i < n; ++i) term1 += w[i] * ds_w[i];
    std::vector<double> wo(obs, 0.0);
    generativeqc::tensor::cpu_gemv('N', obs, obs, s_oo_inv.data(), u.data(), wo.data());
    double term2 = 0.0;
    for (std::size_t i = 0; i < obs; ++i) {
      for (std::size_t j = 0; j < obs; ++j) term2 += wo[i] * ds[i * n + j] * wo[j];
    }
    const double expected_slope = -term1 + term2;
    const double rel_err =
        std::abs(actual_slope - expected_slope) / std::max(1.0e-13, std::abs(expected_slope));
    require(rel_err <= slope_rtol,
            "full-rank CABS overlap cotangent slope rel_err=" + std::to_string(rel_err));
  };

  check_synthetic(24, 12, 1.0e-3, false, 1.0e-12);
  check_synthetic(24, 12, 2.0e-9, true, 1.0e-7);

  // Verify H2O molecular F12 forces use the fast full-rank CABS overlap cotangent and match FD!
  const auto fix = make_h2o_fixture();
  generativeqc::f12::MolecularDfMp2F12Options opts{};
  opts.compute_forces = true;
  const auto an =
      generativeqc::f12::compute_molecular_df_mp2_f12_cpu(fix.obs, fix.cabs, fix.aux, opts);
  require(!an.used_ozaki_cabs_cotangent, "well-conditioned H2O should skip Ozaki-4");
  opts.compute_forces = false;
  constexpr double h = 5.0e-4;
  auto eval_e = [&](double dz) {
    auto f = make_h2o_fixture();
    f.obs.atoms[1].position[2] += dz;
    f.cabs.atoms[1].position[2] += dz;
    f.aux.atoms[1].position[2] += dz;
    return generativeqc::f12::compute_molecular_df_mp2_f12_cpu(f.obs, f.cabs, f.aux, opts)
        .total_energy;
  };
  const double fd = -(eval_e(-2 * h) - 8 * eval_e(-h) + 8 * eval_e(h) - eval_e(2 * h)) / (12 * h);
  require_near(an.total_forces[5], fd, 1.0e-8,
               "H2O direct full-rank CABS F12 force vs Richardson FD");

  std::cout << "[PASS] #3531 condition-gated Ozaki-4 full-rank CABS overlap cotangent\n";
}

void test_fock_coefficient_adjoint() {
  using generativeqc::f12::detail::project_fock_adjoint;
  // x=(2,-1), dx=(1,3). Compare the derivative of x^T A x to
  // 2 dx^T sym(A) x, using an exactly representable central difference.
  std::vector<double> a{2., 5., -3., 7.};
  auto quadratic = [&](double t) {
    const double x = 2 + t, y = -1 + 3 * t;
    return x * (a[0] * x + a[1] * y) + y * (a[2] * x + a[3] * y);
  };
  const double exact = (quadratic(1.) - quadratic(-1.)) / 2;
  project_fock_adjoint(2, a);
  require(2 * ((2 * a[0] - a[1]) + 3 * (2 * a[2] - a[3])) == exact, "skew AO coefficient VJP");

  a = {2., 1., 1. + 0x1p-52, 3.};
  std::vector<double> low{0., -0x1p-55, 0x1p-56, 0.};
  project_fock_adjoint(2, a, low);
  require(a[1] == 1. && a[1] == a[2] && low[1] == low[2] && low[1] == 0x1p-53 - 0x1p-57,
          "symmetrization lost the average residual");
}

void test_compensated_charge_adjoint() {
  using generativeqc::f12::detail::compute_compensated_bar_q_cpu;
  constexpr double weights[]{1., 1., -1.};
  for (std::size_t cols : {1u, 4u, 7u, 32u, 65u}) {
    std::vector<double> tile(3 * cols, 0x1p60);
    std::vector<double> out(cols + 2, -1.);
    for (std::size_t a = 0; a < cols; ++a) tile[cols + a] = static_cast<double>(a + 1);
    compute_compensated_bar_q_cpu(3, cols, tile.data(), weights, out.data() + 1);
    for (std::size_t a = 0; a < cols; ++a) {
      require(out[a + 1] == tile[cols + a], "compensated charge reduction lost low word");
    }
    require(out.front() == -1. && out.back() == -1., "charge tile overrun");
    compute_compensated_bar_q_cpu(0, cols, nullptr, nullptr, out.data() + 1);
    for (std::size_t a = 0; a < cols; ++a) require(out[a + 1] == 0., "empty charge reduction");
  }
}

void test_resolved_orbital_rotation() {
  using generativeqc::f12::detail::canonical_rotation_density;
  // Two virtual orbitals separated by 2e-6 Eh. With a 6e-14 seed the
  // symmetric off-diagonal response is 1.5e-8. The occupied-virtual
  // element belongs to CPHF and cannot contribute to this block.
  std::vector<double> eps{-1., 0., 2.e-6};
  std::vector<double> l(9, 0.);
  l[1] = 1.;
  l[5] = 6.e-14;
  const auto p = canonical_rotation_density(l, eps, 3, 1);
  require(std::abs(p[5] - 1.5e-8) < 1.e-22 && p[7] == p[5] && p[1] == 0.,
          "small resolved virtual rotation must survive");
  l[5] *= 2.;
  const auto twice = canonical_rotation_density(l, eps, 3, 1);
  require(twice[5] == 2. * p[5], "resolved rotations must be linear in the seed");
  eps[2] = eps[1];
  require(canonical_rotation_density(l, eps, 3, 1)[5] == 0., "degenerate invariant rotation");
  l[5] = 1.;
  bool rejected = false;
  try {
    (void)canonical_rotation_density(l, eps, 3, 0);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  require(rejected, "non-invariant rotation must still fail at degeneracy");

  // A symmetry multiplet of high virtuals may be split by more than
  // 1e-10 Eh while being unresolved at the scale of the two energies.
  eps = {-1., 7.5, 7.5 + 1.4e-10};
  l[5] = 2.e-16;
  require(canonical_rotation_density(l, eps, 3, 1)[5] == 0.,
          "roundoff must not rotate an unresolved high virtual pair");
  l[5] = 0.1;
  rejected = false;
  try {
    (void)canonical_rotation_density(l, eps, 3, 1);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  require(rejected, "high virtual non-invariant rotation must fail closed");
  // The three SiH4 high virtuals straddle an absolute 1e-10 Eh cutoff.
  // All three intra-multiplet directions must be treated together.
  eps = {4.748613545051929, 4.748613545080064, 4.748613545185482};
  l[1] = 2.e-16;
  l[2] = -3.e-16;
  l[5] = 5.e-16;
  const auto multiplet = canonical_rotation_density(l, eps, 3, 0);
  require(multiplet[1] == 0. && multiplet[2] == 0. && multiplet[5] == 0.,
          "virtual multiplet split by absolute cutoff");
  // A distant core level cannot change the resolution of a valence pair.
  eps = {-100., 0.125, 0.125 + 2.e-9};
  l[5] = 2.e-16;
  require(canonical_rotation_density(l, eps, 3, 1)[5] == 0.5 * l[5] / (eps[2] - eps[1]),
          "resolve local gaps independently of deep core levels");
}

void test_rank_truncated_cabs_response() {
  using generativeqc::f12::detail::accumulate_cabs_frame_gradient;
  using generativeqc::f12::detail::build_accurate_cabs_projector;
  using generativeqc::f12::detail::cabs_gemm_hilo_cpu;
  using generativeqc::f12::detail::CabsObjective;
  namespace tensor = generativeqc::tensor;
  constexpr tensor::CpuLinalgPlan plan{tensor::CpuLinalgProvider::scalar};
  constexpr std::size_t no = 2, nx = 3, nr = no + nx, square = nr * nr;
  using ObsBlock = std::array<std::array<double, no>, no>;
  using CrossBlock = std::array<std::array<double, nx>, no>;
  using Spectrum = std::array<double, nx>;
  using Overlap = std::array<double, square>;
  constexpr ObsBlock soo{{{1.25, 0.25}, {0.25, 1.125}}};
  constexpr CrossBlock projector{{{0.375, -0.25, 0.125}, {-0.125, 0.3125, 0.25}}};
  constexpr std::array<Spectrum, nx> modes{{{0.8, 0.6, 0}, {-0.6, 0.8, 0}, {0, 0, 1}}};
  constexpr std::array<double, nr> w{0.625, -0.375, 0.5, -0.75, 0.875};

  // Prescribe P = Soo^-1 Sox and the spectrum of S_perp = Sxx - Sox^T P independently.
  const auto overlap = [&](const Spectrum& lambda) {
    Overlap s{};
    for (std::size_t i = 0; i < no; ++i) {
      for (std::size_t j = 0; j < no; ++j) s[i * nr + j] = soo[i][j];
      for (std::size_t j = 0; j < nx; ++j) {
        s[i * nr + no + j] = s[(no + j) * nr + i] =
            soo[i][0] * projector[0][j] + soo[i][1] * projector[1][j];
      }
    }
    for (std::size_t i = 0; i < nx; ++i) {
      for (std::size_t j = i; j < nx; ++j) {
        double value = s[no + i] * projector[0][j] + s[nr + no + i] * projector[1][j];
        for (std::size_t k = 0; k < nx; ++k) value += lambda[k] * modes[k][i] * modes[k][j];
        s[(no + i) * nr + no + j] = s[(no + j) * nr + no + i] = value;
      }
    }
    return s;
  };
  const auto build = [&](const Overlap& s, double cutoff) {
    return build_accurate_cabs_projector(
        s, no, nx, cutoff, plan, cabs_gemm_hilo_cpu,
        [](std::vector<double> matrix, std::size_t n, const tensor::CpuLinalgPlan& eig_plan) {
          return tensor::cpu_symmetric_eigen(std::move(matrix), n, eig_plan);
        });
  };

  enum Direction { discarded_mix, obs_cabs, obs_obs, retained_mix, ncoord };
  constexpr std::array<const char*, ncoord> directions{
      "retained/discarded mixing", "OBS-CABS overlap", "OBS overlap", "retained mixing"};
  constexpr CrossBlock d_sox{{{0.25, -0.375, 0.125}, {0.25, -0.125, -0.5}}};
  constexpr ObsBlock d_soo{{{0.25, -0.125}, {-0.125, -0.25}}};
  CrossBlock d_soo_p{};
  std::array<double, ncoord * square> ds{};
  const auto entry = [&](Direction dir, std::size_t i, std::size_t j) -> double& {
    return ds[dir * square + i * nr + j];
  };
  for (std::size_t i = 0; i < no; ++i) {
    for (std::size_t j = 0; j < no; ++j) entry(obs_obs, i, j) = d_soo[i][j];
    for (std::size_t j = 0; j < nx; ++j) {
      entry(obs_cabs, i, no + j) = entry(obs_cabs, no + j, i) = d_sox[i][j];
      d_soo_p[i][j] = d_soo[i][0] * projector[0][j] + d_soo[i][1] * projector[1][j];
    }
  }
  for (std::size_t i = 0; i < nx; ++i) {
    for (std::size_t j = 0; j < nx; ++j) {
      entry(discarded_mix, no + i, no + j) = modes[0][i] * modes[1][j] + modes[1][i] * modes[0][j];
      entry(retained_mix, no + i, no + j) = modes[1][i] * modes[2][j] + modes[2][i] * modes[1][j];
      // These Sxx derivatives cancel the first-order changes of S_perp from Sox and Soo.
      for (std::size_t o = 0; o < no; ++o) {
        entry(obs_cabs, no + i, no + j) +=
            d_sox[o][i] * projector[o][j] + projector[o][i] * d_sox[o][j];
        entry(obs_obs, no + i, no + j) -= projector[o][i] * d_soo_p[o][j];
      }
    }
  }
  const auto displaced = [&](Overlap s, std::size_t coord, double step) {
    for (std::size_t i = 0; i < square; ++i) s[i] += step * ds[coord * square + i];
    return s;
  };

  // For W = w w^T, trace(C^T W C) = sum_k (w^T C_k)^2 in any retained frame.
  const auto coefficients = [](const auto& frame) {
    auto c = frame.c_cabs_top;
    for (std::size_t i = 0; i < c.size(); ++i) c[i] += frame.c_cabs_top_lo[i];
    for (std::size_t i = 0; i < frame.v_cabs.size(); ++i) {
      c.push_back(frame.v_cabs[i] + frame.v_cabs_lo[i]);
    }
    return c;
  };
  const auto weights = [&](const std::vector<double>& c, std::size_t rank) {
    std::vector<double> values(rank);
    for (std::size_t i = 0; i < nr; ++i) {
      for (std::size_t k = 0; k < rank; ++k) values[k] += w[i] * c[i * rank + k];
    }
    return values;
  };
  const auto norm_sq = [](const auto& values) {
    return std::inner_product(values.begin(), values.end(), values.begin(), 0.0);
  };

  // Independent two-by-two inverse for the response of w_x - P^T w_o.
  const double det = soo[0][0] * soo[1][1] - soo[0][1] * soo[1][0];
  const std::array<double, no> z{(soo[1][1] * w[0] - soo[0][1] * w[1]) / det,
                                 (soo[0][0] * w[1] - soo[1][0] * w[0]) / det};
  Spectrum tail{}, tail_ox{}, tail_oo{};
  for (std::size_t i = 0; i < nx; ++i) {
    tail[i] = w[no + i];
    for (std::size_t o = 0; o < no; ++o) {
      tail[i] -= w[o] * projector[o][i];
      tail_ox[i] -= z[o] * d_sox[o][i];
      tail_oo[i] += z[o] * d_soo_p[o][i];
    }
  }
  const auto mode_weight = [&](std::size_t k, const Spectrum& values) {
    return std::inner_product(modes[k].begin(), modes[k].end(), values.begin(), 0.0);
  };

  constexpr double h = 2.0e-5;
  const auto check_response = [&](const Spectrum& lambda, double cutoff, std::size_t rank,
                                  const std::string& label) {
    const auto s = overlap(lambda);
    const auto frame = build(s, cutoff);
    require(frame.kept_cabs.size() == rank, label + " CABS rank");
    const auto c = coefficients(frame);
    std::vector<double> sc(nr * rank), gram(rank * rank);
    tensor::cpu_gemm('N', 'N', nr, rank, nr, s.data(), c.data(), sc.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', rank, rank, nr, c.data(), sc.data(), gram.data(), 1.0, 0.0, plan);
    for (std::size_t i = 0; i < no * rank; ++i) {
      require_near(sc[i], 0.0, 2.0e-14, label + " OBS orthogonality");
    }
    for (std::size_t i = 0; i < rank; ++i) {
      for (std::size_t j = 0; j < rank; ++j) {
        require_near(gram[i * rank + j], i == j ? 1.0 : 0.0, 2.0e-14, label + " CABS metric");
      }
    }

    std::array<double, ncoord> exact{};
    Spectrum projected_weight{};
    double expected_value = 0.0;
    for (std::size_t k = 0; k < nx; ++k) {
      projected_weight[k] = mode_weight(k, tail);
      if (lambda[k] <= cutoff) continue;
      const double p_over_lambda = projected_weight[k] / lambda[k];
      expected_value += projected_weight[k] * p_over_lambda;
      exact[obs_cabs] += 2.0 * p_over_lambda * mode_weight(k, tail_ox);
      exact[obs_obs] += 2.0 * p_over_lambda * mode_weight(k, tail_oo);
    }
    const double low_inverse = rank == nx ? 1.0 / lambda[0] : 0.0;
    exact[discarded_mix] = 2.0 * projected_weight[0] * projected_weight[1] *
                           (1.0 / lambda[1] - low_inverse) / (lambda[1] - lambda[0]);
    exact[retained_mix] =
        -2.0 * projected_weight[1] * projected_weight[2] / (lambda[1] * lambda[2]);
    const auto wc = weights(c, rank);
    require_near(norm_sq(wc), expected_value, 2.0e-14, label + " trace(C^T W C)");

    std::vector<double> bar_top(no * rank), bar_bottom(nx * rank);
    for (std::size_t k = 0; k < rank; ++k) {
      for (std::size_t i = 0; i < no; ++i) bar_top[i * rank + k] = 2.0 * w[i] * wc[k];
      for (std::size_t i = 0; i < nx; ++i) bar_bottom[i * rank + k] = 2.0 * w[no + i] * wc[k];
    }
    const std::vector<double> zeros_top(no * rank), zeros_bottom(nx * rank);
    std::array<double, ncoord> gradient{};
    accumulate_cabs_frame_gradient(frame, s, ds, no, nx, bar_top, zeros_top, bar_bottom,
                                   zeros_bottom, gradient, plan, cabs_gemm_hilo_cpu, nullptr,
                                   CabsObjective::invariant_subspace);

    for (std::size_t d = 0; d < ncoord; ++d) {
      const auto test = label + " " + directions[d];
      const auto objective = [&](double step) {
        const auto moved = build(displaced(s, d, step), cutoff);
        require(moved.kept_cabs.size() == rank, test + " FD rank");
        return norm_sq(weights(coefficients(moved), rank));
      };
      const double coarse = (objective(h) - objective(-h)) / (2.0 * h);
      const double fine = (objective(h / 2.0) - objective(-h / 2.0)) / h;
      require_near(gradient[d], exact[d], 2.0e-13, test + " analytic slope");
      require_near(coarse, exact[d], 2.0e-8, test + " coarse FD slope");
      require_near(fine, exact[d], 5.0e-9, test + " fine FD slope");
      require_near(gradient[d], (4.0 * fine - coarse) / 3.0, 2.0e-10,
                   test + " Richardson FD slope");
      // A frozen retained subspace or a frozen P gives zero for its isolated direction.
      if (rank < nx && d != retained_mix) {
        require(std::abs(fine) > 0.05, test + " must reject a zero slope");
      }
    }
  };

  check_response({0.125, 0.75, 1.375}, 0.25, 2, "truncated CABS");
  check_response({0.125, 0.75, 1.375}, 0.0625, 3, "full-rank CABS");
  check_response({0.125, 0.75, 0.75 + 1.0e-13}, 0.25, 2, "near-degenerate retained CABS");

  // Two small independent cotangents must give the same response separately
  // and after addition. An absolute skew gate would discard each term but
  // retain their sum. The off-diagonal eigenvector derivative is dS_ij/gap.
  {
    constexpr double la = 1.0e-7, lb = 1.2e-7, dx = 1.0e-5;
    const std::array<double, 9> diagonal{1., 0., 0., 0., la, 0., 0., 0., lb};
    const std::array<double, 9> derivative{0., 0., 0., 0., 0., dx, 0., dx, 0.};
    const auto frame = build_accurate_cabs_projector(
        diagonal, 1, 2, 1.0e-8, plan, cabs_gemm_hilo_cpu,
        [](std::vector<double> matrix, std::size_t n, const tensor::CpuLinalgPlan& eigen_plan) {
          return tensor::cpu_symmetric_eigen(std::move(matrix), n, eigen_plan);
        });
    const auto pullback = [&](double skew) {
      const std::array<double, 2> top{};
      const std::array<double, 4> bottom{0., skew / frame.v_cabs[0], 0., 0.}, zero{};
      std::array<double, 1> grad{};
      accumulate_cabs_frame_gradient(frame, diagonal, derivative, 1, 2, top, top, bottom, zero,
                                     grad, plan, cabs_gemm_hilo_cpu);
      return grad[0];
    };
    constexpr double skew = 9.0e-10;
    const double expected = skew * (frame.v_cabs[3] / frame.v_cabs[0]) * dx / (lb - la);
    require_near(pullback(skew), expected, 1.e-18, "small separated CABS rotation");
    require_near(pullback(2 * skew), 2 * pullback(skew), 1.e-18, "linear CABS pullback");
  }

  // At fixed rank a rotation of the retained vectors cannot change a scalar
  // subspace objective. A roundoff-size antisymmetric residue divided by the
  // small resolved gap would otherwise produce a finite force.
  {
    const std::array<double, 9> s{1., 0., 0., 0., 1., 0., 0., 0., 1. + 4.e-12};
    const std::array<double, 9> ds{0., 0., 0., 0., 0., 1., 0., 1., 0.};
    const auto frame = build_accurate_cabs_projector(
        s, 1, 2, 1.e-8, plan, cabs_gemm_hilo_cpu,
        [](std::vector<double> matrix, std::size_t n, const tensor::CpuLinalgPlan& eigen_plan) {
          return tensor::cpu_symmetric_eigen(std::move(matrix), n, eigen_plan);
        });
    require(!generativeqc::f12::detail::needs_cabs_vector_rotation(
                CabsObjective::individual_vectors, 1., 1., 1., 0., 1.),
            "legacy MO vector response must freeze an unresolved rotation");
    const auto rotate = [&](double seed, CabsObjective objective) {
      const std::array<double, 2> top{};
      const std::array<double, 4> bottom{0., seed / frame.v_cabs[0], -seed / frame.v_cabs[3], 0.};
      const std::array<double, 4> zero{};
      std::array<double, 1> grad{};
      accumulate_cabs_frame_gradient(frame, s, ds, 1, 2, top, top, bottom, zero, grad, plan,
                                     cabs_gemm_hilo_cpu, nullptr, objective);
      return grad[0];
    };
    require(std::abs(rotate(1.e-16, CabsObjective::individual_vectors)) > 1.e-5,
            "the control must resolve individual CABS vectors");
    require_near(rotate(1.e-16, CabsObjective::invariant_subspace), 0., 1.e-20,
                 "retained CABS rotation must not amplify roundoff");
    bool rejected = false;
    try {
      (void)rotate(1.e-7, CabsObjective::invariant_subspace);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    require(rejected, "a non-invariant CABS seed must be rejected");
  }

  constexpr double small_cutoff = 1.0e-8;
  for (double side : {-1.0, 1.0}) {
    const double low = small_cutoff + side * 1.0e-11;
    const auto s = overlap({low, 0.75, 1.375});
    const std::size_t rank = side < 0.0 ? 2 : 3;
    for (double step : {-1.0e-7, -5.0e-8, 0.0, 5.0e-8, 1.0e-7}) {
      const auto frame = build(displaced(s, discarded_mix, step), small_cutoff);
      require(frame.kept_cabs.size() == rank, "CABS rank changed near the small cutoff");
      require_near(frame.cabs_eig.values.front(), low, 2.0e-14, "near-cutoff CABS eigenvalue");
    }
  }
  std::cout << "[PASS] #3531 rank-truncated CABS frame and overlap cotangent\n";
}

// Test 4: Resident MINRES unit contract + CPU/CUDA ΔCV & ΔSR parity, warm-start, & Richardson FD.
void test_minres_and_delta_cv_sr() {
  // 4a. Direct test of solve_minres_resident on indefinite symmetric matrix + breakdown detection.
  {
    class DenseMinresBackend final : public generativeqc::response::ResidentKrylovBackend {
     public:
      DenseMinresBackend(std::vector<double> a, std::vector<double> inv_m, std::size_t n)
          : n_(n),
            a_(std::move(a)),
            inv_m_(std::move(inv_m)),
            slots_(generativeqc::response::kMinresVectorSlots, std::vector<double>(n, 0.0)) {}
      std::size_t dimension() const noexcept override { return n_; }
      std::size_t vector_slots() const noexcept override { return slots_.size(); }
      std::size_t owned_resident_bytes() const noexcept override { return slots_.size() * n_ * 8; }
      void upload(std::size_t s, std::span<const double> v) override {
        std::copy(v.begin(), v.end(), slots_[s].begin());
      }
      void download(std::size_t s, std::span<double> v) override {
        std::copy(slots_[s].begin(), slots_[s].end(), v.begin());
      }
      void zero(std::size_t s) override { std::fill(slots_[s].begin(), slots_[s].end(), 0.0); }
      void copy(std::size_t d, std::size_t s) override { slots_[d] = slots_[s]; }
      void scale(std::size_t s, double alpha) override {
        for (double& x : slots_[s]) x *= alpha;
      }
      void axpy(std::size_t d, double alpha, std::size_t s) override {
        for (std::size_t i = 0; i < n_; ++i) slots_[d][i] += alpha * slots_[s][i];
      }
      double dot(std::size_t l, std::size_t r) override {
        double s = 0.0;
        for (std::size_t i = 0; i < n_; ++i) s += slots_[l][i] * slots_[r][i];
        return s;
      }
      double norm(std::size_t s) override { return std::sqrt(dot(s, s)); }
      void apply(std::size_t d, std::size_t s) override {
        for (std::size_t i = 0; i < n_; ++i) {
          double acc = 0.0;
          for (std::size_t j = 0; j < n_; ++j) acc += a_[i * n_ + j] * slots_[s][j];
          slots_[d][i] = acc;
        }
      }
      bool has_right_preconditioner() const noexcept override { return !inv_m_.empty(); }
      void precondition(std::size_t d, std::size_t s) override {
        for (std::size_t i = 0; i < n_; ++i) slots_[d][i] = inv_m_[i] * slots_[s][i];
      }

     private:
      std::size_t n_;
      std::vector<double> a_, inv_m_;
      std::vector<std::vector<double>> slots_;
    };

    // Indefinite symmetric 4x4 matrix A with SPD diagonal preconditioner.
    const std::vector<double> a{
        -3.0, 0.4, -0.2, 0.1, 0.4, 2.5, 0.3, -0.1, -0.2, 0.3, 5.0, 0.2, 0.1, -0.1, 0.2, -1.5,
    };
    const std::vector<double> inv_m{1.0 / 3.0, 1.0 / 2.5, 1.0 / 5.0, 1.0 / 1.5};
    const std::vector<double> rhs{1.2, -0.7, 2.3, 0.5};
    DenseMinresBackend backend(a, inv_m, 4);
    const auto res = generativeqc::response::solve_minres_resident(backend, rhs);
    require(res.converged(), "MINRES must converge on indefinite symmetric 4x4 system");
    const double true_res = generativeqc::response::minres_true_residual(backend, 2);
    require(true_res < 1.0e-11, "MINRES true residual too large: " + std::to_string(true_res));

    // Negative control: indefinite preconditioner must be flagged cleanly.
    const std::vector<double> bad_m{-1.0, -1.0, -1.0, -1.0};
    DenseMinresBackend bad_backend(a, bad_m, 4);
    const auto bad_res = generativeqc::response::solve_minres_resident(bad_backend, rhs);
    require(bad_res.status == generativeqc::response::MinresStatus::IndefinitePreconditioner,
            "indefinite preconditioner must return IndefinitePreconditioner status");

    // Regression 1: Large RHS norm (||b|| >> ||A||) must not pollute anorm on iteration 1.
    {
      const std::vector<double> a_diag{
          1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 4.0,
      };
      const std::vector<double> big_b{1.0e13, 1.0e13, 1.0e13, 1.0e13};
      DenseMinresBackend big_backend(a_diag, {}, 4);
      const auto big_res = generativeqc::response::solve_minres_resident(big_backend, big_b);
      const double true_r = generativeqc::response::minres_true_residual(big_backend, 2);
      const double b_norm = big_backend.norm(1);
      require(
          big_res.converged() && true_r / b_norm < 1.0e-12,
          "MINRES large-RHS scale invariance failed: rel_res=" + std::to_string(true_r / b_norm));
      require(big_res.anorm < 100.0,
              "MINRES anorm was polluted by beta1: anorm=" + std::to_string(big_res.anorm));
    }

    // Regression 2: ynorm update must not freeze after iteration 1 on ill-conditioned systems.
    // With ynorm tracking ||x_k|| (~1e6 vs |z_1| ~ 1), test1 reaches 1e-11 in ~33 iterations;
    // with frozen ynorm it stalls past 45 iterations.
    {
      constexpr std::size_t n_ill = 16;
      std::vector<double> a_ill(n_ill * n_ill, 0.0);
      std::vector<double> b_ill(n_ill, 0.0);
      for (std::size_t i = 0; i < n_ill; ++i) {
        const double lam = std::pow(10.0, -8.0 * static_cast<double>(i) / (n_ill - 1));
        a_ill[i * n_ill + i] = lam;
        b_ill[i] = (i == 0) ? 1.0 : ((i == n_ill - 1) ? 1.0e-2 : 1.0e-4 / (i + 1));
      }
      DenseMinresBackend ill_backend(a_ill, {}, n_ill);
      generativeqc::response::MinresOptions ill_opts{};
      ill_opts.rtol = 1.0e-11;
      ill_opts.max_iterations = 45;
      const auto ill_res =
          generativeqc::response::solve_minres_resident(ill_backend, b_ill, ill_opts);
      const double true_r = generativeqc::response::minres_true_residual(ill_backend, 2);
      std::vector<double> x_ill(n_ill, 0.0);
      ill_backend.download(0, x_ill);
      double x_norm = 0.0;
      for (double v : x_ill) x_norm += v * v;
      x_norm = std::sqrt(x_norm);
      require(ill_res.converged() && true_r <= 1.0e-10 * x_norm,
              "MINRES failed to track ynorm on ill-conditioned system: status=" +
                  std::string(generativeqc::response::minres_status_name(ill_res.status)));

      // Loose rtol (1e-6): exact iterate norm ||x_k|| must not overshoot and exit early.
      DenseMinresBackend loose_backend(a_ill, {}, n_ill);
      generativeqc::response::MinresOptions loose_opts{};
      loose_opts.rtol = 1.0e-6;
      loose_opts.max_iterations = 45;
      const auto loose_res =
          generativeqc::response::solve_minres_resident(loose_backend, b_ill, loose_opts);
      const double loose_r = generativeqc::response::minres_true_residual(loose_backend, 2);
      const double loose_x_norm = loose_backend.norm(0);
      const double normwise_err = loose_r / (loose_res.anorm * loose_x_norm);
      require(
          loose_res.converged() && normwise_err <= 2.0 * loose_opts.rtol,
          "MINRES loose-rtol backward error exceeded tolerance: " + std::to_string(normwise_err));
    }

    // Regression 2b: Subnormal gamma causing 1/gamma overflow must return NonFiniteScalar
    // rather than reporting ConvergedExactFirstStep with an infinite iterate.
    {
      const std::vector<double> a_sub{1.0e-310};
      const std::vector<double> b_sub{1.0e-160};
      DenseMinresBackend sub_backend(a_sub, {}, 1);
      const auto sub_res = generativeqc::response::solve_minres_resident(sub_backend, b_sub);
      require(sub_res.status == generativeqc::response::MinresStatus::NonFiniteScalar,
              "subnormal gamma reciprocal overflow must return NonFiniteScalar, got " +
                  std::string(generativeqc::response::minres_status_name(sub_res.status)));
    }

    // Regression 3: Nullspace RHS (A b = 0, b != 0) must preserve estimated_residual == ||b||
    // and must not report ConvergedExactFirstStep with zero residual.
    {
      const std::vector<double> a_sing{0.0, 0.0, 0.0, 1.0};
      const std::vector<double> b_null{1.0, 0.0};
      DenseMinresBackend sing_backend(a_sing, {}, 2);
      const auto sing_res = generativeqc::response::solve_minres_resident(sing_backend, b_null);
      const double true_r = generativeqc::response::minres_true_residual(sing_backend, 2);
      require(sing_res.status == generativeqc::response::MinresStatus::ConvergedLeastSquares,
              "nullspace RHS must report ConvergedLeastSquares, got " +
                  std::string(generativeqc::response::minres_status_name(sing_res.status)));
      require(
          std::abs(sing_res.estimated_residual - 1.0) < 1.0e-12 && std::abs(true_r - 1.0) < 1.0e-12,
          "nullspace RHS must preserve residual norm 1.0");
    }

    // Regression 4: Indefinite preconditioner detected on itn >= 1 must return
    // IndefinitePreconditioner rather than NonSymmetricOperator.
    {
      const std::vector<double> a_2x2{1.0, 1.0, 1.0, 2.0};
      const std::vector<double> indef_m{1.0, -1.0};
      const std::vector<double> b_2x2{1.0, 0.0};
      DenseMinresBackend indef_backend(a_2x2, indef_m, 2);
      const auto indef_res = generativeqc::response::solve_minres_resident(indef_backend, b_2x2);
      require(indef_res.status == generativeqc::response::MinresStatus::IndefinitePreconditioner,
              "later-step indefinite preconditioner must return IndefinitePreconditioner, got " +
                  std::string(generativeqc::response::minres_status_name(indef_res.status)));
    }
  }

  // 4b. CPU MINRES vs GMRES parity + retained X2c1eState + NR->SR warm-start on H2O & HBr.
  const auto h2o = make_h2o_fixture();
  const auto [hbr_obs, hbr_aux] = make_hbr_ecp_fixture();

  generativeqc::f12::F12CorrectionOptions cv_opts{};
  cv_opts.n_frozen_valence = 1;
  cv_opts.n_frozen_cv = 0;
  cv_opts.compute_forces = true;
  cv_opts.use_minres_cphf = true;
  const auto cv_minres = generativeqc::f12::compute_delta_cv_df_mp2_cpu(h2o.obs, h2o.aux, cv_opts);
  cv_opts.use_minres_cphf = false;
  const auto cv_gmres = generativeqc::f12::compute_delta_cv_df_mp2_cpu(h2o.obs, h2o.aux, cv_opts);
  require_near(cv_minres.delta_cv_energy, cv_gmres.delta_cv_energy, 1.0e-13,
               "ΔCV MINRES vs GMRES energy");
  for (std::size_t c = 0; c < cv_minres.delta_cv_forces.size(); ++c) {
    require_near(cv_minres.delta_cv_forces[c], cv_gmres.delta_cv_forces[c], 1.0e-11,
                 "ΔCV MINRES vs GMRES force coord " + std::to_string(c));
  }

  // Retained X2c1eState reuse & NR->SR warm-start on H2O and HBr.
  generativeqc::f12::F12CorrectionOptions sr_opts{};
  sr_opts.n_frozen_valence = 1;
  sr_opts.compute_forces = true;
  sr_opts.use_minres_cphf = true;
  const auto x2c_h2o = generativeqc::integrals::build_x2c_1e_state(h2o.obs, true, sr_opts.x2c);
  require(x2c_h2o.retained_bytes() > 0, "retained X2c1eState bytes > 0");
  const auto delta_h = x2c_h2o.hcore_delta();
  require(delta_h.size() == x2c_h2o.nbf * x2c_h2o.nbf, "X2C hcore_delta size");
  const auto sr_fresh = generativeqc::f12::compute_delta_sr_df_mp2_cpu(h2o.obs, h2o.aux, sr_opts);
  sr_opts.retained_x2c_state = &x2c_h2o;
  const auto sr_reused = generativeqc::f12::compute_delta_sr_df_mp2_cpu(h2o.obs, h2o.aux, sr_opts);
  require_near(sr_reused.delta_sr_total_energy, sr_fresh.delta_sr_total_energy, 1.0e-14,
               "retained X2C state ΔSR energy parity");
  for (std::size_t c = 0; c < sr_fresh.delta_sr_total_forces.size(); ++c) {
    require_near(sr_reused.delta_sr_total_forces[c], sr_fresh.delta_sr_total_forces[c], 1.0e-14,
                 "retained X2C state ΔSR force parity");
  }
  require(sr_reused.scf_iterations_x2c <= sr_reused.scf_iterations_nonrel,
          "NR->SR warm-start should converge X2C in <= NR iterations");

  // HBr (ECP10MDF) ΔSR on CPU.
  generativeqc::f12::F12CorrectionOptions hbr_sr_opts{};
  hbr_sr_opts.n_frozen_valence = 4;
  hbr_sr_opts.compute_forces = true;
  hbr_sr_opts.use_minres_cphf = true;
  const auto sr_hbr_cpu =
      generativeqc::f12::compute_delta_sr_df_mp2_cpu(hbr_obs, hbr_aux, hbr_sr_opts);

#if GENERATIVEQC_HAS_CUDA
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
    std::size_t stack_before = 0, stack_after = 0;
    (void)cudaSetDevice(0);
    (void)cudaDeviceGetLimit(&stack_before, cudaLimitStackSize);

    // CUDA ΔCV vs CPU parity on H2O.
    cv_opts.use_minres_cphf = true;
    const auto cv_gpu =
        generativeqc::f12::compute_delta_cv_df_mp2_cuda_device(h2o.obs, h2o.aux, 0, cv_opts);
    require_near(cv_gpu.delta_cv_energy, cv_minres.delta_cv_energy, 1.0e-11,
                 "CUDA vs CPU ΔCV H2O energy");
    for (std::size_t c = 0; c < cv_minres.delta_cv_forces.size(); ++c) {
      require_near(cv_gpu.delta_cv_forces[c], cv_minres.delta_cv_forces[c], 1.0e-9,
                   "CUDA vs CPU ΔCV H2O force coord " + std::to_string(c));
    }

    // CUDA ΔSR vs CPU parity on H2O & HBr (ECP10MDF).
    const auto sr_h2o_gpu =
        generativeqc::f12::compute_delta_sr_df_mp2_cuda_device(h2o.obs, h2o.aux, 0, sr_opts);
    require_near(sr_h2o_gpu.delta_sr_total_energy, sr_reused.delta_sr_total_energy, 1.0e-11,
                 "CUDA vs CPU ΔSR H2O energy");
    for (std::size_t c = 0; c < sr_reused.delta_sr_total_forces.size(); ++c) {
      require_near(sr_h2o_gpu.delta_sr_total_forces[c], sr_reused.delta_sr_total_forces[c], 1.0e-9,
                   "CUDA vs CPU ΔSR H2O force coord " + std::to_string(c));
    }

    const auto sr_hbr_gpu =
        generativeqc::f12::compute_delta_sr_df_mp2_cuda_device(hbr_obs, hbr_aux, 0, hbr_sr_opts);
    require_near(sr_hbr_gpu.delta_sr_total_energy, sr_hbr_cpu.delta_sr_total_energy, 1.0e-11,
                 "CUDA vs CPU ΔSR HBr energy");
    for (std::size_t c = 0; c < sr_hbr_cpu.delta_sr_total_forces.size(); ++c) {
      require_near(sr_hbr_gpu.delta_sr_total_forces[c], sr_hbr_cpu.delta_sr_total_forces[c], 1.0e-9,
                   "CUDA vs CPU ΔSR HBr force coord " + std::to_string(c));
    }

    // Two-step Richardson FD check on CUDA ΔSR H2O (coord 5 = H1-z).
    constexpr double h = 5.0e-4;
    auto eval_sr_gpu = [&](double dz) {
      auto f = make_h2o_fixture();
      f.obs.atoms[1].position[2] += dz;
      f.aux.atoms[1].position[2] += dz;
      generativeqc::f12::F12CorrectionOptions o{};
      o.n_frozen_valence = 1;
      o.compute_forces = false;
      return generativeqc::f12::compute_delta_sr_df_mp2_cuda_device(f.obs, f.aux, 0, o)
          .delta_sr_total_energy;
    };
    const double fd_sr =
        -(eval_sr_gpu(-2 * h) - 8 * eval_sr_gpu(-h) + 8 * eval_sr_gpu(h) - eval_sr_gpu(2 * h)) /
        (12 * h);
    require_near(sr_h2o_gpu.delta_sr_total_forces[5], fd_sr, 1.0e-8, "CUDA ΔSR H2O Richardson FD");

    (void)cudaDeviceGetLimit(&stack_after, cudaLimitStackSize);
    require(stack_after <= stack_before,
            "CUDA per-thread stack limit must be reclaimed after CUDA ΔCV/ΔSR");
    std::cout << "[PASS] #3531 CUDA ΔCV & ΔSR parity (H2O, HBr ECP10MDF), Richardson FD, & stack "
                 "reclamation ("
              << stack_before << " -> " << stack_after << " bytes)\n";
  } else {
    std::cout << "[SKIP] #3531 CUDA ΔCV & ΔSR runtime checks (no GPU visible)\n";
  }
#endif

  std::cout << "[PASS] #3531 resident MINRES, retained X2c1eState, NR->SR warm-start (NR iters="
            << sr_reused.scf_iterations_nonrel << ", X2C iters=" << sr_reused.scf_iterations_x2c
            << ", HBr ΔSR=" << sr_hbr_cpu.delta_sr_total_energy << " Eh)\n";
}

}  // namespace

int main() {
  try {
    test_ecp_strided_workers_and_determinism();
    test_host_budget_tiling_and_capacity_error();
    test_uhf_auxiliary_shell_tiling_and_budget();
    test_ozaki_cabs_overlap_condition_gating();
    test_fock_coefficient_adjoint();
    test_compensated_charge_adjoint();
    test_resolved_orbital_rotation();
    test_rank_truncated_cabs_response();
    test_minres_and_delta_cv_sr();
    std::cout << "All #3531 CUDA ΔSR/ΔCV, tiling, Ozaki-4, and ECP runtime tests passed!\n";
    return 0;
  } catch (const std::exception& exc) {
    std::cerr << "FAILED: " << exc.what() << "\n";
    return 1;
  }
}
