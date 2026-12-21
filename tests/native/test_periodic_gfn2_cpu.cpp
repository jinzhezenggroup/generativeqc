#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/periodic_cell.hpp"
#include "generativeqc/generativeqc.h"
#include "runtime/gfn2_periodic_cpu_execution.hpp"

extern "C" generativeqc_status generativeqc_internal_batch_get_gfn2_scc_state_v1(
    const generativeqc_batch* batch, uint32_t index, uint32_t* values, size_t count);

namespace {

using generativeqc::core::PeriodicCell;
using generativeqc::xtb::detail::execute_periodic_gfn2_cpu;
using generativeqc::xtb::detail::Gfn2PeriodicBatchRequest;
using generativeqc::xtb::detail::Gfn2PeriodicCpuExecutionCache;
using generativeqc::xtb::detail::Gfn2PeriodicSystemRequest;
using generativeqc::xtb::detail::Gfn2PeriodicSystemResult;
using generativeqc::xtb::detail::Gfn2SccDisposition;

struct SkipTest : std::runtime_error {
  using std::runtime_error::runtime_error;
};

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

void require_near(double actual, double expected, double tol, const std::string& label) {
  const double diff = std::abs(actual - expected);
  if (!std::isfinite(actual) || !std::isfinite(expected) || diff > tol) {
    std::ostringstream oss;
    oss << label << ": actual=" << std::setprecision(15) << actual << ", expected=" << expected
        << ", diff=" << std::scientific << diff << ", tol=" << tol;
    throw std::runtime_error(oss.str());
  }
}

Gfn2PeriodicSystemRequest lif_rocksalt_primitive() {
  const double a = 7.60;  // Bohr (~4.02 Angstrom rock-salt LiF)
  Gfn2PeriodicSystemRequest req;
  req.atomic_numbers = {3, 9};
  req.positions = {
      0.0, 0.0, 0.0, 0.5 * a, 0.5 * a, 0.5 * a,
  };
  req.lattice = {
      0.0, 0.5 * a, 0.5 * a, 0.5 * a, 0.0, 0.5 * a, 0.5 * a, 0.5 * a, 0.0,
  };
  req.pbc = {true, true, true};
  return req;
}

Gfn2PeriodicSystemRequest diamond_si_primitive() {
  const double a = 10.26;  // Bohr (~5.43 Angstrom diamond Si)
  Gfn2PeriodicSystemRequest req;
  req.atomic_numbers = {14, 14};
  req.positions = {
      0.0, 0.0, 0.0, 0.25 * a, 0.25 * a, 0.25 * a,
  };
  req.lattice = {
      0.0, 0.5 * a, 0.5 * a, 0.5 * a, 0.0, 0.5 * a, 0.5 * a, 0.5 * a, 0.0,
  };
  req.pbc = {true, true, true};
  return req;
}

Gfn2PeriodicSystemRequest triclinic_water() {
  Gfn2PeriodicSystemRequest req;
  req.atomic_numbers = {8, 1, 1};
  req.positions = {
      1.10, 0.85, 0.90, 1.10, 2.28, 2.01, 1.10, -0.58, 2.01,
  };
  req.lattice = {
      9.40, 0.65, -0.30, 0.45, 8.90, 0.55, -0.35, 0.40, 9.75,
  };
  req.pbc = {true, true, true};
  return req;
}

void test_periodic_cell_transforms_and_wigner_seitz() {
  PeriodicCell cell;
  std::string err;

  // Reject partial PBC, singular, and left-handed lattices.
  require(!PeriodicCell::create({10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0},
                                {true, true, false}, cell, err),
          "partial PBC must be rejected");
  require(!PeriodicCell::create({10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, -10.0},
                                {true, true, true}, cell, err),
          "left-handed lattice must be rejected");
  require(!PeriodicCell::create({10.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 10.0}, {true, true, true},
                                cell, err),
          "singular lattice must be rejected");

  // Triclinic cell orthogonality L * B^T = 2*pi*I and round-trip transforms.
  const std::array<double, 9> L = {9.4, 0.65, -0.3, 0.45, 8.9, 0.55, -0.35, 0.4, 9.75};
  require(PeriodicCell::create(L, {true, true, true}, cell, err),
          "valid triclinic cell creation failed: " + err);
  const auto& B = cell.reciprocal_lattice();
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      const double dot =
          L[3 * i] * B[3 * j] + L[3 * i + 1] * B[3 * j + 1] + L[3 * i + 2] * B[3 * j + 2];
      require_near(dot, (i == j) ? kTwoPi : 0.0, 1.0e-12, "L * B^T");
    }
  }
  const std::array<double, 3> r = {3.25, -1.75, 4.10};
  const auto s = cell.cartesian_to_fractional(r);
  const auto r_back = cell.fractional_to_cartesian(s);
  for (int k = 0; k < 3; ++k) {
    require_near(r_back[k], r[k], 1.0e-12, "fractional round-trip");
  }

  // Smooth Wigner-Seitz weights sum to 1.0 and are invariant under unimodular U * L.
  const std::array<double, 3> r_a = {0.2, -0.4, 0.7};
  const std::array<double, 3> r_b = {4.8, 4.2, 4.9};
  std::vector<generativeqc::core::WignerSeitzImage> ws1;
  require(cell.wigner_seitz_images(r_a, r_b, false, 0.3, ws1, err),
          "wigner_seitz_images failed: " + err);
  require(!ws1.empty(), "expected non-empty Wigner-Seitz image set");
  double w_sum1 = 0.0;
  double weighted_r2_1 = 0.0;
  for (const auto& img : ws1) {
    require(img.weight > 0.0, "Wigner-Seitz weight must be positive");
    w_sum1 += img.weight;
    weighted_r2_1 += img.weight * img.norm_squared;
  }
  require_near(w_sum1, 1.0, 1.0e-14, "Wigner-Seitz weight sum");

  // Unimodular shear U = [[1, 1, 0], [0, 1, 1], [0, 0, 1]], det(U) = 1.
  std::array<double, 9> L_unimod{};
  const int U[3][3] = {{1, 1, 0}, {0, 1, 1}, {0, 0, 1}};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      L_unimod[3 * i + j] = U[i][0] * L[j] + U[i][1] * L[3 + j] + U[i][2] * L[6 + j];
    }
  }
  PeriodicCell cell_u;
  require(PeriodicCell::create(L_unimod, {true, true, true}, cell_u, err),
          "unimodular cell creation failed: " + err);
  require_near(cell_u.volume(), cell.volume(), 1.0e-11, "unimodular volume");

  // Shift atom b by an arbitrary integer lattice vector in the original basis.
  const std::array<double, 3> r_b_shifted = {
      r_b[0] + 2.0 * L[0] - L[3] + 3.0 * L[6],
      r_b[1] + 2.0 * L[1] - L[4] + 3.0 * L[7],
      r_b[2] + 2.0 * L[2] - L[5] + 3.0 * L[8],
  };
  std::vector<generativeqc::core::WignerSeitzImage> ws2;
  require(cell_u.wigner_seitz_images(r_a, r_b_shifted, false, 0.3, ws2, err),
          "unimodular wigner_seitz_images failed: " + err);
  double w_sum2 = 0.0;
  double weighted_r2_2 = 0.0;
  for (const auto& img : ws2) {
    w_sum2 += img.weight;
    weighted_r2_2 += img.weight * img.norm_squared;
  }
  require_near(w_sum2, 1.0, 1.0e-14, "unimodular Wigner-Seitz weight sum");
  require_near(weighted_r2_2, weighted_r2_1, 1.0e-12, "unimodular Wigner-Seitz <r^2>");

  // Smooth Wigner-Seitz weight gradients vs centered FD near a zone boundary.
  PeriodicCell box;
  require(PeriodicCell::create({8.0, 0.0, 0.0, 0.0, 8.2, 0.0, 0.0, 0.0, 8.4}, {true, true, true},
                               box, err),
          "box creation failed: " + err);
  const std::array<double, 3> p1 = {3.99, 0.25, -0.15};
  const std::array<double, 3> p2 = {0.0, 0.0, 0.0};
  std::vector<generativeqc::core::WignerSeitzImage> ws_b;
  require(box.wigner_seitz_images(p1, p2, false, 0.3, ws_b, err), "boundary WS failed");
  require(ws_b.size() >= 2u, "expected multiple images near Wigner-Seitz zone boundary");
  double grad_sum[3] = {0.0, 0.0, 0.0};
  double analytic_d_avg_r2[3] = {0.0, 0.0, 0.0};
  for (const auto& img : ws_b) {
    for (int c = 0; c < 3; ++c) {
      grad_sum[c] += img.weight_gradient[c];
      analytic_d_avg_r2[c] +=
          img.weight * 2.0 * img.vector[c] + img.norm_squared * img.weight_gradient[c];
    }
  }
  for (int c = 0; c < 3; ++c) {
    require_near(grad_sum[c], 0.0, 1.0e-13, "WS weight gradient sum");
    const double h = 1.0e-6;
    auto pp = p1;
    auto pm = p1;
    pp[c] += h;
    pm[c] -= h;
    std::vector<generativeqc::core::WignerSeitzImage> wsp, wsm;
    require(box.wigner_seitz_images(pp, p2, false, 0.3, wsp, err), "WS +h failed");
    require(box.wigner_seitz_images(pm, p2, false, 0.3, wsm, err), "WS -h failed");
    double rp = 0.0, rm = 0.0;
    for (const auto& img : wsp) rp += img.weight * img.norm_squared;
    for (const auto& img : wsm) rm += img.weight * img.norm_squared;
    require_near(analytic_d_avg_r2[c], (rp - rm) / (2.0 * h), 1.0e-8,
                 "WS smooth <r^2> analytic vs FD gradient");
  }

  // Smooth Wigner-Seitz weight strain derivatives vs centered finite-strain FD.
  double strain_sum[9] = {};
  double analytic_d_avg_r2_deps[9] = {};
  for (const auto& img : ws_b) {
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        const int idx = 3 * a + b;
        strain_sum[idx] += img.weight_strain[idx];
        analytic_d_avg_r2_deps[idx] += img.weight * 2.0 * img.vector[a] * img.vector[b] +
                                       img.norm_squared * img.weight_strain[idx];
      }
    }
  }
  const auto& lat0 = box.lattice();
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) {
      const int idx = 3 * a + b;
      require_near(strain_sum[idx], 0.0, 1.0e-13, "WS weight strain sum");
      const double h = 1.0e-6;
      auto eval_avg_r2 = [&](double eps_ab) {
        std::array<double, 9> lat_s = lat0;
        for (int row = 0; row < 3; ++row) {
          lat_s[3 * row + a] += eps_ab * lat0[3 * row + b];
        }
        auto p1_s = p1;
        auto p2_s = p2;
        p1_s[a] += eps_ab * p1[b];
        p2_s[a] += eps_ab * p2[b];
        PeriodicCell c_s;
        require(PeriodicCell::create(lat_s, {true, true, true}, c_s, err), "strained box failed");
        std::vector<generativeqc::core::WignerSeitzImage> ws_s;
        require(c_s.wigner_seitz_images(p1_s, p2_s, false, 0.3, ws_s, err), "strained WS failed");
        double acc = 0.0;
        for (const auto& img : ws_s) acc += img.weight * img.norm_squared;
        return acc;
      };
      const double fd = (eval_avg_r2(h) - eval_avg_r2(-h)) / (2.0 * h);
      require_near(analytic_d_avg_r2_deps[idx], fd, 1.0e-7,
                   "WS smooth <r^2> analytic vs FD strain derivative");
    }
  }
}

void test_periodic_gfn2_ewald_alpha_invariance() {
  const std::vector<std::pair<std::string, Gfn2PeriodicSystemRequest>> fixtures = {
      {"LiF_rocksalt", lif_rocksalt_primitive()},
      {"Si_diamond", diamond_si_primitive()},
      {"H2O_triclinic", triclinic_water()},
  };

  for (const auto& [name, sys] : fixtures) {
    Gfn2PeriodicCpuExecutionCache cache;
    Gfn2PeriodicBatchRequest req;
    req.systems = {sys};
    req.charge_tolerance = 1.0e-10;
    req.energy_tolerance = 1.0e-12;

    std::vector<Gfn2PeriodicSystemResult> base_res;
    std::string err;
    const auto base_status = execute_periodic_gfn2_cpu(cache, req, base_res, err);
    if (base_status == GENERATIVEQC_XTB_STATUS_BACKEND_UNAVAILABLE) {
      throw SkipTest("CPU GFN2 LP64 runtime backend unavailable: " + err);
    }
    require(base_status == GENERATIVEQC_XTB_STATUS_SUCCESS,
            name + " base execution failed: " + err);
    require(base_res.size() == 1u && base_res[0].converged && base_res[0].diagnostics.available,
            name + " base result did not converge");

    const auto& d0 = base_res[0].diagnostics;
    const double sum_internal = d0.core_energy + d0.es2_energy + d0.es3_energy + d0.aes2_energy +
                                d0.spin_energy + d0.d4_two_body_energy + d0.d4_atm_energy +
                                d0.repulsion_energy;
    require_near(sum_internal, d0.internal_energy, 1.0e-12, name + " internal energy sum");
    require_near(d0.internal_energy + d0.entropy_energy, d0.total_energy, 1.0e-12,
                 name + " total free energy sum");
    require_near(base_res[0].energy, d0.total_energy, 1.0e-12, name + " result vs diagnostic");
    require(d0.ewald_alpha_es2 > 0.0 && d0.ewald_alpha_aes2 > 0.0,
            name + " Ewald alpha must be positive");

    // Vary ES2 Ewald alpha by 0.7x and 1.5x.
    for (double scale : {0.7, 1.5}) {
      Gfn2PeriodicCpuExecutionCache c2;
      Gfn2PeriodicBatchRequest r2 = req;
      r2.ewald_alpha_es2_override = d0.ewald_alpha_es2 * scale;
      std::vector<Gfn2PeriodicSystemResult> res2;
      require(execute_periodic_gfn2_cpu(c2, r2, res2, err) == GENERATIVEQC_XTB_STATUS_SUCCESS,
              name + " ES2 alpha override failed: " + err);
      require(res2[0].converged, name + " ES2 alpha override did not converge");
      require_near(res2[0].diagnostics.es2_energy, d0.es2_energy, 1.0e-11,
                   name + " ES2 alpha invariance (" + std::to_string(scale) + ")");
      require_near(res2[0].energy, base_res[0].energy, 1.0e-10,
                   name + " total energy ES2 alpha invariance (" + std::to_string(scale) + ")");
    }

    // Vary AES2 multipole Ewald alpha by 0.75x and 1.4x.
    for (double scale : {0.75, 1.4}) {
      Gfn2PeriodicCpuExecutionCache c2;
      Gfn2PeriodicBatchRequest r2 = req;
      r2.ewald_alpha_aes2_override = d0.ewald_alpha_aes2 * scale;
      std::vector<Gfn2PeriodicSystemResult> res2;
      require(execute_periodic_gfn2_cpu(c2, r2, res2, err) == GENERATIVEQC_XTB_STATUS_SUCCESS,
              name + " AES2 alpha override failed: " + err);
      require(res2[0].converged, name + " AES2 alpha override did not converge");
      require_near(res2[0].diagnostics.aes2_energy, d0.aes2_energy, 1.0e-10,
                   name + " AES2 alpha invariance (" + std::to_string(scale) + ")");
      require_near(res2[0].energy, base_res[0].energy, 1.0e-10,
                   name + " total energy AES2 alpha invariance (" + std::to_string(scale) + ")");
    }
  }
}

void test_periodic_gfn2_warm_lattice_invalidation_direct() {
  Gfn2PeriodicCpuExecutionCache cache;
  const auto lif = lif_rocksalt_primitive();
  std::string err;

  // Cold solve.
  Gfn2PeriodicBatchRequest req;
  req.systems = {lif};
  req.systems[0].warm_start = true;
  req.systems[0].update_warm_state = true;
  req.charge_tolerance = 1.0e-10;
  req.energy_tolerance = 1.0e-12;
  std::vector<Gfn2PeriodicSystemResult> res0;
  require(execute_periodic_gfn2_cpu(cache, req, res0, err) == GENERATIVEQC_XTB_STATUS_SUCCESS &&
              res0[0].converged,
          "cold periodic execute failed: " + err);
  require(!res0[0].warm_scc_state_used, "cold solve must not report warm reuse");

  // Displaced geometry at fixed lattice -> warm-start reused.
  auto req_disp = req;
  req_disp.systems[0].positions[3] += 0.04;
  std::vector<Gfn2PeriodicSystemResult> res1;
  require(
      execute_periodic_gfn2_cpu(cache, req_disp, res1, err) == GENERATIVEQC_XTB_STATUS_SUCCESS &&
          res1[0].converged,
      "displaced periodic execute failed: " + err);
  require(res1[0].warm_scc_state_used &&
              res1[0].scc_disposition == Gfn2SccDisposition::kWarmStateReused,
          "displaced geometry at fixed lattice must reuse warm SCC state");

  // Strained lattice -> warm-start MUST be invalidated.
  auto req_strain = req_disp;
  for (double& v : req_strain.systems[0].lattice) v *= 1.03;
  std::vector<Gfn2PeriodicSystemResult> res2;
  require(
      execute_periodic_gfn2_cpu(cache, req_strain, res2, err) == GENERATIVEQC_XTB_STATUS_SUCCESS &&
          res2[0].converged,
      "strained periodic execute failed: " + err);
  require(!res2[0].warm_scc_state_used &&
              res2[0].scc_disposition == Gfn2SccDisposition::kFreshInvalidatedState,
          "changed lattice must invalidate warm SCC checkpoint");

  // A fresh solve on another lattice with update_warm_state=false must still
  // invalidate the prior checkpoint so returning to the old lattice with
  // warm_start=true does not silently reuse stale state.
  auto req_fresh_other = req_disp;
  req_fresh_other.systems[0].warm_start = false;
  req_fresh_other.systems[0].update_warm_state = false;
  std::vector<Gfn2PeriodicSystemResult> res3;
  require(execute_periodic_gfn2_cpu(cache, req_fresh_other, res3, err) ==
                  GENERATIVEQC_XTB_STATUS_SUCCESS &&
              res3[0].converged,
          "fresh execute on changed lattice failed: " + err);
  require(!res3[0].warm_scc_state_used &&
              res3[0].scc_disposition == Gfn2SccDisposition::kFreshRequested,
          "fresh execute should report kFreshRequested");

  auto req_return_warm = req_strain;
  req_return_warm.systems[0].warm_start = true;
  req_return_warm.systems[0].update_warm_state = false;
  std::vector<Gfn2PeriodicSystemResult> res4;
  require(execute_periodic_gfn2_cpu(cache, req_return_warm, res4, err) ==
                  GENERATIVEQC_XTB_STATUS_SUCCESS &&
              res4[0].converged,
          "return warm execute failed: " + err);
  require(!res4[0].warm_scc_state_used &&
              res4[0].scc_disposition == Gfn2SccDisposition::kFreshInvalidatedState,
          "checkpoint invalidated by intervening lattice change must not be reused");
}

generativeqc_system* create_periodic_c_system(generativeqc_context* context,
                                              const Gfn2PeriodicSystemRequest& req) {
  const std::size_t nat = req.atomic_numbers.size();
  std::vector<generativeqc_atom> atoms(nat);
  for (std::size_t i = 0; i < nat; ++i) {
    atoms[i] = {req.atomic_numbers[i], req.positions[3 * i], req.positions[3 * i + 1],
                req.positions[3 * i + 2]};
  }
  generativeqc_system_descriptor base_desc{};
  base_desc.struct_size = sizeof(base_desc);
  base_desc.abi_version = GENERATIVEQC_ABI_VERSION;
  base_desc.atoms = atoms.data();
  base_desc.atom_count = static_cast<uint32_t>(nat);
  base_desc.charge = req.charge;
  base_desc.multiplicity = static_cast<uint32_t>(req.unpaired_electrons + 1);
  base_desc.basis_representation = GENERATIVEQC_BASIS_CARTESIAN;

  generativeqc_periodic_system_descriptor_v1 pdesc{};
  pdesc.struct_size = sizeof(pdesc);
  pdesc.abi_version = GENERATIVEQC_ABI_VERSION;
  pdesc.system = &base_desc;
  for (int i = 0; i < 9; ++i) pdesc.lattice[i] = req.lattice[i];
  for (int i = 0; i < 3; ++i) pdesc.pbc[i] = req.pbc[i] ? 1u : 0u;

  generativeqc_system* sys = nullptr;
  require(generativeqc_system_create_periodic_v1(context, &pdesc, &sys) ==
                  GENERATIVEQC_STATUS_SUCCESS &&
              sys != nullptr,
          "generativeqc_system_create_periodic_v1 failed");
  return sys;
}

void test_periodic_gfn2_c_api_and_batch() {
  generativeqc_context_descriptor ctx_desc{};
  ctx_desc.struct_size = sizeof(ctx_desc);
  ctx_desc.abi_version = GENERATIVEQC_ABI_VERSION;
  ctx_desc.backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
  generativeqc_context* context = nullptr;
  require(generativeqc_context_create(&ctx_desc, &context) == GENERATIVEQC_STATUS_SUCCESS &&
              context != nullptr,
          "context_create failed");

  const auto lif = lif_rocksalt_primitive();
  generativeqc_system* sys0 = create_periodic_c_system(context, lif);

  generativeqc_method_descriptor method{};
  method.struct_size = sizeof(method);
  method.abi_version = GENERATIVEQC_ABI_VERSION;
  method.method = GENERATIVEQC_METHOD_GFN2_XTB;
  method.precision_mode = GENERATIVEQC_PRECISION_FP64;
  method.max_iterations = 250;
  method.diis_history = 8;
  method.energy_tolerance = 1.0e-12;
  method.density_tolerance = 1.0e-10;

  // Singlepoint energy + diagnostic retrieval.
  generativeqc_calculation* calc = nullptr;
  require(generativeqc_calculation_prepare(context, sys0, &method, &calc) ==
                  GENERATIVEQC_STATUS_SUCCESS &&
              calc != nullptr,
          "periodic GFN2 singlepoint calculation_prepare failed");

  generativeqc_property_flags supported_props = 0u;
  require(generativeqc_calculation_get_supported_properties_v1(calc, &supported_props) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "get_supported_properties_v1 failed");
  require(supported_props == (GENERATIVEQC_PROPERTY_ENERGY | GENERATIVEQC_PROPERTY_FORCES |
                              GENERATIVEQC_PROPERTY_STRESS),
          "periodic GFN2 P1.3 must advertise energy, forces, and stress properties");

  generativeqc_result_descriptor res{};
  res.struct_size = sizeof(res);
  res.abi_version = GENERATIVEQC_ABI_VERSION;
  require(generativeqc_calculation_execute(calc, &res) == GENERATIVEQC_STATUS_SUCCESS,
          "periodic GFN2 calculation_execute failed");
  require(res.converged == 1, "periodic GFN2 calculation did not converge");

  generativeqc_gfn2_periodic_energy_diagnostic_v1 diag{};
  diag.struct_size = sizeof(diag);
  diag.abi_version = GENERATIVEQC_ABI_VERSION;
  require(generativeqc_calculation_get_gfn2_periodic_energy_diagnostic_v1(calc, &diag) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "get_gfn2_periodic_energy_diagnostic_v1 failed");
  require(diag.available == 1, "periodic energy diagnostic should be available");
  require_near(diag.total_energy, res.energy, 1.0e-12, "singlepoint diagnostic total");

  // Periodic analytic forces succeed via C API and satisfy net-force neutrality.
  std::vector<double> force_buf(6u, 0.0);
  generativeqc_result_descriptor force_res{};
  force_res.struct_size = sizeof(force_res);
  force_res.abi_version = GENERATIVEQC_ABI_VERSION;
  force_res.forces = force_buf.data();
  force_res.force_count = static_cast<uint32_t>(force_buf.size());
  require(generativeqc_calculation_execute(calc, &force_res) == GENERATIVEQC_STATUS_SUCCESS,
          "periodic GFN2 forces execution failed");
  require(force_res.converged == 1, "periodic GFN2 forces calculation did not converge");
  for (int c = 0; c < 3; ++c) {
    require_near(force_buf[c] + force_buf[3 + c], 0.0, 1.0e-10, "C API net force neutrality");
  }

  // Periodic analytic Cauchy stress via C API.
  generativeqc_result_descriptor stress_res{};
  stress_res.struct_size = sizeof(stress_res);
  stress_res.abi_version = GENERATIVEQC_ABI_VERSION;
  generativeqc_periodic_stress_v1 stress_out{};
  stress_out.struct_size = sizeof(stress_out);
  stress_out.abi_version = GENERATIVEQC_ABI_VERSION;
  require(generativeqc_calculation_execute_periodic_v1(calc, &stress_res, &stress_out) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "periodic GFN2 stress execution failed");
  require(stress_res.converged == 1, "periodic GFN2 stress calculation did not converge");
  require_near(stress_res.energy, res.energy, 1.0e-12, "stress execute energy parity");
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) {
      require_near(stress_out.stress[3 * a + b], stress_out.stress[3 * b + a], 1.0e-11,
                   "C API Cauchy stress symmetry");
    }
  }
  generativeqc_calculation_destroy(calc);

  // Fail-closed: GFN1 periodic must return NOT_IMPLEMENTED.
  auto gfn1_method = method;
  gfn1_method.method = GENERATIVEQC_METHOD_GFN1_XTB;
  generativeqc_calculation* bad_calc = nullptr;
  require(generativeqc_calculation_prepare(context, sys0, &gfn1_method, &bad_calc) ==
                  GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
              bad_calc == nullptr,
          "periodic GFN1 must fail closed with NOT_IMPLEMENTED");

  // Batch execute + warm start on displaced coordinates.
  const generativeqc_system* systems[1] = {sys0};
  generativeqc_batch* batch = nullptr;
  require(generativeqc_batch_prepare(context, systems, 1, &method,
                                     GENERATIVEQC_BATCH_ENABLE_WARM_STARTS,
                                     &batch) == GENERATIVEQC_STATUS_SUCCESS &&
              batch != nullptr,
          "periodic batch_prepare failed");

  generativeqc_batch_item_result_descriptor item{};
  item.struct_size = sizeof(item);
  item.abi_version = GENERATIVEQC_ABI_VERSION;
  require(generativeqc_batch_execute(batch, nullptr, 0, &item, 1) == GENERATIVEQC_STATUS_SUCCESS &&
              item.status == GENERATIVEQC_STATUS_SUCCESS,
          "periodic batch_execute cold failed");
  require_near(item.energy, res.energy, 1.0e-12, "batch vs singlepoint energy");

  generativeqc_gfn2_periodic_energy_diagnostic_v1 bdiag{};
  bdiag.struct_size = sizeof(bdiag);
  bdiag.abi_version = GENERATIVEQC_ABI_VERSION;
  require(generativeqc_batch_get_gfn2_periodic_energy_diagnostic_v1(batch, 0u, &bdiag) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "batch_get_gfn2_periodic_energy_diagnostic_v1 failed");
  require(bdiag.available == 1, "batch diagnostic should be available");
  require_near(bdiag.total_energy, res.energy, 1.0e-12, "batch diagnostic total");

  // Displaced geometry via batch_execute inputs -> warm-start reused.
  auto lif_disp = lif;
  lif_disp.positions[3] += 0.05;
  generativeqc_batch_input_descriptor input{};
  input.struct_size = sizeof(input);
  input.abi_version = GENERATIVEQC_ABI_VERSION;
  input.coordinates = lif_disp.positions.data();
  input.coordinate_count = static_cast<uint32_t>(lif_disp.positions.size());
  generativeqc_batch_item_result_descriptor item_warm{};
  item_warm.struct_size = sizeof(item_warm);
  item_warm.abi_version = GENERATIVEQC_ABI_VERSION;
  require(
      generativeqc_batch_execute(batch, &input, 1, &item_warm, 1) == GENERATIVEQC_STATUS_SUCCESS &&
          item_warm.status == GENERATIVEQC_STATUS_SUCCESS,
      "periodic batch_execute displaced failed");
  require(item_warm.warm_start_used == 1, "displaced periodic batch should reuse warm SCC state");

  uint32_t scc_state[4] = {};
  require(generativeqc_internal_batch_get_gfn2_scc_state_v1(batch, 0u, scc_state, 4u) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "get_gfn2_scc_state_v1 displaced failed");
  require(scc_state[3] == static_cast<uint32_t>(Gfn2SccDisposition::kWarmStateReused),
          "expected kWarmStateReused when lattice is unchanged");

  // Periodic batch stress matches singlepoint stress on prepared geometry.
  generativeqc_batch_item_result_descriptor item_stress{};
  item_stress.struct_size = sizeof(item_stress);
  item_stress.abi_version = GENERATIVEQC_ABI_VERSION;
  generativeqc_periodic_stress_v1 batch_stress{};
  batch_stress.struct_size = sizeof(batch_stress);
  batch_stress.abi_version = GENERATIVEQC_ABI_VERSION;
  require(generativeqc_batch_execute_periodic_v1(batch, nullptr, 0, &item_stress, 1, &batch_stress,
                                                 1) == GENERATIVEQC_STATUS_SUCCESS &&
              item_stress.status == GENERATIVEQC_STATUS_SUCCESS,
          "periodic batch_execute_periodic_v1 failed");
  for (int k = 0; k < 9; ++k) {
    require_near(batch_stress.stress[k], stress_out.stress[k], 1.0e-12,
                 "batch vs singlepoint Cauchy stress");
  }

  generativeqc_batch_destroy(batch);
  generativeqc_system_destroy(sys0);
  generativeqc_context_destroy(context);
}

void test_wigner_seitz_near_degenerate_unique_minimum_gradient() {
  // Smooth LogSumExp minimum reference must remain C^2 differentiable across
  // exact and near-degenerate Wigner-Seitz zone boundaries (both left-sided
  // and right-sided finite differences must match the analytic derivative).
  PeriodicCell cell;
  std::string err;
  require(PeriodicCell::create({8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0}, {true, true, true},
                               cell, err),
          "cubic 8-Bohr cell create failed: " + err);

  const double tol = 0.3;
  auto mean_r2 = [&](double x) {
    std::vector<generativeqc::core::WignerSeitzImage> imgs;
    require(cell.wigner_seitz_images({x, 3.99, 0.0}, {0.0, 0.0, 0.0}, false, tol, imgs, err),
            "wigner_seitz_images failed: " + err);
    double acc = 0.0;
    for (const auto& im : imgs) acc += im.weight * im.norm_squared;
    return acc;
  };

  const double h = 1.0e-7;
  for (const double x0 : {3.998, 3.99999999999995, std::nextafter(4.0, 0.0), 4.0}) {
    std::vector<generativeqc::core::WignerSeitzImage> imgs;
    require(cell.wigner_seitz_images({x0, 3.99, 0.0}, {0.0, 0.0, 0.0}, false, tol, imgs, err),
            "wigner_seitz_images at x0 failed: " + err);
    double analytic_dx = 0.0;
    for (const auto& im : imgs) {
      analytic_dx += im.weight_gradient[0] * im.norm_squared + im.weight * 2.0 * im.vector[0];
    }
    const double left_fd = (mean_r2(x0) - mean_r2(x0 - h)) / h;
    const double right_fd = (mean_r2(x0 + h) - mean_r2(x0)) / h;
    const double centered_fd = (mean_r2(x0 + h) - mean_r2(x0 - h)) / (2.0 * h);
    require_near(analytic_dx, left_fd, 5.0e-3, "smooth WS d<r^2>/dx matches left FD");
    require_near(analytic_dx, right_fd, 5.0e-3, "smooth WS d<r^2>/dx matches right FD");
    require_near(analytic_dx, centered_fd, 1.0e-6, "smooth WS d<r^2>/dx matches centered FD");
  }

  // Exact tie with farther images inside the switching window under shear strain
  // eps_xy (L = diag(8, 8.2, 8.4), r = (4, 4.09, 0), tol = 0.3): both one-sided
  // strain derivatives must agree with the analytic strain derivative (no cusp).
  PeriodicCell ortho;
  require(PeriodicCell::create({8.0, 0.0, 0.0, 0.0, 8.2, 0.0, 0.0, 0.0, 8.4}, {true, true, true},
                               ortho, err),
          "ortho cell create failed: " + err);
  const std::array<double, 3> p_tie{4.0, 4.09, 0.0};
  const std::array<double, 3> p_zero{0.0, 0.0, 0.0};
  std::vector<generativeqc::core::WignerSeitzImage> ws_tie;
  require(ortho.wigner_seitz_images(p_tie, p_zero, false, tol, ws_tie, err), "tie WS failed");
  require(ws_tie.size() >= 4u, "expected tied nearest images plus farther images in window");
  double analytic_deps_xy = 0.0;
  for (const auto& im : ws_tie) {
    analytic_deps_xy +=
        im.weight * 2.0 * im.vector[0] * im.vector[1] + im.norm_squared * im.weight_strain[1];
  }
  const auto& lat_ortho = ortho.lattice();
  auto eval_tie_strain = [&](double eps_xy) {
    std::array<double, 9> lat_s = lat_ortho;
    for (int row = 0; row < 3; ++row) {
      lat_s[3 * row + 0] += eps_xy * lat_ortho[3 * row + 1];
    }
    auto p_s = p_tie;
    p_s[0] += eps_xy * p_tie[1];
    PeriodicCell c_s;
    require(PeriodicCell::create(lat_s, {true, true, true}, c_s, err), "strained ortho failed");
    std::vector<generativeqc::core::WignerSeitzImage> ws_s;
    require(c_s.wigner_seitz_images(p_s, p_zero, false, tol, ws_s, err), "strained tie WS failed");
    double acc = 0.0;
    for (const auto& im : ws_s) acc += im.weight * im.norm_squared;
    return acc;
  };
  const double h_s = 1.0e-8;
  const double f0 = eval_tie_strain(0.0);
  const double left_s = (f0 - eval_tie_strain(-h_s)) / h_s;
  const double right_s = (eval_tie_strain(h_s) - f0) / h_s;
  require_near(analytic_deps_xy, 0.0, 1.0e-12, "exact tie analytic d<r^2>/deps_xy is zero");
  require_near(left_s, analytic_deps_xy, 5.0e-2, "exact tie left FD d<r^2>/deps_xy has no cusp");
  require_near(right_s, analytic_deps_xy, 5.0e-2, "exact tie right FD d<r^2>/deps_xy has no cusp");
}

}  // namespace

int main() {
  try {
    test_periodic_cell_transforms_and_wigner_seitz();
    test_wigner_seitz_near_degenerate_unique_minimum_gradient();
    test_periodic_gfn2_ewald_alpha_invariance();
    test_periodic_gfn2_warm_lattice_invalidation_direct();
    test_periodic_gfn2_c_api_and_batch();
    std::cout << "PASS: periodic GFN2-xTB CPU tests\n";
    return 0;
  } catch (const SkipTest& skip) {
    std::cout << "SKIP: " << skip.what() << "\n";
    return 77;
  } catch (const std::exception& exc) {
    std::cerr << "FAIL: " << exc.what() << "\n";
    return 1;
  }
}
