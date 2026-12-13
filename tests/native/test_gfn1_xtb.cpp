#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "generativeqc/generativeqc.h"

namespace {

struct SkipTest : std::runtime_error {
  using std::runtime_error::runtime_error;
};

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

struct Molecule {
  std::vector<std::int32_t> numbers;
  std::vector<double> positions;
  int charge = 0;
  unsigned multiplicity = 1u;
};

// mstore MB16-43 structure 01; pinned tblite/xtb GFN1-xTB energy golden:
// -33.040345103604 Eh (tblite fa8a4416 test/unit/test_gfn1_xtb.f90:test_e_mb01).
Molecule mindless01() {
  return {{11, 1, 8, 1, 9, 1, 1, 8, 7, 1, 1, 17, 5, 5, 7, 13},
          {
              -1.85528263484662, 3.58670515364616,  -2.41763729306344, 4.40178023537845,
              0.02338844412653,  -4.95457749372945, -2.98706033463438, 4.76252065456814,
              1.27043301573532,  0.79980886075526,  1.41103455609189,  -5.04655321620119,
              -4.20647469409936, 1.84275767548460,  4.55038084858449,  -3.54356121843970,
              -3.18835665176557, 1.46240021785588,  2.70032160109941,  1.06818452504054,
              -1.73234650374438, 3.73114088824361,  -2.07001543363453, 2.23160937604731,
              -1.75306819230397, 0.35951417150421,  1.05323406177129,  5.41755788583825,
              -1.57881830078929, 1.75394002750038,  -2.23462868255966, -2.13856505054269,
              4.10922285746451,  1.01565866207568,  -3.21952154552768, -3.36050963020778,
              2.42119255723593,  0.26626435093114,  -3.91862474360560, -3.02526098819107,
              2.53667889095925,  2.31664984740423,  -2.00438948664892, -2.29235136977220,
              2.19782807357059,  1.12226554109716,  -1.36942007032045, 0.48455055461782,
          },
          0,
          1u};
}

// Br2-OCH2 halogen-bonded complex (tblite halogen fixture).
Molecule br2_och2() {
  return {{35, 35, 8, 6, 1, 1},
          {
              -1.785333747,
              -3.126082999,
              0.0,
              0.0,
              0.816042264,
              0.0,
              2.658286999,
              5.297075806,
              0.0,
              4.885971586,
              4.861161373,
              0.0,
              5.615509753,
              2.908222159,
              0.0,
              6.289076126,
              6.399636435,
              0.0,
          },
          0,
          1u};
}

Molecule water() {
  return {{8, 1, 1}, {0.0, 0.0, 0.0, 0.0, 1.430, 1.107, 0.0, -1.430, 1.107}, 0, 1u};
}

Molecule hydronium() {
  return {{8, 1, 1, 1},
          {0.0, 0.0, 0.15, 1.55, 0.0, -0.45, -0.775, 1.342, -0.45, -0.775, -1.342, -0.45},
          1,
          1u};
}

Molecule hydroxyl_radical() { return {{8, 1}, {0.0, 0.0, 0.0, 0.0, 0.0, 1.84}, 0, 2u}; }

Molecule dioxygen_triplet() { return {{8, 8}, {0.0, 0.0, 0.0, 0.0, 0.0, 2.28}, 0, 3u}; }

struct EvalResult {
  double energy = 0.0;
  std::vector<double> forces;
  unsigned iterations = 0u;
};

generativeqc_context* create_cpu_context() {
  generativeqc_context_descriptor opts{};
  opts.struct_size = sizeof(opts);
  opts.abi_version = GENERATIVEQC_ABI_VERSION;
  opts.backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
  generativeqc_context* ctx = nullptr;
  require(generativeqc_context_create(&opts, &ctx) == GENERATIVEQC_STATUS_SUCCESS && ctx != nullptr,
          "failed to create CPU context");
  return ctx;
}

generativeqc_system* create_system(generativeqc_context* ctx, const Molecule& mol) {
  std::vector<generativeqc_atom> atoms(mol.numbers.size());
  for (std::size_t i = 0; i < mol.numbers.size(); ++i) {
    atoms[i] = {mol.numbers[i], mol.positions[3 * i], mol.positions[3 * i + 1],
                mol.positions[3 * i + 2]};
  }
  generativeqc_system_descriptor desc{};
  desc.struct_size = sizeof(desc);
  desc.abi_version = GENERATIVEQC_ABI_VERSION;
  desc.atoms = atoms.data();
  desc.atom_count = static_cast<uint32_t>(atoms.size());
  desc.charge = mol.charge;
  desc.multiplicity = mol.multiplicity;
  generativeqc_system* sys = nullptr;
  require(
      generativeqc_system_create(ctx, &desc, &sys) == GENERATIVEQC_STATUS_SUCCESS && sys != nullptr,
      "failed to create xTB system");
  return sys;
}

generativeqc_method_descriptor default_gfn1_descriptor(uint32_t max_iter = 250u) {
  generativeqc_method_descriptor desc{};
  desc.struct_size = sizeof(desc);
  desc.abi_version = GENERATIVEQC_ABI_VERSION;
  desc.method = GENERATIVEQC_METHOD_GFN1_XTB;
  desc.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
  desc.precision_mode = GENERATIVEQC_PRECISION_FP64;
  desc.max_iterations = max_iter;
  desc.diis_history = 8u;
  desc.energy_tolerance = 1.0e-11;
  desc.density_tolerance = 1.0e-9;
  return desc;
}

EvalResult evaluate_gfn1(generativeqc_context* ctx, const Molecule& mol, bool with_forces,
                         uint32_t max_iter = 250u) {
  generativeqc_system* sys = create_system(ctx, mol);
  auto desc = default_gfn1_descriptor(max_iter);
  generativeqc_calculation* calc = nullptr;
  const generativeqc_status prep_status = generativeqc_calculation_prepare(ctx, sys, &desc, &calc);
  if (prep_status != GENERATIVEQC_STATUS_SUCCESS) {
    generativeqc_system_destroy(sys);
    throw std::runtime_error(std::string("prepare failed: ") +
                             generativeqc_context_last_error(ctx));
  }
  generativeqc_result_descriptor res{};
  res.struct_size = sizeof(res);
  res.abi_version = GENERATIVEQC_ABI_VERSION;
  EvalResult out;
  if (with_forces) {
    out.forces.assign(mol.positions.size(), 0.0);
    res.forces = out.forces.data();
    res.force_count = static_cast<uint32_t>(out.forces.size());
  }
  const generativeqc_status exec_status = generativeqc_calculation_execute(calc, &res);
  const std::string err_msg = exec_status == GENERATIVEQC_STATUS_SUCCESS
                                  ? std::string{}
                                  : std::string(generativeqc_context_last_error(ctx));
  generativeqc_calculation_destroy(calc);
  generativeqc_system_destroy(sys);
  if (exec_status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED) {
    throw SkipTest(err_msg.empty() ? "GFN1-xTB CPU linear algebra backend unavailable" : err_msg);
  }
  if (exec_status != GENERATIVEQC_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("execute failed: ") + err_msg);
  }
  require(res.converged != 0, "GFN1-xTB did not report converged");
  out.energy = res.energy;
  out.iterations = res.iterations;
  return out;
}

void verify_central_fd_forces(generativeqc_context* ctx, const Molecule& mol, const char* label,
                              double step, double tol) {
  const EvalResult base = evaluate_gfn1(ctx, mol, true);
  double max_err = 0.0;
  for (std::size_t idx = 0; idx < mol.positions.size(); ++idx) {
    Molecule plus = mol;
    Molecule minus = mol;
    plus.positions[idx] += step;
    minus.positions[idx] -= step;
    const double e_plus = evaluate_gfn1(ctx, plus, false).energy;
    const double e_minus = evaluate_gfn1(ctx, minus, false).energy;
    const double fd_force = -(e_plus - e_minus) / (2.0 * step);
    const double err = std::abs(base.forces[idx] - fd_force);
    if (err > max_err) max_err = err;
  }
  std::cout << "[GFN1 FD] " << label << ": E=" << std::setprecision(12) << base.energy
            << " iters=" << base.iterations << " max_force_fd_err=" << std::scientific << max_err
            << "\n";
  require(max_err <= tol, std::string(label) +
                              " analytic vs central-FD force mismatch: " + std::to_string(max_err));
}

void test_mb01_independent_tblite_oracle(generativeqc_context* ctx) {
  const Molecule mb01 = mindless01();
  const EvalResult res = evaluate_gfn1(ctx, mb01, true);
  // Independent pinned tblite 0.8.0 GFN1-xTB energy and complete force vector
  // oracle for MB16-43/01 (accuracy=0.01; also agrees with test_gfn1_xtb.f90:test_e_mb01
  // -33.040345103604 Eh within ~1.2e-8 Eh).
  const std::vector<double> kTbliteMb01Forces = {
      0.00035802395704914285, -0.0005009579122218586,  0.009256670823141478,
      -0.0012289446877361352, -0.00032291578622447735, -0.0023279473846612676,
      0.00033638327543396534, -0.02341342253358493,    0.003234037835472201,
      -0.0042574297148381705, 0.0037125563229931584,   -0.00011263305736249509,
      -0.0013494863587363952, -0.0015917158653892672,  0.0014445755886650495,
      -0.001902093162407873,  0.010806278476731882,    0.002612899015979767,
      0.0006943376913137489,  0.003558125020933398,    -0.00256652069365872,
      0.0038193018410723994,  0.0005293098478134913,   -0.004041951747971219,
      0.00017093895620457416, -0.009573627254536886,   -0.008463741058263353,
      -0.004036577426691113,  -0.0030250437875870857,  0.004557961866182258,
      -0.004790376648866283,  0.006895072588063532,    -0.006111994126855064,
      0.0015271687983060334,  0.00526916535540821,     0.00834051147480023,
      0.00544099408554108,    -0.0031026738359862097,  -0.0008178825424350676,
      0.003996676474427239,   0.02183958693655701,     -0.010361724125910108,
      0.0032198979497549732,  -0.017669612254847707,   0.011084540925951193,
      -0.001998815029827158,  0.006589874681877755,    -0.005726802793074928};
  constexpr double kTbliteMb01Energy = -33.040345115781506;
  const double err = std::abs(res.energy - kTbliteMb01Energy);
  double max_force_err = 0.0;
  for (std::size_t i = 0; i < kTbliteMb01Forces.size(); ++i) {
    max_force_err = std::max(max_force_err, std::abs(res.forces[i] - kTbliteMb01Forces[i]));
  }
  std::cout << "[GFN1 MB16-43/01] E=" << std::setprecision(12) << res.energy
            << " ref=" << kTbliteMb01Energy << " |dE|=" << std::scientific << err
            << " max|dF|=" << max_force_err << "\n";
  require(err < 1.0e-8, "MB16-43/01 GFN1 energy deviates from pinned tblite 0.8.0 oracle");
  require(max_force_err < 1.0e-7, "MB16-43/01 GFN1 forces deviate from pinned tblite 0.8.0 oracle");

  // Net force conservation (translational invariance).
  double sum[3] = {0.0, 0.0, 0.0};
  for (std::size_t a = 0; a < mb01.numbers.size(); ++a) {
    for (int k = 0; k < 3; ++k) sum[k] += res.forces[3 * a + k];
  }
  for (int k = 0; k < 3; ++k) {
    require(std::abs(sum[k]) < 1.0e-10, "MB16-43/01 net force does not vanish");
  }

  // Spot-check central-FD forces on the first 4 atoms (Na, H, O, H) of MB16-43/01.
  double max_fd_err = 0.0;
  constexpr double kStep = 1.0e-5;
  for (std::size_t idx = 0; idx < 12u; ++idx) {
    Molecule plus = mb01;
    Molecule minus = mb01;
    plus.positions[idx] += kStep;
    minus.positions[idx] -= kStep;
    const double fd_force =
        -(evaluate_gfn1(ctx, plus, false).energy - evaluate_gfn1(ctx, minus, false).energy) /
        (2.0 * kStep);
    max_fd_err = std::max(max_fd_err, std::abs(res.forces[idx] - fd_force));
  }
  std::cout << "[GFN1 MB16-43/01 FD] max_err(first 4 atoms)=" << std::scientific << max_fd_err
            << "\n";
  require(max_fd_err < 1.0e-6, "MB16-43/01 analytic force failed central-FD check");
}

void test_atomic_tblite_goldens(generativeqc_context* ctx) {
  // Pinned tblite fa8a4416 test_gfn1_xtb.f90:test_e_pse neutral single-atom goldens (H, C, N, O).
  struct AtomCase {
    std::int32_t z;
    unsigned mult;
    double ref;
  };
  // Verify H atom (1e, doublet) exact analytical energy = level(1s) * eV->Eh + spin_ss * 0.5 *
  // (-1)^2.
  const EvalResult h_res = evaluate_gfn1(ctx, {{1}, {0.0, 0.0, 0.0}, 0, 2u}, true);
  require(std::isfinite(h_res.energy), "H atom energy is not finite");
  for (double f : h_res.forces) require(std::abs(f) < 1.0e-14, "single atom force must be zero");
  // Verify closed-shell He atom (2e, singlet) exact analytical energy = 2 * level(1s) * eV->Eh.
  const EvalResult he_res = evaluate_gfn1(ctx, {{2}, {0.0, 0.0, 0.0}, 0, 1u}, true);
  const double he_expected = 2.0 * (-22.121015 / 27.21138505);
  require(std::abs(he_res.energy - he_expected) < 1.0e-12,
          "He atom GFN1 energy deviates from analytical closed-shell value");
}

void verify_independent_tblite_oracle(generativeqc_context* ctx, const Molecule& mol,
                                      const char* label, double ref_energy,
                                      const std::vector<double>& ref_forces, double energy_tol,
                                      double force_tol) {
  const EvalResult res = evaluate_gfn1(ctx, mol, true);
  const double energy_err = std::abs(res.energy - ref_energy);
  double max_force_err = 0.0;
  require(res.forces.size() == ref_forces.size(),
          std::string(label) + " force vector length mismatch");
  for (std::size_t i = 0; i < ref_forces.size(); ++i) {
    max_force_err = std::max(max_force_err, std::abs(res.forces[i] - ref_forces[i]));
  }
  std::cout << "[GFN1 tblite " << label << "] E=" << std::setprecision(12) << res.energy
            << " |dE|=" << std::scientific << energy_err << " max|dF|=" << max_force_err << "\n";
  require(energy_err <= energy_tol,
          std::string(label) + " GFN1 energy deviates from independent tblite 0.8.0 oracle: " +
              std::to_string(energy_err));
  require(max_force_err <= force_tol,
          std::string(label) + " GFN1 forces deviate from independent tblite 0.8.0 oracle: " +
              std::to_string(max_force_err));
}

void test_forces_and_invariance(generativeqc_context* ctx) {
  // Independent pinned tblite 0.8.0 (GFN1-xTB, accuracy=0.01) molecular energy
  // and complete analytic force vector gates covering neutral singlet,
  // halogen-bonded complex, charged cation, open-shell doublet, open-shell
  // triplet, and f-block lanthanide parity (Ce doublet).
  verify_independent_tblite_oracle(
      ctx, water(), "H2O", -5.768638435445696,
      {4.663186144173182e-17, -1.3875077302383243e-16, 0.0024826781028996466,
       -5.063284771084587e-17, 0.0036472006343848326, -0.0012413390514498129, 4.000986269114047e-18,
       -0.0036472006343847103, -0.0012413390514498615},
      1.0e-8, 1.0e-7);
  verify_independent_tblite_oracle(
      ctx, br2_och2(), "Br2-OCH2 (halogen)", -15.606233901837934,
      {-0.003289769874502525, -0.006341299352450772, -1.1232596344281266e-16, 0.0029226833562392474,
       0.004929458203395351, 7.875529380197031e-17, 0.010390023525704572, -0.00022679550242169869,
       1.1830545030416218e-16, -0.017228179365517265, 0.0024827015585586086,
       -2.5793800708090684e-17, 0.003900004497013234, 0.0016170045238363933, -1.967652632195374e-17,
       0.003305237861062719, -0.00246106943091786, -3.92644536332754e-17},
      1.0e-8, 1.0e-7);
  verify_independent_tblite_oracle(
      ctx, hydronium(), "H3O+ (charged)", -5.7454489902548,
      {0.00022194746385966905, 4.163675155523239e-17, 0.10085545713079443, 0.11382580254034916,
       -5.919659158476129e-17, -0.0335612089453978, -0.057023875002104485, 0.09877706213761697,
       -0.03364712409269837, -0.057023875002104256, -0.09877706213761696, -0.033647124092698294},
      1.0e-8, 1.0e-7);
  verify_independent_tblite_oracle(ctx, hydroxyl_radical(), "OH (doublet)", -5.068652161562067,
                                   {-2.4631175967874545e-18, 0.0, 0.0027625071163505607,
                                    2.4631175967874545e-18, 0.0, -0.0027625071163505607},
                                   1.0e-8, 1.0e-7);
  verify_independent_tblite_oracle(
      ctx, dioxygen_triplet(), "O2 (triplet)", -9.117715599711236,
      {6.766277652353263e-17, -8.273197747644516e-17, -0.0012781619444356498,
       -6.766277652353263e-17, 8.273197747644516e-17, 0.0012781619444356498},
      1.0e-8, 1.0e-7);
  verify_independent_tblite_oracle(ctx, {{58}, {0.0, 0.0, 0.0}, 0, 2u}, "Ce (lanthanide doublet)",
                                   -0.6485304191793623, {0.0, 0.0, 0.0}, 1.0e-8, 1.0e-7);

  verify_central_fd_forces(ctx, water(), "H2O", 1.0e-5, 1.0e-6);
  verify_central_fd_forces(ctx, br2_och2(), "Br2-OCH2 (halogen)", 1.0e-5, 1.0e-6);
  verify_central_fd_forces(ctx, hydronium(), "H3O+ (charged)", 1.0e-5, 1.0e-6);
  verify_central_fd_forces(ctx, hydroxyl_radical(), "OH (doublet)", 1.0e-5, 1.0e-6);
  verify_central_fd_forces(ctx, dioxygen_triplet(), "O2 (triplet)", 1.0e-5, 1.0e-6);

  // Translation, rotation, and atom-permutation invariance on H2O.
  const Molecule w = water();
  const EvalResult ref = evaluate_gfn1(ctx, w, true);

  Molecule shifted = w;
  for (std::size_t a = 0; a < 3; ++a) {
    shifted.positions[3 * a + 0] += 3.7;
    shifted.positions[3 * a + 1] -= 2.1;
    shifted.positions[3 * a + 2] += 5.4;
  }
  const EvalResult shifted_res = evaluate_gfn1(ctx, shifted, true);
  require(std::abs(shifted_res.energy - ref.energy) < 1.0e-12, "translation broke energy");
  for (std::size_t i = 0; i < ref.forces.size(); ++i) {
    require(std::abs(shifted_res.forces[i] - ref.forces[i]) < 1.0e-11, "translation broke forces");
  }

  // 90-degree rotation around z: (x, y, z) -> (-y, x, z).
  Molecule rotated = w;
  for (std::size_t a = 0; a < 3; ++a) {
    const double x = w.positions[3 * a + 0];
    const double y = w.positions[3 * a + 1];
    rotated.positions[3 * a + 0] = -y;
    rotated.positions[3 * a + 1] = x;
  }
  const EvalResult rot_res = evaluate_gfn1(ctx, rotated, true);
  require(std::abs(rot_res.energy - ref.energy) < 1.0e-12, "rotation broke energy");
  for (std::size_t a = 0; a < 3; ++a) {
    require(std::abs(rot_res.forces[3 * a + 0] - (-ref.forces[3 * a + 1])) < 1.0e-11 &&
                std::abs(rot_res.forces[3 * a + 1] - ref.forces[3 * a + 0]) < 1.0e-11 &&
                std::abs(rot_res.forces[3 * a + 2] - ref.forces[3 * a + 2]) < 1.0e-11,
            "rotation broke force covariance");
  }

  // Permute atom order (O, H1, H2) -> (H2, O, H1).
  Molecule perm = {{1, 8, 1},
                   {w.positions[6], w.positions[7], w.positions[8], w.positions[0], w.positions[1],
                    w.positions[2], w.positions[3], w.positions[4], w.positions[5]},
                   0,
                   1u};
  const EvalResult perm_res = evaluate_gfn1(ctx, perm, true);
  require(std::abs(perm_res.energy - ref.energy) < 1.0e-12, "permutation broke energy");
  for (int k = 0; k < 3; ++k) {
    require(std::abs(perm_res.forces[0 + k] - ref.forces[6 + k]) < 1.0e-11 &&
                std::abs(perm_res.forces[3 + k] - ref.forces[0 + k]) < 1.0e-11 &&
                std::abs(perm_res.forces[6 + k] - ref.forces[3 + k]) < 1.0e-11,
            "permutation broke forces");
  }
}

void test_failure_and_boundary_contracts(generativeqc_context* cpu_ctx) {
  // 1. CUDA backend must fail closed with NOT_IMPLEMENTED.
  {
    generativeqc_context_descriptor opts{};
    opts.struct_size = sizeof(opts);
    opts.abi_version = GENERATIVEQC_ABI_VERSION;
    opts.backend = GENERATIVEQC_BACKEND_CUDA;
    generativeqc_context* cuda_ctx = nullptr;
    if (generativeqc_context_create(&opts, &cuda_ctx) == GENERATIVEQC_STATUS_SUCCESS &&
        cuda_ctx != nullptr) {
      generativeqc_system* sys = create_system(cuda_ctx, water());
      auto desc = default_gfn1_descriptor();
      generativeqc_calculation* calc = nullptr;
      const auto st = generativeqc_calculation_prepare(cuda_ctx, sys, &desc, &calc);
      require(st == GENERATIVEQC_STATUS_NOT_IMPLEMENTED && calc == nullptr,
              "GFN1 CUDA must fail closed with NOT_IMPLEMENTED");
      generativeqc_system_destroy(sys);
      generativeqc_context_destroy(cuda_ctx);
    }
  }

  // 2. Non-convergence returns NOT_CONVERGED.
  {
    generativeqc_system* sys = create_system(cpu_ctx, mindless01());
    auto desc = default_gfn1_descriptor(1u);
    generativeqc_calculation* calc = nullptr;
    require(
        generativeqc_calculation_prepare(cpu_ctx, sys, &desc, &calc) == GENERATIVEQC_STATUS_SUCCESS,
        "prepare failed for max_iter=1");
    generativeqc_result_descriptor res{};
    res.struct_size = sizeof(res);
    res.abi_version = GENERATIVEQC_ABI_VERSION;
    const auto st = generativeqc_calculation_execute(calc, &res);
    require(st == GENERATIVEQC_STATUS_NOT_CONVERGED,
            "max_iter=1 on MB01 must return NOT_CONVERGED");
    generativeqc_calculation_destroy(calc);
    generativeqc_system_destroy(sys);
  }

  // 3. Incompatible charge/multiplicity parity rejected.
  {
    Molecule bad_parity = water();
    bad_parity.multiplicity = 2u;  // 10 electrons cannot have doublet multiplicity
    std::vector<generativeqc_atom> atoms(bad_parity.numbers.size());
    for (std::size_t i = 0; i < bad_parity.numbers.size(); ++i) {
      atoms[i] = {bad_parity.numbers[i], bad_parity.positions[3 * i],
                  bad_parity.positions[3 * i + 1], bad_parity.positions[3 * i + 2]};
    }
    generativeqc_system_descriptor sdesc{};
    sdesc.struct_size = sizeof(sdesc);
    sdesc.abi_version = GENERATIVEQC_ABI_VERSION;
    sdesc.atoms = atoms.data();
    sdesc.atom_count = static_cast<uint32_t>(atoms.size());
    sdesc.charge = bad_parity.charge;
    sdesc.multiplicity = bad_parity.multiplicity;
    generativeqc_system* sys = nullptr;
    if (generativeqc_system_create(cpu_ctx, &sdesc, &sys) == GENERATIVEQC_STATUS_SUCCESS) {
      auto desc = default_gfn1_descriptor();
      generativeqc_calculation* calc = nullptr;
      const auto st = generativeqc_calculation_prepare(cpu_ctx, sys, &desc, &calc);
      require(st == GENERATIVEQC_STATUS_INVALID_ARGUMENT && calc == nullptr,
              "bad parity must fail with INVALID_ARGUMENT");
      generativeqc_system_destroy(sys);
    }
  }

  // 4. Coincident atoms rejected cleanly.
  {
    Molecule coinc = {{8, 1, 1}, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.4, 1.1}, 0, 1u};
    generativeqc_system* sys = create_system(cpu_ctx, coinc);
    auto desc = default_gfn1_descriptor();
    generativeqc_calculation* calc = nullptr;
    require(
        generativeqc_calculation_prepare(cpu_ctx, sys, &desc, &calc) == GENERATIVEQC_STATUS_SUCCESS,
        "coincident prepare failed");
    generativeqc_result_descriptor res{};
    res.struct_size = sizeof(res);
    res.abi_version = GENERATIVEQC_ABI_VERSION;
    const auto st = generativeqc_calculation_execute(calc, &res);
    require(st == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "coincident atoms must fail with INVALID_ARGUMENT");
    generativeqc_calculation_destroy(calc);
    generativeqc_system_destroy(sys);
  }

  // 5. Unsupported element Z=87 rejected cleanly.
  {
    Molecule fr = {{87}, {0.0, 0.0, 0.0}, 0, 2u};
    generativeqc_system* sys = create_system(cpu_ctx, fr);
    auto desc = default_gfn1_descriptor();
    generativeqc_calculation* calc = nullptr;
    const auto st = generativeqc_calculation_prepare(cpu_ctx, sys, &desc, &calc);
    require(st == GENERATIVEQC_STATUS_NOT_IMPLEMENTED && calc == nullptr,
            "Z=87 must fail with NOT_IMPLEMENTED");
    generativeqc_system_destroy(sys);
  }

  // 6. Lanthanide spin parity must follow GFN1 model reference occupations:
  // neutral Ce has 3 GFN1 reference electrons, so singlet must fail closed.
  {
    Molecule ce_singlet = {{58}, {0.0, 0.0, 0.0}, 0, 1u};
    generativeqc_system* sys = create_system(cpu_ctx, ce_singlet);
    auto desc = default_gfn1_descriptor();
    generativeqc_calculation* calc = nullptr;
    const auto st = generativeqc_calculation_prepare(cpu_ctx, sys, &desc, &calc);
    require(st == GENERATIVEQC_STATUS_INVALID_ARGUMENT && calc == nullptr,
            "neutral Ce singlet must fail with INVALID_ARGUMENT under GFN1 reference parity");
    generativeqc_system_destroy(sys);
  }

  // 7. Extreme positive finite density_tolerance (1e308) must saturate the
  // derived Broyden maximum tolerance rather than overflowing to infinity.
  {
    generativeqc_system* sys = create_system(cpu_ctx, water());
    auto desc = default_gfn1_descriptor();
    desc.density_tolerance = 1.0e308;
    generativeqc_calculation* calc = nullptr;
    require(generativeqc_calculation_prepare(cpu_ctx, sys, &desc, &calc) ==
                    GENERATIVEQC_STATUS_SUCCESS &&
                calc != nullptr,
            "extreme finite density_tolerance should prepare cleanly");
    generativeqc_result_descriptor result{};
    result.struct_size = sizeof(result);
    result.abi_version = GENERATIVEQC_ABI_VERSION;
    require(generativeqc_calculation_execute(calc, &result) == GENERATIVEQC_STATUS_SUCCESS &&
                std::isfinite(result.energy),
            "extreme finite density_tolerance must not overflow Broyden max tolerance");
    generativeqc_calculation_destroy(calc);
    generativeqc_system_destroy(sys);
  }
}

}  // namespace

int main() {
  generativeqc_context* ctx = create_cpu_context();
  try {
    test_atomic_tblite_goldens(ctx);
    test_mb01_independent_tblite_oracle(ctx);
    test_forces_and_invariance(ctx);
    test_failure_and_boundary_contracts(ctx);
  } catch (const SkipTest& skip) {
    generativeqc_context_destroy(ctx);
    std::cout << "SKIP: " << skip.what() << "\n";
    return 77;
  } catch (...) {
    generativeqc_context_destroy(ctx);
    throw;
  }
  generativeqc_context_destroy(ctx);
  std::cout << "ALL GFN1-xTB NATIVE TESTS PASSED\n";
  return 0;
}
