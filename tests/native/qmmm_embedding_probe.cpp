#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "generativeqc/generativeqc.h"

namespace {

struct RunOutput {
  double energy{};
  std::vector<double> forces_qm;
  std::vector<double> forces_mm;
  std::vector<double> mulliken;
};

void require(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

generativeqc_context* make_context(generativeqc_backend backend) {
  generativeqc_context_descriptor desc{};
  desc.struct_size = sizeof(desc);
  desc.abi_version = GENERATIVEQC_ABI_VERSION;
  desc.backend = backend;
  desc.device_id = 0;
  generativeqc_context* ctx = nullptr;
  const auto st = generativeqc_context_create(&desc, &ctx);
  require(st == GENERATIVEQC_STATUS_SUCCESS && ctx != nullptr,
          "context_create failed with status " + std::to_string(st));
  return ctx;
}

RunOutput run_single(generativeqc_context* ctx, const std::vector<generativeqc_atom>& atoms,
                     const std::string& basis, generativeqc_basis_representation repr, int charge,
                     unsigned multiplicity, generativeqc_method method,
                     const std::vector<double>& mm_xyz, const std::vector<double>& mm_q,
                     const std::vector<double>& b_shift, const std::vector<double>& a_resp,
                     bool compute_forces) {
  generativeqc_system* sys = nullptr;
  generativeqc_status st = GENERATIVEQC_STATUS_SUCCESS;
  if (basis.empty()) {
    generativeqc_system_descriptor sdesc{};
    sdesc.struct_size = sizeof(sdesc);
    sdesc.abi_version = GENERATIVEQC_ABI_VERSION;
    sdesc.atoms = atoms.data();
    sdesc.atom_count = static_cast<uint32_t>(atoms.size());
    sdesc.charge = charge;
    sdesc.multiplicity = multiplicity;
    sdesc.basis_representation = repr;
    st = generativeqc_system_create(ctx, &sdesc, &sys);
    require(st == GENERATIVEQC_STATUS_SUCCESS && sys != nullptr,
            std::string("system_create failed: ") + generativeqc_context_get_last_detail(ctx));
  } else {
    generativeqc_builtin_basis_descriptor_v1 bdesc{};
    bdesc.struct_size = sizeof(bdesc);
    bdesc.abi_version = GENERATIVEQC_ABI_VERSION;
    bdesc.name = basis.c_str();
    bdesc.name_count = basis.size();
    bdesc.atoms = atoms.data();
    bdesc.atom_count = atoms.size();
    bdesc.representation = repr;
    bdesc.charge = charge;
    bdesc.multiplicity = multiplicity;
    st = generativeqc_system_create_builtin_basis_v1(ctx, &bdesc, &sys);
    require(st == GENERATIVEQC_STATUS_SUCCESS && sys != nullptr,
            std::string("system_create_builtin_basis_v1 failed: ") +
                generativeqc_context_get_last_detail(ctx));
  }

  if (!mm_q.empty() || !b_shift.empty() || !a_resp.empty()) {
    generativeqc_external_electrostatics_descriptor_v1 ext{};
    ext.struct_size = sizeof(ext);
    ext.abi_version = GENERATIVEQC_ABI_VERSION;
    ext.point_count = mm_q.size();
    ext.point_xyz_bohr = mm_q.empty() ? nullptr : mm_xyz.data();
    ext.point_charges = mm_q.empty() ? nullptr : mm_q.data();
    ext.periodic_mm_shift_hartree = b_shift.empty() ? nullptr : b_shift.data();
    ext.periodic_image_response_hartree = a_resp.empty() ? nullptr : a_resp.data();
    st = generativeqc_system_set_external_electrostatics_v1(ctx, sys, &ext);
    require(st == GENERATIVEQC_STATUS_SUCCESS,
            std::string("set_external_electrostatics_v1 failed: ") +
                generativeqc_context_get_last_detail(ctx));
  }

  generativeqc_method_descriptor mdesc{};
  mdesc.struct_size = sizeof(mdesc);
  mdesc.abi_version = GENERATIVEQC_ABI_VERSION;
  mdesc.method = method;
  mdesc.max_iterations = 100;
  mdesc.diis_history = 8;
  mdesc.energy_tolerance = 1e-11;
  mdesc.density_tolerance = 1e-10;
  mdesc.precision_mode = GENERATIVEQC_PRECISION_FP64;

  generativeqc_calculation* calc = nullptr;
  st = generativeqc_calculation_prepare(ctx, sys, &mdesc, &calc);
  require(st == GENERATIVEQC_STATUS_SUCCESS && calc != nullptr,
          std::string("calculation_prepare failed: ") + generativeqc_context_get_last_detail(ctx));

  RunOutput out;
  if (compute_forces) out.forces_qm.resize(3 * atoms.size(), 0.0);
  generativeqc_result_descriptor rdesc{};
  rdesc.struct_size = sizeof(rdesc);
  rdesc.abi_version = GENERATIVEQC_ABI_VERSION;
  rdesc.forces = compute_forces ? out.forces_qm.data() : nullptr;
  rdesc.force_count = compute_forces ? out.forces_qm.size() : 0;

  st = generativeqc_calculation_execute(calc, &rdesc);
  require(st == GENERATIVEQC_STATUS_SUCCESS && rdesc.converged == 1,
          std::string("calculation_execute failed: ") + generativeqc_context_get_last_detail(ctx));
  out.energy = rdesc.energy;

  if (!mm_q.empty() || !b_shift.empty() || !a_resp.empty()) {
    generativeqc_qmmm_result_descriptor_v1 qdesc{};
    qdesc.struct_size = sizeof(qdesc);
    qdesc.abi_version = GENERATIVEQC_ABI_VERSION;
    if (compute_forces && !mm_q.empty()) {
      out.forces_mm.resize(3 * mm_q.size(), 0.0);
      qdesc.point_forces_hartree_bohr = out.forces_mm.data();
      qdesc.point_force_capacity = out.forces_mm.size();
    }
    out.mulliken.resize(atoms.size(), 0.0);
    qdesc.mulliken_charges = out.mulliken.data();
    qdesc.mulliken_charge_capacity = out.mulliken.size();
    st = generativeqc_calculation_get_qmmm_result_v1(calc, &qdesc);
    require(st == GENERATIVEQC_STATUS_SUCCESS,
            std::string("get_qmmm_result_v1 failed: ") + std::to_string(st));
    require(qdesc.mulliken_charge_count == atoms.size(), "unexpected mulliken_charge_count");
    if (compute_forces) {
      require(qdesc.point_force_count == 3 * mm_q.size(), "unexpected point_force_count");
    }
  }

  generativeqc_calculation_destroy(calc);
  generativeqc_system_destroy(sys);
  return out;
}

void verify_case(generativeqc_context* ctx, const std::string& label,
                 const std::vector<generativeqc_atom>& atoms, const std::string& basis,
                 generativeqc_basis_representation repr, int charge, unsigned multiplicity,
                 generativeqc_method method, const std::vector<double>& mm_xyz,
                 const std::vector<double>& mm_q, const std::vector<double>& b_shift,
                 const std::vector<double>& a_resp, double fd_tol) {
  const auto ref = run_single(ctx, atoms, basis, repr, charge, multiplicity, method, mm_xyz, mm_q,
                              b_shift, a_resp, true);

  // Check Mulliken total charge conservation.
  double q_sum = 0.0;
  for (double q : ref.mulliken) q_sum += q;
  require(std::abs(q_sum - static_cast<double>(charge)) < 1e-10,
          label + ": Mulliken charge sum mismatch (" + std::to_string(q_sum) + ")");

  // Check translational invariance when no fixed periodic b/A breaks translation.
  if (b_shift.empty() && a_resp.empty()) {
    for (int axis = 0; axis < 3; ++axis) {
      double f_sum = 0.0;
      for (size_t i = 0; i < atoms.size(); ++i) f_sum += ref.forces_qm[3 * i + axis];
      for (size_t m = 0; m < mm_q.size(); ++m) f_sum += ref.forces_mm[3 * m + axis];
      require(std::abs(f_sum) < 1e-6,
              label + ": translational invariance error " + std::to_string(f_sum));
    }
  }

  // Central finite differences on QM coordinates and MM coordinates.
  constexpr double h = 1e-4;
  double max_qm_err = 0.0;
  for (size_t i = 0; i < atoms.size(); ++i) {
    for (int axis = 0; axis < 3; ++axis) {
      auto atoms_p = atoms;
      auto atoms_m = atoms;
      double* pos_p[3] = {&atoms_p[i].x, &atoms_p[i].y, &atoms_p[i].z};
      double* pos_m[3] = {&atoms_m[i].x, &atoms_m[i].y, &atoms_m[i].z};
      *pos_p[axis] += h;
      *pos_m[axis] -= h;
      const double ep = run_single(ctx, atoms_p, basis, repr, charge, multiplicity, method, mm_xyz,
                                   mm_q, b_shift, a_resp, false)
                            .energy;
      const double em = run_single(ctx, atoms_m, basis, repr, charge, multiplicity, method, mm_xyz,
                                   mm_q, b_shift, a_resp, false)
                            .energy;
      const double fd_force = -(ep - em) / (2.0 * h);
      const double err = std::abs(ref.forces_qm[3 * i + axis] - fd_force);
      require(std::isfinite(err), label + ": nonfinite QM FD force error");
      if (err > max_qm_err) max_qm_err = err;
    }
  }

  double max_mm_err = 0.0;
  for (size_t m = 0; m < mm_q.size(); ++m) {
    for (int axis = 0; axis < 3; ++axis) {
      auto mm_p = mm_xyz;
      auto mm_m = mm_xyz;
      mm_p[3 * m + axis] += h;
      mm_m[3 * m + axis] -= h;
      const double ep = run_single(ctx, atoms, basis, repr, charge, multiplicity, method, mm_p,
                                   mm_q, b_shift, a_resp, false)
                            .energy;
      const double em = run_single(ctx, atoms, basis, repr, charge, multiplicity, method, mm_m,
                                   mm_q, b_shift, a_resp, false)
                            .energy;
      const double fd_force = -(ep - em) / (2.0 * h);
      const double err = std::abs(ref.forces_mm[3 * m + axis] - fd_force);
      require(std::isfinite(err), label + ": nonfinite MM FD force error");
      if (err > max_mm_err) max_mm_err = err;
    }
  }

  // Hellmann-Feynman check on periodic shift: dE/db_I == q_I (Mulliken).
  double max_b_err = 0.0;
  if (!b_shift.empty()) {
    constexpr double hb = 1e-5;
    for (size_t i = 0; i < atoms.size(); ++i) {
      auto bp = b_shift;
      auto bm = b_shift;
      bp[i] += hb;
      bm[i] -= hb;
      const double ep = run_single(ctx, atoms, basis, repr, charge, multiplicity, method, mm_xyz,
                                   mm_q, bp, a_resp, false)
                            .energy;
      const double em = run_single(ctx, atoms, basis, repr, charge, multiplicity, method, mm_xyz,
                                   mm_q, bm, a_resp, false)
                            .energy;
      const double fd_q = (ep - em) / (2.0 * hb);
      const double err = std::abs(ref.mulliken[i] - fd_q);
      require(std::isfinite(err), label + ": nonfinite Hellmann-Feynman dE/db error");
      if (err > max_b_err) max_b_err = err;
    }
  }

  std::printf("[PASS-CHECK] %-34s E=% .10f  max_dF_qm=%.3e  max_dF_mm=%.3e  max_dq_b=%.3e\n",
              label.c_str(), ref.energy, max_qm_err, max_mm_err, max_b_err);
  std::fflush(stdout);
  require(max_qm_err < fd_tol, label + ": QM FD force error " + std::to_string(max_qm_err) +
                                   " >= " + std::to_string(fd_tol));
  require(max_mm_err < fd_tol, label + ": MM FD force error " + std::to_string(max_mm_err) +
                                   " >= " + std::to_string(fd_tol));
  if (!b_shift.empty()) {
    require(max_b_err < 1e-6,
            label + ": Hellmann-Feynman dE/db error " + std::to_string(max_b_err));
  }
}

void test_validation(generativeqc_context* ctx) {
  const std::vector<generativeqc_atom> h2o = {
      {8, 0.0, 0.0, 0.2217},
      {1, 0.0, 1.4309, -0.8867},
      {1, 0.0, -1.4309, -0.8867},
  };
  generativeqc_builtin_basis_descriptor_v1 bdesc{};
  bdesc.struct_size = sizeof(bdesc);
  bdesc.abi_version = GENERATIVEQC_ABI_VERSION;
  bdesc.name = "sto-3g";
  bdesc.name_count = 6;
  bdesc.atoms = h2o.data();
  bdesc.atom_count = h2o.size();
  bdesc.representation = GENERATIVEQC_BASIS_CARTESIAN;
  bdesc.charge = 0;
  bdesc.multiplicity = 1;
  generativeqc_system* sys = nullptr;
  require(
      generativeqc_system_create_builtin_basis_v1(ctx, &bdesc, &sys) == GENERATIVEQC_STATUS_SUCCESS,
      "validation system create failed");

  // Coincident point charge rejected.
  const double bad_xyz[3] = {0.0, 0.0, 0.2217};
  const double bad_q[1] = {-0.5};
  generativeqc_external_electrostatics_descriptor_v1 ext{};
  ext.struct_size = sizeof(ext);
  ext.abi_version = GENERATIVEQC_ABI_VERSION;
  ext.point_xyz_bohr = bad_xyz;
  ext.point_charges = bad_q;
  ext.point_count = 1;
  require(generativeqc_system_set_external_electrostatics_v1(ctx, sys, &ext) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "expected coincident point charge rejection");

  // Asymmetric image response rejected (including extreme-magnitude opposite signs).
  const double asym[9] = {0.01, 0.02, 0.0, -0.02, 0.01, 0.0, 0.0, 0.0, 0.01};
  ext.point_xyz_bohr = nullptr;
  ext.point_charges = nullptr;
  ext.point_count = 0;
  ext.periodic_image_response_hartree = asym;
  require(generativeqc_system_set_external_electrostatics_v1(ctx, sys, &ext) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "expected asymmetric image_response rejection");
  const double extreme_asym[9] = {0.0, 1e308, 0.0, -1e308, 0.0, 0.0, 0.0, 0.0, 0.0};
  ext.periodic_image_response_hartree = extreme_asym;
  require(generativeqc_system_set_external_electrostatics_v1(ctx, sys, &ext) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "expected extreme-magnitude asymmetric image_response rejection");
  const double extreme_sym[9] = {0.0, 1e308, 0.0, 1e308, 0.0, 0.0, 0.0, 0.0, 0.0};
  ext.periodic_image_response_hartree = extreme_sym;
  require(generativeqc_system_set_external_electrostatics_v1(ctx, sys, &ext) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "expected overflow-safe symmetric image_response acceptance");

  // Non-finite point charge rejected.
  const double ok_xyz[3] = {5.0, 0.0, 0.0};
  const double nan_q[1] = {std::nan("")};
  ext.point_xyz_bohr = ok_xyz;
  ext.point_charges = nan_q;
  ext.point_count = 1;
  ext.periodic_image_response_hartree = nullptr;
  require(generativeqc_system_set_external_electrostatics_v1(ctx, sys, &ext) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "expected NaN point charge rejection");

  // Size-query and insufficient-capacity handling on get_qmmm_result_v1.
  const double ok_q[1] = {-0.5};
  ext.point_charges = ok_q;
  require(generativeqc_system_set_external_electrostatics_v1(ctx, sys, &ext) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "expected valid point charge setup");
  generativeqc_method_descriptor mdesc{};
  mdesc.struct_size = sizeof(mdesc);
  mdesc.abi_version = GENERATIVEQC_ABI_VERSION;
  mdesc.method = GENERATIVEQC_METHOD_PBE_RKS;
  mdesc.max_iterations = 80;
  mdesc.diis_history = 8;
  mdesc.energy_tolerance = 1e-10;
  mdesc.density_tolerance = 1e-9;
  mdesc.precision_mode = GENERATIVEQC_PRECISION_FP64;
  generativeqc_calculation* calc = nullptr;
  require(generativeqc_calculation_prepare(ctx, sys, &mdesc, &calc) == GENERATIVEQC_STATUS_SUCCESS,
          "validation prepare failed");
  std::vector<double> fqm(9, 0.0);
  generativeqc_result_descriptor rdesc{};
  rdesc.struct_size = sizeof(rdesc);
  rdesc.abi_version = GENERATIVEQC_ABI_VERSION;
  rdesc.forces = fqm.data();
  rdesc.force_count = fqm.size();
  require(generativeqc_calculation_execute(calc, &rdesc) == GENERATIVEQC_STATUS_SUCCESS,
          "validation execute failed");
  generativeqc_qmmm_result_descriptor_v1 query{};
  query.struct_size = sizeof(query);
  query.abi_version = GENERATIVEQC_ABI_VERSION;
  require(generativeqc_calculation_get_qmmm_result_v1(calc, &query) == GENERATIVEQC_STATUS_SUCCESS,
          "size-only query failed");
  require(query.point_force_count == 3 && query.mulliken_charge_count == 3,
          "unexpected size-only query counts");
  double too_small[1] = {0.0};
  query.point_forces_hartree_bohr = too_small;
  query.point_force_capacity = 1;
  require(generativeqc_calculation_get_qmmm_result_v1(calc, &query) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "expected small capacity rejection");
  generativeqc_calculation_destroy(calc);

  // Energy-only CPU batch with GENERATIVEQC_BATCH_DISABLE_KS_EXPORT must succeed.
  {
    const generativeqc_system* systems[1] = {sys};
    generativeqc_batch* batch = nullptr;
    require(
        generativeqc_batch_prepare(ctx, systems, 1, &mdesc, GENERATIVEQC_BATCH_DISABLE_KS_EXPORT,
                                   &batch) == GENERATIVEQC_STATUS_SUCCESS,
        "DISABLE_KS_EXPORT batch prepare failed");
    generativeqc_batch_item_result_descriptor bres{};
    bres.struct_size = sizeof(bres);
    bres.abi_version = GENERATIVEQC_ABI_VERSION;
    require(generativeqc_batch_execute(batch, nullptr, 0, &bres, 1) == GENERATIVEQC_STATUS_SUCCESS,
            "DISABLE_KS_EXPORT energy-only embedding batch execute failed");
    require(bres.status == GENERATIVEQC_STATUS_SUCCESS && bres.converged &&
                std::abs(bres.energy - rdesc.energy) < 1e-12,
            "DISABLE_KS_EXPORT energy-only embedding batch energy mismatch");
    generativeqc_batch_destroy(batch);
  }

  // Unsupported method families (e.g. MP2) must reject active external electrostatics.
  {
    generativeqc_method_descriptor mp2_desc{};
    mp2_desc.struct_size = sizeof(mp2_desc);
    mp2_desc.abi_version = GENERATIVEQC_ABI_VERSION;
    mp2_desc.method = GENERATIVEQC_METHOD_MP2;
    mp2_desc.max_iterations = 80;
    mp2_desc.diis_history = 8;
    mp2_desc.energy_tolerance = 1e-10;
    mp2_desc.density_tolerance = 1e-9;
    mp2_desc.precision_mode = GENERATIVEQC_PRECISION_FP64;
    generativeqc_calculation* mp2_calc = nullptr;
    require(generativeqc_calculation_prepare(ctx, sys, &mp2_desc, &mp2_calc) ==
                GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "expected MP2 to reject active external electrostatics");
  }

  // NULL clears cleanly.
  require(generativeqc_system_set_external_electrostatics_v1(ctx, sys, nullptr) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "expected NULL clear success");

  generativeqc_system_destroy(sys);
}

void test_cuda_hf_guard(generativeqc_context* gpu_ctx) {
  const std::vector<generativeqc_atom> h2o = {
      {8, 0.0, 0.0, 0.2217},
      {1, 0.0, 1.4309, -0.8867},
      {1, 0.0, -1.4309, -0.8867},
  };
  generativeqc_builtin_basis_descriptor_v1 bdesc{};
  bdesc.struct_size = sizeof(bdesc);
  bdesc.abi_version = GENERATIVEQC_ABI_VERSION;
  bdesc.name = "sto-3g";
  bdesc.name_count = 6;
  bdesc.atoms = h2o.data();
  bdesc.atom_count = h2o.size();
  bdesc.representation = GENERATIVEQC_BASIS_CARTESIAN;
  bdesc.charge = 0;
  bdesc.multiplicity = 1;
  generativeqc_system* sys = nullptr;
  require(generativeqc_system_create_builtin_basis_v1(gpu_ctx, &bdesc, &sys) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "cuda hf guard system create failed");
  const double xyz[3] = {5.0, 0.0, 0.0};
  const double q[1] = {-0.5};
  generativeqc_external_electrostatics_descriptor_v1 ext{};
  ext.struct_size = sizeof(ext);
  ext.abi_version = GENERATIVEQC_ABI_VERSION;
  ext.point_xyz_bohr = xyz;
  ext.point_charges = q;
  ext.point_count = 1;
  require(generativeqc_system_set_external_electrostatics_v1(gpu_ctx, sys, &ext) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "cuda hf guard ext set failed");
  generativeqc_method_descriptor mdesc{};
  mdesc.struct_size = sizeof(mdesc);
  mdesc.abi_version = GENERATIVEQC_ABI_VERSION;
  mdesc.method = GENERATIVEQC_METHOD_RHF;
  mdesc.max_iterations = 50;
  mdesc.diis_history = 8;
  mdesc.energy_tolerance = 1e-10;
  mdesc.density_tolerance = 1e-9;
  mdesc.precision_mode = GENERATIVEQC_PRECISION_FP64;
  generativeqc_calculation* calc = nullptr;
  require(generativeqc_calculation_prepare(gpu_ctx, sys, &mdesc, &calc) ==
              GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "expected NOT_IMPLEMENTED for CUDA RHF with external electrostatics");
  generativeqc_system_destroy(sys);
  std::printf("[PASS-CHECK] CUDA RHF external-electrostatics guard (NOT_IMPLEMENTED)\n");
}

void test_gfn2_batch_qmmm(generativeqc_context* ctx, const std::string& label) {
  constexpr std::size_t B = 4;
  const std::vector<generativeqc_atom> base_h2o = {
      {8, 0.0, 0.0, 0.2217},
      {1, 0.0, 1.4309, -0.8867},
      {1, 0.0, -1.4309, -0.8867},
  };
  auto make_step_data = [&](int step) {
    struct ItemData {
      std::vector<generativeqc_atom> atoms;
      std::vector<double> coords;
      std::vector<double> mm_xyz;
      std::vector<double> mm_q;
      std::vector<double> b_shift;
      std::vector<double> a_resp;
    };
    std::vector<ItemData> items(B);
    const std::size_t n_pc_table[2][B] = {{3, 5, 2, 4}, {4, 3, 6, 2}};
    for (std::size_t b = 0; b < B; ++b) {
      auto& it = items[b];
      it.atoms = base_h2o;
      const double shift = 0.03 * static_cast<double>(b + 1) + 0.015 * static_cast<double>(step);
      it.atoms[0].z += 0.5 * shift;
      it.atoms[1].y += shift;
      it.atoms[2].x -= 0.7 * shift;
      it.coords.reserve(9);
      for (const auto& a : it.atoms) {
        it.coords.push_back(a.x);
        it.coords.push_back(a.y);
        it.coords.push_back(a.z);
      }
      const std::size_t npc = n_pc_table[step][b];
      it.mm_xyz.reserve(3 * npc);
      it.mm_q.reserve(npc);
      for (std::size_t m = 0; m < npc; ++m) {
        const double ang = 0.6 * static_cast<double>(m + 1) + 0.25 * static_cast<double>(b) +
                           0.1 * static_cast<double>(step);
        const double r = 5.0 + 0.4 * static_cast<double>(m);
        it.mm_xyz.push_back(r * std::cos(ang));
        it.mm_xyz.push_back(r * std::sin(ang));
        it.mm_xyz.push_back(-0.5 + 0.3 * static_cast<double>(m));
        it.mm_q.push_back((m % 2 == 0) ? -0.45 : 0.45);
      }
      const double bs = 0.01 * static_cast<double>(b + 1 + step);
      it.b_shift = {-0.030 - bs, 0.018 + 0.5 * bs, -0.012 + 0.2 * bs};
      it.a_resp = {
          -0.075 - 0.1 * bs,
          -0.070,
          -0.071,  //
          -0.070,
          -0.074 - 0.1 * bs,
          -0.069,  //
          -0.071,
          -0.069,
          -0.073 - 0.1 * bs,
      };
    }
    return items;
  };

  const auto step0 = make_step_data(0);
  std::vector<generativeqc_system*> sys_handles(B, nullptr);
  for (std::size_t b = 0; b < B; ++b) {
    generativeqc_system_descriptor sdesc{};
    sdesc.struct_size = sizeof(sdesc);
    sdesc.abi_version = GENERATIVEQC_ABI_VERSION;
    sdesc.atoms = step0[b].atoms.data();
    sdesc.atom_count = static_cast<uint32_t>(step0[b].atoms.size());
    sdesc.charge = 0;
    sdesc.multiplicity = 1;
    sdesc.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
    require(generativeqc_system_create(ctx, &sdesc, &sys_handles[b]) == GENERATIVEQC_STATUS_SUCCESS,
            label + ": batch system_create failed");
    generativeqc_external_electrostatics_descriptor_v1 ext{};
    ext.struct_size = sizeof(ext);
    ext.abi_version = GENERATIVEQC_ABI_VERSION;
    ext.point_count = step0[b].mm_q.size();
    ext.point_xyz_bohr = step0[b].mm_xyz.data();
    ext.point_charges = step0[b].mm_q.data();
    ext.periodic_mm_shift_hartree = step0[b].b_shift.data();
    ext.periodic_image_response_hartree = step0[b].a_resp.data();
    require(generativeqc_system_set_external_electrostatics_v1(ctx, sys_handles[b], &ext) ==
                GENERATIVEQC_STATUS_SUCCESS,
            label + ": initial set_external_electrostatics failed");
  }

  generativeqc_method_descriptor mdesc{};
  mdesc.struct_size = sizeof(mdesc);
  mdesc.abi_version = GENERATIVEQC_ABI_VERSION;
  mdesc.method = GENERATIVEQC_METHOD_GFN2_XTB;
  mdesc.max_iterations = 100;
  mdesc.diis_history = 8;
  mdesc.energy_tolerance = 1e-11;
  mdesc.density_tolerance = 1e-10;
  mdesc.precision_mode = GENERATIVEQC_PRECISION_FP64;

  generativeqc_batch* batch = nullptr;
  require(generativeqc_batch_prepare(ctx, sys_handles.data(), static_cast<uint32_t>(B), &mdesc,
                                     GENERATIVEQC_BATCH_ENABLE_WARM_STARTS,
                                     &batch) == GENERATIVEQC_STATUS_SUCCESS &&
              batch != nullptr,
          label + ": batch_prepare failed");

  for (int step = 0; step < 2; ++step) {
    const auto data = (step == 0) ? step0 : make_step_data(1);
    std::vector<generativeqc_batch_input_descriptor> inputs(B);
    std::vector<std::vector<double>> fqm(B, std::vector<double>(9, 0.0));
    std::vector<generativeqc_batch_item_result_descriptor> results(B);
    for (std::size_t b = 0; b < B; ++b) {
      if (step == 1) {
        generativeqc_external_electrostatics_descriptor_v1 ext{};
        ext.struct_size = sizeof(ext);
        ext.abi_version = GENERATIVEQC_ABI_VERSION;
        ext.point_count = data[b].mm_q.size();
        ext.point_xyz_bohr = data[b].mm_xyz.data();
        ext.point_charges = data[b].mm_q.data();
        ext.periodic_mm_shift_hartree = data[b].b_shift.data();
        ext.periodic_image_response_hartree = data[b].a_resp.data();
        require(generativeqc_batch_set_external_electrostatics_v1(
                    batch, static_cast<uint32_t>(b), &ext) == GENERATIVEQC_STATUS_SUCCESS,
                label + ": batch_set_external_electrostatics_v1 failed");
      }
      inputs[b] = {};
      inputs[b].struct_size = sizeof(inputs[b]);
      inputs[b].abi_version = GENERATIVEQC_ABI_VERSION;
      inputs[b].coordinates = data[b].coords.data();
      inputs[b].coordinate_count = static_cast<uint32_t>(data[b].coords.size());
      results[b] = {};
      results[b].struct_size = sizeof(results[b]);
      results[b].abi_version = GENERATIVEQC_ABI_VERSION;
      results[b].forces = fqm[b].data();
      results[b].force_count = static_cast<uint32_t>(fqm[b].size());
    }
    require(
        generativeqc_batch_execute(batch, inputs.data(), static_cast<uint32_t>(B), results.data(),
                                   static_cast<uint32_t>(B)) == GENERATIVEQC_STATUS_SUCCESS,
        label + ": batch_execute failed");

    double max_de = 0.0, max_df_qm = 0.0, max_df_mm = 0.0, max_dq = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      require(results[b].status == GENERATIVEQC_STATUS_SUCCESS && results[b].converged == 1,
              label + ": batch item did not converge");
      generativeqc_qmmm_result_descriptor_v1 query{};
      query.struct_size = sizeof(query);
      query.abi_version = GENERATIVEQC_ABI_VERSION;
      require(generativeqc_batch_get_qmmm_result_v1(batch, static_cast<uint32_t>(b), &query) ==
                  GENERATIVEQC_STATUS_SUCCESS,
              label + ": batch_get_qmmm_result_v1 size query failed");
      require(
          query.point_force_count == 3 * data[b].mm_q.size() && query.mulliken_charge_count == 3,
          label + ": unexpected batch QM/MM result counts");

      std::vector<double> fmm(query.point_force_count, 0.0);
      std::vector<double> qmul(query.mulliken_charge_count, 0.0);
      query.point_forces_hartree_bohr = fmm.data();
      query.point_force_capacity = fmm.size();
      query.mulliken_charges = qmul.data();
      query.mulliken_charge_capacity = qmul.size();
      require(generativeqc_batch_get_qmmm_result_v1(batch, static_cast<uint32_t>(b), &query) ==
                  GENERATIVEQC_STATUS_SUCCESS,
              label + ": batch_get_qmmm_result_v1 copy failed");

      const auto ref = run_single(ctx, data[b].atoms, "", GENERATIVEQC_BASIS_SPHERICAL, 0, 1,
                                  GENERATIVEQC_METHOD_GFN2_XTB, data[b].mm_xyz, data[b].mm_q,
                                  data[b].b_shift, data[b].a_resp, true);
      const double de = std::abs(results[b].energy - ref.energy);
      require(std::isfinite(de), label + ": nonfinite batch QM/MM energy difference");
      max_de = std::max(max_de, de);
      for (std::size_t k = 0; k < fqm[b].size(); ++k) {
        const double diff = std::abs(fqm[b][k] - ref.forces_qm[k]);
        require(std::isfinite(diff), label + ": nonfinite batch QM/MM QM force difference");
        max_df_qm = std::max(max_df_qm, diff);
      }
      for (std::size_t k = 0; k < fmm.size(); ++k) {
        const double diff = std::abs(fmm[k] - ref.forces_mm[k]);
        require(std::isfinite(diff), label + ": nonfinite batch QM/MM MM force difference");
        max_df_mm = std::max(max_df_mm, diff);
      }
      for (std::size_t k = 0; k < qmul.size(); ++k) {
        const double diff = std::abs(qmul[k] - ref.mulliken[k]);
        require(std::isfinite(diff), label + ": nonfinite batch QM/MM Mulliken difference");
        max_dq = std::max(max_dq, diff);
      }
    }
    std::printf("[BATCH-QMMM] %-28s step=%d dE=%.3e  dF_qm=%.3e  dF_mm=%.3e  dq=%.3e\n",
                label.c_str(), step, max_de, max_df_qm, max_df_mm, max_dq);
    std::fflush(stdout);
    require(max_de < 1e-10, label + ": batch QM/MM energy parity failed");
    require(max_df_qm < 1e-8, label + ": batch QM/MM QM force parity failed");
    require(max_df_mm < 1e-8, label + ": batch QM/MM MM force parity failed");
    require(max_dq < 1e-8, label + ": batch QM/MM Mulliken parity failed");
  }

  generativeqc_batch_destroy(batch);
  for (auto* s : sys_handles) generativeqc_system_destroy(s);
}

}  // namespace

int main(int argc, char** argv) {
  bool run_cuda = false;
  bool cuda_parity_only = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--cuda") == 0) run_cuda = true;
    if (std::strcmp(argv[i], "--cuda-parity-only") == 0) {
      run_cuda = true;
      cuda_parity_only = true;
    }
  }
  generativeqc_context* ctx = make_context(GENERATIVEQC_BACKEND_CPU_REFERENCE);
  test_validation(ctx);

  const std::vector<generativeqc_atom> h2o = {
      {8, 0.0, 0.0, 0.2217},
      {1, 0.0, 1.4309, -0.8867},
      {1, 0.0, -1.4309, -0.8867},
  };
  // One nearby TIP3P water as 3 external point charges (in Bohr).
  const std::vector<double> mm_xyz = {
      5.2, 0.6,  -0.4,  // O
      6.1, 1.9,  -0.9,  // H1
      4.5, -0.5, -1.7,  // H2
  };
  const std::vector<double> mm_q = {-0.834, 0.417, 0.417};

  // Non-trivial symmetric periodic shift b and Ewald-like image response A (Hartree).
  const std::vector<double> b_h2o = {-0.035, 0.021, -0.014};
  const std::vector<double> a_h2o = {
      -0.075, -0.071, -0.072,  //
      -0.071, -0.074, -0.070,  //
      -0.072, -0.070, -0.073,
  };

  if (!run_cuda) {
    // Detect whether CPU GFN2-xTB's LP64 OpenBLAS runtime is available in this environment
    // (minimal C++ CI containers without OpenBLAS run HF/DFT checks only).
    bool cpu_gfn2_available = true;
    {
      generativeqc_system* probe_sys = nullptr;
      generativeqc_system_descriptor sdesc{};
      sdesc.struct_size = sizeof(sdesc);
      sdesc.abi_version = GENERATIVEQC_ABI_VERSION;
      sdesc.atoms = h2o.data();
      sdesc.atom_count = static_cast<uint32_t>(h2o.size());
      sdesc.charge = 0;
      sdesc.multiplicity = 1;
      if (generativeqc_system_create(ctx, &sdesc, &probe_sys) == GENERATIVEQC_STATUS_SUCCESS) {
        generativeqc_method_descriptor mdesc{};
        mdesc.struct_size = sizeof(mdesc);
        mdesc.abi_version = GENERATIVEQC_ABI_VERSION;
        mdesc.method = GENERATIVEQC_METHOD_GFN2_XTB;
        mdesc.max_iterations = 50;
        mdesc.diis_history = 8;
        mdesc.energy_tolerance = 1e-8;
        mdesc.density_tolerance = 1e-7;
        mdesc.precision_mode = GENERATIVEQC_PRECISION_FP64;
        generativeqc_calculation* probe_calc = nullptr;
        if (generativeqc_calculation_prepare(ctx, probe_sys, &mdesc, &probe_calc) ==
            GENERATIVEQC_STATUS_SUCCESS) {
          generativeqc_result_descriptor rdesc{};
          rdesc.struct_size = sizeof(rdesc);
          rdesc.abi_version = GENERATIVEQC_ABI_VERSION;
          const auto st = generativeqc_calculation_execute(probe_calc, &rdesc);
          if (st != GENERATIVEQC_STATUS_SUCCESS) {
            const char* d = generativeqc_context_get_last_detail(ctx);
            if (d != nullptr && std::strstr(d, "OpenBLAS") != nullptr) {
              cpu_gfn2_available = false;
            }
          }
          generativeqc_calculation_destroy(probe_calc);
        }
        generativeqc_system_destroy(probe_sys);
      }
    }
    verify_case(ctx, "RHF/sto-3g point-charge", h2o, "sto-3g", GENERATIVEQC_BASIS_CARTESIAN, 0, 1,
                GENERATIVEQC_METHOD_RHF, mm_xyz, mm_q, {}, {}, 1e-6);
    verify_case(ctx, "RHF/sto-3g periodic+pc", h2o, "sto-3g", GENERATIVEQC_BASIS_CARTESIAN, 0, 1,
                GENERATIVEQC_METHOD_RHF, mm_xyz, mm_q, b_h2o, a_h2o, 1e-6);
    verify_case(ctx, "UHF/sto-3g H2O+ periodic+pc", h2o, "sto-3g", GENERATIVEQC_BASIS_CARTESIAN, 1,
                2, GENERATIVEQC_METHOD_UHF, mm_xyz, mm_q, b_h2o, a_h2o, 1e-6);
    verify_case(ctx, "PBE/def2-svp sph point-charge", h2o, "def2-svp", GENERATIVEQC_BASIS_SPHERICAL,
                0, 1, GENERATIVEQC_METHOD_PBE_RKS, mm_xyz, mm_q, {}, {}, 1e-5);
    verify_case(ctx, "PBE/def2-svp sph periodic+pc", h2o, "def2-svp", GENERATIVEQC_BASIS_SPHERICAL,
                0, 1, GENERATIVEQC_METHOD_PBE_RKS, mm_xyz, mm_q, b_h2o, a_h2o, 1e-5);
    verify_case(ctx, "r2SCAN/6-31g* cart periodic+pc", h2o, "6-31g*", GENERATIVEQC_BASIS_CARTESIAN,
                0, 1, GENERATIVEQC_METHOD_R2SCAN_RKS, mm_xyz, mm_q, b_h2o, a_h2o, 1e-5);
    verify_case(ctx, "PBE-UKS/sto-3g H2O+ per+pc", h2o, "sto-3g", GENERATIVEQC_BASIS_CARTESIAN, 1,
                2, GENERATIVEQC_METHOD_PBE_UKS, mm_xyz, mm_q, b_h2o, a_h2o, 1e-5);
    if (cpu_gfn2_available) {
      verify_case(ctx, "GFN2-xTB point-charge", h2o, "", GENERATIVEQC_BASIS_SPHERICAL, 0, 1,
                  GENERATIVEQC_METHOD_GFN2_XTB, mm_xyz, mm_q, {}, {}, 1e-6);
      verify_case(ctx, "GFN2-xTB periodic+pc", h2o, "", GENERATIVEQC_BASIS_SPHERICAL, 0, 1,
                  GENERATIVEQC_METHOD_GFN2_XTB, mm_xyz, mm_q, b_h2o, a_h2o, 1e-6);
      test_gfn2_batch_qmmm(ctx, "CPU GFN2-xTB B=4 QM/MM");
    } else {
      std::printf("[SKIP-CHECK] CPU GFN2-xTB QM/MM (LP64 OpenBLAS runtime unavailable)\n");
    }
    verify_case(ctx, "PBE-D4/def2-svp sph per+pc", h2o, "def2-svp", GENERATIVEQC_BASIS_SPHERICAL, 0,
                1, GENERATIVEQC_METHOD_PBE_D4_RKS, mm_xyz, mm_q, b_h2o, a_h2o, 1e-5);
    verify_case(ctx, "PBE/def2-tzvp (f-shell) per+pc", h2o, "def2-tzvp",
                GENERATIVEQC_BASIS_SPHERICAL, 0, 1, GENERATIVEQC_METHOD_PBE_RKS, mm_xyz, mm_q,
                b_h2o, a_h2o, 1e-5);
    // Diffuse-basis periodic Lowdin regression: verifies strictly bounded atomic charges
    // and exact Daleckii-Krein S^{1/2} overlap-derivative nuclear gradients on aug-cc-pvdz.
    verify_case(ctx, "PBE/aug-cc-pvdz diffuse per+pc", h2o, "aug-cc-pvdz",
                GENERATIVEQC_BASIS_SPHERICAL, 0, 1, GENERATIVEQC_METHOD_PBE_RKS, mm_xyz, mm_q,
                b_h2o, a_h2o, 1e-5);
    generativeqc_context_destroy(ctx);
    std::printf("ALL CPU QM/MM EMBEDDING GATES PASSED.\n");
    return 0;
  }

  // CUDA Gate 1 (FD forces) + Gate 2 (CPU vs CUDA parity).
  generativeqc_context* gpu_ctx = make_context(GENERATIVEQC_BACKEND_CUDA);
  test_cuda_hf_guard(gpu_ctx);
  auto check_parity = [&](const std::string& label, const std::vector<generativeqc_atom>& atoms,
                          const std::string& basis, generativeqc_basis_representation repr,
                          int charge, unsigned mult, generativeqc_method method,
                          const std::vector<double>& xyz_env, const std::vector<double>& q_env,
                          const std::vector<double>& b, const std::vector<double>& a) {
    const auto cpu_res =
        run_single(ctx, atoms, basis, repr, charge, mult, method, xyz_env, q_env, b, a, true);
    const auto gpu_res =
        run_single(gpu_ctx, atoms, basis, repr, charge, mult, method, xyz_env, q_env, b, a, true);
    const double de = std::abs(cpu_res.energy - gpu_res.energy);
    require(std::isfinite(de), label + ": nonfinite CPU/CUDA energy difference");
    double max_df_qm = 0.0, max_df_mm = 0.0, max_dq = 0.0;
    for (size_t k = 0; k < cpu_res.forces_qm.size(); ++k) {
      const double diff = std::abs(cpu_res.forces_qm[k] - gpu_res.forces_qm[k]);
      require(std::isfinite(diff), label + ": nonfinite CPU/CUDA QM force difference");
      max_df_qm = std::max(max_df_qm, diff);
    }
    for (size_t k = 0; k < cpu_res.forces_mm.size(); ++k) {
      const double diff = std::abs(cpu_res.forces_mm[k] - gpu_res.forces_mm[k]);
      require(std::isfinite(diff), label + ": nonfinite CPU/CUDA MM force difference");
      max_df_mm = std::max(max_df_mm, diff);
    }
    for (size_t k = 0; k < cpu_res.mulliken.size(); ++k) {
      const double diff = std::abs(cpu_res.mulliken[k] - gpu_res.mulliken[k]);
      require(std::isfinite(diff), label + ": nonfinite CPU/CUDA Mulliken difference");
      max_dq = std::max(max_dq, diff);
    }
    std::printf("[PARITY]     %-34s dE=%.3e  dF_qm=%.3e  dF_mm=%.3e  dq=%.3e\n", label.c_str(), de,
                max_df_qm, max_df_mm, max_dq);
    std::fflush(stdout);
    require(de < 1e-10, label + ": CPU/CUDA energy parity failed");
    require(max_df_qm < 1e-7, label + ": CPU/CUDA QM force parity failed");
    require(max_df_mm < 1e-7, label + ": CPU/CUDA MM force parity failed");
    require(max_dq < 1e-8, label + ": CPU/CUDA Mulliken parity failed");
  };

  // Large deterministic neutral MM charge cloud (512 point charges) to test
  // multi-block CUDA point-charge accumulation and warp-stride loops.
  std::vector<double> many_xyz;
  std::vector<double> many_q;
  many_xyz.reserve(3 * 512);
  many_q.reserve(512);
  for (int m = 0; m < 512; ++m) {
    const double theta = 0.37 * static_cast<double>(m);
    const double phi = 0.19 * static_cast<double>(m) - 1.2;
    const double rad = 6.5 + 0.025 * static_cast<double>(m % 40);
    many_xyz.push_back(rad * std::cos(theta) * std::cos(phi));
    many_xyz.push_back(rad * std::sin(theta) * std::cos(phi));
    many_xyz.push_back(rad * std::sin(phi));
    many_q.push_back((m % 2 == 0) ? 0.35 : -0.35);
  }

  check_parity("PBE/def2-svp sph point-charge", h2o, "def2-svp", GENERATIVEQC_BASIS_SPHERICAL, 0, 1,
               GENERATIVEQC_METHOD_PBE_RKS, mm_xyz, mm_q, {}, {});
  check_parity("PBE/def2-svp sph periodic+pc", h2o, "def2-svp", GENERATIVEQC_BASIS_SPHERICAL, 0, 1,
               GENERATIVEQC_METHOD_PBE_RKS, mm_xyz, mm_q, b_h2o, a_h2o);
  check_parity("PBE-D4/def2-svp sph per+pc", h2o, "def2-svp", GENERATIVEQC_BASIS_SPHERICAL, 0, 1,
               GENERATIVEQC_METHOD_PBE_D4_RKS, mm_xyz, mm_q, b_h2o, a_h2o);
  check_parity("PBE/def2-tzvp (f-shell) per+pc", h2o, "def2-tzvp", GENERATIVEQC_BASIS_SPHERICAL, 0,
               1, GENERATIVEQC_METHOD_PBE_RKS, mm_xyz, mm_q, b_h2o, a_h2o);
  check_parity("PBE/aug-cc-pvdz diffuse per+pc", h2o, "aug-cc-pvdz", GENERATIVEQC_BASIS_SPHERICAL,
               0, 1, GENERATIVEQC_METHOD_PBE_RKS, mm_xyz, mm_q, b_h2o, a_h2o);
  check_parity("PBE/def2-svp 512-MM periodic+pc", h2o, "def2-svp", GENERATIVEQC_BASIS_SPHERICAL, 0,
               1, GENERATIVEQC_METHOD_PBE_RKS, many_xyz, many_q, b_h2o, a_h2o);
  check_parity("r2SCAN/6-31g* cart periodic+pc", h2o, "6-31g*", GENERATIVEQC_BASIS_CARTESIAN, 0, 1,
               GENERATIVEQC_METHOD_R2SCAN_RKS, mm_xyz, mm_q, b_h2o, a_h2o);
  check_parity("PBE-UKS/sto-3g H2O+ per+pc", h2o, "sto-3g", GENERATIVEQC_BASIS_CARTESIAN, 1, 2,
               GENERATIVEQC_METHOD_PBE_UKS, mm_xyz, mm_q, b_h2o, a_h2o);
  // Well-separated dimer (25 Bohr apart) so even the most diffuse STO-3G H
  // primitive pair (alpha ~ 0.1689, mu ~ 0.0845 => mu * R^2 ~ 52.8 > 45.0)
  // triggers host/device Gaussian overlap screening and exercises d_vext
  // zero-initialization on CUDA.
  const std::vector<generativeqc_atom> separated_h2_dimer = {
      {1, 0.0, 0.0, 0.0},
      {1, 0.0, 0.0, 1.4},
      {1, 25.0, 0.0, 0.0},
      {1, 25.0, 0.0, 1.4},
  };
  check_parity("PBE/sto-3g separated-dimer screened", separated_h2_dimer, "sto-3g",
               GENERATIVEQC_BASIS_CARTESIAN, 0, 1, GENERATIVEQC_METHOD_PBE_RKS, mm_xyz, mm_q, {},
               {});
  check_parity("GFN2-xTB point-charge", h2o, "", GENERATIVEQC_BASIS_SPHERICAL, 0, 1,
               GENERATIVEQC_METHOD_GFN2_XTB, mm_xyz, mm_q, {}, {});
  check_parity("GFN2-xTB periodic+pc", h2o, "", GENERATIVEQC_BASIS_SPHERICAL, 0, 1,
               GENERATIVEQC_METHOD_GFN2_XTB, mm_xyz, mm_q, b_h2o, a_h2o);
  check_parity("GFN2-xTB 512-MM periodic+pc", h2o, "", GENERATIVEQC_BASIS_SPHERICAL, 0, 1,
               GENERATIVEQC_METHOD_GFN2_XTB, many_xyz, many_q, b_h2o, a_h2o);
  test_gfn2_batch_qmmm(gpu_ctx, "CUDA GFN2-xTB B=4 QM/MM");
  if (!cuda_parity_only) {
    verify_case(gpu_ctx, "CUDA PBE/def2-svp periodic+pc", h2o, "def2-svp",
                GENERATIVEQC_BASIS_SPHERICAL, 0, 1, GENERATIVEQC_METHOD_PBE_RKS, mm_xyz, mm_q,
                b_h2o, a_h2o, 1e-5);
    verify_case(gpu_ctx, "CUDA PBE/def2-tzvp f-shell", h2o, "def2-tzvp",
                GENERATIVEQC_BASIS_SPHERICAL, 0, 1, GENERATIVEQC_METHOD_PBE_RKS, mm_xyz, mm_q,
                b_h2o, a_h2o, 1e-5);
    verify_case(gpu_ctx, "CUDA PBE/aug-cc-pvdz diffuse", h2o, "aug-cc-pvdz",
                GENERATIVEQC_BASIS_SPHERICAL, 0, 1, GENERATIVEQC_METHOD_PBE_RKS, mm_xyz, mm_q,
                b_h2o, a_h2o, 1e-5);
    verify_case(gpu_ctx, "CUDA GFN2-xTB periodic+pc", h2o, "", GENERATIVEQC_BASIS_SPHERICAL, 0, 1,
                GENERATIVEQC_METHOD_GFN2_XTB, mm_xyz, mm_q, b_h2o, a_h2o, 1e-6);
  }

  generativeqc_context_destroy(gpu_ctx);
  generativeqc_context_destroy(ctx);
  std::printf("ALL CUDA QM/MM EMBEDDING GATES PASSED.\n");
  return 0;
}
