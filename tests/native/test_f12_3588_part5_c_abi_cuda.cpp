#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "generativeqc/f12.h"
#include "generativeqc/generativeqc.h"
#include "integrals/df_f12_cuda.hpp"
#include "integrals/ecp_f12_catalog.hpp"
#include "integrals/f12_geminal.hpp"
#include "integrals/s_integrals.hpp"
#include "integrals/x2c_1e.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_ao_mo_cuda.hpp"
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_corrections.hpp"
#include "posthf/f12_focal.hpp"
#include "posthf/f12_molecular.hpp"
#include "solver/orbital_stability.hpp"

#if GENERATIVEQC_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

namespace {

using namespace generativeqc;
using namespace generativeqc::f12;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("TEST FAILURE: " + msg);
  }
}

void require_near(double actual, double expected, double tol, const std::string& label) {
  const double err = std::abs(actual - expected);
  if (!std::isfinite(actual) || !std::isfinite(expected) || err > tol) {
    throw std::runtime_error("TEST FAILURE (" + label + "): actual=" + std::to_string(actual) +
                             " expected=" + std::to_string(expected) +
                             " err=" + std::to_string(err) + " > tol=" + std::to_string(tol));
  }
}

void require_vec_near(const std::vector<double>& a, const std::vector<double>& b, double tol,
                      const std::string& label) {
  require(!a.empty(), label + ": empty vector");
  require(a.size() == b.size(), label + ": size mismatch");
  double max_err = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      throw std::runtime_error("TEST FAILURE (" + label + "): non-finite value at index " +
                               std::to_string(i));
    }
    const double e = std::abs(a[i] - b[i]);
    if (e > max_err) max_err = e;
  }
  if (!(max_err <= tol)) {
    throw std::runtime_error("TEST FAILURE (" + label + "): max_err=" + std::to_string(max_err) +
                             " > tol=" + std::to_string(tol));
  }
}

bool has_usable_cuda_device() {
#if GENERATIVEQC_HAS_CUDA
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return false;
  cudaDeviceProp prop{};
  return cudaGetDeviceProperties(&prop, 0) == cudaSuccess;
#else
  return false;
#endif
}

struct WaterBasisBundle {
  core::System obs_d;
  core::System cabs_d;
  core::System aux_d;
  core::System jk_d;
  core::System obs_t;
  core::System cabs_t;
  core::System aux_t;
  core::System jk_t;
};

// Build compact H2O (charge=0, mult=1) or H2O+ (charge=+1, mult=2) with distinct D/T OBS, CABS,
// RIFIT, and JKFit bases so separate JKFit/RIFIT and two-point CBS extrapolation are exercised.
WaterBasisBundle make_water_bundle(int charge, int multiplicity) {
  const std::vector<core::Atom> atoms{
      {8, {0.0, 0.0, 0.0}},
      {1, {0.0, 1.430428, 1.107157}},
      {1, {0.0, -1.430428, 1.107157}},
  };
  auto make_sys = [&](std::vector<core::Shell> shells) {
    core::System s{};
    s.atoms = atoms;
    s.charge = charge;
    s.multiplicity = multiplicity;
    s.basis_representation = core::kSphericalBasis;
    s.shells = std::move(shells);
    return s;
  };

  WaterBasisBundle b;
  // Lower-cardinal (D) OBS: STO-3G-like core + split valence + p on O, split s on H.
  b.obs_d = make_sys({
      {0, 0, {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}}},
      {0, 0, {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}, {0.3803890, 0.70011547}}},
      {0, 1, {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}, {0.3803890, 0.39195739}}},
      {1, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
      {2, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
  });
  // Higher-cardinal (T) OBS: add tighter s/p + polarization d on O and p on H.
  b.obs_t = make_sys({
      {0, 0, {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}}},
      {0, 0, {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}}},
      {0, 0, {{0.35, 1.0}}},
      {0, 1, {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}}},
      {0, 1, {{0.38, 1.0}}},
      {0, 2, {{1.15, 1.0}}},
      {1, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}}},
      {1, 0, {{0.19, 1.0}}},
      {1, 1, {{0.85, 1.0}}},
      {2, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}}},
      {2, 0, {{0.19, 1.0}}},
      {2, 1, {{0.85, 1.0}}},
  });

  // CABS+ complement bases.
  b.cabs_d = make_sys({
      {0, 0, {{2.2, 1.0}}},
      {0, 1, {{1.9, 1.0}}},
      {0, 2, {{1.3, 1.0}}},
      {1, 0, {{1.3, 1.0}}},
      {1, 1, {{1.0, 1.0}}},
      {2, 0, {{1.3, 1.0}}},
      {2, 1, {{1.0, 1.0}}},
  });
  b.cabs_t = make_sys({
      {0, 0, {{3.0, 1.0}}},
      {0, 1, {{2.6, 1.0}}},
      {0, 2, {{2.1, 1.0}}},
      {1, 0, {{1.6, 1.0}}},
      {1, 1, {{1.4, 1.0}}},
      {2, 0, {{1.6, 1.0}}},
      {2, 1, {{1.4, 1.0}}},
  });

  // Correlation RIFIT bases (distinct from JKFit below).
  b.aux_d = make_sys({
      {0, 0, {{48.0, 1.0}}},
      {0, 0, {{14.0, 1.0}}},
      {0, 0, {{4.2, 1.0}}},
      {0, 0, {{1.2, 1.0}}},
      {0, 0, {{0.35, 1.0}}},
      {0, 1, {{8.5, 1.0}}},
      {0, 1, {{2.4, 1.0}}},
      {0, 1, {{0.7, 1.0}}},
      {0, 2, {{3.2, 1.0}}},
      {0, 2, {{0.95, 1.0}}},
      {1, 0, {{6.5, 1.0}}},
      {1, 0, {{1.8, 1.0}}},
      {1, 0, {{0.5, 1.0}}},
      {1, 1, {{1.5, 1.0}}},
      {2, 0, {{6.5, 1.0}}},
      {2, 0, {{1.8, 1.0}}},
      {2, 0, {{0.5, 1.0}}},
      {2, 1, {{1.5, 1.0}}},
  });
  b.aux_t = make_sys({
      {0, 0, {{60.0, 1.0}}},
      {0, 0, {{18.0, 1.0}}},
      {0, 0, {{5.5, 1.0}}},
      {0, 0, {{1.7, 1.0}}},
      {0, 0, {{0.5, 1.0}}},
      {0, 1, {{11.0, 1.0}}},
      {0, 1, {{3.1, 1.0}}},
      {0, 1, {{0.9, 1.0}}},
      {0, 2, {{4.0, 1.0}}},
      {0, 2, {{1.2, 1.0}}},
      {1, 0, {{8.0, 1.0}}},
      {1, 0, {{2.2, 1.0}}},
      {1, 0, {{0.6, 1.0}}},
      {1, 1, {{1.9, 1.0}}},
      {2, 0, {{8.0, 1.0}}},
      {2, 0, {{2.2, 1.0}}},
      {2, 0, {{0.6, 1.0}}},
      {2, 1, {{1.9, 1.0}}},
  });

  // Separate JKFit bases (slightly different exponents & extra tight core s so aux_jk != aux).
  b.jk_d = make_sys({
      {0, 0, {{120.0, 1.0}}}, {0, 0, {{34.0, 1.0}}}, {0, 0, {{10.0, 1.0}}}, {0, 0, {{3.0, 1.0}}},
      {0, 0, {{0.9, 1.0}}},   {0, 0, {{0.28, 1.0}}}, {0, 1, {{10.0, 1.0}}}, {0, 1, {{2.8, 1.0}}},
      {0, 1, {{0.8, 1.0}}},   {0, 2, {{3.6, 1.0}}},  {0, 2, {{1.05, 1.0}}}, {1, 0, {{9.0, 1.0}}},
      {1, 0, {{2.5, 1.0}}},   {1, 0, {{0.7, 1.0}}},  {1, 1, {{1.7, 1.0}}},  {2, 0, {{9.0, 1.0}}},
      {2, 0, {{2.5, 1.0}}},   {2, 0, {{0.7, 1.0}}},  {2, 1, {{1.7, 1.0}}},
  });
  b.jk_t = make_sys({
      {0, 0, {{140.0, 1.0}}}, {0, 0, {{40.0, 1.0}}}, {0, 0, {{12.0, 1.0}}}, {0, 0, {{3.6, 1.0}}},
      {0, 0, {{1.1, 1.0}}},   {0, 0, {{0.32, 1.0}}}, {0, 1, {{12.0, 1.0}}}, {0, 1, {{3.4, 1.0}}},
      {0, 1, {{0.95, 1.0}}},  {0, 2, {{4.4, 1.0}}},  {0, 2, {{1.3, 1.0}}},  {1, 0, {{10.5, 1.0}}},
      {1, 0, {{3.0, 1.0}}},   {1, 0, {{0.8, 1.0}}},  {1, 1, {{2.0, 1.0}}},  {2, 0, {{10.5, 1.0}}},
      {2, 0, {{3.0, 1.0}}},   {2, 0, {{0.8, 1.0}}},  {2, 1, {{2.0, 1.0}}},
  });
  return b;
}

generativeqc_system* create_c_system(generativeqc_context* ctx, const core::System& sys) {
  std::vector<generativeqc_atom> atoms;
  atoms.reserve(sys.atoms.size());
  for (const auto& a : sys.atoms) {
    generativeqc_atom ca{};
    ca.atomic_number = a.atomic_number;
    ca.x = a.position[0];
    ca.y = a.position[1];
    ca.z = a.position[2];
    atoms.push_back(ca);
  }
  std::vector<generativeqc_shell> shells;
  std::vector<generativeqc_primitive> prims;
  for (const auto& sh : sys.shells) {
    generativeqc_shell csh{};
    csh.atom_index = sh.atom_index;
    csh.angular_momentum = sh.angular_momentum;
    csh.primitive_offset = static_cast<uint32_t>(prims.size());
    csh.primitive_count = static_cast<uint32_t>(sh.primitives.size());
    shells.push_back(csh);
    for (const auto& p : sh.primitives) {
      prims.push_back(generativeqc_primitive{p.exponent, p.coefficient});
    }
  }
  generativeqc_system_descriptor desc{};
  desc.struct_size = sizeof(desc);
  desc.abi_version = GENERATIVEQC_ABI_VERSION;
  desc.atoms = atoms.data();
  desc.atom_count = static_cast<uint32_t>(atoms.size());
  desc.shells = shells.data();
  desc.shell_count = static_cast<uint32_t>(shells.size());
  desc.primitives = prims.data();
  desc.primitive_count = static_cast<uint32_t>(prims.size());
  desc.charge = sys.charge;
  desc.multiplicity = sys.multiplicity;
  desc.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;

  generativeqc_system* handle = nullptr;
  require(generativeqc_system_create(ctx, &desc, &handle) == GENERATIVEQC_STATUS_SUCCESS &&
              handle != nullptr,
          "generativeqc_system_create failed");
  return handle;
}

generativeqc_context* create_c_context(generativeqc_backend backend) {
  generativeqc_context_descriptor desc{};
  desc.struct_size = sizeof(desc);
  desc.abi_version = GENERATIVEQC_ABI_VERSION;
  desc.backend = backend;
  desc.device_id = 0;
  generativeqc_context* ctx = nullptr;
  require(generativeqc_context_create(&desc, &ctx) == GENERATIVEQC_STATUS_SUCCESS && ctx != nullptr,
          "generativeqc_context_create failed");
  return ctx;
}

// 1. Test genuine CUDA RHF and frozen-core UHF MP2-F12 energies, forces, and per-stage backends.
void test_cuda_mp2_f12_rhf_and_uhf() {
#if GENERATIVEQC_HAS_CUDA
  if (!has_usable_cuda_device()) {
    std::cout << "[SKIP] CUDA MP2-F12 tests (no usable CUDA device)\n";
    return;
  }
  for (bool is_uhf : {false, true}) {
    const auto b = make_water_bundle(is_uhf ? 1 : 0, is_uhf ? 2 : 1);
    MolecularDfMp2F12Options opts{};
    opts.slater_beta = 1.0;
    opts.n_frozen_core = 1;
    opts.df_jk_aux_system = &b.jk_d;
    opts.unrestricted = is_uhf;

    // 1a. Energy-only parity & pure CUDA backend reporting.
    opts.compute_forces = false;
    const auto cpu_e = compute_molecular_df_mp2_f12_cpu(b.obs_d, b.cabs_d, b.aux_d, opts);
    const auto gpu_e =
        compute_molecular_df_mp2_f12_cuda_device(b.obs_d, b.cabs_d, b.aux_d, 0, opts);
    const std::string tag = is_uhf ? "UHF H2O+ (fc=1)" : "RHF H2O (fc=1)";
    require_near(gpu_e.hf_energy, cpu_e.hf_energy, 1.0e-11, tag + " E_HF");
    require_near(gpu_e.cabs_singles_energy, cpu_e.cabs_singles_energy, 1.0e-11, tag + " E_CABS");
    require_near(gpu_e.mp2_ordinary_energy, cpu_e.mp2_ordinary_energy, 1.0e-11, tag + " E_MP2");
    require_near(gpu_e.f12_correction_energy, cpu_e.f12_correction_energy, 1.0e-11, tag + " E_F12");
    require_near(gpu_e.total_energy, cpu_e.total_energy, 1.0e-11, tag + " E_tot");
    require(gpu_e.n_frozen_core == 1, tag + " n_frozen_core");
    require(gpu_e.execution_backends.overall_backend == core::kCudaBackend,
            tag + " energy overall_backend == CUDA");
    require(gpu_e.execution_backends.energy_backend == core::kCudaBackend,
            tag + " energy energy_backend == CUDA");
    require(cpu_e.execution_backends.overall_backend == core::kCpuReferenceBackend,
            tag + " CPU energy overall_backend == CPU");

    // 1b. Analytic forces parity & honest HYBRID_CUDA stage reporting (never lying CUDA!).
    opts.compute_forces = true;
    const auto cpu_f = compute_molecular_df_mp2_f12_cpu(b.obs_d, b.cabs_d, b.aux_d, opts);
    const auto gpu_f =
        compute_molecular_df_mp2_f12_cuda_device(b.obs_d, b.cabs_d, b.aux_d, 0, opts);
    require_near(gpu_f.total_energy, cpu_f.total_energy, 1.0e-11, tag + " forces E_tot");
    require_vec_near(gpu_f.hf_forces, cpu_f.hf_forces, 1.0e-10, tag + " F_HF");
    require_vec_near(gpu_f.cabs_singles_forces, cpu_f.cabs_singles_forces, 1.0e-10,
                     tag + " F_CABS");
    require_vec_near(gpu_f.mp2_ordinary_forces, cpu_f.mp2_ordinary_forces, 1.0e-10, tag + " F_MP2");
    require_vec_near(gpu_f.f12_correction_forces, cpu_f.f12_correction_forces, 1.0e-10,
                     tag + " F_F12");
    require_vec_near(gpu_f.total_forces, cpu_f.total_forces, 1.0e-10, tag + " F_tot");
    require(gpu_f.execution_backends.energy_backend == core::kCudaBackend,
            tag + " forces energy_backend == CUDA");
    require(gpu_f.execution_backends.response_backend == core::kHybridCudaBackend,
            tag + " forces response_backend == HYBRID_CUDA");
    require(gpu_f.execution_backends.force_backend == core::kHybridCudaBackend,
            tag + " forces force_backend == HYBRID_CUDA");
    require(gpu_f.execution_backends.overall_backend == core::kHybridCudaBackend,
            tag + " forces overall_backend == HYBRID_CUDA");
    std::cout << "[PASS] CUDA MP2-F12 " << tag << " E=" << gpu_f.total_energy
              << " Ha, parity < 1e-10 Eh/bohr, backends=(E=CUDA,R=HYBRID,F=HYBRID)\n";
  }
#endif
}

// 2. Test CUDA UHF + RHF ΔCV and ΔSR (separate JKFit/RIFIT, DluMolecularR) energies & forces.
void test_cuda_delta_cv_and_sr_uhf_and_rhf() {
#if GENERATIVEQC_HAS_CUDA
  if (!has_usable_cuda_device()) {
    std::cout << "[SKIP] CUDA ΔCV/ΔSR tests (no usable CUDA device)\n";
    return;
  }
  for (bool is_uhf : {false, true}) {
    const auto b = make_water_bundle(is_uhf ? 1 : 0, is_uhf ? 2 : 1);
    const std::string tag = is_uhf ? "UHF H2O+" : "RHF H2O";

    F12CorrectionOptions cv_opts{};
    cv_opts.n_frozen_valence = 1;
    cv_opts.n_frozen_cv = 0;
    cv_opts.df_jk_aux_system = &b.jk_d;
    cv_opts.unrestricted = is_uhf;
    cv_opts.compute_forces = true;
    const auto cv_cpu = compute_delta_cv_df_mp2_cpu(b.obs_d, b.aux_d, cv_opts);
    const auto cv_gpu = compute_delta_cv_df_mp2_cuda_device(b.obs_d, b.aux_d, 0, cv_opts);
    require_near(cv_gpu.delta_cv_energy, cv_cpu.delta_cv_energy, 1.0e-11, tag + " ΔCV E");
    require_vec_near(cv_gpu.delta_cv_forces, cv_cpu.delta_cv_forces, 1.0e-10, tag + " ΔCV F");
    require(cv_gpu.execution_backends.energy_backend == core::kCudaBackend,
            tag + " ΔCV energy_backend == CUDA");
    require(cv_gpu.execution_backends.force_backend == core::kHybridCudaBackend,
            tag + " ΔCV force_backend == HYBRID_CUDA");
    require(cv_gpu.execution_backends.overall_backend == core::kHybridCudaBackend,
            tag + " ΔCV overall_backend == HYBRID_CUDA");
    if (!is_uhf) {
      require(cv_gpu.execution_backends.response_backend == core::kCudaBackend,
              "RHF ΔCV MINRES CPHF response_backend == CUDA");
    } else {
      require(cv_gpu.execution_backends.response_backend == core::kHybridCudaBackend,
              "UHF ΔCV CPHF response_backend == HYBRID_CUDA");
    }

    F12CorrectionOptions sr_opts{};
    sr_opts.n_frozen_valence = 1;
    sr_opts.df_jk_aux_system = &b.jk_d;
    sr_opts.unrestricted = is_uhf;
    sr_opts.x2c.variant = integrals::X2c1eVariant::DluMolecularR;
    sr_opts.compute_forces = true;
    const auto sr_cpu = compute_delta_sr_df_mp2_cpu(b.obs_d, b.aux_d, sr_opts);
    const auto sr_gpu = compute_delta_sr_df_mp2_cuda_device(b.obs_d, b.aux_d, 0, sr_opts);
    require_near(sr_gpu.delta_sr_total_energy, sr_cpu.delta_sr_total_energy, 1.0e-11,
                 tag + " ΔSR E");
    require_vec_near(sr_gpu.delta_sr_total_forces, sr_cpu.delta_sr_total_forces, 1.0e-10,
                     tag + " ΔSR F");
    require(sr_gpu.execution_backends.energy_backend == core::kCudaBackend,
            tag + " ΔSR energy_backend == CUDA");
    require(sr_gpu.execution_backends.overall_backend == core::kHybridCudaBackend,
            tag + " ΔSR overall_backend == HYBRID_CUDA");

    // Energy-only ΔCV and ΔSR report pure CUDA.
    cv_opts.compute_forces = false;
    sr_opts.compute_forces = false;
    const auto cv_gpu_e = compute_delta_cv_df_mp2_cuda_device(b.obs_d, b.aux_d, 0, cv_opts);
    const auto sr_gpu_e = compute_delta_sr_df_mp2_cuda_device(b.obs_d, b.aux_d, 0, sr_opts);
    require(cv_gpu_e.execution_backends.overall_backend == core::kCudaBackend,
            tag + " ΔCV E-only == CUDA");
    require(sr_gpu_e.execution_backends.overall_backend == core::kCudaBackend,
            tag + " ΔSR E-only == CUDA");
    std::cout << "[PASS] CUDA ΔCV & ΔSR (" << tag << ") dCV=" << cv_gpu.delta_cv_energy
              << " dSR=" << sr_gpu.delta_sr_total_energy << " Ha, forces parity < 1e-10\n";
  }
#endif
}

// 3. Test CUDA focal driver (execute_f12_focal_cuda_device) vs CPU & mixed stage telemetry.
void test_cuda_focal_driver() {
#if GENERATIVEQC_HAS_CUDA
  if (!has_usable_cuda_device()) {
    std::cout << "[SKIP] CUDA focal driver test (no usable CUDA device)\n";
    return;
  }
  const auto b = make_water_bundle(1, 2);  // UHF doublet H2O+
  F12FocalRequest req{};
  req.primary_slot = F12BasisSlot{b.obs_d, b.cabs_d, b.aux_d, b.jk_d, 2, 1.0};
  req.high_cardinal_slot = F12BasisSlot{b.obs_t, b.cabs_t, b.aux_t, b.jk_t, 3, 1.0};
  req.hf_cbs_law = F12HfExtrapolationLaw::InversePower;
  req.hf_cbs_exponent = 5.0;
  req.corr_cbs_exponent = 3.1458;
  req.n_frozen_core = 1;
  req.unrestricted = true;
  req.delta_cv_slot = F12AdditiveSlot{b.obs_d, b.aux_d, {}, b.jk_d};
  req.delta_cv_slot->options.n_frozen_valence = 1;
  req.delta_cv_slot->options.n_frozen_cv = 0;
  req.delta_sr_slot = F12AdditiveSlot{b.obs_d, b.aux_d, {}, b.jk_d};
  req.delta_sr_slot->options.n_frozen_valence = 1;
  req.delta_sr_slot->options.x2c.variant = integrals::X2c1eVariant::DluMolecularR;

  // 3a. Pure GPU-eligible focal (MP2-F12 T/Q + ΔCV + ΔSR, energy-only) -> pure CUDA overall.
  req.compute_forces = false;
  const auto cpu_low = execute_f12_focal_cpu(req);
  const auto gpu_low = execute_f12_focal_cuda_device(req, 0);
  require_near(gpu_low.total_energy, cpu_low.total_energy, 1.0e-10, "CUDA UHF focal low-order E");
  require(gpu_low.execution_backends.overall_backend == core::kCudaBackend,
          "GPU-only low-order focal E-only overall_backend == CUDA");
  require(gpu_low.components.size() == 6, "low-order focal + ΔCV + ΔSR has 6 components");
  for (const auto& c : gpu_low.components) {
    require(c.execution_backends.overall_backend == core::kCudaBackend,
            "component " + c.name + " should report CUDA on energy-only GPU focal");
  }

  // 3b. Full layered focal with CC + independent ordinary (T) + forces -> every component executes
  // on CUDA (`energy_backend == CUDA`, `overall_backend == CUDA` for E-only, `HYBRID_CUDA` for E+F;
  // zero `CPU_REFERENCE` fallback for ΔCCSD-F12b or triples, #3602 §4)!
  req.ccsd_slot = F12BasisSlot{b.obs_d, b.cabs_d, b.aux_d, b.jk_d, 2, 1.0};
  req.triples_slot = F12BasisSlot{b.obs_d, b.cabs_d, b.aux_d, b.jk_d, 2, 1.0};
  req.triples_enable_f12 = false;
  req.triples_model = F12TriplesModel::ConventionalT;

  // 3b-i. Energy-only full layered focal on CUDA: low-order MP2-F12 & conventional (T) report
  // 3b-i. Full layered focal E-only on CUDA: all components including UHF ΔCCSD-F12b & (T) now
  // execute natively on CUDA AOT (`energy_backend == CUDA`, `overall_backend == CUDA`).
  req.compute_forces = false;
  const auto cpu_full_e = execute_f12_focal_cpu(req);
  const auto gpu_full_e = execute_f12_focal_cuda_device(req, 0);
  require_near(gpu_full_e.total_energy, cpu_full_e.total_energy, 1.0e-10,
               "CUDA UHF full focal E-only");
  require(gpu_full_e.execution_backends.overall_backend == core::kCudaBackend,
          "CUDA UHF full layered focal E-only overall_backend must be CUDA");
  require(gpu_full_e.execution_backends.energy_backend == core::kCudaBackend,
          "CUDA UHF full layered focal E-only energy_backend must be CUDA");
  for (const auto& c : gpu_full_e.components) {
    require(c.execution_backends.overall_backend == core::kCudaBackend &&
                c.execution_backends.energy_backend == core::kCudaBackend,
            "E-only component " + c.name + " must execute on CUDA");
  }

  // 3b-ii. Full layered focal E+F on CUDA: all energy stages execute on CUDA while force
  // pullback honestly reports HYBRID_CUDA.
  req.compute_forces = true;
  const auto cpu_full = execute_f12_focal_cpu(req);
  const auto gpu_full = execute_f12_focal_cuda_device(req, 0);
  require_near(gpu_full.total_energy, cpu_full.total_energy, 1.0e-10, "CUDA UHF full focal E");
  require_vec_near(gpu_full.total_forces, cpu_full.total_forces, 1.0e-9, "CUDA UHF full focal F");
  require(gpu_full.execution_backends.overall_backend == core::kHybridCudaBackend,
          "CUDA layered focal E+F overall_backend == HYBRID_CUDA");
  require(gpu_full.execution_backends.energy_backend == core::kCudaBackend,
          "CUDA UHF layered focal E+F energy_backend == CUDA");
  for (const auto& c : gpu_full.components) {
    require(c.execution_backends.overall_backend != core::kCpuReferenceBackend,
            "component " + c.name + " must not fall back to CPU_REFERENCE on CUDA");
    require(c.execution_backends.energy_backend == core::kCudaBackend,
            "component " + c.name + " must report energy_backend == CUDA");
    require(c.execution_backends.force_backend == core::kHybridCudaBackend,
            "component " + c.name + " must report force_backend == HYBRID");
  }
  std::cout << "[PASS] CUDA layered UHF focal (E-only & E+F) E=" << gpu_full.total_energy
            << " Ha, parity < 1e-9 Eh/bohr, all components (incl. ΔCCSD-F12b & (T)) on CUDA\n";

  // 3c. Direct closed-shell RHF + open-shell UHF CUDA CCSD-F12b + (T)/(T+) E+F parity vs CPU.
  {
    const auto b_rhf = make_water_bundle(0, 1);
    for (auto model : {F12TriplesModel::ConventionalT, F12TriplesModel::TPlus}) {
      MolecularDfCcsdF12Options cc_opts{};
      cc_opts.enable_f12 = true;
      cc_opts.triples_model = model;
      cc_opts.mp2_f12.compute_forces = true;
      cc_opts.mp2_f12.n_frozen_core = 1;
      cc_opts.mp2_f12.slater_beta = 1.0;
      cc_opts.mp2_f12.df_jk_aux_system = &b_rhf.jk_d;
      const auto r_cpu =
          compute_molecular_df_ccsd_f12b_cpu(b_rhf.obs_d, b_rhf.cabs_d, b_rhf.aux_d, cc_opts);
      const auto r_gpu = compute_molecular_df_ccsd_f12b_cuda_device(b_rhf.obs_d, b_rhf.cabs_d,
                                                                    b_rhf.aux_d, cc_opts, 0);
      require_near(r_gpu.total_energy, r_cpu.total_energy, 1.0e-10, "CUDA RHF CCSD-F12b+(T/T+) E");
      require_vec_near(r_gpu.delta_ccsd_f12b_forces, r_cpu.delta_ccsd_f12b_forces, 1.0e-9,
                       "CUDA RHF delta_ccsd_f12b F");
      require_vec_near(r_gpu.triples_forces, r_cpu.triples_forces, 1.0e-9, "CUDA RHF triples F");
      require(r_gpu.execution_backends.energy_backend == core::kCudaBackend,
              "CUDA RHF CCSD-F12b+(T/T+) energy_backend == CUDA");

      cc_opts.mp2_f12.unrestricted = true;
      cc_opts.mp2_f12.df_jk_aux_system = &b.jk_d;
      const auto u_cpu = compute_molecular_df_ccsd_f12b_cpu(b.obs_d, b.cabs_d, b.aux_d, cc_opts);
      const auto u_gpu =
          compute_molecular_df_ccsd_f12b_cuda_device(b.obs_d, b.cabs_d, b.aux_d, cc_opts, 0);
      require_near(u_gpu.total_energy, u_cpu.total_energy, 1.0e-10, "CUDA UHF UCCSD-F12b+(T/T+) E");
      require_vec_near(u_gpu.delta_ccsd_f12b_forces, u_cpu.delta_ccsd_f12b_forces, 1.0e-9,
                       "CUDA UHF delta_ccsd_f12b F");
      require_vec_near(u_gpu.triples_forces, u_cpu.triples_forces, 1.0e-9, "CUDA UHF triples F");
      require(u_gpu.execution_backends.energy_backend == core::kCudaBackend &&
                  u_gpu.execution_backends.overall_backend == core::kHybridCudaBackend,
              "CUDA UHF UCCSD-F12b+(T/T+) E+F must report energy=CUDA and overall=HYBRID_CUDA");

      // Also verify energy-only UHF: both F12-enabled and conventional now execute purely on CUDA.
      auto u_e_opts = cc_opts;
      u_e_opts.mp2_f12.compute_forces = false;
      const auto u_gpu_e_f12 =
          compute_molecular_df_ccsd_f12b_cuda_device(b.obs_d, b.cabs_d, b.aux_d, u_e_opts, 0);
      require(u_gpu_e_f12.execution_backends.overall_backend == core::kCudaBackend &&
                  u_gpu_e_f12.execution_backends.energy_backend == core::kCudaBackend,
              "CUDA UHF UCCSD-F12b E-only with GPU F12 pairs must report pure CUDA");
      u_e_opts.enable_f12 = false;
      const auto u_gpu_e_conv =
          compute_molecular_df_ccsd_f12b_cuda_device(b.obs_d, b.cabs_d, b.aux_d, u_e_opts, 0);
      require(u_gpu_e_conv.execution_backends.overall_backend == core::kCudaBackend &&
                  u_gpu_e_conv.execution_backends.energy_backend == core::kCudaBackend,
              "CUDA conventional UHF CCSD+(T) E-only without host F12 pairs must report pure CUDA");
    }
    std::cout << "[PASS] Direct CUDA RHF & UHF CCSD-F12b + (T)/(T+) E+F parity vs CPU (<1e-9)\n";
  }
#endif
}

// 4. Test versioned installed C ABI (v1 backend fix, v2 RHF/UHF, focal v1 E-only & E+F).
void test_versioned_c_abi(generativeqc_backend backend) {
  const bool is_cuda = (backend == GENERATIVEQC_BACKEND_CUDA);
  const std::string bname = is_cuda ? "CUDA" : "CPU";
  generativeqc_context* ctx = create_c_context(backend);

  // 4a. Verify v1 forces on CUDA no longer misreports GENERATIVEQC_BACKEND_CUDA.
  {
    const auto b_rhf = make_water_bundle(0, 1);
    auto* c_obs = create_c_system(ctx, b_rhf.obs_d);
    auto* c_cabs = create_c_system(ctx, b_rhf.cabs_d);
    auto* c_aux = create_c_system(ctx, b_rhf.aux_d);
    generativeqc_df_mp2_f12_descriptor_v1 d1{};
    d1.struct_size = sizeof(d1);
    d1.abi_version = GENERATIVEQC_ABI_VERSION;
    d1.orbital_system = c_obs;
    d1.cabs_system = c_cabs;
    d1.auxiliary_system = c_aux;
    d1.slater_beta = 1.0;

    generativeqc_df_mp2_f12_result_v1 r1{};
    r1.struct_size = sizeof(r1);
    r1.abi_version = GENERATIVEQC_ABI_VERSION;
    std::array<double, 9> tot_f{};
    require(generativeqc_df_mp2_f12_forces_v1(ctx, &d1, 9, &r1, tot_f.data(), nullptr, nullptr,
                                              nullptr, nullptr) == GENERATIVEQC_STATUS_SUCCESS,
            bname + " v1 forces failed");
    require(r1.executed_backend ==
                (is_cuda ? GENERATIVEQC_BACKEND_HYBRID_CUDA : GENERATIVEQC_BACKEND_CPU_REFERENCE),
            bname + " v1 forces executed_backend mismatch");
    generativeqc_system_destroy(c_obs);
    generativeqc_system_destroy(c_cabs);
    generativeqc_system_destroy(c_aux);
  }

  // 4b. Test v2 energy + forces on UHF doublet H2O+ with frozen core + separate JKFit.
  {
    const auto b_uhf = make_water_bundle(1, 2);
    auto* c_obs = create_c_system(ctx, b_uhf.obs_d);
    auto* c_cabs = create_c_system(ctx, b_uhf.cabs_d);
    auto* c_aux = create_c_system(ctx, b_uhf.aux_d);
    auto* c_jk = create_c_system(ctx, b_uhf.jk_d);

    generativeqc_df_mp2_f12_descriptor_v2 d2{};
    d2.struct_size = sizeof(d2);
    d2.abi_version = GENERATIVEQC_ABI_VERSION;
    d2.orbital_system = c_obs;
    d2.cabs_system = c_cabs;
    d2.auxiliary_system = c_aux;
    d2.jk_auxiliary_system = c_jk;
    d2.slater_beta = 1.0;
    d2.frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_VALENCE_SPD;
    d2.flags = GENERATIVEQC_F12_FLAG_UNRESTRICTED;

    generativeqc_df_mp2_f12_result_v2 r2e{};
    r2e.struct_size = sizeof(r2e);
    r2e.abi_version = GENERATIVEQC_ABI_VERSION;
    require(generativeqc_df_mp2_f12_energy_v2(ctx, &d2, &r2e) == GENERATIVEQC_STATUS_SUCCESS,
            bname + " v2 UHF energy failed");
    require(r2e.is_unrestricted == 1u && r2e.n_occ_alpha == 5 && r2e.n_occ_beta == 4,
            bname + " v2 UHF occupation counts");
    require(r2e.n_frozen_core == 1, bname + " v2 UHF frozen core policy == 1");
    require(r2e.n_aux != r2e.n_aux_jk, bname + " v2 separate JKFit != RIFIT");
    require(r2e.s_squared > 0.74 && r2e.s_squared < 0.85, bname + " v2 UHF <S^2>");
    require(r2e.backends.overall_backend ==
                (is_cuda ? GENERATIVEQC_BACKEND_CUDA : GENERATIVEQC_BACKEND_CPU_REFERENCE),
            bname + " v2 E-only overall_backend");

    generativeqc_df_mp2_f12_result_v2 r2f{};
    r2f.struct_size = sizeof(r2f);
    r2f.abi_version = GENERATIVEQC_ABI_VERSION;
    std::array<double, 9> tot_f{}, hf_f{}, cabs_f{}, mp2_f{}, f12_f{};
    require(generativeqc_df_mp2_f12_forces_v2(ctx, &d2, 9, &r2f, tot_f.data(), hf_f.data(),
                                              cabs_f.data(), mp2_f.data(),
                                              f12_f.data()) == GENERATIVEQC_STATUS_SUCCESS,
            bname + " v2 UHF forces failed");
    require_near(r2f.total_energy, r2e.total_energy, 1.0e-12, bname + " v2 E vs F energy");
    for (std::size_t k = 0; k < 9; ++k) {
      require_near(tot_f[k], hf_f[k] + cabs_f[k] + mp2_f[k] + f12_f[k], 1.0e-13,
                   bname + " v2 force sum");
    }
    require(r2f.backends.overall_backend ==
                (is_cuda ? GENERATIVEQC_BACKEND_HYBRID_CUDA : GENERATIVEQC_BACKEND_CPU_REFERENCE),
            bname + " v2 forces overall_backend");

    // ABI mismatch & unknown flag guard on v2.
    auto bad_d2 = d2;
    bad_d2.struct_size = 4;
    require(
        generativeqc_df_mp2_f12_energy_v2(ctx, &bad_d2, &r2e) == GENERATIVEQC_STATUS_ABI_MISMATCH,
        "v2 ABI mismatch check");
    bad_d2 = d2;
    bad_d2.flags = 1u << 30;
    require(generativeqc_df_mp2_f12_energy_v2(ctx, &bad_d2, &r2e) ==
                GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "v2 unknown flag check");

    generativeqc_system_destroy(c_obs);
    generativeqc_system_destroy(c_cabs);
    generativeqc_system_destroy(c_aux);
    generativeqc_system_destroy(c_jk);
  }

  // 4c. Test canonical layered focal C ABI (`generativeqc_f12_focal_execute_v1`) on UHF H2O+
  // with two-point HF/MP2-F12, ΔCCSD-F12b, independent ordinary (T), ΔCV, and ΔSR!
  {
    const auto b_uhf = make_water_bundle(1, 2);
    auto* obs_d = create_c_system(ctx, b_uhf.obs_d);
    auto* cabs_d = create_c_system(ctx, b_uhf.cabs_d);
    auto* aux_d = create_c_system(ctx, b_uhf.aux_d);
    auto* jk_d = create_c_system(ctx, b_uhf.jk_d);
    auto* obs_t = create_c_system(ctx, b_uhf.obs_t);
    auto* cabs_t = create_c_system(ctx, b_uhf.cabs_t);
    auto* aux_t = create_c_system(ctx, b_uhf.aux_t);
    auto* jk_t = create_c_system(ctx, b_uhf.jk_t);

    generativeqc_f12_basis_slot_v1 slot_d{};
    slot_d.struct_size = sizeof(slot_d);
    slot_d.abi_version = GENERATIVEQC_ABI_VERSION;
    slot_d.orbital_system = obs_d;
    slot_d.cabs_system = cabs_d;
    slot_d.auxiliary_system = aux_d;
    slot_d.jk_auxiliary_system = jk_d;
    slot_d.cardinal = 2;
    slot_d.slater_beta = 1.0;

    generativeqc_f12_basis_slot_v1 slot_t{};
    slot_t.struct_size = sizeof(slot_t);
    slot_t.abi_version = GENERATIVEQC_ABI_VERSION;
    slot_t.orbital_system = obs_t;
    slot_t.cabs_system = cabs_t;
    slot_t.auxiliary_system = aux_t;
    slot_t.jk_auxiliary_system = jk_t;
    slot_t.cardinal = 3;
    slot_t.slater_beta = 1.0;

    generativeqc_f12_additive_slot_v1 cv_slot{};
    cv_slot.struct_size = sizeof(cv_slot);
    cv_slot.abi_version = GENERATIVEQC_ABI_VERSION;
    cv_slot.orbital_system = obs_d;
    cv_slot.auxiliary_system = aux_d;
    cv_slot.jk_auxiliary_system = jk_d;
    cv_slot.frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_VALENCE_SPD;
    cv_slot.cv_frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_ALL_ACTIVE;

    generativeqc_f12_additive_slot_v1 sr_slot{};
    sr_slot.struct_size = sizeof(sr_slot);
    sr_slot.abi_version = GENERATIVEQC_ABI_VERSION;
    sr_slot.orbital_system = obs_d;
    sr_slot.auxiliary_system = aux_d;
    sr_slot.jk_auxiliary_system = jk_d;
    sr_slot.frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_VALENCE_SPD;
    sr_slot.x2c_variant = GENERATIVEQC_F12_X2C_DLU_MOLECULAR_R;

    generativeqc_f12_focal_request_v1 freq{};
    freq.struct_size = sizeof(freq);
    freq.abi_version = GENERATIVEQC_ABI_VERSION;
    freq.primary_slot = &slot_d;
    freq.high_cardinal_slot = &slot_t;
    freq.ccsd_slot = &slot_d;
    freq.triples_slot = &slot_d;
    freq.delta_cv_slot = &cv_slot;
    freq.delta_sr_slot = &sr_slot;
    freq.hf_cbs_law = GENERATIVEQC_F12_HF_EXTRAP_INVERSE_POWER;
    freq.hf_cbs_exponent = 5.0;
    freq.corr_cbs_exponent = 3.1458;
    freq.triples_model = GENERATIVEQC_F12_TRIPLES_CONVENTIONAL_T;
    freq.frozen_core_policy = GENERATIVEQC_F12_FROZEN_CORE_VALENCE_SPD;
    freq.flags = GENERATIVEQC_F12_FOCAL_UNRESTRICTED;

    // Guard tests: insufficient component capacity, energy-only with non-NULL force buffer.
    generativeqc_f12_focal_result_v1 fres{};
    fres.struct_size = sizeof(fres);
    fres.abi_version = GENERATIVEQC_ABI_VERSION;
    std::array<generativeqc_f12_focal_component_v1, 12> comps{};
    std::array<double, 9> tot_f{};
    std::array<double, 12 * 9> comp_f{};
    require(generativeqc_f12_focal_execute_v1(ctx, &freq, &fres, 2, comps.data(), 0, nullptr,
                                              nullptr) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "focal C ABI must reject insufficient component_capacity");
    require(generativeqc_f12_focal_execute_v1(ctx, &freq, &fres, 12, comps.data(), 9, tot_f.data(),
                                              nullptr) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "focal C ABI must reject force buffer on energy-only request");

    // Energy-only layered focal execution.
    require(generativeqc_f12_focal_execute_v1(ctx, &freq, &fres, comps.size(), comps.data(), 0,
                                              nullptr, nullptr) == GENERATIVEQC_STATUS_SUCCESS,
            bname + " focal C ABI E-only failed");
    require(fres.component_count == 8, bname + " focal component_count == 8");
    require(fres.is_unrestricted == 1u && fres.has_ccsd_diagnostics == 1u,
            bname + " focal UHF + CCSD diagnostics");
    require(fres.d1_diagnostic > 0.0 && fres.s_squared > 0.74, bname + " focal D1 & <S^2>");
    double reassembled_e = 0.0;
    for (std::size_t k = 0; k < fres.component_count; ++k) {
      reassembled_e += comps[k].weight * comps[k].energy;
      require(comps[k].n_obs_ao > 0 && comps[k].n_aux > 0 && comps[k].n_aux_jk > 0,
              bname + " focal component basis identity populated");
    }
    require_near(reassembled_e, fres.total_energy, 1.0e-12, bname + " focal linear E reassembly");

    // Energy-plus-force layered focal execution + overlapping buffer guard.
    freq.flags |= GENERATIVEQC_F12_FOCAL_COMPUTE_FORCES;
    require(generativeqc_f12_focal_execute_v1(ctx, &freq, &fres, comps.size(), comps.data(), 9,
                                              comp_f.data(), comp_f.data()) ==
                GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "focal C ABI must reject overlapping total_forces and component_forces");
    require(generativeqc_f12_focal_execute_v1(ctx, &freq, &fres, comps.size(), comps.data(), 9,
                                              tot_f.data(),
                                              comp_f.data()) == GENERATIVEQC_STATUS_SUCCESS,
            bname + " focal C ABI E+F failed");
    require(fres.backends.overall_backend ==
                (is_cuda ? GENERATIVEQC_BACKEND_HYBRID_CUDA : GENERATIVEQC_BACKEND_CPU_REFERENCE),
            bname + " focal E+F overall_backend");
    for (std::size_t coord = 0; coord < 9; ++coord) {
      double acc_f = 0.0;
      for (std::size_t k = 0; k < fres.component_count; ++k) {
        acc_f += comps[k].weight * comp_f[k * 9 + coord];
      }
      require_near(acc_f, tot_f[coord], 1.0e-12, bname + " focal linear F reassembly");
    }
    // Check translational invariance sum_A F_A = 0.
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const double sum_f = tot_f[axis] + tot_f[3 + axis] + tot_f[6 + axis];
      require(std::abs(sum_f) < 1.0e-10, bname + " focal translational invariance");
    }
    // Verify fused single-pullback C ABI path (component_forces == nullptr) matches exact
    // total_forces.
    std::array<double, 9> tot_f_fused{};
    generativeqc_f12_focal_result_v1 fres_fused{};
    fres_fused.struct_size = sizeof(fres_fused);
    fres_fused.abi_version = GENERATIVEQC_ABI_VERSION;
    require(generativeqc_f12_focal_execute_v1(ctx, &freq, &fres_fused, comps.size(), comps.data(),
                                              9, tot_f_fused.data(),
                                              nullptr) == GENERATIVEQC_STATUS_SUCCESS,
            bname + " focal C ABI fused E+F failed");
    require_near(fres_fused.total_energy, fres.total_energy, 1.0e-12,
                 bname + " focal C ABI fused E parity");
    for (std::size_t coord = 0; coord < 9; ++coord) {
      require_near(tot_f_fused[coord], tot_f[coord], 1.0e-9, bname + " focal C ABI fused F parity");
    }

    std::cout << "[PASS] Versioned C ABI (" << bname
              << ") v1/v2/focal_execute_v1 UHF H2O+ E=" << fres.total_energy
              << " Ha, components=" << fres.component_count << ", D1=" << fres.d1_diagnostic
              << ", <S^2>=" << fres.s_squared << "\n";

    generativeqc_system_destroy(obs_d);
    generativeqc_system_destroy(cabs_d);
    generativeqc_system_destroy(aux_d);
    generativeqc_system_destroy(jk_d);
    generativeqc_system_destroy(obs_t);
    generativeqc_system_destroy(cabs_t);
    generativeqc_system_destroy(aux_t);
    generativeqc_system_destroy(jk_t);
  }

  generativeqc_context_destroy(ctx);
}

#if GENERATIVEQC_HAS_CUDA
void test_cuda_df_i_shell_parity() {
  // Asymmetric diatomic fixture with spherical s, p, and l=6 (i) shells on both
  // orbital and auxiliary systems to exercise compiler-owned l<=6 CUDA Coulomb
  // and F12 geminal value and weighted nuclear-derivative paths end-to-end.
  core::System obs{};
  obs.atoms = {{6, {0.0, 0.0, 0.0}}, {8, {1.15, -0.42, 0.37}}};
  obs.charge = 0;
  obs.multiplicity = 1;
  obs.basis_representation = core::kSphericalBasis;
  obs.shells = {
      {0, 0, {{1.35, 0.65}, {0.42, 0.35}}},
      {0, 6, {{0.92, 1.0}}},
      {1, 1, {{0.88, 1.0}}},
  };

  core::System aux{};
  aux.atoms = obs.atoms;
  aux.charge = 0;
  aux.multiplicity = 1;
  aux.basis_representation = core::kSphericalBasis;
  aux.shells = {
      {0, 1, {{1.10, 1.0}}},
      {1, 0, {{1.60, 0.70}, {0.55, 0.30}}},
      {1, 6, {{0.78, 1.0}}},
  };

  std::string detail;
  require(molecule::validate_and_normalize(obs, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
          "l=6 orbital normalization failed: " + detail);
  require(molecule::validate_and_normalize(aux, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
          "l=6 auxiliary normalization failed: " + detail);
  require(integrals::supports_df_i_cuda(obs, aux),
          "supports_df_i_cuda rejected valid l<=6 systems");

  // 1. Coulomb DF metric + three-center values parity vs CPU reference.
  const auto coul_cpu = integrals::build_density_fitting_integrals(obs, aux, false, 0.0);
  const auto coul_gpu = integrals::build_density_fitting_integrals_cuda(0, obs, aux, true, true);
  require_vec_near(coul_gpu.metric, coul_cpu.metric, 1.0e-11, "l=6 CUDA Coulomb DF metric");
  require_vec_near(coul_gpu.three_center, coul_cpu.three_center, 1.0e-11,
                   "l=6 CUDA Coulomb DF three_center");

  // Deterministic non-trivial metric and 3-center weights for derivative parity.
  std::vector<double> w_m(coul_cpu.metric.size(), 0.0);
  for (std::size_t i = 0; i < w_m.size(); ++i) {
    w_m[i] = 0.01 * std::sin(static_cast<double>(i + 1) * 0.37);
  }
  std::vector<double> w_3c(coul_cpu.three_center.size(), 0.0);
  for (std::size_t i = 0; i < w_3c.size(); ++i) {
    w_3c[i] = 0.01 * std::cos(static_cast<double>(i + 1) * 0.19);
  }

  // 2. Coulomb DF weighted nuclear derivative parity vs CPU reference.
  const auto dcoul_cpu =
      integrals::contract_weighted_density_fitting_derivative(obs, aux, w_m, w_3c);
  const auto dcoul_gpu =
      integrals::contract_weighted_density_fitting_derivative_cuda(0, obs, aux, w_m, w_3c);
  require_vec_near(dcoul_gpu, dcoul_cpu, 1.0e-10, "l=6 CUDA Coulomb DF weighted derivative");

  // 3. F12 geminal DF values (all four operators) and weighted nuclear derivatives.
  integrals::FittedSlater fit{};
  require(integrals::make_fitted_slater(
              1.0, integrals::SlaterFitNormalization::negative_exponential_over_beta, fit),
          "make_fitted_slater failed");
  for (const auto op :
       {integrals::GeminalProduct::factor, integrals::GeminalProduct::factor_over_distance,
        integrals::GeminalProduct::product, integrals::GeminalProduct::gradient_product}) {
    const auto f12_cpu =
        integrals::build_f12_density_fitting_integrals(obs, aux, op, fit, fit, false);
    const auto f12_gpu =
        integrals::build_f12_density_fitting_integrals_cuda(0, obs, aux, op, fit, true, true);
    require_vec_near(f12_gpu.metric, f12_cpu.metric, 1.0e-11, "l=6 CUDA F12 DF metric");
    require_vec_near(f12_gpu.three_center, f12_cpu.three_center, 1.0e-11,
                     "l=6 CUDA F12 DF three_center");
  }
  for (const auto op :
       {integrals::GeminalProduct::factor, integrals::GeminalProduct::factor_over_distance}) {
    const auto df12_cpu = integrals::contract_weighted_f12_density_fitting_derivative(
        obs, aux, op, fit, fit, w_m, w_3c);
    const auto df12_gpu = integrals::contract_weighted_f12_density_fitting_derivative_cuda(
        0, obs, aux, op, fit, w_m, w_3c);
    require_vec_near(df12_gpu, df12_cpu, 1.0e-10, "l=6 CUDA F12 DF weighted derivative");
  }
  std::cout << "[PASS] CUDA l<=6 (i-shell) DF Coulomb & F12 geminal values and weighted "
               "derivatives parity vs CPU (<1e-10)\n";
}
#endif

// 5. Direct CUDA vs CPU oracle parity for compiler-owned l<=6 (s..i) 2c/3c Coulomb & F12 integrals
//    and weighted nuclear derivatives in both spherical and Cartesian representations.
void test_cuda_df_i_shell_integrals_parity() {
#if GENERATIVEQC_HAS_CUDA
  if (!has_usable_cuda_device()) return;
  integrals::FittedSlater fit{};
  require(integrals::make_fitted_slater(
              1.1, integrals::SlaterFitNormalization::negative_exponential_over_beta, fit),
          "make_fitted_slater");

  const std::vector<core::Atom> atoms{
      {8, {0.0, 0.0, 0.0}},
      {9, {0.35, -0.45, 2.35}},
      {1, {-0.85, 1.10, -0.55}},
  };
  for (const auto repr : {core::kSphericalBasis, core::kCartesianBasis}) {
    const std::string rtag = (repr == core::kSphericalBasis) ? "sph" : "cart";
    core::System orb{};
    orb.atoms = atoms;
    orb.charge = 0;
    orb.multiplicity = 1;
    orb.basis_representation = repr;
    orb.shells = {
        {0, 0, {{18.5, 0.4}, {2.3, 0.7}}},
        {0, 2, {{1.45, 1.0}}},
        {1, 3, {{1.15, 1.0}}},
        {1, 5, {{1.65, 1.0}}},
        {2, 1, {{0.95, 1.0}}},
    };
    core::System aux{};
    aux.atoms = atoms;
    aux.charge = 0;
    aux.multiplicity = 1;
    aux.basis_representation = repr;
    aux.shells = {
        {0, 0, {{6.2, 0.5}, {1.3, 0.6}}},
        {0, 4, {{1.95, 1.0}}},
        {1, 5, {{2.10, 1.0}}},
        {1, 6, {{2.45, 1.0}}},
        {2, 2, {{1.35, 1.0}}},
    };
    std::string detail;
    require(molecule::validate_and_normalize(orb, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate orb " + detail);
    require(molecule::validate_and_normalize(aux, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate aux " + detail);
    require(integrals::supports_df_i_cuda(orb, aux), "supports_df_i_cuda(l<=6)");

    const std::size_t nbf = molecule::ao_count(orb);
    const std::size_t naux = molecule::ao_count(aux);
    std::vector<double> w_m(naux * naux, 0.0);
    std::vector<double> w_3c(nbf * nbf * naux, 0.0);
    for (std::size_t i = 0; i < w_m.size(); ++i) {
      w_m[i] = std::sin(0.17 * static_cast<double>(i + 1)) * 0.25;
    }
    for (std::size_t i = 0; i < w_3c.size(); ++i) {
      w_3c[i] = std::cos(0.11 * static_cast<double>(i + 1)) * 0.15;
    }

    // Coulomb forward + weighted nuclear derivative.
    const auto c_cpu = integrals::build_density_fitting_integrals(orb, aux, false, 0.0);
    const auto c_gpu = integrals::build_density_fitting_integrals_cuda(0, orb, aux, true, true);
    require_vec_near(c_gpu.metric, c_cpu.metric, 1.0e-11, "CUDA DF Coulomb l<=6 metric " + rtag);
    require_vec_near(c_gpu.three_center, c_cpu.three_center, 1.0e-11,
                     "CUDA DF Coulomb l<=6 3c " + rtag);
    const auto cg_cpu =
        integrals::contract_weighted_density_fitting_derivative(orb, aux, w_m, w_3c);
    const auto cg_gpu =
        integrals::contract_weighted_density_fitting_derivative_cuda(0, orb, aux, w_m, w_3c);
    require_vec_near(cg_gpu, cg_cpu, 1.0e-10, "CUDA DF Coulomb l<=6 weighted deriv " + rtag);

    // All 4 F12 GeminalProduct operators forward + weighted nuclear derivative.
    for (const auto op :
         {integrals::GeminalProduct::factor, integrals::GeminalProduct::factor_over_distance,
          integrals::GeminalProduct::product, integrals::GeminalProduct::gradient_product}) {
      const std::string tag = rtag + "_op" + std::to_string(static_cast<int>(op));
      const auto f_cpu =
          integrals::build_f12_density_fitting_integrals(orb, aux, op, fit, fit, false);
      const auto f_gpu =
          integrals::build_f12_density_fitting_integrals_cuda(0, orb, aux, op, fit, true, true);
      require_vec_near(f_gpu.metric, f_cpu.metric, 1.0e-11, "CUDA F12 l<=6 metric " + tag);
      require_vec_near(f_gpu.three_center, f_cpu.three_center, 1.0e-11, "CUDA F12 l<=6 3c " + tag);
      const auto fg_cpu = integrals::contract_weighted_f12_density_fitting_derivative(
          orb, aux, op, fit, fit, w_m, w_3c);
      const auto fg_gpu = integrals::contract_weighted_f12_density_fitting_derivative_cuda(
          0, orb, aux, op, fit, w_m, w_3c);
      require_vec_near(fg_gpu, fg_cpu, 1.0e-10, "CUDA F12 l<=6 weighted deriv " + tag);
    }

    // Multi-slab (>= 4 slabs, exercising s_idx >= 2 double-buffered async H2D/D2H ring)
    // parity for both Forward=true and Forward=false on Coulomb & F12 geminal 3c adapters
    // under a tight valid budget where every individual auxiliary shell fits <= budget.
    {
      struct ScopedSlabCapEnv {
        bool had_prev{false};
        std::string prev;
        explicit ScopedSlabCapEnv(const char* val) {
          if (const char* cur = std::getenv("GQC_DF_3C_MAX_SLAB_BYTES"); cur != nullptr) {
            had_prev = true;
            prev = cur;
          }
          setenv("GQC_DF_3C_MAX_SLAB_BYTES", val, 1);
        }
        ~ScopedSlabCapEnv() {
          if (had_prev) {
            setenv("GQC_DF_3C_MAX_SLAB_BYTES", prev.c_str(), 1);
          } else {
            unsetenv("GQC_DF_3C_MAX_SLAB_BYTES");
          }
        }
      } cap_guard(repr == core::kSphericalBasis ? "1050000" : "2900000");

      const auto c_gpu_ms =
          integrals::build_density_fitting_integrals_cuda(0, orb, aux, true, true);
      require_vec_near(c_gpu_ms.three_center, c_cpu.three_center, 1.0e-11,
                       "CUDA DF Coulomb multi-slab(5) 3c forward " + rtag);
      const auto cg_gpu_ms =
          integrals::contract_weighted_density_fitting_derivative_cuda(0, orb, aux, w_m, w_3c);
      require_vec_near(cg_gpu_ms, cg_cpu, 1.0e-10,
                       "CUDA DF Coulomb multi-slab(5) 3c weighted deriv " + rtag);

      const auto op_ms = integrals::GeminalProduct::factor;
      const auto f_cpu_ms =
          integrals::build_f12_density_fitting_integrals(orb, aux, op_ms, fit, fit, false);
      const auto f_gpu_ms =
          integrals::build_f12_density_fitting_integrals_cuda(0, orb, aux, op_ms, fit, true, true);
      require_vec_near(f_gpu_ms.three_center, f_cpu_ms.three_center, 1.0e-11,
                       "CUDA F12 multi-slab(5) 3c forward " + rtag);
      const auto fg_cpu_ms = integrals::contract_weighted_f12_density_fitting_derivative(
          orb, aux, op_ms, fit, fit, w_m, w_3c);
      const auto fg_gpu_ms = integrals::contract_weighted_f12_density_fitting_derivative_cuda(
          0, orb, aux, op_ms, fit, w_m, w_3c);
      require_vec_near(fg_gpu_ms, fg_cpu_ms, 1.0e-10,
                       "CUDA F12 multi-slab(5) 3c weighted deriv " + rtag);
    }

    // Verify 1e Helgaker S/T/V/pVp values & analytic nuclear derivatives up to l=6 against:
    //   (a) independent scalar Jet reference on the identical input (abs + rel scale-aware tol),
    //   (b) multi-step Richardson FD (h1=4e-4, h2=2e-4) to distinguish formula error vs step noise.
    {
      auto fmt_sci = [](double v) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.3e", v);
        return std::string(buf);
      };
      core::System orb1e = orb;
      orb1e.shells.push_back({0, 6, {{0.45, 1.0}}});  // cover l=6 i-shell in 1e S/T/V/pVp too
      std::string d1e;
      require(molecule::validate_and_normalize(orb1e, d1e, 6) == GENERATIVEQC_STATUS_SUCCESS,
              "validate orb1e " + d1e);
      const std::size_t n1 = molecule::ao_count(orb1e);
      const std::size_t n1_sq = n1 * n1;

      integrals::set_one_electron_force_jet_reference_for_test(false);
      const auto rel_helg = integrals::build_relativistic_one_electron_integrals(orb1e, true, true);
      const auto one_helg = integrals::build_integrals(orb1e, true, false);

      integrals::set_one_electron_force_jet_reference_for_test(true);
      const auto rel_jet = integrals::build_relativistic_one_electron_integrals(orb1e, true, true);
      const auto one_jet = integrals::build_integrals(orb1e, true, false);
      integrals::set_one_electron_force_jet_reference_for_test(false);

      auto check_vs_ref = [&](const std::vector<double>& actual, const std::vector<double>& ref,
                              const std::vector<double>& val_scale, std::size_t n_rows, double atol,
                              double rtol, const std::string& lbl) {
        require(actual.size() == ref.size() && !actual.empty(), lbl + " size mismatch");
        double worst_ratio = 0.0;
        std::size_t bad_c = 0, bad_i = 0, bad_j = 0;
        double bad_a = 0.0, bad_r = 0.0, bad_e = 0.0, bad_tol = 0.0;
        for (std::size_t c = 0; c < n_rows; ++c) {
          for (std::size_t i = 0; i < n1; ++i) {
            for (std::size_t j = 0; j < n1; ++j) {
              const std::size_t k = c * n1_sq + i * n1 + j;
              const double a = actual[k];
              const double r = ref[k];
              if (!std::isfinite(a) || !std::isfinite(r)) {
                throw std::runtime_error("TEST FAILURE (" + lbl +
                                         "): non-finite at c=" + std::to_string(c) +
                                         " i=" + std::to_string(i) + " j=" + std::to_string(j) +
                                         " ana=" + fmt_sci(a) + " ref=" + fmt_sci(r));
              }
              const double vsc = val_scale.empty() ? 0.0 : std::abs(val_scale[i * n1 + j]);
              const double tol = atol + rtol * std::max({1.0, std::abs(a), std::abs(r), vsc});
              const double err = std::abs(a - r);
              const double ratio = err / tol;
              if (ratio > worst_ratio) {
                worst_ratio = ratio;
                bad_c = c;
                bad_i = i;
                bad_j = j;
                bad_a = a;
                bad_r = r;
                bad_e = err;
                bad_tol = tol;
              }
            }
          }
        }
        if (!(worst_ratio <= 1.0)) {
          throw std::runtime_error("TEST FAILURE (" + lbl + "): c=" + std::to_string(bad_c) +
                                   " i=" + std::to_string(bad_i) + " j=" + std::to_string(bad_j) +
                                   " ana=" + fmt_sci(bad_a) + " ref=" + fmt_sci(bad_r) +
                                   " err=" + fmt_sci(bad_e) + " > tol=" + fmt_sci(bad_tol));
        }
      };

      const std::size_t nc1 = orb1e.atoms.size() * 3;
      check_vs_ref(one_helg.overlap, one_jet.overlap, {}, 1, 1.0e-12, 1.0e-12,
                   "1e S vs Jet " + rtag);
      check_vs_ref(one_helg.hcore, one_jet.hcore, {}, 1, 1.0e-11, 1.0e-11, "1e H vs Jet " + rtag);
      check_vs_ref(one_helg.overlap_derivative, one_jet.overlap_derivative, one_jet.overlap, nc1,
                   1.0e-11, 1.0e-11, "1e dS vs Jet " + rtag);
      check_vs_ref(one_helg.hcore_derivative, one_jet.hcore_derivative, one_jet.hcore, nc1, 1.0e-11,
                   1.0e-11, "1e dH vs Jet " + rtag);
      check_vs_ref(rel_helg.overlap, rel_jet.overlap, {}, 1, 1.0e-12, 1.0e-12,
                   "1e rel S vs Jet " + rtag);
      check_vs_ref(rel_helg.kinetic, rel_jet.kinetic, {}, 1, 1.0e-11, 1.0e-11,
                   "1e rel T vs Jet " + rtag);
      check_vs_ref(rel_helg.nuclear, rel_jet.nuclear, {}, 1, 1.0e-11, 1.0e-11,
                   "1e rel V vs Jet " + rtag);
      check_vs_ref(rel_helg.pvp, rel_jet.pvp, {}, 1, 1.0e-10, 1.0e-11, "1e rel pVp vs Jet " + rtag);
      check_vs_ref(rel_helg.overlap_derivative, rel_jet.overlap_derivative, rel_jet.overlap, nc1,
                   1.0e-11, 1.0e-11, "1e rel dS vs Jet " + rtag);
      check_vs_ref(rel_helg.kinetic_derivative, rel_jet.kinetic_derivative, rel_jet.kinetic, nc1,
                   1.0e-11, 1.0e-11, "1e rel dT vs Jet " + rtag);
      check_vs_ref(rel_helg.nuclear_derivative, rel_jet.nuclear_derivative, rel_jet.nuclear, nc1,
                   1.0e-11, 1.0e-11, "1e rel dV vs Jet " + rtag);
      check_vs_ref(rel_helg.pvp_derivative, rel_jet.pvp_derivative, rel_jet.pvp, nc1, 1.0e-10,
                   1.0e-11, "1e rel dpVp vs Jet " + rtag);

      // Multi-step Richardson FD (h1=4e-4, h2=2e-4) on S/T/V/pVp to separate step noise vs bugs.
      const double h1 = 4.0e-4, h2 = 2.0e-4;
      for (std::size_t coord : {std::size_t{0}, std::size_t{4}, std::size_t{8}}) {
        auto eval_at = [&](double delta) {
          core::System s = orb1e;
          s.atoms[coord / 3].position[coord % 3] += delta;
          return integrals::build_relativistic_one_electron_integrals(s, false, true);
        };
        const auto rp1 = eval_at(+h1), rm1 = eval_at(-h1);
        const auto rp2 = eval_at(+h2), rm2 = eval_at(-h2);
        auto check_rich_fd = [&](const std::vector<double>& an, const std::vector<double>& v0,
                                 const std::vector<double>& vp1, const std::vector<double>& vm1,
                                 const std::vector<double>& vp2, const std::vector<double>& vm2,
                                 const std::string& lbl) {
          std::vector<double> fd_vec(n1_sq, 0.0);
          std::vector<double> an_slice(
              an.begin() + static_cast<std::ptrdiff_t>(coord * n1_sq),
              an.begin() + static_cast<std::ptrdiff_t>((coord + 1) * n1_sq));
          for (std::size_t k = 0; k < n1_sq; ++k) {
            const double d1 = (vp1[k] - vm1[k]) / (2.0 * h1);
            const double d2 = (vp2[k] - vm2[k]) / (2.0 * h2);
            fd_vec[k] = (4.0 * d2 - d1) / 3.0;
          }
          check_vs_ref(an_slice, fd_vec, v0, 1, 1.0e-8, 5.0e-8, lbl);
        };
        check_rich_fd(rel_helg.overlap_derivative, rel_helg.overlap, rp1.overlap, rm1.overlap,
                      rp2.overlap, rm2.overlap, "1e dS RichFD " + rtag);
        check_rich_fd(rel_helg.kinetic_derivative, rel_helg.kinetic, rp1.kinetic, rm1.kinetic,
                      rp2.kinetic, rm2.kinetic, "1e dT RichFD " + rtag);
        check_rich_fd(rel_helg.nuclear_derivative, rel_helg.nuclear, rp1.nuclear, rm1.nuclear,
                      rp2.nuclear, rm2.nuclear, "1e dV RichFD " + rtag);
        check_rich_fd(rel_helg.pvp_derivative, rel_helg.pvp, rp1.pvp, rm1.pvp, rp2.pvp, rm2.pvp,
                      "1e dpVp RichFD " + rtag);
      }
    }
  }
  std::cout << "[PASS] CUDA AOT l<=6 (s..i) Coulomb & F12 2c/3c (single + 5-slab async) values & "
               "weighted nuclear derivatives parity vs CPU oracle (<1e-10, sph & cart) + 1e "
               "S/T/V/pVp Jet & RichFD\n";

  // Verify 106-bit GPU double-double GEMM & inverse-Cholesky whitening parity vs CPU long double.
  {
    const std::size_t n = 48, cols = 80;
    std::vector<double> w(n * n, 0.0), rhs(n * cols, 0.0);
    for (std::size_t p = 0; p < n; ++p) {
      w[p * n + p] = 1.0e4 * (1.0 + 0.01 * static_cast<double>(p));
      for (std::size_t q = 0; q < p; ++q) {
        w[p * n + q] = (((p + q) & 1) ? -1.0 : 1.0) * 1.0e4 / static_cast<double>(p - q + 1);
      }
    }
    for (std::size_t k = 0; k < rhs.size(); ++k) {
      rhs[k] = std::sin(0.31 * static_cast<double>(k + 1));
    }
    std::vector<double> gpu_out(n * cols, 0.0), ref_out(n * cols, 0.0);
    apply_inv_cholesky_metric_inverse_dd_cuda(0, n, cols, w.data(), rhs.data(), gpu_out.data(), 1.0,
                                              0.0);
    std::vector<long double> mid(n * cols, 0.0L);
    for (std::size_t p = 0; p < n; ++p)
      for (std::size_t c = 0; c < cols; ++c) {
        long double acc = 0.0L;
        for (std::size_t q = 0; q <= p; ++q)
          acc +=
              static_cast<long double>(w[p * n + q]) * static_cast<long double>(rhs[q * cols + c]);
        mid[p * cols + c] = acc;
      }
    for (std::size_t p = 0; p < n; ++p)
      for (std::size_t c = 0; c < cols; ++c) {
        long double acc = 0.0L;
        for (std::size_t q = p; q < n; ++q)
          acc += static_cast<long double>(w[q * n + p]) * mid[q * cols + c];
        ref_out[p * cols + c] = static_cast<double>(acc);
      }
    double max_rel = 0.0;
    for (std::size_t k = 0; k < gpu_out.size(); ++k) {
      const double denom = std::max(1.0, std::abs(ref_out[k]));
      max_rel = std::max(max_rel, std::abs(gpu_out[k] - ref_out[k]) / denom);
    }
    require(max_rel < 1.0e-14,
            "GPU double-double inverse-Cholesky metric inverse max_rel=" + std::to_string(max_rel));

    std::vector<double> g_gemm(n * cols, 0.0), r_gemm(n * cols, 0.0);
    dd_gemm_cuda(0, false, false, n, cols, n, 1.0, w.data(), n, rhs.data(), cols, 0.0,
                 g_gemm.data(), cols);
    for (std::size_t p = 0; p < n; ++p)
      for (std::size_t c = 0; c < cols; ++c)
        r_gemm[p * cols + c] = static_cast<double>(mid[p * cols + c]);
    double max_rel_g = 0.0;
    for (std::size_t k = 0; k < g_gemm.size(); ++k) {
      const double denom = std::max(1.0, std::abs(r_gemm[k]));
      max_rel_g = std::max(max_rel_g, std::abs(g_gemm[k] - r_gemm[k]) / denom);
    }
    require(max_rel_g < 1.0e-14, "GPU double-double GEMM max_rel=" + std::to_string(max_rel_g));
    std::cout << "[PASS] GPU 106-bit double-double GEMM & inverse-Cholesky whitening parity vs "
                 "80-bit long double (max_rel="
              << max_rel << ", " << max_rel_g << " < 1e-14)\n";
  }
#endif
}

// 6. Stage 1 correctness regression suite covering:
//    (a) slots_structurally_equal slater_beta check (identical bases, beta=1.0 vs 1.4 must not
//    fuse), (b) axpy size-mismatch fail-closed & all-zero pullback skip, (c) fused single-pullback
//    & merged Lambda parity vs unfused sum(w_k * F_k) and multi-step
//        Richardson FD across RHF/UHF, same-slot & independent triples, (T)/(T+)/TPlusConv,
//        frozen-core, negative CBS weights, ΔCV/ΔSR, and cleared component forces contract,
//    (d) ordinary (T) enable_f12=false ignores explicit CABS (NULL == explicit CABS parity),
//    (e) CCSD force cotangent host-budget preflight fail-closed between prepare() and peak.
void test_stage1_correctness_suite(bool use_cuda) {
  auto exec_focal = [&](const F12FocalRequest& req) -> F12FocalResult {
#if GENERATIVEQC_HAS_CUDA
    if (use_cuda) return execute_f12_focal_cuda_device(req, 0);
#endif
    return execute_f12_focal_cpu(req);
  };
  const std::string tag = use_cuda ? "CUDA" : "CPU";

  // (a) axpy_ri_cotangents & axpy_uhf_ri_cotangents must throw on non-empty size mismatch.
  {
    MolecularF12RiCotangents a(2, 5, 4), b(2, 6, 4);
    bool threw_rhf = false;
    try {
      axpy_ri_cotangents(a, 1.0, b);
    } catch (const std::invalid_argument&) {
      threw_rhf = true;
    }
    require(threw_rhf, "axpy_ri_cotangents must throw on mismatched non-empty vector lengths");

    MolecularF12UhfRiCotangents ua(2, 1, 5, 4), ub(2, 1, 6, 4);
    bool threw_uhf = false;
    try {
      axpy_uhf_ri_cotangents(ua, 1.0, ub);
    } catch (const std::invalid_argument&) {
      threw_uhf = true;
    }
    require(threw_uhf, "axpy_uhf_ri_cotangents must throw on mismatched non-empty vector lengths");

    // All-zero cotangents detection.
    MolecularF12RiCotangents z(2, 5, 4);
    require(is_zero_ri_cotangents(z), "zero RHF cotangents must test zero");
    z.bar_fock[0] = 1.0e-15;
    require(!is_zero_ri_cotangents(z), "non-zero RHF cotangents must test non-zero");
  }

  const auto rhf_b = make_water_bundle(0, 1);
  const auto uhf_b = make_water_bundle(1, 2);

  // A focal MP2-F12 component combines two responses, independently of HF+CABS.
  // Compare each unweighted force with the standalone split CPU path before CBS
  // weights can hide a cancellation between components or between cardinals.
  auto check_mp2_components = [&](const auto& b, bool unrestricted) {
    F12FocalRequest req{};
    req.primary_slot = F12BasisSlot{b.obs_d, b.cabs_d, b.aux_d, b.jk_d, 2, 0.9};
    req.high_cardinal_slot = F12BasisSlot{b.obs_t, b.cabs_t, b.aux_t, b.jk_t, 3, 1.0};
    req.compute_forces = true;
    req.unrestricted = unrestricted;
    req.cross_basis_warm_start = false;
    req.n_frozen_core = 1;
    const auto focal = exec_focal(req);
    require(focal.components.size() == 4, tag + " MP2-F12 component count");
    for (const auto* slot : {&req.primary_slot, &*req.high_cardinal_slot}) {
      MolecularDfMp2F12Options opts{};
      opts.compute_forces = true;
      opts.df_jk_aux_system = &*slot->df_jk_aux_system;
      opts.unrestricted = unrestricted;
      opts.slater_beta = slot->slater_beta;
      opts.n_frozen_core = req.n_frozen_core;
      opts.enforce_internal_stability = req.enforce_internal_stability;
      const auto split = compute_molecular_df_mp2_f12_cpu(slot->obs_system, slot->cabs_system,
                                                          slot->df_aux_system, opts);
      require(split.mp2_f12_corr_forces.empty() && split.mp2_ordinary_forces.size() == 9 &&
                  split.f12_correction_forces.size() == 9,
              tag + " standalone split responses");
      const std::string suffix = slot->cardinal == 2 ? "_low" : "_high";
      for (const std::string name : {"hf_cabs" + suffix, "mp2_f12_corr" + suffix}) {
        const auto it = std::find_if(focal.components.begin(), focal.components.end(),
                                     [&](const auto& c) { return c.name == name; });
        require(it != focal.components.end() && it->forces.size() == 9, tag + " " + name);
        const bool hf = name == "hf_cabs" + suffix;
        require_near(it->energy,
                     hf ? split.hf_energy + split.cabs_singles_energy
                        : split.mp2_ordinary_energy + split.f12_correction_energy,
                     1.0e-10, tag + " " + name + " energy");
        for (std::size_t i = 0; i < it->forces.size(); ++i) {
          const double ref = hf ? split.hf_forces.at(i) + split.cabs_singles_forces.at(i)
                                : split.mp2_ordinary_forces[i] + split.f12_correction_forces[i];
          require_near(it->forces[i], ref, 1.0e-9, tag + " " + name + " force");
        }
      }
    }
  };
  check_mp2_components(rhf_b, false);
  check_mp2_components(uhf_b, true);

  // (b) slots_structurally_equal must check slater_beta: same basis with beta=1.0 vs 1.4 MUST NOT
  // fuse.
  {
    F12FocalRequest req{};
    req.primary_slot = F12BasisSlot{rhf_b.obs_t, rhf_b.cabs_t, rhf_b.aux_t, rhf_b.jk_t, 3, 1.0};
    req.ccsd_slot = F12BasisSlot{rhf_b.obs_d, rhf_b.cabs_d, rhf_b.aux_d, rhf_b.jk_d, 2, 1.0};
    req.high_ccsd_slot = F12BasisSlot{rhf_b.obs_t, rhf_b.cabs_t, rhf_b.aux_t, rhf_b.jk_t, 3, 1.4};
    req.ccsd_enable_f12 = true;
    req.triples_model = F12TriplesModel::None;
    req.compute_forces = true;
    req.compute_component_forces = false;
    const auto res_diff_beta = exec_focal(req);

    // Reference: evaluate the beta=1.4 high_ccsd slot independently and assemble exact focal E & F.
    MolecularDfMp2F12Options prim_opts{};
    prim_opts.slater_beta = 1.0;
    prim_opts.df_jk_aux_system = &rhf_b.jk_t;
    prim_opts.compute_forces = true;
    const auto r_prim =
        compute_molecular_df_mp2_f12_cpu(rhf_b.obs_t, rhf_b.cabs_t, rhf_b.aux_t, prim_opts);
    MolecularDfCcsdF12Options cc_lo_opts{};
    cc_lo_opts.mp2_f12.slater_beta = 1.0;
    cc_lo_opts.mp2_f12.df_jk_aux_system = &rhf_b.jk_d;
    cc_lo_opts.mp2_f12.compute_forces = true;
    cc_lo_opts.enable_f12 = true;
    const auto r_cc_lo =
        compute_molecular_df_ccsd_f12b_cpu(rhf_b.obs_d, rhf_b.cabs_d, rhf_b.aux_d, cc_lo_opts);
    MolecularDfCcsdF12Options cc_hi_opts{};
    cc_hi_opts.mp2_f12.slater_beta = 1.4;
    cc_hi_opts.mp2_f12.df_jk_aux_system = &rhf_b.jk_t;
    cc_hi_opts.mp2_f12.compute_forces = true;
    cc_hi_opts.enable_f12 = true;
    const auto r_cc_hi =
        compute_molecular_df_ccsd_f12b_cpu(rhf_b.obs_t, rhf_b.cabs_t, rhf_b.aux_t, cc_hi_opts);
    const double n2 = 8.0, n3 = 27.0;
    const double w_lo = -n2 / (n3 - n2), w_hi = n3 / (n3 - n2);
    const double expected_e = r_prim.total_energy + w_lo * r_cc_lo.delta_ccsd_f12b_energy +
                              w_hi * r_cc_hi.delta_ccsd_f12b_energy;
    std::vector<double> expected_f(9, 0.0);
    for (std::size_t c = 0; c < 9; ++c) {
      expected_f[c] = r_prim.total_forces[c] + w_lo * r_cc_lo.delta_ccsd_f12b_forces[c] +
                      w_hi * r_cc_hi.delta_ccsd_f12b_forces[c];
    }
    require_near(res_diff_beta.total_energy, expected_e, 1.0e-10,
                 tag + " slater_beta non-fusion E");
    require_vec_near(res_diff_beta.total_forces, expected_f, 1.0e-9,
                     tag + " slater_beta non-fusion F");
    // Also verify beta=1.0 vs beta=1.4 actually differs significantly.
    F12FocalRequest req_same_beta = req;
    req_same_beta.high_ccsd_slot->slater_beta = 1.0;
    const auto res_same_beta = exec_focal(req_same_beta);
    require(std::abs(res_diff_beta.total_energy - res_same_beta.total_energy) > 1.0e-5,
            "slater_beta=1.0 vs 1.4 must yield distinct delta_ccsd_f12b energy");
  }

  // (c) All-zero fused force weights skips pullback and yields exact zero forces.
  {
    MolecularDfMp2F12Options mp2_z{};
    mp2_z.compute_forces = true;
    mp2_z.df_jk_aux_system = &rhf_b.jk_d;
    mp2_z.fused_force_weights = MolecularDfMp2F12Options::FusedForceWeights{0.0, 0.0, 0.0, 0.0};
    const auto rz = compute_molecular_df_mp2_f12_cpu(rhf_b.obs_d, rhf_b.cabs_d, rhf_b.aux_d, mp2_z);
    for (double f : rz.total_forces) {
      require(f == 0.0, "all-zero MP2-F12 fused weights must yield exact 0.0 force");
    }
  }

  // Helper: compare fused (compute_component_forces=false) vs unfused (=true) and check contract.
  auto check_fused_vs_unfused = [&](F12FocalRequest req, const std::string& label,
                                    bool check_richardson_fd) {
    req.compute_forces = true;
    req.compute_component_forces = true;
    const auto unfused = exec_focal(req);
    req.compute_component_forces = false;
    const auto fused = exec_focal(req);

    require_near(fused.total_energy, unfused.total_energy, 1.0e-12, label + " E parity");
    require(fused.components.size() == unfused.components.size(), label + " component count");
    for (const auto& c : fused.components) {
      require(c.forces.empty(), label + " fused component.forces must be cleared");
    }
    std::vector<double> reassembled(unfused.total_forces.size(), 0.0);
    for (const auto& c : unfused.components) {
      require(c.forces.size() == reassembled.size(), label + " unfused component force size");
      for (std::size_t k = 0; k < reassembled.size(); ++k) {
        reassembled[k] += c.weight * c.forces[k];
      }
    }
    require_vec_near(fused.total_forces, reassembled, 1.0e-9, label + " F vs sum(w_k * F_k)");
    require_vec_near(fused.total_forces, unfused.total_forces, 1.0e-9, label + " F vs unfused");

    if (check_richardson_fd) {
      // Multi-step Richardson FD on O_z (coord 2) using the exact same electronic state.
      auto shift_req = [&](double delta) {
        F12FocalRequest s = req;
        s.compute_forces = false;
        auto sh = [&](core::System& sys) { sys.atoms[0].position[2] += delta; };
        auto sh_slot = [&](F12BasisSlot& sl) {
          sh(sl.obs_system);
          if (!sl.cabs_system.atoms.empty()) sh(sl.cabs_system);
          sh(sl.df_aux_system);
          if (sl.df_jk_aux_system.has_value()) sh(*sl.df_jk_aux_system);
        };
        sh_slot(s.primary_slot);
        if (s.high_cardinal_slot) sh_slot(*s.high_cardinal_slot);
        if (s.ccsd_slot) sh_slot(*s.ccsd_slot);
        if (s.high_ccsd_slot) sh_slot(*s.high_ccsd_slot);
        if (s.triples_slot) sh_slot(*s.triples_slot);
        if (s.high_triples_slot) sh_slot(*s.high_triples_slot);
        if (s.delta_cv_slot) {
          sh(s.delta_cv_slot->obs_system);
          sh(s.delta_cv_slot->df_aux_system);
          if (s.delta_cv_slot->df_jk_aux_system) sh(*s.delta_cv_slot->df_jk_aux_system);
        }
        if (s.delta_sr_slot) {
          sh(s.delta_sr_slot->obs_system);
          sh(s.delta_sr_slot->df_aux_system);
          if (s.delta_sr_slot->df_jk_aux_system) sh(*s.delta_sr_slot->df_jk_aux_system);
        }
        return exec_focal(s).total_energy;
      };
      const double h1 = 4.0e-4, h2 = 2.0e-4;
      const double f1 = -(shift_req(+h1) - shift_req(-h1)) / (2.0 * h1);
      const double f2 = -(shift_req(+h2) - shift_req(-h2)) / (2.0 * h2);
      const double f_rich = (4.0 * f2 - f1) / 3.0;
      require_near(fused.total_forces[2], f_rich, 1.0e-7, label + " Richardson FD O_z");
    }
  };

  auto make_layered_req = [&](const WaterBasisBundle& b, bool uhf, F12TriplesModel tmode,
                              bool independent_triples, bool add_cv_sr) {
    F12FocalRequest r{};
    r.unrestricted = uhf;
    r.primary_slot = F12BasisSlot{b.obs_d, b.cabs_d, b.aux_d, b.jk_d, 2, 1.0};
    r.high_cardinal_slot = F12BasisSlot{b.obs_t, b.cabs_t, b.aux_t, b.jk_t, 3, 1.0};
    r.hf_cbs_weights = std::array<double, 2>{-0.25, 1.25};    // explicit negative CBS weight
    r.corr_cbs_weights = std::array<double, 2>{-0.42, 1.42};  // explicit negative CBS weight
    r.ccsd_slot = F12BasisSlot{b.obs_d, b.cabs_d, b.aux_d, b.jk_d, 2, 1.0};
    r.ccsd_enable_f12 = true;
    r.triples_model = tmode;
    if (independent_triples) {
      r.triples_slot = F12BasisSlot{b.obs_d, b.cabs_d, b.aux_d, b.jk_d, 2, 1.0};
      r.triples_enable_f12 = (tmode != F12TriplesModel::ConventionalT);
    }
    r.frozen_core_policy = F12FrozenCorePolicy::ValenceFrozenCoreSpd;
    if (add_cv_sr) {
      r.delta_cv_slot = F12AdditiveSlot{b.obs_d, b.aux_d, F12CorrectionOptions{}, b.jk_d};
      r.delta_sr_slot = F12AdditiveSlot{b.obs_d, b.aux_d, F12CorrectionOptions{}, b.jk_d};
      r.delta_sr_slot->options.x2c.variant = integrals::X2c1eVariant::DluMolecularR;
    }
    return r;
  };

  // RHF & UHF full layered focal with same-slot (T), negative CBS weights, frozen-core, ΔCV, ΔSR +
  // FD.
  check_fused_vs_unfused(
      make_layered_req(rhf_b, false, F12TriplesModel::ConventionalT, false, true),
      tag + " RHF layered (T)+CV+SR", true);
  // Also exercise fuse_primary_with_high_ccsd (5-component fused pullback + merged Lambda).
  {
    auto req_two_cardinal =
        make_layered_req(rhf_b, false, F12TriplesModel::ConventionalT, false, false);
    req_two_cardinal.primary_slot =
        F12BasisSlot{rhf_b.obs_t, rhf_b.cabs_t, rhf_b.aux_t, rhf_b.jk_t, 3, 1.0};
    req_two_cardinal.high_cardinal_slot.reset();
    req_two_cardinal.ccsd_slot =
        F12BasisSlot{rhf_b.obs_d, rhf_b.cabs_d, rhf_b.aux_d, rhf_b.jk_d, 2, 1.0};
    req_two_cardinal.high_ccsd_slot =
        F12BasisSlot{rhf_b.obs_t, rhf_b.cabs_t, rhf_b.aux_t, rhf_b.jk_t, 3, 1.0};
    check_fused_vs_unfused(req_two_cardinal,
                           tag + " RHF two-cardinal primary+high_ccsd 5-way fusion", true);
  }
  check_fused_vs_unfused(make_layered_req(uhf_b, true, F12TriplesModel::ConventionalT, true, true),
                         tag + " UHF layered indep-(T)+CV+SR", true);
  // TPlus & TPlusConventionalAmplitudes on both RHF & UHF.
  check_fused_vs_unfused(make_layered_req(rhf_b, false, F12TriplesModel::TPlus, false, false),
                         tag + " RHF TPlus same-slot", false);
  check_fused_vs_unfused(
      make_layered_req(rhf_b, false, F12TriplesModel::TPlusConventionalAmplitudes, true, false),
      tag + " RHF TPlusConv indep", false);
  check_fused_vs_unfused(make_layered_req(uhf_b, true, F12TriplesModel::TPlus, false, false),
                         tag + " UHF TPlus same-slot", false);
  check_fused_vs_unfused(
      make_layered_req(uhf_b, true, F12TriplesModel::TPlusConventionalAmplitudes, true, false),
      tag + " UHF TPlusConv indep", false);

  // (d) Ordinary (T) slot with enable_f12=false: empty/NULL CABS == explicit CABS parity (RHF &
  // UHF).
  for (bool uhf : {false, true}) {
    const auto& b = uhf ? uhf_b : rhf_b;
    F12FocalRequest req_exp{};
    req_exp.unrestricted = uhf;
    req_exp.primary_slot = F12BasisSlot{b.obs_d, b.cabs_d, b.aux_d, b.jk_d, 2, 1.0};
    req_exp.triples_slot = F12BasisSlot{b.obs_d, b.cabs_d, b.aux_d, b.jk_d, 2, 1.0};
    req_exp.triples_enable_f12 = false;
    req_exp.triples_model = F12TriplesModel::ConventionalT;
    req_exp.compute_forces = true;
    req_exp.compute_component_forces = false;

    F12FocalRequest req_empty = req_exp;
    req_empty.triples_slot->cabs_system = core::System{};

    const auto r_exp = exec_focal(req_exp);
    const auto r_emp = exec_focal(req_empty);
    require_near(r_emp.total_energy, r_exp.total_energy, 1.0e-12,
                 tag + (uhf ? " UHF" : " RHF") + " ordinary (T) NULL vs explicit CABS E");
    require_vec_near(r_emp.total_forces, r_exp.total_forces, 1.0e-11,
                     tag + (uhf ? " UHF" : " RHF") + " ordinary (T) NULL vs explicit CABS F");
  }

  // (e) Host budget preflight must reject a budget strictly between prepare()'s old OBS-DF
  //     estimate and the true CCSD force cotangent peak before exceeding the budget.
  {
    const std::size_t n_obs = molecule::ao_count(rhf_b.obs_t);
    const std::size_t n_cabs = molecule::ao_count(rhf_b.cabs_t);
    const std::size_t n_ri = n_obs + n_cabs;
    const std::size_t n_aux = molecule::ao_count(rhf_b.aux_t);
    const std::size_t n_aux_jk = molecule::ao_count(rhf_b.jk_t);
    const std::size_t n_occ = 5;
    // Session resident bytes (OBS-DF + RI MO + 1 whole AO panel) < mid_allowed < CCSD force peak.
    const std::size_t session_res_bytes =
        sizeof(double) *
        (3 * n_aux * n_obs * n_obs + 2 * n_aux_jk * n_occ * n_ri + 6 * n_aux * n_occ * n_ri);
    const std::size_t cot_ri = 2 * n_ri * n_ri + 6 * n_aux * n_occ * n_ri + 4 * n_aux * n_aux;
    const std::size_t true_ccsd_peak_bytes =
        session_res_bytes + sizeof(double) * (4 * cot_ri + 6 * n_aux * n_obs * n_obs);
    // Pick allowed strictly between session_res_bytes (+ 1 aux shell tile) and
    // true_ccsd_peak_bytes.
    const std::size_t mid_allowed = (session_res_bytes + true_ccsd_peak_bytes) / 2;
    const std::size_t mid_budget = (mid_allowed * 5) / 4;
    require(mid_allowed > session_res_bytes && mid_allowed < true_ccsd_peak_bytes,
            "mid_budget must lie strictly between prepare() estimate and CCSD force peak");

    MolecularDfCcsdF12Options cc_opts{};
    cc_opts.mp2_f12.df_jk_aux_system = &rhf_b.jk_t;
    cc_opts.mp2_f12.compute_forces = true;
    cc_opts.mp2_f12.host_memory_budget_bytes = mid_budget;
    cc_opts.enable_f12 = true;
    cc_opts.triples_model = F12TriplesModel::ConventionalT;
    bool threw_budget = false;
    try {
      static_cast<void>(
          compute_molecular_df_ccsd_f12b_cpu(rhf_b.obs_t, rhf_b.cabs_t, rhf_b.aux_t, cc_opts));
    } catch (const HostBudgetCapacityError& exc) {
      threw_budget = (exc.status() == GENERATIVEQC_STATUS_OUT_OF_MEMORY) &&
                     (exc.required_bytes() > exc.allowed_bytes());
    }
    require(threw_budget,
            "CCSD force cotangent preflight must reject budget between prepare() and true peak");
  }

  std::cout << "[PASS] Stage 1 correctness suite (" << tag
            << "): slater_beta non-fusion, axpy/zero guards, fused pullback & merged Lambda "
               "(RHF/UHF/(T)/(T+)/TPlusConv/FC/neg-CBS/CV/SR/RichFD), ordinary (T) CABS ignore, "
               "and CCSD host-budget preflight\n";
}

#if GENERATIVEQC_HAS_CUDA
void test_cuda_opt4_ecp_and_orbital_hessian_parity() {
  // 1. GPU vs CPU parity for Br (ECP10MDF) & I (ECP28MDF) with l<=6 spherical shells (incl. d/dR).
  for (int z : {35, 53}) {
    core::System sys{};
    sys.atoms = {
        {z, {0.0, 0.0, 0.0}},
        {1, {0.0, 0.0, 2.95}},
    };
    sys.charge = 0;
    sys.multiplicity = 1;
    sys.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
    auto add_sh = [&](std::size_t atom, int l, double expn) {
      core::Shell sh{};
      sh.atom_index = atom;
      sh.angular_momentum = l;
      sh.primitives.push_back(core::Primitive{expn, 1.0});
      sys.shells.push_back(std::move(sh));
    };
    add_sh(0, 0, 1.25);
    add_sh(0, 1, 0.90);
    add_sh(0, 2, 0.75);
    add_sh(0, 3, 0.65);
    add_sh(0, 4, 0.55);
    add_sh(0, 5, 0.50);
    add_sh(0, 6, 0.45);
    add_sh(1, 0, 0.85);
    add_sh(1, 1, 0.60);
    std::string detail;
    require(molecule::validate_and_normalize(sys, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate Br/I ECP system: " + detail);
    require(integrals::attach_small_core_mdf_ecp(sys) == 1, "attach Br/I MDF ECP");
    const auto cpu = integrals::build_integrals(sys, true, false, -1);
    const auto gpu = integrals::build_integrals(sys, true, false, 0);
    require(cpu.hcore.size() == gpu.hcore.size(), "ECP hcore size mismatch");
    require(cpu.hcore_derivative.size() == gpu.hcore_derivative.size(),
            "ECP hcore_derivative size mismatch");
    double max_h = 0.0, max_dh = 0.0;
    for (std::size_t k = 0; k < cpu.hcore.size(); ++k)
      max_h = std::max(max_h, std::abs(gpu.hcore[k] - cpu.hcore[k]));
    for (std::size_t k = 0; k < cpu.hcore_derivative.size(); ++k)
      max_dh = std::max(max_dh, std::abs(gpu.hcore_derivative[k] - cpu.hcore_derivative[k]));
    require(max_h < 1.0e-10 && max_dh < 1.0e-10,
            "GPU vs CPU MDF ECP l<=6 mismatch for Z=" + std::to_string(z) +
                " max_h=" + std::to_string(max_h) + " max_dh=" + std::to_string(max_dh));
  }

  // 2. GPU transform_aux_ao_to_mo_cuda + RhfOrbitalHessianCuda parity vs CPU reference.
  {
    const std::size_t n_aux = 17, nbf = 13, n_mo = 11, n_occ = 4, n_vir = n_mo - n_occ;
    std::vector<double> b_ao(n_aux * nbf * nbf, 0.0);
    std::vector<double> c_mo(nbf * n_mo, 0.0);
    std::vector<double> eps(n_mo, 0.0);
    std::vector<double> x(n_occ * n_vir, 0.0);
    for (std::size_t p = 0; p < n_aux; ++p)
      for (std::size_t m = 0; m < nbf; ++m)
        for (std::size_t n = 0; n <= m; ++n) {
          const double v = 0.13 * std::sin(0.7 * (p + 1) + 0.3 * (m + 1) + 0.2 * (n + 1));
          b_ao[(p * nbf + m) * nbf + n] = v;
          b_ao[(p * nbf + n) * nbf + m] = v;
        }
    for (std::size_t m = 0; m < nbf; ++m)
      for (std::size_t q = 0; q < n_mo; ++q)
        c_mo[m * n_mo + q] = 0.21 * std::cos(0.5 * (m + 1) - 0.9 * (q + 1));
    for (std::size_t q = 0; q < n_mo; ++q)
      eps[q] = (q < n_occ) ? (-1.2 + 0.1 * q) : (0.3 + 0.2 * q);
    for (std::size_t k = 0; k < x.size(); ++k) x[k] = 0.17 * std::sin(1.3 * (k + 1));

    std::vector<double> b_mo_gpu(n_aux * n_mo * n_mo, 0.0);
    std::vector<double> b_mo_cpu(n_aux * n_mo * n_mo, 0.0);
    transform_aux_ao_to_mo_cuda(0, b_ao.data(), n_aux, nbf, c_mo, n_mo, b_mo_gpu.data());
    tensor::CpuLinalgPlan plan{};
    std::vector<double> half(nbf * n_mo, 0.0);
    for (std::size_t p = 0; p < n_aux; ++p) {
      tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, b_ao.data() + p * nbf * nbf, c_mo.data(),
                       half.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, c_mo.data(), half.data(),
                       b_mo_cpu.data() + p * n_mo * n_mo, 1.0, 0.0, plan);
    }
    require_vec_near(b_mo_gpu, b_mo_cpu, 1.0e-13, "transform_aux_ao_to_mo_cuda parity");

    RhfOrbitalHessianCuda hess_gpu(0, b_mo_cpu, eps, n_aux, n_mo, n_occ);
    std::vector<double> y_gpu(x.size(), 0.0);
    hess_gpu.apply(x, y_gpu, 4.0);
    const auto y_cpu =
        scf::apply_df_rhf_stability_hessian(n_aux, n_mo, n_occ, eps, b_mo_cpu, x, plan);
    require_vec_near(y_gpu, y_cpu, 1.0e-12, "RhfOrbitalHessianCuda internal (4.0) parity");
    hess_gpu.apply(x, y_gpu, 0.0);
    const auto y_ext =
        scf::apply_df_rhf_external_stability_hessian(n_aux, n_mo, n_occ, eps, b_mo_cpu, x, plan);
    require_vec_near(y_gpu, y_ext, 1.0e-12, "RhfOrbitalHessianCuda external (0.0) parity");
  }
  std::cout << "[PASS] Opt 4 GPU Br/I l<=6 MDF ECP (values & d/dR <1e-10) + GPU aux AO->MO & RHF "
               "orbital Hessian (<1e-12)\n";
}

void test_cuda_opt7_uhf_hessian_and_fp32_parity() {
  // 1. UhfOrbitalHessianCuda exact parity vs CPU apply_df_uhf_stability_hessian (incl. ob == 0).
  for (std::size_t n_occ_b : {std::size_t{3}, std::size_t{0}}) {
    const std::size_t n_aux = 17, n_mo = 11, n_occ_a = 4;
    const std::size_t dim = n_occ_a * (n_mo - n_occ_a) + n_occ_b * (n_mo - n_occ_b);
    std::vector<double> ba(n_aux * n_mo * n_mo, 0.0), bb(n_aux * n_mo * n_mo, 0.0);
    std::vector<double> eps_a(n_mo, 0.0), eps_b(n_mo, 0.0);
    std::vector<double> x(dim, 0.0);
    for (std::size_t p = 0; p < n_aux; ++p)
      for (std::size_t r = 0; r < n_mo; ++r)
        for (std::size_t s = 0; s <= r; ++s) {
          const double va = 0.11 * std::sin(0.6 * (p + 1) + 0.3 * (r + 1) + 0.2 * (s + 1));
          const double vb = 0.13 * std::cos(0.5 * (p + 1) - 0.4 * (r + 1) + 0.3 * (s + 1));
          ba[(p * n_mo + r) * n_mo + s] = ba[(p * n_mo + s) * n_mo + r] = va;
          bb[(p * n_mo + r) * n_mo + s] = bb[(p * n_mo + s) * n_mo + r] = vb;
        }
    for (std::size_t q = 0; q < n_mo; ++q) {
      eps_a[q] = (q < n_occ_a) ? (-1.3 + 0.12 * q) : (0.25 + 0.19 * q);
      eps_b[q] = (q < n_occ_b) ? (-1.1 + 0.15 * q) : (0.31 + 0.17 * q);
    }
    for (std::size_t k = 0; k < dim; ++k) x[k] = 0.19 * std::sin(1.1 * (k + 1));

    tensor::CpuLinalgPlan plan{};
    UhfOrbitalHessianCuda gpu_u(0, ba, bb, eps_a, eps_b, n_aux, n_mo, n_occ_a, n_occ_b);
    std::vector<double> y_gpu(dim, 0.0);
    gpu_u.apply(x, y_gpu);
    const auto y_cpu = scf::apply_df_uhf_stability_hessian(n_aux, n_mo, n_occ_a, n_occ_b, eps_a,
                                                           eps_b, ba, bb, x, plan);
    require_vec_near(y_gpu, y_cpu, 1.0e-12,
                     "UhfOrbitalHessianCuda parity (ob=" + std::to_string(n_occ_b) + ")");
  }

  // 2. RHF & UHF FP32 warm-start + FP64 polish vs pure FP64 exact E+F parity with n_vir>=32,
  // n_aux>=48.
  auto make_large_h2o_systems = [](int charge, int mult) {
    auto mk_base = [&](bool is_aux) {
      core::System s{};
      s.atoms = {
          {8, {0.0, 0.0, 0.0}},
          {1, {0.0, 1.4304, 1.1072}},
          {1, {0.0, -1.4304, 1.1072}},
      };
      s.charge = charge;
      s.multiplicity = mult;
      s.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
      (void)is_aux;
      return s;
    };
    auto add_sh = [](core::System& s, std::size_t atom, int l, double expn) {
      core::Shell sh{};
      sh.atom_index = atom;
      sh.angular_momentum = l;
      sh.primitives.push_back(core::Primitive{expn, 1.0});
      s.shells.push_back(std::move(sh));
    };

    // OBS: O (4s, 3p, 2d = 4+9+10 = 23 AO) + 2*H (3s, 2p = 9 AO each = 18 AO) -> 41 AO
    // (RHF: o_act=4, n_vir=36 >= 32; UHF: oa_act=4, ob_act=3, va=36 >= 32, vb=37 >= 32).
    core::System obs = mk_base(false);
    for (double e : {18.0, 4.2, 1.1, 0.28}) add_sh(obs, 0, 0, e);
    for (double e : {5.5, 1.35, 0.34}) add_sh(obs, 0, 1, e);
    for (double e : {2.1, 0.55}) add_sh(obs, 0, 2, e);
    for (std::size_t h : {std::size_t{1}, std::size_t{2}}) {
      for (double e : {6.0, 1.4, 0.32}) add_sh(obs, h, 0, e);
      for (double e : {1.6, 0.45}) add_sh(obs, h, 1, e);
    }

    // CABS: O (2p, 1d, 1f = 18) + 2*H (1p, 1d = 16) -> 34 AO.
    core::System cabs = mk_base(true);
    for (double e : {3.1, 0.72}) add_sh(cabs, 0, 1, e);
    add_sh(cabs, 0, 2, 1.15);
    add_sh(cabs, 0, 3, 0.95);
    for (std::size_t h : {std::size_t{1}, std::size_t{2}}) {
      add_sh(cabs, h, 1, 0.90);
      add_sh(cabs, h, 2, 0.85);
    }

    // Aux DF: O (4s, 3p, 3d, 2f = 4+9+15+14 = 42) + 2*H (3s, 2p, 1d = 14 each = 28) -> 70 AO >= 48!
    core::System aux = mk_base(true);
    for (double e : {24.0, 6.0, 1.8, 0.48}) add_sh(aux, 0, 0, e);
    for (double e : {9.0, 2.4, 0.62}) add_sh(aux, 0, 1, e);
    for (double e : {5.0, 1.5, 0.45}) add_sh(aux, 0, 2, e);
    for (double e : {2.6, 0.80}) add_sh(aux, 0, 3, e);
    for (std::size_t h : {std::size_t{1}, std::size_t{2}}) {
      for (double e : {8.0, 2.1, 0.52}) add_sh(aux, h, 0, e);
      for (double e : {3.0, 0.85}) add_sh(aux, h, 1, e);
      add_sh(aux, h, 2, 1.25);
    }

    std::string detail;
    require(molecule::validate_and_normalize(obs, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate large H2O obs: " + detail);
    require(molecule::validate_and_normalize(cabs, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate large H2O cabs: " + detail);
    require(molecule::validate_and_normalize(aux, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate large H2O aux: " + detail);
    require(molecule::ao_count(obs) >= 38 && molecule::ao_count(aux) >= 48,
            "FP32 parity test must satisfy n_vir>=32 and n_aux>=48");
    return std::make_tuple(std::move(obs), std::move(cabs), std::move(aux));
  };

  struct EnvGuard {
    ~EnvGuard() { ::unsetenv("GQC_F12_DISABLE_CCSD_FP32"); }
  } guard;

  // 2a. RHF H2O (n_vir=36 >= 32, n_aux=70 >= 48): FP32 warm-start + FP64 polish vs pure FP64.
  {
    auto [obs, cabs, aux] = make_large_h2o_systems(0, 1);
    MolecularDfCcsdF12Options opts{};
    opts.mp2_f12.compute_forces = true;
    opts.enable_f12 = true;
    opts.triples_model = F12TriplesModel::ConventionalT;
    opts.mp2_f12.frozen_core_policy = F12FrozenCorePolicy::ValenceFrozenCoreSpd;
    opts.mp2_f12.slater_beta = 1.0;

    ::unsetenv("GQC_F12_DISABLE_CCSD_FP32");
    const auto r_fp32 = compute_molecular_df_ccsd_f12b_cuda_device(obs, cabs, aux, opts, 0);
    ::setenv("GQC_F12_DISABLE_CCSD_FP32", "1", 1);
    const auto r_fp64 = compute_molecular_df_ccsd_f12b_cuda_device(obs, cabs, aux, opts, 0);
    ::unsetenv("GQC_F12_DISABLE_CCSD_FP32");

    require(r_fp32.n_vir >= 32 && molecule::ao_count(aux) >= 48,
            "RHF FP32 test n_vir/n_aux contract");
    const double de = std::abs(r_fp32.total_energy - r_fp64.total_energy);
    const double de_cc = std::abs(r_fp32.delta_ccsd_f12b_energy - r_fp64.delta_ccsd_f12b_energy);
    const double de_t = std::abs(r_fp32.triples_energy - r_fp64.triples_energy);
    require(de < 1.0e-10 && de_cc < 1.0e-10 && de_t < 1.0e-10,
            "RHF FP32 warm-start vs pure FP64 energy mismatch: de=" + std::to_string(de));
    require_vec_near(r_fp32.total_forces, r_fp64.total_forces, 1.0e-9,
                     "RHF FP32 warm-start vs pure FP64 total_forces parity");
  }

  // 2b. UHF H2O+ (va=36 >= 32, vb=37 >= 32, n_aux=70 >= 48): FP32 warm-start + FP64 polish vs pure
  // FP64.
  {
    auto [obs, cabs, aux] = make_large_h2o_systems(1, 2);
    MolecularDfCcsdF12Options opts{};
    opts.mp2_f12.compute_forces = true;
    opts.enable_f12 = true;
    opts.triples_model = F12TriplesModel::ConventionalT;
    opts.mp2_f12.frozen_core_policy = F12FrozenCorePolicy::ValenceFrozenCoreSpd;
    opts.mp2_f12.slater_beta = 1.0;

    ::unsetenv("GQC_F12_DISABLE_CCSD_FP32");
    const auto u_fp32 = compute_molecular_df_ccsd_f12b_cuda_device(obs, cabs, aux, opts, 0);
    ::setenv("GQC_F12_DISABLE_CCSD_FP32", "1", 1);
    const auto u_fp64 = compute_molecular_df_ccsd_f12b_cuda_device(obs, cabs, aux, opts, 0);
    ::unsetenv("GQC_F12_DISABLE_CCSD_FP32");

    require(u_fp32.n_vir_alpha >= 32 && u_fp32.n_vir_beta >= 32 && molecule::ao_count(aux) >= 48,
            "UHF FP32 test n_vir/n_aux contract");
    const double de = std::abs(u_fp32.total_energy - u_fp64.total_energy);
    const double de_cc = std::abs(u_fp32.delta_ccsd_f12b_energy - u_fp64.delta_ccsd_f12b_energy);
    const double de_t = std::abs(u_fp32.triples_energy - u_fp64.triples_energy);
    require(de < 1.0e-10 && de_cc < 1.0e-10 && de_t < 1.0e-10,
            "UHF FP32 warm-start vs pure FP64 energy mismatch: de=" + std::to_string(de));
    require_vec_near(u_fp32.total_forces, u_fp64.total_forces, 1.0e-9,
                     "UHF FP32 warm-start vs pure FP64 total_forces parity");
    require_vec_near(u_fp32.delta_ccsd_f12b_forces, u_fp64.delta_ccsd_f12b_forces, 1.0e-9,
                     "UHF FP32 warm-start vs pure FP64 delta_ccsd_f12b_forces parity");
  }

  // 2d. Triplet UHF CH2 (m=3, oa=4, ob=2, va>=32, vb>=32, n_aux>=48): exercises asymmetric aa/bb/ab
  // zero-transpose batched ladders (primal + Lambda VJP) and anchored FP32-delta vs pure FP64 E+F.
  {
    auto mk_ch2 = []() {
      core::System s{};
      s.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
      s.charge = 0;
      s.multiplicity = 3;
      s.atoms = {
          {6, {0.0, 0.0, 0.0}},
          {1, {1.88, 0.0, 0.79}},
          {1, {-1.88, 0.0, 0.79}},
      };
      return s;
    };
    auto add_s = [](core::System& s, std::size_t a, int l, double e) {
      core::Shell sh{};
      sh.atom_index = a;
      sh.angular_momentum = l;
      sh.primitives.push_back(core::Primitive{e, 1.0});
      s.shells.push_back(std::move(sh));
    };
    core::System obs = mk_ch2();
    core::System cabs = mk_ch2();
    core::System aux = mk_ch2();
    for (double e : {80.0, 14.0, 3.2, 0.85, 0.22}) add_s(obs, 0, 0, e);
    for (double e : {9.5, 2.3, 0.60, 0.16}) add_s(obs, 0, 1, e);
    for (double e : {1.6, 0.45}) add_s(obs, 0, 2, e);
    add_s(cabs, 0, 2, 0.90);
    add_s(cabs, 0, 3, 0.80);
    for (double e : {45.0, 12.0, 3.2, 0.85, 0.25}) add_s(aux, 0, 0, e);
    for (double e : {14.0, 3.8, 1.1, 0.32}) add_s(aux, 0, 1, e);
    for (double e : {4.5, 1.3, 0.40}) add_s(aux, 0, 2, e);
    for (double e : {2.4, 0.75}) add_s(aux, 0, 3, e);
    for (std::size_t h : {std::size_t{1}, std::size_t{2}}) {
      for (double e : {13.0, 2.8, 0.65, 0.18}) add_s(obs, h, 0, e);
      for (double e : {1.5, 0.42}) add_s(obs, h, 1, e);
      add_s(cabs, h, 2, 0.95);
      for (double e : {8.0, 2.1, 0.52}) add_s(aux, h, 0, e);
      for (double e : {3.0, 0.85}) add_s(aux, h, 1, e);
      add_s(aux, h, 2, 1.25);
    }
    std::string detail;
    require(molecule::validate_and_normalize(obs, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate triplet CH2 obs: " + detail);
    require(molecule::validate_and_normalize(cabs, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate triplet CH2 cabs: " + detail);
    require(molecule::validate_and_normalize(aux, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate triplet CH2 aux: " + detail);

    MolecularDfCcsdF12Options opts{};
    opts.mp2_f12.compute_forces = true;
    opts.enable_f12 = true;
    opts.triples_model = F12TriplesModel::ConventionalT;
    opts.mp2_f12.frozen_core_policy = F12FrozenCorePolicy::ValenceFrozenCoreSpd;
    opts.mp2_f12.slater_beta = 1.0;

    ::unsetenv("GQC_F12_DISABLE_CCSD_FP32");
    const auto t_fp32 = compute_molecular_df_ccsd_f12b_cuda_device(obs, cabs, aux, opts, 0);
    ::setenv("GQC_F12_DISABLE_CCSD_FP32", "1", 1);
    const auto t_fp64 = compute_molecular_df_ccsd_f12b_cuda_device(obs, cabs, aux, opts, 0);
    ::unsetenv("GQC_F12_DISABLE_CCSD_FP32");

    require(t_fp32.n_occ_alpha != t_fp32.n_occ_beta && t_fp32.n_vir_alpha >= 32 &&
                t_fp32.n_vir_beta >= 32 && molecule::ao_count(aux) >= 48,
            "Triplet CH2 UHF anchored-delta test contract");
    const double de = std::abs(t_fp32.total_energy - t_fp64.total_energy);
    const double de_cc = std::abs(t_fp32.delta_ccsd_f12b_energy - t_fp64.delta_ccsd_f12b_energy);
    const double de_t = std::abs(t_fp32.triples_energy - t_fp64.triples_energy);
    require(
        de < 1.0e-10 && de_cc < 1.0e-10 && de_t < 1.0e-10,
        "Triplet CH2 UHF anchored-delta vs pure FP64 energy mismatch: de=" + std::to_string(de));
    require_vec_near(t_fp32.total_forces, t_fp64.total_forces, 1.0e-9,
                     "Triplet CH2 UHF anchored-delta vs pure FP64 total_forces parity");
    require_vec_near(t_fp32.delta_ccsd_f12b_forces, t_fp64.delta_ccsd_f12b_forces, 1.0e-9,
                     "Triplet CH2 UHF anchored-delta vs pure FP64 delta_ccsd_f12b_forces parity");
  }

  // 2c. Linear z-axis H2 (exact pi_x/pi_y virtual degeneracy, n_vir=35 >= 32, n_aux=60 >= 48):
  // verifies unfused component forces + FP32 warm-start never trip the degenerate-orbital guard.
  {
    auto mk_h2 = [](bool aux_sys) {
      core::System s{};
      s.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
      s.charge = 0;
      s.multiplicity = 1;
      s.atoms = {
          {1, {0.0, 0.0, 0.0}},
          {1, {0.0, 0.0, 1.4}},
      };
      (void)aux_sys;
      return s;
    };
    auto add_s = [](core::System& s, std::size_t a, int l, double e) {
      core::Shell sh{};
      sh.atom_index = a;
      sh.angular_momentum = l;
      sh.primitives.push_back(core::Primitive{e, 1.0});
      s.shells.push_back(std::move(sh));
    };
    core::System obs = mk_h2(false);
    core::System cabs = mk_h2(true);
    core::System aux = mk_h2(true);
    for (std::size_t h : {std::size_t{0}, std::size_t{1}}) {
      for (double e : {13.0, 3.1, 0.85, 0.22}) add_s(obs, h, 0, e);
      for (double e : {3.2, 0.95, 0.28}) add_s(obs, h, 1, e);
      add_s(obs, h, 2, 1.10);
      add_s(cabs, h, 1, 1.65);
      add_s(cabs, h, 2, 0.75);
      for (double e : {16.0, 4.2, 1.2, 0.35}) add_s(aux, h, 0, e);
      for (double e : {6.0, 1.8, 0.50}) add_s(aux, h, 1, e);
      for (double e : {3.0, 0.85}) add_s(aux, h, 2, e);
      add_s(aux, h, 3, 1.20);
    }
    std::string detail;
    require(molecule::validate_and_normalize(obs, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate linear H2 obs: " + detail);
    require(molecule::validate_and_normalize(cabs, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate linear H2 cabs: " + detail);
    require(molecule::validate_and_normalize(aux, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate linear H2 aux: " + detail);

    MolecularDfCcsdF12Options opts{};
    opts.mp2_f12.compute_forces = true;
    opts.enable_f12 = true;
    opts.triples_model = F12TriplesModel::None;
    opts.mp2_f12.slater_beta = 1.0;

    ::unsetenv("GQC_F12_DISABLE_CCSD_FP32");
    const auto h_fp32 = compute_molecular_df_ccsd_f12b_cuda_device(obs, cabs, aux, opts, 0);
    ::setenv("GQC_F12_DISABLE_CCSD_FP32", "1", 1);
    const auto h_fp64 = compute_molecular_df_ccsd_f12b_cuda_device(obs, cabs, aux, opts, 0);
    ::unsetenv("GQC_F12_DISABLE_CCSD_FP32");

    require(h_fp32.n_vir >= 32 && molecule::ao_count(aux) >= 48,
            "Linear H2 FP32 test n_vir/n_aux contract");
    require(std::abs(h_fp32.total_energy - h_fp64.total_energy) < 1.0e-10,
            "Linear H2 FP32 vs FP64 energy parity");
    require_vec_near(h_fp32.total_forces, h_fp64.total_forces, 1.0e-9,
                     "Linear H2 FP32 vs FP64 total_forces parity");
    require_vec_near(h_fp32.delta_ccsd_f12b_forces, h_fp64.delta_ccsd_f12b_forces, 1.0e-9,
                     "Linear H2 FP32 vs FP64 delta_ccsd_f12b_forces parity");
  }
  std::cout << "[PASS] Opt 7 UhfOrbitalHessianCuda (<1e-12) + RHF/UHF/linear-H2 (n_vir>=32, "
               "n_aux>=48) FP32 warm-start vs pure FP64 E+F parity (<1e-10 Eh, <1e-9 Eh/bohr)\n";
}

void test_cuda_ill_conditioned_cabs_fock_symmetry_and_forces() {
  auto max_skew = [](const std::vector<double>& mat, std::size_t n) {
    double mx = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = i + 1; j < n; ++j) {
        mx = std::max(mx, std::abs(mat[i * n + j] - mat[j * n + i]));
      }
    }
    return mx;
  };
  auto build_ill_cond_n2 = [](int charge, int mult, double z_shift) {
    auto mk = [&](bool is_aux) {
      core::System s{};
      s.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
      s.charge = is_aux ? 0 : charge;
      s.multiplicity = is_aux ? 1 : mult;
      s.atoms = {
          {7, {0.0, 0.0, -1.04}},
          {7, {0.0, 0.0, 1.04 + z_shift}},
      };
      return s;
    };
    auto add_s = [](core::System& s, std::size_t a, int l, double e) {
      core::Shell sh{};
      sh.atom_index = a;
      sh.angular_momentum = l;
      sh.primitives.push_back(core::Primitive{e, 1.0});
      s.shells.push_back(std::move(sh));
    };
    core::System obs = mk(false);
    core::System cabs = mk(true);
    core::System aux = mk(true);
    for (std::size_t a : {std::size_t{0}, std::size_t{1}}) {
      for (double e : {85.0, 16.0, 3.6, 0.92, 0.28}) add_s(obs, a, 0, e);
      for (double e : {11.0, 2.6, 0.72, 0.21}) add_s(obs, a, 1, e);
      add_s(obs, a, 2, 1.05);
      // Near-duplicate diffuse s/p shells in CABS force lambda_min(S_perp) ~ 1e-6 and
      // ||C_RI|| ~ 1000 >> 100 while keeping kept CABS modes strictly above
      // cabs_eigenvalue_threshold=1e-8.
      add_s(cabs, a, 0, 0.2825);
      add_s(cabs, a, 1, 0.2120);
      add_s(cabs, a, 2, 0.45);
      for (double e : {95.0, 22.0, 5.5, 1.5, 0.42}) add_s(aux, a, 0, e);
      for (double e : {24.0, 6.2, 1.7, 0.48}) add_s(aux, a, 1, e);
      for (double e : {7.0, 2.0, 0.55}) add_s(aux, a, 2, e);
      add_s(aux, a, 3, 1.35);
    }
    std::string detail;
    require(molecule::validate_and_normalize(obs, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate ill-cond N2 obs: " + detail);
    require(molecule::validate_and_normalize(cabs, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate ill-cond N2 cabs: " + detail);
    require(molecule::validate_and_normalize(aux, detail, 6) == GENERATIVEQC_STATUS_SUCCESS,
            "validate ill-cond N2 aux: " + detail);
    return std::make_tuple(std::move(obs), std::move(cabs), std::move(aux));
  };

  // 1. RHF N2 ill-conditioned C_RI: H_RI / K_RI / F_RI symmetry < 1e-12 Eh + CPU/CUDA & RichFD E+F.
  {
    auto [obs, cabs, aux] = build_ill_cond_n2(0, 1, 0.0);
    MolecularDfMp2F12Options opts{};
    opts.compute_forces = true;
    opts.slater_beta = 1.0;
    opts.scf_energy_tolerance = 1.0e-13;
    opts.scf_density_tolerance = 1.0e-11;

    const auto sess =
        MolecularF12ForceSession::prepare(obs, cabs, aux, false, opts, false, true, 0);
    const auto& st = sess.state();
    double max_col = 0.0;
    const std::size_t n_ri_ao = sess.n_ri_ao();
    const std::size_t n_ri = st.n_ri;
    require(sess.c_ri().size() == n_ri_ao * n_ri, "expected retained c_ri for ill-cond CABS test");
    for (std::size_t p = 0; p < n_ri; ++p) {
      double s2 = 0.0;
      for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
        const double v = sess.c_ri()[mu * n_ri + p];
        s2 += v * v;
      }
      max_col = std::max(max_col, std::sqrt(s2));
    }
    require(max_col > 1.0e2, "ill-conditioned RHF CABS test must trigger ||C_RI|| > 100 (got " +
                                 std::to_string(max_col) + ")");
    const double sk_h = max_skew(st.hcore_ri, n_ri);
    const double sk_k = max_skew(st.exchange_ri, n_ri);
    const double sk_f = max_skew(st.fock_ri, n_ri);
    require(sk_h < 1.0e-12 && sk_k < 1.0e-12 && sk_f < 1.0e-12,
            "RHF ill-conditioned C_RI symmetry failed: skew(H)=" + std::to_string(sk_h) +
                " skew(K)=" + std::to_string(sk_k) + " skew(F)=" + std::to_string(sk_f));

    const auto r_gpu = compute_molecular_df_mp2_f12_cuda_device(obs, cabs, aux, 0, opts);
    const auto r_cpu = compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, opts);
    require(std::abs(r_gpu.total_energy - r_cpu.total_energy) < 1.0e-10,
            "RHF ill-cond C_RI CUDA vs CPU energy mismatch");
    require_vec_near(r_gpu.total_forces, r_cpu.total_forces, 1.0e-9,
                     "RHF ill-cond C_RI CUDA vs CPU total_forces mismatch");

    // Two-step Richardson FD on atom 1 z-coordinate (coord 5)
    opts.compute_forces = false;
    auto eval_res = [&](double dz) {
      auto [o2, c2, a2] = build_ill_cond_n2(0, 1, dz);
      return compute_molecular_df_mp2_f12_cuda_device(o2, c2, a2, 0, opts);
    };
    const double h1 = 2.0e-3, h2 = 1.0e-3;
    const auto rp1 = eval_res(h1), rm1 = eval_res(-h1);
    const auto rp2 = eval_res(h2), rm2 = eval_res(-h2);
    auto rich_of = [&](auto get_e) {
      const double f1 = -(get_e(rp1) - get_e(rm1)) / (2.0 * h1);
      const double f2 = -(get_e(rp2) - get_e(rm2)) / (2.0 * h2);
      return (4.0 * f2 - f1) / 3.0;
    };
    const double rich = rich_of([](const auto& r) { return r.total_energy; });
    const double fd_err = std::abs(r_gpu.total_forces[5] - rich);
    const double e_hf =
        std::abs(r_gpu.hf_forces[5] - rich_of([](const auto& r) { return r.hf_energy; }));
    const double e_cabs = std::abs(r_gpu.cabs_singles_forces[5] -
                                   rich_of([](const auto& r) { return r.cabs_singles_energy; }));
    const double e_mp2 = std::abs(r_gpu.mp2_ordinary_forces[5] -
                                  rich_of([](const auto& r) { return r.mp2_ordinary_energy; }));
    const double e_f12 = std::abs(r_gpu.f12_correction_forces[5] -
                                  rich_of([](const auto& r) { return r.f12_correction_energy; }));
    char fd_msg[320];
    std::snprintf(fd_msg, sizeof(fd_msg),
                  "RHF ill-cond C_RI RichFD mismatch: err=%.3e (hf=%.2e cabs=%.2e mp2=%.2e "
                  "f12=%.2e max_col=%.1f)",
                  fd_err, e_hf, e_cabs, e_mp2, e_f12, max_col);
    require(fd_err < 1.0e-8, fd_msg);
  }

  // 2. UHF N2+ ill-conditioned C_RI: alpha/beta H_RI / K_RI / F_RI symmetry < 1e-12 Eh + RichFD.
  {
    auto [obs, cabs, aux] = build_ill_cond_n2(1, 2, 0.0);
    MolecularDfMp2F12Options opts{};
    opts.compute_forces = true;
    opts.slater_beta = 1.0;
    opts.scf_energy_tolerance = 1.0e-13;
    opts.scf_density_tolerance = 1.0e-11;

    const auto sess = MolecularUhfF12ForceSession::prepare(obs, cabs, aux, false, opts, 0, false);
    const auto& st = sess.state();
    const std::size_t n_ri = st.n_ri;
    const double sk_ha = max_skew(st.hcore_ri_alpha, n_ri);
    const double sk_hb = max_skew(st.hcore_ri_beta, n_ri);
    const double sk_ka = max_skew(st.exchange_ri_alpha, n_ri);
    const double sk_kb = max_skew(st.exchange_ri_beta, n_ri);
    const double sk_fa = max_skew(st.fock_ri_alpha, n_ri);
    const double sk_fb = max_skew(st.fock_ri_beta, n_ri);
    require(sk_ha < 1.0e-12 && sk_hb < 1.0e-12 && sk_ka < 1.0e-12 && sk_kb < 1.0e-12 &&
                sk_fa < 1.0e-12 && sk_fb < 1.0e-12,
            "UHF ill-conditioned C_RI symmetry failed: sk_fa=" + std::to_string(sk_fa) +
                " sk_fb=" + std::to_string(sk_fb));

    const auto u_gpu = compute_molecular_df_mp2_f12_cuda_device(obs, cabs, aux, 0, opts);
    const auto u_cpu = compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, opts);
    require(std::abs(u_gpu.total_energy - u_cpu.total_energy) < 1.0e-10,
            "UHF ill-cond C_RI CUDA vs CPU energy mismatch");
    require_vec_near(u_gpu.total_forces, u_cpu.total_forces, 1.0e-9,
                     "UHF ill-cond C_RI CUDA vs CPU total_forces mismatch");

    opts.compute_forces = false;
    auto eval_e = [&](double dz) {
      auto [o2, c2, a2] = build_ill_cond_n2(1, 2, dz);
      return compute_molecular_df_mp2_f12_cuda_device(o2, c2, a2, 0, opts).total_energy;
    };
    const double h1 = 2.0e-3, h2 = 1.0e-3;
    const double fd1 = -(eval_e(h1) - eval_e(-h1)) / (2.0 * h1);
    const double fd2 = -(eval_e(h2) - eval_e(-h2)) / (2.0 * h2);
    const double rich = (4.0 * fd2 - fd1) / 3.0;
    const double fd_err = std::abs(u_gpu.total_forces[5] - rich);
    char fd_msg[256];
    std::snprintf(fd_msg, sizeof(fd_msg),
                  "UHF ill-cond C_RI RichFD mismatch: err=%.3e (an=%.12f fd1=%.12f fd2=%.12f "
                  "rich=%.12f)",
                  fd_err, u_gpu.total_forces[5], fd1, fd2, rich);
    require(fd_err < 1.0e-8, fd_msg);
  }
  std::cout << "[PASS] Ill-conditioned C_RI (||C_RI|| > 100) RHF & UHF H_RI/K_RI/F_RI symmetry "
               "(<1e-12 Eh), CUDA/CPU parity, & Richardson FD (<1e-8 Eh/bohr)\n";
}
#endif

}  // namespace

int main() {
  try {
    test_versioned_c_abi(GENERATIVEQC_BACKEND_CPU_REFERENCE);
    test_stage1_correctness_suite(false);
#if GENERATIVEQC_HAS_CUDA
    if (has_usable_cuda_device()) {
      test_cuda_df_i_shell_parity();
      test_cuda_df_i_shell_integrals_parity();
      test_cuda_opt4_ecp_and_orbital_hessian_parity();
      test_cuda_opt7_uhf_hessian_and_fp32_parity();
      test_cuda_ill_conditioned_cabs_fock_symmetry_and_forces();
      test_stage1_correctness_suite(true);
      test_cuda_mp2_f12_rhf_and_uhf();
      test_cuda_delta_cv_and_sr_uhf_and_rhf();
      test_cuda_focal_driver();
      test_versioned_c_abi(GENERATIVEQC_BACKEND_CUDA);
    } else {
      std::cout << "[SKIP] CUDA subtests (no usable CUDA device on host)\n";
    }
#endif
    std::cout << "All #3588 Part 5 (versioned C ABI & CUDA execution/reporting) tests passed!\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
