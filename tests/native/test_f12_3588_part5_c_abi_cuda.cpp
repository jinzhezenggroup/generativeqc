#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "generativeqc/f12.h"
#include "generativeqc/generativeqc.h"
#include "integrals/df_f12_cuda.hpp"
#include "integrals/f12_geminal.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_corrections.hpp"
#include "posthf/f12_focal.hpp"
#include "posthf/f12_molecular.hpp"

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

  // 3b-i. Energy-only full layered focal on CUDA: pure CUDA across every component!
  req.compute_forces = false;
  const auto cpu_full_e = execute_f12_focal_cpu(req);
  const auto gpu_full_e = execute_f12_focal_cuda_device(req, 0);
  require_near(gpu_full_e.total_energy, cpu_full_e.total_energy, 1.0e-10,
               "CUDA UHF full focal E-only");
  require(gpu_full_e.execution_backends.overall_backend == core::kCudaBackend,
          "CUDA full layered focal E-only overall_backend must be CUDA");
  require(gpu_full_e.execution_backends.energy_backend == core::kCudaBackend,
          "CUDA full layered focal E-only energy_backend must be CUDA");
  for (const auto& c : gpu_full_e.components) {
    require(c.execution_backends.overall_backend == core::kCudaBackend,
            "E-only component " + c.name + " must execute on CUDA");
  }

  // 3b-ii. Full layered focal E+F on CUDA: every energy stage on CUDA, force pullback HYBRID_CUDA.
  req.compute_forces = true;
  const auto cpu_full = execute_f12_focal_cpu(req);
  const auto gpu_full = execute_f12_focal_cuda_device(req, 0);
  require_near(gpu_full.total_energy, cpu_full.total_energy, 1.0e-10, "CUDA UHF full focal E");
  require_vec_near(gpu_full.total_forces, cpu_full.total_forces, 1.0e-9, "CUDA UHF full focal F");
  require(gpu_full.execution_backends.overall_backend == core::kHybridCudaBackend,
          "CUDA layered focal E+F overall_backend == HYBRID_CUDA");
  require(gpu_full.execution_backends.energy_backend == core::kCudaBackend,
          "CUDA layered focal E+F energy_backend must be CUDA across all components");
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
      require(u_gpu.execution_backends.energy_backend == core::kCudaBackend,
              "CUDA UHF UCCSD-F12b+(T/T+) energy_backend == CUDA");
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

}  // namespace

int main() {
  try {
    test_versioned_c_abi(GENERATIVEQC_BACKEND_CPU_REFERENCE);
#if GENERATIVEQC_HAS_CUDA
    if (has_usable_cuda_device()) {
      test_cuda_df_i_shell_parity();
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
