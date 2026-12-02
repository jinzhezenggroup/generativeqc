#include <array>
#include <stdexcept>

#include "api/ks_cuda_host_budget.hpp"
#include "dft/r2scan_rvv10_model.hpp"
#include "methods/dft_method_preparation.hpp"

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct Fixture {
  generativeqc_method_descriptor descriptor{};
  generativeqc::methods::detail::NativeKsExecutionPlan plan{};
  generativeqc::scf::ScfOptions options{};

  Fixture() {
    using namespace generativeqc;
    descriptor.method = GENERATIVEQC_METHOD_LDA_RKS;
    plan.spin_channels = 1;
    plan.semilocal_family = dft::SemilocalFamily::Lda;
    plan.compiler_resolved = true;
    options.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CUDA;
    options.precision_mode = GENERATIVEQC_PRECISION_FP64;
    options.xc_execution_schedule = scf::ScfOptions::XcExecutionSchedule::DeviceFused;
    scf::ResolvedFockBuild strategy{};
    strategy.backend = scf::FockBackend::Cuda;
    strategy.spec.spin = scf::FockSpin::Restricted;
    strategy.spec.derivative_order = 0;
    strategy.spec.coulomb = {true, 1.0, scf::FockOperator::FullRange, 0.0,
                             scf::FockApproximation::DensityFitted};
    strategy.spec.exchange.present = false;
    options.resolved_fock_build = strategy;
  }

  bool eligible() const {
    return generativeqc::methods::detail::cuda_ks_fitted_host_eligible(descriptor, plan, options);
  }
};

void test_exact_tuple() {
  using namespace generativeqc;
  Fixture fixture;
  require(fixture.eligible(), "strict fitted LDA-RKS tuple was not admitted");
  fixture.descriptor.method = GENERATIVEQC_METHOD_PBE_RKS;
  fixture.plan.semilocal_family = dft::SemilocalFamily::Pbe;
  require(fixture.eligible(), "strict fitted PBE-RKS tuple was not admitted");

  fixture.descriptor.method = GENERATIVEQC_METHOD_LDA_UKS;
  fixture.plan.spin_channels = 2;
  fixture.plan.semilocal_family = dft::SemilocalFamily::Lda;
  fixture.options.resolved_fock_build->spec.spin = scf::FockSpin::Unrestricted;
  require(fixture.eligible(), "strict fitted LDA-UKS tuple was not admitted");

  fixture.descriptor.method = GENERATIVEQC_METHOD_PBE_UKS;
  fixture.plan.semilocal_family = dft::SemilocalFamily::Pbe;
  require(fixture.eligible(), "strict fitted PBE-UKS tuple was not admitted");

  fixture.descriptor.method = GENERATIVEQC_METHOD_R2SCAN_RKS;
  fixture.plan.spin_channels = 1;
  fixture.plan.semilocal_family = dft::SemilocalFamily::R2scan;
  fixture.options.resolved_fock_build->spec.spin = scf::FockSpin::Restricted;
  require(fixture.eligible(), "strict fitted r2SCAN-RKS tuple was not admitted");

  fixture.descriptor.method = GENERATIVEQC_METHOD_R2SCAN_UKS;
  fixture.plan.spin_channels = 2;
  fixture.options.resolved_fock_build->spec.spin = scf::FockSpin::Unrestricted;
  require(fixture.eligible(), "strict fitted r2SCAN-UKS tuple was not admitted");

  // Canonical r2SCAN+rVV10 (DF-J) requires the linked CUDA variational r2SCAN
  // domain; explicit restricted Huckel cold guess is admitted on fitted RKS.
  {
    Fixture rvv10;
    rvv10.descriptor.method = GENERATIVEQC_METHOD_PBE_RKS;
    rvv10.plan.semilocal_family = dft::SemilocalFamily::R2scan;
    rvv10.plan.nonlocal_correlation = true;
    rvv10.plan.nonlocal_parameters = dft::nlc::kR2scanRvv10;
    require(rvv10.eligible() == dft::kCudaR2scanVariational,
            "canonical fitted r2SCAN+rVV10 RKS admission mismatch");

    Fixture pbe_huckel;
    pbe_huckel.descriptor.method = GENERATIVEQC_METHOD_PBE_RKS;
    pbe_huckel.plan.semilocal_family = dft::SemilocalFamily::Pbe;
    generativeqc_initial_guess_options seed{};
    seed.kind = GENERATIVEQC_INITIAL_GUESS_HUCKEL;
    pbe_huckel.descriptor.initial_guess = &seed;
    scf::initial_guess::PreliminaryOptions huckel{};
    huckel.kind = scf::initial_guess::PreliminaryKind::Huckel;
    pbe_huckel.options.preliminary_guess = huckel;
    require(pbe_huckel.eligible(), "fitted restricted Huckel cold guess was not admitted");
  }

  // Canonical WB97M-V and range-separated PBE (radial DF).
  {
    Fixture wb97;
    wb97.descriptor.method = GENERATIVEQC_METHOD_PBE_RKS;
    wb97.plan.semilocal_family = dft::SemilocalFamily::Wb97mv;
    wb97.plan.range_exchange = true;
    wb97.plan.nonlocal_correlation = true;
    wb97.plan.short_range_exchange = 0.15;
    wb97.plan.long_range_exchange = 1.0;
    wb97.plan.range_omega = 0.3;
    wb97.options.resolved_fock_build->spec.exchange = {true, -0.075, scf::FockOperator::FullRange,
                                                       0.0, scf::FockApproximation::DensityFitted};
    require(wb97.eligible(), "canonical fitted WB97M-V RKS was not admitted");

    Fixture range_pbe;
    range_pbe.descriptor.method = GENERATIVEQC_METHOD_PBE_UKS;
    range_pbe.plan.spin_channels = 2;
    range_pbe.plan.semilocal_family = dft::SemilocalFamily::Pbe;
    range_pbe.plan.range_exchange = true;
    range_pbe.plan.short_range_exchange = 0.0;
    range_pbe.plan.long_range_exchange = 1.0;
    range_pbe.plan.range_omega = 0.3;
    range_pbe.options.resolved_fock_build->spec.spin = scf::FockSpin::Unrestricted;
    require(range_pbe.eligible(), "canonical fitted range-PBE UKS was not admitted");
  }
}

void test_fail_closed_variants() {
  using namespace generativeqc;
  {
    Fixture fixture;
    fixture.descriptor.method = GENERATIVEQC_METHOD_LDA_UKS;
    require(!fixture.eligible(), "mismatched spin carrier/plan tuple was admitted");
  }
  {
    Fixture fixture;
    fixture.descriptor.method = GENERATIVEQC_METHOD_PBE_RKS;
    require(!fixture.eligible(), "noncanonical fitted semilocal family was admitted");
  }
  {
    Fixture fixture;
    fixture.descriptor.method = GENERATIVEQC_METHOD_PBE_RKS;
    fixture.plan.semilocal_family = dft::SemilocalFamily::Pbe;
    fixture.options.semilocal_exchange_scale = 0.75;
    require(!fixture.eligible(), "scaled fitted PBE tuple was admitted");
  }
  {
    Fixture fixture;
    fixture.options.precision_mode = GENERATIVEQC_PRECISION_AUTO;
    require(!fixture.eligible(), "non-FP64 fitted tuple was admitted");
  }
  {
    Fixture fixture;
    fixture.options.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
    require(!fixture.eligible(), "Direct tuple entered fitted admission");
  }
  {
    Fixture fixture;
    fixture.options.preliminary_guess.emplace();
    require(!fixture.eligible(), "preliminary-guess tuple was admitted");
  }
  {
    Fixture fixture;
    generativeqc_initial_guess_options seed{};
    fixture.descriptor.initial_guess = &seed;
    require(!fixture.eligible(), "explicit seed tuple was admitted");
  }
  {
    Fixture fixture;
    fixture.options.incremental_direct_jk_auto = true;
    require(!fixture.eligible(), "automatic-incremental tuple was admitted");
  }
  {
    Fixture fixture;
    fixture.plan.dispersion.kind = 3;
    require(!fixture.eligible(), "dispersion-corrected tuple was admitted");
  }
  {
    Fixture fixture;
    fixture.plan.nonlocal_correlation = true;
    require(!fixture.eligible(), "nonlocal-correlation tuple was admitted");
  }
  {
    Fixture fixture;
    fixture.options.xc_execution_schedule = scf::ScfOptions::XcExecutionSchedule::HostUnfused;
    require(!fixture.eligible(), "host-unfused tuple was admitted");
  }
  {
    Fixture fixture;
    fixture.options.resolved_fock_build->spec.exchange.present = true;
    require(!fixture.eligible(), "fitted-exchange tuple was admitted");
  }
  {
    Fixture fixture;
    fixture.options.resolved_fock_build->spec.coulomb.approximation = scf::FockApproximation::Exact;
    require(!fixture.eligible(), "Direct Coulomb tuple entered fitted admission");
  }
  {
    Fixture fixture;
    generativeqc_initial_guess_options seed{};
    seed.kind = GENERATIVEQC_INITIAL_GUESS_MINAO;
    fixture.descriptor.initial_guess = &seed;
    scf::initial_guess::PreliminaryOptions minao{};
    minao.kind = scf::initial_guess::PreliminaryKind::Minao;
    fixture.options.preliminary_guess = minao;
    require(!fixture.eligible(), "exact-only MINAO guess entered fitted admission");
  }
  {
    Fixture fixture;
    fixture.descriptor.method = GENERATIVEQC_METHOD_LDA_UKS;
    fixture.plan.spin_channels = 2;
    fixture.options.resolved_fock_build->spec.spin = scf::FockSpin::Unrestricted;
    generativeqc_initial_guess_options seed{};
    seed.kind = GENERATIVEQC_INITIAL_GUESS_HUCKEL;
    fixture.descriptor.initial_guess = &seed;
    scf::initial_guess::PreliminaryOptions huckel{};
    huckel.kind = scf::initial_guess::PreliminaryKind::Huckel;
    fixture.options.preliminary_guess = huckel;
    require(!fixture.eligible(), "unrestricted Huckel guess entered fitted admission");
  }
}

void require_direct_host_admission(const generativeqc_method_descriptor& descriptor,
                                   bool automatic_incremental) {
  using namespace generativeqc;

  methods::detail::NativeKsExecutionPlan plan;
  const auto options = methods::detail::dft_options(descriptor, GENERATIVEQC_BACKEND_CUDA, plan);
  require(options.incremental_direct_jk_auto == automatic_incremental,
          "Direct method resolved a different automatic incremental J/K policy");

  api::CudaKsHostInventory inventory(descriptor, false);
}

// Auto-incremental Direct owners remain admissible; the fitted semilocal
// lease is the narrower scope that cannot account for their extra storage.
void test_direct_host_admission_keeps_automatic_incremental_owners() {
  using namespace generativeqc;

  generativeqc_method_descriptor direct_lda{};
  direct_lda.struct_size = sizeof(direct_lda);
  direct_lda.abi_version = GENERATIVEQC_ABI_VERSION;
  direct_lda.method = GENERATIVEQC_METHOD_LDA_RKS;
  require_direct_host_admission(direct_lda, false);

  generativeqc_method_descriptor direct_pbe{};
  direct_pbe.struct_size = sizeof(direct_pbe);
  direct_pbe.abi_version = GENERATIVEQC_ABI_VERSION;
  direct_pbe.method = GENERATIVEQC_METHOD_PBE_RKS;
  require_direct_host_admission(direct_pbe, true);
}

void test_direct_host_admission_includes_exact_pbe0_rks() {
  using namespace generativeqc;
  const std::array<generativeqc_ks_semilocal_component, 2> components{
      {{"GGA_X_PBE", 0.75}, {"GGA_C_PBE", 1.0}}};
  const generativeqc_ks_exchange_term exchange{GENERATIVEQC_KS_EXCHANGE_FULL_RANGE, 0.25, 0.0,
                                               -0.125};
  generativeqc_ks_options pbe0{};
  pbe0.struct_size = sizeof(pbe0);
  pbe0.abi_version = GENERATIVEQC_ABI_VERSION;
  pbe0.scf_domain = "semilocal-scaled-v1/pbe-spin-c2-1e-18";
  pbe0.grid_version = 1;
  pbe0.radial_points = 24;
  pbe0.angular_polar = 12;
  pbe0.angular_azimuth = 24;
  pbe0.partition_iterations = 3;
  pbe0.coincident_tolerance = 1e-12;
  pbe0.tile_points = 257;
  pbe0.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED;
  pbe0.spin_channels = 1;
  pbe0.semilocal_components = components.data();
  pbe0.semilocal_component_count = components.size();
  pbe0.exchange_terms = &exchange;
  pbe0.exchange_term_count = 1;
  generativeqc_method_descriptor direct_pbe0{};
  direct_pbe0.struct_size = sizeof(direct_pbe0);
  direct_pbe0.abi_version = GENERATIVEQC_ABI_VERSION;
  direct_pbe0.method = GENERATIVEQC_METHOD_PBE_RKS;
  direct_pbe0.ks_options = &pbe0;
  // The admitted exact PBE0 RKS composition now shares the Direct lease.
  api::CudaKsHostInventory inventory(direct_pbe0, false);

  generativeqc_method_descriptor direct_r2scan{};
  direct_r2scan.struct_size = sizeof(direct_r2scan);
  direct_r2scan.abi_version = GENERATIVEQC_ABI_VERSION;
  direct_r2scan.method = GENERATIVEQC_METHOD_R2SCAN_RKS;
  api::CudaKsHostInventory r2scan_inventory(direct_r2scan, false);

  generativeqc_initial_guess_options huckel{};
  huckel.struct_size = sizeof(huckel);
  huckel.abi_version = GENERATIVEQC_ABI_VERSION;
  huckel.kind = GENERATIVEQC_INITIAL_GUESS_HUCKEL;
  direct_r2scan.initial_guess = &huckel;
  api::CudaKsHostInventory r2scan_huckel(direct_r2scan, false);

  generativeqc_initial_guess_options minao{};
  minao.struct_size = sizeof(minao);
  minao.abi_version = GENERATIVEQC_ABI_VERSION;
  minao.kind = GENERATIVEQC_INITIAL_GUESS_MINAO;
  direct_r2scan.initial_guess = &minao;
  api::CudaKsHostInventory r2scan_minao(direct_r2scan, false);
}

}  // namespace

int main() {
  test_exact_tuple();
  test_fail_closed_variants();
  test_direct_host_admission_keeps_automatic_incremental_owners();
  test_direct_host_admission_includes_exact_pbe0_rks();
}
