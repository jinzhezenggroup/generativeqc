#include <array>
#include <stdexcept>

#include "api/ks_cuda_host_budget.hpp"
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
}

}  // namespace

int main() {
  test_exact_tuple();
  test_fail_closed_variants();
  test_direct_host_admission_keeps_automatic_incremental_owners();
  test_direct_host_admission_includes_exact_pbe0_rks();
}
