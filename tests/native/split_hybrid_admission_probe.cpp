// Host-only probe of the actual CUDA descriptor admission, without a GPU or libgenerativeqc.
#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <string>

#include "dft/global_hybrid_fock.hpp"
#include "methods/dft_admission.hpp"

int main() {
  struct Method {
    const char* exchange;
    const char* correlation;
    double exact;
  };
  const std::array<Method, 2> methods{{
      {"HYB_MGGA_X_M06_2X", "MGGA_C_M06_2X", 27.0 / 50.0},
      {"HYB_MGGA_X_MN15", "MGGA_C_MN15", 11.0 / 25.0},
  }};
  for (const auto& method : methods) {
    for (unsigned spin : {1U, 2U}) {
      std::array<generativeqc_ks_semilocal_component, 2> components{{
          {method.exchange, 1.0},
          {method.correlation, 1.0},
      }};
      generativeqc_ks_exchange_term exchange{GENERATIVEQC_KS_EXCHANGE_FULL_RANGE, method.exact, 0.0,
                                             -method.exact / (spin == 1 ? 2.0 : 1.0)};
      generativeqc_ks_options options{};
      options.struct_size = sizeof(options);
      options.abi_version = GENERATIVEQC_ABI_VERSION;
      options.spin_channels = spin;
      options.semilocal_components = components.data();
      options.semilocal_component_count = components.size();
      options.exchange_terms = &exchange;
      options.exchange_term_count = 1;
      options.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED;
      generativeqc_method_descriptor descriptor{};
      descriptor.method = spin == 2 ? GENERATIVEQC_METHOD_PBE_UKS : GENERATIVEQC_METHOD_PBE_RKS;
      descriptor.ks_options = &options;
      descriptor.precision_mode = GENERATIVEQC_PRECISION_FP64;
      descriptor.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
      const auto check = [&](generativeqc_status expected, const char* label,
                             generativeqc_backend backend = GENERATIVEQC_BACKEND_CUDA) {
        std::string detail;
        const auto status = generativeqc::methods::detail::validate_split_hybrid_descriptor(
            descriptor, backend, detail);
        if (status != expected || (status != GENERATIVEQC_STATUS_SUCCESS && detail.empty())) {
          std::cerr << label << ": " << status << " " << detail << '\n';
          return false;
        }
        return true;
      };
      const auto code = generativeqc::dft::generated::split_hybrid_functional_code(
          method.exchange, method.correlation);
      const auto composition = generativeqc::dft::global_hybrid_composition(code);
      const bool qualified_df = generativeqc::dft::cuda_global_hybrid_df_admitted(code);
      if (!composition.present || !composition.fixed_semilocal ||
          composition.exact_exchange != method.exact ||
          composition.semilocal_exchange_scale != 1.0 ||
          composition.semilocal_correlation_scale != 1.0)
        return 1;
      for (const auto j : {generativeqc::scf::FockApproximation::Exact,
                           generativeqc::scf::FockApproximation::DensityFitted}) {
        for (const auto k : {generativeqc::scf::FockApproximation::Exact,
                             generativeqc::scf::FockApproximation::DensityFitted}) {
          generativeqc::scf::FockBuildSpec spec;
          spec.spin = spin == 1 ? generativeqc::scf::FockSpin::Restricted
                                : generativeqc::scf::FockSpin::Unrestricted;
          spec.derivative_order = 0;
          spec.exchange.coefficient = -method.exact / (spin == 1 ? 2.0 : 1.0);
          spec.coulomb.approximation = j;
          spec.exchange.approximation = k;
          const bool admitted =
              j == k && (j == generativeqc::scf::FockApproximation::Exact || qualified_df);
          if (generativeqc::dft::cuda_global_hybrid_jk_match(spec, code, spin, 1.0, 1.0) !=
              admitted) {
            std::cerr << "J/K provider identity disagrees with Libxc hybrid composition\n";
            return 1;
          }
          spec.exchange.coefficient *= 2.0;
          if (generativeqc::dft::cuda_global_hybrid_jk_match(spec, code, spin, 1.0, 1.0)) return 1;
        }
      }
      if (!check(GENERATIVEQC_STATUS_SUCCESS, "canonical")) return 1;
      std::swap(components[0], components[1]);
      if (!check(GENERATIVEQC_STATUS_SUCCESS, "reordered components")) return 1;
      std::swap(components[0], components[1]);
      if (!check(GENERATIVEQC_STATUS_SUCCESS, "CPU FP64 Direct",
                 GENERATIVEQC_BACKEND_CPU_REFERENCE))
        return 1;
      descriptor.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
      if (!check(GENERATIVEQC_STATUS_SUCCESS, "CPU FP64 DF", GENERATIVEQC_BACKEND_CPU_REFERENCE))
        return 1;
      descriptor.precision_mode = GENERATIVEQC_PRECISION_AUTO;
      if (!check(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "CPU AUTO DF",
                 GENERATIVEQC_BACKEND_CPU_REFERENCE))
        return 1;
      descriptor.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
      if (!check(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "CPU AUTO Direct",
                 GENERATIVEQC_BACKEND_CPU_REFERENCE))
        return 1;
      descriptor.precision_mode = GENERATIVEQC_PRECISION_FP64;
      options.exchange_terms = nullptr;
      options.exchange_term_count = 0;
      if (!check(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "missing K")) return 1;
      options.exchange_term_count = 1;
      if (!check(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "null K pointer")) return 1;
      options.exchange_terms = &exchange;
      const auto original_exchange = exchange;
      exchange.coefficient = exchange.fock_coefficient = 0.0;
      if (!check(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "zero K")) return 1;
      exchange = original_exchange;
      exchange.fock_coefficient *= 2.0;
      if (!check(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "spin factor")) return 1;
      exchange = original_exchange;
      exchange.coefficient = std::numeric_limits<double>::quiet_NaN();
      if (!check(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "nonfinite K")) return 1;
      exchange = original_exchange;
      exchange.omega = 0.3;
      if (!check(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "range exchange")) return 1;
      exchange = original_exchange;
      options.has_nonlocal_correlation = 1;
      if (!check(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "extra NLC")) return 1;
      options.has_nonlocal_correlation = 0;
      components[0].coefficient = 0.5;
      if (!check(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "scaled component")) return 1;
      components[0].coefficient = 1.0;
      options.semilocal_range_omega = 0.3;
      if (!check(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "semilocal range")) return 1;
      options.semilocal_range_omega = 0.0;
      options.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_HOST_UNFUSED;
      if (!check(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "host XC")) return 1;
      options.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED;
      descriptor.precision_mode = GENERATIVEQC_PRECISION_AUTO;
      if (!check(GENERATIVEQC_STATUS_SUCCESS, "shared Direct AUTO precision")) return 1;
      descriptor.precision_mode = GENERATIVEQC_PRECISION_FP64;
      descriptor.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CUDA;
      if (!check(qualified_df ? GENERATIVEQC_STATUS_SUCCESS : GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                 "CUDA density fitting"))
        return 1;
      descriptor.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_AUTO;
      if (!check(qualified_df ? GENERATIVEQC_STATUS_SUCCESS : GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                 "automatic CUDA density fitting"))
        return 1;
      descriptor.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
      if (!check(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "CPU fitted provider on CUDA")) return 1;
      descriptor.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CUDA;
      options.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_HOST_UNFUSED;
      if (!check(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "fitted host XC")) return 1;
      options.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED;
      descriptor.precision_mode = GENERATIVEQC_PRECISION_AUTO;
      if (!check(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "fitted mixed precision")) return 1;
      descriptor.precision_mode = GENERATIVEQC_PRECISION_FP64;
      if (qualified_df) {
        exchange.fock_coefficient *= 2.0;
        if (!check(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "fitted wrong K normalization")) return 1;
        exchange = original_exchange;
      }
      descriptor.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
      options.struct_size = 0;
      if (!check(GENERATIVEQC_STATUS_ABI_MISMATCH, "short ABI")) return 1;
    }
  }
  std::cout << "split-hybrid descriptor admission passed\n";
}
