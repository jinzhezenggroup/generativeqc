#include "f12/generated_df_auxiliary_i_geminal_cuda.cuh"

#define GQC_DF_I_OPERATOR_GEMINAL 1
namespace df_poly = generativeqc::scf::generated_f12_df_auxiliary_i_derivatives;

#include "integrals/df_i_shell_adapter.cuh"

namespace generativeqc::integrals {

DensityFittingIntegralData build_f12_density_fitting_integrals_cuda(
    int device_id, const core::System& orbital_system, const core::System& auxiliary_system,
    GeminalProduct op, const FittedSlater& fit, bool compute_metric, bool compute_three_center) {
  return execute_forward_impl(device_id, orbital_system, auxiliary_system, static_cast<int>(op),
                              fit, compute_metric, compute_three_center);
}

std::vector<double> contract_weighted_f12_density_fitting_derivative_cuda(
    int device_id, const core::System& orbital_system, const core::System& auxiliary_system,
    GeminalProduct op, const FittedSlater& fit, std::span<const double> metric_weights,
    std::span<const double> three_center_weights) {
  return execute_weighted_impl(device_id, orbital_system, auxiliary_system, static_cast<int>(op),
                               fit, metric_weights, three_center_weights);
}

}  // namespace generativeqc::integrals
