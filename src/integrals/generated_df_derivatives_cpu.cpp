#include "generated_df_derivatives_cpu.hpp"

#include "integrals/generated_df_cpu.hpp"

namespace generativeqc::integrals::generated_df_cpu {
namespace {
scf::generated_df_derivatives::Vec3 derivative_vec(Vec3 v) { return {v.x, v.y, v.z}; }
scf::generated_df_derivatives::Angular derivative_angular(Angular a) { return {a.x, a.y, a.z}; }
Vec3 response_vec(scf::generated_df_derivatives::Vec3 v) { return {v.x, v.y, v.z}; }
Response response(scf::generated_df_derivatives::Response value) {
  return {value.value, response_vec(value.first), response_vec(value.second),
          response_vec(value.third)};
}
}  // namespace

namespace detail {

double metric_value_range(double alpha, Vec3 a_center, Angular a, double gamma, Vec3 c_center,
                          Angular c, double omega) {
  return scf::generated_df_derivatives::evaluate(
             true, alpha, derivative_vec(a_center), derivative_angular(a), 0.0,
             derivative_vec(a_center), {0, 0, 0}, gamma, derivative_vec(c_center),
             derivative_angular(c), omega, false)
      .value;
}

double three_center_value_range(double alpha, Vec3 a_center, Angular a, double beta, Vec3 b_center,
                                Angular b, double gamma, Vec3 c_center, Angular c, double omega) {
  return scf::generated_df_derivatives::evaluate(
             false, alpha, derivative_vec(a_center), derivative_angular(a), beta,
             derivative_vec(b_center), derivative_angular(b), gamma, derivative_vec(c_center),
             derivative_angular(c), omega, false)
      .value;
}

}  // namespace detail

Response metric_derivative(double alpha, Vec3 a_center, Angular a, double gamma, Vec3 c_center,
                           Angular c, double omega) {
  return response(scf::generated_df_derivatives::metric(
      alpha, derivative_vec(a_center), derivative_angular(a), gamma, derivative_vec(c_center),
      derivative_angular(c), omega));
}

Response three_center_derivative(double alpha, Vec3 a_center, Angular a, double beta, Vec3 b_center,
                                 Angular b, double gamma, Vec3 c_center, Angular c, double omega) {
  return response(scf::generated_df_derivatives::three_center(
      alpha, derivative_vec(a_center), derivative_angular(a), beta, derivative_vec(b_center),
      derivative_angular(b), gamma, derivative_vec(c_center), derivative_angular(c), omega));
}

}  // namespace generativeqc::integrals::generated_df_cpu
