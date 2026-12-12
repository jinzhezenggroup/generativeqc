#include "integrals/generated_df_cpu.hpp"

#include "generated_df_values_cpu.hpp"

namespace generativeqc::integrals::generated_df_cpu {
namespace {
scf::generated_df::Vec3 value_vec(Vec3 v) { return {v.x, v.y, v.z}; }
scf::generated_df::Angular value_angular(Angular a) { return {a.x, a.y, a.z}; }
}  // namespace

double metric_value(double alpha, Vec3 a_center, Angular a, double gamma, Vec3 c_center, Angular c,
                    double omega) {
  if (omega > 0.0) {
    return detail::metric_value_range(alpha, a_center, a, gamma, c_center, c, omega);
  }
  return scf::generated_df::metric(alpha, value_vec(a_center), value_angular(a), gamma,
                                   value_vec(c_center), value_angular(c));
}

double three_center_value(double alpha, Vec3 a_center, Angular a, double beta, Vec3 b_center,
                          Angular b, double gamma, Vec3 c_center, Angular c, double omega) {
  if (omega > 0.0) {
    return detail::three_center_value_range(alpha, a_center, a, beta, b_center, b, gamma, c_center,
                                            c, omega);
  }
  return scf::generated_df::three_center(alpha, value_vec(a_center), value_angular(a), beta,
                                         value_vec(b_center), value_angular(b), gamma,
                                         value_vec(c_center), value_angular(c));
}

}  // namespace generativeqc::integrals::generated_df_cpu
