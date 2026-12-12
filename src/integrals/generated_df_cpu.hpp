#ifndef GENERATIVEQC_INTEGRALS_GENERATED_DF_CPU_HPP
#define GENERATIVEQC_INTEGRALS_GENERATED_DF_CPU_HPP

namespace generativeqc::integrals::generated_df_cpu {

struct Vec3 {
  double x{}, y{}, z{};
};
struct Angular {
  unsigned x{}, y{}, z{};
};
struct Response {
  double value{};
  Vec3 first{}, second{}, third{};
};

[[nodiscard]] double metric_value(double alpha, Vec3 a_center, Angular a, double gamma,
                                  Vec3 c_center, Angular c, double omega = 0.0);
[[nodiscard]] double three_center_value(double alpha, Vec3 a_center, Angular a, double beta,
                                        Vec3 b_center, Angular b, double gamma, Vec3 c_center,
                                        Angular c, double omega = 0.0);
[[nodiscard]] Response metric_derivative(double alpha, Vec3 a_center, Angular a, double gamma,
                                         Vec3 c_center, Angular c, double omega = 0.0);
[[nodiscard]] Response three_center_derivative(double alpha, Vec3 a_center, Angular a, double beta,
                                               Vec3 b_center, Angular b, double gamma,
                                               Vec3 c_center, Angular c, double omega = 0.0);

namespace detail {
[[nodiscard]] double metric_value_range(double alpha, Vec3 a_center, Angular a, double gamma,
                                        Vec3 c_center, Angular c, double omega);
[[nodiscard]] double three_center_value_range(double alpha, Vec3 a_center, Angular a, double beta,
                                              Vec3 b_center, Angular b, double gamma, Vec3 c_center,
                                              Angular c, double omega);
}  // namespace detail

}  // namespace generativeqc::integrals::generated_df_cpu

#endif
