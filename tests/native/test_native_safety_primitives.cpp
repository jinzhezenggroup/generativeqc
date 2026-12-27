#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/finite_reductions.hpp"
#include "response/native_gmres.hpp"

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void test_finite_max_abs() {
  using generativeqc::core::all_finite;
  using generativeqc::core::finite_max_abs;
  using generativeqc::core::update_finite_max_abs;
  using generativeqc::core::update_finite_max_abs_or_throw;

  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // Empty and normal finite spans.
  double out = -1.0;
  require(finite_max_abs({}, out) && out == 0.0, "empty span must yield 0.0");
  const std::vector<double> normal{-0.25, 3.5, -7.25, 1.0};
  require(all_finite(normal), "normal vector must be finite");
  require(finite_max_abs(normal, out) && out == 7.25, "finite_max_abs wrong value");
  require(finite_max_abs(normal) == 7.25, "throwing finite_max_abs wrong value");

  // NaN and +/-Inf at beginning, middle, and end must never be swallowed.
  for (const double bad : {nan, inf, -inf}) {
    for (std::size_t pos : {std::size_t{0}, std::size_t{1}, std::size_t{2}}) {
      std::vector<double> data{1.0, -2.0, 0.5};
      data[pos] = bad;
      require(!all_finite(data), "all_finite accepted nonfinite entry");
      double result = 0.0;
      require(!finite_max_abs(data, result) && std::isnan(result),
              "non-throwing finite_max_abs swallowed nonfinite value");
      bool threw = false;
      try {
        (void)finite_max_abs(data, "custom nonfinite diagnostic");
      } catch (const std::runtime_error& error) {
        threw = std::string(error.what()) == "custom nonfinite diagnostic";
      }
      require(threw, "throwing finite_max_abs did not raise expected runtime_error");
    }
  }

  // Elementwise accumulator helper must poison accumulator on NaN and never recover.
  double acc = 0.0;
  require(update_finite_max_abs(acc, -4.0) && acc == 4.0, "update_finite_max_abs finite failed");
  require(!update_finite_max_abs(acc, nan) && std::isnan(acc),
          "update_finite_max_abs swallowed NaN");
  require(!update_finite_max_abs(acc, 1.0) && std::isnan(acc),
          "update_finite_max_abs recovered from poisoned NaN accumulator");

  double acc2 = 0.0;
  update_finite_max_abs_or_throw(acc2, -2.5);
  require(acc2 == 2.5, "update_finite_max_abs_or_throw wrong value");
  bool threw_acc = false;
  try {
    update_finite_max_abs_or_throw(acc2, nan, "stationarity NaN");
  } catch (const std::runtime_error& error) {
    threw_acc = std::string(error.what()) == "stationarity NaN";
  }
  require(threw_acc, "update_finite_max_abs_or_throw did not throw on NaN");
}

void test_gmres_options_for_budget() {
  using generativeqc::response::gmres_options_for_budget;
  using generativeqc::response::GmresOptions;
  using generativeqc::response::GmresStatus;
  using generativeqc::response::prepare_gmres;
  using generativeqc::response::solve_gmres;

  // Verify > 64 MiB budget propagates cleanly into prepare_gmres without hitting the default cap.
  const std::size_t large_dim = 300000;  // Krylov workspace (~165 MiB) > 64 MiB default.
  const auto budgeted = gmres_options_for_budget(256ULL << 20, 1e-11, 1e-12, 150, 30);
  require(budgeted.max_workspace_bytes == (256ULL << 20), "budget not bound");
  require(budgeted.relative_tolerance == 1e-11 && budgeted.absolute_tolerance == 1e-12 &&
              budgeted.max_iterations == 150 && budgeted.restart == 30,
          "gmres_options_for_budget parameter mismatch");
  const auto large_plan = prepare_gmres(large_dim, budgeted);
  require(large_plan.workspace_bytes > (64ULL << 20) &&
              large_plan.workspace_bytes <= budgeted.max_workspace_bytes,
          "prepare_gmres did not honor >64 MiB explicit budget");

  // Default 64 MiB budget refuses the large plan with workspace_limit without allocating.
  const auto default_large_plan = prepare_gmres(large_dim, GmresOptions{});
  const auto identity = [](std::span<const double> in, std::span<double> out) {
    for (std::size_t i = 0; i < in.size(); ++i) out[i] = in[i];
  };
  const std::vector<double> small_rhs{1.0, -2.0, 3.0, -4.0};
  const auto default_refused = solve_gmres(default_large_plan, identity, std::span<const double>{});
  require(
      default_refused.status == GmresStatus::workspace_limit && default_refused.solution.empty(),
      "default 64 MiB GmresOptions should refuse >64 MiB plan");

  // Verify fluent with_budget binds tight budgets and solve_gmres refuses cleanly,
  // while a sufficient explicit budget converges.
  GmresOptions tight;
  tight.with_budget(128);
  require(tight.max_workspace_bytes == 128, "with_budget did not update max_workspace_bytes");
  const auto tight_plan = prepare_gmres(small_rhs.size(), tight);
  const auto tight_res = solve_gmres(tight_plan, identity, small_rhs);
  require(tight_res.status == GmresStatus::workspace_limit && tight_res.solution.empty(),
          "solve_gmres did not enforce tight explicit budget");

  const auto sufficient_plan = prepare_gmres(
      small_rhs.size(), gmres_options_for_budget(tight_plan.workspace_bytes, 1e-12, 1e-12));
  const auto solved = solve_gmres(sufficient_plan, identity, small_rhs);
  require(solved.converged() && solved.solution.size() == small_rhs.size(),
          "solve_gmres failed to converge with sufficient explicit budget");
}

}  // namespace

int main() {
  try {
    test_finite_max_abs();
    test_gmres_options_for_budget();
    std::cout << "native safety primitives tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
