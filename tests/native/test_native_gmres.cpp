#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "response/native_gmres.hpp"
#include "response/recycle.hpp"
#include "response/recycled_sequence.hpp"
#include "response/resident_krylov.hpp"
#include "response/sequence.hpp"
#include "response/solve.hpp"

namespace {
using generativeqc::response::GmresOptions;
using generativeqc::response::GmresStatus;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct DenseOperator {
  std::size_t dimension{};
  std::vector<double> values;
  std::size_t actions{};
  bool emit_nonfinite{};

  void operator()(std::span<const double> input, std::span<double> output) {
    ++actions;
    require(input.size() == dimension && output.size() == dimension,
            "operator received the wrong dimension");
    if (emit_nonfinite) {
      std::fill(output.begin(), output.end(), std::numeric_limits<double>::quiet_NaN());
      return;
    }
    for (std::size_t row = 0; row < dimension; ++row) {
      output[row] = 0.0;
      for (std::size_t column = 0; column < dimension; ++column)
        output[row] += values[row * dimension + column] * input[column];
    }
  }
};

double explicit_residual(const DenseOperator& matrix, std::span<const double> x,
                         std::span<const double> rhs) {
  std::vector<double> residual(rhs.begin(), rhs.end());
  for (std::size_t row = 0; row < matrix.dimension; ++row)
    for (std::size_t column = 0; column < matrix.dimension; ++column)
      residual[row] -= matrix.values[row * matrix.dimension + column] * x[column];
  return generativeqc::response::stable_norm(residual);
}

struct ContractResidentBackend final : generativeqc::response::ResidentKrylovBackend {
  ContractResidentBackend(std::size_t dimension, std::size_t vector_slots,
                          std::size_t resident_bytes)
      : n(dimension), slots(vector_slots), bytes(resident_bytes) {}

  std::size_t n{}, slots{}, bytes{};

  [[nodiscard]] std::size_t dimension() const noexcept override { return n; }
  [[nodiscard]] std::size_t vector_slots() const noexcept override { return slots; }
  [[nodiscard]] std::size_t owned_resident_bytes() const noexcept override { return bytes; }

  void upload(std::size_t, std::span<const double>) override {}
  void download(std::size_t, std::span<double>) override {}
  void zero(std::size_t) override {}
  void copy(std::size_t, std::size_t) override {}
  void scale(std::size_t, double) override {}
  void axpy(std::size_t, double, std::size_t) override {}
  [[nodiscard]] double dot(std::size_t, std::size_t) override { return 0.0; }
  [[nodiscard]] double norm(std::size_t) override { return 0.0; }
  void apply(std::size_t, std::size_t) override {}
};

struct DenseResidentBackend final : generativeqc::response::ResidentKrylovBackend {
  DenseResidentBackend(std::size_t dimension, std::size_t vector_slots,
                       std::vector<double> matrix_values)
      : n(dimension),
        slot_count(vector_slots),
        bytes(vector_slots * dimension * sizeof(double)),
        storage(vector_slots * dimension, 0.0),
        matrix(std::move(matrix_values)) {
    require(matrix.size() == n * n, "resident test matrix shape mismatch");
  }

  std::size_t n{}, slot_count{}, bytes{};
  std::vector<double> storage, matrix;
  std::size_t uploads{}, downloads{}, actions{};

  [[nodiscard]] std::size_t dimension() const noexcept override { return n; }
  [[nodiscard]] std::size_t vector_slots() const noexcept override { return slot_count; }
  [[nodiscard]] std::size_t owned_resident_bytes() const noexcept override { return bytes; }

  std::span<double> values(std::size_t slot) {
    require(slot < slot_count, "resident test slot out of range");
    return {storage.data() + slot * n, n};
  }
  std::span<const double> values(std::size_t slot) const {
    require(slot < slot_count, "resident test slot out of range");
    return {storage.data() + slot * n, n};
  }

  void upload(std::size_t slot, std::span<const double> input) override {
    require(input.size() == n, "resident test upload shape mismatch");
    ++uploads;
    std::copy(input.begin(), input.end(), values(slot).begin());
  }
  void download(std::size_t slot, std::span<double> output) override {
    require(output.size() == n, "resident test download shape mismatch");
    ++downloads;
    std::copy(values(slot).begin(), values(slot).end(), output.begin());
  }
  void zero(std::size_t slot) override { std::fill(values(slot).begin(), values(slot).end(), 0.0); }
  void copy(std::size_t destination, std::size_t source) override {
    const auto input = values(source);
    std::copy(input.begin(), input.end(), values(destination).begin());
  }
  void scale(std::size_t slot, double alpha) override {
    for (double& value : values(slot)) value *= alpha;
  }
  void axpy(std::size_t destination, double alpha, std::size_t source) override {
    const auto input = values(source);
    auto output = values(destination);
    for (std::size_t index = 0; index < n; ++index) output[index] += alpha * input[index];
  }
  [[nodiscard]] double dot(std::size_t left, std::size_t right) override {
    const auto a = values(left), b = values(right);
    double result = 0.0;
    for (std::size_t index = 0; index < n; ++index) result += a[index] * b[index];
    return result;
  }
  [[nodiscard]] double norm(std::size_t slot) override {
    return generativeqc::response::stable_norm(values(slot));
  }
  void apply(std::size_t destination, std::size_t source) override {
    ++actions;
    const auto input = values(source);
    std::vector<double> output(n, 0.0);
    for (std::size_t row = 0; row < n; ++row)
      for (std::size_t column = 0; column < n; ++column)
        output[row] += matrix[row * n + column] * input[column];
    std::copy(output.begin(), output.end(), values(destination).begin());
  }
};

void resident_controller_executes_same_gmres() {
  const std::array<double, 2> rhs{1.0, 2.0};
  GmresOptions options;
  options.relative_tolerance = 1e-13;
  options.restart = 2;
  options.max_iterations = 4;
  const auto plan = generativeqc::response::prepare_gmres(2, options);
  const auto workspace = generativeqc::response::resident_gmres_workspace(plan);
  DenseResidentBackend resident{2, workspace.vector_slots, {4.0, 1.0, 2.0, 3.0}};
  const auto solved = generativeqc::response::solve_gmres_resident(plan, resident, rhs);
  require(solved.converged(), "resident 2x2 solve did not converge");
  require(std::abs(solved.result.solution[0] - 0.1) < 1e-12 &&
              std::abs(solved.result.solution[1] - 0.6) < 1e-12,
          "resident 2x2 solution is wrong");
  require(solved.result.operator_actions == resident.actions && resident.downloads == 1,
          "resident GMRES action/download diagnostics are inconsistent");
  require(solved.resident_owned_bytes == resident.bytes &&
              solved.result.workspace_bytes ==
                  workspace.host_scalar_bytes + workspace.host_result_bytes &&
              solved.result.measured_workspace_peak_bytes == solved.result.workspace_bytes,
          "resident GMRES resource accounting is inconsistent");

  DenseOperator host_matrix{2, {4.0, 1.0, 2.0, 3.0}};
  const auto host = generativeqc::response::solve_gmres(
      plan, [&](auto input, auto output) { host_matrix(input, output); }, rhs);
  require(host.converged() && std::abs(host.solution[0] - solved.result.solution[0]) < 1e-14 &&
              std::abs(host.solution[1] - solved.result.solution[1]) < 1e-14,
          "resident and host GMRES disagree on the same operator");

  GmresOptions restarted = options;
  restarted.relative_tolerance = 1e-11;
  restarted.restart = 1;
  restarted.max_iterations = 80;
  const auto restarted_plan = generativeqc::response::prepare_gmres(3, restarted);
  const auto restarted_workspace = generativeqc::response::resident_gmres_workspace(restarted_plan);
  DenseResidentBackend restarted_backend{
      3, restarted_workspace.vector_slots, {1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 5.0}};
  const std::array<double, 3> restarted_rhs{1.0, -2.0, 3.0};
  const auto restarted_result = generativeqc::response::solve_gmres_resident(
      restarted_plan, restarted_backend, restarted_rhs);
  require(restarted_result.converged() && restarted_result.result.restarts > 0,
          "resident restart-one solve did not exercise a restart");

  auto short_options = options;
  short_options.max_workspace_bytes = workspace.host_scalar_bytes + workspace.host_result_bytes - 1;
  const auto short_plan = generativeqc::response::prepare_gmres(2, short_options);
  DenseResidentBackend short_backend{2, workspace.vector_slots, {4.0, 1.0, 2.0, 3.0}};
  const auto refused = generativeqc::response::solve_gmres_resident(short_plan, short_backend, rhs);
  require(refused.result.status == GmresStatus::workspace_limit &&
              refused.result.solution.empty() && short_backend.actions == 0 &&
              short_backend.uploads == 0 && short_backend.downloads == 0,
          "resident one-byte-short host workspace reached the backend");
}

void resident_krylov_contract() {
  GmresOptions options;
  options.restart = 7;
  options.max_iterations = 20;
  const auto plan = generativeqc::response::prepare_gmres(11, options);
  const auto workspace = generativeqc::response::resident_gmres_workspace(plan);
  require(workspace.vector_slots == 24, "resident GMRES vector-slot inventory is wrong");
  require(workspace.host_scalar_bytes == (7 * 7 + 5 * 7 + 1) * sizeof(double) &&
              workspace.host_result_bytes == 11 * sizeof(double),
          "resident GMRES host workspace is wrong");

  ContractResidentBackend backend{11, workspace.vector_slots, 4096};
  const auto admitted = generativeqc::response::validate_resident_gmres_backend(plan, backend);
  require(admitted.vector_slots == workspace.vector_slots,
          "resident GMRES backend validation changed its workspace");

  bool rejected = false;
  try {
    ContractResidentBackend wrong_dimension{10, workspace.vector_slots, 4096};
    (void)generativeqc::response::validate_resident_gmres_backend(plan, wrong_dimension);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "resident GMRES accepted a backend from another dimension");

  rejected = false;
  try {
    ContractResidentBackend short_backend{11, workspace.vector_slots - 1, 4096};
    (void)generativeqc::response::validate_resident_gmres_backend(plan, short_backend);
  } catch (const std::length_error&) {
    rejected = true;
  }
  require(rejected, "resident GMRES accepted insufficient vector slots");

  rejected = false;
  try {
    ContractResidentBackend unowned{11, workspace.vector_slots, 0};
    (void)generativeqc::response::validate_resident_gmres_backend(plan, unowned);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "resident GMRES accepted unowned resident storage");
}

void exact_solve_and_true_residual() {
  DenseOperator matrix{2, {4.0, 1.0, 2.0, 3.0}};
  const std::array<double, 2> rhs{1.0, 2.0};
  GmresOptions options;
  options.relative_tolerance = 1e-13;
  options.restart = 2;
  options.max_iterations = 4;
  const auto plan = generativeqc::response::prepare_gmres(2, options);
  const auto result = generativeqc::response::solve_gmres(
      plan, [&](auto input, auto output) { matrix(input, output); }, rhs);
  require(result.status == GmresStatus::converged, "2x2 solve did not converge");
  require(std::abs(result.solution[0] - 0.1) < 1e-12 && std::abs(result.solution[1] - 0.6) < 1e-12,
          "2x2 solution is wrong");
  const auto residual = explicit_residual(matrix, result.solution, rhs);
  require(std::abs(result.residual_norm - residual) < 1e-15,
          "reported residual is not the recomputed true residual");
  require(result.relative_residual < 1e-12 && result.operator_actions == matrix.actions,
          "2x2 diagnostics are inconsistent");
}

void linear_response_problem_contract() {
  DenseOperator matrix{2, {4.0, 1.0, 2.0, 3.0}};
  const std::array<double, 2> rhs{1.0, 2.0};
  generativeqc::response::LinearResponseProblem problem(
      2, [&](auto input, auto output) { matrix(input, output); });
  auto options = GmresOptions{};
  options.relative_tolerance = 1e-13;
  options.restart = 2;
  options.max_iterations = 4;
  const auto plan = generativeqc::response::prepare_response(problem, options);
  const auto result = generativeqc::response::solve_response(plan, problem, rhs);
  require(result.converged(), "generic response problem did not converge");
  require(std::abs(result.solution[0] - 0.1) < 1e-12 && std::abs(result.solution[1] - 0.6) < 1e-12,
          "generic response problem returned the wrong solution");

  bool rejected = false;
  try {
    generativeqc::response::LinearResponseProblem invalid(0, [](auto, auto) {});
    (void)invalid;
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "zero-dimensional response problem was accepted");

  rejected = false;
  try {
    generativeqc::response::LinearResponseProblem invalid(2, {});
    (void)invalid;
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "response problem accepted an empty operator");

  rejected = false;
  try {
    auto wrong_plan = plan;
    wrong_plan.dimension = 1;
    (void)generativeqc::response::solve_response(wrong_plan, problem, rhs);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "response solve accepted a plan from another problem dimension");
}

void response_plan_binding_contract() {
  using generativeqc::response::LinearResponseProblem;
  using generativeqc::response::ResponsePlan;
  static_assert(!std::is_convertible_v<generativeqc::response::GmresPlan, ResponsePlan>);

  DenseOperator original_matrix{2, {4.0, 1.0, 2.0, 3.0}};
  DenseOperator unrelated_matrix{2, {2.0, 0.0, 0.0, 3.0}};
  const std::array<double, 2> rhs{1.0, 2.0};
  generativeqc::response::LinearResponseProblem original(
      2, [&](auto input, auto output) { original_matrix(input, output); });
  generativeqc::response::LinearResponseProblem unrelated(
      2, [&](auto input, auto output) { unrelated_matrix(input, output); });
  const auto plan = generativeqc::response::prepare_response(original, {});

  bool rejected = false;
  try {
    (void)generativeqc::response::solve_response(plan, unrelated, rhs);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected && unrelated_matrix.actions == 0,
          "response solve accepted a plan from an unrelated same-sized problem");

  auto copied = original;
  auto moved = std::move(copied);
  require(plan.is_bound_to(original) && plan.is_bound_to(moved) && !plan.is_bound_to(copied),
          "response binding did not follow problem copy/move ownership");
  const auto copied_plan = plan;
  const auto solved = generativeqc::response::solve_response(copied_plan, moved, rhs);
  require(solved.converged() && explicit_residual(original_matrix, solved.solution, rhs) < 1e-12,
          "copied plan/problem changed the physical response solve");
  const generativeqc::response::GmresPlan numeric_plan = plan;
  require(numeric_plan.workspace_bytes == plan.workspace_bytes,
          "bound response plan changed the numeric resource contract");
  const auto legacy = generativeqc::response::solve_gmres(numeric_plan, moved.apply(), rhs);
  require(legacy.solution == solved.solution && legacy.status == solved.status &&
              legacy.residual_norm == solved.residual_norm &&
              legacy.iterations == solved.iterations &&
              legacy.operator_actions == solved.operator_actions &&
              legacy.workspace_bytes == solved.workspace_bytes &&
              legacy.measured_workspace_peak_bytes == solved.measured_workspace_peak_bytes,
          "bound response orchestration changed the legacy solve or work/resource diagnostics");

  auto plan_to_move = plan;
  const auto moved_plan = std::move(plan_to_move);
  require(moved_plan.is_bound_to(moved) && !plan_to_move.is_bound_to(moved),
          "response binding did not follow plan move ownership");

  // Rebuilding the same callback is a new binding, not proof of state validity.
  original = LinearResponseProblem(2, original.apply());
  rejected = false;
  const auto actions_before = original_matrix.actions;
  try {
    (void)generativeqc::response::solve_response(plan, original, rhs);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected && original_matrix.actions == actions_before,
          "reconstructed same-sized response problem reused an old plan binding");

  const auto fresh_plan = generativeqc::response::prepare_response(original, {});
  require(generativeqc::response::solve_response(fresh_plan, original, rhs).converged(),
          "response problem could not recover by preparing a fresh plan");
  rejected = false;
  try {
    (void)generativeqc::response::prepare_response(copied, {});
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "moved-from response problem acquired a fresh plan");

  std::weak_ptr<const int> captured_owner;
  const auto detached_plan = [&] {
    auto owner = std::make_shared<const int>(1);
    captured_owner = owner;
    LinearResponseProblem local(2, [owner](auto input, auto output) {
      for (std::size_t index = 0; index < input.size(); ++index)
        output[index] = *owner * input[index];
    });
    return generativeqc::response::prepare_response(local, {});
  }();
  require(captured_owner.expired(), "response plan retained method callback storage");
  require(!detached_plan.is_bound_to(original),
          "destroyed response problem's plan acquired an unrelated live binding");

  rejected = false;
  try {
    (void)generativeqc::response::solve_response(ResponsePlan{}, original, rhs);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "unprepared response plan reached the solver");
}

void response_action_shape_contract() {
  using generativeqc::response::LinearResponseProblem;
  using generativeqc::response::LinearResponseSymmetry;
  std::size_t actions = 0;
  const auto action = [&](std::span<const double> input, std::span<double> output) {
    ++actions;
    std::copy(input.begin(), input.end(), output.begin());
  };
  LinearResponseProblem general(2, action, LinearResponseSymmetry::General, action);
  LinearResponseProblem symmetric(2, action, LinearResponseSymmetry::Symmetric);
  const std::array<double, 2> input{1.0, 2.0};
  std::array<double, 2> output{};
  for (const auto* problem : {&general, &symmetric}) {
    for (const auto* apply : {&problem->apply(), &problem->apply_transpose()}) {
      for (bool short_input : {false, true}) {
        bool rejected = false;
        try {
          (*apply)(std::span(input).first(short_input ? 1 : 2),
                   std::span(output).first(short_input ? 2 : 1));
        } catch (const std::invalid_argument&) {
          rejected = true;
        }
        require(rejected && actions == 0, "malformed response JVP/VJP reached a method action");
      }
    }
  }
  general.apply()(input, output);
  require(actions == 1 && output == input, "valid response action changed its physical output");
  bool rejected = false;
  try {
    LinearResponseProblem invalid(2, action, static_cast<LinearResponseSymmetry>(99));
    (void)invalid;
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "invalid response symmetry metadata was accepted");
}

void response_callback_preconditioner_contract() {
  using generativeqc::response::LinearResponseProblem;
  using generativeqc::response::ResponseSolveRequest;
  DenseOperator matrix{2, {4.0, 1.0, 2.0, 3.0}};
  LinearResponseProblem problem(2, [&](auto input, auto output) { matrix(input, output); });
  const std::array<double, 2> rhs{1.0, 2.0};
  const std::array<double, 2> diagonal{4.0, 3.0};
  const generativeqc::response::LinearOperator inverse = [&](auto input, auto output) {
    for (std::size_t index = 0; index < input.size(); ++index)
      output[index] = input[index] / diagonal[index];
  };
  const auto plan = generativeqc::response::prepare_response(problem, {});
  const auto bound = generativeqc::response::solve_response(plan, problem, rhs, {}, {}, inverse);
  const auto legacy =
      generativeqc::response::solve_gmres(plan, problem.apply(), rhs, {}, {}, inverse);
  require(bound.converged() && bound.solution == legacy.solution &&
              bound.residual_norm == legacy.residual_norm &&
              bound.iterations == legacy.iterations &&
              bound.operator_actions == legacy.operator_actions &&
              bound.preconditioner_actions == legacy.preconditioner_actions &&
              explicit_residual(matrix, bound.solution, rhs) < 1e-12,
          "shared callback preconditioning changed the physical solve or diagnostics");

  const std::array<ResponseSolveRequest, 3> requests{
      ResponseSolveRequest{rhs, {}, {}, inverse},
      ResponseSolveRequest{rhs,
                           {},
                           {},
                           [](auto, auto output) {
                             std::fill(output.begin(), output.end(),
                                       std::numeric_limits<double>::quiet_NaN());
                           }},
      ResponseSolveRequest{rhs, {}, diagonal},
  };
  const auto batch_plan = generativeqc::response::prepare_response_batch(
      problem, {}, requests.size(), std::numeric_limits<std::size_t>::max());
  const auto batch = generativeqc::response::solve_response_batch(batch_plan, problem, requests);
  require(batch.responses[0].converged() &&
              batch.responses[1].status == GmresStatus::nonfinite_preconditioner &&
              batch.responses[2].converged(),
          "one refused method preconditioner contaminated its batch neighbors");
  bool rejected = false;
  const auto actions_before = matrix.actions;
  try {
    (void)generativeqc::response::solve_response(plan, problem, rhs, {}, diagonal, inverse);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected && matrix.actions == actions_before,
          "conflicting response preconditioners reached the physical action");
}

void response_preconditioner_borrow_contract() {
  using generativeqc::response::LinearOperator;
  using generativeqc::response::LinearResponseProblem;
  using generativeqc::response::ResponseSolveRequest;
  struct StatefulInverse {
    bool* fail_copy;
    mutable std::size_t actions{};
    explicit StatefulInverse(bool& fail) : fail_copy(&fail) {}
    StatefulInverse(const StatefulInverse& other)
        : fail_copy(other.fail_copy), actions(other.actions) {
      if (*fail_copy) throw std::runtime_error("preconditioner was copied during solve");
    }
    void operator()(std::span<const double> input, std::span<double> output) const {
      ++actions;
      std::copy(input.begin(), input.end(), output.begin());
    }
  };

  DenseOperator matrix{2, {4.0, 1.0, 2.0, 3.0}};
  LinearResponseProblem problem(2, [&](auto input, auto output) { matrix(input, output); });
  LinearResponseProblem unrelated(2, problem.apply());
  const std::array<double, 2> rhs{1.0, 2.0};
  bool fail_copy = false;
  const LinearOperator inverse = StatefulInverse(fail_copy);
  const ResponseSolveRequest request{rhs, {}, {}, inverse};
  const std::array<ResponseSolveRequest, 1> requests{request};
  // Descriptors own their callbacks, but executing one must borrow that owned
  // state. Its copy may allocate method payload or throw before admission.
  fail_copy = true;
  const auto plan = generativeqc::response::prepare_response(problem, {});
  const auto direct = generativeqc::response::solve_response(plan, problem, rhs, {}, {}, inverse);
  const auto owned = generativeqc::response::solve_response(plan, problem, request);
  require(direct.converged() && owned.converged() && direct.solution == owned.solution &&
              inverse.target<StatefulInverse>()->actions == direct.preconditioner_actions &&
              request.right_preconditioner.target<StatefulInverse>()->actions ==
                  owned.preconditioner_actions,
          "response solve did not invoke its caller-owned preconditioner state");

  const auto batch_plan = generativeqc::response::prepare_response_batch(
      problem, {}, requests.size(), std::numeric_limits<std::size_t>::max());
  const auto batch = generativeqc::response::solve_response_batch(batch_plan, problem, requests);
  require(batch.complete() && batch.responses[0].converged() &&
              requests[0].right_preconditioner.target<StatefulInverse>()->actions ==
                  batch.responses[0].preconditioner_actions,
          "response batch copied a request's preconditioner state");

  const auto actions_before = matrix.actions;
  const auto inverse_actions = inverse.target<StatefulInverse>()->actions;
  const auto request_actions = request.right_preconditioner.target<StatefulInverse>()->actions;
  const auto batch_actions = requests[0].right_preconditioner.target<StatefulInverse>()->actions;
  const auto require_wrong_binding = [](auto&& solve) {
    bool rejected = false;
    try {
      solve();
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, "unrelated problem reached a preconditioner before binding validation");
  };
  require_wrong_binding(
      [&] { (void)generativeqc::response::solve_response(plan, unrelated, rhs, {}, {}, inverse); });
  require_wrong_binding(
      [&] { (void)generativeqc::response::solve_response(plan, unrelated, request); });

  auto limited_options = plan.options;
  limited_options.max_workspace_bytes = 1;
  const auto limited_plan = generativeqc::response::prepare_response(problem, limited_options);
  const auto limited_direct =
      generativeqc::response::solve_response(limited_plan, problem, rhs, {}, {}, inverse);
  const auto limited_owned = generativeqc::response::solve_response(limited_plan, problem, request);
  for (const auto* result : {&limited_direct, &limited_owned})
    require(result->status == GmresStatus::workspace_limit && result->solution.empty() &&
                result->measured_workspace_peak_bytes == 0,
            "response refusal copied a preconditioner before numeric admission");

  const auto limited_batch_plan =
      generativeqc::response::prepare_response_batch(problem, {}, requests.size(), 0);
  const auto refused =
      generativeqc::response::solve_response_batch(limited_batch_plan, problem, requests);
  require(!refused.complete() && refused.responses.empty(),
          "over-budget response batch executed a preconditioner");
  require_wrong_binding([&] {
    (void)generativeqc::response::solve_response_batch(limited_batch_plan, unrelated, requests);
  });
  require(matrix.actions == actions_before &&
              inverse.target<StatefulInverse>()->actions == inverse_actions &&
              request.right_preconditioner.target<StatefulInverse>()->actions == request_actions &&
              requests[0].right_preconditioner.target<StatefulInverse>()->actions == batch_actions,
          "response binding or budget refusal invoked a method callback");
}

void response_problem_assignment_contract() {
  using generativeqc::response::LinearResponseProblem;
  using generativeqc::response::LinearResponseSymmetry;
  struct ThrowingCopyOperator {
    bool* fail;
    explicit ThrowingCopyOperator(bool& fail_copy) : fail(&fail_copy) {}
    ThrowingCopyOperator(const ThrowingCopyOperator& other) : fail(other.fail) {
      if (*fail) throw std::runtime_error("operator copy failed");
    }
    void operator()(std::span<const double> input, std::span<double> output) const {
      output[0] = 3.0 * input[0];
    }
  };

  bool fail_copy = false;
  LinearResponseProblem original(
      1, [](auto input, auto output) { output[0] = 2.0 * input[0]; },
      LinearResponseSymmetry::Symmetric);
  LinearResponseProblem replacement(
      1, [](auto input, auto output) { output[0] = 3.0 * input[0]; },
      LinearResponseSymmetry::General, ThrowingCopyOperator(fail_copy));
  const auto original_plan = generativeqc::response::prepare_response(original, {});
  const auto replacement_plan = generativeqc::response::prepare_response(replacement, {});
  const std::array<double, 1> rhs{6.0};

  // A failed late callback copy must not leave a new operator with the old token.
  fail_copy = true;
  bool rejected = false;
  try {
    original = replacement;
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  require(rejected && original_plan.is_bound_to(original) &&
              !replacement_plan.is_bound_to(original) &&
              original.symmetry() == LinearResponseSymmetry::Symmetric,
          "failed problem assignment changed the original binding or symmetry");
  const auto preserved = generativeqc::response::solve_response(original_plan, original, rhs);
  require(preserved.converged() && std::abs(preserved.solution[0] - 3.0) < 1e-12,
          "failed problem assignment left a new operator under the old plan binding");

  fail_copy = false;
  original = replacement;
  require(replacement_plan.is_bound_to(original) && !original_plan.is_bound_to(original),
          "successful problem assignment did not replace the binding");
  const auto assigned = generativeqc::response::solve_response(replacement_plan, original, rhs);
  require(assigned.converged() && std::abs(assigned.solution[0] - 2.0) < 1e-12,
          "assigned problem did not use its replacement operator");
  original = std::move(replacement);
  require(replacement_plan.is_bound_to(original) && !replacement_plan.is_bound_to(replacement),
          "problem move assignment did not transfer the binding");
}

void response_batch_binding_contract() {
  using generativeqc::response::LinearResponseProblem;
  using generativeqc::response::ResponseSolveRequest;
  DenseOperator matrix{2, {2.0, 0.0, 0.0, 3.0}};
  LinearResponseProblem original(2, [&](auto input, auto output) { matrix(input, output); });
  LinearResponseProblem unrelated(2, original.apply());
  const std::array<double, 2> rhs{2.0, 3.0};
  const std::array<ResponseSolveRequest, 1> request{{{rhs}}};
  const auto copied = original;

  for (std::size_t count : {std::size_t{0}, std::size_t{1}}) {
    for (std::size_t budget : {std::size_t{0}, std::numeric_limits<std::size_t>::max()}) {
      const auto plan = generativeqc::response::prepare_response_batch(original, {}, count, budget);
      const auto requests = std::span<const ResponseSolveRequest>(request).first(count);
      const auto actions_before = matrix.actions;
      bool rejected = false;
      try {
        (void)generativeqc::response::solve_response_batch(plan, unrelated, requests);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      require(rejected && matrix.actions == actions_before,
              "empty/refused/admitted batch accepted an unrelated problem binding");
      const auto result = generativeqc::response::solve_response_batch(plan, copied, requests);
      require(result.complete() == plan.admitted &&
                  result.responses.size() == (plan.admitted ? count : 0),
              "problem-copy binding changed empty/refused/admitted batch semantics");
      if (plan.admitted && count)
        require(result.responses[0].converged(), "bound batch failed its valid physical solve");
    }
  }
}

void zero_rhs_is_transactional() {
  DenseOperator identity{2, {1.0, 0.0, 0.0, 1.0}};
  const std::array<double, 2> rhs{};
  const auto plan = generativeqc::response::prepare_gmres(2, {});
  const auto result = generativeqc::response::solve_gmres(
      plan, [&](auto input, auto output) { identity(input, output); }, rhs);
  require(result.status == GmresStatus::initial_residual && result.converged(),
          "zero RHS did not use the initial-residual path");
  require(result.iterations == 0 && result.operator_actions == 0 && identity.actions == 0,
          "zero RHS applied the operator");
  require(result.residual_norm == 0.0 && result.relative_residual == 0.0,
          "zero RHS residual convention is wrong");
}

void restarted_and_exhausted_paths() {
  DenseOperator diagonal{3, {1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 5.0}};
  const std::array<double, 3> rhs{1.0, -2.0, 3.0};
  GmresOptions restarted;
  restarted.relative_tolerance = 1e-11;
  restarted.restart = 1;
  restarted.true_residual_every = 30;
  restarted.max_iterations = 80;
  const auto converged = generativeqc::response::solve_gmres(
      generativeqc::response::prepare_gmres(3, restarted),
      [&](auto input, auto output) { diagonal(input, output); }, rhs);
  require(converged.status == GmresStatus::converged && converged.restarts > 0,
          "restart-one solve did not exercise a restart");
  require(explicit_residual(diagonal, converged.solution, rhs) < 1e-10,
          "restarted solution has a large true residual");

  DenseOperator limited{3, diagonal.values};
  GmresOptions exhausted = restarted;
  exhausted.relative_tolerance = 1e-15;
  exhausted.max_iterations = 1;
  const auto failed = generativeqc::response::solve_gmres(
      generativeqc::response::prepare_gmres(3, exhausted),
      [&](auto input, auto output) { limited(input, output); }, rhs);
  require(
      failed.status == GmresStatus::max_iterations && !failed.converged() && failed.iterations == 1,
      "iteration exhaustion claimed success or returned the wrong status");
  require(std::abs(failed.residual_norm - explicit_residual(limited, failed.solution, rhs)) < 1e-14,
          "exhausted solve did not publish its true residual");
}

void breakdown_and_nonfinite_paths() {
  DenseOperator zero{2, {0.0, 0.0, 0.0, 0.0}};
  const std::array<double, 2> rhs{1.0, 1.0};
  const auto broken = generativeqc::response::solve_gmres(
      generativeqc::response::prepare_gmres(2, {}),
      [&](auto input, auto output) { zero(input, output); }, rhs);
  require(broken.status == GmresStatus::breakdown && !broken.converged(),
          "singular operator did not report breakdown");
  require(std::abs(broken.relative_residual - 1.0) < 1e-15,
          "breakdown residual diagnostic is wrong");

  DenseOperator identity{2, {1.0, 0.0, 0.0, 1.0}};
  const std::array<double, 2> bad_rhs{1.0, std::numeric_limits<double>::infinity()};
  const auto invalid = generativeqc::response::solve_gmres(
      generativeqc::response::prepare_gmres(2, {}),
      [&](auto input, auto output) { identity(input, output); }, bad_rhs);
  require(invalid.status == GmresStatus::nonfinite_input && identity.actions == 0,
          "nonfinite RHS was not rejected before the operator");

  DenseOperator bad_operator{2, {1.0, 0.0, 0.0, 1.0}};
  bad_operator.emit_nonfinite = true;
  const auto emitted = generativeqc::response::solve_gmres(
      generativeqc::response::prepare_gmres(2, {}),
      [&](auto input, auto output) { bad_operator(input, output); }, rhs);
  require(emitted.status == GmresStatus::nonfinite_operator && !emitted.converged(),
          "nonfinite operator output was not diagnosed");
}

void options_and_workspace_boundaries() {
  bool rejected = false;
  try {
    auto options = GmresOptions{};
    options.restart = 0;
    (void)generativeqc::response::prepare_gmres(2, options);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "zero restart was accepted");
  rejected = false;
  try {
    auto options = GmresOptions{};
    options.relative_tolerance = std::numeric_limits<double>::quiet_NaN();
    (void)generativeqc::response::prepare_gmres(2, options);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "nonfinite tolerance was accepted");
  rejected = false;
  try {
    auto options = GmresOptions{};
    options.restart = std::numeric_limits<std::size_t>::max();
    options.max_iterations = std::numeric_limits<std::size_t>::max();
    options.max_workspace_bytes = std::numeric_limits<std::size_t>::max();
    (void)generativeqc::response::prepare_gmres(std::numeric_limits<std::size_t>::max(), options);
  } catch (const std::overflow_error&) {
    rejected = true;
  }
  require(rejected, "GMRES workspace control overflow was accepted");

  GmresOptions probe_options;
  probe_options.restart = 2;
  probe_options.max_iterations = 4;
  const auto probe = generativeqc::response::prepare_gmres(2, probe_options);
  require(probe.workspace_bytes > 1, "workspace plan is empty");
  const std::array<double, 2> rhs{1.0, 2.0};
  DenseOperator exact_matrix{2, {2.0, 0.0, 0.0, 3.0}};
  auto exact_options = probe_options;
  exact_options.max_workspace_bytes = probe.workspace_bytes;
  const auto exact = generativeqc::response::solve_gmres(
      generativeqc::response::prepare_gmres(2, exact_options),
      [&](auto input, auto output) { exact_matrix(input, output); }, rhs);
  require(exact.converged(), "exact workspace budget was rejected");

  DenseOperator short_matrix{2, exact_matrix.values};
  auto short_options = exact_options;
  short_options.max_workspace_bytes = probe.workspace_bytes - 1;
  const auto short_result = generativeqc::response::solve_gmres(
      generativeqc::response::prepare_gmres(2, short_options),
      [&](auto input, auto output) { short_matrix(input, output); }, rhs);
  require(short_result.status == GmresStatus::workspace_limit &&
              short_result.operator_actions == 0 && short_matrix.actions == 0,
          "one-byte-short workspace was not rejected before the operator");
  require(short_result.workspace_bytes == probe.workspace_bytes,
          "workspace rejection lost the exact requirement");
  require(short_result.solution.empty(), "workspace refusal allocated a dimension-sized solution");
}

void measured_workspace_owns_returned_storage() {
  const std::array<double, 2> rhs{1.0, 2.0};
  const auto plan = generativeqc::response::prepare_gmres(2, {});
  std::shared_ptr<generativeqc::runtime::AllocationCounter> counter;
  {
    const auto result = generativeqc::response::solve_gmres(
        plan,
        [](auto in, auto out) {
          out[0] = 2.0 * in[0];
          out[1] = 3.0 * in[1];
        },
        rhs);
    counter = result.solution.get_allocator().counter();
    require(counter != nullptr && result.converged(), "successful response is unmeasured");
    const auto measured = counter->snapshot();
    require(measured.live_bytes == result.solution.capacity() * sizeof(double),
            "completed solve retained scratch or lost its output accounting");
    require(measured.peak_bytes == result.measured_workspace_peak_bytes &&
                measured.allocation_count == result.workspace_allocation_count &&
                result.measured_workspace_peak_bytes > measured.live_bytes &&
                result.measured_workspace_peak_bytes < plan.workspace_bytes,
            "response measurement is not actual allocation high-water usage");
  }
  require(counter->snapshot().live_bytes == 0, "returned response leaked its live allocation");

  const auto zero =
      generativeqc::response::solve_gmres(plan, [](auto, auto) {}, std::array<double, 2>{});
  require(zero.measured_workspace_peak_bytes == 3 * 2 * sizeof(double) &&
              zero.workspace_allocation_count == 3,
          "zero-RHS measurement includes unused Krylov workspace or substitutes its plan");

  auto refused_plan = plan;
  refused_plan.options.max_workspace_bytes = plan.workspace_bytes - 1;
  const auto refused = generativeqc::response::solve_gmres(refused_plan, [](auto, auto) {}, rhs);
  require(refused.measured_workspace_peak_bytes == 0 && refused.workspace_allocation_count == 0 &&
              !refused.solution.get_allocator().counter(),
          "workspace refusal allocated instrumentation or manufactured a measurement");

  bool threw = false;
  try {
    (void)generativeqc::response::solve_gmres(
        plan, [](auto, auto) { throw std::runtime_error("injected response operator failure"); },
        rhs);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  require(threw, "operator exception was swallowed by instrumentation");
  const auto retry = generativeqc::response::solve_gmres(
      plan, [](auto in, auto out) { std::copy(in.begin(), in.end(), out.begin()); }, rhs);
  require(retry.converged() && retry.measured_workspace_peak_bytes > 0,
          "failed response contaminated a later allocation domain");
}

void modified_plans_are_rejected_before_execution() {
  const std::array<double, 2> rhs{1.0, 2.0};
  const auto original = generativeqc::response::prepare_gmres(2, {});
  unsigned rejected = 0;
  std::size_t actions = 0;
  for (unsigned test = 0; test < 6; ++test) {
    auto plan = original;
    if (test == 0) {
      plan.workspace_bytes = 0;
      plan.options.max_workspace_bytes = 1;
    }
    if (test == 1) plan.restart = 0;
    if (test == 2) ++plan.dimension;
    if (test == 3) plan.options.relative_tolerance = std::numeric_limits<double>::infinity();
    if (test == 4) plan.options.restart = 0;
    if (test == 5) plan.options.max_iterations = 0;
    try {
      (void)generativeqc::response::solve_gmres(
          plan,
          [&](auto input, auto output) {
            ++actions;
            std::copy(input.begin(), input.end(), output.begin());
          },
          rhs);
      std::cerr << "Modified GMRES plan accepted: " << test << '\n';
    } catch (const std::invalid_argument&) {
      ++rejected;
    }
  }
  require(rejected == 6, "mutated plan bypassed validation or the declared workspace budget");
  require(actions == 0, "mutated plan reached its operator");
}

void workspace_covers_restarts_and_optional_diagnostics() {
  // Exercise actual tracked allocation lifetimes rather than duplicating the
  // planner's formula. A manufactured solution supplies an independent oracle;
  // small restarts retain best iterates and optional publications across cycles.
  constexpr std::size_t n = 41;
  DenseOperator matrix{n, std::vector<double>(n * n)};
  std::vector<double> solution(n), rhs(n), initial(n), diagonal(n);
  for (std::size_t i = 0; i < n; ++i) {
    solution[i] = 1.0 + 0.01 * i;
    initial[i] = 0.1 * solution[i];
    diagonal[i] = matrix.values[i * n + i] = 2.0 + 0.07 * i;
    if (i + 1 < n) matrix.values[i * n + i + 1] = 0.15;
    if (i) matrix.values[i * n + i - 1] = -0.1;
  }
  matrix(solution, rhs);
  for (unsigned flags = 0; flags != 4; ++flags) {
    for (const bool exhaust : {false, true}) {
      for (const bool precondition : {false, true}) {
        for (const std::size_t restart : {3UL, 30UL}) {
          GmresOptions options;
          options.restart = restart;
          options.max_iterations = exhaust ? 2 : 80;
          options.relative_tolerance = 1e-13;
          options.true_residual_every = 3;
          options.collect_history = flags & 1;
          options.collect_basis = flags & 2;
          const auto required = generativeqc::response::prepare_gmres(n, options);
          options.max_workspace_bytes = required.workspace_bytes;
          const auto plan = generativeqc::response::prepare_gmres(n, options);
          auto apply = [&](auto input, auto output) { matrix(input, output); };
          const auto preconditioner =
              precondition ? std::span<const double>(diagonal) : std::span<const double>{};
          const auto result =
              generativeqc::response::solve_gmres(plan, apply, rhs, initial, preconditioner);
          require(result.measured_workspace_peak_bytes <= plan.workspace_bytes &&
                      result.measured_workspace_peak_bytes > 0,
                  "restarted/diagnostic GMRES exceeded its admitted numeric storage");
          require(result.history.empty() != options.collect_history &&
                      result.basis.empty() != options.collect_basis,
                  "workspace accounting lost requested diagnostics");
          if (exhaust) {
            require(result.status == GmresStatus::max_iterations,
                    "short solve did not exercise finite exhaustion");
          } else {
            require(result.converged() && (restart != 3 || result.restarts > 0) &&
                        explicit_residual(matrix, result.solution, rhs) < 1e-10,
                    "bounded restarted solve failed the independent residual");
          }
          options.max_workspace_bytes = required.workspace_bytes - 1;
          const auto short_plan = generativeqc::response::prepare_gmres(n, options);
          const auto before = matrix.actions;
          const auto refused =
              generativeqc::response::solve_gmres(short_plan, apply, rhs, initial, preconditioner);
          require(refused.status == GmresStatus::workspace_limit &&
                      refused.measured_workspace_peak_bytes == 0 && matrix.actions == before,
                  "short diagnostic budget allocated storage or invoked the operator");

          // A late operator failure occurs after all iteration arrays and optional
          // diagnostic capacity exist; no failure return may exceed the same cap.
          std::size_t actions = 0;
          const auto failed = generativeqc::response::solve_gmres(
              plan,
              [&](auto input, auto output) {
                matrix(input, output);
                if (++actions == 3) output[0] = std::numeric_limits<double>::quiet_NaN();
              },
              rhs, initial, preconditioner);
          require(failed.status == GmresStatus::nonfinite_operator &&
                      failed.measured_workspace_peak_bytes <= plan.workspace_bytes,
                  "late nonfinite return bypassed bounded GMRES ownership");
        }
      }
    }
  }
}

void response_batch_contract() {
  DenseOperator matrix{2, {2.0, 0.0, 0.0, 3.0}};
  generativeqc::response::LinearResponseProblem problem(
      2, [&](auto input, auto output) { matrix(input, output); });
  GmresOptions options;
  options.relative_tolerance = 1e-13;
  options.restart = 2;
  options.max_iterations = 4;

  const std::array<double, 2> rhs_a{2.0, 3.0};
  const std::array<double, 1> short_rhs{1.0};
  const std::array<double, 2> rhs_b{4.0, -6.0};
  const std::array<double, 2> diagonal{2.0, 3.0};
  const std::array<generativeqc::response::ResponseSolveRequest, 3> requests{
      generativeqc::response::ResponseSolveRequest{rhs_a},
      generativeqc::response::ResponseSolveRequest{short_rhs},
      generativeqc::response::ResponseSolveRequest{rhs_b, {}, diagonal},
  };

  const auto probe = generativeqc::response::prepare_response_batch(
      problem, options, requests.size(), std::numeric_limits<std::size_t>::max());
  const auto exact = generativeqc::response::prepare_response_batch(
      problem, options, requests.size(), probe.peak_numeric_bytes);
  require(exact.admitted, "exact response batch numeric budget was rejected");
  require(exact.retained_solution_bytes == requests.size() * 2 * sizeof(double),
          "response batch retained-solution accounting is wrong");
  require(exact.peak_numeric_bytes ==
              exact.solve_plan.workspace_bytes + (requests.size() - 1) * 2 * sizeof(double),
          "response batch peak does not include prior live solutions");

  const auto batch = generativeqc::response::solve_response_batch(exact, problem, requests);
  require(batch.complete() && batch.responses.size() == requests.size(),
          "response batch did not complete every request");
  require(batch.responses[0].converged() &&
              batch.responses[1].status == GmresStatus::nonfinite_input &&
              batch.responses[2].converged(),
          "one malformed RHS contaminated an independent response request");
  require(std::abs(batch.responses[0].solution[0] - 1.0) < 1e-12 &&
              std::abs(batch.responses[0].solution[1] - 1.0) < 1e-12 &&
              std::abs(batch.responses[2].solution[0] - 2.0) < 1e-12 &&
              std::abs(batch.responses[2].solution[1] + 2.0) < 1e-12,
          "response batch returned a wrong solution");
  require(batch.planned_peak_numeric_bytes == exact.peak_numeric_bytes &&
              batch.retained_solution_bytes == exact.retained_solution_bytes,
          "response batch result lost its numeric-payload accounting");
  require(matrix.actions == batch.responses[0].operator_actions +
                                batch.responses[1].operator_actions +
                                batch.responses[2].operator_actions,
          "response batch operator-action diagnostics are inconsistent");

  DenseOperator blocked_matrix{2, matrix.values};
  generativeqc::response::LinearResponseProblem blocked_problem(
      2, [&](auto input, auto output) { blocked_matrix(input, output); });
  const auto blocked_plan = generativeqc::response::prepare_response_batch(
      blocked_problem, options, requests.size(), probe.peak_numeric_bytes - 1);
  require(!blocked_plan.admitted, "one-byte-short response batch budget was admitted");
  const auto blocked =
      generativeqc::response::solve_response_batch(blocked_plan, blocked_problem, requests);
  require(blocked.status == generativeqc::response::ResponseBatchStatus::workspace_limit &&
              blocked.responses.empty() && blocked_matrix.actions == 0,
          "response batch budget refusal invoked an operator or allocated response results");

  const auto empty_plan = generativeqc::response::prepare_response_batch(problem, options, 0, 0);
  const std::span<const generativeqc::response::ResponseSolveRequest> empty_requests;
  const auto empty =
      generativeqc::response::solve_response_batch(empty_plan, problem, empty_requests);
  require(empty_plan.admitted && empty_plan.peak_numeric_bytes == 0 && empty.complete() &&
              empty.responses.empty(),
          "empty response batch did not remain a zero-work request");

  bool rejected = false;
  auto modified = exact;
  --modified.peak_numeric_bytes;
  const auto actions_before = matrix.actions;
  try {
    (void)generativeqc::response::solve_response_batch(modified, problem, requests);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected && matrix.actions == actions_before,
          "mutated response batch plan reached its operator");
}

void response_batch_diagnostic_storage() {
  for (unsigned flags = 1; flags <= 3; ++flags) {
    DenseOperator matrix{2, {3.0, 0.2, -0.1, 2.0}};
    generativeqc::response::LinearResponseProblem problem(
        2, [&](auto input, auto output) { matrix(input, output); });
    GmresOptions options;
    options.relative_tolerance = 1e-13;
    options.restart = 2;
    options.max_iterations = 8;
    const std::array<double, 2> rhs{3.4, 3.9};
    const std::array<generativeqc::response::ResponseSolveRequest, 2> requests{
        generativeqc::response::ResponseSolveRequest{rhs},
        generativeqc::response::ResponseSolveRequest{rhs},
    };
    const auto without_trace = generativeqc::response::prepare_response_batch(
        problem, options, requests.size(), std::numeric_limits<std::size_t>::max());
    options.collect_history = flags & 1;
    options.collect_basis = flags & 2;
    const auto probe = generativeqc::response::prepare_response_batch(
        problem, options, requests.size(), std::numeric_limits<std::size_t>::max());
    require(probe.peak_numeric_bytes > without_trace.peak_numeric_bytes &&
                probe.retained_diagnostic_bytes > 0,
            "response batch omitted retained diagnostic storage");
    const auto refused_plan = generativeqc::response::prepare_response_batch(
        problem, options, requests.size(), probe.peak_numeric_bytes - 1);
    const auto refused =
        generativeqc::response::solve_response_batch(refused_plan, problem, requests);
    require(!refused.complete() && refused.responses.empty() && matrix.actions == 0,
            "diagnostic batch refusal invoked a callback or published result arrays");
    const auto exact = generativeqc::response::prepare_response_batch(
        problem, options, requests.size(), probe.peak_numeric_bytes);
    const auto result = generativeqc::response::solve_response_batch(exact, problem, requests);
    std::size_t live_bytes = 0, diagnostic_bytes = 0;
    require(result.complete() && result.responses.size() == requests.size(),
            "exact-budget diagnostic batch failed");
    for (const auto& response : result.responses) {
      require(response.converged() && std::abs(response.solution[0] - 1) < 1e-12 &&
                  std::abs(response.solution[1] - 2) < 1e-12,
              "diagnostic collection changed the independently solved system");
      live_bytes += response.solution.get_allocator().counter()->snapshot().live_bytes;
      diagnostic_bytes +=
          (response.history.capacity() + response.basis.capacity()) * sizeof(double);
      require(response.history.empty() != options.collect_history &&
                  response.basis.empty() != options.collect_basis,
              "diagnostic batch lost the requested publication");
    }
    require(diagnostic_bytes <= result.retained_diagnostic_bytes &&
                result.retained_diagnostic_bytes == exact.retained_diagnostic_bytes &&
                live_bytes <= result.retained_solution_bytes + result.retained_diagnostic_bytes &&
                live_bytes <= result.planned_peak_numeric_bytes,
            "live tracked result storage exceeds the batch admission receipt");
    auto modified = exact;
    --modified.retained_diagnostic_bytes;
    bool rejected = false;
    const auto actions_before = matrix.actions;
    try {
      (void)generativeqc::response::solve_response_batch(modified, problem, requests);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected && matrix.actions == actions_before,
            "mutated diagnostic capacity reached the physical operator");
    const auto empty = generativeqc::response::prepare_response_batch(problem, options, 0, 0);
    require(empty.admitted && empty.peak_numeric_bytes == 0 && empty.retained_diagnostic_bytes == 0,
            "empty diagnostic batch reserved result storage");
  }
}

void response_sequence_contract() {
  for (const bool column_major : {false, true}) {
    DenseOperator matrix{3, {4, 1, -1, 0, 3, 2, 1, 0, 2}};
    generativeqc::response::LinearResponseProblem problem(
        3, [&](auto input, auto output) { matrix(input, output); });
    GmresOptions options;
    options.restart = 3;
    options.max_iterations = 16;
    options.relative_tolerance = 1e-12;
    options.collect_history = options.collect_basis = true;
    const std::array<double, 9> storage =
        column_major ? std::array<double, 9>{1.5, -5, 2, 3, -10, 4, 0, 0, 0}
                     : std::array<double, 9>{1.5, 3, 0, -5, -10, 0, 2, 4, 0};
    const auto make_plan = [&](std::size_t budget) {
      return generativeqc::response::prepare_response_sequence(
          3, options, 3, column_major ? 1 : 3, column_major ? 3 : 1, storage.size(), budget);
    };
    const auto probe = make_plan(std::numeric_limits<std::size_t>::max());
    std::vector<GmresStatus> reasons;
    std::vector<std::vector<double>> solutions;
    std::size_t published_actions = 0;
    const auto publish = [&](std::size_t index, const auto& response) {
      require(index == reasons.size(), "response sequence publication order changed");
      reasons.push_back(response.status);
      solutions.emplace_back(response.solution.begin(), response.solution.end());
      published_actions += response.operator_actions;
    };
    const auto exact = make_plan(probe.complete_workspace_bytes);
    const auto result =
        generativeqc::response::solve_response_sequence(exact, problem, storage, publish);
    require(!result.workspace_limited && result.published_count == 3 &&
                result.converged_count == 3 && matrix.actions == result.operator_actions &&
                result.peak_workspace_bytes <= exact.complete_workspace_bytes &&
                result.staging_peak_bytes == (column_major ? 0 : 3 * sizeof(double)),
            "native sequence lost its numerical/work/strided-staging contract");
    for (std::size_t column = 0; column < 3; ++column) {
      const auto factor = column == 0 ? 1.0 : column == 1 ? 2.0 : 0.0;
      require(std::abs(solutions[column][0] - factor) < 1e-12 &&
                  std::abs(solutions[column][1] + 2 * factor) < 1e-12 &&
                  std::abs(solutions[column][2] - 0.5 * factor) < 1e-12,
              "sequence differs from independently solved nonsymmetric equations");
    }
    reasons.clear();
    solutions.clear();
    matrix.actions = published_actions = 0;
    const auto prefix = generativeqc::response::solve_response_sequence(
        make_plan(probe.first_workspace_bytes), problem, storage, publish);
    require(prefix.workspace_limited && prefix.converged_count == 1 &&
                reasons[0] == GmresStatus::converged &&
                reasons[1] == GmresStatus::workspace_limit &&
                reasons[2] == GmresStatus::workspace_limit && solutions[1].empty() &&
                solutions[2].empty() && matrix.actions == published_actions,
            "resource refusal lost its admitted prefix or executed tail operators");
    reasons.clear();
    solutions.clear();
    matrix.actions = published_actions = 0;
    const auto refused = generativeqc::response::solve_response_sequence(
        make_plan(probe.first_workspace_bytes - 1), problem, storage, publish);
    require(refused.workspace_limited && refused.converged_count == 0 &&
                refused.staging_peak_bytes == 0 && matrix.actions == 0 &&
                std::all_of(solutions.begin(), solutions.end(),
                            [](const auto& data) { return data.empty(); }),
            "first-request refusal allocated dimension-sized staging or solutions");
    reasons.clear();
    solutions.clear();
    auto forged = exact;
    --forged.first_workspace_bytes;
    bool rejected = false;
    try {
      (void)generativeqc::response::solve_response_sequence(forged, problem, storage, publish);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected && reasons.empty() && matrix.actions == 0,
            "forged sequence capacity reached publication or the physical operator");
    bool lease_valid = true;
    std::shared_ptr<generativeqc::runtime::AllocationCounter> retained_counter;
    rejected = false;
    try {
      (void)generativeqc::response::solve_response_sequence(
          exact, problem, storage,
          [&](std::size_t index, const auto& response) {
            publish(index, response);
            retained_counter = response.solution.get_allocator().counter();
            lease_valid = false;
          },
          {},
          [&] {
            if (!lease_valid) throw std::runtime_error("stale sequence lease");
          });
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    require(rejected && reasons.size() == 1 && matrix.actions == published_actions &&
                retained_counter && retained_counter->snapshot().live_bytes == 0,
            "stale publication continued the sequence or retained native result storage");
    bool validated_empty = false;
    const auto empty_plan =
        generativeqc::response::prepare_response_sequence(3, options, 0, 0, 0, 0, 0);
    const auto empty = generativeqc::response::solve_response_sequence(
        empty_plan, problem, {}, {}, {}, [&] { validated_empty = true; });
    require(validated_empty && empty.published_count == 0 && empty.peak_workspace_bytes == 0,
            "empty sequence skipped its lease or reserved numeric workspace");
  }
}

void amortized_true_residuals() {
  constexpr std::size_t n = 24;
  DenseOperator matrix{n, std::vector<double>(n * n)};
  std::vector<double> rhs(n), diagonal(n);
  for (std::size_t i = 0; i < n; ++i) {
    diagonal[i] = matrix.values[i * n + i] = 2.0 + 0.04 * i;
    rhs[i] = 0.1 + 0.013 * i;
    if (i) matrix.values[i * n + i - 1] = matrix.values[(i - 1) * n + i] = 0.3;
  }
  GmresOptions options;
  options.relative_tolerance = 0.0;
  options.absolute_tolerance = 1e-11;
  options.restart = n;
  const auto old_plan = generativeqc::response::prepare_gmres(n, options);
  auto apply = [&](auto x, auto y) { matrix(x, y); };
  const auto every = generativeqc::response::solve_gmres(old_plan, apply, rhs, {}, diagonal);
  options.true_residual_every = n;
  const auto plan = generativeqc::response::prepare_gmres(n, options);
  const auto sparse = generativeqc::response::solve_gmres(plan, apply, rhs, {}, diagonal);
  require(every.converged() && sparse.converged(), "deferred residual convergence");
  require(every.iterations == sparse.iterations && sparse.iterations < n,
          "predicted convergence did not trigger an early true residual");
  require(sparse.operator_actions < every.operator_actions &&
              sparse.operator_actions == sparse.iterations + 1,
          "deferred checks did not save exact actions");
  require(explicit_residual(matrix, sparse.solution, rhs) <= options.absolute_tolerance,
          "deferred checks failed independent residual");
  require(plan.workspace_bytes == old_plan.workspace_bytes, "checkpoint policy added workspace");
  const auto workspace = generativeqc::response::resident_gmres_workspace(plan);
  DenseResidentBackend backend{n, workspace.vector_slots, matrix.values};
  const auto unpreconditioned = generativeqc::response::solve_gmres(plan, apply, rhs);
  const auto resident = generativeqc::response::solve_gmres_resident(plan, backend, rhs);
  require(resident.result.converged() &&
              resident.result.iterations == unpreconditioned.iterations &&
              resident.result.operator_actions == unpreconditioned.operator_actions,
          "resident and host checkpoint policies differ");
  require(explicit_residual(matrix, resident.result.solution, rhs) <= options.absolute_tolerance,
          "resident deferred residual gate");

  // An intentionally inconsistent callback predicts exact convergence from
  // its first Arnoldi image. Its real candidate action must still refuse it.
  const auto invalid_plan = generativeqc::response::prepare_gmres(2, options);
  const std::array<double, 2> small_rhs{1.0, 2.0};
  unsigned actions = 0;
  auto inconsistent = [&](auto x, auto y) {
    ++actions;
    for (std::size_t i = 0; i < x.size(); ++i) y[i] = (actions == 1 ? 1.0 : 2.0) * x[i];
  };
  const auto invalid = generativeqc::response::solve_gmres(invalid_plan, inconsistent, small_rhs);
  require(!invalid.converged() && actions >= 2,
          "Hessenberg estimate replaced true residual acceptance");
}

void stable_norm_extremes() {
  const std::array<double, 2> tiny{1e-200, 0.0};
  const std::array<double, 2> large{1e200, 0.0};
  require(generativeqc::response::stable_norm(tiny) == 1e-200,
          "stable norm underflowed a finite vector");
  require(generativeqc::response::stable_norm(large) == 1e200,
          "stable norm overflowed a finite vector");
  bool rejected = false;
  try {
    const std::array<double, 2> impossible{std::numeric_limits<double>::max(),
                                           std::numeric_limits<double>::max()};
    (void)generativeqc::response::stable_norm(impossible);
  } catch (const std::overflow_error&) {
    rejected = true;
  }
  require(rejected, "unrepresentable finite norm was accepted");
}

void physical_hessian_diagonal_preconditioning() {
  constexpr std::size_t dimension = 96;
  DenseOperator hessian{dimension, std::vector<double>(dimension * dimension, 0.0)};
  std::vector<double> diagonal(dimension), rhs(dimension);
  for (std::size_t index = 0; index < dimension; ++index) {
    diagonal[index] = std::pow(10.0, 8.0 * index / (dimension - 1));
    hessian.values[index * dimension + index] = diagonal[index];
    rhs[index] = std::sin(0.7 * (index + 1));
    if (index) {
      const double coupling = 0.02 * std::sqrt(diagonal[index - 1] * diagonal[index]);
      hessian.values[(index - 1) * dimension + index] = coupling;
      hessian.values[index * dimension + index - 1] = coupling;
    }
  }
  GmresOptions options;
  options.relative_tolerance = 0.0;
  options.absolute_tolerance = 1e-11;
  const generativeqc::response::LinearResponseProblem problem(
      dimension, std::ref(hessian), generativeqc::response::LinearResponseSymmetry::Symmetric);
  const auto plan = generativeqc::response::prepare_response(problem, options);
  const auto conditioned = generativeqc::response::solve_response(plan, problem, rhs, {}, diagonal);
  require(conditioned.converged(), "physical-Hessian diagonal did not resolve the response");
  require(explicit_residual(hessian, conditioned.solution, rhs) <= options.absolute_tolerance,
          "preconditioned solve accepted only a scaled residual");
  require(conditioned.workspace_bytes <= options.max_workspace_bytes,
          "diagonal preconditioning exceeded bounded Krylov storage");
}

bool same_bits(std::span<const double> first, std::span<const double> second) {
  if (first.size() != second.size()) return false;
  for (std::size_t index = 0; index < first.size(); ++index)
    if (std::bit_cast<std::uint64_t>(first[index]) != std::bit_cast<std::uint64_t>(second[index]))
      return false;
  return true;
}

void require_same_response(const generativeqc::response::GmresResult& first,
                           const generativeqc::response::GmresResult& second) {
  require(first.status == second.status && same_bits(first.solution, second.solution) &&
              same_bits(first.history, second.history) && same_bits(first.basis, second.basis) &&
              first.residual_norm == second.residual_norm &&
              first.relative_residual == second.relative_residual &&
              first.iterations == second.iterations && first.restarts == second.restarts &&
              first.operator_actions == second.operator_actions &&
              first.preconditioner_actions == second.preconditioner_actions &&
              first.basis_columns == second.basis_columns &&
              first.workspace_bytes == second.workspace_bytes &&
              first.measured_workspace_peak_bytes == second.measured_workspace_peak_bytes,
          "independent scheduling changed a per-RHS numerical trajectory");
}

void independent_response_batch_trajectories() {
  using namespace generativeqc::response;
  for (const std::size_t dimension : {1, 3, 9}) {
    DenseOperator matrix{dimension, std::vector<double>(dimension * dimension)};
    std::vector<double> diagonal(dimension);
    for (std::size_t row = 0; row < dimension; ++row) {
      diagonal[row] = 1.5 + row;
      for (std::size_t column = 0; column < dimension; ++column)
        matrix.values[row * dimension + column] =
            row == column ? diagonal[row] : 0.13 * std::sin(1.0 + row + 3 * column);
    }
    for (const std::size_t width : {1, 2, 3, 4})
      for (const std::size_t count : {0, 1, 2, 3, 4, 5, 7, 9})
        for (const std::size_t restart : {1, 3, 9})
          for (const std::size_t interval : {1, 2, 99}) {
            GmresOptions options;
            options.relative_tolerance = 0.0;
            options.absolute_tolerance = 1e-12;
            options.restart = restart;
            options.max_iterations = 23;
            options.true_residual_every = interval;
            options.collect_history = true;
            options.collect_basis = true;
            const auto numeric = prepare_gmres(dimension, options);
            std::vector<std::vector<double>> rhs(count, std::vector<double>(dimension));
            std::vector<std::vector<double>> guesses(count, std::vector<double>(dimension, 0.17));
            std::vector<ResponseSolveRequest> requests(count);
            std::vector<GmresResult> expected;
            for (std::size_t index = 0; index < count; ++index) {
              for (std::size_t row = 0; row < dimension; ++row)
                for (std::size_t column = 0; column < dimension; ++column)
                  rhs[index][row] += matrix.values[row * dimension + column] *
                                     std::sin(0.7 * (column + 1) * index);
              requests[index].rhs = rhs[index];
              if (index % 3 == 1) requests[index].initial_guess = guesses[index];
              if (index % 2) requests[index].diagonal_preconditioner = diagonal;
              expected.push_back(solve_gmres(numeric, std::ref(matrix), requests[index].rhs,
                                             requests[index].initial_guess,
                                             requests[index].diagonal_preconditioner));
            }
            std::size_t shared_calls = 0, physical_actions = 0, widest = 0;
            const LinearResponseProblem problem(
                dimension, std::ref(matrix), LinearResponseSymmetry::General, {},
                [&](std::span<const LinearAction> actions) {
                  ++shared_calls;
                  physical_actions += actions.size();
                  widest = std::max(widest, actions.size());
                  require(!actions.empty() && actions.size() <= width,
                          "independent operator batch exceeds admitted width");
                  for (const auto& action : actions) matrix(action.input, action.output);
                });
            const auto probe = prepare_response_batch(
                problem, options, count, std::numeric_limits<std::size_t>::max(), width);
            const auto plan =
                prepare_response_batch(problem, options, count, probe.peak_numeric_bytes, width);
            auto result = solve_response_batch(plan, problem, requests);
            require(result.complete() && result.responses.size() == count,
                    "independent response batch lost a request");
            std::size_t expected_actions = 0, live = 0;
            for (std::size_t index = 0; index < count; ++index) {
              require_same_response(expected[index], result.responses[index]);
              expected_actions += result.responses[index].operator_actions;
              const auto counter = result.responses[index].solution.get_allocator().counter();
              const auto retained = counter->snapshot().live_bytes;
              require(retained == sizeof(double) * (result.responses[index].solution.capacity() +
                                                    result.responses[index].history.capacity() +
                                                    result.responses[index].basis.capacity()),
                      "completed independent state retains Krylov scratch");
              live += retained;
              if (result.responses[index].converged()) {
                require(explicit_residual(matrix, result.responses[index].solution, rhs[index]) <=
                            options.absolute_tolerance,
                        "independent response accepted an incorrect physical solution");
                for (std::size_t column = 0; column < dimension; ++column)
                  require(std::abs(result.responses[index].solution[column] -
                                   std::sin(0.7 * (column + 1) * index)) < 1e-10,
                          "independent batch disagrees with known dense-system solution");
              }
            }
            require(physical_actions == expected_actions && live <= plan.peak_numeric_bytes,
                    "independent batch work or retained-resource accounting is wrong");
            if (width > 1 && count >= 4) {
              require(widest > 1 && shared_calls < physical_actions,
                      "independent schedule never shared a physical action");
            }
            if (count) {
              const auto refused = prepare_response_batch(problem, options, count,
                                                          plan.peak_numeric_bytes - 1, width);
              const auto before = matrix.actions;
              require(!solve_response_batch(refused, problem, requests).complete() &&
                          matrix.actions == before,
                      "short simultaneous budget reached the physical operator");
            }
          }
  }
}

void independent_response_batch_failures() {
  using namespace generativeqc::response;
  const std::array<double, 3> first{1.0, 0.0, 0.0}, second{0.0, 1.0, 0.0}, third{0.0, 0.0, 1.0};
  const std::array<double, 1> malformed{1.0};
  std::array<ResponseSolveRequest, 4> requests{
      ResponseSolveRequest{first}, ResponseSolveRequest{second}, ResponseSolveRequest{malformed},
      ResponseSolveRequest{third}};
  GmresOptions options;
  options.absolute_tolerance = 1e-12;
  options.relative_tolerance = 0.0;
  options.collect_history = true;
  options.collect_basis = true;
  const auto numeric = prepare_gmres(3, options);
  const auto bound = gmres_batch_workspace_bytes(numeric, requests.size(), 4);
  std::array<std::size_t, 3> visits{};
  const auto changing = [&](std::span<const LinearAction> actions) {
    for (const auto& action : actions) {
      std::size_t direction = 0;
      while (direction < 3 && action.input[direction] == 0.0) ++direction;
      require(direction < 3, "fixture lost its independent direction");
      const double factor = ++visits[direction] == 1 ? 1.0 : 2.0;
      for (std::size_t index = 0; index < 3; ++index)
        action.output[index] = factor * action.input[index];
    }
  };
  const auto changed = solve_gmres_batch(numeric, changing, requests, 4, bound);
  for (const std::size_t index : {0, 1, 3})
    require(changed[index].status == GmresStatus::breakdown &&
                changed[index].operator_actions == 2 && !changed[index].converged(),
            "batched GMRES certified a stale/predicted residual");
  require(changed[2].status == GmresStatus::nonfinite_input,
          "one malformed RHS contaminated independent states");
  bool cancel = true;
  const auto injected = [&](std::span<const LinearAction> actions) {
    if (cancel) throw std::runtime_error("injected independent-action cancellation");
    for (const auto& action : actions)
      for (std::size_t index = 0; index < 3; ++index)
        action.output[index] = action.input[1] != 0.0 ? std::numeric_limits<double>::quiet_NaN()
                                                      : 2.0 * action.input[index];
  };
  bool threw = false;
  try {
    (void)solve_gmres_batch(numeric, injected, requests, 4, bound);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  require(threw, "independent operator cancellation was swallowed");
  cancel = false;
  const auto recovered = solve_gmres_batch(numeric, injected, requests, 4, bound);
  require(recovered[0].converged() && recovered[3].converged() &&
              recovered[1].status == GmresStatus::nonfinite_operator &&
              recovered[2].status == GmresStatus::nonfinite_input,
          "independent failure/cancellation damaged another RHS or later solve");
  requests[0].right_preconditioner = [](auto, auto output) {
    std::fill(output.begin(), output.end(), std::numeric_limits<double>::infinity());
  };
  const auto invalid_preconditioner = solve_gmres_batch(numeric, injected, requests, 4, bound);
  require(invalid_preconditioner[0].status == GmresStatus::nonfinite_preconditioner &&
              invalid_preconditioner[0].operator_actions == 0 &&
              invalid_preconditioner[3].converged(),
          "nonfinite right preconditioner reached a batched physical action");
  for (const std::size_t width : {0, 5}) {
    threw = false;
    try {
      (void)gmres_batch_workspace_bytes(numeric, 4, width);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "unbounded independent width was accepted");
  }
  threw = false;
  try {
    (void)gmres_batch_workspace_bytes(numeric, std::numeric_limits<std::size_t>::max(), 4);
  } catch (const std::overflow_error&) {
    threw = true;
  }
  require(threw, "independent result retention overflow was accepted");
}
void recycled_response_batch_contract() {
  using namespace generativeqc::response;
  std::size_t actions = 0;
  const LinearResponseProblem problem(3, [&actions](auto input, auto output) {
    ++actions;
    for (std::size_t index = 0; index < input.size(); ++index)
      output[index] = (1 + index) * input[index];
  });
  const std::array<double, 3> first{1, 0, 0}, different{1, 2, 3};
  std::array<ResponseSolveRequest, 3> requests{{{first}, {first}, {different}}};
  GmresOptions options;
  const auto probe =
      recycled_batch_resources(3, options, requests.size(), options.max_workspace_bytes);
  require(probe.admitted && probe.recycle.vector_capacity == 3 && probe.peak_bytes > 0,
          "recycle group did not publish its capacity");
  const auto refused =
      solve_recycled_response_batch(problem, options, requests, probe.peak_bytes - 1);
  require(!refused.complete() && refused.responses.empty() && actions == 0,
          "recycle group used the operator below capacity");
  const auto exact = solve_recycled_response_batch(problem, options, requests, probe.peak_bytes);
  require(exact.complete() && exact.responses.size() == 3 &&
              exact.planned_peak_numeric_bytes == probe.peak_bytes,
          "recycle group did not execute at its exact bound");
  require(exact.responses[0].iterations > 0 && exact.responses[1].iterations == 0 &&
              exact.responses[1].status == GmresStatus::initial_residual,
          "the repeated RHS did not reuse a measured guess");
  for (std::size_t request = 0; request < requests.size(); ++request) {
    const auto& solved = exact.responses[request];
    require(solved.converged() && solved.basis.capacity() == 0,
            "recycled result retained private Arnoldi storage");
    for (std::size_t index = 0; index < first.size(); ++index)
      require(std::abs(solved.solution[index] - requests[request].rhs[index] / (1 + index)) < 1e-12,
              "recycled GMRES disagrees with the analytic solution");
  }
  const auto isolated = solve_recycled_response_batch(problem, options, requests, probe.peak_bytes);
  require(isolated.responses.front().iterations == exact.responses.front().iterations,
          "recycle state escaped its admitted group");
  const auto prior_actions = actions;
  requests.back().initial_guess = first;
  bool rejected = false;
  try {
    (void)solve_recycled_response_batch(problem, options, requests, probe.peak_bytes);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected && actions == prior_actions,
          "an external guess entered the owned recycle schedule");
}
void recycled_rhs_rank_extremes() {
  using generativeqc::response::response_rhs_rank;
  const std::array<double, 6> wide{1e200, 0.0, 0.0, 0.0, 1.0, 1.0};
  require(response_rhs_rank({wide, 2, 3, 0, 3, 1}) == 2,
          "wide RHS rank counted duplicate small columns");
  require(response_rhs_rank({wide, 3, 2, 0, 1, 3}) == 2, "transposing the RHS changed its rank");

  const std::array<double, 9> square{1e300, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0};
  require(response_rhs_rank({square, 3, 3, 0, 3, 1}) == 2,
          "RHS rank lost the small-column Jacobi rotation");

  const std::array<double, 4> subnormal{1.0, 0.0, 0.75, std::numeric_limits<double>::denorm_min()};
  require(response_rhs_rank({subnormal, 2, 2, 0, 2, 1}) == 1,
          "RHS rank did not accept a rotation below double precision");

  const std::array<double, 9> threshold{1e300, 0.0, 0.0, 0.0, 2e-12, 0.0, 0.0, 0.0, 5e-13};
  require(response_rhs_rank({threshold, 3, 3, 8, -3, -1}) == 2,
          "RHS rank changed the absolute tolerance for a reversed view");

  // Tall panel exercising the scale-safe thin-QR reduction path with >300
  // orders of magnitude spread and exact rank deficiency.
  constexpr std::size_t tall_rows = 256;
  constexpr std::size_t tall_cols = 8;
  std::vector<double> tall(tall_rows * tall_cols, 0.0);
  for (std::size_t row = 0; row < tall_rows; ++row) {
    const double x = static_cast<double>(row + 1) / static_cast<double>(tall_rows);
    tall[row * tall_cols + 0] = 1e300 * (row == 0 ? 1.0 : 0.0);
    tall[row * tall_cols + 1] = std::sin(x);
    tall[row * tall_cols + 2] = std::cos(x);
    tall[row * tall_cols + 3] = 2.0 * tall[row * tall_cols + 1] - 0.5 * tall[row * tall_cols + 2];
    tall[row * tall_cols + 4] = 2e-12 * (row == 1 ? 1.0 : 0.0);
    tall[row * tall_cols + 5] = 5e-13 * (row == 2 ? 1.0 : 0.0);
    tall[row * tall_cols + 6] = tall[row * tall_cols + 0];
    tall[row * tall_cols + 7] = 0.0;
  }
  require(response_rhs_rank({tall, tall_rows, tall_cols, 0, tall_cols, 1}) == 4,
          "tall thin-QR RHS rank miscounted extreme-scale rank-deficient panel");
}
}  // namespace

int main() {
  try {
    modified_plans_are_rejected_before_execution();
    resident_krylov_contract();
    resident_controller_executes_same_gmres();
    exact_solve_and_true_residual();
    linear_response_problem_contract();
    response_plan_binding_contract();
    response_action_shape_contract();
    response_callback_preconditioner_contract();
    response_preconditioner_borrow_contract();
    response_problem_assignment_contract();
    response_batch_binding_contract();
    zero_rhs_is_transactional();
    restarted_and_exhausted_paths();
    breakdown_and_nonfinite_paths();
    options_and_workspace_boundaries();
    response_batch_contract();
    response_batch_diagnostic_storage();
    response_sequence_contract();
    recycled_response_batch_contract();
    recycled_rhs_rank_extremes();
    amortized_true_residuals();
    stable_norm_extremes();
    physical_hessian_diagonal_preconditioning();
    measured_workspace_owns_returned_storage();
    workspace_covers_restarts_and_optional_diagnostics();
    independent_response_batch_trajectories();
    independent_response_batch_failures();
    std::cout << "Native GMRES contracts passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
