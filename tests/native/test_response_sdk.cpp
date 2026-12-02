#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "generativeqc/generativeqc.hpp"

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct Operator {
  std::array<double, 9> matrix{{4, 1, -1, 0, 3, 2, 1, 0, 2}};
  std::uint64_t actions{};
  bool fail{}, nonfinite{};
};

generativeqc_status apply(void* data, const double* input, double* output, std::size_t dimension) {
  auto& action = *static_cast<Operator*>(data);
  ++action.actions;
  if (action.fail) return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
  if (dimension != 3) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  for (std::size_t row = 0; row < dimension; ++row) {
    output[row] = 0;
    for (std::size_t column = 0; column < dimension; ++column)
      output[row] += action.matrix[row * dimension + column] * input[column];
  }
  if (action.nonfinite) output[0] = std::numeric_limits<double>::quiet_NaN();
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_response_gmres_descriptor_v1 request() {
  generativeqc_response_gmres_descriptor_v1 descriptor{};
  descriptor.struct_size = sizeof(descriptor);
  descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
  descriptor.dimension = 3;
  descriptor.rtol = 1e-12;
  descriptor.restart = 3;
  descriptor.max_iterations = 16;
  descriptor.max_workspace_bytes = 1 << 20;
  descriptor.reorthogonalize = 2;
  descriptor.true_residual_every = 1;
  descriptor.stagnation_window = 25;
  descriptor.breakdown_tolerance = 1e-14;
  descriptor.stagnation_tolerance = 1e-14;
  descriptor.flags = GENERATIVEQC_RESPONSE_COLLECT_HISTORY | GENERATIVEQC_RESPONSE_COLLECT_BASIS |
                     GENERATIVEQC_RESPONSE_COLLECT_TIMING;
  return descriptor;
}

void run() {
  auto descriptor = request();
  std::uint64_t required = 0;
  generativeqc::check(generativeqc_response_gmres_workspace_v1(&descriptor, &required));
  require(required > 0, "shape-only query failed without arrays/callbacks");
  Operator action;
  std::array<double, 3> rhs{{1.5, -5, 2}};
  descriptor.rhs = rhs.data();
  descriptor.apply = apply;
  descriptor.apply_data = &action;
  descriptor.max_workspace_bytes = required;
  generativeqc::ResponseResult solved(descriptor);
  const auto data = solved.data();
  require(data.converged && data.reason == GENERATIVEQC_RESPONSE_CONVERGED && data.dimension == 3 &&
              data.solution_count == 3,
          "public nonsymmetric response did not converge");
  require(std::abs(data.solution[0] - 1) < 2e-12 && std::abs(data.solution[1] + 2) < 2e-12 &&
              std::abs(data.solution[2] - 0.5) < 2e-12,
          "response differs from independent exact solution");
  require(data.history_count > 0 && data.history[data.history_count - 1] == data.residual_norm &&
              data.operator_actions == action.actions && data.basis_columns > 0 &&
              data.basis_columns <= 3 && data.basis && data.measured_workspace_peak_bytes > 0 &&
              data.measured_workspace_peak_bytes <= required,
          "public numeric/work/trace or exact-budget contract changed");
  for (std::size_t column = 0; column < data.basis_columns; ++column)
    for (std::size_t other = 0; other < data.basis_columns; ++other) {
      double product = 0;
      for (std::size_t row = 0; row < 3; ++row)
        product += data.basis[3 * column + row] * data.basis[3 * other + row];
      require(std::abs(product - (column == other ? 1.0 : 0.0)) < 2e-12,
              "borrowed column-major basis is not orthonormal");
    }

  descriptor.max_workspace_bytes = required - 1;
  const auto before = action.actions;
  generativeqc::ResponseResult refused(descriptor);
  const auto shortage = refused.data();
  require(!shortage.converged && shortage.reason == GENERATIVEQC_RESPONSE_WORKSPACE_LIMIT &&
              !shortage.solution && shortage.solution_count == 0 && !shortage.history &&
              !shortage.basis && shortage.measured_workspace_peak_bytes == 0 &&
              action.actions == before,
          "workspace refusal allocated vectors or invoked the physical callback");
  descriptor.max_workspace_bytes = required;

  auto failure = [&](generativeqc_status expected) {
    auto* output = reinterpret_cast<generativeqc_response_result*>(std::uintptr_t{1});
    const auto status = generativeqc_response_solve_v1(&descriptor, &output);
    require(status == expected && output == nullptr, "failed solve published a result");
  };
  descriptor.abi_version += 1;
  failure(GENERATIVEQC_STATUS_ABI_MISMATCH);
  descriptor.abi_version -= 1;
  descriptor.flags |= 1u << 20;
  failure(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  descriptor.flags &= ~(1u << 20);
  descriptor.rtol = std::numeric_limits<double>::quiet_NaN();
  failure(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  descriptor.rtol = 1e-12;
  action.fail = true;
  failure(GENERATIVEQC_STATUS_NUMERICAL_FAILURE);
  action.fail = false;
  action.nonfinite = true;
  generativeqc::ResponseResult nonfinite(descriptor);
  require(nonfinite.data().reason == GENERATIVEQC_RESPONSE_NONFINITE_OPERATOR &&
              !nonfinite.data().converged,
          "nonfinite action falsely converged");
  action.nonfinite = false;
  descriptor.flags = 0;
  generativeqc::ResponseResult recovered(descriptor);
  require(recovered.data().converged && !recovered.data().history &&
              recovered.data().history_count == 0 && !recovered.data().basis &&
              recovered.data().basis_columns == 0,
          "independent recovery retained an optional trace or failed");

  auto overflow = request();
  overflow.dimension = std::numeric_limits<std::uint64_t>::max();
  required = 123;
  require(generativeqc_response_gmres_workspace_v1(&overflow, &required) ==
                  GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              required == 123,
          "overflowing metadata query changed output or allocated dimension-sized state");

  std::unique_ptr<generativeqc::ResponseResult> retained;
  {
    Operator temporary;
    std::array<double, 3> values{{1.5, -5, 2}};
    auto local = request();
    local.rhs = values.data();
    local.apply = apply;
    local.apply_data = &temporary;
    generativeqc::ResponseResult owner(local);
    retained = std::make_unique<generativeqc::ResponseResult>(std::move(owner));
    values.fill(99);
    temporary.matrix.fill(0);
  }
  require(retained->data().converged && std::abs(retained->data().solution[1] + 2) < 2e-12,
          "native result borrowed destroyed input/callback state or lost move ownership");
}

struct SequenceState {
  Operator action;
  bool lease_valid{true}, fail_publication{}, invalidate_after_publication{};
  std::vector<std::vector<double>> solutions;
  std::vector<std::int32_t> reasons;
  std::uint64_t offered_actions{};
};

generativeqc_status validate_sequence(void* data) {
  return static_cast<SequenceState*>(data)->lease_valid ? GENERATIVEQC_STATUS_SUCCESS
                                                        : GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
}

generativeqc_status publish_sequence(void* data, std::size_t index,
                                     const generativeqc_response_result_view_v1* view) {
  auto& state = *static_cast<SequenceState*>(data);
  try {
    if (index != state.reasons.size() || view->dimension != 3)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    state.offered_actions += view->operator_actions;
    if (state.fail_publication && index == 1) return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    state.reasons.push_back(view->reason);
    if (view->solution_count)
      state.solutions.emplace_back(view->solution, view->solution + view->solution_count);
    else
      state.solutions.emplace_back();
    if (state.invalidate_after_publication) state.lease_valid = false;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return GENERATIVEQC_STATUS_INTERNAL_ERROR;
  }
}

struct RecycledSequenceState {
  Operator action;
  bool lease_valid{true}, fail_publication{};
  std::uint64_t validations{};
  std::vector<std::vector<double>> solutions;
  std::vector<std::int32_t> reasons;
};

generativeqc_status validate_recycled_sequence(void* data) {
  auto& state = *static_cast<RecycledSequenceState*>(data);
  ++state.validations;
  return state.lease_valid ? GENERATIVEQC_STATUS_SUCCESS : GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
}

generativeqc_status publish_recycled_sequence(void* data, std::size_t index,
                                              const generativeqc_response_result_view_v1* view) {
  auto& state = *static_cast<RecycledSequenceState*>(data);
  try {
    if (index != state.reasons.size() || view->dimension != 3)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    if (state.fail_publication && index == 1) return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    state.reasons.push_back(view->reason);
    if (view->solution_count)
      state.solutions.emplace_back(view->solution, view->solution + view->solution_count);
    else
      state.solutions.emplace_back();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return GENERATIVEQC_STATUS_INTERNAL_ERROR;
  }
}

void small_pivot_contracts() {
  for (double scale : {1e-170, -1e-170, 1e-15, 1.0, -1e170, 1e170}) {
    for (bool identity : {false, true}) {
      auto descriptor = request();
      Operator action;
      std::array<double, 3> rhs{{1.5 * scale, -5 * scale, 2 * scale}};
      if (identity) {
        action.matrix = {{scale, 0, 0, 0, scale, 0, 0, 0, scale}};
        rhs = {{scale, -2 * scale, 0.5 * scale}};
      } else {
        // General small operators still need an explicit exact-zero Arnoldi
        // threshold; this repair changes only triangular pivot admission.
        descriptor.breakdown_tolerance = 0;
        for (double& entry : action.matrix) entry *= scale;
      }
      descriptor.rhs = rhs.data();
      descriptor.apply = apply;
      descriptor.apply_data = &action;
      generativeqc::ResponseResult result(descriptor);
      const auto data = result.data();
      require(data.converged && data.relative_residual <= descriptor.rtol &&
                  data.operator_actions == action.actions,
              "finite small pivots changed convergence or actual work");
      require(std::abs(data.solution[0] - 1) < 2e-12 && std::abs(data.solution[1] + 2) < 2e-12 &&
                  std::abs(data.solution[2] - 0.5) < 2e-12,
              "small-pivot solve differs from the independent exact solution");
    }
  }

  auto descriptor = request();
  Operator action;
  descriptor.apply = apply;
  descriptor.apply_data = &action;
  for (bool nonfinite_coefficient : {false, true}) {
    action.matrix.fill(0);
    if (nonfinite_coefficient) action.matrix[0] = 1e-309;
    std::array<double, 3> rhs{{1, 0, 0}};
    descriptor.rhs = rhs.data();
    generativeqc::ResponseResult failed(descriptor);
    require(!failed.data().converged && failed.data().relative_residual == 1 &&
                std::isfinite(failed.data().solution[0]),
            "singular or nonfinite backsolve falsely converged");
  }

  // A sparse physical action can ignore an overflowing nullspace coordinate.
  // Its finite residual must never certify an infinite preconditioned solution.
  std::uint64_t actions = 0;
  std::array<double, 3> rhs{{1, 0, 0}};
  descriptor.rhs = rhs.data();
  descriptor.apply_data = &actions;
  descriptor.apply = [](void* data, const double* input, double* output,
                        std::size_t n) -> generativeqc_status {
    ++*static_cast<std::uint64_t*>(data);
    for (std::size_t i = 0; i < n; ++i)
      require(std::isfinite(input[i]), "operator received a nonfinite solution candidate");
    output[0] = 1e-15 * input[0];
    output[1] = output[2] = 0;
    return GENERATIVEQC_STATUS_SUCCESS;
  };
  std::uint64_t preconditioner_actions = 0;
  descriptor.precondition_data = &preconditioner_actions;
  descriptor.precondition = [](void* data, const double* input, double* output,
                               std::size_t) -> generativeqc_status {
    ++*static_cast<std::uint64_t*>(data);
    output[0] = input[0];
    output[1] = 1e300 * input[0];
    output[2] = 0;
    return GENERATIVEQC_STATUS_SUCCESS;
  };
  for (bool with_guess : {false, true}) {
    actions = preconditioner_actions = 0;
    const std::array<double, 3> guess{{0, 3, 0}};
    descriptor.initial_guess = with_guess ? guess.data() : nullptr;
    generativeqc::ResponseResult overflowed_candidate(descriptor);
    const auto failed = overflowed_candidate.data();
    require(!failed.converged && failed.reason == GENERATIVEQC_RESPONSE_BREAKDOWN &&
                failed.relative_residual == 1 && failed.residual_norm == 1 &&
                failed.operator_actions == actions &&
                failed.preconditioner_actions == preconditioner_actions,
            "overflowed candidate changed failure status, residual or actual work");
    for (std::size_t index = 0; index < guess.size(); ++index)
      require(failed.solution[index] == (with_guess ? guess[index] : 0),
              "overflowed candidate did not retain the last finite iterate");
  }
}

void sequence_contract() {
  SequenceState state;
  std::array<double, 9> storage{1.5, 3, 0, -5, -10, 0, 2, 4, 0};
  generativeqc_response_sequence_descriptor_v1 descriptor{};
  descriptor.struct_size = sizeof(descriptor);
  descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
  descriptor.gmres = request();
  descriptor.gmres.rhs = storage.data();
  descriptor.gmres.apply = apply;
  descriptor.gmres.apply_data = &state.action;
  descriptor.rhs_count = descriptor.row_stride = 3;
  descriptor.column_stride = 1;
  descriptor.rhs_element_count = storage.size();
  descriptor.max_numeric_bytes = 1 << 20;
  descriptor.validate = validate_sequence;
  descriptor.validate_data = &state;
  descriptor.publish = publish_sequence;
  descriptor.publish_data = &state;
  auto metadata = descriptor;
  metadata.gmres.rhs = nullptr;
  metadata.gmres.apply = nullptr;
  metadata.publish = nullptr;
  metadata.validate = nullptr;
  std::uint64_t first = 0, complete = 0;
  generativeqc::check(generativeqc_response_sequence_workspace_v1(&metadata, &first, &complete));
  require(first > 0 && complete > first,
          "sequence metadata query requires pointers or lost retention");
  generativeqc_response_sequence_summary_v1 summary{};
  summary.struct_size = sizeof(summary);
  summary.abi_version = GENERATIVEQC_ABI_VERSION;
  descriptor.max_numeric_bytes = first - 1;
  generativeqc::check(generativeqc_response_sequence_solve_v1(&descriptor, &summary));
  require(summary.workspace_limited && summary.published_count == 3 &&
              summary.staging_peak_bytes == 0 && state.action.actions == 0 &&
              state.solutions[0].empty() && state.solutions[1].empty() &&
              state.solutions[2].empty(),
          "public sequence budget refusal allocated native staging/results or executed physics");
  state.solutions.clear();
  state.reasons.clear();
  descriptor.max_numeric_bytes = first;
  generativeqc::check(generativeqc_response_sequence_solve_v1(&descriptor, &summary));
  require(summary.workspace_limited && summary.converged_count == 1 &&
              state.reasons[0] == GENERATIVEQC_RESPONSE_CONVERGED &&
              state.reasons[1] == GENERATIVEQC_RESPONSE_WORKSPACE_LIMIT &&
              state.reasons[2] == GENERATIVEQC_RESPONSE_WORKSPACE_LIMIT &&
              summary.operator_actions == state.action.actions,
          "public sequence failed to preserve its budget-admitted prefix");
  require(std::abs(state.solutions[0][0] - 1) < 1e-12 &&
              std::abs(state.solutions[0][1] + 2) < 1e-12 &&
              std::abs(state.solutions[0][2] - 0.5) < 1e-12,
          "public sequence differs from independent nonsymmetric solution");
  state.solutions.clear();
  state.reasons.clear();
  state.action.actions = state.offered_actions = 0;
  descriptor.max_numeric_bytes = complete;
  generativeqc::check(generativeqc_response_sequence_solve_v1(&descriptor, &summary));
  require(!summary.workspace_limited && summary.converged_count == 3 &&
              summary.staging_peak_bytes == 3 * sizeof(double) &&
              summary.operator_actions == state.action.actions &&
              std::abs(state.solutions[1][1] + 4) < 1e-12 && state.solutions[2][0] == 0,
          "public complete sequence lost its numeric/work/staging publication");
  const auto reset = [&] {
    state.solutions.clear();
    state.reasons.clear();
    state.action.actions = state.offered_actions = 0;
    summary.published_count = 777;
  };
  reset();
  descriptor.rhs_element_count -= 1;
  require(generativeqc_response_sequence_solve_v1(&descriptor, &summary) ==
                  GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              summary.published_count == 777 && state.action.actions == 0 && state.reasons.empty(),
          "invalid RHS extent published a summary or executed a callback");
  descriptor.rhs_element_count += 1;
  metadata.rhs_element_count = std::numeric_limits<std::uint64_t>::max();
  const auto saved_first = first, saved_complete = complete;
  require(generativeqc_response_sequence_workspace_v1(&metadata, &first, &complete) ==
                  GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              first == saved_first && complete == saved_complete,
          "overflowing sequence extent changed query outputs");
  state.fail_publication = true;
  require(generativeqc_response_sequence_solve_v1(&descriptor, &summary) ==
                  GENERATIVEQC_STATUS_NUMERICAL_FAILURE &&
              summary.published_count == 777 && state.reasons.size() == 1 &&
              state.action.actions == state.offered_actions,
          "publication failure continued physics or published a success summary");
  reset();
  state.fail_publication = false;
  state.invalidate_after_publication = true;
  require(generativeqc_response_sequence_solve_v1(&descriptor, &summary) ==
                  GENERATIVEQC_STATUS_NUMERICAL_FAILURE &&
              summary.published_count == 777 && state.reasons.size() == 1 &&
              state.action.actions == state.offered_actions,
          "stale lease after publication reached later requests");
  reset();
  state.invalidate_after_publication = false;
  state.lease_valid = true;
  descriptor.rhs_count = descriptor.row_stride = descriptor.column_stride = 0;
  descriptor.rhs_element_count = descriptor.max_numeric_bytes = 0;
  descriptor.gmres.rhs = nullptr;
  descriptor.gmres.apply = nullptr;
  descriptor.publish = nullptr;
  generativeqc::check(generativeqc_response_sequence_solve_v1(&descriptor, &summary));
  require(summary.published_count == 0 && summary.peak_workspace_bytes == 0 &&
              summary.staging_peak_bytes == 0 && state.action.actions == 0,
          "empty sequence required callbacks/storage or performed physics");
  state.lease_valid = false;
  summary.published_count = 777;
  require(generativeqc_response_sequence_solve_v1(&descriptor, &summary) ==
                  GENERATIVEQC_STATUS_NUMERICAL_FAILURE &&
              summary.published_count == 777,
          "empty sequence skipped the live reference lease");
}

void recycled_sequence_contract() {
  RecycledSequenceState state;
  std::array<double, 9> rhs{{1.5, 3.0, 0.0, -5.0, -10.0, 0.0, 2.0, 4.0, 0.0}};
  std::array<std::uint64_t, 3> recycled_counts{}, workspace{};
  std::array<double, 3> recycling_seconds{};
  generativeqc_response_recycled_sequence_descriptor_v1 descriptor{};
  descriptor.struct_size = sizeof(descriptor);
  descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
  descriptor.gmres = request();
  descriptor.gmres.flags =
      GENERATIVEQC_RESPONSE_COLLECT_HISTORY | GENERATIVEQC_RESPONSE_COLLECT_TIMING;
  descriptor.gmres.apply = apply;
  descriptor.gmres.apply_data = &state.action;
  descriptor.rhs.struct_size = sizeof(descriptor.rhs);
  descriptor.rhs.abi_version = GENERATIVEQC_ABI_VERSION;
  descriptor.rhs.storage = rhs.data();
  descriptor.rhs.element_count = rhs.size();
  descriptor.rhs.rows = 3;
  descriptor.rhs.columns = 3;
  descriptor.rhs.row_stride = 3;
  descriptor.rhs.column_stride = 1;
  descriptor.max_numeric_bytes = 1 << 20;
  descriptor.recycled_vector_counts = recycled_counts.data();
  descriptor.workspace_bytes = workspace.data();
  descriptor.recycling_seconds = recycling_seconds.data();
  descriptor.validate = validate_recycled_sequence;
  descriptor.validate_data = &state;
  descriptor.publish = publish_recycled_sequence;
  descriptor.publish_data = &state;
  generativeqc_response_recycled_sequence_summary_v1 summary{};
  summary.struct_size = sizeof(summary);
  summary.abi_version = GENERATIVEQC_ABI_VERSION;
  generativeqc::check(generativeqc_response_recycled_sequence_solve_v1(&descriptor, &summary));
  require(!summary.workspace_limited && summary.published_count == 3 &&
              summary.converged_count == 3 && summary.rhs_rank == 1 && summary.rank_deficient_rhs &&
              summary.operator_actions == state.action.actions && state.reasons.size() == 3 &&
              state.validations >= 8,
          "native recycled sequence lost rank, validation or actual-work accounting");
  require(recycled_counts[0] == 0 && recycled_counts[1] > 0 && recycled_counts[2] > 0 &&
              workspace[0] > 0 && workspace[1] > 0 && recycling_seconds[0] >= 0.0,
          "native recycled sequence failed per-RHS recycle diagnostics");
  require(state.reasons[0] == GENERATIVEQC_RESPONSE_CONVERGED &&
              (state.reasons[1] == GENERATIVEQC_RESPONSE_INITIAL_RESIDUAL ||
               state.reasons[1] == GENERATIVEQC_RESPONSE_CONVERGED) &&
              state.reasons[2] == GENERATIVEQC_RESPONSE_INITIAL_RESIDUAL,
          "native recycle projection did not preserve exact/zero initial residuals");
  const std::array<double, 3> expected{{1.0, -2.0, 0.5}};
  for (std::size_t row = 0; row < 3; ++row) {
    require(std::abs(state.solutions[0][row] - expected[row]) < 2e-12 &&
                std::abs(state.solutions[1][row] - 2.0 * expected[row]) < 2e-12 &&
                state.solutions[2][row] == 0.0,
            "native recycled sequence differs from the exact nonsymmetric solution");
  }
  for (std::size_t column = 0; column < 3; ++column) {
    const auto scale = column == 0 ? 1.0 : column == 1 ? 2.0 : 0.0;
    const std::array<double, 3> b{{1.5 * scale, -5.0 * scale, 2.0 * scale}};
    for (std::size_t row = 0; row < 3; ++row) {
      double image = 0.0;
      for (std::size_t inner = 0; inner < 3; ++inner)
        image += state.action.matrix[row * 3 + inner] * state.solutions[column][inner];
      require(std::abs(b[row] - image) <= 1e-12,
              "published solution failed an independent true-residual check");
    }
  }

  state.solutions.clear();
  state.reasons.clear();
  state.fail_publication = true;
  state.action.actions = 0;
  summary.published_count = 777;
  require(generativeqc_response_recycled_sequence_solve_v1(&descriptor, &summary) ==
                  GENERATIVEQC_STATUS_NUMERICAL_FAILURE &&
              summary.published_count == 777 && state.reasons.size() == 1,
          "native recycled publication failure continued or committed a summary");

  state.fail_publication = false;
  state.solutions.clear();
  state.reasons.clear();
  state.action.actions = 0;
  descriptor.max_numeric_bytes = 1;
  generativeqc::check(generativeqc_response_recycled_sequence_solve_v1(&descriptor, &summary));
  require(
      summary.workspace_limited && summary.published_count == 3 && summary.converged_count == 0 &&
          state.action.actions == 0 &&
          std::all_of(state.reasons.begin(), state.reasons.end(),
                      [](auto reason) { return reason == GENERATIVEQC_RESPONSE_WORKSPACE_LIMIT; }),
      "native recycled rank-workspace refusal reached physics or lost diagnostics");

  state.reasons.clear();
  summary.published_count = 777;
  descriptor.max_numeric_bytes = 1 << 20;
  descriptor.rhs.abi_version += 1;
  require(generativeqc_response_recycled_sequence_solve_v1(&descriptor, &summary) ==
                  GENERATIVEQC_STATUS_ABI_MISMATCH &&
              summary.published_count == 777 && state.reasons.empty() && state.action.actions == 0,
          "recycled sequence accepted a nested ABI mismatch or changed output");
  descriptor.rhs.abi_version -= 1;
  descriptor.gmres.initial_guess = rhs.data();
  require(generativeqc_response_recycled_sequence_solve_v1(&descriptor, &summary) ==
                  GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              summary.published_count == 777 && state.reasons.empty() && state.action.actions == 0,
          "recycled sequence accepted unsupported initial guesses or changed output");
}

void recycled_sequence_v2_contract() {
  generativeqc_response_recycle_descriptor_v1 recycle_desc{};
  recycle_desc.struct_size = sizeof(recycle_desc);
  recycle_desc.abi_version = GENERATIVEQC_ABI_VERSION;
  recycle_desc.dimension = 3;
  recycle_desc.max_vectors = 3;
  recycle_desc.max_retained_bytes = 1 << 16;
  generativeqc_response_recycle* recycle = nullptr;
  generativeqc::check(generativeqc_response_recycle_create_v1(&recycle_desc, &recycle));
  struct RecycleGuard {
    generativeqc_response_recycle* handle;
    ~RecycleGuard() { generativeqc_response_recycle_destroy(handle); }
  } guard{recycle};

  RecycledSequenceState state;
  const std::array<double, 6> rhs{{1.5, 3.0, -5.0, -10.0, 2.0, 4.0}};
  std::array<std::uint64_t, 2> recycled_counts{};
  std::array<std::uint64_t, 2> workspace{};
  std::array<double, 2> recycling_seconds{};

  generativeqc_response_recycled_sequence_descriptor_v2 descriptor{};
  descriptor.struct_size = sizeof(descriptor);
  descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
  descriptor.gmres = request();
  descriptor.gmres.apply = apply;
  descriptor.gmres.apply_data = &state.action;
  descriptor.rhs = {
      sizeof(descriptor.rhs), GENERATIVEQC_ABI_VERSION, rhs.data(), rhs.size(), 3, 2, 0, 2, 1};
  descriptor.max_numeric_bytes = 1 << 20;
  descriptor.recycle = recycle;
  descriptor.expected_generation = 0;
  descriptor.max_vectors = 3;
  descriptor.max_retained_bytes = 1 << 16;
  descriptor.recycled_vector_counts = recycled_counts.data();
  descriptor.workspace_bytes = workspace.data();
  descriptor.recycling_seconds = recycling_seconds.data();
  descriptor.validate = validate_recycled_sequence;
  descriptor.validate_data = &state;
  descriptor.publish = publish_recycled_sequence;
  descriptor.publish_data = &state;

  generativeqc_response_recycled_sequence_summary_v2 summary{};
  summary.struct_size = sizeof(summary);
  summary.abi_version = GENERATIVEQC_ABI_VERSION;
  generativeqc::check(generativeqc_response_recycled_sequence_solve_v2(&descriptor, &summary));
  require(!summary.workspace_limited && summary.published_count == 2 &&
              summary.converged_count == 2 && summary.final_recycle_generation == 2 &&
              recycled_counts[0] == 0 && recycled_counts[1] > 0,
          "v2 external recycle solve did not populate and advance the caller handle");

  // Reusing the updated handle with stale generation must fail closed before physics.
  state.action.actions = 0;
  state.reasons.clear();
  state.solutions.clear();
  descriptor.expected_generation = 0;
  require(generativeqc_response_recycled_sequence_solve_v2(&descriptor, &summary) ==
                  GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              state.action.actions == 0 && state.reasons.empty(),
          "v2 external recycle solve accepted a stale generation");

  // Reusing with current generation reuses vectors immediately on column 0.
  descriptor.expected_generation = summary.final_recycle_generation;
  generativeqc::check(generativeqc_response_recycled_sequence_solve_v2(&descriptor, &summary));
  require(summary.converged_count == 2 && recycled_counts[0] > 0 &&
              summary.final_recycle_generation == 4,
          "v2 second call did not reuse retained vectors from the caller handle");
}

void block_solve_contract() {
  RecycledSequenceState state;
  // Two independent columns: b0 = A*[1, -2, 0.5], b1 = A*[-0.5, 1, 2].
  const std::array<double, 6> rhs{{1.5, -3.0, -5.0, 7.0, 2.0, 3.5}};
  generativeqc_response_block_descriptor_v1 descriptor{};
  descriptor.struct_size = sizeof(descriptor);
  descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
  descriptor.gmres = request();
  descriptor.gmres.apply = apply;
  descriptor.gmres.apply_data = &state.action;
  descriptor.rhs = {
      sizeof(descriptor.rhs), GENERATIVEQC_ABI_VERSION, rhs.data(), rhs.size(), 3, 2, 0, 2, 1};
  descriptor.max_numeric_bytes = 1 << 20;
  descriptor.validate = validate_recycled_sequence;
  descriptor.validate_data = &state;
  descriptor.publish = publish_recycled_sequence;
  descriptor.publish_data = &state;

  std::uint64_t required = 0;
  generativeqc::check(generativeqc_response_block_workspace_v1(&descriptor, &required));
  require(required > 0, "block workspace query returned zero for nonempty RHS");

  descriptor.max_numeric_bytes = required;
  generativeqc_response_block_summary_v1 summary{};
  summary.struct_size = sizeof(summary);
  summary.abi_version = GENERATIVEQC_ABI_VERSION;
  generativeqc::check(generativeqc_response_block_solve_v1(&descriptor, &summary));
  require(!summary.workspace_limited && !summary.rank_deficient_rhs && summary.rhs_rank == 2 &&
              summary.published_count == 2 && summary.converged_count == 2 &&
              summary.operator_actions == state.action.actions &&
              summary.peak_workspace_bytes == required,
          "native block GMRES summary or work accounting failed");
  const std::array<std::array<double, 3>, 2> expected{{{1.0, -2.0, 0.5}, {-0.5, 1.0, 2.0}}};
  for (std::size_t col = 0; col < 2; ++col) {
    for (std::size_t row = 0; row < 3; ++row) {
      require(std::abs(state.solutions[col][row] - expected[col][row]) < 2e-11,
              "native block GMRES solution differs from exact nonsymmetric inverse");
    }
  }

  // Exact 1-byte-below refusal performs zero operator actions.
  state.solutions.clear();
  state.reasons.clear();
  state.action.actions = 0;
  descriptor.max_numeric_bytes = required - 1;
  generativeqc::check(generativeqc_response_block_solve_v1(&descriptor, &summary));
  require(summary.workspace_limited && summary.converged_count == 0 &&
              summary.published_count == 2 && state.action.actions == 0 &&
              state.reasons[0] == GENERATIVEQC_RESPONSE_WORKSPACE_LIMIT &&
              state.reasons[1] == GENERATIVEQC_RESPONSE_WORKSPACE_LIMIT,
          "block workspace refusal executed operator or lost diagnostics");

  // Preconditioned block requests are explicitly rejected.
  descriptor.max_numeric_bytes = required;
  descriptor.gmres.precondition = apply;
  require(generativeqc_response_block_solve_v1(&descriptor, &summary) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "block GMRES accepted unsupported preconditioner");
}

}  // namespace

int main() {
  try {
    run();
    sequence_contract();
    recycled_sequence_contract();
    recycled_sequence_v2_contract();
    block_solve_contract();
    small_pivot_contracts();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
