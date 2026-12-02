#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

#include "api/precision_fleet_execution.h"
#include "generativeqc/precision_admission.h"

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct State {
  std::array<std::uint32_t, 6> events{};
  std::size_t count{};
  bool retry{}, qualified{}, audit{}, verification{};
  int throws{-1};
};

int operation(void* opaque, std::uint32_t event, std::uint32_t* decision) {
  auto& state = *static_cast<State*>(opaque);
  require(state.count < state.events.size(), "unbounded precision operations");
  state.events[state.count++] = event;
  if (event == static_cast<std::uint32_t>(state.throws)) throw std::bad_alloc();
  *decision = 0;
  switch (event) {
    case GENERATIVEQC_PRECISION_EXECUTE_CANDIDATE:
      if (state.retry) return GENERATIVEQC_PRECISION_CALLBACK_RETRY;
      break;
    case GENERATIVEQC_PRECISION_CLASSIFY_CANDIDATE:
      *decision = state.qualified;
      break;
    case GENERATIVEQC_PRECISION_EXECUTE_AUDIT:
      *decision = state.audit;
      break;
    case GENERATIVEQC_PRECISION_VERIFY_FALLBACK:
      *decision = state.verification;
      break;
  }
  return GENERATIVEQC_PRECISION_CALLBACK_SUCCESS;
}

void execute_contract() {
  generativeqc_precision_execution_context_v1 context{sizeof(context), GENERATIVEQC_ABI_VERSION, 1,
                                                      0};
  for (const bool retry : {false, true}) {
    for (const bool qualified : {false, true}) {
      for (const bool audit : {false, true}) {
        for (const bool verification : {false, true}) {
          State state{};
          state.retry = retry;
          state.qualified = qualified;
          state.audit = audit;
          state.verification = verification;
          generativeqc_precision_execution_receipt_v1 output{sizeof(output),
                                                             GENERATIVEQC_ABI_VERSION};
          require(generativeqc_precision_execution_run_v1(&context, operation, &state, &output) ==
                      GENERATIVEQC_STATUS_SUCCESS,
                  "valid precision schedule failed");
          require(state.events[0] == GENERATIVEQC_PRECISION_EXECUTE_CANDIDATE,
                  "candidate was not first");
          if (retry)
            require(state.events[1] == GENERATIVEQC_PRECISION_EXECUTE_FP64_FALLBACK,
                    "retry did not preserve its explicit FP64 role");
          const auto expected = qualified      ? GENERATIVEQC_PRECISION_EXECUTION_QUALIFIED
                                : audit        ? GENERATIVEQC_PRECISION_EXECUTION_AUDITED
                                : verification ? GENERATIVEQC_PRECISION_EXECUTION_VERIFIED
                                               : GENERATIVEQC_PRECISION_EXECUTION_REJECTED;
          require(output.outcome == static_cast<std::uint32_t>(expected),
                  "scientific audit disposition changed");
          require(state.count == (qualified ? 2u
                                  : audit   ? 4u
                                            : 5u) +
                                     retry,
                  "audit/verification work was repeated or skipped");
          if (!qualified)
            require(state.events[2 + retry] == GENERATIVEQC_PRECISION_RELEASE_CANDIDATE &&
                        state.events[3 + retry] == GENERATIVEQC_PRECISION_EXECUTE_AUDIT,
                    "audit preceded candidate release");
        }
      }
    }
  }
  for (const auto event :
       {GENERATIVEQC_PRECISION_EXECUTE_CANDIDATE, GENERATIVEQC_PRECISION_CLASSIFY_CANDIDATE,
        GENERATIVEQC_PRECISION_RELEASE_CANDIDATE, GENERATIVEQC_PRECISION_EXECUTE_AUDIT,
        GENERATIVEQC_PRECISION_VERIFY_FALLBACK}) {
    State state{};
    state.throws = event;
    generativeqc_precision_execution_receipt_v1 output{sizeof(output), GENERATIVEQC_ABI_VERSION};
    require(generativeqc_precision_execution_run_v1(&context, operation, &state, &output) ==
                GENERATIVEQC_STATUS_INTERNAL_ERROR,
            "C++ callback exception escaped or became retry eligibility");
    require(output.outcome == GENERATIVEQC_PRECISION_EXECUTION_FAILED &&
                state.events[state.count - 1] == static_cast<std::uint32_t>(event),
            "scientific work continued after callback exception");
  }
}

void candidate_action_contract() {
  struct Case {
    std::uint32_t policy;
    std::uint32_t status;
    std::uint32_t action;
  };
  const std::array cases{
      Case{GENERATIVEQC_PRECISION_CANDIDATE_RETRY_DISABLED, GENERATIVEQC_STATUS_SUCCESS,
           GENERATIVEQC_PRECISION_CANDIDATE_ACTION_VALIDATE},
      Case{GENERATIVEQC_PRECISION_CANDIDATE_RETRY_DISABLED, GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
           GENERATIVEQC_PRECISION_CANDIDATE_ACTION_PRESERVE_FAILURE},
      Case{GENERATIVEQC_PRECISION_CANDIDATE_RETRY_BUDGET_FOCK,
           GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
           GENERATIVEQC_PRECISION_CANDIDATE_ACTION_RETRY_FP64},
      Case{GENERATIVEQC_PRECISION_CANDIDATE_RETRY_BUDGET_FOCK, GENERATIVEQC_STATUS_OUT_OF_MEMORY,
           GENERATIVEQC_PRECISION_CANDIDATE_ACTION_PRESERVE_FAILURE},
      Case{GENERATIVEQC_PRECISION_CANDIDATE_RETRY_BUDGET_FOCK, GENERATIVEQC_STATUS_INVALID_ARGUMENT,
           GENERATIVEQC_PRECISION_CANDIDATE_ACTION_PRESERVE_FAILURE},
      Case{GENERATIVEQC_PRECISION_CANDIDATE_RETRY_BUDGET_FOCK, GENERATIVEQC_STATUS_NOT_CONVERGED,
           GENERATIVEQC_PRECISION_CANDIDATE_ACTION_PRESERVE_FAILURE},
  };
  for (const auto& test : cases) {
    generativeqc_precision_candidate_action_context_v1 context{
        sizeof(context), GENERATIVEQC_ABI_VERSION, test.policy, test.status};
    generativeqc_precision_candidate_action_v1 output{sizeof(output), GENERATIVEQC_ABI_VERSION};
    require(generativeqc_precision_candidate_action_query_v1(&context, &output) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "valid candidate-action query failed");
    require(output.policy_version == 1 && output.action == test.action,
            "native candidate-action policy widened or lost eligibility");
  }

  generativeqc_precision_candidate_action_context_v1 invalid{
      sizeof(invalid), GENERATIVEQC_ABI_VERSION, GENERATIVEQC_PRECISION_CANDIDATE_RETRY_BUDGET_FOCK,
      GENERATIVEQC_STATUS_RESOURCE_LIMIT + 1};
  generativeqc_precision_candidate_action_v1 output{sizeof(output), GENERATIVEQC_ABI_VERSION, 91,
                                                    92};
  require(generativeqc_precision_candidate_action_query_v1(&invalid, &output) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "unknown candidate status was accepted");
  require(output.policy_version == 91 && output.action == 92,
          "failed candidate-action query modified its output");
  invalid.retry_policy = GENERATIVEQC_PRECISION_CANDIDATE_RETRY_BUDGET_FOCK + 1;
  invalid.candidate_status = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
  require(generativeqc_precision_candidate_action_query_v1(&invalid, &output) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "unknown candidate retry policy was accepted");
  require(output.policy_version == 91 && output.action == 92,
          "invalid retry policy modified candidate-action output");
}

void audit_seed_action_contract() {
  struct Case {
    std::uint32_t role;
    std::uint32_t present;
    std::uint32_t matches;
    std::uint32_t action;
  };
  const std::array cases{
      Case{GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_AUDIT, 0, 0,
           GENERATIVEQC_PRECISION_AUDIT_SEED_ACTION_COLD},
      Case{GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_AUDIT, 1, 1,
           GENERATIVEQC_PRECISION_AUDIT_SEED_ACTION_RESTORE},
      Case{GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_AUDIT, 1, 0,
           GENERATIVEQC_PRECISION_AUDIT_SEED_ACTION_DROP_STALE},
      Case{GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_FALLBACK_VERIFICATION, 0, 0,
           GENERATIVEQC_PRECISION_AUDIT_SEED_ACTION_COLD},
      Case{GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_FALLBACK_VERIFICATION, 1, 1,
           GENERATIVEQC_PRECISION_AUDIT_SEED_ACTION_KEEP_COLD},
      Case{GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_FALLBACK_VERIFICATION, 1, 0,
           GENERATIVEQC_PRECISION_AUDIT_SEED_ACTION_DROP_STALE},
  };
  for (const auto& test : cases) {
    generativeqc_precision_audit_seed_action_context_v1 context{
        sizeof(context), GENERATIVEQC_ABI_VERSION, test.role, test.present, test.matches};
    generativeqc_precision_audit_seed_action_v1 output{sizeof(output), GENERATIVEQC_ABI_VERSION};
    require(generativeqc_precision_audit_seed_action_query_v1(&context, &output) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "valid audit-seed action query failed");
    require(output.policy_version == 1 && output.action == test.action,
            "native audit-seed action violated role/identity disposition");
  }

  generativeqc_precision_audit_seed_action_context_v1 invalid{
      sizeof(invalid), GENERATIVEQC_ABI_VERSION, GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_AUDIT, 0,
      1};
  generativeqc_precision_audit_seed_action_v1 output{sizeof(output), GENERATIVEQC_ABI_VERSION, 71,
                                                     72};
  require(generativeqc_precision_audit_seed_action_query_v1(&invalid, &output) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "identity match without a seed was accepted");
  require(output.policy_version == 71 && output.action == 72,
          "failed audit-seed query modified output");
  invalid.identity_matches = 0;
  invalid.seed_present = 2;
  require(generativeqc_precision_audit_seed_action_query_v1(&invalid, &output) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "malformed audit-seed presence was accepted");
  invalid.seed_present = 0;
  invalid.role = GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_FALLBACK_VERIFICATION + 1;
  require(generativeqc_precision_audit_seed_action_query_v1(&invalid, &output) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "unknown audit-seed role was accepted");
  require(output.policy_version == 71 && output.action == 72,
          "invalid audit-seed facts modified output");
}

void audit_seed_capture_contract() {
  for (std::uint32_t role = GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_AUDIT;
       role <= GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_FALLBACK_VERIFICATION; ++role) {
    for (std::uint32_t succeeded = 0; succeeded <= 1; ++succeeded) {
      for (std::uint32_t updates = 0; updates <= 1; ++updates) {
        generativeqc_precision_audit_seed_capture_context_v1 context{
            sizeof(context), GENERATIVEQC_ABI_VERSION, role, succeeded, updates};
        generativeqc_precision_audit_seed_capture_v1 output{sizeof(output),
                                                            GENERATIVEQC_ABI_VERSION};
        require(generativeqc_precision_audit_seed_capture_query_v1(&context, &output) ==
                    GENERATIVEQC_STATUS_SUCCESS,
                "valid audit-seed capture query failed");
        const auto expected =
            role == GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_AUDIT && succeeded && updates
                ? GENERATIVEQC_PRECISION_AUDIT_SEED_CAPTURE_RETAIN
                : GENERATIVEQC_PRECISION_AUDIT_SEED_CAPTURE_SKIP;
        require(output.policy_version == 1 && output.decision == expected,
                "native audit-seed capture policy violated role/success/update facts");
      }
    }
  }

  generativeqc_precision_audit_seed_capture_context_v1 invalid{
      sizeof(invalid), GENERATIVEQC_ABI_VERSION,
      GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_FALLBACK_VERIFICATION + 1, 1, 1};
  generativeqc_precision_audit_seed_capture_v1 output{sizeof(output), GENERATIVEQC_ABI_VERSION, 71,
                                                      72};
  require(generativeqc_precision_audit_seed_capture_query_v1(&invalid, &output) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "unknown audit-seed capture role was accepted");
  require(output.policy_version == 71 && output.decision == 72,
          "failed audit-seed capture query modified its output");
  invalid.role = GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_AUDIT;
  invalid.audit_succeeded = 2;
  require(generativeqc_precision_audit_seed_capture_query_v1(&invalid, &output) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "malformed audit-success fact was accepted");
  invalid.audit_succeeded = 1;
  invalid.warm_start_updates = 2;
  require(generativeqc_precision_audit_seed_capture_query_v1(&invalid, &output) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "malformed warm-update fact was accepted");
  require(output.policy_version == 71 && output.decision == 72,
          "invalid audit-seed capture facts modified output");
}

struct FleetState {
  std::vector<std::pair<std::uint32_t, std::uint32_t>> events;
  std::vector<std::uint32_t> candidate_statuses;
  std::uint32_t candidate_batches{};
  std::uint32_t audit_index{1};
  std::uint32_t omitted_candidate_status{~std::uint32_t{}};
  std::uint32_t item_failure{~std::uint32_t{}};
  std::uint32_t fatal_failure{~std::uint32_t{}};
  bool audit_pass{};
  bool verification_pass{true};
};

int fleet_operation(void* opaque, std::uint32_t index, std::uint32_t event, std::uint32_t* decision,
                    std::uint32_t* candidate_statuses) {
  auto& state = *static_cast<FleetState*>(opaque);
  if (event == GENERATIVEQC_INTERNAL_PRECISION_FLEET_CANDIDATE_BATCH) {
    ++state.candidate_batches;
    if (state.candidate_statuses.size() && !candidate_statuses)
      return GENERATIVEQC_INTERNAL_PRECISION_FLEET_CALLBACK_FATAL;
    for (std::uint32_t item = 0; item != state.candidate_statuses.size(); ++item)
      if (item != state.omitted_candidate_status)
        candidate_statuses[item] = state.candidate_statuses[item];
    *decision = 0;
    return GENERATIVEQC_INTERNAL_PRECISION_FLEET_CALLBACK_SUCCESS;
  }
  state.events.emplace_back(index, event);
  *decision = 0;
  if (index == state.fatal_failure) return GENERATIVEQC_INTERNAL_PRECISION_FLEET_CALLBACK_FATAL;
  if (index == state.item_failure && event == GENERATIVEQC_INTERNAL_PRECISION_FLEET_AUDIT)
    return GENERATIVEQC_INTERNAL_PRECISION_FLEET_CALLBACK_ITEM_FAILURE;
  if (event == GENERATIVEQC_INTERNAL_PRECISION_FLEET_CLASSIFY)
    *decision = index == state.audit_index;
  else if (event == GENERATIVEQC_INTERNAL_PRECISION_FLEET_AUDIT)
    *decision = state.audit_pass;
  else if (event == GENERATIVEQC_INTERNAL_PRECISION_FLEET_VERIFY)
    *decision = state.verification_pass;
  return GENERATIVEQC_INTERNAL_PRECISION_FLEET_CALLBACK_SUCCESS;
}

void native_fleet_owns_item_transitions() {
  const std::array<std::uint32_t, 3> statuses{GENERATIVEQC_STATUS_SUCCESS,
                                              GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                                              GENERATIVEQC_STATUS_OUT_OF_MEMORY};
  generativeqc_internal_precision_fleet_context_v1 context{
      sizeof(context), GENERATIVEQC_ABI_VERSION, static_cast<std::uint32_t>(statuses.size()),
      GENERATIVEQC_PRECISION_CANDIDATE_RETRY_BUDGET_FOCK};
  std::array<std::uint32_t, 3> returned_statuses{};
  std::array<generativeqc_internal_precision_fleet_item_v1, 3> items{};
  FleetState state{};
  state.candidate_statuses.assign(statuses.begin(), statuses.end());
  require(generativeqc_internal_precision_fleet_execute_v2(&context, returned_statuses.data(),
                                                           fleet_operation, &state, items.data()) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "native precision fleet controller failed");
  const auto bit = [](std::uint32_t event) { return std::uint32_t{1} << event; };
  require(items[0].action == GENERATIVEQC_PRECISION_CANDIDATE_ACTION_VALIDATE &&
              items[0].outcome == GENERATIVEQC_INTERNAL_PRECISION_FLEET_QUALIFIED &&
              items[0].attempted_events == (bit(GENERATIVEQC_INTERNAL_PRECISION_FLEET_CANDIDATE) |
                                            bit(GENERATIVEQC_INTERNAL_PRECISION_FLEET_CLASSIFY)) &&
              items[0].completed_events == items[0].attempted_events,
          "qualified candidate did not finish through native classification");
  require(
      items[1].action == GENERATIVEQC_PRECISION_CANDIDATE_ACTION_RETRY_FP64 &&
          items[1].outcome == GENERATIVEQC_INTERNAL_PRECISION_FLEET_VERIFIED &&
          items[1].attempted_events == (bit(GENERATIVEQC_INTERNAL_PRECISION_FLEET_SUSPEND_CANDIDATE) |
                                        bit(GENERATIVEQC_INTERNAL_PRECISION_FLEET_FP64_FALLBACK) |
                                        bit(GENERATIVEQC_INTERNAL_PRECISION_FLEET_CLASSIFY) |
                                        bit(GENERATIVEQC_INTERNAL_PRECISION_FLEET_RELEASE) |
                                        bit(GENERATIVEQC_INTERNAL_PRECISION_FLEET_AUDIT) |
                                        bit(GENERATIVEQC_INTERNAL_PRECISION_FLEET_VERIFY)) &&
          items[1].completed_events == items[1].attempted_events,
      "retry/audit/verification selection was not native-owned");
  require(items[2].action == GENERATIVEQC_PRECISION_CANDIDATE_ACTION_PRESERVE_FAILURE &&
              items[2].outcome == GENERATIVEQC_INTERNAL_PRECISION_FLEET_PRESERVED_FAILURE &&
              items[2].attempted_events == 0 && items[2].completed_events == 0,
          "non-retryable candidate failure was not preserved");
  require(state.events ==
              std::vector<std::pair<std::uint32_t, std::uint32_t>>{
                  {0, GENERATIVEQC_INTERNAL_PRECISION_FLEET_CANDIDATE},
                  {0, GENERATIVEQC_INTERNAL_PRECISION_FLEET_CLASSIFY},
                  {1, GENERATIVEQC_INTERNAL_PRECISION_FLEET_SUSPEND_CANDIDATE},
                  {1, GENERATIVEQC_INTERNAL_PRECISION_FLEET_FP64_FALLBACK},
                  {1, GENERATIVEQC_INTERNAL_PRECISION_FLEET_CLASSIFY},
                  {1, GENERATIVEQC_INTERNAL_PRECISION_FLEET_RELEASE},
                  {1, GENERATIVEQC_INTERNAL_PRECISION_FLEET_AUDIT},
                  {1, GENERATIVEQC_INTERNAL_PRECISION_FLEET_VERIFY}},
          "native fleet changed operation order or repeated a science operation");
  require(state.candidate_batches == 1,
          "native owner did not initiate exactly one candidate fleet solve");
}

void native_fleet_isolates_item_failures() {
  const std::array<std::uint32_t, 2> statuses{GENERATIVEQC_STATUS_SUCCESS,
                                              GENERATIVEQC_STATUS_SUCCESS};
  generativeqc_internal_precision_fleet_context_v1 context{
      sizeof(context), GENERATIVEQC_ABI_VERSION, static_cast<std::uint32_t>(statuses.size()),
      GENERATIVEQC_PRECISION_CANDIDATE_RETRY_DISABLED};
  std::array<std::uint32_t, 2> returned_statuses{};
  std::array<generativeqc_internal_precision_fleet_item_v1, 2> items{};
  FleetState state{};
  state.candidate_statuses.assign(statuses.begin(), statuses.end());
  state.audit_index = 0;
  state.item_failure = 0;
  require(generativeqc_internal_precision_fleet_execute_v2(&context, returned_statuses.data(),
                                                           fleet_operation, &state, items.data()) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "recoverable precision item failure aborted independent peers");
  const auto audit_bit = std::uint32_t{1} << GENERATIVEQC_INTERNAL_PRECISION_FLEET_AUDIT;
  require(items[0].outcome == GENERATIVEQC_INTERNAL_PRECISION_FLEET_ITEM_FAILED &&
              items[0].attempted_events == (items[0].completed_events | audit_bit) &&
              !(items[0].completed_events & audit_bit) &&
              items[1].outcome == GENERATIVEQC_INTERNAL_PRECISION_FLEET_QUALIFIED &&
              state.events.back() ==
                  std::pair{1u, std::uint32_t{GENERATIVEQC_INTERNAL_PRECISION_FLEET_CLASSIFY}},
          "item failure did not stop locally and continue the next item");
}

void native_fleet_rejects_invalid_status_before_item_dispatch() {
  const std::array<std::uint32_t, 2> statuses{
      GENERATIVEQC_STATUS_SUCCESS,
      static_cast<std::uint32_t>(GENERATIVEQC_STATUS_RESOURCE_LIMIT) + 1};
  generativeqc_internal_precision_fleet_context_v1 context{
      sizeof(context), GENERATIVEQC_ABI_VERSION, static_cast<std::uint32_t>(statuses.size()),
      GENERATIVEQC_PRECISION_CANDIDATE_RETRY_DISABLED};
  std::array<std::uint32_t, 2> returned_statuses{};
  std::array<generativeqc_internal_precision_fleet_item_v1, 2> items{};
  FleetState state{};
  state.candidate_statuses.assign(statuses.begin(), statuses.end());
  require(generativeqc_internal_precision_fleet_execute_v2(&context, returned_statuses.data(),
                                                           fleet_operation, &state, items.data()) ==
                  GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              state.events.empty() && state.candidate_batches == 1,
          "invalid candidate status dispatched per-item scientific operations");
  context.item_count = 0;
  state.candidate_statuses.clear();
  require(generativeqc_internal_precision_fleet_execute_v2(
              &context, nullptr, fleet_operation, &state, nullptr) == GENERATIVEQC_STATUS_SUCCESS,
          "empty precision fleet was not a no-op");
  require(state.candidate_batches == 1, "empty fleet unexpectedly executed a candidate batch");
}

void native_fleet_rejects_missing_status_before_item_dispatch() {
  generativeqc_internal_precision_fleet_context_v1 context{
      sizeof(context), GENERATIVEQC_ABI_VERSION, 2,
      GENERATIVEQC_PRECISION_CANDIDATE_RETRY_DISABLED};
  std::array<std::uint32_t, 2> returned_statuses{};
  std::array<generativeqc_internal_precision_fleet_item_v1, 2> items{};
  FleetState state{};
  state.candidate_statuses.assign(2, GENERATIVEQC_STATUS_SUCCESS);
  state.omitted_candidate_status = 1;
  require(generativeqc_internal_precision_fleet_execute_v2(&context, returned_statuses.data(),
                                                           fleet_operation, &state, items.data()) ==
                  GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              state.events.empty() && state.candidate_batches == 1,
          "missing candidate status was treated as success or dispatched item work");
}

}  // namespace

int main() {
  try {
    execute_contract();
    candidate_action_contract();
    audit_seed_action_contract();
    audit_seed_capture_contract();
    native_fleet_owns_item_transitions();
    native_fleet_isolates_item_failures();
    native_fleet_rejects_invalid_status_before_item_dispatch();
    native_fleet_rejects_missing_status_before_item_dispatch();
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
