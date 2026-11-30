#include <array>
#include <cstdint>
#include <cstdio>
#include <new>
#include <stdexcept>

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

}  // namespace

int main() {
  try {
    execute_contract();
    candidate_action_contract();
    audit_seed_action_contract();
    audit_seed_capture_contract();
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
