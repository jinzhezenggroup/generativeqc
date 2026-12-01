#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "scf/progressive_hf.hpp"

extern "C" generativeqc_status generativeqc_progressive_hf_run_v1(
    generativeqc::scf::ProgressiveHFCallback, void*, std::uint64_t*, std::size_t);

namespace {
using Event = generativeqc::scf::ProgressiveHFEvent;
using OperationV2 = generativeqc::scf::ProgressiveHFOperationResultV2;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct Run {
  std::vector<Event> events;
  std::uint32_t source{1}, target{3}, retained{1};
  int failure{-1}, malformed{-1};
};

int callback(void* opaque, std::uint32_t operation, std::uint32_t* output) {
  auto& state = *static_cast<Run*>(opaque);
  const auto event = static_cast<Event>(operation);
  state.events.push_back(event);
  if (static_cast<int>(operation) == state.failure) return 1;
  *output = event == Event::execute_source   ? state.source
            : event == Event::execute_target ? state.target
            : event == Event::retain_target  ? state.retained
                                             : 0;
  if (static_cast<int>(operation) == state.malformed) *output = 32;
  return 0;
}

struct AdoptedRun {
  std::vector<Event> events;
  std::vector<std::string> destroyed;
  std::uint32_t source{1}, target{3}, retained{1};
  int failure{-1};
  bool share_context{};
  bool cleanup_order_valid{true};
};

generativeqc_batch* batch_handle(std::uintptr_t value) {
  return reinterpret_cast<generativeqc_batch*>(value);
}

generativeqc_context* context_handle(std::uintptr_t value) {
  return reinterpret_cast<generativeqc_context*>(value);
}

int callback_v2(void* opaque, std::uint32_t operation, OperationV2* output) {
  auto& state = *static_cast<AdoptedRun*>(opaque);
  const auto event = static_cast<Event>(operation);
  state.events.push_back(event);
  if (event == Event::prepare_source) {
    output->batch = batch_handle(0x101);
    output->context = context_handle(0x102);
  } else if (event == Event::prepare_target) {
    output->batch = batch_handle(0x201);
    output->context = context_handle(state.share_context ? 0x102 : 0x202);
  } else if (event == Event::close_target) {
    state.cleanup_order_valid &= state.destroyed.empty();
  } else if (event == Event::close_source) {
    state.cleanup_order_valid &=
        state.destroyed == (state.share_context
                                ? std::vector<std::string>{"target_batch"}
                                : std::vector<std::string>{"target_batch", "target_context"});
  } else if (event == Event::audit_target) {
    state.cleanup_order_valid &=
        state.destroyed == std::vector<std::string>{"target_batch", "target_context",
                                                    "source_batch", "source_context"};
  }
  if (static_cast<int>(operation) == state.failure) return 1;
  output->flags = event == Event::execute_source   ? state.source
                  : event == Event::execute_target ? state.target
                  : event == Event::retain_target  ? state.retained
                                                   : 0;
  return 0;
}

void destroy_adopted_batch(void* opaque, generativeqc_batch* batch) noexcept {
  auto& state = *static_cast<AdoptedRun*>(opaque);
  const auto value = reinterpret_cast<std::uintptr_t>(batch);
  state.destroyed.push_back(value == 0x101 ? "source_batch" : "target_batch");
}

void destroy_adopted_context(void* opaque, generativeqc_context* context) noexcept {
  auto& state = *static_cast<AdoptedRun*>(opaque);
  const auto value = reinterpret_cast<std::uintptr_t>(context);
  state.destroyed.push_back(value == 0x102 ? "source_context" : "target_context");
}

generativeqc::scf::ProgressiveHFHandleDeleters deleters(AdoptedRun& state) {
  return {&state, destroy_adopted_batch, destroy_adopted_context};
}

bool contains(const Run& run, Event event) {
  for (const auto seen : run.events)
    if (seen == event) return true;
  return false;
}

std::uint64_t event_mask(const std::vector<Event>& events) {
  std::uint64_t mask{};
  for (const auto event : events) mask |= std::uint64_t{1} << static_cast<unsigned>(event);
  return mask;
}

void test_schedules() {
  for (const auto source : {0u, 1u}) {
    for (const auto target : {0u, 1u, 3u}) {
      for (const auto retained : {0u, 1u}) {
        Run run{{}, source, target, retained};
        std::array<std::uint64_t, 2> receipt{99, 98};
        require(generativeqc_progressive_hf_run_v1(callback, &run, receipt.data(), 2) == 0,
                "valid schedule failed");
        std::vector<Event> expected{Event::prepare_source, Event::execute_source,
                                    Event::prepare_target};
        if (source) expected.push_back(Event::project);
        expected.push_back(Event::execute_target);
        if (target == 3) expected.push_back(Event::retain_target);
        expected.push_back(Event::close_target);
        expected.push_back(Event::close_source);
        if (target == 3 && retained) expected.push_back(Event::audit_target);
        require(run.events == expected, "source replaced target or audit preceded cleanup");
        std::uint64_t mask{};
        for (const auto event : expected) mask |= std::uint64_t{1} << static_cast<unsigned>(event);
        require(receipt[0] == mask, "completed-operation receipt is inconsistent");
      }
    }
  }
}

void test_v2_receipts_match_v1_schedule() {
  for (const auto source : {0u, 1u}) {
    for (const auto target : {0u, 1u, 3u}) {
      for (const auto retained : {0u, 1u}) {
        Run v1{{}, source, target, retained};
        AdoptedRun v2;
        v2.source = source;
        v2.target = target;
        v2.retained = retained;
        std::array<std::uint64_t, 2> receipt_v1{};
        std::array<std::uint64_t, 2> receipt_v2{};
        const auto status_v1 =
            generativeqc_progressive_hf_run_v1(callback, &v1, receipt_v1.data(), 2);
        const auto status_v2 = generativeqc::scf::run_progressive_hf_v2(
            callback_v2, &v2, receipt_v2.data(), deleters(v2));
        require(status_v1 == status_v2, "v1/v2 success statuses diverged");
        require(v1.events == v2.events, "v1/v2 event schedules diverged");
        require(receipt_v1 == receipt_v2, "v1/v2 success receipts diverged");
      }
    }
  }
}

void test_failure_cleanup() {
  for (int failure = 0; failure != 9; ++failure) {
    for (const auto malformed : {false, true}) {
      Run run;
      if (malformed)
        run.malformed = failure;
      else
        run.failure = failure;
      std::array<std::uint64_t, 2> receipt{};
      const auto status = generativeqc_progressive_hf_run_v1(callback, &run, receipt.data(), 2);
      require(status != 0, "failed callback was silently accepted");
      require(contains(run, Event::close_source) == (failure != 0 || malformed),
              "source lifetime was lost");
      require(contains(run, Event::close_target) == (failure > 2 || (failure == 2 && malformed)),
              "target lifetime was lost");
      require(!contains(run, Event::audit_target) || failure == 8,
              "failure admitted a physical audit");
      if (contains(run, Event::close_target))
        require(run.events.back() == Event::close_source || failure == 8,
                "cleanup did not close source last");
    }
  }
  Run run;
  run.target = 2;
  std::array<std::uint64_t, 2> receipt{};
  require(generativeqc_progressive_hf_run_v1(callback, &run, receipt.data(), 2) != 0 &&
              !contains(run, Event::retain_target) && contains(run, Event::close_source),
          "convergence without target success was admitted");
}

void test_transactional_arguments_and_recovery() {
  Run run;
  std::array<std::uint64_t, 2> receipt{91, 92};
  require(generativeqc_progressive_hf_run_v1(nullptr, &run, receipt.data(), 2) != 0 &&
              receipt == std::array<std::uint64_t, 2>{91, 92},
          "null callback changed publication");
  require(generativeqc_progressive_hf_run_v1(callback, &run, receipt.data(), 1) != 0 &&
              receipt == std::array<std::uint64_t, 2>{91, 92} && run.events.empty(),
          "invalid count executed work or changed publication");
  require(generativeqc_progressive_hf_run_v1(callback, &run, nullptr, 2) != 0 && run.events.empty(),
          "null receipt executed work");
  for (int round = 0; round != 1000; ++round) {
    run = Run{};
    run.failure = 4;
    require(generativeqc_progressive_hf_run_v1(callback, &run, receipt.data(), 2) != 0,
            "injected failure succeeded");
    run = Run{};
    require(generativeqc_progressive_hf_run_v1(callback, &run, receipt.data(), 2) == 0 &&
                run.events.back() == Event::audit_target,
            "prior failure contaminated a fresh controller");
  }
}

void test_adopted_handles_close_after_python_owner_callbacks() {
  AdoptedRun run;
  std::array<std::uint64_t, 2> receipt{};
  require(generativeqc::scf::run_progressive_hf_v2(callback_v2, &run, receipt.data(),
                                                   deleters(run)) == 0,
          "adopted schedule failed");
  require(run.cleanup_order_valid, "native handles did not close in reverse owner order");
  require(run.destroyed == std::vector<std::string>{"target_batch", "target_context",
                                                    "source_batch", "source_context"},
          "transferred handles were not destroyed exactly once");
  require(run.events.back() == Event::audit_target,
          "physical audit preceded destruction of transferred owners");
}

void test_failed_prepare_rolls_back_transferred_target_and_source() {
  AdoptedRun run;
  run.failure = static_cast<int>(Event::prepare_target);
  std::array<std::uint64_t, 2> receipt{};
  const auto status =
      generativeqc::scf::run_progressive_hf_v2(callback_v2, &run, receipt.data(), deleters(run));
  require(status == GENERATIVEQC_STATUS_INTERNAL_ERROR,
          "injected target preparation failure was accepted");
  require(run.cleanup_order_valid, "failed preparation skipped reverse cleanup");
  require(run.events == std::vector<Event>{Event::prepare_source, Event::execute_source,
                                           Event::prepare_target, Event::close_target,
                                           Event::close_source},
          "failed adopted preparation did not close acquired stages");
  require(run.destroyed == std::vector<std::string>{"target_batch", "target_context",
                                                    "source_batch", "source_context"},
          "failed preparation leaked or double-destroyed a transferred handle");
  require(receipt[0] == event_mask(run.events) && receipt[1] == 1,
          "failed transferred preparation receipt lost stage ownership or source status");
}

void test_failed_execution_rolls_back_each_adopted_handle_once() {
  AdoptedRun run;
  run.failure = static_cast<int>(Event::execute_target);
  std::array<std::uint64_t, 2> receipt{};
  const auto status =
      generativeqc::scf::run_progressive_hf_v2(callback_v2, &run, receipt.data(), deleters(run));
  require(status == GENERATIVEQC_STATUS_INTERNAL_ERROR,
          "injected target execution failure was accepted");
  require(run.cleanup_order_valid, "failed execution skipped reverse cleanup");
  require(run.destroyed == std::vector<std::string>{"target_batch", "target_context",
                                                    "source_batch", "source_context"},
          "failed execution leaked or double-destroyed an adopted handle");
  require(std::find(run.events.begin(), run.events.end(), Event::audit_target) == run.events.end(),
          "failed execution scheduled a physical audit");
  require(receipt[0] == (event_mask(run.events) &
                         ~(std::uint64_t{1} << static_cast<unsigned>(Event::execute_target))) &&
              receipt[1] == 1,
          "failed execution receipt lost callback completion or source status");
}

void test_shared_context_is_destroyed_once_after_both_batches() {
  AdoptedRun run;
  run.failure = static_cast<int>(Event::execute_target);
  run.share_context = true;

  std::array<std::uint64_t, 2> receipt{};
  require(generativeqc::scf::run_progressive_hf_v2(callback_v2, &run, receipt.data(),
                                                   deleters(run)) != 0,
          "injected failure with aliased context was accepted");
  require(
      run.destroyed == std::vector<std::string>{"target_batch", "source_batch", "source_context"},
      "aliased context was not retained until both batches closed exactly once");
}
}  // namespace

int main() {
  try {
    test_schedules();
    test_v2_receipts_match_v1_schedule();
    test_failure_cleanup();
    test_transactional_arguments_and_recovery();
    test_adopted_handles_close_after_python_owner_callbacks();
    test_failed_prepare_rolls_back_transferred_target_and_source();
    test_failed_execution_rolls_back_each_adopted_handle_once();
    test_shared_context_is_destroyed_once_after_both_batches();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
