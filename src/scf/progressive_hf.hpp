#pragma once

#include <cstdint>

#include "generativeqc/generativeqc.h"
#include "generativeqc/progressive_hf.h"

namespace generativeqc::scf {

/** The transport executes one synchronous operation against its own prepared
 * owners. No handle, density, provider or Python object crosses this boundary.
 * A callback must not throw; a nonzero return stops scientific work, but never
 * skips closing a successfully prepared owner. */
using ProgressiveHFCallback = int (*)(void*, std::uint32_t, std::uint32_t*);

enum class ProgressiveHFEvent : std::uint32_t {
  prepare_source,
  execute_source,
  prepare_target,
  project,
  execute_target,
  retain_target,
  close_target,
  close_source,
  audit_target,
};

struct ProgressiveHFOperationResultV2 {
  std::uint32_t flags{};
  ::generativeqc_batch* batch{};
  ::generativeqc_context* context{};
};

using ProgressiveHFCallbackV2 = int (*)(void*, std::uint32_t, ProgressiveHFOperationResultV2*);

struct ProgressiveHFHandleDeleters {
  using Batch = void (*)(void*, ::generativeqc_batch*) noexcept;
  using Context = void (*)(void*, ::generativeqc_context*) noexcept;
  void* state{};
  Batch batch{};
  Context context{};
};

/** Own transferred batch/context pairs only for the synchronous progressive call.
 * Batch plans borrow their context, so every release destroys the batch first.
 * Distinct prepared batches may not share handles, but deduplication keeps a
 * malformed duplicate offer from double-destroying a handle. */
class ProgressiveHFNativeOwners {
 public:
  explicit ProgressiveHFNativeOwners(ProgressiveHFHandleDeleters deleters) noexcept
      : deleters_(deleters) {}

  ProgressiveHFNativeOwners(const ProgressiveHFNativeOwners&) = delete;
  ProgressiveHFNativeOwners& operator=(const ProgressiveHFNativeOwners&) = delete;

  ~ProgressiveHFNativeOwners() {
    close_target();
    close_source();
  }

  void adopt_source(::generativeqc_batch* batch, ::generativeqc_context* context) noexcept {
    source_ = {batch, context};
  }

  void adopt_target(::generativeqc_batch* batch, ::generativeqc_context* context) noexcept {
    target_ = {batch, context};
  }

  void close_target() noexcept { release(target_, source_); }
  void close_source() noexcept { release(source_, target_); }

  void discard(::generativeqc_batch* batch, ::generativeqc_context* context) noexcept {
    if (batch && batch != source_.batch && batch != target_.batch)
      deleters_.batch(deleters_.state, batch);
    if (context && context != source_.context && context != target_.context)
      deleters_.context(deleters_.state, context);
  }

 private:
  struct HandlePair {
    ::generativeqc_batch* batch{};
    ::generativeqc_context* context{};
  };

  void release(HandlePair& current, const HandlePair& other) noexcept {
    const auto batch = current.batch;
    const auto context = current.context;
    current = {};
    if (batch && batch != other.batch) deleters_.batch(deleters_.state, batch);
    if (context && context != other.context) deleters_.context(deleters_.state, context);
  }

  ProgressiveHFHandleDeleters deleters_;
  HandlePair source_;
  HandlePair target_;
};

template <typename Invoke, typename Cleanup>
inline generativeqc_status run_progressive_hf_schedule(Invoke&& invoke, Cleanup&& cleanup,
                                                       std::uint64_t* receipt) noexcept {
  // Keep event ordering and receipt publication independent of callback ABI;
  // cleanup runs after each close notification, even when the callback failed.
  std::uint64_t completed{};
  std::uint64_t flags{};
  generativeqc_status status = GENERATIVEQC_STATUS_SUCCESS;
  const auto run_event = [&](ProgressiveHFEvent event, std::uint32_t allowed) {
    return invoke(event, allowed, completed, status);
  };
  run_event(ProgressiveHFEvent::prepare_source, 0);
  const bool source_live =
      (completed &
       (std::uint64_t{1} << static_cast<std::uint32_t>(ProgressiveHFEvent::prepare_source))) != 0;
  if (source_live) {
    const auto source = status == GENERATIVEQC_STATUS_SUCCESS
                            ? run_event(ProgressiveHFEvent::execute_source, 1)
                            : 0;
    flags |= source;
    if (status == GENERATIVEQC_STATUS_SUCCESS) {
      run_event(ProgressiveHFEvent::prepare_target, 0);
      const bool target_live = (completed & (std::uint64_t{1} << static_cast<std::uint32_t>(
                                                 ProgressiveHFEvent::prepare_target))) != 0;
      if (target_live) {
        if (status == GENERATIVEQC_STATUS_SUCCESS && source != 0)
          run_event(ProgressiveHFEvent::project, 0);
        if (status == GENERATIVEQC_STATUS_SUCCESS) {
          const auto target = run_event(ProgressiveHFEvent::execute_target, 3);
          flags |= static_cast<std::uint64_t>(target) << 1;
          if (status == GENERATIVEQC_STATUS_SUCCESS && target == 3)
            flags |= static_cast<std::uint64_t>(run_event(ProgressiveHFEvent::retain_target, 1))
                     << 3;
        }
        run_event(ProgressiveHFEvent::close_target, 0);
        cleanup(ProgressiveHFEvent::close_target);
      }
    }
    run_event(ProgressiveHFEvent::close_source, 0);
    cleanup(ProgressiveHFEvent::close_source);
  }
  if (status == GENERATIVEQC_STATUS_SUCCESS && (flags & 8) != 0)
    run_event(ProgressiveHFEvent::audit_target, 0);
  receipt[0] = completed;
  receipt[1] = flags;
  return status;
}

/** Drive the same bounded schedule while taking exclusive ownership of any
 * batch/context pair returned by a prepare callback. A non-null pair is a
 * transfer even if that callback then reports failure; cleanup remains native
 * and reverse-ordered. Python may borrow those handles only until the matching
 * close callback returns. */
inline generativeqc_status run_progressive_hf_v2(ProgressiveHFCallbackV2 callback, void* state,
                                                 std::uint64_t* receipt,
                                                 ProgressiveHFHandleDeleters deleters) noexcept {
  if (!callback || !receipt || !deleters.batch || !deleters.context)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  ProgressiveHFNativeOwners owners(deleters);
  const auto invoke = [&](ProgressiveHFEvent event, std::uint32_t allowed, std::uint64_t& completed,
                          generativeqc_status& status) {
    ProgressiveHFOperationResultV2 result{};
    int callback_status{};
    try {
      callback_status = callback(state, static_cast<std::uint32_t>(event), &result);
    } catch (...) {
      callback_status = 1;
    }
    const bool transferred = result.batch || result.context;
    if (transferred && event == ProgressiveHFEvent::prepare_source) {
      owners.adopt_source(result.batch, result.context);
      completed |= std::uint64_t{1} << static_cast<std::uint32_t>(event);
    } else if (transferred && event == ProgressiveHFEvent::prepare_target) {
      owners.adopt_target(result.batch, result.context);
      completed |= std::uint64_t{1} << static_cast<std::uint32_t>(event);
    } else if (transferred) {
      owners.discard(result.batch, result.context);
      if (status == GENERATIVEQC_STATUS_SUCCESS) status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    if (callback_status != 0) {
      if (status == GENERATIVEQC_STATUS_SUCCESS) status = GENERATIVEQC_STATUS_INTERNAL_ERROR;
      return std::uint32_t{};
    }
    completed |= std::uint64_t{1} << static_cast<std::uint32_t>(event);
    if ((result.flags & ~allowed) != 0 ||
        (event == ProgressiveHFEvent::execute_target && result.flags == 2) ||
        ((event == ProgressiveHFEvent::prepare_source ||
          event == ProgressiveHFEvent::prepare_target) &&
         (static_cast<bool>(result.batch) != static_cast<bool>(result.context)))) {
      if (status == GENERATIVEQC_STATUS_SUCCESS) status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      return std::uint32_t{};
    }
    return result.flags;
  };
  const auto cleanup = [&](ProgressiveHFEvent event) {
    if (event == ProgressiveHFEvent::close_target)
      owners.close_target();
    else if (event == ProgressiveHFEvent::close_source)
      owners.close_source();
  };
  return run_progressive_hf_schedule(invoke, cleanup, receipt);
}

/** Drive the bounded two-stage HF execution policy, not its numerical kernels.
 * Source success admits projection, never target acceptance. Only a successful,
 * converged target may export a density, and its independent physical audit
 * runs after both prepared owners close. Receipt publication includes cleanup
 * even on failure; invalid inputs leave caller storage untouched. */
inline generativeqc_status run_progressive_hf(ProgressiveHFCallback callback, void* state,
                                              std::uint64_t* receipt) noexcept {
  if (!callback || !receipt) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto invoke = [&](ProgressiveHFEvent event, std::uint32_t allowed, std::uint64_t& completed,
                          generativeqc_status& status) {
    std::uint32_t result{};
    int callback_status{};
    try {
      callback_status = callback(state, static_cast<std::uint32_t>(event), &result);
    } catch (...) {
      callback_status = 1;
    }
    if (callback_status != 0) {
      if (status == GENERATIVEQC_STATUS_SUCCESS) status = GENERATIVEQC_STATUS_INTERNAL_ERROR;
      return std::uint32_t{};
    }
    completed |= std::uint64_t{1} << static_cast<std::uint32_t>(event);
    if ((result & ~allowed) != 0 || (event == ProgressiveHFEvent::execute_target && result == 2)) {
      if (status == GENERATIVEQC_STATUS_SUCCESS) status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      return std::uint32_t{};
    }
    return result;
  };
  const auto cleanup = [](ProgressiveHFEvent) {};
  return run_progressive_hf_schedule(invoke, cleanup, receipt);
}

}  // namespace generativeqc::scf
