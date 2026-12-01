#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "generativeqc/precision_admission.h"
#include "generativeqc/warm_seed.h"
#include "runtime/precision_seed_lease.hpp"

namespace generativeqc::api {

/** Native owner for role-separated warm histories and their combined numeric budget. */
class PrecisionPairedSeedLease {
 public:
  PrecisionPairedSeedLease(std::uint32_t audit_slots, std::uint64_t maximum_bytes)
      : maximum_bytes_(maximum_bytes), slots_(std::size_t{audit_slots} + 1) {}

  struct Entry {
    std::string identity;
    std::unique_ptr<generativeqc_warm_seed_snapshot,
                    decltype(&generativeqc_warm_seed_snapshot_destroy)>
        snapshot{nullptr, generativeqc_warm_seed_snapshot_destroy};
    std::uint64_t numeric_bytes{};
    std::uint64_t largest_density_bytes{};
  };

  static_assert(std::is_nothrow_move_constructible_v<Entry>);
  static_assert(std::is_nothrow_move_assignable_v<Entry>);

  struct CaptureStage {
    Entry replacement;
    std::uint64_t candidate_bound{};
  };

  static_assert(std::is_nothrow_move_constructible_v<CaptureStage>);
  static_assert(std::is_nothrow_move_assignable_v<CaptureStage>);

  [[nodiscard]] bool valid(std::uint32_t slot) const noexcept { return slot < slots_.size(); }
  [[nodiscard]] const Entry* entry(std::uint32_t slot) const noexcept {
    return valid(slot) && slots_[slot] ? &*slots_[slot] : nullptr;
  }
  [[nodiscard]] std::uint64_t total_numeric_bytes() const noexcept { return retained_; }

  generativeqc_status capture(std::uint32_t slot, const generativeqc_batch* batch,
                              std::string_view identity, std::uint64_t admitted_envelope) {
    CaptureStage staged;
    const auto status = stage_capture(slot, batch, identity, admitted_envelope, staged);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    commit_capture(slot, std::move(staged));
    return GENERATIVEQC_STATUS_SUCCESS;
  }

  /** Build a replacement snapshot without publishing it into the live history. */
  generativeqc_status stage_capture(std::uint32_t slot, const generativeqc_batch* batch,
                                    std::string_view identity, std::uint64_t admitted_envelope,
                                    CaptureStage& output) const {
    if (!valid(slot) || !batch || identity.empty() || (slot != 0 && !slots_.front()))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

    generativeqc_warm_seed_capacity_v1 capacity{
        sizeof(capacity), GENERATIVEQC_ABI_VERSION, 0, 0, 0, 0};
    auto status = generativeqc_batch_query_warm_seed_capacity_v1(batch, &capacity);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;

    // Optional history cannot spend the space reserved for the candidate's
    // next suspension. Its current snapshot is already included in retained_.
    // Reserve the deficit now rather than dropping live audits before a later
    // candidate export that could fail.
    const auto candidate_reserve = slot == 0 ? 0 : candidate_bound_ - slots_.front()->numeric_bytes;
    if (capacity.total_bytes > admitted_envelope || retained_ > maximum_bytes_ ||
        candidate_reserve > maximum_bytes_ - retained_ ||
        capacity.total_bytes > maximum_bytes_ - retained_ - candidate_reserve)
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;

    CaptureStage replacement;
    replacement.replacement.identity = identity;
    generativeqc_warm_seed_snapshot_info_v1 info{
        sizeof(info), GENERATIVEQC_ABI_VERSION, 0, 0, 0, 0};
    generativeqc_warm_seed_snapshot* captured = nullptr;
    status =
        generativeqc_batch_capture_warm_seeds_v1(batch, capacity.total_bytes, &info, &captured);
    replacement.replacement.snapshot.reset(captured);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (!captured || info.numeric_bytes > capacity.total_bytes ||
        info.largest_density_bytes > info.numeric_bytes)
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;

    replacement.replacement.numeric_bytes = info.numeric_bytes;
    replacement.replacement.largest_density_bytes = info.largest_density_bytes;
    replacement.candidate_bound = slot == 0 ? capacity.total_bytes : candidate_bound_;
    output = std::move(replacement);
    return GENERATIVEQC_STATUS_SUCCESS;
  }

  /** Publish a previously staged replacement after all other fallible work. */
  void commit_capture(std::uint32_t slot, CaptureStage&& staged) noexcept {
    const auto numeric_bytes = staged.replacement.numeric_bytes;
    drop(slot);
    slots_[slot].emplace(std::move(staged.replacement));
    retained_ += numeric_bytes;
    if (slot == 0) candidate_bound_ = staged.candidate_bound;
  }

  generativeqc_status restore(std::uint32_t slot, generativeqc_batch* batch,
                              std::string_view identity) const {
    const auto* current = entry(slot);
    if (!batch || !current || current->identity != identity)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    return generativeqc_batch_restore_warm_seeds_v1(batch, current->snapshot.get());
  }

  /** Retire the candidate slot only after an identity-matched restore succeeds. */
  generativeqc_status restore_candidate_and_consume(generativeqc_batch* batch,
                                                    std::string_view identity,
                                                    bool expected_present) {
    const auto* current = entry(0);
    if ((current != nullptr) != expected_present) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    if (!current) return GENERATIVEQC_STATUS_SUCCESS;
    const auto status = restore(0, batch, identity);
    if (status == GENERATIVEQC_STATUS_SUCCESS) drop(0);
    return status;
  }

  [[nodiscard]] generativeqc_precision_audit_seed_action_v1 audit_action(
      std::uint32_t slot, std::uint32_t role, std::string_view identity) const noexcept {
    const auto* current = entry(slot);
    const bool present = current != nullptr;
    const bool identity_matches = present && std::string_view(current->identity) == identity;
    const generativeqc_precision_audit_seed_action_context_v1 context{
        sizeof(context), GENERATIVEQC_ABI_VERSION, role, present ? 1U : 0U,
        identity_matches ? 1U : 0U};
    return {sizeof(generativeqc_precision_audit_seed_action_v1), GENERATIVEQC_ABI_VERSION, 1,
            generativeqc::runtime::precision_audit_seed_action(context)};
  }

  void drop(std::uint32_t slot) noexcept {
    if (const auto* current = entry(slot)) {
      retained_ -= current->numeric_bytes;
      slots_[slot].reset();
    }
  }

 private:
  std::uint64_t maximum_bytes_;
  std::uint64_t retained_{};
  std::uint64_t candidate_bound_{};
  std::vector<std::optional<Entry>> slots_;
};

}  // namespace generativeqc::api
