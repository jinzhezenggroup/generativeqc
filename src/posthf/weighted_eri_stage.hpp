#pragma once

#include <algorithm>
#include <cstddef>
#include <new>
#include <vector>

#include "scf/cuda_weighted_eri.hpp"

namespace generativeqc::posthf {

/** Host staging for a CUDA weighted ERI contraction with one result tile.
 * The budget includes one host and one device result and one host and one
 * device copy of the admitted record capacity. Host growth happens outside
 * consumer calls, so its overlapping old/new buffers also fit that budget.
 */
class WeightedEriRecordStage {
 public:
  WeightedEriRecordStage(std::size_t stage_budget, std::size_t fixed_bytes)
      : available_bytes_(stage_budget > fixed_bytes ? stage_budget - fixed_bytes : 0),
        limit_(available_bytes_ >= result_bytes
                   ? (available_bytes_ - result_bytes) / (2 * sizeof(scf::CudaWeightedEriPrimitive))
                   : 0) {}

  bool can_hold_record() const { return limit_ != 0; }

  /** Ensure space for one record, or return false so the caller drains this batch. */
  bool prepare_append() {
    if (records_.size() < records_.capacity()) return true;
    const auto size = records_.size();
    if (size == limit_) return false;
    // Warm-start with the old small-batch allocation and grow only when
    // emitted records require it. Sparse and zero blocks do not reserve the
    // entire lease. If growth is refused, reuse the already owned buffer.
    constexpr std::size_t initial_records = 4096;
    try {
      records_.reserve(size + std::min(limit_ - size, size ? size : initial_records));
    } catch (const std::bad_alloc&) {
      if (!size) throw;
      limit_ = size;
      return false;
    }
    return true;
  }

  auto& emplace_back() { return records_.emplace_back(); }
  void push_back(const scf::CudaWeightedEriPrimitive& record) { records_.push_back(record); }
  void clear() { records_.clear(); }
  bool empty() const { return records_.empty(); }
  auto size() const { return records_.size(); }
  auto data() const { return records_.data(); }
  std::size_t consumer_budget() const {
    return available_bytes_ - records_.capacity() * sizeof(scf::CudaWeightedEriPrimitive);
  }

 private:
  static constexpr auto result_bytes = 2 * sizeof(scf::CudaWeightedEriResult);
  std::size_t available_bytes_;
  std::size_t limit_;
  std::vector<scf::CudaWeightedEriPrimitive> records_;
};

}  // namespace generativeqc::posthf
