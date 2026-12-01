#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "scf/cuda_batch.hpp"

namespace generativeqc::scf {

/** A batched UHF J/K submission covers the entire bucket, even after some
 * members stop iterating. Only a successful submission certifies the work;
 * its failure changes the solve status only for members still iterating. */
inline void record_uhf_bucket_jk_receipt(std::span<RhfBucketItem> outputs,
                                         std::span<const std::size_t> source_indices,
                                         const std::vector<bool>& active,
                                         generativeqc_status status, const std::string& detail) {
  for (std::size_t slot = 0; slot < source_indices.size(); ++slot) {
    auto& item = outputs[source_indices[slot]];
    if (status == GENERATIVEQC_STATUS_SUCCESS) {
      ++item.scf.fock_builds;
    } else {
      item.scf.preliminary_guess.work_counters_complete = false;
      if (active[slot]) {
        item.status = status;
        item.detail = detail;
      }
    }
  }
}

}  // namespace generativeqc::scf
