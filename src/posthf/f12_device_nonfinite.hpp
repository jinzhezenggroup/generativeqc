#pragma once

#include <stdexcept>

namespace generativeqc::f12::detail {

// A completed device evaluation reported a numerical failure. A missing plan
// or an allocation failure does not establish that the trial was nonfinite.
struct DeviceNonfinite final : std::runtime_error {
  using std::runtime_error::runtime_error;
};

}  // namespace generativeqc::f12::detail
