#pragma once

#include <optional>
#include <span>

#include "dft/nonlocal_correlation/vv10_parameters.hpp"
#include "dft/xc.hpp"
#include "generativeqc/generativeqc.h"

namespace generativeqc::dft::generated {

/** Immutable compiler-owned range-hybrid point and complete electronic recipe. */
struct HostRangePoint {
  unsigned code;
  const SemilocalPointProgram* program;
  std::span<const generativeqc_ks_semilocal_component> components;
  double omega, sr, lr;
  std::optional<nlc::Vv10Parameters> nonlocal;
};

/** Registry of linked host point programs; never authorizes a changed recipe. */
std::span<const HostRangePoint> host_range_points() noexcept;

inline const HostRangePoint* host_range_point(unsigned code) noexcept {
  for (const auto& entry : host_range_points())
    if (entry.code == code) return &entry;
  return nullptr;
}

inline constexpr char kHostRangeDomain[] = "libxc-7.0/range-host-variational-v1";

}  // namespace generativeqc::dft::generated
