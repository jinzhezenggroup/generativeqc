#pragma once

#include <optional>
#include <span>
#include <string_view>

#include "dft/nonlocal_correlation/vv10_parameters.hpp"
#include "dft/xc.hpp"
#include "generativeqc/generativeqc.h"
#include "scf/fock_build.hpp"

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

/** Recognize the canonical registry record after exact recipe admission. */
inline bool is_wb97x_point(const HostRangePoint* point) noexcept {
  return point && point->components.size() == 1 &&
         std::string_view(point->components.front().component_id) == "HYB_GGA_XC_WB97X";
}

inline constexpr char kHostRangeDomain[] = "libxc-7.0/range-host-variational-v1";
inline constexpr std::uint32_t kHostRangeDomainVersion = 0x49545901U;
inline constexpr std::uint32_t kWb97xFunctionalCode = 0x4000aU;

/** Match the SR/LR energy weights after lowering SR*K + (LR-SR)*K_erf. */
inline bool range_point_fock_matches(const HostRangePoint& point, const scf::FockBuildSpec& fock,
                                     const scf::ResolvedFockBuild* correction) noexcept {
  const double divisor = fock.spin == scf::FockSpin::Restricted ? 2.0 : 1.0;
  return fock.exchange.present == (point.sr != 0) &&
         (!fock.exchange.present ||
          (fock.exchange.op == scf::FockOperator::FullRange && fock.exchange.omega == 0 &&
           fock.exchange.coefficient == -point.sr / divisor)) &&
         bool(correction) == (point.omega != 0) &&
         (!correction ||
          (correction->spec.exchange.present &&
           correction->spec.exchange.op == scf::FockOperator::LongRange &&
           correction->spec.exchange.omega == point.omega &&
           correction->spec.exchange.coefficient == -(point.lr - point.sr) / divisor));
}

}  // namespace generativeqc::dft::generated
