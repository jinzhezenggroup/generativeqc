#pragma once

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>

namespace generativeqc::scf::cuda_execution {

enum class DirectJkSourceSelection { automatic, disabled, forced, invalid };

// This header also serves CPU-only builds with a 32-bit address space.
constexpr std::size_t addressable_direct_jk_ceiling(std::uint64_t bytes) noexcept {
  constexpr auto maximum = std::numeric_limits<std::size_t>::max();
  return bytes > maximum ? maximum : static_cast<std::size_t>(bytes);
}

/** Distinct reuse domains for reference, ordinary cold HF and hybrid KS owners. */
enum class DirectJkSourceAutoPolicy {
  generic_f,
  screened_cold,
  screened_hybrid_cold,
  small_screened_cold
};

/** Fit whole angular buckets without changing the omitted buckets' operator.
 * Higher total pair angular momentum has more recurrence work per retained
 * value, so admit it first. Unselected buckets use the existing streamed
 * consumer. Subtraction-based capacity checks remain valid near SIZE_MAX. */
inline std::uint32_t direct_jk_fit_resident_buckets(const std::array<std::size_t, 28>& bytes,
                                                    std::size_t capacity,
                                                    std::uint32_t requested) noexcept {
  std::uint32_t selected = 0;
  for (int degree = 12; degree >= 0; --degree)
    for (unsigned first = 0; first < 7; ++first)
      for (unsigned second = 0; second <= first; ++second) {
        if (first + second != static_cast<unsigned>(degree)) continue;
        const auto bucket = first * (first + 1) / 2 + second;
        const auto bit = std::uint32_t{1} << bucket;
        if ((requested & bit) && bytes[bucket] <= capacity) {
          selected |= bit;
          capacity -= bytes[bucket];
        }
      }
  return selected;
}

/** Capture an experimental selection once per phase, never in kernel replay.
 * Callers supply method-specific controls and the incumbent value ceiling.
 * Unset controls preserve complete residency; invalid syntax never truncates.
 */
struct DirectJkResidentBucketPolicy {
  std::uint32_t mask{(1U << 28) - 1};
  std::size_t ceiling{addressable_direct_jk_ceiling(8ULL << 30)};
  bool valid{true};
};

inline DirectJkResidentBucketPolicy direct_jk_resident_bucket_policy(
    const char* mask, const char* ceiling,
    std::size_t default_ceiling = addressable_direct_jk_ceiling(8ULL << 30)) noexcept {
  DirectJkResidentBucketPolicy policy;
  policy.ceiling = default_ceiling;
  const auto parse = [](const char* text, auto& output) {
    if (!text) return true;
    std::string_view value(text);
    int base = 10;
    if (value.starts_with("0x")) {
      value.remove_prefix(2);
      base = 16;
    }
    if (value.empty()) return false;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), output, base);
    return result.ec == std::errc{} && result.ptr == value.data() + value.size();
  };
  policy.valid =
      parse(mask, policy.mask) && policy.mask < (1U << 28) && parse(ceiling, policy.ceiling);
  return policy;
}

/** Unset is automatic; forced never means unbounded or scientifically unchecked. */
constexpr DirectJkSourceSelection direct_jk_source_selection(const char* value) noexcept {
  if (!value || std::string_view(value) == "auto") return DirectJkSourceSelection::automatic;
  if (std::string_view(value) == "0") return DirectJkSourceSelection::disabled;
  if (std::string_view(value) == "1") return DirectJkSourceSelection::forced;
  return DirectJkSourceSelection::invalid;
}

/** Cold resource candidates, not a prediction of convergence or profitability.
 * The screened policy adds through-d sources only with a positive immutable
 * geometry mask. The canonical census and complete admission remain decisive.
 */
constexpr const char* direct_jk_source_auto_refusal(
    std::size_t nbf, std::size_t direct_nbf, unsigned maximum_iterations, unsigned maximum_angular,
    bool cold_phase, bool generic_fock,
    DirectJkSourceAutoPolicy policy = DirectJkSourceAutoPolicy::generic_f,
    double screening = 0.0) noexcept {
  if (!cold_phase) return "auto: reused reference bucket";
  // Small screened sources amortize during ordinary HF, whose fused streamed
  // Fock is already efficient at larger sizes. Reject before cloning/sorting
  // the provider; fitting in memory alone does not establish profitability.
  const bool small = policy == DirectJkSourceAutoPolicy::small_screened_cold;
  if (small && (maximum_angular > 2 || direct_nbf > 128))
    return "auto: outside small screened cold domain";
  if (policy != DirectJkSourceAutoPolicy::generic_f && maximum_angular <= 2) {
    if (!(screening > 0.0)) return "auto: screened SPD source requires a positive mask";
  } else if (maximum_angular != 3 || !generic_fock) {
    return "auto: retain generated/lower-angular schedule";
  }
  // Small screened s/p/d KS sources also amortize over a cold SCF. The old
  // Cartesian floor excluded useful spherical sources (e.g. 96 public AOs)
  // even though their complete resident inventory was comfortably bounded.
  const bool screened_spd =
      policy == DirectJkSourceAutoPolicy::screened_hybrid_cold && maximum_angular <= 2;
  const auto minimum_aos = screened_spd ? 24U : 64U;
  const auto minimum_direct_aos = screened_spd ? 24U : (small ? 64U : 128U);
  if (nbf < minimum_aos || direct_nbf < minimum_direct_aos)
    return "auto: source below cold reuse threshold";
  if (maximum_iterations < 8) return "auto: short iteration limit";
  return nullptr;
}

/** Expand screened SPD candidates without widening the incumbent f-shell cap. */
constexpr std::size_t direct_jk_source_value_ceiling(DirectJkSourceSelection selection,
                                                     DirectJkSourceAutoPolicy policy,
                                                     unsigned maximum_angular) noexcept {
  if (policy == DirectJkSourceAutoPolicy::small_screened_cold) return 512ULL << 20;
  if (selection == DirectJkSourceSelection::forced ||
      (policy != DirectJkSourceAutoPolicy::generic_f && maximum_angular <= 2))
    return addressable_direct_jk_ceiling(16ULL << 30);
  return addressable_direct_jk_ceiling(8ULL << 30);
}

// Complete canonical population needs both the values and its transient
// inverse map. A short quote leaves the uncached recurrence intact.
constexpr bool canonical_lr_source_fits(std::size_t values, std::size_t inverse,
                                         std::size_t allowance) noexcept {
  return values > 0 && values <= allowance && inverse <= allowance - values;
}

/** Admit quartic values only after the complete consumer and source overhead. */
constexpr std::size_t direct_jk_source_allowance(
    std::size_t nbf, unsigned maximum_iterations, std::size_t required, std::size_t overhead,
    std::size_t budget, std::size_t ceiling,
    DirectJkSourceAutoPolicy policy = DirectJkSourceAutoPolicy::generic_f) noexcept {
  const auto minimum_aos = policy == DirectJkSourceAutoPolicy::screened_hybrid_cold ? 24U : 64U;
  if (nbf < minimum_aos || maximum_iterations < 4 || required > budget ||
      overhead > budget - required)
    return 0;
  const auto remaining = budget - required - overhead;
  return remaining < ceiling ? remaining : ceiling;
}

}  // namespace generativeqc::scf::cuda_execution
