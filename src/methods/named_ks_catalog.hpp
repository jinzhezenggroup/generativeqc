#pragma once

#include <cstdint>
#include <span>
#include <string_view>

#include "generativeqc/generativeqc.h"

namespace generativeqc::core {
struct System;
}

namespace generativeqc::methods::named_ks {

struct NonlocalCorrelation {
  generativeqc_nonlocal_variant variant{};  // Zero denotes an absent primitive.
  double b{}, c{}, coefficient{};
};

/** Compiler-owned, geometry-only correction. Kind: none, D3(BJ), D3(0), D4-EEQ, CHG.
 * Cutoffs and switching widths are in Bohr; zero denotes no cutoff for D3. */
struct Dispersion {
  std::uint32_t kind{};
  double s6{}, s8{}, s9{}, a1{}, a2{}, rs6{}, rs8{}, alp{};
  double cn_cutoff{}, pair_cutoff{}, atm_cutoff{}, pair_switch_width{}, atm_switch_width{};
  double ga{}, gc{}, charge_cn_cutoff{};
  // 0: ordinary D4. 1: the complete, basis-bound r2SCAN-3c D4 + gCP profile.
  std::uint32_t composite_profile{};
};

/** Compiler-owned post-SCF spin-component-scaled PT2 correlation primitive for
 * double-hybrid DFT: E_PT2 = opposite_spin * E_OS + same_spin * E_SS. */
struct Pt2Correlation {
  double opposite_spin{};
  double same_spin{};
  bool frozen_core{};

  [[nodiscard]] constexpr bool active() const noexcept {
    return opposite_spin != 0.0 || same_spin != 0.0;
  }
};

/** Build-time compiler output, owned once by the native library. These flags
 * describe catalog representability, never per-system scientific admission. */
struct Method {
  std::string_view name, source, identity, domain;
  generativeqc_method carrier;
  std::uint32_t spin, component_offset, component_count;
  std::uint32_t exchange_offset, exchange_count;
  bool cpu, cuda;
  std::string_view reason;
  double range_omega{};
  NonlocalCorrelation nonlocal{};
  Dispersion dispersion{};
  Pt2Correlation pt2{};
  const generativeqc_basis_template_descriptor_v1* bound_basis{};
  std::string_view basis_name, basis_identity;
  /** Registry presentation may differ from preparation; zero leaves discovery explicit. */
  std::int32_t registry_carrier{};
};

GENERATIVEQC_API std::span<const Method> methods() noexcept;
GENERATIVEQC_API const Method* find_method(std::string_view name) noexcept;
/** Resolve the exact all-electron semilocal CPU DF energy inventory program.
 * Lookup does not admit a basis, provider layout or runtime budget. */
GENERATIVEQC_API const Method* cpu_df_energy_program(std::string_view identity) noexcept;
/** Resolve the exact explicit CPU DF-JK hybrid inventory program (PBE0 RKS/UKS).
 * Lookup never substitutes DF-J or Direct ERIs. */
GENERATIVEQC_API const Method* cpu_df_jk_program(std::string_view identity) noexcept;
/** Bound CPU r2SCAN-3c graph for a composed electronic plus D4/gCP host lease. */
GENERATIVEQC_API const Method* cpu_r2scan3c_host_program(std::string_view identity) noexcept;
GENERATIVEQC_API std::span<const generativeqc_ks_semilocal_component> components(
    const Method& method) noexcept;
GENERATIVEQC_API std::span<const generativeqc_ks_exchange_term> exchanges(
    const Method& method) noexcept;

/** Copy the complete electronic program, preserving all caller execution controls.
 * Correction-bearing callers must also retain dispersion in their native owner. */
void electronic_options(const Method& method, generativeqc_ks_options& options) noexcept;

/** Compare actual normalized orbital data against the method's immutable
 * template. A display name or caller-provided checksum cannot authorize it. */
void validate_bound_basis(const Method& method, const core::System& system);

}  // namespace generativeqc::methods::named_ks
