#ifndef GENERATIVEQC_DFT_DISPERSION_PERIODIC_DISPERSION_HPP
#define GENERATIVEQC_DFT_DISPERSION_PERIODIC_DISPERSION_HPP

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "core/periodic_cell.hpp"
#include "core/types.hpp"
#include "methods/named_ks_catalog.hpp"

namespace generativeqc::dft::dispersion {

/** Output of periodic classical dispersion evaluation (D3(BJ), D3(0), or D4-EEQ).
 *
 * `forces` follows GenerativeQC's convention (-dE/dR, Hartree/Bohr).
 * `stress` follows GenerativeQC's Cauchy stress convention ((1/V) dE/d(eps),
 * row-major 3x3, Hartree/Bohr^3).
 */
struct PeriodicDispersionResult {
  double energy{};
  std::vector<double> forces;
  std::array<double, 9> stress{};
  bool has_forces{false};
  bool has_stress{false};
};

/** Evaluate periodic lattice-summed DFT-D3(BJ), DFT-D3(0), or DFT-D4-EEQ
 * dispersion energy, exact analytic nuclear forces, and exact analytic Cauchy
 * stress for a 3-D periodic unit cell.
 *
 * Supported `dispersion.kind` values:
 *   1: D3(BJ) (two-body + optional ATM three-body when s9 > 0)
 *   2: D3(0)  (two-body + optional ATM three-body when s9 > 0)
 *   3: D4-EEQ (3-D Ewald periodic EEQ charges + two-body + optional ATM;
 *              composite_profile == 0)
 *
 * When `maximum_bytes > 0`, every simultaneously retained workspace buffer
 * (neighbor lists, reciprocal vectors, dense D4 EEQ matrix, and atom arrays)
 * is bounded against `maximum_bytes` before allocation; exceeding the limit
 * sets `*budget_exceeded = true` (when non-null) and returns `false`.
 */
bool evaluate_periodic_dispersion(const core::PeriodicCell& cell, const core::System& system,
                                  const methods::named_ks::Dispersion& dispersion,
                                  bool compute_forces, bool compute_stress,
                                  PeriodicDispersionResult& out, std::string& error,
                                  std::uint64_t maximum_bytes = 0, bool* budget_exceeded = nullptr);

#if GENERATIVEQC_HAS_CUDA
/** Evaluate periodic lattice-summed DFT-D3(BJ), DFT-D3(0), or DFT-D4-EEQ
 * dispersion energy, exact analytic nuclear forces, and exact analytic Cauchy
 * stress on the requested CUDA device.
 *
 * Uses the shared host/device D3/D4/EEQ point kernels over CSR
 * periodic neighbor lists and reciprocal Ewald vectors on device, honoring
 * `maximum_bytes` across both host staging and device allocations.
 */
bool evaluate_periodic_dispersion_cuda(const core::PeriodicCell& cell, const core::System& system,
                                       const methods::named_ks::Dispersion& dispersion,
                                       int device_id, bool compute_forces, bool compute_stress,
                                       PeriodicDispersionResult& out, std::string& error,
                                       std::uint64_t maximum_bytes = 0,
                                       bool* budget_exceeded = nullptr);
#endif

}  // namespace generativeqc::dft::dispersion

#endif  // GENERATIVEQC_DFT_DISPERSION_PERIODIC_DISPERSION_HPP
