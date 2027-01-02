#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "core/types.hpp"
#include "generativeqc/generativeqc.h"
#include "methods/method.hpp"
#include "methods/named_ks_catalog.hpp"

namespace generativeqc::methods::detail {

/** Classify native periodic DFT/band error strings into their semantic C API
 * status so budget, admission, and convergence errors are not collapsed to
 * INTERNAL_ERROR. */
generativeqc_status classify_periodic_dft_error_status(const std::string& detail) noexcept;

/** Prepare a periodic Gaussian DFT calculation (CPU or CUDA) for single-cell
 * energy, forces, stress, band structure, CPKS HVP, and q-point DFPT. */
std::unique_ptr<PreparedCalculation> prepare_periodic_pbe_calculation(
    const Capabilities& capabilities, core::ContextState& context, core::System system,
    const generativeqc_method_descriptor& descriptor, const core::System* auxiliary_basis,
    const named_ks::Dispersion* dispersion = nullptr, std::uint64_t dispersion_maximum_bytes = 0);

}  // namespace generativeqc::methods::detail
