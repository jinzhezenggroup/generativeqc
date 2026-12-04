#pragma once
#include <span>
#include <string>

#include "generativeqc/generativeqc.h"
#include "integrals/ecp.hpp"

namespace generativeqc::integrals {
struct EcpCudaAddCapacity {
  std::size_t device_bytes{}, host_staging_bytes{};
};

/** Numeric scratch for the checked production add, excluding the caller's
 * matrices and CUDA context. Does not construct a grid or allocate a buffer. */
EcpCudaAddCapacity quote_ecp_cuda_add(const core::System& system, bool derivatives);

/** Checked local/nonlocal +dE/dR. D is borrowed on its producing stream;
 * the only host publication is [local, nonlocal][3*atoms]. The quote excludes
 * the callers' output and the retained calculation but includes the compact
 * device result. All provider work is synchronous with respect to the borrow. */
EcpCudaAddCapacity quote_ecp_cuda_gradient(const core::System& system);
generativeqc_status ecp_gradient_cuda(int device, const core::System& system, void* stream,
                                      std::span<const double> alpha, std::span<const double> beta,
                                      std::span<double> output, std::size_t maximum_device_bytes,
                                      std::string& detail);

// Raw CUDA grids retain their independently qualified domain. Checked production
// calls select fixed grids internally and do not consume raw grid arguments.
inline generativeqc_status validate_ecp_cuda_grid(unsigned radial, unsigned polar,
                                                  std::string& detail) {
  if (radial < 16 || radial > 512 || polar < 8 || polar > 96) {
    detail = "CUDA ECP quadrature requires 16..512 radial and 8..96 polar points";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}
// Host export for independent validation and existing host-visible consumers.
// `is_qualified_spherical_g_ecp_cuda_system` exposes the small-core MDF spherical-g
// admission predicate through the `integrals/ecp_cuda.hpp` boundary so SCF CUDA
// one-electron staging does not depend directly on `integrals/ecp_f12_catalog.hpp`.
bool is_qualified_spherical_g_ecp_cuda_system(const core::System& system);
// `allow_cartesian_g_for_spherical_parent` is restricted to internal one-electron
// Cartesian staging whose public parent system already passed
// `is_qualified_spherical_g_ecp_cuda_system` (#3529); direct Cartesian g calls remain fail-closed.
generativeqc_status ecp_integrals_cuda(int device, const core::System& system, unsigned radial,
                                       unsigned polar, bool derivatives, EcpData& output,
                                       std::string& detail, bool convergence = false,
                                       bool allow_cartesian_g_for_spherical_parent = false);
// Production device consumer: add values to hcore and/or -D:dV to forces.
// Pointers and stream are borrowed; no host integral or density staging.
generativeqc_status add_ecp_cuda(int device, const core::System& system, void* stream,
                                 double* hcore, const double* density, double* forces,
                                 std::string& detail, double derivative_scale = 1.0);
}  // namespace generativeqc::integrals
