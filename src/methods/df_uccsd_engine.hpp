#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "cc/t1_diagnostic.hpp"
#include "cc/uccsd_solver.hpp"
#include "hf/reference.hpp"
#include "integrals/correlation_backend.hpp"
#include "posthf/df_interaction_source.hpp"
#include "response/solve.hpp"
#include "response/unrestricted.hpp"
#include "scf/fock_prepared.hpp"

namespace generativeqc::methods::detail {

/** Inputs for the compiler-generated DF-UCCSD / DF-UCCSD(T) execution path.
 *
 * Bridges a converged UHF reference and its DensityFittedInteractionSource to
 * the device-resident CUDA engine (`f12::detail::UhfCcsdCudaEngine`) and CPU
 * AOT kernels (`f12_ccsd_uhf_internal.hpp`), avoiding dense O(V^4)/O(OV^3)
 * storage and singleton-tile (T) loops. Supports both full-DF UHF and exact
 * UHF references (with DF correlation) as well as frozen-core active spaces.
 */
struct DfUccsdRequest {
  const hf::UnrestrictedPhysicalReference& reference;
  const posthf::DensityFittedInteractionSource& fitted;
  const scf::PreparedFockPlan& reference_plan;
  const response::SpinResponseProblem* orbital_problem{};
  cc::SolverOptions options{};
  integrals::CorrelationIntegralBackend backend{};
  std::size_t frozen_core{};
  bool triples{};
  bool compute_forces{};
  bool cuda{};
  int device{};
  std::size_t charged_reference_capacity{};
};

/** Completed DF-UCCSD / DF-UCCSD(T) energy, optional forces, and diagnostics. */
struct DfUccsdResult {
  bool converged{};
  std::size_t iterations{};
  double correlation_energy{};
  double triples_energy{};
  double energy_change{};
  double singles_residual{};
  double doubles_residual{};
  double minimum_denominator{};
  std::size_t triples_count{};
  std::size_t numeric_capacity_bytes{};
  std::size_t triples_workspace_bytes{};
  bool mo_host_staged{};
  std::vector<double> forces;
  response::GmresResult orbital_response;
  double problem_seconds{};
  double solver_seconds{};
  double iteration_seconds{};
  double triples_seconds{};
  std::size_t graph_calls{};
  // Documented singles-amplitude T1 diagnostic; populated only when converged.
  std::optional<cc::T1Diagnostic> t1_diagnostic;
};

/** Pre-flight numeric byte bound for DF-UCCSD / DF-UCCSD(T) without dense O(V^4) storage. */
std::size_t estimate_df_uccsd_capacity(std::size_t nbf, std::size_t naux, std::size_t alpha,
                                       std::size_t beta, std::size_t frozen_core,
                                       const cc::SolverOptions& options, bool triples,
                                       bool compute_forces, bool cuda,
                                       std::size_t reference_capacity);

/** Execute DF-UCCSD or DF-UCCSD(T) energy (and optional analytic forces). */
DfUccsdResult run_df_uccsd(const DfUccsdRequest& request);

}  // namespace generativeqc::methods::detail
