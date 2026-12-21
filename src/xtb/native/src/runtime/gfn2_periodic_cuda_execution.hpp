#ifndef GENERATIVEQC_XTB_RUNTIME_GFN2_PERIODIC_CUDA_EXECUTION_HPP
#define GENERATIVEQC_XTB_RUNTIME_GFN2_PERIODIC_CUDA_EXECUTION_HPP

#include <memory>
#include <string>
#include <vector>

#include "runtime/gfn2_periodic_cpu_execution.hpp"

namespace generativeqc::xtb::detail {

/** Persistent context-owned cache for CUDA periodic Gamma-point GFN2-xTB execution.
 *
 *  Executes periodic integrals, Ewald/Wigner-Seitz electrostatics, periodic D4,
 *  SCC generalized eigensolves, analytic forces, and analytic Cauchy stress
 *  directly on the selected CUDA device with bounded persistent workspaces and
 *  no CPU scientific fallback. Warm SCC checkpoints live on device and are
 *  automatically invalidated whenever topology, solver policy, or the unit cell
 *  lattice changes.
 */
class Gfn2PeriodicCudaExecutionCache {
 public:
  explicit Gfn2PeriodicCudaExecutionCache(int device_id = 0, void* stream = nullptr);
  ~Gfn2PeriodicCudaExecutionCache();

  Gfn2PeriodicCudaExecutionCache(const Gfn2PeriodicCudaExecutionCache&) = delete;
  Gfn2PeriodicCudaExecutionCache& operator=(const Gfn2PeriodicCudaExecutionCache&) = delete;

  void clear_warm_checkpoints() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;

  friend generativeqc_xtb_status_t execute_periodic_gfn2_cuda(
      Gfn2PeriodicCudaExecutionCache& cache, const Gfn2PeriodicBatchRequest& request,
      std::vector<Gfn2PeriodicSystemResult>& results, std::string& error);
};

/** Execute a 3-D Gamma-point periodic GFN2-xTB CUDA batch (energy, forces, stress). */
generativeqc_xtb_status_t execute_periodic_gfn2_cuda(Gfn2PeriodicCudaExecutionCache& cache,
                                                     const Gfn2PeriodicBatchRequest& request,
                                                     std::vector<Gfn2PeriodicSystemResult>& results,
                                                     std::string& error);

}  // namespace generativeqc::xtb::detail

#endif  // GENERATIVEQC_XTB_RUNTIME_GFN2_PERIODIC_CUDA_EXECUTION_HPP
