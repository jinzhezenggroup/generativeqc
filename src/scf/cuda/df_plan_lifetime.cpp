#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "scf/cuda/df_eigensystem.hpp"
#include "scf/cuda/df_final_validation.hpp"
#include "scf/cuda/df_plan_internal.hpp"
#include "scf/cuda/df_plan_setup.hpp"
#include "scf/cuda/df_scf_library.hpp"
#include "scf/cuda/df_scf_state.hpp"

namespace generativeqc::scf::cuda_df {

std::uint64_t next_factor_basis_identity() noexcept {
  static std::atomic<std::uint64_t> next{1};
  // A wrapped counter must never recycle an identity. Zero is ineligible;
  // saturation conservatively disables the path for future plans.
  auto value = next.load(std::memory_order_relaxed);
  while (value != 0) {
    if (next.compare_exchange_weak(value, value + 1, std::memory_order_relaxed)) return value;
  }
  return 0;
}

void release(CudaDensityFittingJkPlan& plan) noexcept {
  if (plan.device_id >= 0) (void)cudaSetDevice(plan.device_id);
  // Drain all queued kernels and async pageable transfers on plan.stream before
  // freeing owned device buffers, cuBLAS/cuSOLVER handles, or host backing.
  if (plan.stream != nullptr) (void)cudaStreamSynchronize(plan.stream);
  destroy_persistent_scf_state(plan.persistent_scf_state);
  destroy_ordinary_eigensystem(plan.ordinary_eigensystem);
  destroy_final_validation(plan.final_validation);
  cuda_execution::destroy_cuda_df_md_owner(plan.md_coulomb);
  plan.charge_contraction.reset();
  plan.coulomb_contraction.reset();
  plan.metric_project.reset();
  plan.metric_rotate.reset();
  for (std::size_t i = 0; i != plan.metric_charge.size(); ++i) {
    plan.metric_charge[i].reset();
    plan.metric_potential[i].reset();
  }
  destroy_cuda_density_fitting_integral_source(plan.integral_source);
  (void)runtime::resource_cuda_free(plan.inverse_square_roots);
  (void)runtime::resource_cuda_free(plan.metric_eigenvectors);
  (void)runtime::resource_cuda_free(plan.metric_eigenvalues);
  (void)runtime::resource_cuda_free(plan.cholesky_response_root);
  (void)runtime::resource_cuda_free(plan.three_center);
  (void)runtime::resource_cuda_free(plan.packed_raw);
  (void)runtime::resource_cuda_free(plan.primary_density);
  (void)runtime::resource_cuda_free(plan.secondary_density);
  (void)runtime::resource_cuda_free(plan.total_density);
  (void)runtime::resource_cuda_free(plan.auxiliary_density);
  (void)runtime::resource_cuda_free(plan.coulomb);
  (void)runtime::resource_cuda_free(plan.alpha_exchange);
  (void)runtime::resource_cuda_free(plan.beta_exchange);
  (void)runtime::resource_cuda_free(plan.auxiliary_tile_values);
  (void)runtime::resource_cuda_free(plan.exchange_intermediate);
  (void)runtime::resource_cuda_free(plan.exchange_contributions);
  (void)runtime::resource_cuda_free(plan.exchange_tile_output);
  (void)runtime::resource_cuda_free(plan.exchange_density_column_major);
  plan.eigen_handles.reset();
  release_df_blas(plan);
  if (plan.stream != nullptr) (void)cudaStreamDestroy(plan.stream);
  plan = {};
}

generativeqc_status fail_plan(CudaDensityFittingJkPlan* plan, generativeqc_status status) {
  if (plan != nullptr) {
    release(*plan);
    delete plan;
  }
  return status;
}

void destroy_persistent_scf_state(void*& opaque) noexcept {
  delete static_cast<PersistentScfState*>(opaque);
  opaque = nullptr;
}

}  // namespace generativeqc::scf::cuda_df
