#pragma once

#include <memory>
#include <string>

#include "scf/cuda/direct_jk_source_policy.hpp"
#include "scf/cuda_direct_jk_device.hpp"

namespace generativeqc::scf::cuda_execution {

/** Immutable scientific identities for a directly constructed Full/LR source. */
struct DirectJkExchangeCombination {
  FockBuildSpec full, range;
};

/** Method-neutral lease of immutable operator- and precision-bound ERIs.
 * The common Direct provider remains the scientific owner. Consumers assemble
 * their own HF/KS equations and retire captured borrowers before this lease.
 * The caller-owned stream outlives destruction. An immutable-geometry owner may
 * retain this lease for post-SCF value consumers, but these zero-order values
 * never authorize a derivative action: gradients use the primary provider's
 * derivative metadata and evaluate derivative integrals.
 */
class DirectJkSourceLease {
 public:
  /** Radial identity and source precision are immutable. Range leases accept
   * matching pure K only. Mixed sources use restricted full/SR/LR through-d
   * FP32 recurrence/storage, with FP64 products and accumulation;
   * a strict phase must retire them and construct a separate FP64 lease. */
  explicit DirectJkSourceLease(cudaStream_t stream,
                               FockOperator source_operator = FockOperator::FullRange,
                               double omega = 0.0, bool mixed_recurrence = false)
      : stream_(stream),
        source_operator_(source_operator),
        source_omega_(omega),
        mixed_recurrence_(mixed_recurrence) {}
  ~DirectJkSourceLease();
  DirectJkSourceLease(const DirectJkSourceLease&) = delete;
  DirectJkSourceLease& operator=(const DirectJkSourceLease&) = delete;

  /** Optional resource/capability refusal returns SUCCESS with active()==false.
   * Driver and numerical errors propagate; no partially built source is used.
   * required is the complete mandatory consumer admission, not free VRAM.
   * Forced selection never bypasses capacity/capability gates.
   * own_outputs=false borrows the consumer's raw J/K slots; compensation and
   * audits remain lease-owned, and enqueue must receive those consumer slots.
   * auto_policy defaults to the unchanged RHF generic/f-shell domain. The KS
   * screened policy is opt-in and does not turn the iteration limit into an
   * expected reuse count.
   * bucket_mask defaults to complete residency. Partial masks share the full
   * source's immutable Schwarz layout; uncached buckets remain exact Direct.
   * combination optionally binds signed exact Full/LR exchange terms during
   * complete strict restricted GPU construction, avoiding a second source.
   * Unsupported combinations retain a usable raw lease with unchanged identity.
   */
  generativeqc_status prepare(
      int device, const std::vector<core::System>& systems, unsigned maximum_iterations,
      std::size_t direct_nbf, std::size_t required, std::size_t budget, const char* selection_value,
      const char* trace_name, bool cold_phase = false, bool generic_fock = false,
      double screening = 0.0, std::size_t value_ceiling = 8ULL << 30, bool own_outputs = true,
      DirectJkSourceAutoPolicy auto_policy = DirectJkSourceAutoPolicy::generic_f,
      std::uint32_t bucket_mask = (1U << 28) - 1, unsigned spins = 1,
      bool fit_buckets_to_capacity = false, std::size_t host_ceiling = 0,
      std::uint32_t host_bucket_mask = (1U << 28) - 1, std::size_t host_tile_bytes = 256ULL << 20,
      std::size_t disk_ceiling = 0, std::uint32_t disk_bucket_mask = (1U << 28) - 1,
      const std::string& disk_directory = {},
      const DirectJkExchangeCombination* combination = nullptr,
      bool require_shared_lr_population = false);
  bool active() const noexcept { return direct_ != nullptr; }
  bool mixed_recurrence() const noexcept { return mixed_recurrence_; }
  std::size_t capacity_bytes() const noexcept { return capacity_bytes_; }
  std::size_t value_bytes() const noexcept { return value_bytes_; }
  const std::string& reason() const noexcept { return reason_; }

  /** Enqueue raw RKS/UKS J/K without applying scientific coefficients.
   * Preserve the caller's Schwarz threshold on each contraction. A null error
   * slot uses the lease's own slot. No allocation, upload or success-path fence
   * occurs on device-only leases; opt-in host leases stage bounded tiles and
   * fence pinned reuse, and require eager execution. Outputs outlive the audit.
   */
  generativeqc_status enqueue(FockBuildSpec spec, const double* density, double* coulomb,
                              double* exchange, int* numerical_error, double screening,
                              std::string& detail, const double* beta = nullptr,
                              double* beta_exchange = nullptr);
  /** Prepare a coefficient-bound RSH K source before its first consumer.
   * Retains LR + (c_full/c_range) Full in the existing allocation. A finite
   * temporary-memory refusal preserves ordinary LR replay. Neither raw J nor
   * raw LR consumers may borrow an accepted composite source.
   */
  generativeqc_status combine_full_exchange(FockBuildSpec full, FockBuildSpec range,
                                            std::size_t maximum_transient_bytes);
  bool combined_exchange() const noexcept { return combined_exchange_; }
  /** Direct construction has no second full-source allocation or mutation. */
  bool combined_source_build() const noexcept { return combined_source_build_; }
  /** Enqueue K_LR + (c_full/c_range) K_full for the frozen restricted terms.
   * The consumer applies c_range once; ordinary raw-LR/J entry points reject it.
   */
  generativeqc_status enqueue_combined_exchange(FockBuildSpec full, FockBuildSpec range,
                                                const double* density, double* exchange,
                                                int* numerical_error, double screening,
                                                std::string& detail);
  /** Fence finite/census validation before publishing the last action.
   * At the frozen Schwarz threshold every uncached value must be evaluated.
   * A stricter replay predicate may skip recurrences but not source visits.
   */
  generativeqc_status audit();
  /** Completed physical work, not host graph-capture calls. */
  void observe_completed(std::size_t physical_focks) const noexcept;

  /** Optional lease-owned raw outputs; KS borrows its already admitted slots. */
  double* coulomb() const noexcept { return scratch_ && output_elements_ ? scratch_ : nullptr; }
  double* exchange() const noexcept {
    return scratch_ && output_elements_ ? scratch_ + matrix_elements_ : nullptr;
  }
  std::size_t matrix_elements() const noexcept { return matrix_elements_; }
  std::size_t value_count() const noexcept { return value_count_; }
  /** Stream-completed construction, including a later publication refusal. */
  std::size_t completed_value_count() const noexcept { return completed_values_; }
  const void* source_identity() const noexcept { return direct_.get(); }
  /** Explicit live device storage; capacity_bytes also includes host setup. */
  std::size_t device_bytes() const noexcept {
    return active() ? cuda_direct_jk_plan_diagnostic(direct_.get()).device_bytes +
                          (output_elements_ + correction_elements_) * sizeof(double) + sizeof(int) +
                          2 * sizeof(std::uint64_t)
                    : 0;
  }

 private:
  generativeqc_status enqueue_impl(FockBuildSpec spec, const double* density, double* coulomb,
                                   double* exchange, int* numerical_error, double screening,
                                   std::string& detail, const double* beta, double* beta_exchange);
  void release_values() noexcept;
  cudaStream_t stream_{};
  FockOperator source_operator_{FockOperator::FullRange};
  double source_omega_{};
  bool mixed_recurrence_{};
  std::unique_ptr<CudaDirectJkPlan, decltype(&destroy_cuda_direct_jk_plan)> direct_{
      nullptr, destroy_cuda_direct_jk_plan};
  double* scratch_{};
  int* error_{};
  int* last_error_{};
  std::uint64_t* census_{};
  std::size_t matrix_elements_{}, output_elements_{}, correction_elements_{};
  std::size_t capacity_bytes_{}, value_bytes_{}, value_count_{}, source_value_count_{};
  std::size_t completed_values_{};
  double source_screening_{}, last_screening_{};
  std::size_t host_value_bytes_{}, host_capacity_bytes_{}, disk_value_bytes_{};
  bool prepared_{};
  bool combined_exchange_{};
  bool combined_source_build_{};
  FockTermSpec combined_full_term_{}, combined_range_term_{};
  const char* selection_{"auto"};
  std::string reason_{"ineligible"};
};

}  // namespace generativeqc::scf::cuda_execution
