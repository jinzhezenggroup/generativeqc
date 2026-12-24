#pragma once

// Host-only queued CUDA/provider doubles. The physical controller and its
// small-matrix scalar affine kernels run with deferred launch semantics.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "dft/cuda_ks_resident_fock.hpp"

using cudaStream_t = void*;
using cudaError_t = int;
constexpr int cudaDevAttrComputeCapabilityMajor = 0;
inline cudaError_t cudaDeviceGetAttribute(int*, int, int) { std::abort(); }
constexpr int cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorNotSupported = 2,
              cudaErrorInvalidResourceHandle = 3, cudaErrorStreamCaptureUnsupported = 4,
              cudaErrorMemoryAllocation = 5;
constexpr int cudaMemoryTypeDevice = 2, cudaMemcpyDeviceToHost = 1, cudaMemcpyDeviceToDevice = 2,
              cudaMemcpyHostToDevice = 3;
using cudaStreamCaptureStatus = int;
constexpr int cudaStreamCaptureStatusNone = 0, cudaStreamCaptureStatusActive = 1;
struct cudaPointerAttributes {
  int type, device;
};
#define __global__
#define __host__
#define __device__
struct QueueDimension {
  unsigned x, y{};
};
inline QueueDimension blockIdx{0}, threadIdx{0}, blockDim{128}, gridDim{1};
struct dim3 {
  unsigned x;
  dim3(unsigned first, unsigned) : x(first) {}
  operator unsigned() const { return x; }
};
using std::isfinite;

namespace queue_test {
inline std::vector<std::function<void()>> pending;
inline int launches{}, fail_launch{}, fences{}, late_reads{};
inline bool returned{}, capturing{}, revoked{};
inline bool valid_fock_binding{true};
inline unsigned spins = 1;
inline bool fitted{}, pure{}, allow_pair_rows{};
enum class ResidentFailure {
  none,
  canonical_oom,
  values_oom,
  numerical,
  unsupported,
  creation_device
};
inline ResidentFailure resident_failure{};
inline unsigned plan_creations{}, live_plans{}, range_replays{}, range_cached{};

inline cudaStream_t stream = reinterpret_cast<void*>(8);
inline std::vector<double> metadata(256);
inline void reset_action(int failure = 0) {
  if (!pending.empty()) throw std::runtime_error("undrained preparation");
  launches = fences = late_reads = 0;
  fail_launch = failure;
  returned = false;
}
}  // namespace queue_test

inline cudaError_t cudaGetLastError() {
  return ++queue_test::launches == queue_test::fail_launch ? cudaErrorInvalidValue : cudaSuccess;
}
inline cudaError_t cudaGetDevice(int* device) {
  *device = 0;
  return cudaSuccess;
}
inline cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attributes, const void*) {
  *attributes = {cudaMemoryTypeDevice, 0};
  return cudaSuccess;
}
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* capture) {
  *capture = queue_test::capturing ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
  return cudaSuccess;
}
inline cudaError_t cudaMemsetAsync(void* destination, int value, std::size_t bytes, cudaStream_t) {
  queue_test::pending.emplace_back([=] { std::memset(destination, value, bytes); });
  return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* destination, const void* source, std::size_t bytes, int,
                                   cudaStream_t) {
  queue_test::pending.emplace_back([=] { std::memcpy(destination, source, bytes); });
  return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t) {
  ++queue_test::fences;
  auto work = std::move(queue_test::pending);
  queue_test::pending.clear();
  for (auto& operation : work) operation();
  return cudaSuccess;
}
inline cudaError_t cudaMalloc(void** pointer, std::size_t bytes) {
  *pointer = std::malloc(bytes);
  return *pointer ? cudaSuccess : cudaErrorInvalidValue;
}
inline cudaError_t cudaFree(void* pointer) {
  std::free(pointer);
  return cudaSuccess;
}
inline const char* cudaGetErrorString(cudaError_t) { return "injected CUDA launch rejection"; }
namespace generativeqc::runtime {
inline auto resource_cuda_malloc(void** pointer, std::size_t bytes) {
  return cudaMalloc(pointer, bytes);
}
inline auto resource_cuda_free(void* pointer) { return cudaFree(pointer); }
}  // namespace generativeqc::runtime
inline int atomicAdd(int* pointer, int value) {
  const int old = *pointer;
  *pointer += value;
  return old;
}
inline int atomicExch(int* pointer, int value) {
  const int old = *pointer;
  *pointer = value;
  return old;
}
inline int atomicOr(int* pointer, int value) {
  const int old = *pointer;
  *pointer |= value;
  return old;
}
template <class Function, class... Args>
void queue_kernel(unsigned blocks, unsigned threads, Function function, Args... args) {
  queue_test::pending.emplace_back([=] {
    gridDim.x = blocks;
    blockDim.x = threads;
    for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x)
      for (threadIdx.x = 0; threadIdx.x < threads; ++threadIdx.x) function(args...);
  });
}

using generativeqc_status = int;
constexpr int GENERATIVEQC_STATUS_SUCCESS = 0, GENERATIVEQC_STATUS_INVALID_ARGUMENT = 1,
              GENERATIVEQC_STATUS_NUMERICAL_FAILURE = 2, GENERATIVEQC_STATUS_OUT_OF_MEMORY = 3,
              GENERATIVEQC_STATUS_NOT_IMPLEMENTED = 4, GENERATIVEQC_STATUS_CUDA_ERROR = 5,
              GENERATIVEQC_STATUS_INTERNAL_ERROR = 6;
namespace generativeqc {
namespace molecule {
inline std::size_t cartesian_ao_count(const core::System&) { return 2; }
}  // namespace molecule
namespace nlc {
enum class Vv10Variant { vv10 };
enum class Vv10DensityDomain { MolecularV1 };
struct Correlation {
  Vv10Variant variant{Vv10Variant::vv10};
  double b{6}, c{0.01}, coefficient{1};
};
}  // namespace nlc
namespace scf {
enum class FockBackend { Cuda };
enum class FockPrecision { Float64 };
enum class FockSchedule { CudaIndependent };
enum class FockSpin { Restricted, Unrestricted };
enum class FockOperator { FullRange, LongRange };
enum class FockApproximation { Exact, DensityFitted };
struct Term {
  bool present{true};
  double coefficient{1};
  FockOperator op{FockOperator::FullRange};
  double omega{};
  FockApproximation approximation{FockApproximation::Exact};
  bool operator==(const Term&) const = default;
};
struct FockBuildSpec {
  unsigned version{1}, derivative_order{};
  FockSpin spin{FockSpin::Restricted};
  Term coulomb{}, exchange{};
  bool operator==(const FockBuildSpec&) const = default;
};
struct ResolvedFockBuild {
  FockBackend backend{FockBackend::Cuda};
  FockBuildSpec spec{};
  FockPrecision precision{FockPrecision::Float64};
  FockSchedule schedule{FockSchedule::CudaIndependent};
  double screening_tolerance{}, metric_relative_threshold{};
  bool operator==(const ResolvedFockBuild&) const = default;
};
struct CudaDensityFittingIntegralSource {};
struct CudaDensityFittingJkPlan {};
struct PreparedFockPlan {
  ResolvedFockBuild model;
  const ResolvedFockBuild& strategy() const { return model; }
  const core::System& system() const {
    static core::System system;
    return system;
  }
  bool matches_system(const core::System& other) const { return &other == &system(); }
  const CudaDensityFittingJkPlan* cuda_fitted_source() const {
    static CudaDensityFittingJkPlan plan;
    return &plan;
  }
};
inline PreparedFockPlan primary;
inline ResolvedFockBuild correction;
struct PreparedBinding {
  int device_id{};
  cudaStream_t stream{queue_test::stream};
  std::size_t nbf{2};
  explicit operator bool() const { return true; }
};
inline PreparedBinding prepared_cuda_fock_binding(const PreparedFockPlan&) { return {}; }
struct CudaDfReadonlySource {
  int device_id{};
  cudaStream_t stream{queue_test::stream};
  CudaDensityFittingIntegralSource* integrals{};
  const double* whitening{};
  std::size_t nao{2}, naux{3};
  std::uint64_t identity{1};
  bool operator==(const CudaDfReadonlySource&) const = default;
  explicit operator bool() const { return integrals != nullptr; }
};
struct CudaDfReadonlyMetric {
  std::size_t naux{};
  std::uint64_t identity{};
  double relative_threshold{};
  explicit operator bool() const { return false; }
  bool operator==(const CudaDfReadonlyMetric&) const = default;
};
struct CudaDfReadonlyBasis {
  double range_omega{};
  explicit operator bool() const { return false; }
  bool operator==(const CudaDfReadonlyBasis&) const = default;
};
inline CudaDfReadonlyMetric cuda_density_fitting_readonly_metric(const CudaDensityFittingJkPlan*) {
  return {};
}
inline CudaDfReadonlyBasis cuda_density_fitting_readonly_basis(
    const CudaDensityFittingIntegralSource*) {
  return {};
}
inline CudaDfReadonlySource cuda_density_fitting_readonly_source(const CudaDensityFittingJkPlan*) {
  static CudaDensityFittingIntegralSource integral;
  return {0, queue_test::stream, &integral, queue_test::metadata.data() + 160, 2, 3, 1};
}
inline generativeqc_status enqueue_cuda_density_fitting_raw_values(
    CudaDensityFittingIntegralSource*, std::size_t, std::size_t pairs, void* stream, double* output,
    std::string&) {
  return cudaMemsetAsync(output, 0, pairs * 3 * sizeof(double), stream);
}
struct CudaDirectJkDiagnostic {
  std::size_t device_bytes{128}, resident_value_bytes{};
  std::uint64_t resident_values_completed{};
};
struct CudaDirectJkPlan {
  CudaDirectJkDiagnostic diagnostic;
  bool canonical{true}, optional{};
  FockOperator resident_operator{FockOperator::FullRange};
};
inline generativeqc_status create_cuda_direct_jk_resident_plan_on_stream(
    int, const std::vector<core::System>&, double, std::size_t, cudaStream_t,
    CudaDirectJkPlan** plan, CudaDirectJkDiagnostic& diagnostic, std::string&) {
  const bool optional = ++queue_test::plan_creations == 2;
  if (optional && queue_test::resident_failure == queue_test::ResidentFailure::creation_device) {
    *plan = nullptr;
    return GENERATIVEQC_STATUS_CUDA_ERROR;
  }
  *plan = new CudaDirectJkPlan;
  ++queue_test::live_plans;
  (*plan)->optional = optional;
  // Direct preparation recovers canonical-storage OOM on through-d sources:
  // a successful plan may support replay without the canonical value layout.
  (*plan)->canonical =
      !optional || queue_test::resident_failure != queue_test::ResidentFailure::canonical_oom;
  diagnostic = (*plan)->diagnostic;
  return GENERATIVEQC_STATUS_SUCCESS;
}
inline void destroy_cuda_direct_jk_plan(CudaDirectJkPlan* plan) {
  if (plan) --queue_test::live_plans;
  delete plan;
}
inline bool cuda_direct_jk_linear_available(const CudaDirectJkPlan* plan) {
  return plan && plan->canonical;
}
inline CudaDirectJkDiagnostic cuda_direct_jk_plan_diagnostic(const CudaDirectJkPlan* plan) {
  return plan->diagnostic;
}
inline std::size_t cuda_direct_jk_resident_value_bytes(const CudaDirectJkPlan* plan) {
  return cuda_direct_jk_linear_available(plan) ? 64 : 0;
}
inline generativeqc_status prepare_cuda_direct_jk_range_resident_values(CudaDirectJkPlan* plan,
                                                                        std::size_t allowance,
                                                                        std::uint32_t,
                                                                        FockOperator op, double,
                                                                        std::string& detail) {
  if (!plan->canonical) {
    detail = "compact resident values require the prepared Schwarz rows";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  if (plan->optional) {
    using Failure = queue_test::ResidentFailure;
    if (queue_test::resident_failure == Failure::values_oom)
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    if (queue_test::resident_failure == Failure::numerical)
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    if (queue_test::resident_failure == Failure::unsupported)
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  if (allowance < 64) return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  if (!plan->diagnostic.resident_value_bytes) plan->diagnostic.device_bytes += 64;
  plan->diagnostic.resident_value_bytes = 64;
  plan->diagnostic.resident_values_completed = 8;
  plan->resident_operator = op;
  return GENERATIVEQC_STATUS_SUCCESS;
}
inline generativeqc_status prepare_cuda_direct_jk_resident_values(CudaDirectJkPlan* plan,
                                                                  std::size_t allowance,
                                                                  std::string& detail,
                                                                  std::span<const double> = {}) {
  return prepare_cuda_direct_jk_range_resident_values(plan, allowance, (1U << 28) - 1,
                                                      FockOperator::FullRange, 0, detail);
}
inline generativeqc_status prepare_cuda_direct_jk_windowed_response_rows(CudaDirectJkPlan*,
                                                                         std::size_t, std::size_t,
                                                                         std::span<const double>,
                                                                         std::size_t&, std::size_t&,
                                                                         std::string&) {
  std::abort();  // The scalar queue fixture has no wide pair source.
}
inline generativeqc_status prepare_cuda_direct_jk_response_pairs(
    CudaDirectJkPlan* plan, bool exchange, std::size_t allowance, std::size_t max_products,
    std::size_t& bytes, std::size_t& products, std::string&) {
  if (!queue_test::pure || exchange) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (!queue_test::allow_pair_rows || allowance < 64 || max_products < 16)
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  bytes = 64;
  products = 16;
  plan->diagnostic.device_bytes += bytes;
  return GENERATIVEQC_STATUS_SUCCESS;
}
inline generativeqc_status retire_cuda_direct_jk_response_values(CudaDirectJkPlan*, std::string&) {
  std::abort();  // No pair-layout lease was admitted.
}
struct CudaDirectResponseRows {
  const double* coulomb{};
  const double* exchange{};
  const double* ao_transform{};
  std::size_t order{}, stride{};
};
inline CudaDirectResponseRows cuda_direct_response_rows(const CudaDirectJkPlan*, cudaStream_t) {
  return {};
}
inline std::size_t cuda_direct_jk_response_pair_order(const CudaDirectJkPlan*, bool, std::size_t,
                                                      std::size_t) {
  return 0;
}
inline cudaError_t enqueue_cuda_direct_jk_response_pairs(CudaDirectJkPlan*, const double* density,
                                                         double* coulomb, double* exchange) {
  if (!queue_test::allow_pair_rows || exchange) std::abort();
  // Match the scalar fixture's Coulomb map, using a distinct admission path.
  queue_test::pending.emplace_back(
      [=] { std::fill_n(coulomb, 4, density[0] + density[1] + density[2] + density[3]); });
  return cudaSuccess;
}
inline generativeqc_status enqueue_cuda_direct_jk_compensated_device(
    CudaDirectJkPlan* plan, FockBuildSpec spec, const double* density, std::size_t count,
    double* coulomb, double* exchange, double*, std::size_t, int*, double, std::uint64_t* census,
    std::string&, bool allow_resident, const double* beta, double* beta_exchange, bool) {
  if (spec.exchange.op == FockOperator::LongRange) {
    if (allow_resident && plan->diagnostic.resident_value_bytes &&
        plan->resident_operator == FockOperator::LongRange)
      ++queue_test::range_cached;
    else
      ++queue_test::range_replays;
  }
  queue_test::pending.emplace_back([=] {
    if (queue_test::returned) ++queue_test::late_reads;
    double alpha{}, minority{};
    for (std::size_t index = 0; index < count; ++index) {
      alpha += density[index];
      if (beta) minority += beta[index];
    }
    for (std::size_t index = 0; index < count; ++index) {
      if (coulomb) coulomb[index] = alpha + minority;
      if (exchange) exchange[index] = alpha;
      if (beta_exchange) beta_exchange[index] = minority;
    }
    census[0] = census[1] = 1;
  });
  return GENERATIVEQC_STATUS_SUCCESS;
}
}  // namespace scf
namespace dft {
enum class SemilocalFamily { Wb97mv, Pbe, R2scan, B3lyp, Lda, GqcRxn3c };
struct Family {
  SemilocalFamily family;
  unsigned domain_version;
};
inline const Family* semilocal_family_metadata_from_code(unsigned code) {
  static constexpr Family wb97mv{SemilocalFamily::Wb97mv, 1};
  static constexpr Family pbe{SemilocalFamily::Pbe, 1};
  return code == 1 ? &wb97mv : code == 2 ? &pbe : nullptr;
}
inline unsigned cuda_split_hybrid_variational_domain(unsigned) { return 0; }
inline bool cuda_hessian_canonical_semilocal(SemilocalFamily family, double fraction,
                                             double exchange, double correlation) {
  return family == SemilocalFamily::Pbe && fraction == 0 && exchange == 1 && correlation == 1;
}
template <class... Args>
bool r2scan_rvv10_model_matches(Args&&...) {
  return false;
}
template <class... Args>
bool cuda_split_hybrid_variational_model(Args&&...) {
  return false;
}
inline int semilocal_family_domain_version(SemilocalFamily) { return 1; }
inline int semilocal_family_code(SemilocalFamily) { return 1; }
namespace generated {
struct HostRangePoint {
  struct Program {
    unsigned domain_version{1};
  };
  const Program* program{};
};
inline const HostRangePoint* host_range_point(unsigned) { return nullptr; }
inline bool is_wb97x_point(const HostRangePoint*) { return false; }
template <class... Args>
bool range_point_fock_matches(Args&&...) {
  return false;
}
}  // namespace generated
struct Model {
  int version{1}, scf_domain_version{1}, functional{1};
  unsigned spins{1};
  int device{};
  double semilocal_exchange_scale{1}, semilocal_correlation_scale{1};
  std::optional<nlc::Correlation> nonlocal_correlation{nlc::Correlation{}};
  struct Grid {
    unsigned partition_iterations{3};
    int identity{1};
    Grid() = default;
    Grid(int identity) : identity(identity) {}
    bool operator==(const Grid&) const = default;
  } grid;
  std::optional<Grid> nonlocal_grid;
  nlc::Vv10DensityDomain nonlocal_density_domain{nlc::Vv10DensityDomain::MolecularV1};
  std::optional<scf::ResolvedFockBuild> range_correction;
};
struct CudaKsFinalStateToken {
  bool strict_physical_fock{true}, relaxed_stationarity{};
  struct Identity {
    Model model;
    struct Determinant {
      scf::ResolvedFockBuild model;
    } determinant;
  } identity;
};
struct CudaKsResidentOrbitalFrameBinding {
  const double* coefficients{queue_test::metadata.data() + 16};
  const double* orbital_energies{queue_test::metadata.data() + 24};
  const double* density{queue_test::metadata.data() + 32};
  const double* overlap{queue_test::metadata.data() + 40};
};
enum class CudaWb97mvGridComponent { combined, semilocal_only, vv10_only };
struct CudaWb97mvGridOptions {
  double symmetry_absolute_tolerance{1e-12}, symmetry_relative_tolerance{1e-10};
  unsigned functional_code{};
  double exchange_scale{}, correlation_scale{};
  std::optional<nlc::Correlation> revised_nonlocal;
  CudaWb97mvGridComponent component{CudaWb97mvGridComponent::combined};
  std::size_t max_pair_evaluations{};
  std::size_t max_workspace_bytes{std::numeric_limits<std::size_t>::max()};
  bool wide_cartesian_grid{};
  bool supports_wide_cartesian_grid() const { return false; }
};
struct CudaWb97mvGridWork {
  bool pair_budget_exceeded{};
  std::size_t active_nonlocal_points{}, response_actions{}, response_pairs{}, workspace_bytes{};
};
struct CudaWb97mvGridShape {
  std::size_t atoms{1}, primitives{1}, nao{2}, points{1};
  unsigned spins{queue_test::spins};
};
struct CudaWb97mvGridReference {
  const double* basis{queue_test::metadata.data() + 48};
  const double* points{queue_test::metadata.data() + 96};
  const double* weights{queue_test::metadata.data() + 104};
  const double* density{queue_test::metadata.data() + 32};
  int device_id{};
  cudaStream_t stream{queue_test::stream};
  cudaError_t (*authenticate)(void*) = [](void*) {
    return queue_test::revoked ? cudaErrorInvalidResourceHandle : cudaSuccess;
  };
  void* owner{};
};
inline cudaError_t cuda_wb97mv_grid_workspace(const CudaWb97mvGridShape&,
                                              const CudaWb97mvGridOptions&, std::size_t& bytes) {
  bytes = 64;
  return cudaSuccess;
}
struct CudaWb97mvGridResponse {
  static std::size_t wide_grid_provider_allowance() { return 0; }
  cudaError_t retain_fixed_point_linearization(std::size_t) { return cudaSuccess; }
  unsigned transition_axes() const { return 0; }
  void record_transition_projection(std::uint64_t, std::uint64_t) {}
  cudaError_t enqueue_transition_census(int*, cudaStream_t) { return cudaErrorNotSupported; }
  cudaError_t enqueue_transition_tile(const double*, std::size_t, std::size_t, std::size_t, double*,
                                      double*, double*, bool, int*, cudaStream_t) {
    return cudaErrorNotSupported;
  }
  template <class... Args>
  cudaError_t enqueue_metric_feature_tile(Args&&...) {
    std::abort();
  }
  cudaError_t prepare(const CudaWb97mvGridShape&, const CudaWb97mvGridOptions&,
                      const CudaWb97mvGridReference&, void*, std::size_t) {
    return cudaSuccess;
  }
  cudaError_t reference_potential(const double*& pointer) {
    pointer = queue_test::metadata.data() + 112;
    return cudaSuccess;
  }
  cudaError_t enqueue_private_response(const double*, double* output, cudaStream_t) {
    queue_test::pending.emplace_back([=] { std::fill(output, output + 4 * queue_test::spins, 0); });
    return cudaSuccess;
  }
  CudaWb97mvGridWork work() const { return {}; }
};
}  // namespace dft
namespace methods {
struct PreparedBatch {};
namespace detail {
inline generativeqc_status dft_cuda_resident_fock_sources(PreparedBatch&, std::size_t,
                                                          const dft::CudaKsFinalStateToken&,
                                                          dft::CudaKsResidentFockBinding& binding,
                                                          std::string&) {
  // Keep the real lifetime binding and shared model-admission contract in scope.
  binding = {0,
             &scf::primary,
             queue_test::pure ? nullptr : &scf::correction,
             queue_test::metadata.data(),
             queue_test::metadata.data() + 8,
             2,
             queue_test::spins,
             queue_test::stream,
             queue_test::valid_fock_binding ? 1U : 0U,
             1,
             1};
  return queue_test::revoked ? GENERATIVEQC_STATUS_INVALID_ARGUMENT : GENERATIVEQC_STATUS_SUCCESS;
}
inline generativeqc_status dft_cuda_resident_orbital_frame(
    PreparedBatch&, std::size_t, const dft::CudaKsFinalStateToken&,
    dft::CudaKsResidentOrbitalFrameBinding& binding, std::string&) {
  binding = {};
  return GENERATIVEQC_STATUS_SUCCESS;
}
}  // namespace detail
}  // namespace methods
namespace dft {
enum class CudaKsGridRole { separate_nonlocal };
struct CudaKsGridReference {
  CudaKsGridReference(methods::PreparedBatch&, std::size_t, CudaKsFinalStateToken) {}
  CudaKsGridReference(methods::PreparedBatch&, std::size_t, CudaKsFinalStateToken, CudaKsGridRole) {
  }
  generativeqc_status prepare(std::string&) { return GENERATIVEQC_STATUS_SUCCESS; }
  CudaWb97mvGridReference reference() const { return {}; }
  CudaWb97mvGridShape shape() const { return {}; }
};
}  // namespace dft
namespace response {
enum class CudaCpksLayout { column_major };
struct CudaCpksShape {
  std::size_t nao{};
  unsigned spins{};
  std::size_t occupied[2]{};
};
struct CudaCpksReference {
  const double* coefficients{};
  cudaStream_t stream{};
  CudaCpksLayout coefficient_layout{CudaCpksLayout::column_major};
};
}  // namespace response
namespace tensor {
constexpr int CUBLAS_STATUS_SUCCESS = 0;
struct CudaContractionContext {
  static constexpr std::size_t kProviderAllowance = 96ULL << 20;
  static constexpr std::size_t kOptionalWorkspaceBytes = 4ULL << 20;
  bool prepare(cudaStream_t, std::size_t = 0) { return false; }
  void* handle() const { return nullptr; }
};
struct CudaDenseOperations {
  int create() { return 1; }
  int bind(cudaStream_t) { return 1; }
  int close() { return CUBLAS_STATUS_SUCCESS; }
  int product(bool, bool, int, int, int, const double*, const double*, int, const double*, int,
              const double*, double*, int) const {
    return 1;
  }
  template <class... Args>
  int product_strided(Args...) const {
    std::abort();
  }
};
}  // namespace tensor
}  // namespace generativeqc

using generativeqc::tensor::CUBLAS_STATUS_SUCCESS;
using cublasStatus_t = int;
using cublasHandle_t = void*;
inline cublasStatus_t cublasCreate(cublasHandle_t*) { std::abort(); }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { std::abort(); }
inline cublasStatus_t cublasDestroy(cublasHandle_t) { std::abort(); }
namespace generativeqc::dft::transition_integer {
constexpr int digits = 8, block_width = 512;
struct Workspace {
  int *product{}, *exponent{};
  signed char *left{}, *right{}, *packed_left{}, *packed_right{};
  bool disabled{};
};
struct Provider {
  bool bind(cudaStream_t) noexcept { return false; }
  void close() noexcept {}
  explicit operator bool() const noexcept { return false; }
};
template <class... Args>
cudaError_t project(Args&&...) {
  std::abort();
}
}  // namespace generativeqc::dft::transition_integer
namespace generativeqc::runtime::cuda_trace {
struct TraceRegion {
  TraceRegion(const char*, cudaStream_t) {}
  void finish() {}
};
template <class Function>
decltype(auto) trace_call(const char*, cudaStream_t, Function&& function) {
  return function();
}
inline void trace_counter(const char*, std::uint64_t) {}
}  // namespace generativeqc::runtime::cuda_trace
namespace generativeqc_tensor {
struct ColumnGemm {
  void* handle;
  bool transpose_left, transpose_right;
  int rows, columns, reduction;
  const double *alpha, *left;
  int left_stride;
  const double* right;
  int right_stride;
  const double* beta;
  double* output;
  int output_stride;
};
inline int submit_column_gemm(ColumnGemm) { std::abort(); }
struct ColumnBatchedGemmView {
  void* handle{};
  bool transpose_left{}, transpose_right{};
  int rows{}, columns{}, reduction{};
  const double *alpha{}, *left{};
  int left_ld{};
  long long left_batch_stride{};
  const double* right{};
  int right_ld{};
  long long right_batch_stride{};
  const double* beta{};
  double* output{};
  int output_ld{};
  long long output_batch_stride{};
  int batches{};
};
inline int submit_column_batched_gemm(const ColumnBatchedGemmView&) { std::abort(); }
}  // namespace generativeqc_tensor
