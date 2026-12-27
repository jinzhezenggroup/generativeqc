#include "cc/lambda_response.hpp"

#if GENERATIVEQC_HAS_CUDA

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cc/cuda_solver_support.cuh"
#include "cc/df_lambda.hpp"
#include "generated_rccsd_cpu.hpp"
#include "response/resident_krylov.hpp"
#include "response/solve.hpp"
#include "runtime/df_progress_trace.hpp"
#include "tensor/cuda_error.hpp"
#include "tensor/cuda_krylov_vectors.cuh"

namespace generativeqc::cc {
namespace {

using generativeqc_tensor::cuda_check;

std::size_t checked_add(std::size_t a, std::size_t b) { return generated::checked_add(a, b); }

std::size_t checked_mul(std::size_t a, std::size_t b) {
  if (a && b > std::numeric_limits<std::size_t>::max() / a)
    throw std::length_error("RCCSD CUDA Lambda size overflow");
  return a * b;
}

std::size_t bytes(std::size_t count) { return checked_mul(count, sizeof(double)); }

std::size_t align256(std::size_t value) {
  const auto remainder = value % 256;
  return remainder ? checked_add(value, 256 - remainder) : value;
}

struct DeviceScope {
  int previous{-1};
  explicit DeviceScope(int device) {
    cuda_check(cudaGetDevice(&previous));
    cuda_check(cudaSetDevice(device));
  }
  ~DeviceScope() {
    if (previous >= 0) (void)cudaSetDevice(previous);
  }
};

/** Drain queued host transfers before their borrowed buffers leave scope.
 * Successful paths dismiss this after their existing fence; only unwinding
 * adds a best-effort drain. Declare after every local transfer destination.
 */
struct HostTransferFence {
  explicit HostTransferFence(cudaStream_t value) : stream(value) {}
  ~HostTransferFence() noexcept {
    if (stream) (void)cudaStreamSynchronize(stream);
  }
  HostTransferFence(const HostTransferFence&) = delete;
  HostTransferFence& operator=(const HostTransferFence&) = delete;
  void complete() noexcept { stream = nullptr; }
  cudaStream_t stream;
};

struct AmplitudeLayout {
  std::size_t o{}, v{}, n1{}, n2{};
  std::vector<std::size_t> representatives;
  std::vector<std::size_t> partners;
  std::vector<double> sqrt_weights;

  AmplitudeLayout(std::size_t occupied, std::size_t virtuals)
      : o(occupied),
        v(virtuals),
        n1(checked_mul(o, v)),
        n2(checked_mul(checked_mul(o, o), checked_mul(v, v))) {}

  std::size_t pair_count() const { return checked_add(n2, n1) / 2; }
  std::size_t dimension() const { return checked_add(n1, pair_count()); }

  void initialize() {
    sqrt_weights.assign(dimension(), 1.0);
    representatives.resize(pair_count());
    partners.resize(pair_count());
    std::size_t position = 0;
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t j = 0; j < o; ++j)
        for (std::size_t a = 0; a < v; ++a)
          for (std::size_t b = 0; b < v; ++b) {
            const auto flat = ((i * o + j) * v + a) * v + b;
            const auto mate = ((j * o + i) * v + b) * v + a;
            if (flat > mate) continue;
            representatives[position] = flat;
            partners[position] = mate;
            sqrt_weights[n1 + position] = flat == mate ? 1.0 : std::sqrt(2.0);
            ++position;
          }
  }

  void validate_dense(std::span<const double> one, std::span<const double> two) const {
    if (one.size() != n1 || two.size() != n2)
      throw std::invalid_argument("RCCSD CUDA Lambda amplitude shape mismatch");
    for (double value : one)
      if (!std::isfinite(value)) throw std::invalid_argument("nonfinite RCCSD Lambda singles");
    for (std::size_t k = 0; k < representatives.size(); ++k) {
      const double first = two[representatives[k]], second = two[partners[k]];
      if (!std::isfinite(first) || !std::isfinite(second) ||
          std::abs(first - second) > 1e-10 * (1.0 + std::max(std::abs(first), std::abs(second))))
        throw std::invalid_argument("RCCSD doubles violate simultaneous pair symmetry");
    }
  }

  void pack_weighted(std::span<const double> one, std::span<const double> two,
                     std::span<double> output) const {
    validate_dense(one, two);
    if (output.size() != dimension())
      throw std::invalid_argument("RCCSD CUDA Lambda packed output shape mismatch");
    std::copy(one.begin(), one.end(), output.begin());
    for (std::size_t k = 0; k < representatives.size(); ++k)
      output[n1 + k] = sqrt_weights[n1 + k] * two[representatives[k]];
  }

  void unpack_weighted(std::span<const double> packed, std::span<double> one,
                       std::span<double> two) const {
    if (packed.size() != dimension() || one.size() != n1 || two.size() != n2)
      throw std::invalid_argument("RCCSD CUDA Lambda unpack shape mismatch");
    std::fill(two.begin(), two.end(), 0.0);
    std::copy_n(packed.begin(), static_cast<std::ptrdiff_t>(n1), one.begin());
    for (std::size_t k = 0; k < representatives.size(); ++k) {
      const double value = packed[n1 + k] / sqrt_weights[n1 + k];
      two[representatives[k]] = value;
      two[partners[k]] = value;
    }
  }
};

struct DeviceLayout {
  std::array<std::size_t, 14> inputs{};
  std::size_t replay_arena{};
  std::size_t response_arena{};
  std::size_t energy_seed{};
  std::size_t residual_one{};
  std::size_t residual_two{};
  std::size_t error{};
  std::size_t total{};
};

std::size_t reserve(std::size_t& cursor, std::size_t amount) {
  cursor = align256(cursor);
  const auto offset = cursor;
  cursor = checked_add(cursor, amount);
  return offset;
}

int checked_device(int device) {
  if (device < 0) throw std::invalid_argument("RCCSD CUDA Lambda requires a valid device");
  return device;
}

/** The method's existing weighted pair coordinates, evaluated on its stream.
 * The representative/partner/weight tables are copied from AmplitudeLayout;
 * this binding does not introduce another Lambda equation or ordering.
 */
__global__ void unpack_lambda_coordinates(const double* packed, double* one, double* two,
                                          std::size_t singles, std::size_t dimension,
                                          const std::size_t* representatives,
                                          const std::size_t* partners, const double* weights) {
  const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= dimension) return;
  if (index < singles) {
    one[index] = packed[index];
  } else {
    const auto pair = index - singles;
    const double value = packed[index] / weights[index];
    two[representatives[pair]] = value;
    two[partners[pair]] = value;
  }
}

__global__ void pack_lambda_coordinates(const double* one, const double* two, double* packed,
                                        std::size_t singles, std::size_t dimension,
                                        const std::size_t* representatives,
                                        const std::size_t* partners, const double* weights,
                                        int* error) {
  const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= dimension) return;
  if (index < singles) {
    packed[index] = one[index];
    if (!isfinite(one[index])) atomicExch(error, -1);
  } else {
    const auto pair = index - singles;
    const double first = two[representatives[pair]], second = two[partners[pair]];
    if (!isfinite(first) || !isfinite(second) ||
        fabs(first - second) > 1e-10 * (1.0 + fmax(fabs(first), fabs(second))))
      atomicExch(error, -1);
    packed[index] = weights[index] * first;
  }
}

__global__ void precondition_lambda_coordinates(double* output, const double* input,
                                                const double* diagonal, std::size_t dimension) {
  const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < dimension) output[index] = input[index] / diagonal[index];
}

class CudaLambdaActions {
  friend class CudaLambdaResidentBackend;

 public:
  CudaLambdaActions(const Problem& p, const SolverResult& cc, const LambdaOptions& options,
                    int device, bool with_source, bool with_parameters)
      : scope_(checked_device(device)), layout_(p.nocc, p.nvir) {
    layout_.initialize();
    layout_.validate_dense(cc.t1, cc.t2);

    if (p.naux) {
      df_ = std::make_unique<detail::DFLambdaActions>(p, cc, options, device, with_source,
                                                      with_parameters);
      const auto resident = df_->resident_state();
      stream_ = static_cast<cudaStream_t>(resident.stream);
      state_.bar_singles_residual = resident.seed_one;
      state_.bar_doubles_residual = resident.seed_two;
      state_.error = resident.error;
      return;
    }

    const std::array<const std::vector<double>*, 14> host = {
        &p.foo,  &p.fov,  &p.fvv,  &p.ovov, &p.ovvo, &p.oovv, &p.ovvv,
        &p.ovoo, &p.oooo, &p.vvvv, &p.d1,   &p.d2,   &cc.t1,  &cc.t2};
    std::size_t cursor = 0;
    for (std::size_t index = 0; index < host.size(); ++index)
      device_layout_.inputs[index] = reserve(cursor, bytes(host[index]->size()));
    const auto replay_elements = generated::replay_arena_elements(p.nocc, p.nvir);
    if (!options.serial_scratch_reuse)
      device_layout_.replay_arena = reserve(cursor, bytes(replay_elements));
    auto response_elements =
        std::max({generated::lambda_rhs_arena_elements(p.nocc, p.nvir),
                  generated::lambda_transpose_arena_elements(p.nocc, p.nvir),
                  generated::lambda_independent_rhs_arena_elements(p.nocc, p.nvir),
                  generated::lambda_independent_transpose_arena_elements(p.nocc, p.nvir)});
    if (with_parameters)
      response_elements =
          std::max({response_elements, generated::parameter_foo_arena_elements(p.nocc, p.nvir),
                    generated::parameter_fov_arena_elements(p.nocc, p.nvir),
                    generated::parameter_fvv_arena_elements(p.nocc, p.nvir),
                    generated::parameter_ovov_arena_elements(p.nocc, p.nvir),
                    generated::parameter_ovvo_arena_elements(p.nocc, p.nvir),
                    generated::parameter_oovv_arena_elements(p.nocc, p.nvir),
                    generated::parameter_ovvv_arena_elements(p.nocc, p.nvir),
                    generated::parameter_ovoo_arena_elements(p.nocc, p.nvir),
                    generated::parameter_oooo_arena_elements(p.nocc, p.nvir),
                    generated::parameter_vvvv_arena_elements(p.nocc, p.nvir)});
    // Fresh replay publishes its borrowed outputs before any Lambda action;
    // all later actions and copies use this same stream without a new fence.
    device_layout_.response_arena = reserve(
        cursor, bytes(options.serial_scratch_reuse ? std::max(replay_elements, response_elements)
                                                   : response_elements));
    if (options.serial_scratch_reuse) device_layout_.replay_arena = device_layout_.response_arena;
    device_layout_.energy_seed = reserve(cursor, sizeof(double));
    device_layout_.residual_one = reserve(cursor, bytes(layout_.n1));
    device_layout_.residual_two = reserve(cursor, bytes(layout_.n2));
    device_layout_.error = reserve(cursor, sizeof(int));
    device_layout_.total = align256(cursor);

    numeric_capacity_bytes_ = lambda_cpu_numeric_capacity(p, cc, options, with_source);
    if (numeric_capacity_bytes_ > options.max_bytes || device_layout_.total > options.max_bytes)
      throw std::length_error("RCCSD CUDA Lambda exceeds host or device budget");

    try {
      cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
      cuda_check(cudaMalloc(reinterpret_cast<void**>(&base_), device_layout_.total));
      std::array<double**, 14> fields = {&state_.foo,  &state_.fov,  &state_.fvv,  &state_.ovov,
                                         &state_.ovvo, &state_.oovv, &state_.ovvv, &state_.ovoo,
                                         &state_.oooo, &state_.vvvv, &state_.d1,   &state_.d2,
                                         &state_.t1,   &state_.t2};
      for (std::size_t index = 0; index < host.size(); ++index) {
        *fields[index] = reinterpret_cast<double*>(base_ + device_layout_.inputs[index]);
        const auto amount = bytes(host[index]->size());
        if (amount)
          cuda_check(cudaMemcpyAsync(*fields[index], host[index]->data(), amount,
                                     cudaMemcpyHostToDevice, stream_));
        h2d_bytes_ = checked_add(h2d_bytes_, amount);
      }
      state_.o = p.nocc;
      state_.v = p.nvir;
      state_.stream = stream_;
      state_.replay_arena = reinterpret_cast<double*>(base_ + device_layout_.replay_arena);
      state_.response_arena = reinterpret_cast<double*>(base_ + device_layout_.response_arena);
      state_.bar_correlation_energy = reinterpret_cast<double*>(base_ + device_layout_.energy_seed);
      state_.bar_singles_residual = reinterpret_cast<double*>(base_ + device_layout_.residual_one);
      state_.bar_doubles_residual = reinterpret_cast<double*>(base_ + device_layout_.residual_two);
      state_.error = reinterpret_cast<int*>(base_ + device_layout_.error);
      cuda_check(cudaStreamSynchronize(stream_));
      ++synchronizations_;
    } catch (const generativeqc_tensor::DeviceAllocationError&) {
      cleanup();
      throw std::bad_alloc();
    } catch (...) {
      cleanup();
      throw;
    }
  }

  ~CudaLambdaActions() { cleanup(); }

  CudaLambdaActions(const CudaLambdaActions&) = delete;
  CudaLambdaActions& operator=(const CudaLambdaActions&) = delete;

  const AmplitudeLayout& layout() const { return layout_; }
  std::size_t owned_device_bytes() const {
    return df_ ? df_->diagnostic().owned_device_bytes : device_layout_.total;
  }
  std::size_t numeric_capacity_bytes() const {
    return df_ ? df_->diagnostic().numeric_capacity_bytes : numeric_capacity_bytes_;
  }
  std::size_t device_limit_bytes() const {
    return df_ ? df_->diagnostic().df_device_limit_bytes : std::numeric_limits<std::size_t>::max();
  }
  std::size_t h2d_bytes() const {
    return checked_add(h2d_bytes_, df_ ? df_->diagnostic().h2d_bytes : 0);
  }
  std::size_t d2h_bytes() const {
    return checked_add(d2h_bytes_, df_ ? df_->diagnostic().d2h_bytes : 0);
  }
  std::size_t synchronizations() const {
    return checked_add(synchronizations_, df_ ? df_->diagnostic().synchronizations : 0);
  }

  void df_diagnostic(LambdaDiagnostic& target) const {
    if (!df_) return;
    const auto& d = df_->diagnostic();
    target.df_auxiliary_slices = d.df_auxiliary_slices;
    target.df_contraction_terms = d.df_contraction_terms;
    target.df_generated_kernels = d.df_generated_kernels;
    target.df_auxiliary_reduction = d.df_auxiliary_reduction;
    target.df_preparation_calls = d.df_preparation_calls;
    target.df_reduced_actions = d.df_reduced_actions;
    target.df_matrix_gemm = d.df_matrix_gemm;
    target.df_auxiliary_batch_size = d.df_auxiliary_batch_size;
    target.df_auxiliary_batches = d.df_auxiliary_batches;
    target.df_gemm_calls = d.df_gemm_calls;
    target.df_gemm_summands = d.df_gemm_summands;
    target.df_packing_output_bytes = d.df_packing_output_bytes;
    target.df_provider_allowance_bytes = d.df_provider_allowance_bytes;
    target.df_available_device_bytes = d.df_available_device_bytes;
    target.df_device_limit_bytes = d.df_device_limit_bytes;
    target.df_core_reuse = d.df_core_reuse;
    target.df_core_reuse_bytes = d.df_core_reuse_bytes;
    target.df_core_reuse_preparations = d.df_core_reuse_preparations;
    target.df_core_reuse_actions = d.df_core_reuse_actions;
    target.core_reuse_plan_hash = d.core_reuse_plan_hash;
    target.df_audit_matrix_gemm = d.df_audit_matrix_gemm;
    target.df_audit_arena_bytes = d.df_audit_arena_bytes;
    target.df_shared_scratch_bytes = d.df_shared_scratch_bytes;
    target.df_scratch_avoided_bytes = d.df_scratch_avoided_bytes;
    target.df_primal_matrix_gemm = d.df_primal_matrix_gemm;
    target.audit_schedule_hash = d.audit_schedule_hash;
    target.df_mixed_precision = d.df_mixed_precision;
    target.df_mixed_precision_refused = d.df_mixed_precision_refused;
    target.df_mixed_storage_bytes = d.df_mixed_storage_bytes;
    target.df_mixed_input_offset_bytes = d.df_mixed_input_offset_bytes;
    target.df_mixed_actions = d.df_mixed_actions;
    target.df_strict_actions = d.df_strict_actions;
    target.df_precision_switches = d.df_precision_switches;
    target.df_fp32_gemm_calls = d.df_fp32_gemm_calls;
    target.df_fp32_gemm_summands = d.df_fp32_gemm_summands;
    target.df_precision_cast_elements = d.df_precision_cast_elements;
    target.mixed_program_hash = d.mixed_program_hash;

    target.shared_program_hash = d.shared_program_hash;
    target.independent_program_hash = d.independent_program_hash;
  }
  void df_factors(CudaFixedOrbitalResponseResult& result) {
    if (!df_) return;
    auto factors = df_->virtual_factors();
    result.df_bov = std::move(factors.first);
    result.df_bvv = std::move(factors.second);
  }

  void fresh_replay(double& energy, std::vector<double>& r1, std::vector<double>& r2) {
    if (df_) {
      df_->replay(energy, r1, r2);
      return;
    }
    const auto output = generated::run_replay_cuda(state_);
    r1.resize(layout_.n1);
    r2.resize(layout_.n2);
    int error = 0;
    HostTransferFence transfers(stream_);
    cuda_check(
        cudaMemcpyAsync(&energy, output.energy, sizeof(double), cudaMemcpyDeviceToHost, stream_));
    cuda_check(
        cudaMemcpyAsync(r1.data(), output.r1, bytes(layout_.n1), cudaMemcpyDeviceToHost, stream_));
    cuda_check(
        cudaMemcpyAsync(r2.data(), output.r2, bytes(layout_.n2), cudaMemcpyDeviceToHost, stream_));
    cuda_check(cudaMemcpyAsync(&error, state_.error, sizeof(int), cudaMemcpyDeviceToHost, stream_));
    cuda_check(cudaStreamSynchronize(stream_));
    transfers.complete();
    d2h_bytes_ = checked_add(
        d2h_bytes_, checked_add(sizeof(double) + sizeof(int), bytes(layout_.n1 + layout_.n2)));
    ++synchronizations_;
    check_error(error);
  }

  void rhs(bool independent, std::vector<double>& one, std::vector<double>& two) {
    if (df_) {
      df_->rhs(independent, one, two);
      return;
    }
    const double seed = -1.0;
    HostTransferFence transfers(stream_);
    cuda_check(cudaMemcpyAsync(state_.bar_correlation_energy, &seed, sizeof(double),
                               cudaMemcpyHostToDevice, stream_));
    h2d_bytes_ = checked_add(h2d_bytes_, sizeof(double));
    copy_output(independent ? generated::run_lambda_independent_rhs_cuda(state_)
                            : generated::run_lambda_rhs_cuda(state_),
                one, two);
    transfers.complete();
  }

  void transpose(bool independent, std::span<const double> one, std::span<const double> two,
                 std::vector<double>& out_one, std::vector<double>& out_two) {
    if (df_) {
      df_->transpose(independent, one, two, out_one, out_two);
      return;
    }
    if (one.size() != layout_.n1 || two.size() != layout_.n2)
      throw std::invalid_argument("RCCSD CUDA Lambda transpose seed shape mismatch");
    HostTransferFence transfers(stream_);
    cuda_check(cudaMemcpyAsync(state_.bar_singles_residual, one.data(), bytes(layout_.n1),
                               cudaMemcpyHostToDevice, stream_));
    cuda_check(cudaMemcpyAsync(state_.bar_doubles_residual, two.data(), bytes(layout_.n2),
                               cudaMemcpyHostToDevice, stream_));
    h2d_bytes_ = checked_add(h2d_bytes_, bytes(layout_.n1 + layout_.n2));
    copy_output(independent ? generated::run_lambda_independent_transpose_cuda(state_)
                            : generated::run_lambda_transpose_cuda(state_),
                out_one, out_two);
    transfers.complete();
  }

  bool begin_mixed_precision() { return df_ && df_->begin_mixed_precision(); }
  void finish_mixed_precision() {
    if (df_) df_->finish_mixed_precision();
  }

  void set_parameter_seeds(std::span<const double> lambda1, std::span<const double> lambda2) {
    if (df_) {
      df_->seeds(lambda1, lambda2);
      return;
    }
    if (lambda1.size() != layout_.n1 || lambda2.size() != layout_.n2)
      throw std::invalid_argument("RCCSD CUDA parameter-response seed shape mismatch");
    const double energy_seed = 1.0;
    HostTransferFence transfers(stream_);
    cuda_check(cudaMemcpyAsync(state_.bar_correlation_energy, &energy_seed, sizeof(double),
                               cudaMemcpyHostToDevice, stream_));
    cuda_check(cudaMemcpyAsync(state_.bar_singles_residual, lambda1.data(), bytes(layout_.n1),
                               cudaMemcpyHostToDevice, stream_));
    cuda_check(cudaMemcpyAsync(state_.bar_doubles_residual, lambda2.data(), bytes(layout_.n2),
                               cudaMemcpyHostToDevice, stream_));
    h2d_bytes_ =
        checked_add(h2d_bytes_, checked_add(sizeof(double), bytes(layout_.n1 + layout_.n2)));
    // End all three host borrows at this boundary, including the stack scalar.
    // This single setup fence precedes all ten parameter VJPs; their device
    // seeds remain resident and are not reuploaded for each parameter block.
    cuda_check(cudaStreamSynchronize(stream_));
    transfers.complete();
    ++synchronizations_;
  }

  using ParameterRunner = generated::DeviceParameterOutput (*)(generated::CudaState&);

  std::vector<double> parameter(std::string_view name, ParameterRunner run, std::size_t count) {
    if (df_) return df_->parameter(name, count);
    const auto output = run(state_);
    std::vector<double> values(count);
    int error = 0;
    HostTransferFence transfers(stream_);
    cuda_check(cudaMemcpyAsync(values.data(), output.values, bytes(count), cudaMemcpyDeviceToHost,
                               stream_));
    cuda_check(cudaMemcpyAsync(&error, state_.error, sizeof(int), cudaMemcpyDeviceToHost, stream_));
    cuda_check(cudaStreamSynchronize(stream_));
    transfers.complete();
    d2h_bytes_ = checked_add(d2h_bytes_, checked_add(bytes(count), sizeof(int)));
    ++synchronizations_;
    check_error(error);
    return values;
  }

 private:
  void copy_output(const generated::DeviceLambdaOutputs& output, std::vector<double>& one,
                   std::vector<double>& two) {
    one.resize(layout_.n1);
    two.resize(layout_.n2);
    int error = 0;
    HostTransferFence transfers(stream_);
    cuda_check(
        cudaMemcpyAsync(one.data(), output.t1, bytes(layout_.n1), cudaMemcpyDeviceToHost, stream_));
    cuda_check(
        cudaMemcpyAsync(two.data(), output.t2, bytes(layout_.n2), cudaMemcpyDeviceToHost, stream_));
    cuda_check(cudaMemcpyAsync(&error, state_.error, sizeof(int), cudaMemcpyDeviceToHost, stream_));
    cuda_check(cudaStreamSynchronize(stream_));
    transfers.complete();
    d2h_bytes_ = checked_add(d2h_bytes_, checked_add(bytes(layout_.n1 + layout_.n2), sizeof(int)));
    ++synchronizations_;
    check_error(error);
  }

  static void check_error(int error) {
    if (error)
      throw std::runtime_error("nonfinite RCCSD generated CUDA Lambda tensor at node " +
                               std::to_string(std::abs(error)));
  }

  void cleanup() noexcept {
    // The DF owner drains and destroys its borrowed stream and action arena.
    if (df_) return;
    if (stream_) (void)cudaStreamSynchronize(stream_);
    if (base_) (void)cudaFree(base_);
    if (stream_) (void)cudaStreamDestroy(stream_);
    base_ = nullptr;
    stream_ = nullptr;
  }

  DeviceScope scope_;
  AmplitudeLayout layout_;
  DeviceLayout device_layout_;
  cudaStream_t stream_{};
  unsigned char* base_{};
  generated::CudaState state_{};
  std::unique_ptr<detail::DFLambdaActions> df_;
  std::size_t numeric_capacity_bytes_{};
  std::size_t h2d_bytes_{};
  std::size_t d2h_bytes_{};
  std::size_t synchronizations_{};
};

/** Optional vector owner borrowing the immutable terminal action and stream.
 * All queued borrows are drained before storage/BLAS teardown, including on
 * failure. Its complete arena is admitted beside the generated action arena.
 */
class CudaLambdaResidentBackend final : public response::ResidentResponseBackend {
 public:
  static std::size_t required_bytes(const response::ResponsePlan& plan,
                                    const AmplitudeLayout& layout, bool preconditioned) {
    std::size_t cursor = 0;
    reserve(cursor, bytes(checked_mul(response::resident_gmres_workspace(plan).vector_slots,
                                      layout.dimension())));
    reserve(cursor, checked_mul(layout.pair_count(), sizeof(std::size_t)));
    reserve(cursor, checked_mul(layout.pair_count(), sizeof(std::size_t)));
    reserve(cursor, bytes(layout.dimension()));
    if (preconditioned) reserve(cursor, bytes(layout.dimension()));
    return align256(cursor);
  }

  CudaLambdaResidentBackend(CudaLambdaActions& owner, const response::ResponsePlan& plan,
                            std::span<const double> diagonal)
      : ResidentResponseBackend(plan),
        owner_(owner),
        dimension_(plan.dimension),
        slots_(response::resident_gmres_workspace(plan).vector_slots),
        allocation_bytes_(required_bytes(plan, owner.layout_, !diagonal.empty())),
        preconditioned_(!diagonal.empty()) {
    if (dimension_ != owner.layout_.dimension() ||
        dimension_ > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        (!diagonal.empty() && diagonal.size() != dimension_))
      throw std::invalid_argument("invalid resident Lambda binding");
    try {
      if (!vectors_ops_.prepare(owner_.stream_)) throw std::bad_alloc();
      cuda_check(cudaMalloc(reinterpret_cast<void**>(&allocation_), allocation_bytes_));
      std::size_t cursor = 0;
      vectors_ = reinterpret_cast<double*>(allocation_ +
                                           reserve(cursor, bytes(checked_mul(slots_, dimension_))));
      representatives_ = reinterpret_cast<std::size_t*>(
          allocation_ +
          reserve(cursor, checked_mul(owner_.layout_.pair_count(), sizeof(std::size_t))));
      partners_ = reinterpret_cast<std::size_t*>(
          allocation_ +
          reserve(cursor, checked_mul(owner_.layout_.pair_count(), sizeof(std::size_t))));
      weights_ = reinterpret_cast<double*>(allocation_ + reserve(cursor, bytes(dimension_)));
      stage(representatives_, owner_.layout_.representatives.data(),
            checked_mul(owner_.layout_.pair_count(), sizeof(std::size_t)));
      stage(partners_, owner_.layout_.partners.data(),
            checked_mul(owner_.layout_.pair_count(), sizeof(std::size_t)));
      stage(weights_, owner_.layout_.sqrt_weights.data(), bytes(dimension_));
      if (preconditioned_) {
        diagonal_ = reinterpret_cast<double*>(allocation_ + reserve(cursor, bytes(dimension_)));
        stage(diagonal_, diagonal.data(), bytes(dimension_));
      }
      fence();
    } catch (const generativeqc_tensor::DeviceAllocationError&) {
      // Clear only the recoverable allocation error before the host-vector
      // retry. A previous execution error or failed drain remains fatal.
      const auto pending = cudaGetLastError();
      const auto drained = cudaStreamSynchronize(owner_.stream_);
      ++owner_.synchronizations_;
      cleanup();
      if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation) cuda_check(pending);
      cuda_check(drained);
      throw std::bad_alloc();
    } catch (...) {
      cleanup();
      throw;
    }
  }

  ~CudaLambdaResidentBackend() override { cleanup(); }
  CudaLambdaResidentBackend(const CudaLambdaResidentBackend&) = delete;
  CudaLambdaResidentBackend& operator=(const CudaLambdaResidentBackend&) = delete;
  std::size_t dimension() const noexcept override { return dimension_; }
  std::size_t vector_slots() const noexcept override { return slots_; }
  std::size_t owned_resident_bytes() const noexcept override {
    return allocation_bytes_ + vectors_ops_.workspace_bytes();
  }
  std::size_t provider_observed_bytes() const noexcept { return vectors_ops_.retained_bytes(); }
  int provider_version() const noexcept { return vectors_ops_.provider_version(); }
  int runtime_version() const noexcept { return vectors_ops_.runtime_version(); }
  bool has_right_preconditioner() const noexcept override { return preconditioned_; }

  void upload(std::size_t slot, std::span<const double> values) override {
    if (values.size() != dimension_) throw std::invalid_argument("Lambda resident upload shape");
    HostTransferFence transfers(owner_.stream_);
    stage(vector(slot), values.data(), bytes(dimension_));
    fence();
    transfers.complete();
  }
  void download(std::size_t slot, std::span<double> values) override {
    if (values.size() != dimension_) throw std::invalid_argument("Lambda resident download shape");
    HostTransferFence transfers(owner_.stream_);
    cuda_check(cudaMemcpyAsync(values.data(), vector(slot), bytes(dimension_),
                               cudaMemcpyDeviceToHost, owner_.stream_));
    owner_.d2h_bytes_ = checked_add(owner_.d2h_bytes_, bytes(dimension_));
    fence();
    transfers.complete();
  }
  void zero(std::size_t slot) override {
    cuda_check(cudaMemsetAsync(vector(slot), 0, bytes(dimension_), owner_.stream_));
  }
  void copy(std::size_t destination, std::size_t source) override {
    cuda_check(cudaMemcpyAsync(vector(destination), vector(source), bytes(dimension_),
                               cudaMemcpyDeviceToDevice, owner_.stream_));
  }
  void scale(std::size_t slot, double alpha) override {
    vectors_ops_.scale(static_cast<int>(dimension_), alpha, vector(slot));
  }
  void axpy(std::size_t destination, double alpha, std::size_t source) override {
    vectors_ops_.axpy(static_cast<int>(dimension_), alpha, vector(source), vector(destination));
  }
  double dot(std::size_t left, std::size_t right) override {
    const double value =
        vectors_ops_.dot(static_cast<int>(dimension_), vector(left), vector(right));
    scalar_read();
    return value;
  }
  double norm(std::size_t slot) override {
    const double value = vectors_ops_.norm(static_cast<int>(dimension_), vector(slot));
    scalar_read();
    return value;
  }
  void precondition(std::size_t destination, std::size_t source) override {
    if (!preconditioned_) {
      copy(destination, source);
      return;
    }
    precondition_lambda_coordinates<<<blocks(), 256, 0, owner_.stream_>>>(
        vector(destination), vector(source), diagonal_, dimension_);
    cuda_check(cudaGetLastError());
  }
  void apply(std::size_t destination, std::size_t source) override {
    unpack_lambda_coordinates<<<blocks(), 256, 0, owner_.stream_>>>(
        vector(source), owner_.state_.bar_singles_residual, owner_.state_.bar_doubles_residual,
        owner_.layout_.n1, dimension_, representatives_, partners_, weights_);
    cuda_check(cudaGetLastError());
    const auto output = [&]() -> std::pair<const double*, const double*> {
      if (owner_.df_) return owner_.df_->transpose_device(false);
      const auto conventional = generated::run_lambda_transpose_cuda(owner_.state_);
      return {conventional.t1, conventional.t2};
    }();
    pack_lambda_coordinates<<<blocks(), 256, 0, owner_.stream_>>>(
        output.first, output.second, vector(destination), owner_.layout_.n1, dimension_,
        representatives_, partners_, weights_, owner_.state_.error);
    cuda_check(cudaGetLastError());
    int error = 0;
    HostTransferFence transfers(owner_.stream_);
    cuda_check(cudaMemcpyAsync(&error, owner_.state_.error, sizeof(int), cudaMemcpyDeviceToHost,
                               owner_.stream_));
    owner_.d2h_bytes_ = checked_add(owner_.d2h_bytes_, sizeof(int));
    fence();
    transfers.complete();
    CudaLambdaActions::check_error(error);
  }

 private:
  double* vector(std::size_t slot) {
    if (slot >= slots_) throw std::out_of_range("Lambda resident vector slot");
    return vectors_ + slot * dimension_;
  }
  unsigned blocks() const { return static_cast<unsigned>((dimension_ + 255) / 256); }
  void stage(void* destination, const void* source, std::size_t amount) {
    cuda_check(
        cudaMemcpyAsync(destination, source, amount, cudaMemcpyHostToDevice, owner_.stream_));
    owner_.h2d_bytes_ = checked_add(owner_.h2d_bytes_, amount);
  }
  void fence() {
    cuda_check(cudaStreamSynchronize(owner_.stream_));
    ++owner_.synchronizations_;
  }
  void scalar_read() {
    owner_.d2h_bytes_ = checked_add(owner_.d2h_bytes_, sizeof(double));
    fence();
  }
  void cleanup() noexcept {
    if (vectors_ops_.prepared()) {
      vectors_ops_.reset();
      ++owner_.synchronizations_;
    } else if (allocation_) {
      (void)cudaStreamSynchronize(owner_.stream_);
      ++owner_.synchronizations_;
    }
    if (allocation_) (void)cudaFree(allocation_);
    allocation_ = nullptr;
  }

  CudaLambdaActions& owner_;
  std::size_t dimension_{}, slots_{}, allocation_bytes_{};
  bool preconditioned_{};
  unsigned char* allocation_{};
  double *vectors_{}, *weights_{}, *diagonal_{};
  std::size_t *representatives_{}, *partners_{};
  tensor::CudaKrylovVectors vectors_ops_;
};

double max_abs(std::span<const double> values) {
  double result = 0.0;
  for (double value : values) {
    if (!std::isfinite(value)) throw std::runtime_error("nonfinite RCCSD CUDA Lambda residual");
    result = std::max(result, std::abs(value));
  }
  return result;
}

LambdaResult solve_impl(const Problem& p, const SolverResult& cc, std::span<const double> t1_source,
                        std::span<const double> t2_source, int device, const LambdaOptions& options,
                        CudaFixedOrbitalResponseResult* fixed_orbital) {
  using Trace = runtime::df_progress::Scope;
  Trace complete("cc_lambda_complete");
  Trace initialization("cc_lambda_initialization");
  validate_problem(p, true);
  validate_lambda_options(options);
  if (!cc.converged())
    throw std::invalid_argument("RCCSD CUDA Lambda requires a converged CC result");
  if (!std::isfinite(cc.correlation_energy))
    throw std::invalid_argument("nonfinite RCCSD CUDA Lambda primal energy");

  const bool with_source = !t1_source.empty() || !t2_source.empty();
  AmplitudeLayout validation_layout(p.nocc, p.nvir);
  validation_layout.initialize();
  if (with_source &&
      (t1_source.size() != validation_layout.n1 || t2_source.size() != validation_layout.n2))
    throw std::invalid_argument("RCCSD CUDA Lambda energy-source shape mismatch");
  for (const auto source : {t1_source, t2_source})
    for (double value : source)
      if (!std::isfinite(value))
        throw std::invalid_argument("nonfinite RCCSD CUDA Lambda energy source");

  CudaLambdaActions owner(p, cc, options, device, with_source, fixed_orbital != nullptr);
  const auto work_snapshot = [&] {
    LambdaDiagnostic snapshot;
    if (complete.enabled()) {
      owner.df_diagnostic(snapshot);
      snapshot.h2d_bytes = owner.h2d_bytes();
      snapshot.d2h_bytes = owner.d2h_bytes();
      snapshot.synchronizations = owner.synchronizations();
    }
    return snapshot;
  };
  const auto trace_work = [&](const LambdaDiagnostic& before) {
    if (!complete.enabled()) return;
    const auto after = work_snapshot();
    Trace::number("lambda_gemm_calls", after.df_gemm_calls - before.df_gemm_calls);
    Trace::number("lambda_generated_kernels",
                  after.df_generated_kernels - before.df_generated_kernels);
    Trace::number("lambda_q_batches", after.df_auxiliary_batches - before.df_auxiliary_batches);
    Trace::number("lambda_packing_output_bytes",
                  after.df_packing_output_bytes - before.df_packing_output_bytes);
    Trace::number("lambda_contraction_summands",
                  after.df_contraction_terms - before.df_contraction_terms);
    Trace::number("lambda_h2d_bytes", after.h2d_bytes - before.h2d_bytes);
    Trace::number("lambda_d2h_bytes", after.d2h_bytes - before.d2h_bytes);
    Trace::number("lambda_synchronizations", after.synchronizations - before.synchronizations);
  };
  trace_work(LambdaDiagnostic{});
  initialization.finish();
  Trace primal_replay("cc_lambda_primal_replay");
  auto phase_work = work_snapshot();
  const auto& layout = owner.layout();
  double replay_energy = 0.0;
  std::vector<double> dense_one, dense_two;
  owner.fresh_replay(replay_energy, dense_one, dense_two);
  const double replay_r1 = max_abs(dense_one);
  const double replay_r2 = max_abs(dense_two);
  if (!std::isfinite(replay_energy) || std::max(replay_r1, replay_r2) > options.cc_tolerance ||
      std::abs(replay_energy - cc.correlation_energy) > 1e-10)
    throw std::runtime_error("RCCSD CUDA Lambda fresh primal replay gate failed");

  trace_work(phase_work);
  primal_replay.finish();
  Trace rhs_trace("cc_lambda_rhs");
  phase_work = work_snapshot();
  owner.rhs(false, dense_one, dense_two);
  std::vector<double> rhs(layout.dimension());
  layout.pack_weighted(dense_one, dense_two, rhs);

  std::vector<double> packed_source;
  if (with_source) {
    packed_source.resize(layout.dimension());
    std::copy(t1_source.begin(), t1_source.end(), packed_source.begin());
    for (std::size_t k = 0; k < layout.representatives.size(); ++k) {
      const auto first = layout.representatives[k];
      const auto second = layout.partners[k];
      const double projected =
          first == second ? t2_source[first] : 0.5 * (t2_source[first] + t2_source[second]);
      packed_source[layout.n1 + k] = layout.sqrt_weights[layout.n1 + k] * projected;
    }
    for (std::size_t index = 0; index < rhs.size(); ++index) rhs[index] -= packed_source[index];
  }

  std::vector<double> seed_one(layout.n1), seed_two(layout.n2), action_one, action_two;
  auto apply = [&](std::span<const double> input, std::span<double> output) {
    const auto before = work_snapshot();
    layout.unpack_weighted(input, seed_one, seed_two);
    owner.transpose(false, seed_one, seed_two, action_one, action_two);
    layout.pack_weighted(action_one, action_two, output);
    trace_work(before);
  };

  const auto response_problem =
      detail::make_lambda_response_problem(layout.dimension(), std::move(apply));
  const auto response_plan = response::prepare_response(response_problem, options.gmres);
  // This vector is already charged for the later independent physical audit.
  // During GMRES it instead borrows the diagonal-preconditioner role, avoiding
  // an additional live allocation and preserving the complete phase budget.
  std::vector<double> independent(layout.dimension());
  const bool preconditioned =
      options.diagonal_preconditioning &&
      detail::fill_lambda_diagonal_preconditioner(p, layout.representatives, layout.partners,
                                                  options.gmres.breakdown_tolerance, independent);
  trace_work(phase_work);
  rhs_trace.finish();
  Trace gmres_trace("cc_lambda_gmres");
  const auto diagonal =
      preconditioned ? std::span<const double>(independent) : std::span<const double>{};
  std::size_t warmup_iterations = 0, warmup_actions = 0, warmup_preconditioner_actions = 0;
  runtime::TrackedVector<double> warmup_solution;
  if (owner.begin_mixed_precision()) {
    auto warmup_options = options.gmres;
    warmup_options.absolute_tolerance = options.df_mixed_precision_warmup_tolerance;
    warmup_options.relative_tolerance = 0.0;
    warmup_options.max_iterations =
        std::min(options.gmres.max_iterations, options.df_mixed_precision_max_iterations);
    warmup_options.restart = std::min(warmup_options.restart, warmup_options.max_iterations);
    const auto warmup_plan = response::prepare_response(response_problem, warmup_options);
    auto warmup = response::solve_response(warmup_plan, response_problem, rhs, {}, diagonal);
    owner.finish_mixed_precision();
    if (warmup.status == response::GmresStatus::nonfinite_input ||
        warmup.status == response::GmresStatus::nonfinite_operator ||
        warmup.status == response::GmresStatus::nonfinite_preconditioner)
      throw std::runtime_error("nonfinite RCCSD CUDA Lambda mixed warmup");
    warmup_iterations = warmup.iterations;
    warmup_actions = warmup.operator_actions;
    warmup_preconditioner_actions = warmup.preconditioner_actions;
    // No approximate Krylov basis or residual crosses this boundary. The
    // original controller recomputes J^T x in FP64 from this finite proposal,
    // including after finite warmup exhaustion or optional workspace refusal.
    warmup_solution = std::move(warmup.solution);
  }
  const auto krylov_h2d_before = owner.h2d_bytes();
  const auto krylov_d2h_before = owner.d2h_bytes();
  const auto krylov_fences_before = owner.synchronizations();
  phase_work = work_snapshot();
  std::unique_ptr<CudaLambdaResidentBackend> resident;
  std::size_t resident_bytes = 0;
  std::size_t resident_provider_bytes = 0;
  std::size_t resident_device_admission = 0;
  std::size_t resident_extra_admission = 0;
  int resident_provider_version = 0, resident_runtime_version = 0;
  if (options.cuda_resident_krylov &&
      layout.dimension() <= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    const auto required =
        CudaLambdaResidentBackend::required_bytes(response_plan, layout, preconditioned);
    const auto complete_device_admission =
        checked_add(checked_add(owner.owned_device_bytes(), p.reference_retained_bytes),
                    checked_add(required, tensor::CudaKrylovVectors::kProviderAllowance));
    const auto extra_admission =
        checked_add(required, tensor::CudaKrylovVectors::kProviderAllowance);
    // DF's max_bytes bounds simultaneous host plus device storage; its
    // independent device ceiling must also include both provider owners.
    const bool df_admitted = !p.naux || (checked_add(owner.numeric_capacity_bytes(),
                                                     extra_admission) <= options.max_bytes &&
                                         complete_device_admission <= owner.device_limit_bytes());
    if (complete_device_admission <= options.max_bytes && df_admitted) {
      try {
        resident = std::make_unique<CudaLambdaResidentBackend>(owner, response_plan, diagonal);
        resident_bytes = resident->owned_resident_bytes();
        resident_device_admission = complete_device_admission;
        resident_extra_admission = extra_admission;
        resident_provider_bytes = resident->provider_observed_bytes();
        resident_provider_version = resident->provider_version();
        resident_runtime_version = resident->runtime_version();
      } catch (const std::bad_alloc&) {
        // Only optional storage/provider allocation refusal is recoverable;
        // kernel, numerical and stream errors must not be hidden by fallback.
      }
    }
  }
  const bool resident_selected = resident != nullptr;
  auto solved = resident ? response::solve_response_resident(response_plan, response_problem,
                                                             *resident, rhs, warmup_solution)
                               .result
                         : response::solve_response(response_plan, response_problem, rhs,
                                                    warmup_solution, diagonal);
  resident.reset();
  const auto krylov_h2d = owner.h2d_bytes() - krylov_h2d_before;
  const auto krylov_d2h = owner.d2h_bytes() - krylov_d2h_before;
  const auto krylov_fences = owner.synchronizations() - krylov_fences_before;
  if (resident_selected) trace_work(phase_work);
  if (!solved.converged()) throw std::runtime_error("RCCSD CUDA Lambda GMRES did not converge");

  gmres_trace.finish();
  Trace audit_trace("cc_lambda_independent_audit");
  phase_work = work_snapshot();
  layout.unpack_weighted(solved.solution, seed_one, seed_two);
  owner.transpose(true, seed_one, seed_two, action_one, action_two);
  layout.pack_weighted(action_one, action_two, independent);

  owner.rhs(true, dense_one, dense_two);
  std::vector<double> independent_rhs(layout.dimension());
  layout.pack_weighted(dense_one, dense_two, independent_rhs);
  if (!packed_source.empty())
    for (std::size_t index = 0; index < independent_rhs.size(); ++index)
      independent_rhs[index] -= packed_source[index];
  for (std::size_t index = 0; index < independent.size(); ++index)
    independent[index] -= independent_rhs[index];

  const double independent_norm = response::stable_norm(independent);
  double independent_max = 0.0;
  for (std::size_t index = 0; index < independent.size(); ++index)
    independent_max =
        std::max(independent_max, std::abs(independent[index] / layout.sqrt_weights[index]));
  if (std::max({solved.residual_norm, independent_norm, independent_max}) >
      options.lambda_tolerance)
    throw std::runtime_error("RCCSD CUDA Lambda independent physical residual gate failed");

  trace_work(phase_work);
  audit_trace.finish();
  Trace publication_trace("cc_lambda_parameter_factor_vjp");
  phase_work = work_snapshot();
  LambdaResult result;
  result.lambda1.resize(layout.n1);
  result.lambda2.resize(layout.n2);
  layout.unpack_weighted(solved.solution, result.lambda1, result.lambda2);
  result.reason =
      resident_selected
          ? "resident GMRES with generated CUDA Lambda actions and physical residual passed"
          : "host GMRES with generated CUDA Lambda actions and physical residual passed";
  result.diagnostic.cc_r1_max = replay_r1;
  result.diagnostic.cc_r2_max = replay_r2;
  result.diagnostic.lambda_residual_norm = solved.residual_norm;
  result.diagnostic.independent_residual_norm = independent_norm;
  result.diagnostic.independent_residual_max = independent_max;
  result.diagnostic.iterations = checked_add(solved.iterations, warmup_iterations);
  result.diagnostic.operator_actions = checked_add(solved.operator_actions, warmup_actions);
  result.diagnostic.df_mixed_iterations = warmup_iterations;
  result.diagnostic.df_strict_iterations = solved.iterations;
  result.diagnostic.diagonal_preconditioned = preconditioned;
  result.diagnostic.preconditioner_actions =
      checked_add(solved.preconditioner_actions, warmup_preconditioner_actions);
  result.diagnostic.resident_krylov = resident_selected;
  result.diagnostic.resident_krylov_refused = options.cuda_resident_krylov && !resident_selected;
  result.diagnostic.resident_krylov_bytes = resident_bytes;
  result.diagnostic.resident_provider_allowance_bytes =
      resident_selected ? tensor::CudaKrylovVectors::kProviderAllowance : 0;
  result.diagnostic.resident_provider_observed_bytes = resident_provider_bytes;
  result.diagnostic.resident_device_admission_bytes = resident_device_admission;
  result.diagnostic.resident_provider_version = resident_provider_version;
  result.diagnostic.resident_runtime_version = resident_runtime_version;
  result.diagnostic.krylov_h2d_bytes = krylov_h2d;
  result.diagnostic.krylov_d2h_bytes = krylov_d2h;
  result.diagnostic.krylov_synchronizations = krylov_fences;
  if (fixed_orbital) {
    owner.set_parameter_seeds(result.lambda1, result.lambda2);
    fixed_orbital->foo =
        owner.parameter("foo", generated::run_parameter_foo_cuda, checked_mul(p.nocc, p.nocc));
    fixed_orbital->fov =
        owner.parameter("fov", generated::run_parameter_fov_cuda, checked_mul(p.nocc, p.nvir));
    fixed_orbital->fvv =
        owner.parameter("fvv", generated::run_parameter_fvv_cuda, checked_mul(p.nvir, p.nvir));
    const auto oovv = checked_mul(checked_mul(p.nocc, p.nocc), checked_mul(p.nvir, p.nvir));
    fixed_orbital->ovov = owner.parameter("ovov", generated::run_parameter_ovov_cuda, oovv);
    fixed_orbital->ovvo = owner.parameter("ovvo", generated::run_parameter_ovvo_cuda, oovv);
    fixed_orbital->oovv = owner.parameter("oovv", generated::run_parameter_oovv_cuda, oovv);
    if (!p.naux)
      fixed_orbital->ovvv =
          owner.parameter("ovvv", generated::run_parameter_ovvv_cuda,
                          checked_mul(p.nocc, checked_mul(p.nvir, checked_mul(p.nvir, p.nvir))));
    fixed_orbital->ovoo =
        owner.parameter("ovoo", generated::run_parameter_ovoo_cuda,
                        checked_mul(checked_mul(p.nocc, p.nvir), checked_mul(p.nocc, p.nocc)));
    fixed_orbital->oooo =
        owner.parameter("oooo", generated::run_parameter_oooo_cuda,
                        checked_mul(checked_mul(p.nocc, p.nocc), checked_mul(p.nocc, p.nocc)));
    if (!p.naux)
      fixed_orbital->vvvv =
          owner.parameter("vvvv", generated::run_parameter_vvvv_cuda,
                          checked_mul(checked_mul(p.nvir, p.nvir), checked_mul(p.nvir, p.nvir)));
    owner.df_factors(*fixed_orbital);
  }
  result.diagnostic.numeric_capacity_bytes =
      checked_add(owner.numeric_capacity_bytes(), p.naux ? resident_extra_admission : 0);
  result.diagnostic.owned_device_bytes = checked_add(owner.owned_device_bytes(), resident_bytes);
  result.diagnostic.h2d_bytes = owner.h2d_bytes();
  result.diagnostic.d2h_bytes = owner.d2h_bytes();
  result.diagnostic.synchronizations = owner.synchronizations();
  result.diagnostic.cuda_actions = true;
  trace_work(phase_work);
  result.diagnostic.shared_program_hash = generated::lambda_transpose_program_hash;
  result.diagnostic.independent_program_hash =
      generated::lambda_independent_transpose_selected_program_hash(p.nocc, p.nvir);
  owner.df_diagnostic(result.diagnostic);
  return result;
}

}  // namespace

LambdaResult solve_lambda_cuda(const Problem& problem, const SolverResult& cc_result, int device,
                               const LambdaOptions& options) {
  return solve_impl(problem, cc_result, {}, {}, device, options, nullptr);
}

LambdaResult solve_lambda_cuda_with_energy_source(const Problem& problem,
                                                  const SolverResult& cc_result,
                                                  std::span<const double> t1_source,
                                                  std::span<const double> t2_source, int device,
                                                  const LambdaOptions& options) {
  return solve_impl(problem, cc_result, t1_source, t2_source, device, options, nullptr);
}

CudaFixedOrbitalResponseResult solve_lambda_parameter_response_cuda(const Problem& problem,
                                                                    const SolverResult& cc_result,
                                                                    int device,
                                                                    const LambdaOptions& options) {
  CudaFixedOrbitalResponseResult result;
  result.lambda = solve_impl(problem, cc_result, {}, {}, device, options, &result);
  return result;
}

CudaFixedOrbitalResponseResult solve_lambda_parameter_response_cuda_with_energy_source(
    const Problem& problem, const SolverResult& cc_result, std::span<const double> t1_source,
    std::span<const double> t2_source, int device, const LambdaOptions& options) {
  CudaFixedOrbitalResponseResult result;
  result.lambda = solve_impl(problem, cc_result, t1_source, t2_source, device, options, &result);
  return result;
}

struct CudaHamiltonianResponseOwner::Impl {
  struct Layout {
    std::array<std::size_t, 4> raw{};
    std::array<std::size_t, 10> parameters{};
    std::size_t reference_seed{};
    std::size_t fock_seed{};
    std::size_t rotation_seed{};
    std::size_t response_arena{};
    std::size_t error{};
    std::size_t total{};
  };

  Impl(std::size_t occupied, std::size_t virtuals, CudaRawHamiltonianView raw, int device,
       std::size_t max_device_bytes)
      : device_id(checked_device(device)), o(occupied), v(virtuals), n(checked_add(o, v)) {
    if (!o || !v || !max_device_bytes)
      throw std::invalid_argument(
          "RCCSD CUDA Hamiltonian response requires nonzero dimensions and budget");
    n2 = checked_mul(n, n);
    n4 = checked_mul(n2, n2);
    ov = checked_mul(o, v);
    const std::array<std::span<const double>, 4> raw_values = {raw.density, raw.g, raw.h,
                                                               raw.rotation};
    const std::array<std::size_t, 4> raw_sizes = {n2, n4, n2, n2};
    for (std::size_t index = 0; index < raw_values.size(); ++index)
      validate_values(raw_values[index], raw_sizes[index], "raw Hamiltonian");

    const std::array<std::size_t, 10> parameter_sizes = {
        checked_mul(o, o),
        ov,
        checked_mul(v, v),
        checked_mul(checked_mul(o, o), checked_mul(v, v)),
        checked_mul(checked_mul(o, o), checked_mul(v, v)),
        checked_mul(checked_mul(o, o), checked_mul(v, v)),
        checked_mul(o, checked_mul(v, checked_mul(v, v))),
        checked_mul(ov, checked_mul(o, o)),
        checked_mul(checked_mul(o, o), checked_mul(o, o)),
        checked_mul(checked_mul(v, v), checked_mul(v, v))};

    std::size_t cursor = 0;
    for (std::size_t index = 0; index < raw_sizes.size(); ++index)
      layout.raw[index] = reserve(cursor, bytes(raw_sizes[index]));
    for (std::size_t index = 0; index < parameter_sizes.size(); ++index)
      layout.parameters[index] = reserve(cursor, bytes(parameter_sizes[index]));
    layout.reference_seed = reserve(cursor, sizeof(double));
    layout.fock_seed = reserve(cursor, bytes(n2));
    layout.rotation_seed = reserve(cursor, bytes(n2));
    const auto response_elements =
        std::max({generated::hamiltonian_small_weights_arena_elements(o, v),
                  generated::hamiltonian_eri_weights_arena_elements(o, v),
                  generated::fock_small_weights_arena_elements(o, v),
                  generated::orbital_jvp_arena_elements(o, v)});
    layout.response_arena = reserve(cursor, bytes(response_elements));
    layout.error = reserve(cursor, sizeof(int));
    layout.total = align256(cursor);
    if (layout.total > max_device_bytes)
      throw std::length_error("RCCSD CUDA Hamiltonian response exceeds device budget");

    DeviceScope active_device(device_id);
    try {
      cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      cuda_check(cudaMalloc(reinterpret_cast<void**>(&base), layout.total));
      std::array<double**, 4> raw_fields = {&state.density, &state.g, &state.h, &state.rotation};
      for (std::size_t index = 0; index < raw_values.size(); ++index) {
        *raw_fields[index] = pointer(layout.raw[index]);
        upload(raw_values[index], *raw_fields[index]);
      }
      std::array<double**, 10> parameter_fields = {
          &state.bar_foo,  &state.bar_fov,  &state.bar_fvv,  &state.bar_ovov, &state.bar_ovvo,
          &state.bar_oovv, &state.bar_ovvv, &state.bar_ovoo, &state.bar_oooo, &state.bar_vvvv};
      for (std::size_t index = 0; index < parameter_fields.size(); ++index)
        *parameter_fields[index] = pointer(layout.parameters[index]);
      state.bar_reference_electronic_energy = pointer(layout.reference_seed);
      state.bar_fock = pointer(layout.fock_seed);
      state.d_rotation = pointer(layout.rotation_seed);
      state.response_arena = pointer(layout.response_arena);
      state.error = reinterpret_cast<int*>(base + layout.error);
      state.o = o;
      state.v = v;
      state.stream = stream;
      cuda_check(cudaStreamSynchronize(stream));
      ++syncs;
    } catch (const generativeqc_tensor::DeviceAllocationError&) {
      cleanup();
      throw std::bad_alloc();
    } catch (...) {
      cleanup();
      throw;
    }
  }

  ~Impl() { cleanup(); }

  void stage_parameters(CudaParameterResponseView parameters) {
    const std::array<std::span<const double>, 10> values = {
        parameters.foo,  parameters.fov,  parameters.fvv,  parameters.ovov, parameters.ovvo,
        parameters.oovv, parameters.ovvv, parameters.ovoo, parameters.oooo, parameters.vvvv};
    const std::array<std::size_t, 10> sizes = {checked_mul(o, o),
                                               ov,
                                               checked_mul(v, v),
                                               checked_mul(checked_mul(o, o), checked_mul(v, v)),
                                               checked_mul(checked_mul(o, o), checked_mul(v, v)),
                                               checked_mul(checked_mul(o, o), checked_mul(v, v)),
                                               checked_mul(o, checked_mul(v, checked_mul(v, v))),
                                               checked_mul(ov, checked_mul(o, o)),
                                               checked_mul(checked_mul(o, o), checked_mul(o, o)),
                                               checked_mul(checked_mul(v, v), checked_mul(v, v))};
    std::array<double*, 10> fields = {
        state.bar_foo,  state.bar_fov,  state.bar_fvv,  state.bar_ovov, state.bar_ovvo,
        state.bar_oovv, state.bar_ovvv, state.bar_ovoo, state.bar_oooo, state.bar_vvvv};
    for (std::size_t index = 0; index < values.size(); ++index)
      validate_values(values[index], sizes[index], "parameter response");
    for (std::size_t index = 0; index < values.size(); ++index)
      upload(values[index], fields[index]);
  }

  // Borrow the enclosing Hamiltonian call's scalar, whose transfer fence drains
  // before it leaves scope. A by-value helper argument would expire too early.
  void stage_reference_seed(const double& reference_seed) {
    if (!std::isfinite(reference_seed))
      throw std::invalid_argument("nonfinite RCCSD CUDA Hamiltonian reference seed");
    cuda_check(cudaMemcpyAsync(state.bar_reference_electronic_energy, &reference_seed,
                               sizeof(double), cudaMemcpyHostToDevice, stream));
    h2d = checked_add(h2d, sizeof(double));
  }

  CudaHamiltonianSmallResponseResult hamiltonian_small(CudaParameterResponseView parameters,
                                                       double reference_seed) {
    DeviceScope active_device(device_id);
    HostTransferFence transfers(stream);
    stage_parameters(parameters);
    stage_reference_seed(reference_seed);
    clear_error();
    auto result = detach_small(generated::run_hamiltonian_small_weights_cuda(state));
    transfers.complete();
    return result;
  }

  std::vector<double> hamiltonian_eri(CudaParameterResponseView parameters, double reference_seed) {
    DeviceScope active_device(device_id);
    HostTransferFence transfers(stream);
    stage_parameters(parameters);
    stage_reference_seed(reference_seed);
    clear_error();
    auto result = detach_eri(generated::run_hamiltonian_eri_weights_cuda(state));
    transfers.complete();
    return result;
  }

  CudaHamiltonianSmallResponseResult fock_small(std::span<const double> bar_fock) {
    DeviceScope active_device(device_id);
    validate_values(bar_fock, n2, "Fock response");
    HostTransferFence transfers(stream);
    upload(bar_fock, state.bar_fock);
    clear_error();
    auto result = detach_small(generated::run_fock_small_weights_cuda(state));
    transfers.complete();
    return result;
  }

  std::vector<double> orbital_jvp(std::span<const double> d_rotation) {
    DeviceScope active_device(device_id);
    validate_values(d_rotation, n2, "orbital JVP");
    std::vector<double> result(ov);
    int error = 0;
    HostTransferFence transfers(stream);
    upload(d_rotation, state.d_rotation);
    clear_error();
    const auto output = generated::run_orbital_jvp_cuda(state);
    cuda_check(
        cudaMemcpyAsync(result.data(), output.d_fov, bytes(ov), cudaMemcpyDeviceToHost, stream));
    cuda_check(cudaMemcpyAsync(&error, state.error, sizeof(int), cudaMemcpyDeviceToHost, stream));
    cuda_check(cudaStreamSynchronize(stream));
    transfers.complete();
    d2h = checked_add(d2h, checked_add(bytes(ov), sizeof(int)));
    ++syncs;
    check_error(error);
    return result;
  }

  std::size_t owned_device_bytes() const noexcept { return layout.total; }

  static void validate_values(std::span<const double> values, std::size_t expected,
                              const char* label) {
    if (values.size() != expected)
      throw std::invalid_argument(std::string("RCCSD CUDA ") + label + " shape mismatch");
    for (double value : values)
      if (!std::isfinite(value))
        throw std::invalid_argument(std::string("nonfinite RCCSD CUDA ") + label + " input");
  }

  double* pointer(std::size_t offset) { return reinterpret_cast<double*>(base + offset); }

  void upload(std::span<const double> values, double* target) {
    const auto amount = bytes(values.size());
    if (amount)
      cuda_check(cudaMemcpyAsync(target, values.data(), amount, cudaMemcpyHostToDevice, stream));
    h2d = checked_add(h2d, amount);
  }

  void clear_error() { cuda_check(cudaMemsetAsync(state.error, 0, sizeof(int), stream)); }

  CudaHamiltonianSmallResponseResult detach_small(
      const generated::DeviceHamiltonianSmallOutputs& output) {
    CudaHamiltonianSmallResponseResult result;
    result.hcore.resize(n2);
    result.overlap.resize(n2);
    result.rotation_gradient.resize(n2);
    result.stationarity.resize(n2);
    result.orbital_rhs.resize(ov);
    int error = 0;
    HostTransferFence transfers(stream);
    cuda_check(cudaMemcpyAsync(result.hcore.data(), output.hcore, bytes(n2), cudaMemcpyDeviceToHost,
                               stream));
    cuda_check(cudaMemcpyAsync(result.overlap.data(), output.overlap, bytes(n2),
                               cudaMemcpyDeviceToHost, stream));
    cuda_check(cudaMemcpyAsync(result.rotation_gradient.data(), output.rotation_gradient, bytes(n2),
                               cudaMemcpyDeviceToHost, stream));
    cuda_check(cudaMemcpyAsync(result.stationarity.data(), output.stationarity, bytes(n2),
                               cudaMemcpyDeviceToHost, stream));
    cuda_check(cudaMemcpyAsync(result.orbital_rhs.data(), output.orbital_rhs, bytes(ov),
                               cudaMemcpyDeviceToHost, stream));
    cuda_check(cudaMemcpyAsync(&error, state.error, sizeof(int), cudaMemcpyDeviceToHost, stream));
    cuda_check(cudaStreamSynchronize(stream));
    transfers.complete();
    const auto output_bytes = bytes(checked_add(checked_mul(4, n2), ov));
    d2h = checked_add(d2h, checked_add(output_bytes, sizeof(int)));
    ++syncs;
    check_error(error);
    return result;
  }

  std::vector<double> detach_eri(const generated::DeviceEriWeightOutput& output) {
    std::vector<double> result(n4);
    int error = 0;
    HostTransferFence transfers(stream);
    cuda_check(
        cudaMemcpyAsync(result.data(), output.eri, bytes(n4), cudaMemcpyDeviceToHost, stream));
    cuda_check(cudaMemcpyAsync(&error, state.error, sizeof(int), cudaMemcpyDeviceToHost, stream));
    cuda_check(cudaStreamSynchronize(stream));
    transfers.complete();
    d2h = checked_add(d2h, checked_add(bytes(n4), sizeof(int)));
    ++syncs;
    check_error(error);
    return result;
  }

  static void check_error(int error) {
    if (error)
      throw std::runtime_error("nonfinite RCCSD generated CUDA Hamiltonian tensor at node " +
                               std::to_string(std::abs(error)));
  }

  void cleanup() noexcept {
    if (!stream && !base) return;
    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device_id) != cudaSuccess) return;
    if (stream) (void)cudaStreamSynchronize(stream);
    if (base) (void)cudaFree(base);
    if (stream) (void)cudaStreamDestroy(stream);
    base = nullptr;
    stream = nullptr;
    if (previous >= 0) (void)cudaSetDevice(previous);
  }

  int device_id;
  std::size_t o{}, v{}, n{}, n2{}, n4{}, ov{};
  Layout layout;
  cudaStream_t stream{};
  unsigned char* base{};
  generated::CudaState state{};
  std::size_t h2d{};
  std::size_t d2h{};
  std::size_t syncs{};
};

CudaHamiltonianResponseOwner::CudaHamiltonianResponseOwner(std::size_t nocc, std::size_t nvir,
                                                           CudaRawHamiltonianView raw, int device,
                                                           std::size_t max_device_bytes)
    : impl_(std::make_unique<Impl>(nocc, nvir, raw, device, max_device_bytes)) {}

CudaHamiltonianResponseOwner::~CudaHamiltonianResponseOwner() = default;

CudaHamiltonianSmallResponseResult CudaHamiltonianResponseOwner::hamiltonian_small(
    CudaParameterResponseView parameters, double reference_seed) {
  return impl_->hamiltonian_small(parameters, reference_seed);
}

std::vector<double> CudaHamiltonianResponseOwner::hamiltonian_eri(
    CudaParameterResponseView parameters, double reference_seed) {
  return impl_->hamiltonian_eri(parameters, reference_seed);
}

CudaHamiltonianSmallResponseResult CudaHamiltonianResponseOwner::fock_small(
    std::span<const double> bar_fock) {
  return impl_->fock_small(bar_fock);
}

std::vector<double> CudaHamiltonianResponseOwner::orbital_jvp(std::span<const double> d_rotation) {
  return impl_->orbital_jvp(d_rotation);
}

std::size_t CudaHamiltonianResponseOwner::owned_device_bytes() const noexcept {
  return impl_->owned_device_bytes();
}

std::size_t CudaHamiltonianResponseOwner::h2d_bytes() const noexcept { return impl_->h2d; }

std::size_t CudaHamiltonianResponseOwner::d2h_bytes() const noexcept { return impl_->d2h; }

std::size_t CudaHamiltonianResponseOwner::synchronizations() const noexcept { return impl_->syncs; }

}  // namespace generativeqc::cc

#endif
