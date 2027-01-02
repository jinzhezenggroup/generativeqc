#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "dft/dispersion/chg_cuda.hpp"
#include "generated_chg_dispersion.hpp"
#include "generativeqc/generativeqc.hpp"
#include "runtime/cuda_resources.cuh"

namespace generativeqc::dft::dispersion {
namespace {

void check(cudaError_t status) {
  if (status == cudaErrorMemoryAllocation) throw std::bad_alloc();
  if (status != cudaSuccess)
    throw Error(GENERATIVEQC_STATUS_CUDA_ERROR, cudaGetErrorString(status));
}

// Drains an active CUDA stream before unwinding host locals or caller spans on exception.
class StreamSyncGuard {
 public:
  explicit StreamSyncGuard(cudaStream_t stream) noexcept : stream_(stream) {}
  ~StreamSyncGuard() noexcept {
    if (stream_ != nullptr) (void)cudaStreamSynchronize(stream_);
  }
  StreamSyncGuard(const StreamSyncGuard&) = delete;
  StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;
  void dismiss() noexcept { stream_ = nullptr; }

 private:
  cudaStream_t stream_{nullptr};
};

}  // namespace

struct ChgCudaPlan::Impl {
  int device, atoms;
  // Buffers die before their stream, including exceptional setup/execution.
  runtime::OwnedCudaStream stream;
  runtime::OwnedCudaBuffer<std::int32_t> numbers;
  runtime::OwnedCudaBuffer<int> statuses;
  runtime::OwnedCudaBuffer<double> coordinates, energies, gradients, radii, c6, direction;
  Impl(int selected, int count) : device(selected), atoms(count), stream(selected) {}
};

std::size_t ChgCudaPlan::numeric_bytes(std::size_t atoms, bool second_order) {
  namespace chg = generativeqc::generated::dispersion::chg;
  const std::size_t table_bytes = sizeof(chg::kRadii) + sizeof(chg::kC6);
  const std::size_t per_atom =
      sizeof(std::int32_t) + sizeof(int) + (second_order ? 10U : 7U) * sizeof(double);
  if (!atoms || atoms > static_cast<std::size_t>(std::numeric_limits<int>::max() / 3) ||
      atoms > (std::numeric_limits<std::size_t>::max() - table_bytes) / per_atom)
    throw std::invalid_argument("CUDA CHG shape exceeds its index or byte capacity");
  return atoms * per_atom + table_bytes;
}

ChgCudaPlan::ChgCudaPlan(int device, std::span<const std::int32_t> numbers,
                         std::size_t maximum_bytes, bool second_order) {
  namespace chg = generativeqc::generated::dispersion::chg;
  if (numeric_bytes(numbers.size(), second_order) > maximum_bytes) throw std::bad_alloc();
  if (std::any_of(numbers.begin(), numbers.end(), [](int z) { return !chg::supports(z); }))
    throw Error(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                "CHG dispersion has element parameters only for H through Xe");
  auto owner = std::make_unique<Impl>(device, static_cast<int>(numbers.size()));
  runtime::CudaDeviceScope guard(device, check);
  const auto stream = owner->stream.get();
  owner->numbers.allocate(device, numbers.size(), stream);
  owner->statuses.allocate(device, numbers.size(), stream);
  owner->coordinates.allocate(device, 3 * numbers.size(), stream);
  owner->energies.allocate(device, numbers.size(), stream);
  owner->gradients.allocate(device, 3 * numbers.size(), stream);
  if (second_order) owner->direction.allocate(device, 3 * numbers.size(), stream);
  owner->radii.allocate(device, chg::kRadii.size(), stream);
  owner->c6.allocate(device, chg::kC6.size(), stream);
  StreamSyncGuard sync_guard(stream);
  check(cudaMemcpyAsync(owner->numbers.get(), numbers.data(), numbers.size_bytes(),
                        cudaMemcpyHostToDevice, stream));
  check(cudaMemcpyAsync(owner->radii.get(), chg::kRadii.data(), sizeof(chg::kRadii),
                        cudaMemcpyHostToDevice, stream));
  check(cudaMemcpyAsync(owner->c6.get(), chg::kC6.data(), sizeof(chg::kC6), cudaMemcpyHostToDevice,
                        stream));
  check(cudaStreamSynchronize(stream));
  sync_guard.dismiss();
  impl_ = std::move(owner);
}

ChgCudaPlan::~ChgCudaPlan() = default;

void ChgCudaPlan::execute(std::span<const double> xyz, double& energy, std::span<double> gradient) {
  namespace chg = generativeqc::generated::dispersion::chg;
  auto& owner = *impl_;
  if (xyz.size() != 3U * static_cast<std::size_t>(owner.atoms) ||
      (!gradient.empty() && gradient.size() != xyz.size()) ||
      !std::all_of(xyz.begin(), xyz.end(), [](double x) { return std::isfinite(x); }))
    throw Error(GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                "CHG dispersion requires finite, distinct atom positions");
  runtime::CudaDeviceScope guard(owner.device, check);
  const auto stream = owner.stream.get();
  // Declare stack D2H targets before StreamSyncGuard so unwinding drains the stream first.
  int status = 0;
  double candidate = 0.0;
  StreamSyncGuard sync_guard(stream);
  check(cudaMemcpyAsync(owner.coordinates.get(), xyz.data(), xyz.size_bytes(),
                        cudaMemcpyHostToDevice, stream));
  chg::chg_pairs_kernel<<<(owner.atoms + 127) / 128, 128, 0, stream>>>(
      owner.atoms, owner.numbers.get(), owner.coordinates.get(), owner.radii.get(), owner.c6.get(),
      !gradient.empty(), owner.energies.get(), owner.gradients.get(), owner.statuses.get());
  check(cudaGetLastError());
  chg::chg_reduce_kernel<<<1, 1, 0, stream>>>(owner.atoms, owner.energies.get(),
                                              owner.statuses.get());
  check(cudaGetLastError());
  check(cudaMemcpyAsync(&status, owner.statuses.get(), sizeof(status), cudaMemcpyDeviceToHost,
                        stream));
  check(cudaMemcpyAsync(&candidate, owner.energies.get(), sizeof(candidate), cudaMemcpyDeviceToHost,
                        stream));
  check(cudaStreamSynchronize(stream));
  if (status == 2) {
    sync_guard.dismiss();
    throw Error(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                "CHG dispersion has element parameters only for H through Xe");
  }
  if (status != 0) {
    sync_guard.dismiss();
    throw Error(GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                "CHG dispersion requires finite, distinct atom positions");
  }
  if (!gradient.empty()) {
    check(cudaMemcpyAsync(gradient.data(), owner.gradients.get(), gradient.size_bytes(),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
  }
  sync_guard.dismiss();
  energy = candidate;
}

void ChgCudaPlan::apply_hessian(std::span<const double> xyz, std::span<const double> direction,
                                std::span<double> output) {
  namespace chg = generativeqc::generated::dispersion::chg;
  auto& owner = *impl_;
  const auto finite = [](double value) { return std::isfinite(value); };
  if (!owner.direction.get() || xyz.size() != 3U * static_cast<std::size_t>(owner.atoms) ||
      direction.size() != xyz.size() || output.size() != xyz.size() ||
      !std::all_of(xyz.begin(), xyz.end(), finite) ||
      !std::all_of(direction.begin(), direction.end(), finite))
    throw std::invalid_argument("invalid CUDA CHG Hessian lease, geometry, or direction");
  runtime::CudaDeviceScope guard(owner.device, check);
  const auto stream = owner.stream.get();
  // Declare stack D2H target before StreamSyncGuard so unwinding drains the stream first.
  int status = 0;
  StreamSyncGuard sync_guard(stream);
  check(cudaMemcpyAsync(owner.coordinates.get(), xyz.data(), xyz.size_bytes(),
                        cudaMemcpyHostToDevice, stream));
  check(cudaMemcpyAsync(owner.direction.get(), direction.data(), direction.size_bytes(),
                        cudaMemcpyHostToDevice, stream));
  check(static_cast<cudaError_t>(
      launch_hessian_device(owner.coordinates.get(), owner.direction.get(), owner.gradients.get(),
                            owner.statuses.get(), static_cast<void*>(stream))));
  chg::chg_reduce_kernel<<<1, 1, 0, stream>>>(owner.atoms, nullptr, owner.statuses.get());
  check(cudaGetLastError());
  check(cudaMemcpyAsync(&status, owner.statuses.get(), sizeof(status), cudaMemcpyDeviceToHost,
                        stream));
  check(cudaStreamSynchronize(stream));
  if (status == 2) {
    sync_guard.dismiss();
    throw Error(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                "CHG dispersion has element parameters only for H through Xe");
  }
  if (status != 0) {
    sync_guard.dismiss();
    throw Error(GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                "CHG dispersion Hessian requires finite, distinct atom positions");
  }
  check(cudaMemcpyAsync(output.data(), owner.gradients.get(), output.size_bytes(),
                        cudaMemcpyDeviceToHost, stream));
  check(cudaStreamSynchronize(stream));
  sync_guard.dismiss();
}

int ChgCudaPlan::launch_hessian_device(const double* xyz, const double* direction, double* output,
                                       int* statuses, void* stream) const noexcept {
  namespace chg = generativeqc::generated::dispersion::chg;
  const auto& owner = *impl_;
  chg::chg_hessian_action_kernel<<<(owner.atoms + 127) / 128, 128, 0,
                                   static_cast<cudaStream_t>(stream)>>>(
      owner.atoms, owner.numbers.get(), xyz, direction, owner.radii.get(), owner.c6.get(), output,
      statuses);
  return static_cast<int>(cudaGetLastError());
}

}  // namespace generativeqc::dft::dispersion
