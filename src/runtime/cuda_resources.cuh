#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <new>
#include <stdexcept>
#include <utility>

#include "bounded_workspace.hpp"
#include "cuda_device_scope.hpp"
#include "resource_cuda.cuh"

namespace generativeqc::runtime {

class OwnedCudaStream {
 public:
  OwnedCudaStream() = default;
  explicit OwnedCudaStream(int device, unsigned flags = cudaStreamNonBlocking) {
    create(device, flags);
  }
  OwnedCudaStream(const OwnedCudaStream&) = delete;
  OwnedCudaStream& operator=(const OwnedCudaStream&) = delete;
  OwnedCudaStream(OwnedCudaStream&& other) noexcept { move_from(other); }
  OwnedCudaStream& operator=(OwnedCudaStream&& other) noexcept {
    if (this != &other) {
      reset();
      move_from(other);
    }
    return *this;
  }
  ~OwnedCudaStream() { reset(); }

  void create(int device, unsigned flags = cudaStreamNonBlocking) {
    if (stream_) throw std::logic_error("CUDA stream already owned");
    CudaDeviceScope guard(device);
    cuda_resource_check(cudaStreamCreateWithFlags(&stream_, flags));
    device_ = device;
  }

  void synchronize() const {
    if (!stream_) return;
    CudaDeviceScope guard(device_);
    cuda_resource_check(cudaStreamSynchronize(stream_));
  }

  void reset() noexcept {
    if (!stream_) return;
    int previous = 0;
    (void)cudaGetDevice(&previous);
    (void)cudaSetDevice(device_);
    (void)cudaStreamSynchronize(stream_);
    (void)cudaStreamDestroy(stream_);
    (void)cudaSetDevice(previous);
    stream_ = nullptr;
    device_ = -1;
  }

  [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }
  [[nodiscard]] int device() const noexcept { return device_; }
  [[nodiscard]] explicit operator bool() const noexcept { return stream_ != nullptr; }

 private:
  void move_from(OwnedCudaStream& other) noexcept {
    device_ = other.device_;
    stream_ = std::exchange(other.stream_, nullptr);
    other.device_ = -1;
  }
  int device_{-1};
  cudaStream_t stream_{};
};

/** Synchronize a CUDA stream on scope exit unless disarmed after a full sync.
 *
 * Declare after all local host buffers (stack scalars or vectors) referenced by
 * cudaMemcpyAsync so exception unwinds or early error returns drain in-flight
 * async DMA transfers before those host buffers are destroyed. When `device_id`
 * is non-negative, unwind synchronization binds that device via CudaDeviceScope.
 */
class CudaStreamDrainGuard {
 public:
  explicit CudaStreamDrainGuard(cudaStream_t stream, bool active = false,
                                int device_id = -1) noexcept
      : stream_(stream), device_id_(device_id), active_(active) {}
  ~CudaStreamDrainGuard() noexcept {
    if (active_ && stream_ != nullptr) {
      if (device_id_ >= 0) {
        CudaDeviceScope guard(device_id_, std::nothrow);
        (void)cudaStreamSynchronize(stream_);
      } else {
        (void)cudaStreamSynchronize(stream_);
      }
    }
  }
  CudaStreamDrainGuard(const CudaStreamDrainGuard&) = delete;
  CudaStreamDrainGuard& operator=(const CudaStreamDrainGuard&) = delete;

  void arm() noexcept { active_ = true; }
  void disarm() noexcept { active_ = false; }
  [[nodiscard]] bool active() const noexcept { return active_; }

  /** Synchronize the guarded stream and disarm on success. */
  void drain(CudaDeviceScope::StatusChecker check = cuda_resource_check) {
    if (stream_ == nullptr) {
      active_ = false;
      return;
    }
    if (device_id_ >= 0) {
      CudaDeviceScope guard(device_id_, check);
      check(cudaStreamSynchronize(stream_));
    } else {
      check(cudaStreamSynchronize(stream_));
    }
    active_ = false;
  }

 private:
  cudaStream_t stream_{nullptr};
  int device_id_{-1};
  bool active_{false};
};

/** RAII scope coupling async host<->device transfers with an automatic unwind drain.
 *
 * Declare AFTER every local host buffer (stack scalar or vector) that will be
 * passed to `copy_h2d`, `copy_d2h`, or scalar overloads. Every enqueued transfer
 * arms the internal `CudaStreamDrainGuard` before calling `cudaMemcpyAsync`, so
 * any exception or early return prior to `sync()` drains the stream before host
 * locals are destroyed.
 */
class CudaAsyncCopyScope {
 public:
  using StatusChecker = CudaDeviceScope::StatusChecker;

  explicit CudaAsyncCopyScope(cudaStream_t stream, int device_id = -1,
                              StatusChecker check = cuda_resource_check) noexcept
      : stream_(stream), check_(check), drain_(stream, false, device_id) {}

  CudaAsyncCopyScope(const CudaAsyncCopyScope&) = delete;
  CudaAsyncCopyScope& operator=(const CudaAsyncCopyScope&) = delete;

  template <class T>
  void copy_h2d(T* dst_device, const T* src_host, std::size_t count) {
    if (count == 0) return;
    const auto bytes = size_mul(count, sizeof(T), "CUDA H2D byte count overflow");
    drain_.arm();
    check_(cudaMemcpyAsync(dst_device, src_host, bytes, cudaMemcpyHostToDevice, stream_));
  }

  template <class T>
  void copy_d2h(T* dst_host, const T* src_device, std::size_t count) {
    if (count == 0) return;
    const auto bytes = size_mul(count, sizeof(T), "CUDA D2H byte count overflow");
    drain_.arm();
    check_(cudaMemcpyAsync(dst_host, src_device, bytes, cudaMemcpyDeviceToHost, stream_));
  }

  template <class T>
  void copy_h2d_scalar(T* dst_device, const T& src_host) {
    copy_h2d(dst_device, &src_host, 1);
  }

  template <class T>
  void copy_d2h_scalar(T& dst_host, const T* src_device) {
    copy_d2h(&dst_host, src_device, 1);
  }

  template <class T>
  void memset_zero(T* dst_device, std::size_t count) {
    if (count == 0) return;
    const auto bytes = size_mul(count, sizeof(T), "CUDA memset byte count overflow");
    drain_.arm();
    check_(cudaMemsetAsync(dst_device, 0, bytes, stream_));
  }

  /** Synchronize the stream and disarm the unwind drain on success. */
  void sync() { drain_.drain(check_); }

  void arm() noexcept { drain_.arm(); }
  void disarm() noexcept { drain_.disarm(); }
  [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }

 private:
  cudaStream_t stream_{nullptr};
  StatusChecker check_{cuda_resource_check};
  CudaStreamDrainGuard drain_;
};

class OwnedCudaEvent {
 public:
  using StatusChecker = CudaDeviceScope::StatusChecker;

  OwnedCudaEvent() = default;
  explicit OwnedCudaEvent(int device, unsigned flags = cudaEventDefault,
                          StatusChecker check = cuda_resource_check) {
    create(device, flags, check);
  }
  OwnedCudaEvent(const OwnedCudaEvent&) = delete;
  OwnedCudaEvent& operator=(const OwnedCudaEvent&) = delete;
  OwnedCudaEvent(OwnedCudaEvent&& other) noexcept { move_from(other); }
  OwnedCudaEvent& operator=(OwnedCudaEvent&& other) noexcept {
    if (this != &other) {
      reset();
      move_from(other);
    }
    return *this;
  }
  ~OwnedCudaEvent() { reset(); }

  void create(int device, unsigned flags = cudaEventDefault,
              StatusChecker check = cuda_resource_check) {
    if (event_) throw std::logic_error("CUDA event already owned");
    CudaDeviceScope guard(device, check);
    check(cudaEventCreateWithFlags(&event_, flags));
    check_ = check;
    device_ = device;
  }

  void record(cudaStream_t stream) const { check_(cudaEventRecord(event_, stream)); }
  void synchronize() const { check_(cudaEventSynchronize(event_)); }
  [[nodiscard]] float elapsed_since(const OwnedCudaEvent& begin) const {
    float milliseconds = 0;
    check_(cudaEventElapsedTime(&milliseconds, begin.event_, event_));
    return milliseconds;
  }

  void reset() noexcept {
    if (!event_) return;
    int previous = 0;
    (void)cudaGetDevice(&previous);
    (void)cudaSetDevice(device_);
    (void)cudaEventDestroy(event_);
    (void)cudaSetDevice(previous);
    event_ = nullptr;
    device_ = -1;
  }

  [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }

 private:
  void move_from(OwnedCudaEvent& other) noexcept {
    check_ = other.check_;
    device_ = other.device_;
    event_ = std::exchange(other.event_, nullptr);
    other.device_ = -1;
  }
  StatusChecker check_{cuda_resource_check};
  int device_{-1};
  cudaEvent_t event_{};
};

template <class T>
struct BorrowedCudaBuffer {
  T* data{};
  std::size_t elements{};
  int device{-1};
  cudaStream_t stream{};

  [[nodiscard]] TensorView<T> view() const noexcept { return {data, elements}; }
};

template <class T>
class OwnedCudaBuffer {
 public:
  OwnedCudaBuffer() = default;
  OwnedCudaBuffer(int device, std::size_t count, cudaStream_t lifetime_stream = nullptr) {
    allocate(device, count, lifetime_stream);
  }
  OwnedCudaBuffer(const OwnedCudaBuffer&) = delete;
  OwnedCudaBuffer& operator=(const OwnedCudaBuffer&) = delete;
  OwnedCudaBuffer(OwnedCudaBuffer&& other) noexcept { move_from(other); }
  OwnedCudaBuffer& operator=(OwnedCudaBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      move_from(other);
    }
    return *this;
  }
  ~OwnedCudaBuffer() { reset(); }

  void allocate(int device, std::size_t count, cudaStream_t lifetime_stream = nullptr) {
    if (data_) throw std::logic_error("CUDA buffer already owned");
    const auto bytes = size_mul(count, sizeof(T), "CUDA buffer byte count overflow");
    CudaDeviceScope guard(device);
    cuda_resource_check(resource_cuda_malloc(&data_, bytes));
    device_ = device;
    elements_ = count;
    lifetime_stream_ = lifetime_stream;
  }

  void reset() noexcept {
    if (!data_) return;
    int previous = 0;
    (void)cudaGetDevice(&previous);
    (void)cudaSetDevice(device_);
    if (lifetime_stream_) (void)cudaStreamSynchronize(lifetime_stream_);
    (void)resource_cuda_free(data_);
    (void)cudaSetDevice(previous);
    data_ = nullptr;
    elements_ = 0;
    lifetime_stream_ = nullptr;
    device_ = -1;
  }

  [[nodiscard]] T* get() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return elements_; }
  [[nodiscard]] BorrowedCudaBuffer<T> borrow() const noexcept {
    return {data_, elements_, device_, lifetime_stream_};
  }
  [[nodiscard]] explicit operator bool() const noexcept { return data_ != nullptr; }

 private:
  void move_from(OwnedCudaBuffer& other) noexcept {
    data_ = std::exchange(other.data_, nullptr);
    elements_ = std::exchange(other.elements_, 0);
    device_ = std::exchange(other.device_, -1);
    lifetime_stream_ = std::exchange(other.lifetime_stream_, nullptr);
  }

  T* data_{};
  std::size_t elements_{};
  int device_{-1};
  cudaStream_t lifetime_stream_{};
};

}  // namespace generativeqc::runtime
