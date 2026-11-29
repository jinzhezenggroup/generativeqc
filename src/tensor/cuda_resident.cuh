// Version 1 resident TensorIR span operations over the existing Context owner.
//
// Built with -I/32 so every span index, element count and division below uses
// 32-bit signed arithmetic. Guarded callers are also checked. Each span is
// (byte_offset, byte_count): both are emitted to match exactly one named slot,
// which is the only protocol a caller must not modify. No function here
// allocates, creates handles or reorders independent plans; plain transfer and
// copy synchronize with the host before returning.
#pragma once
#include "cuda_runtime.cuh"

namespace generativeqc_resident {
using namespace generativeqc_tensor;
struct Span {
  size_t offset, bytes;
};

inline const Span& checked(const Span* spans, size_t count, size_t index, size_t bytes) {
  if (index >= count || spans[index].bytes != bytes)
    throw std::invalid_argument("resident span index/length mismatch");
  return spans[index];
}

inline int transfer(void* pointer, const Span* spans, size_t count, size_t slot, void* host,
                    size_t bytes, bool upload, char* error, size_t size) {
  if (!pointer || (!host && bytes)) {
    error_text(error, size, "null resident transfer");
    return 1;
  }
  auto& ctx = *static_cast<Context*>(pointer);
  std::unique_lock<std::mutex> lock(ctx.mutex, std::try_to_lock);
  if (!lock.owns_lock()) {
    error_text(error, size, "resident plan is busy");
    return 1;
  }
  // Host transfers and their failure cleanup must use the plan's device.
  generativeqc::runtime::CudaDeviceScope device_guard(ctx.device, std::nothrow);
  if (device_guard.status() != cudaSuccess) {
    error_text(error, size, cudaGetErrorString(device_guard.status()));
    return 1;
  }
  try {
    ctx.check_device();
    const auto span = checked(spans, count, slot, bytes);
    if (span.offset > ctx.metrics.owned_device_bytes ||
        bytes > ctx.metrics.owned_device_bytes - span.offset)
      throw std::invalid_argument("resident span exceeds allocation");
    if (bytes) {
      cuda_check(cudaMemcpyAsync(
          upload ? ctx.arena + span.offset : host, upload ? host : ctx.arena + span.offset, bytes,
          upload ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, ctx.stream));
    }
    cuda_check(cudaStreamSynchronize(ctx.stream));
    return 0;
  } catch (const std::exception& e) {
    cudaStreamSynchronize(ctx.stream);
    error_text(error, size, e.what());
    return 1;
  }
}

inline int copy(void* source, const Span* source_spans, size_t source_count, size_t source_slot,
                void* target, const Span* target_spans, size_t target_count, size_t target_slot,
                size_t bytes, char* error, size_t size) {
  if (!source || !target) {
    error_text(error, size, "null resident copy owner");
    return 1;
  }
  auto& src = *static_cast<Context*>(source);
  auto& dst = *static_cast<Context*>(target);
  std::unique_lock<std::mutex> first(src.mutex, std::defer_lock);
  std::unique_lock<std::mutex> second(dst.mutex, std::defer_lock);
  if (source == target)
    first.lock();
  else
    std::lock(first, second);
  // This ABI is an intra-device copy. Refuse cross-device owners before any
  // stream access, rather than accidentally draining a stream on the wrong GPU.
  if (src.device != dst.device) {
    error_text(error, size, "resident device mismatch");
    return 1;
  }
  generativeqc::runtime::CudaDeviceScope device_guard(dst.device, std::nothrow);
  if (device_guard.status() != cudaSuccess) {
    error_text(error, size, cudaGetErrorString(device_guard.status()));
    return 1;
  }
  try {
    // While both locks are held no other resident operation can run on either
    // owner; ordinary tensor_run calls only lock their own owner, so a
    // cross-plan copy is conservative but always safe.
    src.check_device();
    dst.check_device();
    const auto from = checked(source_spans, source_count, source_slot, bytes);
    const auto to = checked(target_spans, target_count, target_slot, bytes);
    if (from.offset > src.metrics.owned_device_bytes ||
        bytes > src.metrics.owned_device_bytes - from.offset ||
        to.offset > dst.metrics.owned_device_bytes ||
        bytes > dst.metrics.owned_device_bytes - to.offset)
      throw std::invalid_argument("resident span exceeds allocation");
    if (source == target && from.offset != to.offset && from.offset < to.offset + bytes &&
        to.offset < from.offset + bytes)
      throw std::invalid_argument("overlapping resident spans");
    if (source != target) cuda_check(cudaStreamSynchronize(src.stream));
    if (bytes && (source != target || from.offset != to.offset))
      cuda_check(cudaMemcpyAsync(dst.arena + to.offset, src.arena + from.offset, bytes,
                                 cudaMemcpyDeviceToDevice, dst.stream));
    cuda_check(cudaStreamSynchronize(dst.stream));
    return 0;
  } catch (const std::exception& e) {
    cudaStreamSynchronize(dst.stream);
    error_text(error, size, e.what());
    return 1;
  }
}

/** Stage foreign device storage after the consumer's DLPack readiness event.
 * The caller owns the pointer, stream and event through this synchronous call. */
inline int upload_device(void* pointer, const Span* spans, size_t count, size_t slot,
                         const void* source, size_t bytes, void* ready, char* error,
                         size_t size) {
  if (!pointer || !ready || (!source && bytes)) {
    error_text(error, size, "null resident device upload argument");
    return 1;
  }
  auto& ctx = *static_cast<Context*>(pointer);
  std::unique_lock<std::mutex> lock(ctx.mutex, std::try_to_lock);
  if (!lock.owns_lock()) {
    error_text(error, size, "resident plan is busy");
    return 1;
  }
  generativeqc::runtime::CudaDeviceScope guard(ctx.device, std::nothrow);
  if (guard.status() != cudaSuccess) {
    error_text(error, size, cudaGetErrorString(guard.status()));
    return 1;
  }
  bool waiting = false;
  try {
    ctx.check_device();
    const auto span = checked(spans, count, slot, bytes);
    if (span.offset > ctx.metrics.owned_device_bytes ||
        bytes > ctx.metrics.owned_device_bytes - span.offset)
      throw std::invalid_argument("resident span exceeds allocation");
    if (bytes) {
      cudaPointerAttributes attributes{};
      cuda_check(cudaPointerGetAttributes(&attributes, source));
      if (attributes.type != cudaMemoryTypeDevice || attributes.device != ctx.device ||
          attributes.devicePointer != source)
        throw std::invalid_argument("resident device upload requires local CUDA device memory");
    }
    cuda_check(cudaStreamWaitEvent(ctx.stream, static_cast<cudaEvent_t>(ready), 0));
    waiting = true;
    if (bytes)
      cuda_check(cudaMemcpyAsync(ctx.arena + span.offset, source, bytes,
                                 cudaMemcpyDeviceToDevice, ctx.stream));
    cuda_check(cudaStreamSynchronize(ctx.stream));
    return 0;
  } catch (const std::exception& failure) {
    // A later submission error must not free a lease still read by queued work.
    if (waiting) cudaStreamSynchronize(ctx.stream);
    error_text(error, size, failure.what());
    return 1;
  }
}
}  // namespace generativeqc_resident
