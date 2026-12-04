// TensorIR adapter for the shared graph owner. Scientific launches stay emitted.
#pragma once
#include "../runtime/cuda_graph_region.cuh"
#include "cuda_runtime.cuh"

namespace generativeqc_tensor {
struct GraphContext : Context {
  static constexpr int kDagStreams = 4;
  static constexpr int kDagEvents = 256;
  generativeqc::runtime::CudaGraphRegion graph;
  generativeqc::runtime::GraphBinding binding;
  bool graph_enabled = false;
  cudaStream_t dag_streams[kDagStreams - 1] = {};
  cudaEvent_t dag_events[kDagEvents] = {};
  bool dag_ready = false;

  void ensure_dag() {
    if (dag_ready) return;
    for (int s = 0; s < kDagStreams - 1; ++s) {
      cuda_check(cudaStreamCreateWithFlags(&dag_streams[s], cudaStreamNonBlocking));
    }
    for (int e = 0; e < kDagEvents; ++e) {
      cuda_check(cudaEventCreateWithFlags(&dag_events[e], cudaEventDisableTiming));
    }
    dag_ready = true;
  }
  cudaStream_t lane_stream(int lane) const noexcept {
    return lane == 0 ? stream : dag_streams[lane - 1];
  }

  void configure_graph(bool enabled, const char* qualification) {
    check_device();
    if (!qualification || std::strlen(qualification) != 64)
      throw std::invalid_argument("invalid graph qualification identity");
    cuda_check(cudaStreamSynchronize(stream));
    std::lock_guard<std::mutex> allocation_lock(
        generativeqc::runtime::allocation_measurement_mutex);
    graph.invalidate();
    graph_enabled = enabled;
    if (enabled) ensure_dag();
    binding = {qualification, device, stream, arena, handle};
  }
  template <class F>
  void submit_region(bool profile, F operation) {
    binding.device = device;
    binding.stream = stream;
    binding.arena = arena;
    binding.library = handle;
    graph.submit(binding, graph_enabled, profile, operation);
  }
  ~GraphContext() {
    std::lock_guard<std::mutex> allocation_lock(
        generativeqc::runtime::allocation_measurement_mutex);
    // Keep destruction nonthrowing and destroy graph references before base
    // Context destroys the stream, library handle, events and arena.
    int previous = 0;
    cudaGetDevice(&previous);
    cudaSetDevice(device);
    if (stream) cudaStreamSynchronize(stream);
    for (int s = 0; s < kDagStreams - 1; ++s) {
      if (dag_streams[s]) cudaStreamSynchronize(dag_streams[s]);
    }
    graph.release();
    // Unconditionally destroy any partially created DAG resources so an
    // interrupted ensure_dag() never leaks streams or events.
    for (int e = 0; e < kDagEvents; ++e) {
      if (dag_events[e]) {
        cudaEventDestroy(dag_events[e]);
        dag_events[e] = nullptr;
      }
    }
    for (int s = 0; s < kDagStreams - 1; ++s) {
      if (dag_streams[s]) {
        cudaStreamDestroy(dag_streams[s]);
        dag_streams[s] = nullptr;
      }
    }
    dag_ready = false;
    cudaSetDevice(previous);
  }
};
}  // namespace generativeqc_tensor
