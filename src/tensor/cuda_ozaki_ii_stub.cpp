#include "tensor/cuda_ozaki_ii.hpp"

namespace generativeqc::tensor::ozaki_ii {

void release_thread_ozaki_ii_workspace() noexcept {}

std::size_t thread_ozaki_ii_workspace_bytes() noexcept { return 0; }

void record_process_ozaki_ii_local_fallback(std::uint64_t) noexcept {}

std::uint64_t process_ozaki_ii_local_fallback_count() noexcept { return 0; }

void reset_process_ozaki_ii_local_fallback_count() noexcept {}

bool set_thread_ozaki_ii_exact_fp64(bool) noexcept { return false; }

}  // namespace generativeqc::tensor::ozaki_ii
