#include "tensor/cuda_ozaki_int8.cuh"

namespace generativeqc::tensor {

OzakiInt8Workspace::~OzakiInt8Workspace() noexcept { release(); }

OzakiInt8Workspace::OzakiInt8Workspace(OzakiInt8Workspace&& other) noexcept = default;
OzakiInt8Workspace& OzakiInt8Workspace::operator=(OzakiInt8Workspace&& other) noexcept = default;

void OzakiInt8Workspace::release() noexcept {
  d_a_slices = nullptr;
  d_b_slices = nullptr;
  d_a_exp = nullptr;
  d_b_exp = nullptr;
  d_p_i32 = nullptr;
  d_c_hi = nullptr;
  d_c_lo = nullptr;
  d_status = nullptr;
  cap_a_slices = 0;
  cap_b_slices = 0;
  cap_a_exp = 0;
  cap_b_exp = 0;
  cap_p_i32 = 0;
  cap_c_hi = 0;
  cap_c_lo = 0;
  total_bytes_ = 0;
  device_id = -1;
  last_stream = nullptr;
}

void release_thread_ozaki_workspace() noexcept {}

std::size_t thread_ozaki_workspace_bytes() noexcept { return 0; }

}  // namespace generativeqc::tensor
