#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "f12/generated_f12_df_rccsd_tiled_cuda.cuh"
#include "posthf/f12_ccsd_cuda_common.cuh"

namespace {

namespace tiled = generativeqc::cc::df_rccsd_tiled_aot;
using namespace generativeqc::f12::detail::cc_cuda;

// One signed unit entry per T1 row makes the preceding GEMMs exact column
// selections. The oracle can therefore test each Q reduction independently
// of the BLAS accumulation order, including the rounded product boundary.
template <typename T>
void check_rhf_auxiliary_cuts(CudaStreamContext& ctx) {
  constexpr std::size_t o = 3, v = 7, nq = 17;
  constexpr std::size_t ov = o * v, vv = v * v, count = ov * ov;
  std::vector<T> bov(nq * ov), bvv(nq * vv), t1(ov), t2(count);
  for (std::size_t i = 0; i < bov.size(); ++i) bov[i] = T(int(i * 37 % 97) - 48) / T(31);
  for (std::size_t i = 0; i < bvv.size(); ++i) bvv[i] = T(int(i * 29 % 89) - 44) / T(17);
  // Honor B_vv's declared (a, b) symmetry so compiler CSE of bvv[q,c,b]*t1[j,c] matches.
  for (std::size_t q = 0; q < nq; ++q) {
    for (std::size_t a = 0; a < v; ++a) {
      for (std::size_t b = a + 1; b < v; ++b) {
        bvv[q * vv + b * v + a] = bvv[q * vv + a * v + b];
      }
    }
  }
  for (std::size_t i = 0; i < o; ++i) t1[i * v + 2 * i] = i == 1 ? -1 : 1;
  // At index zero a fused multiply-add would leave -eps^2 instead of zero.
  const T eps = std::numeric_limits<T>::epsilon();
  for (std::size_t q = 0; q < nq; ++q) bov[q * ov] = 0;
  bov[0] = -1;
  bvv[0] = 1;
  bov[ov] = 1 + eps;
  bvv[vv] = 1 - eps;

  CcDeviceBuffer<T> d_ov(bov.size()), d_vv(bvv.size()), d_t1(ov), d_t2(count);
  CcDeviceBuffer<T> arena;
  StreamSyncOnUnwind sync_guard(ctx.stream);
  const auto upload = [&](CcDeviceBuffer<T>& buf, const std::vector<T>& host) {
    check_cuda(cudaMemcpyAsync(buf.data(), host.data(), host.size() * sizeof(T),
                               cudaMemcpyHostToDevice, ctx.stream),
               "upload RHF auxiliary fixture");
  };
  upload(d_t1, t1);
  upload(d_t2, t2);
  const auto launch = [&](std::size_t q) {
    upload(d_ov, bov);
    upload(d_vv, bvv);
    if constexpr (std::is_same_v<T, double>) {
      arena.ensure_capacity(tiled::df_rccsd_hoist_aux_no_d05_tiled_arena_elements(o, v, q));
      return tiled::run_df_rccsd_hoist_aux_no_d05_tiled_cuda(
          o, v, q, {d_ov.data(), d_vv.data(), d_t1.data(), d_t2.data()}, arena.data(), arena.size(),
          ctx.blas_ctx.handle(), ctx.stream, ctx.d_nonfinite.data());
    } else {
      arena.ensure_capacity(
          tiled::fp32::df_rccsd_hoist_aux_no_d05_tiled_fp32_arena_elements(o, v, q));
      return tiled::fp32::run_df_rccsd_hoist_aux_no_d05_tiled_fp32_cuda(
          o, v, q, {d_ov.data(), d_vv.data(), d_t1.data(), d_t2.data()}, arena.data(), arena.size(),
          ctx.blas_ctx.handle(), ctx.stream, ctx.d_nonfinite.data());
    }
  };

  // Overflow Wvovo from finite inputs on the last Q. The trace against
  // T1 cancels, and Bvv[1,1] is outside all selected columns and rows.
  const auto saved_ov = bov, saved_vv = bvv;
  std::fill_n(bov.end() - ov, ov, T{0});
  std::fill_n(bvv.end() - vv, vv, T{0});
  bov[(nq - 1) * ov] = bov[(nq - 1) * ov + v + 2] = 2;
  bvv[(nq - 1) * vv + v + 1] = std::numeric_limits<T>::max();
  const auto bad = launch(nq);
  bool rejected = false;
  try {
    ctx.sync_and_check_finite("RHF auxiliary overflow");
  } catch (const generativeqc::f12::detail::DeviceNonfinite&) {
    rejected = true;
  }
  T overflow{};
  check_cuda(
      cudaMemcpy(&overflow, bad.df_Wvovo + (o * v + 1) * o, sizeof(T), cudaMemcpyDeviceToHost),
      "download RHF overflow");
  if (!rejected || !std::isinf(overflow)) throw std::runtime_error("RHF auxiliary overflow missed");
  bov = saved_ov;
  bvv = saved_vv;

  for (std::size_t nq_use : {nq, std::size_t{1}}) {
    const auto out = launch(nq_use);
    ctx.sync_and_check_finite("RHF auxiliary retry");
    std::vector<T> wvoov(count), wvovo(count), xv(count);
    const auto rounded_add = [](T& acc, T left, T right) {
      const volatile T product = left * right;
      acc += product;
    };
    for (std::size_t q = 0; q < nq_use; ++q) {
      const T* x = bov.data() + q * ov;
      const T* y = bvv.data() + q * vv;
      for (std::size_t i = 0; i < o; ++i) {
        for (std::size_t j = 0; j < o; ++j) {
          const T sign = j == 1 ? -1 : 1;
          for (std::size_t a = 0; a < v; ++a) {
            for (std::size_t b = 0; b < v; ++b) {
              rounded_add(wvoov[((a * o + i) * o + j) * v + b], x[i * v + b],
                          sign * y[a * v + 2 * j]);
              rounded_add(wvovo[((a * o + i) * v + b) * o + j], y[a * v + b],
                          sign * x[i * v + 2 * j]);
              rounded_add(xv[((i * o + j) * v + a) * v + b], x[i * v + a], sign * y[2 * j * v + b]);
            }
          }
        }
      }
    }
    const auto verify = [&](const T* device, const std::vector<T>& expected, const char* label) {
      std::vector<T> actual(count);
      check_cuda(cudaMemcpy(actual.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost),
                 label);
      if (std::memcmp(actual.data(), expected.data(), count * sizeof(T)) != 0)
        throw std::runtime_error(std::string("RHF auxiliary reduction mismatch in ") + label);
    };
    verify(out.df_Wvoov, wvoov, "Wvoov");
    verify(out.df_Wvovo, wvovo, "Wvovo");
    verify(out.df_Xv, xv, "Xv");
  }
  sync_guard.dismiss();
}

}  // namespace

void test_f12_rhf_auxiliary_cuts() {
  CudaStreamContext ctx(0);
  check_rhf_auxiliary_cuts<float>(ctx);
  check_rhf_auxiliary_cuts<double>(ctx);
}

void test_f12_finite_retry() {
  using namespace generativeqc::f12::detail::cc_cuda;
  CudaStreamContext ctx(0);
  ctx.sync_and_check_finite("initial");
  // Inject the same sticky device flag as an overflowing approximate kernel.
  // Reject twice to catch both lost errors and residual errors across retries.
  for (int attempt = 0; attempt < 2; ++attempt) {
    check_cuda(cudaMemsetAsync(ctx.d_nonfinite.data(), 1, sizeof(int), ctx.stream),
               "inject nonfinite result");
    bool rejected = false;
    try {
      ctx.sync_and_check_finite("trial");
    } catch (const generativeqc::f12::detail::DeviceNonfinite& e) {
      if (std::string(e.what()).find("non-finite device value") == std::string::npos) throw;
      rejected = true;
    }
    if (!rejected) throw std::runtime_error("nonfinite trial accepted");
    ctx.sync_and_check_finite("finite retry");
  }
}
