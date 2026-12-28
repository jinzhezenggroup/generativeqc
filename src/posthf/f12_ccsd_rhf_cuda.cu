#include <chrono>

#include "f12/generated_f12_df_rccsd_core_cuda.cuh"
#include "f12/generated_f12_mp2_molecular_pair_cuda.cuh"
#include "f12/generated_f12_rhf_triples_cuda.cuh"
#include "generativeqc/generativeqc.hpp"
#include "posthf/f12_ccsd_cuda_common.cuh"
#include "posthf/f12_ccsd_cuda_kernels.hpp"

namespace generativeqc::f12::detail {
using namespace cc_cuda;
namespace {

__global__ void k_cc_accum_occ_slice(double* dst_aux_occ_ri, const double* src_aux_ri,
                                     std::size_t n_aux, std::size_t n_occ_full, std::size_t n_ri,
                                     std::size_t occ_idx) {
  const std::size_t total = n_aux * n_ri;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx < total) {
    const std::size_t p = idx / n_ri;
    const std::size_t r = idx % n_ri;
    dst_aux_occ_ri[(p * n_occ_full + occ_idx) * n_ri + r] += src_aux_ri[idx];
  }
}

inline void launch_accum_occ_slice(double* dst, const double* src, std::size_t n_aux,
                                   std::size_t n_occ_full, std::size_t n_ri, std::size_t occ_idx,
                                   cudaStream_t stream) {
  const std::size_t total = n_aux * n_ri;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_cc_accum_occ_slice<<<blocks, kThreads, 0, stream>>>(dst, src, n_aux, n_occ_full, n_ri, occ_idx);
}

__global__ void k_cc_accum_triple_energy(const double* e_triple, double mult, std::size_t i,
                                         std::size_t j, std::size_t k, double* d_total,
                                         double* d_e_occ) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const double contrib = mult * e_triple[0];
    *d_total += contrib;
    const double share = contrib / 3.0;
    d_e_occ[i] += share;
    d_e_occ[j] += share;
    d_e_occ[k] += share;
  }
}

inline std::size_t checked_add_elems(std::size_t a, std::size_t b, const char* phase) {
  if (a > std::numeric_limits<std::size_t>::max() - b) {
    throw generativeqc::Error(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                              std::string("CUDA ") + phase + " element count overflow");
  }
  return a + b;
}

inline std::size_t checked_mul_elems(std::size_t a, std::size_t b, const char* phase) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw generativeqc::Error(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                              std::string("CUDA ") + phase + " element count overflow");
  }
  return a * b;
}

inline std::size_t checked_double_bytes(std::size_t elems, const char* phase) {
  return checked_mul_elems(elems, sizeof(double), phase);
}

inline void enforce_device_budget_elems(std::size_t total_elems, std::size_t budget_bytes,
                                        const char* phase) {
  if (budget_bytes == 0) return;
  const std::size_t req_bytes = checked_double_bytes(total_elems, phase);
  if (req_bytes > budget_bytes) {
    throw generativeqc::Error(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                              std::string("CUDA ") + phase +
                                  " device memory budget exceeded: required " +
                                  std::to_string(req_bytes) + " bytes > budget " +
                                  std::to_string(budget_bytes) + " bytes");
  }
}

}  // namespace

// ===========================================================================
// 1. Closed-shell RHF DF-CCSD / Lambda / (T) / (T+) CUDA Engine
// ===========================================================================

struct RhfCcsdCudaEngine::Impl {
  CudaStreamContext ctx;
  std::size_t o{0}, v{0}, n_aux{0};
  std::size_t device_memory_budget_bytes{0};
  CcDeviceBuffer<double> d_foo, d_fov, d_fvv;
  CcDeviceBuffer<double> d_oooo, d_oovv, d_ovoo, d_ovov, d_ovvo;
  CcDeviceBuffer<double> d_b_oo, d_b_ov, d_b_vv;
  CcDeviceBuffer<double> d_t1, d_t2, d_bar_r1, d_bar_r2, d_bar_e;
  CcDeviceBuffer<double> d_arena;
  std::size_t peak_forward_bytes{0};
  std::size_t peak_reverse_bytes{0};
  DenseCcsdCudaTelemetry fwd_tel{};
  DenseCcsdCudaTelemetry rev_tel{};

  using Clock = std::chrono::steady_clock;
  static double elapsed_sec(Clock::time_point t0, Clock::time_point t1) noexcept {
    return std::chrono::duration<double>(t1 - t0).count();
  }

  static std::size_t initial_resident_elems(const RccsdDfIntegralsView& g) {
    const char* phase = "RHF CCSD resident integrals";
    std::size_t elems = 1;  // d_bar_e
    for (std::size_t sz :
         {g.foo.size(), g.fov.size(), g.fvv.size(), g.oooo.size(), g.oovv.size(), g.ovoo.size(),
          g.ovov.size(), g.ovvo.size(), g.b_oo.size(), g.b_ov.size(), g.b_vv.size()}) {
      elems = checked_add_elems(elems, sz, phase);
    }
    return elems;
  }

  std::size_t projected_resident_elems(std::size_t need_t1, std::size_t need_t2,
                                       std::size_t need_bar_r1, std::size_t need_bar_r2,
                                       std::size_t need_arena, const char* phase) const {
    std::size_t elems = 0;
    for (std::size_t sz :
         {d_foo.size(), d_fov.size(), d_fvv.size(), d_oooo.size(), d_oovv.size(), d_ovoo.size(),
          d_ovov.size(), d_ovvo.size(), d_b_oo.size(), d_b_ov.size(), d_b_vv.size(), d_bar_e.size(),
          std::max(d_t1.size(), need_t1), std::max(d_t2.size(), need_t2),
          std::max(d_bar_r1.size(), need_bar_r1), std::max(d_bar_r2.size(), need_bar_r2),
          std::max(d_arena.size(), need_arena)}) {
      elems = checked_add_elems(elems, sz, phase);
    }
    return elems;
  }

  void check_budget(std::size_t extra_elems, std::size_t need_t1, std::size_t need_t2,
                    std::size_t need_bar_r1, std::size_t need_bar_r2, std::size_t need_arena,
                    const char* phase) const {
    if (device_memory_budget_bytes == 0) return;
    const std::size_t res_elems =
        projected_resident_elems(need_t1, need_t2, need_bar_r1, need_bar_r2, need_arena, phase);
    const std::size_t total = checked_add_elems(res_elems, extra_elems, phase);
    enforce_device_budget_elems(total, device_memory_budget_bytes, phase);
  }

  std::size_t base_allocated_bytes() const noexcept {
    const std::size_t elems = d_foo.size() + d_fov.size() + d_fvv.size() + d_oooo.size() +
                              d_oovv.size() + d_ovoo.size() + d_ovov.size() + d_ovvo.size() +
                              d_b_oo.size() + d_b_ov.size() + d_b_vv.size() + d_t1.size() +
                              d_t2.size() + d_bar_r1.size() + d_bar_r2.size() + d_bar_e.size() +
                              d_arena.size();
    return elems * sizeof(double) + ctx.blas_ctx.workspace_bytes() +
           ctx.d_nonfinite.size() * sizeof(int);
  }

  Impl(int device_id, const RccsdDfIntegralsView& g, std::size_t budget_bytes)
      : ctx(device_id),
        o(g.n_occ),
        v(g.n_vir),
        n_aux(g.n_aux),
        device_memory_budget_bytes(budget_bytes) {
    enforce_device_budget_elems(initial_resident_elems(g), device_memory_budget_bytes,
                                "RHF CCSD resident integrals");
    // Drain stream before unwinding destroys any already-uploaded device buffers
    // or caller host spans if a later allocation or async H2D fails.
    StreamSyncOnUnwind ctor_guard(ctx.stream);
    d_foo = upload_span(g.foo, ctx.stream);
    d_fov = upload_span(g.fov, ctx.stream);
    d_fvv = upload_span(g.fvv, ctx.stream);
    d_oooo = upload_span(g.oooo, ctx.stream);
    d_oovv = upload_span(g.oovv, ctx.stream);
    d_ovoo = upload_span(g.ovoo, ctx.stream);
    d_ovov = upload_span(g.ovov, ctx.stream);
    d_ovvo = upload_span(g.ovvo, ctx.stream);
    d_b_oo = upload_span(g.b_oo, ctx.stream);
    d_b_ov = upload_span(g.b_ov, ctx.stream);
    d_b_vv = upload_span(g.b_vv, ctx.stream);
    d_bar_e = CcDeviceBuffer<double>(1);
    // Synchronize before returning so non-owning caller spans in `g` can be
    // mutated or destroyed immediately after construction.
    check_cuda(cudaStreamSynchronize(ctx.stream), "RhfCcsdCudaEngine::Impl H2D sync");
    ctor_guard.dismiss();
    const std::size_t init_elems = g.foo.size() + g.fov.size() + g.fvv.size() + g.oooo.size() +
                                   g.oovv.size() + g.ovoo.size() + g.ovov.size() + g.ovvo.size() +
                                   g.b_oo.size() + g.b_ov.size() + g.b_vv.size();
    fwd_tel.h2d_bytes += init_elems * sizeof(double);
  }

  ~Impl() noexcept {
    // Drain the stream before member CcDeviceBuffers call cudaFree in reverse
    // declaration order (ctx is destroyed last).
    if (ctx.stream != nullptr) {
      (void)cudaStreamSynchronize(ctx.stream);
    }
  }
};

RhfCcsdCudaEngine::RhfCcsdCudaEngine(int device_id, const RccsdDfIntegralsView& g,
                                     std::size_t device_memory_budget_bytes)
    : impl_(std::make_unique<Impl>(device_id, g, device_memory_budget_bytes)) {}

RhfCcsdCudaEngine::~RhfCcsdCudaEngine() noexcept = default;

std::size_t RhfCcsdCudaEngine::peak_forward_device_bytes() const noexcept {
  return impl_ != nullptr ? impl_->peak_forward_bytes : 0;
}

std::size_t RhfCcsdCudaEngine::peak_reverse_device_bytes() const noexcept {
  return impl_ != nullptr ? impl_->peak_reverse_bytes : 0;
}

DenseCcsdCudaTelemetry RhfCcsdCudaEngine::forward_telemetry() const noexcept {
  return impl_ != nullptr ? impl_->fwd_tel : DenseCcsdCudaTelemetry{};
}

DenseCcsdCudaTelemetry RhfCcsdCudaEngine::reverse_telemetry() const noexcept {
  return impl_ != nullptr ? impl_->rev_tel : DenseCcsdCudaTelemetry{};
}

void RhfCcsdCudaEngine::eval_residuals(std::span<const double> t1, std::span<const double> t2,
                                       double& e_conv_out, std::vector<double>& r1_out,
                                       std::vector<double>& r2_out, std::size_t& work_acc) {
  namespace core_aot = generativeqc::cc::df_rccsd_core_aot;
  auto& st = *impl_;
  const std::size_t o = st.o, v = st.v, n_aux = st.n_aux;
  const std::size_t ov = o * v, vv = v * v, oovv_sz = o * o * vv;

  const char* res_phase = "RHF CCSD residuals";
  const std::size_t virt_sz = core_aot::df_rccsd_virtual_primal_arena_elements(o, v);
  const std::size_t core_sz = core_aot::df_rccsd_core_primal_arena_elements(o, v);
  const std::size_t base_arena = std::max(virt_sz, core_sz);
  const std::size_t extra_res = checked_add_elems(ov, oovv_sz, res_phase);
  st.check_budget(extra_res, t1.size(), t2.size(), 0, 0, base_arena, res_phase);

  const auto t_h2d0 = Impl::Clock::now();
  StreamSyncOnUnwind entry_sync_guard(st.ctx.stream);
  upload_into(st.d_t1, t1, st.ctx.stream);
  upload_into(st.d_t2, t2, st.ctx.stream);
  const auto t_k0 = Impl::Clock::now();

  auto d_df_s = make_zero_buf(ov, st.ctx.stream);
  auto d_df_d = make_zero_buf(oovv_sz, st.ctx.stream);
  StreamSyncOnUnwind dev_sync_guard(st.ctx.stream);
  st.d_arena.ensure_capacity(base_arena);
  st.peak_forward_bytes =
      std::max(st.peak_forward_bytes,
               st.base_allocated_bytes() + (d_df_s.size() + d_df_d.size()) * sizeof(double));

  for (std::size_t q = 0; q < n_aux; ++q) {
    core_aot::df_rccsd_virtual_primal_Inputs vin{};
    vin.bov = st.d_b_ov.data() + q * ov;
    vin.bvv = st.d_b_vv.data() + q * vv;
    vin.t1 = st.d_t1.data();
    vin.t2 = st.d_t2.data();
    const auto vout = core_aot::run_df_rccsd_virtual_primal_cuda(
        o, v, vin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(), st.ctx.stream,
        st.ctx.d_nonfinite.data());
    launch_axpy(d_df_s.data(), vout.df_virtual_singles, ov, st.ctx.stream);
    launch_axpy(d_df_d.data(), vout.df_virtual_doubles, oovv_sz, st.ctx.stream);
  }
  const std::size_t virt_work = n_aux * core_aot::df_rccsd_virtual_primal_contraction_work(o, v);
  work_acc += virt_work;

  core_aot::df_rccsd_core_primal_Inputs cin{};
  cin.df_virtual_doubles = d_df_d.data();
  cin.df_virtual_singles = d_df_s.data();
  cin.foo = st.d_foo.data();
  cin.fov = st.d_fov.data();
  cin.fvv = st.d_fvv.data();
  cin.oooo = st.d_oooo.data();
  cin.oovv = st.d_oovv.data();
  cin.ovoo = st.d_ovoo.data();
  cin.ovov = st.d_ovov.data();
  cin.ovvo = st.d_ovvo.data();
  cin.t1 = st.d_t1.data();
  cin.t2 = st.d_t2.data();
  const auto cout = core_aot::run_df_rccsd_core_primal_cuda(
      o, v, cin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(), st.ctx.stream,
      st.ctx.d_nonfinite.data());
  const std::size_t core_work = core_aot::df_rccsd_core_primal_contraction_work(o, v);
  work_acc += core_work;
  const auto t_d2h0 = Impl::Clock::now();

  r1_out.assign(ov, 0.0);
  r2_out.assign(oovv_sz, 0.0);
  std::vector<double> e_host(1, 0.0);
  StreamSyncOnUnwind sync_guard(st.ctx.stream);
  download_into(e_host, cout.correlation_energy, st.ctx.stream);
  download_into(r1_out, cout.singles_residual, st.ctx.stream);
  download_into(r2_out, cout.doubles_residual, st.ctx.stream);
  const auto t_sync0 = Impl::Clock::now();
  st.ctx.sync_and_check_finite("RhfCcsdCudaEngine::eval_residuals");
  sync_guard.dismiss();
  dev_sync_guard.dismiss();
  entry_sync_guard.dismiss();
  const auto t_sync1 = Impl::Clock::now();
  e_conv_out = e_host[0];

  ++st.fwd_tel.batches;
  st.fwd_tel.kernels += 3 * n_aux + 1;
  st.fwd_tel.flops += virt_work + core_work;
  st.fwd_tel.h2d_bytes += (t1.size() + t2.size()) * sizeof(double);
  st.fwd_tel.d2h_bytes += (1 + ov + oovv_sz) * sizeof(double);
  ++st.fwd_tel.sync_count;
  st.fwd_tel.h2d_sec += Impl::elapsed_sec(t_h2d0, t_k0);
  st.fwd_tel.kernel_sec += Impl::elapsed_sec(t_k0, t_d2h0);
  st.fwd_tel.d2h_sec += Impl::elapsed_sec(t_d2h0, t_sync0);
  st.fwd_tel.sync_sec += Impl::elapsed_sec(t_sync0, t_sync1);
}

void RhfCcsdCudaEngine::eval_residual_vjp(
    std::span<const double> t1, std::span<const double> t2, double bar_energy,
    std::span<const double> bar_r1, std::span<const double> bar_r2, std::span<double> bar_t1_out,
    std::span<double> bar_t2_out, MolecularF12RiCotangents* cot_out,
    const std::vector<std::size_t>& active_occ, std::size_t n_occ_full, std::size_t n_mo_full,
    std::size_t n_ri, const tensor::CpuLinalgPlan& plan, std::size_t& work_acc) {
  (void)plan;
  namespace core_aot = generativeqc::cc::df_rccsd_core_aot;
  auto& st = *impl_;
  const std::size_t o = st.o, v = st.v, n_aux = st.n_aux;
  const std::size_t oo = o * o, ov = o * v, vv = v * v, oovv_sz = oo * vv;

  const bool has_bar_r =
      std::any_of(bar_r1.begin(), bar_r1.end(), [](double x) { return x != 0.0; }) ||
      std::any_of(bar_r2.begin(), bar_r2.end(), [](double x) { return x != 0.0; });

  const char* vjp_phase = "RHF CCSD VJP";
  std::size_t extra_vjp = checked_add_elems(ov, oovv_sz, vjp_phase);
  if (cot_out != nullptr) {
    extra_vjp = checked_add_elems(extra_vjp, checked_mul_elems(n_aux, oo, vjp_phase), vjp_phase);
    extra_vjp = checked_add_elems(extra_vjp, checked_mul_elems(n_aux, ov, vjp_phase), vjp_phase);
    extra_vjp = checked_add_elems(extra_vjp, checked_mul_elems(n_aux, vv, vjp_phase), vjp_phase);
    if (n_aux > 0) {
      extra_vjp = checked_add_elems(extra_vjp, checked_mul_elems(ov, ov, vjp_phase), vjp_phase);
      extra_vjp = checked_add_elems(extra_vjp, checked_mul_elems(n_aux, ov, vjp_phase), vjp_phase);
    }
  }
  std::size_t need_arena = core_aot::df_rccsd_core_rhs_arena_elements(o, v);
  if (has_bar_r) {
    need_arena = std::max(need_arena, core_aot::df_rccsd_core_transpose_arena_elements(o, v));
    need_arena =
        std::max(need_arena, core_aot::df_rccsd_virtual_amplitude_vjp_arena_elements(o, v));
  }
  if (cot_out != nullptr) {
    need_arena = std::max({
        need_arena,
        core_aot::df_rccsd_core_parameter_foo_arena_elements(o, v),
        core_aot::df_rccsd_core_parameter_fov_arena_elements(o, v),
        core_aot::df_rccsd_core_parameter_fvv_arena_elements(o, v),
        core_aot::df_rccsd_core_parameter_ovov_arena_elements(o, v),
        core_aot::df_rccsd_core_parameter_ovvo_arena_elements(o, v),
        core_aot::df_rccsd_core_parameter_oovv_arena_elements(o, v),
        core_aot::df_rccsd_core_parameter_ovoo_arena_elements(o, v),
        core_aot::df_rccsd_core_parameter_oooo_arena_elements(o, v),
        core_aot::df_rccsd_virtual_factor_vjp_arena_elements(o, v),
    });
  }
  if (st.device_memory_budget_bytes > 0 && st.d_arena.size() > need_arena) {
    st.d_arena = {};
  }
  st.check_budget(extra_vjp, t1.size(), t2.size(), bar_r1.size(), bar_r2.size(), need_arena,
                  vjp_phase);

  const std::size_t work_start = work_acc;
  std::size_t rev_kernels = 0;
  const auto t_rh2d0 = Impl::Clock::now();
  StreamSyncOnUnwind entry_sync_guard(st.ctx.stream);
  upload_into(st.d_t1, t1, st.ctx.stream);
  upload_into(st.d_t2, t2, st.ctx.stream);
  upload_into(st.d_bar_r1, bar_r1, st.ctx.stream);
  upload_into(st.d_bar_r2, bar_r2, st.ctx.stream);
  check_cuda(cudaMemcpyAsync(st.d_bar_e.data(), &bar_energy, sizeof(double), cudaMemcpyHostToDevice,
                             st.ctx.stream),
             "cudaMemcpyAsync bar_energy");
  const auto t_rk0 = Impl::Clock::now();
  st.rev_tel.h2d_bytes +=
      (t1.size() + t2.size() + bar_r1.size() + bar_r2.size() + 1) * sizeof(double);
  st.rev_tel.h2d_sec += Impl::elapsed_sec(t_rh2d0, t_rk0);

  auto d_bt1 = make_zero_buf(ov, st.ctx.stream);
  auto d_bt2 = make_zero_buf(oovv_sz, st.ctx.stream);
  StreamSyncOnUnwind amp_dev_guard(st.ctx.stream);
  st.d_arena.ensure_capacity(need_arena);
  st.peak_reverse_bytes =
      std::max(st.peak_reverse_bytes,
               st.base_allocated_bytes() + (d_bt1.size() + d_bt2.size()) * sizeof(double));

  if (bar_energy != 0.0) {
    core_aot::df_rccsd_core_rhs_Inputs rin{};
    rin.bar_correlation_energy = st.d_bar_e.data();
    rin.fov = st.d_fov.data();
    rin.ovov = st.d_ovov.data();
    rin.t1 = st.d_t1.data();
    const auto rout = core_aot::run_df_rccsd_core_rhs_cuda(
        o, v, rin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(), st.ctx.stream,
        st.ctx.d_nonfinite.data());
    work_acc += core_aot::df_rccsd_core_rhs_contraction_work(o, v);
    launch_axpy(d_bt1.data(), rout.bar_t1, ov, st.ctx.stream);
    launch_axpy(d_bt2.data(), rout.bar_t2, oovv_sz, st.ctx.stream);
    rev_kernels += 3;
  }

  if (has_bar_r) {
    core_aot::df_rccsd_core_transpose_Inputs tin{};
    tin.bar_doubles_residual = st.d_bar_r2.data();
    tin.bar_singles_residual = st.d_bar_r1.data();
    tin.foo = st.d_foo.data();
    tin.fov = st.d_fov.data();
    tin.fvv = st.d_fvv.data();
    tin.oooo = st.d_oooo.data();
    tin.oovv = st.d_oovv.data();
    tin.ovoo = st.d_ovoo.data();
    tin.ovov = st.d_ovov.data();
    tin.ovvo = st.d_ovvo.data();
    tin.t1 = st.d_t1.data();
    tin.t2 = st.d_t2.data();
    const auto tout = core_aot::run_df_rccsd_core_transpose_cuda(
        o, v, tin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(), st.ctx.stream,
        st.ctx.d_nonfinite.data());
    work_acc += core_aot::df_rccsd_core_transpose_contraction_work(o, v);
    launch_axpy(d_bt1.data(), tout.bar_t1, ov, st.ctx.stream);
    launch_axpy(d_bt2.data(), tout.bar_t2, oovv_sz, st.ctx.stream);

    for (std::size_t q = 0; q < n_aux; ++q) {
      core_aot::df_rccsd_virtual_amplitude_vjp_Inputs din{};
      din.bar_df_virtual_doubles = st.d_bar_r2.data();
      din.bar_df_virtual_singles = st.d_bar_r1.data();
      din.bov = st.d_b_ov.data() + q * ov;
      din.bvv = st.d_b_vv.data() + q * vv;
      din.t1 = st.d_t1.data();
      din.t2 = st.d_t2.data();
      const auto dout = core_aot::run_df_rccsd_virtual_amplitude_vjp_cuda(
          o, v, din, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(), st.ctx.stream,
          st.ctx.d_nonfinite.data());
      launch_axpy(d_bt1.data(), dout.bar_t1, ov, st.ctx.stream);
      launch_axpy(d_bt2.data(), dout.bar_t2, oovv_sz, st.ctx.stream);
    }
    work_acc += n_aux * core_aot::df_rccsd_virtual_amplitude_vjp_contraction_work(o, v);
    rev_kernels += 3 + 3 * n_aux;
  }

  const auto t_rd2h0 = Impl::Clock::now();
  download_into(bar_t1_out, d_bt1.data(), st.ctx.stream);
  download_into(bar_t2_out, d_bt2.data(), st.ctx.stream);
  const auto t_rd2h1 = Impl::Clock::now();
  st.rev_tel.kernel_sec += Impl::elapsed_sec(t_rk0, t_rd2h0);
  st.rev_tel.d2h_bytes += (bar_t1_out.size() + bar_t2_out.size()) * sizeof(double);
  st.rev_tel.d2h_sec += Impl::elapsed_sec(t_rd2h0, t_rd2h1);

  if (cot_out == nullptr) {
    const auto t_rs0 = Impl::Clock::now();
    st.ctx.sync_and_check_finite("RhfCcsdCudaEngine::eval_residual_vjp(amp)");
    amp_dev_guard.dismiss();
    entry_sync_guard.dismiss();
    const auto t_rs1 = Impl::Clock::now();
    ++st.rev_tel.batches;
    st.rev_tel.kernels += rev_kernels;
    st.rev_tel.flops += (work_acc - work_start);
    ++st.rev_tel.sync_count;
    st.rev_tel.sync_sec += Impl::elapsed_sec(t_rs0, t_rs1);
    return;
  }

  const auto t_pk0 = Impl::Clock::now();
  // One-shot parameter cotangent pullback on GPU (Fock + all retained 2e + DF virtual factor VJP).
  std::vector<double> h_foo(oo, 0.0), h_fov(ov, 0.0), h_fvv(vv, 0.0);
  std::vector<double> h_ovov(ov * ov, 0.0), h_ovvo(ov * ov, 0.0);
  std::vector<double> h_oovv(oo * vv, 0.0), h_ovoo(ov * oo, 0.0), h_oooo(oo * oo, 0.0);
  std::vector<double> bar_b_oo, bar_b_ov, bar_b_vv;
  // Synchronize st.ctx.stream before unwinding destroys host D2H buffers.
  StreamSyncOnUnwind param_sync_guard(st.ctx.stream);
  auto d_bar_b_oo = make_zero_buf(n_aux * oo, st.ctx.stream);
  auto d_bar_b_ov = make_zero_buf(n_aux * ov, st.ctx.stream);
  auto d_bar_b_vv = make_zero_buf(n_aux * vv, st.ctx.stream);
  StreamSyncOnUnwind param_dev_guard(st.ctx.stream);
  st.peak_reverse_bytes =
      std::max(st.peak_reverse_bytes,
               st.base_allocated_bytes() + (d_bt1.size() + d_bt2.size() + d_bar_b_oo.size() +
                                            d_bar_b_ov.size() + d_bar_b_vv.size()) *
                                               sizeof(double));

  if (has_bar_r) {
    core_aot::df_rccsd_core_parameter_foo_Inputs in{};
    in.bar_doubles_residual = st.d_bar_r2.data();
    in.bar_singles_residual = st.d_bar_r1.data();
    in.t1 = st.d_t1.data();
    in.t2 = st.d_t2.data();
    const auto out = core_aot::run_df_rccsd_core_parameter_foo_cuda(
        o, v, in, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(), st.ctx.stream,
        st.ctx.d_nonfinite.data());
    work_acc += core_aot::df_rccsd_core_parameter_foo_contraction_work(o, v);
    download_into(h_foo, out.bar_foo, st.ctx.stream);
  }
  {
    core_aot::df_rccsd_core_parameter_fov_Inputs in{};
    in.bar_correlation_energy = st.d_bar_e.data();
    in.bar_doubles_residual = st.d_bar_r2.data();
    in.bar_singles_residual = st.d_bar_r1.data();
    in.t1 = st.d_t1.data();
    in.t2 = st.d_t2.data();
    const auto out = core_aot::run_df_rccsd_core_parameter_fov_cuda(
        o, v, in, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(), st.ctx.stream,
        st.ctx.d_nonfinite.data());
    work_acc += core_aot::df_rccsd_core_parameter_fov_contraction_work(o, v);
    download_into(h_fov, out.bar_fov, st.ctx.stream);
  }
  if (has_bar_r) {
    core_aot::df_rccsd_core_parameter_fvv_Inputs in{};
    in.bar_doubles_residual = st.d_bar_r2.data();
    in.bar_singles_residual = st.d_bar_r1.data();
    in.t1 = st.d_t1.data();
    in.t2 = st.d_t2.data();
    const auto out = core_aot::run_df_rccsd_core_parameter_fvv_cuda(
        o, v, in, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(), st.ctx.stream,
        st.ctx.d_nonfinite.data());
    work_acc += core_aot::df_rccsd_core_parameter_fvv_contraction_work(o, v);
    download_into(h_fvv, out.bar_fvv, st.ctx.stream);
  }
  {
    core_aot::df_rccsd_core_parameter_ovov_Inputs in{};
    in.bar_correlation_energy = st.d_bar_e.data();
    in.bar_doubles_residual = st.d_bar_r2.data();
    in.bar_singles_residual = st.d_bar_r1.data();
    in.t1 = st.d_t1.data();
    in.t2 = st.d_t2.data();
    const auto out = core_aot::run_df_rccsd_core_parameter_ovov_cuda(
        o, v, in, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(), st.ctx.stream,
        st.ctx.d_nonfinite.data());
    work_acc += core_aot::df_rccsd_core_parameter_ovov_contraction_work(o, v);
    download_into(h_ovov, out.bar_ovov, st.ctx.stream);
  }
  if (has_bar_r) {
    core_aot::df_rccsd_core_parameter_ovvo_Inputs in{};
    in.bar_doubles_residual = st.d_bar_r2.data();
    in.bar_singles_residual = st.d_bar_r1.data();
    in.t1 = st.d_t1.data();
    in.t2 = st.d_t2.data();
    const auto out = core_aot::run_df_rccsd_core_parameter_ovvo_cuda(
        o, v, in, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(), st.ctx.stream,
        st.ctx.d_nonfinite.data());
    work_acc += core_aot::df_rccsd_core_parameter_ovvo_contraction_work(o, v);
    download_into(h_ovvo, out.bar_ovvo, st.ctx.stream);

    if (n_aux > 0) {
      const double one = 1.0;
      {
        core_aot::df_rccsd_core_parameter_oovv_Inputs oin{};
        oin.bar_doubles_residual = st.d_bar_r2.data();
        oin.bar_singles_residual = st.d_bar_r1.data();
        oin.t1 = st.d_t1.data();
        oin.t2 = st.d_t2.data();
        const auto oout = core_aot::run_df_rccsd_core_parameter_oovv_cuda(
            o, v, oin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc += core_aot::df_rccsd_core_parameter_oovv_contraction_work(o, v);
        // Row-major: bar_b_oo[n_aux, oo] += b_vv[n_aux, vv] * bar_oovv[oo, vv]^T
        // Col-major: C[oo, n_aux] += bar_oovv_cm^T[oo, vv] * b_vv_cm[vv, n_aux]
        cc_col_gemm(st.ctx.blas_ctx.handle(), true, false, static_cast<int>(oo),
                    static_cast<int>(n_aux), static_cast<int>(vv), one, oout.bar_oovv,
                    static_cast<int>(vv), st.d_b_vv.data(), static_cast<int>(vv), one,
                    d_bar_b_oo.data(), static_cast<int>(oo), "cc_col_gemm bar_b_oo from oovv");
        // Row-major: bar_b_vv[n_aux, vv] += b_oo[n_aux, oo] * bar_oovv[oo, vv]
        // Col-major: C[vv, n_aux] += bar_oovv_cm[vv, oo] * b_oo_cm[oo, n_aux]
        cc_col_gemm(st.ctx.blas_ctx.handle(), false, false, static_cast<int>(vv),
                    static_cast<int>(n_aux), static_cast<int>(oo), one, oout.bar_oovv,
                    static_cast<int>(vv), st.d_b_oo.data(), static_cast<int>(oo), one,
                    d_bar_b_vv.data(), static_cast<int>(vv), "cc_col_gemm bar_b_vv from oovv");
      }
      {
        core_aot::df_rccsd_core_parameter_ovoo_Inputs oin{};
        oin.bar_doubles_residual = st.d_bar_r2.data();
        oin.bar_singles_residual = st.d_bar_r1.data();
        oin.t1 = st.d_t1.data();
        oin.t2 = st.d_t2.data();
        const auto oout = core_aot::run_df_rccsd_core_parameter_ovoo_cuda(
            o, v, oin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc += core_aot::df_rccsd_core_parameter_ovoo_contraction_work(o, v);
        // Row-major: bar_b_ov[n_aux, ov] += b_oo[n_aux, oo] * bar_ovoo[ov, oo]^T
        cc_col_gemm(st.ctx.blas_ctx.handle(), true, false, static_cast<int>(ov),
                    static_cast<int>(n_aux), static_cast<int>(oo), one, oout.bar_ovoo,
                    static_cast<int>(oo), st.d_b_oo.data(), static_cast<int>(oo), one,
                    d_bar_b_ov.data(), static_cast<int>(ov), "cc_col_gemm bar_b_ov from ovoo");
        // Row-major: bar_b_oo[n_aux, oo] += b_ov[n_aux, ov] * bar_ovoo[ov, oo]
        cc_col_gemm(st.ctx.blas_ctx.handle(), false, false, static_cast<int>(oo),
                    static_cast<int>(n_aux), static_cast<int>(ov), one, oout.bar_ovoo,
                    static_cast<int>(oo), st.d_b_ov.data(), static_cast<int>(ov), one,
                    d_bar_b_oo.data(), static_cast<int>(oo), "cc_col_gemm bar_b_oo from ovoo");
      }
      {
        core_aot::df_rccsd_core_parameter_oooo_Inputs oin{};
        oin.bar_doubles_residual = st.d_bar_r2.data();
        oin.t1 = st.d_t1.data();
        oin.t2 = st.d_t2.data();
        const auto oout = core_aot::run_df_rccsd_core_parameter_oooo_cuda(
            o, v, oin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc += core_aot::df_rccsd_core_parameter_oooo_contraction_work(o, v);
        // Row-major: bar_b_oo += b_oo * (bar_oooo + bar_oooo^T)
        cc_col_gemm(st.ctx.blas_ctx.handle(), false, false, static_cast<int>(oo),
                    static_cast<int>(n_aux), static_cast<int>(oo), one, oout.bar_oooo,
                    static_cast<int>(oo), st.d_b_oo.data(), static_cast<int>(oo), one,
                    d_bar_b_oo.data(), static_cast<int>(oo), "cc_col_gemm bar_b_oo from oooo N");
        cc_col_gemm(st.ctx.blas_ctx.handle(), true, false, static_cast<int>(oo),
                    static_cast<int>(n_aux), static_cast<int>(oo), one, oout.bar_oooo,
                    static_cast<int>(oo), st.d_b_oo.data(), static_cast<int>(oo), one,
                    d_bar_b_oo.data(), static_cast<int>(oo), "cc_col_gemm bar_b_oo from oooo T");
      }
      for (std::size_t q = 0; q < n_aux; ++q) {
        core_aot::df_rccsd_virtual_factor_vjp_Inputs din{};
        din.bar_df_virtual_doubles = st.d_bar_r2.data();
        din.bar_df_virtual_singles = st.d_bar_r1.data();
        din.bov = st.d_b_ov.data() + q * ov;
        din.bvv = st.d_b_vv.data() + q * vv;
        din.t1 = st.d_t1.data();
        din.t2 = st.d_t2.data();
        const auto dout = core_aot::run_df_rccsd_virtual_factor_vjp_cuda(
            o, v, din, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        launch_axpy(d_bar_b_ov.data() + q * ov, dout.bar_bov, ov, st.ctx.stream);
        launch_axpy(d_bar_b_vv.data() + q * vv, dout.bar_bvv, vv, st.ctx.stream);
      }
      work_acc += n_aux * core_aot::df_rccsd_virtual_factor_vjp_contraction_work(o, v);
    }
  }

  const auto t_pd2h0 = Impl::Clock::now();
  bar_b_oo.assign(n_aux * oo, 0.0);
  bar_b_ov.assign(n_aux * ov, 0.0);
  bar_b_vv.assign(n_aux * vv, 0.0);
  download_into(bar_b_oo, d_bar_b_oo.data(), st.ctx.stream);
  download_into(bar_b_ov, d_bar_b_ov.data(), st.ctx.stream);
  download_into(bar_b_vv, d_bar_b_vv.data(), st.ctx.stream);
  const auto t_ps0 = Impl::Clock::now();
  st.ctx.sync_and_check_finite("RhfCcsdCudaEngine::eval_residual_vjp(param)");
  param_dev_guard.dismiss();
  param_sync_guard.dismiss();
  amp_dev_guard.dismiss();
  entry_sync_guard.dismiss();
  const auto t_ps1 = Impl::Clock::now();
  st.rev_tel.kernel_sec += Impl::elapsed_sec(t_pk0, t_pd2h0);
  st.rev_tel.d2h_sec += Impl::elapsed_sec(t_pd2h0, t_ps0);
  st.rev_tel.sync_sec += Impl::elapsed_sec(t_ps0, t_ps1);
  ++st.rev_tel.sync_count;
  const std::size_t param_d2h_elems =
      (has_bar_r ? (oo + vv + ov * ov) : 0) + ov + ov * ov + n_aux * (oo + ov + vv);
  st.rev_tel.d2h_bytes += param_d2h_elems * sizeof(double);
  rev_kernels += (has_bar_r ? (5 + (n_aux > 0 ? (8 + 3 * n_aux) : 0)) : 2);

  // Scatter Fock & ovov/ovvo cotangents into RI cotangent buffers.
  if (has_bar_r) {
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t j = 0; j < o; ++j)
        cot_out->bar_fock[active_occ[i] * n_ri + active_occ[j]] += h_foo[i * o + j];
    for (std::size_t a = 0; a < v; ++a)
      for (std::size_t b = 0; b < v; ++b)
        cot_out->bar_fock[(n_occ_full + a) * n_ri + (n_occ_full + b)] += h_fvv[a * v + b];
  }
  for (std::size_t i = 0; i < o; ++i)
    for (std::size_t a = 0; a < v; ++a) {
      const double val = h_fov[i * v + a];
      cot_out->bar_fock[active_occ[i] * n_ri + (n_occ_full + a)] += 0.5 * val;
      cot_out->bar_fock[(n_occ_full + a) * n_ri + active_occ[i]] += 0.5 * val;
    }

  if (n_aux > 0) {
    if (has_bar_r) {
      for (std::size_t i = 0; i < o; ++i)
        for (std::size_t a = 0; a < v; ++a)
          for (std::size_t b = 0; b < v; ++b)
            for (std::size_t j = 0; j < o; ++j)
              h_ovov[(i * v + a) * ov + (j * v + b)] += h_ovvo[((i * v + a) * v + b) * o + j];
    }
    std::vector<double> sym_ovov(ov * ov, 0.0);
    for (std::size_t p = 0; p < ov; ++p)
      for (std::size_t q = 0; q < ov; ++q)
        sym_ovov[p * ov + q] = h_ovov[p * ov + q] + h_ovov[q * ov + p];
    std::vector<double> bar_ov_add(n_aux * ov, 0.0);
    StreamSyncOnUnwind ovov_sync_guard(st.ctx.stream);
    const auto t_oh2d0 = Impl::Clock::now();
    auto d_sym_ovov = upload_span(sym_ovov, st.ctx.stream);
    auto d_bar_ov_add = make_zero_buf(n_aux * ov, st.ctx.stream);
    StreamSyncOnUnwind ovov_dev_guard(st.ctx.stream);
    const auto t_ok0 = Impl::Clock::now();
    st.peak_reverse_bytes =
        std::max(st.peak_reverse_bytes,
                 st.base_allocated_bytes() +
                     (d_bt1.size() + d_bt2.size() + d_bar_b_oo.size() + d_bar_b_ov.size() +
                      d_bar_b_vv.size() + d_sym_ovov.size() + d_bar_ov_add.size()) *
                         sizeof(double));
    const double one = 1.0, zero = 0.0;
    cc_col_gemm(st.ctx.blas_ctx.handle(), false, false, static_cast<int>(ov),
                static_cast<int>(n_aux), static_cast<int>(ov), one, d_sym_ovov.data(),
                static_cast<int>(ov), st.d_b_ov.data(), static_cast<int>(ov), zero,
                d_bar_ov_add.data(), static_cast<int>(ov), "cc_col_gemm bar_b_ov from sym_ovov");
    const auto t_od2h0 = Impl::Clock::now();
    download_into(bar_ov_add, d_bar_ov_add.data(), st.ctx.stream);
    const auto t_os0 = Impl::Clock::now();
    st.ctx.sync_and_check_finite("RhfCcsdCudaEngine::eval_residual_vjp(ovov)");
    ovov_dev_guard.dismiss();
    ovov_sync_guard.dismiss();
    const auto t_os1 = Impl::Clock::now();
    st.rev_tel.h2d_bytes += sym_ovov.size() * sizeof(double);
    st.rev_tel.d2h_bytes += bar_ov_add.size() * sizeof(double);
    st.rev_tel.h2d_sec += Impl::elapsed_sec(t_oh2d0, t_ok0);
    st.rev_tel.kernel_sec += Impl::elapsed_sec(t_ok0, t_od2h0);
    st.rev_tel.d2h_sec += Impl::elapsed_sec(t_od2h0, t_os0);
    st.rev_tel.sync_sec += Impl::elapsed_sec(t_os0, t_os1);
    ++st.rev_tel.sync_count;
    ++rev_kernels;
    st.rev_tel.flops += 2 * ov * ov * n_aux;
    for (std::size_t k = 0; k < bar_b_ov.size(); ++k) bar_b_ov[k] += bar_ov_add[k];
  }
  ++st.rev_tel.batches;
  st.rev_tel.kernels += rev_kernels;
  st.rev_tel.flops += (work_acc - work_start);

  for (std::size_t p = 0; p < n_aux; ++p) {
    double* dst = cot_out->bar_b_mo_corr.data() + p * n_mo_full * n_mo_full;
    for (std::size_t i = 0; i < o; ++i) {
      const std::size_t i_f = active_occ[i];
      for (std::size_t j = 0; j < o; ++j)
        dst[i_f * n_mo_full + active_occ[j]] += bar_b_oo[(p * o + i) * o + j];
      for (std::size_t a = 0; a < v; ++a)
        dst[i_f * n_mo_full + (n_occ_full + a)] += bar_b_ov[(p * o + i) * v + a];
    }
    for (std::size_t a = 0; a < v; ++a)
      for (std::size_t b = 0; b < v; ++b)
        dst[(n_occ_full + a) * n_mo_full + (n_occ_full + b)] += bar_b_vv[(p * v + a) * v + b];
  }
}

void RhfCcsdCudaEngine::eval_triples_primal(
    std::span<const double> eps_occ, std::span<const double> eps_vir, std::span<const double> t1,
    std::span<const double> t2, std::span<const double> ovov_oo, std::span<const double> vo_oov,
    std::vector<double>& e_t_occ_out, double& e_total_out, std::size_t& work_acc) {
  namespace t_aot = generativeqc::cc::rhf_triples_cuda_aot;
  auto& st = *impl_;
  const std::size_t o = st.o, v = st.v, n_aux = st.n_aux;
  const std::size_t ov = o * v, vv = v * v, vvv = vv * v;
  e_t_occ_out.assign(o, 0.0);
  e_total_out = 0.0;
  if (o == 0 || v == 0) return;

  const double min_ev =
      min_finite_val(eps_vir, "singular or non-finite virtual triples energy denominator");
  std::vector<double> e_ijk_host;
  e_ijk_host.reserve((o * (o + 1) * (o + 2)) / 6);
  for (std::size_t i = 0; i < o; ++i)
    for (std::size_t j = i; j < o; ++j)
      for (std::size_t k = j; k < o; ++k) {
        const double e_ijk = eps_occ[i] + eps_occ[j] + eps_occ[k];
        check_denom_3d_fast(e_ijk, eps_vir, eps_vir, eps_vir, min_ev, min_ev, min_ev,
                            "singular or non-finite virtual triples energy denominator");
        e_ijk_host.push_back(e_ijk);
      }

  const char* primal_phase = "RHF (T) primal";
  const std::size_t primal_arena = t_aot::rhf_triple_primal_arena_elements(o, v);
  std::size_t extra_primal = 0;
  for (std::size_t sz : {eps_vir.size(), ovov_oo.size(), vo_oov.size(), e_ijk_host.size(),
                         std::size_t{1}, o, checked_mul_elems(3, vvv, primal_phase)}) {
    extra_primal = checked_add_elems(extra_primal, sz, primal_phase);
  }
  if (st.device_memory_budget_bytes > 0 && st.d_arena.size() > primal_arena) {
    st.d_arena = {};
  }
  st.check_budget(extra_primal, t1.size(), t2.size(), 0, 0, primal_arena, primal_phase);

  StreamSyncOnUnwind entry_sync_guard(st.ctx.stream);
  upload_into(st.d_t1, t1, st.ctx.stream);
  upload_into(st.d_t2, t2, st.ctx.stream);
  const auto d_eps_v = upload_span(eps_vir, st.ctx.stream);
  const auto d_ovov_oo = upload_span(ovov_oo, st.ctx.stream);
  const auto d_vo_oov = upload_span(vo_oov, st.ctx.stream);
  const auto d_e_ijk = upload_span(e_ijk_host, st.ctx.stream);
  auto d_e_tot = make_zero_buf(1, st.ctx.stream);
  auto d_e_occ = make_zero_buf(o, st.ctx.stream);

  // Only 3 per-occupied O(V^3) slabs on GPU (ZERO O(OV^3) allocation!).
  CcDeviceBuffer<double> d_v_i(vvv), d_v_j(vvv), d_v_k(vvv);
  StreamSyncOnUnwind dev_sync_guard(st.ctx.stream);
  st.d_arena.ensure_capacity(primal_arena);
  st.peak_forward_bytes =
      std::max(st.peak_forward_bytes,
               st.base_allocated_bytes() +
                   (d_eps_v.size() + d_ovov_oo.size() + d_vo_oov.size() + d_e_ijk.size() +
                    d_e_tot.size() + d_e_occ.size() + d_v_i.size() + d_v_j.size() + d_v_k.size()) *
                       sizeof(double));
  const std::size_t work_per_triple = t_aot::rhf_triple_primal_contraction_work(o, v);

  const double one = 1.0, zero = 0.0;
  auto build_slab_gpu = [&](std::size_t occ_idx, double* d_v_dst) {
    cc_col_gemm(st.ctx.blas_ctx.handle(), false, true, static_cast<int>(vv), static_cast<int>(v),
                static_cast<int>(n_aux), one, st.d_b_vv.data(), static_cast<int>(vv),
                st.d_b_ov.data() + occ_idx * v, static_cast<int>(ov), zero, d_v_dst,
                static_cast<int>(vv), "cc_col_gemm rhf triples v_slab");
  };

  std::size_t tri_idx = 0;
  for (std::size_t i = 0; i < o; ++i) {
    build_slab_gpu(i, d_v_i.data());
    for (std::size_t j = i; j < o; ++j) {
      if (j != i) build_slab_gpu(j, d_v_j.data());
      const double* d_vj = (j == i) ? d_v_i.data() : d_v_j.data();
      for (std::size_t k = j; k < o; ++k) {
        if (k != j) build_slab_gpu(k, d_v_k.data());
        const double* d_vk = (k == j) ? d_vj : d_v_k.data();
        const double mult = (i == j && j == k) ? 1.0 : ((i == j || j == k) ? 3.0 : 6.0);
        t_aot::rhf_triple_primal_Inputs tin{};
        tin.e_ijk = d_e_ijk.data() + tri_idx++;
        tin.eps_v = d_eps_v.data();
        tin.ovov_ij = d_ovov_oo.data() + (i * o + j) * vv;
        tin.ovov_ik = d_ovov_oo.data() + (i * o + k) * vv;
        tin.ovov_jk = d_ovov_oo.data() + (j * o + k) * vv;
        tin.t1_i = st.d_t1.data() + i * v;
        tin.t1_j = st.d_t1.data() + j * v;
        tin.t1_k = st.d_t1.data() + k * v;
        tin.t2_i = st.d_t2.data() + i * o * vv;
        tin.t2_j = st.d_t2.data() + j * o * vv;
        tin.t2_k = st.d_t2.data() + k * o * vv;
        tin.t2_ij = st.d_t2.data() + (i * o + j) * vv;
        tin.t2_ik = st.d_t2.data() + (i * o + k) * vv;
        tin.t2_ji = st.d_t2.data() + (j * o + i) * vv;
        tin.t2_jk = st.d_t2.data() + (j * o + k) * vv;
        tin.t2_ki = st.d_t2.data() + (k * o + i) * vv;
        tin.t2_kj = st.d_t2.data() + (k * o + j) * vv;
        tin.v_i = d_v_i.data();
        tin.v_j = d_vj;
        tin.v_k = d_vk;
        tin.vo_ij = d_vo_oov.data() + (i * o + j) * ov;
        tin.vo_ik = d_vo_oov.data() + (i * o + k) * ov;
        tin.vo_ji = d_vo_oov.data() + (j * o + i) * ov;
        tin.vo_jk = d_vo_oov.data() + (j * o + k) * ov;
        tin.vo_ki = d_vo_oov.data() + (k * o + i) * ov;
        tin.vo_kj = d_vo_oov.data() + (k * o + j) * ov;
        const auto tout = t_aot::run_rhf_triple_primal_cuda(
            o, v, tin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        k_cc_accum_triple_energy<<<1, 1, 0, st.ctx.stream>>>(tout.e_triple, mult, i, j, k,
                                                             d_e_tot.data(), d_e_occ.data());
        work_acc += work_per_triple;
      }
    }
  }

  std::vector<double> e_tot_h(1, 0.0);
  StreamSyncOnUnwind sync_guard(st.ctx.stream);
  download_into(e_tot_h, d_e_tot.data(), st.ctx.stream);
  download_into(e_t_occ_out, d_e_occ.data(), st.ctx.stream);
  st.ctx.sync_and_check_finite("RhfCcsdCudaEngine::eval_triples_primal");
  sync_guard.dismiss();
  dev_sync_guard.dismiss();
  entry_sync_guard.dismiss();
  e_total_out = e_tot_h[0];
}

void RhfCcsdCudaEngine::eval_triples_vjp(
    std::span<const double> eps_occ, std::span<const double> eps_vir, std::span<const double> t1,
    std::span<const double> t2, std::span<const double> ovov_oo, std::span<const double> vo_oov,
    std::span<const double> w_occ, const std::vector<std::size_t>& active_occ,
    std::size_t n_occ_full, std::size_t n_ri, std::vector<double>& grad_t1_t,
    std::vector<double>& grad_t2_t, std::vector<double>& bar_ovov_oo,
    std::vector<double>& bar_vo_oov, std::vector<double>& bar_b_ov_t,
    std::vector<double>& bar_b_vv_t, std::vector<double>& bar_fock_ri, std::size_t& work_acc) {
  namespace t_aot = generativeqc::cc::rhf_triples_cuda_aot;
  auto& st = *impl_;
  const std::size_t o = st.o, v = st.v, n_aux = st.n_aux;
  const std::size_t oo = o * o, ov = o * v, vv = v * v, vvv = vv * v;
  if (o == 0 || v == 0) return;

  std::vector<double> e_ijk_host, bar_e_host;
  const std::size_t n_tri = (o * (o + 1) * (o + 2)) / 6;
  e_ijk_host.reserve(n_tri);
  bar_e_host.reserve(n_tri);
  for (std::size_t i = 0; i < o; ++i)
    for (std::size_t j = i; j < o; ++j)
      for (std::size_t k = j; k < o; ++k) {
        const double mult = (i == j && j == k) ? 1.0 : ((i == j || j == k) ? 3.0 : 6.0);
        const double w_ijk = w_occ.empty() ? 1.0 : ((w_occ[i] + w_occ[j] + w_occ[k]) / 3.0);
        e_ijk_host.push_back(eps_occ[i] + eps_occ[j] + eps_occ[k]);
        bar_e_host.push_back(mult * w_ijk);
      }

  const char* vjp_tri_phase = "RHF (T) VJP";
  const std::size_t vjp_arena = t_aot::rhf_triple_vjp_arena_elements(o, v);
  std::size_t extra_tri_vjp = 0;
  for (std::size_t sz :
       {eps_vir.size(), ovov_oo.size(), vo_oov.size(), e_ijk_host.size(), bar_e_host.size(), ov,
        checked_mul_elems(oo, vv, vjp_tri_phase), checked_mul_elems(oo, vv, vjp_tri_phase),
        checked_mul_elems(oo, ov, vjp_tri_phase), checked_mul_elems(n_aux, ov, vjp_tri_phase),
        checked_mul_elems(n_aux, vv, vjp_tri_phase), o, v,
        checked_mul_elems(6, vvv, vjp_tri_phase)}) {
    extra_tri_vjp = checked_add_elems(extra_tri_vjp, sz, vjp_tri_phase);
  }
  if (st.device_memory_budget_bytes > 0 && st.d_arena.size() > vjp_arena) {
    st.d_arena = {};
  }
  st.check_budget(extra_tri_vjp, t1.size(), t2.size(), 0, 0, vjp_arena, vjp_tri_phase);

  StreamSyncOnUnwind entry_sync_guard(st.ctx.stream);
  upload_into(st.d_t1, t1, st.ctx.stream);
  upload_into(st.d_t2, t2, st.ctx.stream);
  const auto d_eps_v = upload_span(eps_vir, st.ctx.stream);
  const auto d_ovov_oo = upload_span(ovov_oo, st.ctx.stream);
  const auto d_vo_oov = upload_span(vo_oov, st.ctx.stream);
  const auto d_e_ijk = upload_span(e_ijk_host, st.ctx.stream);
  const auto d_bar_e = upload_span(bar_e_host, st.ctx.stream);

  auto d_gt1 = make_zero_buf(ov, st.ctx.stream);
  auto d_gt2 = make_zero_buf(oo * vv, st.ctx.stream);
  auto d_bar_ovov = make_zero_buf(oo * vv, st.ctx.stream);
  auto d_bar_vo = make_zero_buf(oo * ov, st.ctx.stream);
  auto d_bar_b_ov = make_zero_buf(n_aux * ov, st.ctx.stream);
  auto d_bar_b_vv = make_zero_buf(n_aux * vv, st.ctx.stream);
  auto d_bar_eo = make_zero_buf(o, st.ctx.stream);
  auto d_bar_ev = make_zero_buf(v, st.ctx.stream);

  CcDeviceBuffer<double> d_v_i(vvv), d_v_j(vvv), d_v_k(vvv);
  CcDeviceBuffer<double> d_bv_i(vvv), d_bv_j(vvv), d_bv_k(vvv);
  StreamSyncOnUnwind dev_sync_guard(st.ctx.stream);
  st.d_arena.ensure_capacity(vjp_arena);
  st.peak_reverse_bytes = std::max(
      st.peak_reverse_bytes,
      st.base_allocated_bytes() +
          (d_eps_v.size() + d_ovov_oo.size() + d_vo_oov.size() + d_e_ijk.size() + d_bar_e.size() +
           d_gt1.size() + d_gt2.size() + d_bar_ovov.size() + d_bar_vo.size() + d_bar_b_ov.size() +
           d_bar_b_vv.size() + d_bar_eo.size() + d_bar_ev.size() + d_v_i.size() + d_v_j.size() +
           d_v_k.size() + d_bv_i.size() + d_bv_j.size() + d_bv_k.size()) *
              sizeof(double));
  const std::size_t vjp_work = t_aot::rhf_triple_vjp_contraction_work(o, v);

  const double one = 1.0, zero = 0.0;
  auto build_slab_gpu = [&](std::size_t occ_idx, double* d_v_dst) {
    cc_col_gemm(st.ctx.blas_ctx.handle(), false, true, static_cast<int>(vv), static_cast<int>(v),
                static_cast<int>(n_aux), one, st.d_b_vv.data(), static_cast<int>(vv),
                st.d_b_ov.data() + occ_idx * v, static_cast<int>(ov), zero, d_v_dst,
                static_cast<int>(vv), "cc_col_gemm rhf triples vjp v_slab");
  };
  auto pullback_slab_gpu = [&](std::size_t occ_idx, const double* d_bv) {
    if (n_aux == 0) return;
    cc_col_gemm(st.ctx.blas_ctx.handle(), true, false, static_cast<int>(v), static_cast<int>(n_aux),
                static_cast<int>(vv), one, d_bv, static_cast<int>(vv), st.d_b_vv.data(),
                static_cast<int>(vv), one, d_bar_b_ov.data() + occ_idx * v, static_cast<int>(ov),
                "cc_col_gemm rhf triples pullback bar_b_ov");
    cc_col_gemm(st.ctx.blas_ctx.handle(), false, false, static_cast<int>(vv),
                static_cast<int>(n_aux), static_cast<int>(v), one, d_bv, static_cast<int>(vv),
                st.d_b_ov.data() + occ_idx * v, static_cast<int>(ov), one, d_bar_b_vv.data(),
                static_cast<int>(vv), "cc_col_gemm rhf triples pullback bar_b_vv");
  };

  std::size_t tri_idx = 0;
  for (std::size_t i = 0; i < o; ++i) {
    build_slab_gpu(i, d_v_i.data());
    check_cuda(cudaMemsetAsync(d_bv_i.data(), 0, vvv * sizeof(double), st.ctx.stream),
               "zero d_bv_i");
    for (std::size_t j = i; j < o; ++j) {
      if (j != i) {
        build_slab_gpu(j, d_v_j.data());
        check_cuda(cudaMemsetAsync(d_bv_j.data(), 0, vvv * sizeof(double), st.ctx.stream),
                   "zero d_bv_j");
      }
      const double* d_vj = (j == i) ? d_v_i.data() : d_v_j.data();
      double* d_bvj = (j == i) ? d_bv_i.data() : d_bv_j.data();
      for (std::size_t k = j; k < o; ++k) {
        if (k != j) {
          build_slab_gpu(k, d_v_k.data());
          check_cuda(cudaMemsetAsync(d_bv_k.data(), 0, vvv * sizeof(double), st.ctx.stream),
                     "zero d_bv_k");
        }
        const double* d_vk = (k == j) ? d_vj : d_v_k.data();
        double* d_bvk = (k == j) ? d_bvj : d_bv_k.data();

        t_aot::rhf_triple_vjp_Inputs vin{};
        vin.bar_e_triple = d_bar_e.data() + tri_idx;
        vin.e_ijk = d_e_ijk.data() + tri_idx;
        ++tri_idx;
        vin.eps_v = d_eps_v.data();
        vin.ovov_ij = d_ovov_oo.data() + (i * o + j) * vv;
        vin.ovov_ik = d_ovov_oo.data() + (i * o + k) * vv;
        vin.ovov_jk = d_ovov_oo.data() + (j * o + k) * vv;
        vin.t1_i = st.d_t1.data() + i * v;
        vin.t1_j = st.d_t1.data() + j * v;
        vin.t1_k = st.d_t1.data() + k * v;
        vin.t2_i = st.d_t2.data() + i * o * vv;
        vin.t2_j = st.d_t2.data() + j * o * vv;
        vin.t2_k = st.d_t2.data() + k * o * vv;
        vin.t2_ij = st.d_t2.data() + (i * o + j) * vv;
        vin.t2_ik = st.d_t2.data() + (i * o + k) * vv;
        vin.t2_ji = st.d_t2.data() + (j * o + i) * vv;
        vin.t2_jk = st.d_t2.data() + (j * o + k) * vv;
        vin.t2_ki = st.d_t2.data() + (k * o + i) * vv;
        vin.t2_kj = st.d_t2.data() + (k * o + j) * vv;
        vin.v_i = d_v_i.data();
        vin.v_j = d_vj;
        vin.v_k = d_vk;
        vin.vo_ij = d_vo_oov.data() + (i * o + j) * ov;
        vin.vo_ik = d_vo_oov.data() + (i * o + k) * ov;
        vin.vo_ji = d_vo_oov.data() + (j * o + i) * ov;
        vin.vo_jk = d_vo_oov.data() + (j * o + k) * ov;
        vin.vo_ki = d_vo_oov.data() + (k * o + i) * ov;
        vin.vo_kj = d_vo_oov.data() + (k * o + j) * ov;

        const auto vout = t_aot::run_rhf_triple_vjp_cuda(
            o, v, vin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc += vjp_work;

        k_cc_accum_diag_o_triple<<<1, 1, 0, st.ctx.stream>>>(vout.bar_e_ijk, i, j, k,
                                                             d_bar_eo.data(), d_bar_eo.data());
        launch_axpy(d_bar_ev.data(), vout.bar_eps_v, v, st.ctx.stream);
        launch_axpy(d_bar_ovov.data() + (i * o + j) * vv, vout.bar_ovov_ij, vv, st.ctx.stream);
        launch_axpy(d_bar_ovov.data() + (i * o + k) * vv, vout.bar_ovov_ik, vv, st.ctx.stream);
        launch_axpy(d_bar_ovov.data() + (j * o + k) * vv, vout.bar_ovov_jk, vv, st.ctx.stream);
        launch_axpy(d_gt1.data() + i * v, vout.bar_t1_i, v, st.ctx.stream);
        launch_axpy(d_gt1.data() + j * v, vout.bar_t1_j, v, st.ctx.stream);
        launch_axpy(d_gt1.data() + k * v, vout.bar_t1_k, v, st.ctx.stream);
        launch_axpy(d_gt2.data() + i * o * vv, vout.bar_t2_i, o * vv, st.ctx.stream);
        launch_axpy(d_gt2.data() + j * o * vv, vout.bar_t2_j, o * vv, st.ctx.stream);
        launch_axpy(d_gt2.data() + k * o * vv, vout.bar_t2_k, o * vv, st.ctx.stream);
        launch_axpy(d_gt2.data() + (i * o + j) * vv, vout.bar_t2_ij, vv, st.ctx.stream);
        launch_axpy(d_gt2.data() + (i * o + k) * vv, vout.bar_t2_ik, vv, st.ctx.stream);
        launch_axpy(d_gt2.data() + (j * o + i) * vv, vout.bar_t2_ji, vv, st.ctx.stream);
        launch_axpy(d_gt2.data() + (j * o + k) * vv, vout.bar_t2_jk, vv, st.ctx.stream);
        launch_axpy(d_gt2.data() + (k * o + i) * vv, vout.bar_t2_ki, vv, st.ctx.stream);
        launch_axpy(d_gt2.data() + (k * o + j) * vv, vout.bar_t2_kj, vv, st.ctx.stream);
        launch_axpy(d_bv_i.data(), vout.bar_v_i, vvv, st.ctx.stream);
        launch_axpy(d_bvj, vout.bar_v_j, vvv, st.ctx.stream);
        launch_axpy(d_bvk, vout.bar_v_k, vvv, st.ctx.stream);
        launch_axpy(d_bar_vo.data() + (i * o + j) * ov, vout.bar_vo_ij, ov, st.ctx.stream);
        launch_axpy(d_bar_vo.data() + (i * o + k) * ov, vout.bar_vo_ik, ov, st.ctx.stream);
        launch_axpy(d_bar_vo.data() + (j * o + i) * ov, vout.bar_vo_ji, ov, st.ctx.stream);
        launch_axpy(d_bar_vo.data() + (j * o + k) * ov, vout.bar_vo_jk, ov, st.ctx.stream);
        launch_axpy(d_bar_vo.data() + (k * o + i) * ov, vout.bar_vo_ki, ov, st.ctx.stream);
        launch_axpy(d_bar_vo.data() + (k * o + j) * ov, vout.bar_vo_kj, ov, st.ctx.stream);
        if (k != j) pullback_slab_gpu(k, d_bv_k.data());
      }
      if (j != i) pullback_slab_gpu(j, d_bv_j.data());
    }
    pullback_slab_gpu(i, d_bv_i.data());
  }

  std::vector<double> h_gt1(ov, 0.0), h_gt2(oo * vv, 0.0);
  std::vector<double> h_bovov(oo * vv, 0.0), h_bvo(oo * ov, 0.0);
  std::vector<double> h_bbov(n_aux * ov, 0.0), h_bbvv(n_aux * vv, 0.0);
  std::vector<double> h_beo(o, 0.0), h_bev(v, 0.0);
  StreamSyncOnUnwind sync_guard(st.ctx.stream);
  download_into(h_gt1, d_gt1.data(), st.ctx.stream);
  download_into(h_gt2, d_gt2.data(), st.ctx.stream);
  download_into(h_bovov, d_bar_ovov.data(), st.ctx.stream);
  download_into(h_bvo, d_bar_vo.data(), st.ctx.stream);
  download_into(h_bbov, d_bar_b_ov.data(), st.ctx.stream);
  download_into(h_bbvv, d_bar_b_vv.data(), st.ctx.stream);
  download_into(h_beo, d_bar_eo.data(), st.ctx.stream);
  download_into(h_bev, d_bar_ev.data(), st.ctx.stream);
  st.ctx.sync_and_check_finite("RhfCcsdCudaEngine::eval_triples_vjp");
  sync_guard.dismiss();
  dev_sync_guard.dismiss();
  entry_sync_guard.dismiss();

  for (std::size_t k = 0; k < ov; ++k) grad_t1_t[k] += h_gt1[k];
  for (std::size_t k = 0; k < oo * vv; ++k) grad_t2_t[k] += h_gt2[k];
  for (std::size_t k = 0; k < oo * vv; ++k) bar_ovov_oo[k] += h_bovov[k];
  for (std::size_t k = 0; k < oo * ov; ++k) bar_vo_oov[k] += h_bvo[k];
  for (std::size_t k = 0; k < n_aux * ov; ++k) bar_b_ov_t[k] += h_bbov[k];
  for (std::size_t k = 0; k < n_aux * vv; ++k) bar_b_vv_t[k] += h_bbvv[k];
  for (std::size_t i = 0; i < o; ++i) bar_fock_ri[active_occ[i] * n_ri + active_occ[i]] += h_beo[i];
  for (std::size_t a = 0; a < v; ++a)
    bar_fock_ri[(n_occ_full + a) * n_ri + (n_occ_full + a)] += h_bev[a];
}

RhfMp2F12PairsCudaOutput eval_rhf_mp2_f12_pairs_cuda(
    int device_id, const PreparedMolecularF12State& state, std::span<const double> fock_ri,
    std::span<const double> exchange_ri, const std::vector<std::size_t>& active_occ,
    std::span<const double> w_f12_occ, bool need_primal_blocks, bool run_vjp,
    MolecularF12RiCotangents* vjp_cot_out, std::size_t device_memory_budget_bytes,
    std::size_t& work_acc) {
  namespace pair_aot = generativeqc::f12::mp2_pair_cuda_generated;
  const std::size_t n_occ = active_occ.size();
  const std::size_t n_occ_full = state.n_occ;
  const std::size_t n_vir = state.n_vir;
  const std::size_t n_cabs = state.n_cabs;
  const std::size_t n_ri = state.n_ri;
  const std::size_t n_aux = state.n_aux;
  const std::size_t vv = n_vir * n_vir;
  const std::size_t ri_sq = n_ri * n_ri;
  const std::size_t aux_sq = n_aux * n_aux;
  const std::size_t aux_occ_ri = n_aux * n_occ_full * n_ri;
  const bool run_primal = need_primal_blocks || !run_vjp;

  RhfMp2F12PairsCudaOutput out{};
  out.pair_energy.assign(n_occ * n_occ, 0.0);
  if (need_primal_blocks) {
    out.g.resize(n_occ * n_occ);
    out.inv_gap.resize(n_occ * n_occ);
    out.c_direct.resize(n_occ * n_occ);
    out.c_exchange.resize(n_occ * n_occ);
  }
  if (n_occ == 0) return out;

  std::size_t arena_elems = 0;
  if (run_primal) {
    arena_elems =
        std::max(pair_aot::mp2_f12_diag_arena_elements(n_occ_full, n_vir, n_cabs, n_aux),
                 pair_aot::mp2_f12_offdiag_arena_elements(n_occ_full, n_vir, n_cabs, n_aux));
  }
  if (run_vjp) {
    arena_elems = std::max(
        arena_elems,
        std::max(pair_aot::mp2_f12_diag_vjp_arena_elements(n_occ_full, n_vir, n_cabs, n_aux),
                 pair_aot::mp2_f12_offdiag_vjp_arena_elements(n_occ_full, n_vir, n_cabs, n_aux)));
  }

  // Enforce explicit caller device memory cap before allocating any device buffers.
  if (device_memory_budget_bytes > 0) {
    std::size_t req_elems =
        2 * ri_sq + 4 * aux_sq + 6 * n_occ * n_aux * n_ri + n_occ * n_occ_full + arena_elems;
    if (run_vjp) {
      req_elems += 2 * ri_sq + 6 * aux_occ_ri + 4 * aux_sq + n_occ * n_occ;
    }
    const std::size_t req_bytes = req_elems * sizeof(double);
    if (req_bytes > device_memory_budget_bytes) {
      throw generativeqc::Error(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                "CUDA RHF MP2-F12 pair device memory budget exceeded: required " +
                                    std::to_string(req_bytes) + " bytes > budget " +
                                    std::to_string(device_memory_budget_bytes) + " bytes");
    }
  }

  // Keep all host H2D staging buffers alive until ctx.sync_and_check_finite
  // completes; each occupied orbital gets a disjoint selector slice so async
  // H2D transfers never race against subsequent iterations overwriting `sel_h`.
  std::vector<double> sel_h(n_occ * n_occ_full, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    sel_h[i * n_occ_full + active_occ[i]] = 1.0;
  }
  std::vector<double> w_pairs;
  if (run_vjp) {
    w_pairs.assign(n_occ * n_occ, 1.0);
    if (!w_f12_occ.empty()) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        w_pairs[i * n_occ + i] = w_f12_occ[i];
        for (std::size_t j = i + 1; j < n_occ; ++j) {
          w_pairs[i * n_occ + j] = 0.5 * (w_f12_occ[i] + w_f12_occ[j]);
        }
      }
    }
  }

  CudaStreamContext ctx(device_id);
  // Drain ctx.stream before any device buffer calls cudaFree or any host
  // output/staging buffer (`out`, `sel_h`, `w_pairs`, caller spans) unwinds.
  struct PairDeviceBuffers {
    cudaStream_t stream{nullptr};
    CcDeviceBuffer<double> d_fock, d_exchange, d_metric_f12, d_metric_f12_sq, d_metric_f12_over_r,
        d_metric_comm;
    std::vector<CcDeviceBuffer<double>> d_fit, d_raw_coul, d_raw_f12, d_raw_f12_sq,
        d_raw_f12_over_r, d_raw_comm, d_sel;
    CcDeviceBuffer<double> d_arena;
    CcDeviceBuffer<double> d_bar_fock, d_bar_exchange, d_bar_fit_corr, d_bar_raw_coul_corr,
        d_bar_raw_f12, d_bar_raw_f12_sq, d_bar_raw_f12_over_r, d_bar_raw_comm, d_bar_metric_f12,
        d_bar_metric_f12_sq, d_bar_metric_f12_over_r, d_bar_metric_comm, d_bar_w;
    explicit PairDeviceBuffers(cudaStream_t s, std::size_t n)
        : stream(s),
          d_fit(n),
          d_raw_coul(n),
          d_raw_f12(n),
          d_raw_f12_sq(n),
          d_raw_f12_over_r(n),
          d_raw_comm(n),
          d_sel(n) {}
    ~PairDeviceBuffers() noexcept {
      if (stream != nullptr) {
        (void)cudaStreamSynchronize(stream);
      }
    }
  };
  PairDeviceBuffers dev(ctx.stream, n_occ);
  auto& d_fock = dev.d_fock;
  auto& d_exchange = dev.d_exchange;
  auto& d_metric_f12 = dev.d_metric_f12;
  auto& d_metric_f12_sq = dev.d_metric_f12_sq;
  auto& d_metric_f12_over_r = dev.d_metric_f12_over_r;
  auto& d_metric_comm = dev.d_metric_comm;
  auto& d_fit = dev.d_fit;
  auto& d_raw_coul = dev.d_raw_coul;
  auto& d_raw_f12 = dev.d_raw_f12;
  auto& d_raw_f12_sq = dev.d_raw_f12_sq;
  auto& d_raw_f12_over_r = dev.d_raw_f12_over_r;
  auto& d_raw_comm = dev.d_raw_comm;
  auto& d_sel = dev.d_sel;
  auto& d_arena = dev.d_arena;
  auto& d_bar_fock = dev.d_bar_fock;
  auto& d_bar_exchange = dev.d_bar_exchange;
  auto& d_bar_fit_corr = dev.d_bar_fit_corr;
  auto& d_bar_raw_coul_corr = dev.d_bar_raw_coul_corr;
  auto& d_bar_raw_f12 = dev.d_bar_raw_f12;
  auto& d_bar_raw_f12_sq = dev.d_bar_raw_f12_sq;
  auto& d_bar_raw_f12_over_r = dev.d_bar_raw_f12_over_r;
  auto& d_bar_raw_comm = dev.d_bar_raw_comm;
  auto& d_bar_metric_f12 = dev.d_bar_metric_f12;
  auto& d_bar_metric_f12_sq = dev.d_bar_metric_f12_sq;
  auto& d_bar_metric_f12_over_r = dev.d_bar_metric_f12_over_r;
  auto& d_bar_metric_comm = dev.d_bar_metric_comm;
  auto& d_bar_w = dev.d_bar_w;

  d_fock = upload_span(fock_ri, ctx.stream);
  d_exchange = upload_span(exchange_ri, ctx.stream);
  d_metric_f12 = upload_span(state.metric_f12, ctx.stream);
  d_metric_f12_sq = upload_span(state.metric_f12_squared, ctx.stream);
  d_metric_f12_over_r = upload_span(state.metric_f12_over_coulomb, ctx.stream);
  d_metric_comm = upload_span(state.metric_double_commutator, ctx.stream);

  for (std::size_t i = 0; i < n_occ; ++i) {
    const std::size_t i_full = active_occ[i];
    d_fit[i] = upload_span(state.fit_by_occ[i_full], ctx.stream);
    d_raw_coul[i] = upload_span(state.raw_coulomb_by_occ[i_full], ctx.stream);
    d_raw_f12[i] = upload_span(state.raw_f12_by_occ[i_full], ctx.stream);
    d_raw_f12_sq[i] = upload_span(state.raw_f12_squared_by_occ[i_full], ctx.stream);
    d_raw_f12_over_r[i] = upload_span(state.raw_f12_over_coulomb_by_occ[i_full], ctx.stream);
    d_raw_comm[i] = upload_span(state.raw_double_commutator_by_occ[i_full], ctx.stream);
    d_sel[i] =
        upload_span(std::span<const double>(sel_h.data() + i * n_occ_full, n_occ_full), ctx.stream);
  }

  d_arena = CcDeviceBuffer<double>(arena_elems);

  // Device-resident cotangent accumulators (zero per-pair VJP D2H).
  if (run_vjp) {
    d_bar_fock = make_zero_buf(ri_sq, ctx.stream);
    d_bar_exchange = make_zero_buf(ri_sq, ctx.stream);
    d_bar_fit_corr = make_zero_buf(aux_occ_ri, ctx.stream);
    d_bar_raw_coul_corr = make_zero_buf(aux_occ_ri, ctx.stream);
    d_bar_raw_f12 = make_zero_buf(aux_occ_ri, ctx.stream);
    d_bar_raw_f12_sq = make_zero_buf(aux_occ_ri, ctx.stream);
    d_bar_raw_f12_over_r = make_zero_buf(aux_occ_ri, ctx.stream);
    d_bar_raw_comm = make_zero_buf(aux_occ_ri, ctx.stream);
    d_bar_metric_f12 = make_zero_buf(aux_sq, ctx.stream);
    d_bar_metric_f12_sq = make_zero_buf(aux_sq, ctx.stream);
    d_bar_metric_f12_over_r = make_zero_buf(aux_sq, ctx.stream);
    d_bar_metric_comm = make_zero_buf(aux_sq, ctx.stream);
    d_bar_w = upload_span(w_pairs, ctx.stream);
  }

  for (std::size_t i = 0; i < n_occ; ++i) {
    const std::size_t i_full = active_occ[i];
    pair_aot::mp2_f12_diag_Inputs din{};
    din.exchange = d_exchange.data();
    din.fit_i = d_fit[i].data();
    din.fock = d_fock.data();
    din.metric_double_commutator = d_metric_comm.data();
    din.metric_f12 = d_metric_f12.data();
    din.metric_f12_over_coulomb = d_metric_f12_over_r.data();
    din.metric_f12_squared = d_metric_f12_sq.data();
    din.raw_coulomb_i = d_raw_coul[i].data();
    din.raw_double_commutator_i = d_raw_comm[i].data();
    din.raw_f12_i = d_raw_f12[i].data();
    din.raw_f12_over_coulomb_i = d_raw_f12_over_r[i].data();
    din.raw_f12_squared_i = d_raw_f12_sq[i].data();
    din.select_i = d_sel[i].data();

    if (run_primal) {
      const auto dout = pair_aot::run_mp2_f12_diag_cuda(
          n_occ_full, n_vir, n_cabs, n_aux, din, d_arena.data(), d_arena.size(),
          ctx.blas_ctx.handle(), ctx.stream, ctx.d_nonfinite.data());
      work_acc += pair_aot::mp2_f12_diag_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
      download_into(std::span<double>(&out.pair_energy[i * n_occ + i], 1), dout.pair_energy,
                    ctx.stream);
      if (need_primal_blocks) {
        out.g[i * n_occ + i].resize(vv);
        out.inv_gap[i * n_occ + i].resize(vv);
        out.c_direct[i * n_occ + i].resize(vv);
        download_into(out.g[i * n_occ + i], dout.g, ctx.stream);
        download_into(out.inv_gap[i * n_occ + i], dout.inverse_gap, ctx.stream);
        download_into(out.c_direct[i * n_occ + i], dout.c_direct, ctx.stream);
      }
    }

    if (run_vjp) {
      pair_aot::mp2_f12_diag_vjp_Inputs dv{};
      dv.bar_pair_energy = d_bar_w.data() + i * n_occ + i;
      dv.exchange = din.exchange;
      dv.fit_i = din.fit_i;
      dv.fock = din.fock;
      dv.metric_double_commutator = din.metric_double_commutator;
      dv.metric_f12 = din.metric_f12;
      dv.metric_f12_over_coulomb = din.metric_f12_over_coulomb;
      dv.metric_f12_squared = din.metric_f12_squared;
      dv.raw_coulomb_i = din.raw_coulomb_i;
      dv.raw_double_commutator_i = din.raw_double_commutator_i;
      dv.raw_f12_i = din.raw_f12_i;
      dv.raw_f12_over_coulomb_i = din.raw_f12_over_coulomb_i;
      dv.raw_f12_squared_i = din.raw_f12_squared_i;
      dv.select_i = din.select_i;
      const auto dvo = pair_aot::run_mp2_f12_diag_vjp_cuda(
          n_occ_full, n_vir, n_cabs, n_aux, dv, d_arena.data(), d_arena.size(),
          ctx.blas_ctx.handle(), ctx.stream, ctx.d_nonfinite.data());
      work_acc += pair_aot::mp2_f12_diag_vjp_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
      launch_axpy(d_bar_fock.data(), dvo.bar_fock, ri_sq, ctx.stream);
      launch_axpy(d_bar_exchange.data(), dvo.bar_exchange, ri_sq, ctx.stream);
      launch_accum_occ_slice(d_bar_fit_corr.data(), dvo.bar_fit_i, n_aux, n_occ_full, n_ri, i_full,
                             ctx.stream);
      launch_accum_occ_slice(d_bar_raw_coul_corr.data(), dvo.bar_raw_coulomb_i, n_aux, n_occ_full,
                             n_ri, i_full, ctx.stream);
      launch_accum_occ_slice(d_bar_raw_f12.data(), dvo.bar_raw_f12_i, n_aux, n_occ_full, n_ri,
                             i_full, ctx.stream);
      launch_accum_occ_slice(d_bar_raw_f12_sq.data(), dvo.bar_raw_f12_squared_i, n_aux, n_occ_full,
                             n_ri, i_full, ctx.stream);
      launch_accum_occ_slice(d_bar_raw_f12_over_r.data(), dvo.bar_raw_f12_over_coulomb_i, n_aux,
                             n_occ_full, n_ri, i_full, ctx.stream);
      launch_accum_occ_slice(d_bar_raw_comm.data(), dvo.bar_raw_double_commutator_i, n_aux,
                             n_occ_full, n_ri, i_full, ctx.stream);
      launch_axpy(d_bar_metric_f12.data(), dvo.bar_metric_f12, aux_sq, ctx.stream);
      launch_axpy(d_bar_metric_f12_sq.data(), dvo.bar_metric_f12_squared, aux_sq, ctx.stream);
      launch_axpy(d_bar_metric_f12_over_r.data(), dvo.bar_metric_f12_over_coulomb, aux_sq,
                  ctx.stream);
      launch_axpy(d_bar_metric_comm.data(), dvo.bar_metric_double_commutator, aux_sq, ctx.stream);
    }

    for (std::size_t j = i + 1; j < n_occ; ++j) {
      const std::size_t j_full = active_occ[j];
      pair_aot::mp2_f12_offdiag_Inputs oin{};
      oin.exchange = d_exchange.data();
      oin.fit_i = d_fit[i].data();
      oin.fit_j = d_fit[j].data();
      oin.fock = d_fock.data();
      oin.metric_double_commutator = d_metric_comm.data();
      oin.metric_f12 = d_metric_f12.data();
      oin.metric_f12_over_coulomb = d_metric_f12_over_r.data();
      oin.metric_f12_squared = d_metric_f12_sq.data();
      oin.raw_coulomb_j = d_raw_coul[j].data();
      oin.raw_double_commutator_i = d_raw_comm[i].data();
      oin.raw_double_commutator_j = d_raw_comm[j].data();
      oin.raw_f12_i = d_raw_f12[i].data();
      oin.raw_f12_j = d_raw_f12[j].data();
      oin.raw_f12_over_coulomb_i = d_raw_f12_over_r[i].data();
      oin.raw_f12_over_coulomb_j = d_raw_f12_over_r[j].data();
      oin.raw_f12_squared_i = d_raw_f12_sq[i].data();
      oin.raw_f12_squared_j = d_raw_f12_sq[j].data();
      oin.select_i = d_sel[i].data();
      oin.select_j = d_sel[j].data();

      if (run_primal) {
        const auto oout = pair_aot::run_mp2_f12_offdiag_cuda(
            n_occ_full, n_vir, n_cabs, n_aux, oin, d_arena.data(), d_arena.size(),
            ctx.blas_ctx.handle(), ctx.stream, ctx.d_nonfinite.data());
        work_acc += pair_aot::mp2_f12_offdiag_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
        download_into(std::span<double>(&out.pair_energy[i * n_occ + j], 1), oout.pair_energy,
                      ctx.stream);
        if (need_primal_blocks) {
          out.g[i * n_occ + j].resize(vv);
          out.inv_gap[i * n_occ + j].resize(vv);
          out.c_direct[i * n_occ + j].resize(vv);
          out.c_exchange[i * n_occ + j].resize(vv);
          download_into(out.g[i * n_occ + j], oout.g, ctx.stream);
          download_into(out.inv_gap[i * n_occ + j], oout.inverse_gap, ctx.stream);
          download_into(out.c_direct[i * n_occ + j], oout.c_direct, ctx.stream);
          download_into(out.c_exchange[i * n_occ + j], oout.c_exchange, ctx.stream);
        }
      }

      if (run_vjp) {
        pair_aot::mp2_f12_offdiag_vjp_Inputs ov{};
        ov.bar_pair_energy = d_bar_w.data() + i * n_occ + j;
        ov.exchange = oin.exchange;
        ov.fit_i = oin.fit_i;
        ov.fit_j = oin.fit_j;
        ov.fock = oin.fock;
        ov.metric_double_commutator = oin.metric_double_commutator;
        ov.metric_f12 = oin.metric_f12;
        ov.metric_f12_over_coulomb = oin.metric_f12_over_coulomb;
        ov.metric_f12_squared = oin.metric_f12_squared;
        ov.raw_coulomb_j = oin.raw_coulomb_j;
        ov.raw_double_commutator_i = oin.raw_double_commutator_i;
        ov.raw_double_commutator_j = oin.raw_double_commutator_j;
        ov.raw_f12_i = oin.raw_f12_i;
        ov.raw_f12_j = oin.raw_f12_j;
        ov.raw_f12_over_coulomb_i = oin.raw_f12_over_coulomb_i;
        ov.raw_f12_over_coulomb_j = oin.raw_f12_over_coulomb_j;
        ov.raw_f12_squared_i = oin.raw_f12_squared_i;
        ov.raw_f12_squared_j = oin.raw_f12_squared_j;
        ov.select_i = oin.select_i;
        ov.select_j = oin.select_j;
        const auto ovo = pair_aot::run_mp2_f12_offdiag_vjp_cuda(
            n_occ_full, n_vir, n_cabs, n_aux, ov, d_arena.data(), d_arena.size(),
            ctx.blas_ctx.handle(), ctx.stream, ctx.d_nonfinite.data());
        work_acc +=
            pair_aot::mp2_f12_offdiag_vjp_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
        launch_axpy(d_bar_fock.data(), ovo.bar_fock, ri_sq, ctx.stream);
        launch_axpy(d_bar_exchange.data(), ovo.bar_exchange, ri_sq, ctx.stream);
        launch_accum_occ_slice(d_bar_fit_corr.data(), ovo.bar_fit_i, n_aux, n_occ_full, n_ri,
                               i_full, ctx.stream);
        launch_accum_occ_slice(d_bar_fit_corr.data(), ovo.bar_fit_j, n_aux, n_occ_full, n_ri,
                               j_full, ctx.stream);
        launch_accum_occ_slice(d_bar_raw_coul_corr.data(), ovo.bar_raw_coulomb_j, n_aux, n_occ_full,
                               n_ri, j_full, ctx.stream);
        launch_accum_occ_slice(d_bar_raw_f12.data(), ovo.bar_raw_f12_i, n_aux, n_occ_full, n_ri,
                               i_full, ctx.stream);
        launch_accum_occ_slice(d_bar_raw_f12.data(), ovo.bar_raw_f12_j, n_aux, n_occ_full, n_ri,
                               j_full, ctx.stream);
        launch_accum_occ_slice(d_bar_raw_f12_sq.data(), ovo.bar_raw_f12_squared_i, n_aux,
                               n_occ_full, n_ri, i_full, ctx.stream);
        launch_accum_occ_slice(d_bar_raw_f12_sq.data(), ovo.bar_raw_f12_squared_j, n_aux,
                               n_occ_full, n_ri, j_full, ctx.stream);
        launch_accum_occ_slice(d_bar_raw_f12_over_r.data(), ovo.bar_raw_f12_over_coulomb_i, n_aux,
                               n_occ_full, n_ri, i_full, ctx.stream);
        launch_accum_occ_slice(d_bar_raw_f12_over_r.data(), ovo.bar_raw_f12_over_coulomb_j, n_aux,
                               n_occ_full, n_ri, j_full, ctx.stream);
        launch_accum_occ_slice(d_bar_raw_comm.data(), ovo.bar_raw_double_commutator_i, n_aux,
                               n_occ_full, n_ri, i_full, ctx.stream);
        launch_accum_occ_slice(d_bar_raw_comm.data(), ovo.bar_raw_double_commutator_j, n_aux,
                               n_occ_full, n_ri, j_full, ctx.stream);
        launch_axpy(d_bar_metric_f12.data(), ovo.bar_metric_f12, aux_sq, ctx.stream);
        launch_axpy(d_bar_metric_f12_sq.data(), ovo.bar_metric_f12_squared, aux_sq, ctx.stream);
        launch_axpy(d_bar_metric_f12_over_r.data(), ovo.bar_metric_f12_over_coulomb, aux_sq,
                    ctx.stream);
        launch_axpy(d_bar_metric_comm.data(), ovo.bar_metric_double_commutator, aux_sq, ctx.stream);
      }
    }
  }

  if (run_vjp && vjp_cot_out != nullptr) {
    std::vector<double> h_bfock(ri_sq), h_bexch(ri_sq), h_bfit(aux_occ_ri), h_brc(aux_occ_ri),
        h_brf(aux_occ_ri), h_brfsq(aux_occ_ri), h_brfr(aux_occ_ri), h_brcm(aux_occ_ri),
        h_bmf(aux_sq), h_bmfsq(aux_sq), h_bmfr(aux_sq), h_bmcm(aux_sq);
    StreamSyncOnUnwind sync_guard(ctx.stream);
    download_into(h_bfock, d_bar_fock.data(), ctx.stream);
    download_into(h_bexch, d_bar_exchange.data(), ctx.stream);
    download_into(h_bfit, d_bar_fit_corr.data(), ctx.stream);
    download_into(h_brc, d_bar_raw_coul_corr.data(), ctx.stream);
    download_into(h_brf, d_bar_raw_f12.data(), ctx.stream);
    download_into(h_brfsq, d_bar_raw_f12_sq.data(), ctx.stream);
    download_into(h_brfr, d_bar_raw_f12_over_r.data(), ctx.stream);
    download_into(h_brcm, d_bar_raw_comm.data(), ctx.stream);
    download_into(h_bmf, d_bar_metric_f12.data(), ctx.stream);
    download_into(h_bmfsq, d_bar_metric_f12_sq.data(), ctx.stream);
    download_into(h_bmfr, d_bar_metric_f12_over_r.data(), ctx.stream);
    download_into(h_bmcm, d_bar_metric_comm.data(), ctx.stream);
    ctx.sync_and_check_finite("eval_rhf_mp2_f12_pairs_cuda(vjp)");
    sync_guard.dismiss();
    auto accum = [](std::vector<double>& dst, const std::vector<double>& src) {
      for (std::size_t k = 0; k < dst.size(); ++k) dst[k] += src[k];
    };
    accum(vjp_cot_out->bar_fock, h_bfock);
    accum(vjp_cot_out->bar_exchange, h_bexch);
    accum(vjp_cot_out->bar_fit_corr, h_bfit);
    accum(vjp_cot_out->bar_raw_coul_corr, h_brc);
    accum(vjp_cot_out->bar_raw_f12, h_brf);
    accum(vjp_cot_out->bar_raw_f12_sq, h_brfsq);
    accum(vjp_cot_out->bar_raw_f12_over_r, h_brfr);
    accum(vjp_cot_out->bar_raw_comm, h_brcm);
    accum(vjp_cot_out->bar_metric_f12, h_bmf);
    accum(vjp_cot_out->bar_metric_f12_sq, h_bmfsq);
    accum(vjp_cot_out->bar_metric_f12_over_r, h_bmfr);
    accum(vjp_cot_out->bar_metric_comm, h_bmcm);
  } else {
    ctx.sync_and_check_finite("eval_rhf_mp2_f12_pairs_cuda");
  }
  return out;
}

}  // namespace generativeqc::f12::detail
