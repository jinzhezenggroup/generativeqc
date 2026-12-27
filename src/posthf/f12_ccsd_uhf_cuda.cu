#include <array>

#include "f12/generated_f12_df_uccsd_core_cuda.cuh"
#include "f12/generated_f12_ucc_df_ladder_cuda.cuh"
#include "f12/generated_f12_uhf_triples_aab_cuda.cuh"
#include "f12/generated_f12_uhf_triples_ss_cuda.cuh"
#include "posthf/f12_ccsd_cuda_common.cuh"
#include "posthf/f12_ccsd_cuda_kernels.hpp"

namespace generativeqc::f12::detail {
using namespace cc_cuda;
namespace {

__global__ void k_cc_accum_uhf_triple_energy(const double* e_triple, std::size_t i, std::size_t j,
                                             std::size_t k, double* d_sector, double* d_occ_maj,
                                             double* d_occ_min) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const double val = e_triple[0];
    *d_sector += val;
    const double share = val / 3.0;
    d_occ_maj[i] += share;
    d_occ_maj[j] += share;
    d_occ_min[k] += share;
  }
}

__global__ void k_c_to_govvv_slab(const double* c_m, double* g_m, std::size_t v_s, std::size_t v_t,
                                  bool same_spin) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = v_t * v_s * v_t;
  if (idx < total) {
    const std::size_t b = idx / (v_s * v_t);
    const std::size_t rem = idx - b * (v_s * v_t);
    const std::size_t e = rem / v_t;
    const std::size_t f = rem - e * v_t;
    if (same_spin) {
      g_m[idx] = c_m[(e * v_t + b) * v_t + f] - c_m[(f * v_t + b) * v_t + e];
    } else {
      g_m[idx] = c_m[(e * v_t + b) * v_t + f];
    }
  }
}

__global__ void k_bar_govvv_to_bar_c_slab(const double* bar_g_m, double* bar_c_m, std::size_t v_s,
                                          std::size_t v_t, bool same_spin) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = v_s * v_t * v_t;
  if (idx < total) {
    const std::size_t e = idx / (v_t * v_t);
    const std::size_t rem = idx - e * (v_t * v_t);
    const std::size_t b = rem / v_t;
    const std::size_t f = rem - b * v_t;
    if (same_spin) {
      bar_c_m[idx] = bar_g_m[(b * v_t + e) * v_t + f] - bar_g_m[(b * v_t + f) * v_t + e];
    } else {
      bar_c_m[idx] = bar_g_m[(b * v_s + e) * v_t + f];
    }
  }
}

void build_uhf_tau_host(std::size_t oa, std::size_t ob, std::size_t va, std::size_t vb,
                        std::span<const double> t1a, std::span<const double> t1b,
                        std::span<const double> t2aa, std::span<const double> t2ab,
                        std::span<const double> t2bb, std::vector<double>& tau_aa,
                        std::vector<double>& tau_ab, std::vector<double>& tau_bb) {
  tau_aa.assign(t2aa.begin(), t2aa.end());
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < oa; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < va; ++b)
          tau_aa[((i * oa + j) * va + a) * va + b] +=
              t1a[i * va + a] * t1a[j * va + b] - t1a[i * va + b] * t1a[j * va + a];
  tau_bb.assign(t2bb.begin(), t2bb.end());
  for (std::size_t i = 0; i < ob; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < vb; ++a)
        for (std::size_t b = 0; b < vb; ++b)
          tau_bb[((i * ob + j) * vb + a) * vb + b] +=
              t1b[i * vb + a] * t1b[j * vb + b] - t1b[i * vb + b] * t1b[j * vb + a];
  tau_ab.assign(t2ab.begin(), t2ab.end());
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < vb; ++b)
          tau_ab[((i * ob + j) * va + a) * vb + b] += t1a[i * va + a] * t1b[j * vb + b];
}

}  // namespace

// ===========================================================================
// 2. Open-shell UHF DF-UCCSD / Lambda / (T) / (T+) CUDA Engine
// ===========================================================================

struct UhfCcsdCudaEngine::Impl {
  CudaStreamContext ctx;
  std::size_t oa{0}, ob{0}, va{0}, vb{0}, n_aux{0};
  CcDeviceBuffer<double> d_foo_a, d_fov_a, d_fvv_a;
  CcDeviceBuffer<double> d_foo_b, d_fov_b, d_fvv_b;
  CcDeviceBuffer<double> d_goooo_aa, d_goooo_bb, d_goooo_ab;
  CcDeviceBuffer<double> d_gooov_aa, d_gooov_bb, d_gooov_ab, d_gooov_ba;
  CcDeviceBuffer<double> d_goovv_aa, d_goovv_bb, d_goovv_ab;
  CcDeviceBuffer<double> d_govov_aa, d_govov_bb, d_govov_ab, d_govov_ba;
  CcDeviceBuffer<double> d_ba_ov, d_ba_vv, d_bb_ov, d_bb_vv;
  CcDeviceBuffer<double> d_t1a, d_t1b, d_t2aa, d_t2ab, d_t2bb;
  CcDeviceBuffer<double> d_tau_aa, d_tau_ab, d_tau_bb;
  CcDeviceBuffer<double> d_br1a, d_br1b, d_br2aa, d_br2ab, d_br2bb, d_bar_e;
  CcDeviceBuffer<double> d_arena;

  Impl(int device_id, const UccsdIntegralsView& g)
      : ctx(device_id), oa(g.oa), ob(g.ob), va(g.va), vb(g.vb), n_aux(g.n_aux) {
    // Upload in the constructor body behind StreamSyncOnUnwind so partial-init
    // exceptions drain ctx.stream before any CcDeviceBuffer member is freed, and
    // synchronize before returning so caller-owned host spans in g may be freed.
    StreamSyncOnUnwind ctor_guard(ctx.stream);
    d_foo_a = upload_span(g.foo_a, ctx.stream);
    d_fov_a = upload_span(g.fov_a, ctx.stream);
    d_fvv_a = upload_span(g.fvv_a, ctx.stream);
    d_foo_b = upload_span(g.foo_b, ctx.stream);
    d_fov_b = upload_span(g.fov_b, ctx.stream);
    d_fvv_b = upload_span(g.fvv_b, ctx.stream);
    d_goooo_aa = upload_span(g.goooo_aa, ctx.stream);
    d_goooo_bb = upload_span(g.goooo_bb, ctx.stream);
    d_goooo_ab = upload_span(g.goooo_ab, ctx.stream);
    d_gooov_aa = upload_span(g.gooov_aa, ctx.stream);
    d_gooov_bb = upload_span(g.gooov_bb, ctx.stream);
    d_gooov_ab = upload_span(g.gooov_ab, ctx.stream);
    d_gooov_ba = upload_span(g.gooov_ba, ctx.stream);
    d_goovv_aa = upload_span(g.goovv_aa, ctx.stream);
    d_goovv_bb = upload_span(g.goovv_bb, ctx.stream);
    d_goovv_ab = upload_span(g.goovv_ab, ctx.stream);
    d_govov_aa = upload_span(g.govov_aa, ctx.stream);
    d_govov_bb = upload_span(g.govov_bb, ctx.stream);
    d_govov_ab = upload_span(g.govov_ab, ctx.stream);
    d_govov_ba = upload_span(g.govov_ba, ctx.stream);
    d_ba_ov = upload_span(g.ba_ov, ctx.stream);
    d_ba_vv = upload_span(g.ba_vv, ctx.stream);
    d_bb_ov = upload_span(g.bb_ov, ctx.stream);
    d_bb_vv = upload_span(g.bb_vv, ctx.stream);
    d_bar_e = CcDeviceBuffer<double>(1);
    check_cuda(cudaStreamSynchronize(ctx.stream), "UhfCcsdCudaEngine::Impl upload");
    ctor_guard.dismiss();
  }

  ~Impl() noexcept {
    if (ctx.stream != nullptr) (void)cudaStreamSynchronize(ctx.stream);
  }
};

UhfCcsdCudaEngine::UhfCcsdCudaEngine(int device_id, const UccsdIntegralsView& g)
    : impl_(std::make_unique<Impl>(device_id, g)) {}

UhfCcsdCudaEngine::~UhfCcsdCudaEngine() noexcept = default;

std::size_t UhfCcsdCudaEngine::estimate_device_bytes(const UccsdIntegralsView& g,
                                                     std::size_t aux_tile, bool with_forces,
                                                     bool with_triples) noexcept {
  namespace core_aot = generativeqc::cc::df_uccsd_core_cuda_aot;
  namespace ladder_aot = generativeqc::cc::ucc_df_ladder_cuda_aot;
  namespace ss_aot = generativeqc::cc::uhf_triples_ss_cuda_aot;
  namespace aab_aot = generativeqc::cc::uhf_triples_aab_cuda_aot;

  const std::size_t oa = g.oa, ob = g.ob, va = g.va, vb = g.vb, n_aux = g.n_aux;
  const std::size_t slice_max = std::min(aux_tile, n_aux);
  const std::size_t int_elems =
      g.foo_a.size() + g.fov_a.size() + g.fvv_a.size() + g.foo_b.size() + g.fov_b.size() +
      g.fvv_b.size() + g.goooo_aa.size() + g.goooo_bb.size() + g.goooo_ab.size() +
      g.gooov_aa.size() + g.gooov_bb.size() + g.gooov_ab.size() + g.gooov_ba.size() +
      g.goovv_aa.size() + g.goovv_bb.size() + g.goovv_ab.size() + g.govov_aa.size() +
      g.govov_bb.size() + g.govov_ab.size() + g.govov_ba.size() + g.ba_ov.size() + g.ba_vv.size() +
      g.bb_ov.size() + g.bb_vv.size() + 1;
  const std::size_t doubles_elems = oa * oa * va * va + ob * ob * vb * vb + oa * ob * va * vb;
  const std::size_t amp_elems = oa * va + ob * vb + doubles_elems;
  // When n_aux > 0, eval_residuals allocates d_tau_{aa,ab,bb} inside Impl and keeps them resident
  // across subsequent VJP and triples calls on the same engine.
  const std::size_t tau_elems = (n_aux > 0) ? doubles_elems : 0;

  std::size_t arena_elems = core_aot::df_uccsd_core_primal_arena_elements(oa, ob, va, vb, 0);
  if (n_aux > 0) {
    arena_elems = std::max(
        arena_elems, core_aot::df_uccsd_ovvv_tile_primal_arena_elements(oa, ob, va, vb, slice_max));
    arena_elems = std::max(
        arena_elems, ladder_aot::ucc_df_ladder_primal_arena_elements(oa, ob, va, vb, slice_max));
  }
  if (with_forces) {
    arena_elems =
        std::max(arena_elems, core_aot::df_uccsd_core_amp_vjp_arena_elements(oa, ob, va, vb, 0));
    arena_elems =
        std::max(arena_elems, core_aot::df_uccsd_core_param_vjp_arena_elements(oa, ob, va, vb, 0));
    if (n_aux > 0) {
      arena_elems = std::max(arena_elems, core_aot::df_uccsd_ovvv_tile_amp_vjp_arena_elements(
                                              oa, ob, va, vb, slice_max));
      arena_elems = std::max(
          arena_elems, ladder_aot::ucc_df_ladder_tau_vjp_arena_elements(oa, ob, va, vb, slice_max));
      arena_elems = std::max(arena_elems, core_aot::df_uccsd_ovvv_tile_factor_vjp_arena_elements(
                                              oa, ob, va, vb, slice_max));
      arena_elems = std::max(arena_elems, ladder_aot::ucc_df_ladder_factor_vjp_arena_elements(
                                              oa, ob, va, vb, slice_max));
    }
  }

  std::size_t stage_extra_elems =
      (with_forces ? 5 : 2) * amp_elems + tau_elems + (with_forces ? int_elems : 0);
  if (with_triples) {
    if (oa >= 3 && va > 0) {
      arena_elems = std::max(arena_elems, ss_aot::uhf_triple_ss_primal_arena_elements(oa, va));
      if (with_forces) {
        arena_elems = std::max(arena_elems, ss_aot::uhf_triple_ss_vjp_arena_elements(oa, va));
      }
    }
    if (ob >= 3 && vb > 0) {
      arena_elems = std::max(arena_elems, ss_aot::uhf_triple_ss_primal_arena_elements(ob, vb));
      if (with_forces) {
        arena_elems = std::max(arena_elems, ss_aot::uhf_triple_ss_vjp_arena_elements(ob, vb));
      }
    }
    if (oa >= 2 && ob >= 1 && va > 0 && vb > 0) {
      arena_elems =
          std::max(arena_elems, aab_aot::uhf_triple_aab_primal_arena_elements(oa, ob, va, vb));
      if (with_forces) {
        arena_elems =
            std::max(arena_elems, aab_aot::uhf_triple_aab_vjp_arena_elements(oa, ob, va, vb));
      }
    }
    if (ob >= 2 && oa >= 1 && vb > 0 && va > 0) {
      arena_elems =
          std::max(arena_elems, aab_aot::uhf_triple_aab_primal_arena_elements(ob, oa, vb, va));
      if (with_forces) {
        arena_elems =
            std::max(arena_elems, aab_aot::uhf_triple_aab_vjp_arena_elements(ob, oa, vb, va));
      }
    }
    const std::size_t vmax = std::max(va, vb);
    const std::size_t s2ab = oa * ob * va * vb;
    std::size_t channel_extra = 0;
    if (oa >= 3 && va >= 3) {
      const std::size_t n_aaa = (oa * (oa - 1) * (oa - 2)) / 6;
      const std::size_t ch = (with_forces ? 5 : 3) * (va * va * va) + (with_forces ? 2 : 1) * n_aaa;
      channel_extra = std::max(channel_extra, ch);
    }
    if (ob >= 3 && vb >= 3) {
      const std::size_t n_bbb = (ob * (ob - 1) * (ob - 2)) / 6;
      const std::size_t ch = (with_forces ? 5 : 3) * (vb * vb * vb) + (with_forces ? 2 : 1) * n_bbb;
      channel_extra = std::max(channel_extra, ch);
    }
    if (oa >= 2 && ob >= 1 && va >= 2 && vb >= 1) {
      const std::size_t n_aab = (oa * (oa - 1) / 2) * ob;
      // Live mixed-spin slabs: d_gaa_i/j (2*va^3), d_gab_i/j (2*va*vb^2), d_gba_k (va^2*vb),
      // plus reverse d_bgaa_i/j and d_bgab_i/j, plus d_t2_mn_by_k / d_bt2_mn_by_k and d_eo_sum/d_w.
      const std::size_t slabs = (with_forces ? 4 : 2) * (va * va * va) +
                                (with_forces ? 4 : 2) * (va * vb * vb) + (va * va * vb);
      const std::size_t ch = slabs + (with_forces ? 2 : 1) * (s2ab + n_aab);
      channel_extra = std::max(channel_extra, ch);
    }
    if (ob >= 2 && oa >= 1 && vb >= 2 && va >= 1) {
      const std::size_t n_abb = (ob * (ob - 1) / 2) * oa;
      // Same mixed-spin slabs with alpha<->beta swapped, plus outer d_t2ba/d_goovv_ba
      // (+ d_bt2_ba/d_bgoovv_ba in reverse) alongside d_t2_mn_by_k (+ d_bt2_mn_by_k).
      const std::size_t slabs = (with_forces ? 4 : 2) * (vb * vb * vb) +
                                (with_forces ? 4 : 2) * (vb * va * va) + (vb * vb * va);
      const std::size_t ch = slabs + (with_forces ? 6 : 3) * s2ab + (with_forces ? 2 : 1) * n_abb;
      channel_extra = std::max(channel_extra, ch);
    }
    const std::size_t triples_scratch_elems =
        (with_forces ? 2 : 1) * (vmax * vmax * vmax) + oa + ob + va + vb + 4 + channel_extra +
        (with_forces ? (amp_elems + int_elems + oa + ob + va + vb) : 0);
    stage_extra_elems = std::max(stage_extra_elems, triples_scratch_elems + amp_elems + tau_elems);
  }

  constexpr std::size_t kFixedOverheadBytes =
      tensor::CudaContractionContext::kOptionalWorkspaceBytes + sizeof(int);
  const std::size_t total_elems = int_elems + arena_elems + stage_extra_elems;
  if (total_elems >
      (std::numeric_limits<std::size_t>::max() - kFixedOverheadBytes) / sizeof(double)) {
    return std::numeric_limits<std::size_t>::max();
  }
  return total_elems * sizeof(double) + kFixedOverheadBytes;
}

void UhfCcsdCudaEngine::eval_residuals(std::span<const double> t1a, std::span<const double> t1b,
                                       std::span<const double> t2aa, std::span<const double> t2ab,
                                       std::span<const double> t2bb, std::size_t aux_tile,
                                       double& e_conv_out, std::vector<double>& r1a,
                                       std::vector<double>& r1b, std::vector<double>& r2aa,
                                       std::vector<double>& r2ab, std::vector<double>& r2bb,
                                       std::size_t& work_acc) {
  namespace core_aot = generativeqc::cc::df_uccsd_core_cuda_aot;
  namespace ladder_aot = generativeqc::cc::ucc_df_ladder_cuda_aot;
  auto& st = *impl_;
  const std::size_t oa = st.oa, ob = st.ob, va = st.va, vb = st.vb, n_aux = st.n_aux;
  const std::size_t s1a = oa * va, s1b = ob * vb;
  const std::size_t s2aa = oa * oa * va * va, s2ab = oa * ob * va * vb, s2bb = ob * ob * vb * vb;

  // Declare all host and local device buffers before sync_guard so exception
  // unwinding always drains st.ctx.stream before any buffer is freed.
  std::vector<double> e_host(1, 0.0);
  std::vector<double> tau_aa, tau_ab, tau_bb;
  CcDeviceBuffer<double> d_r1a, d_r1b, d_r2aa, d_r2ab, d_r2bb;
  StreamSyncOnUnwind sync_guard(st.ctx.stream);

  upload_into(st.d_t1a, t1a, st.ctx.stream);
  upload_into(st.d_t1b, t1b, st.ctx.stream);
  upload_into(st.d_t2aa, t2aa, st.ctx.stream);
  upload_into(st.d_t2ab, t2ab, st.ctx.stream);
  upload_into(st.d_t2bb, t2bb, st.ctx.stream);

  const std::size_t slice_max = std::min(aux_tile, n_aux);
  std::size_t need_arena = core_aot::df_uccsd_core_primal_arena_elements(oa, ob, va, vb, 0);
  if (n_aux > 0) {
    need_arena = std::max(
        need_arena, core_aot::df_uccsd_ovvv_tile_primal_arena_elements(oa, ob, va, vb, slice_max));
    need_arena = std::max(
        need_arena, ladder_aot::ucc_df_ladder_primal_arena_elements(oa, ob, va, vb, slice_max));
  }
  st.d_arena.ensure_capacity(need_arena);

  d_r1a = make_zero_buf(s1a, st.ctx.stream);
  d_r1b = make_zero_buf(s1b, st.ctx.stream);
  d_r2aa = make_zero_buf(s2aa, st.ctx.stream);
  d_r2ab = make_zero_buf(s2ab, st.ctx.stream);
  d_r2bb = make_zero_buf(s2bb, st.ctx.stream);

  core_aot::df_uccsd_core_primal_Inputs cin{};
  cin.foo_a = st.d_foo_a.data();
  cin.foo_b = st.d_foo_b.data();
  cin.fov_a = st.d_fov_a.data();
  cin.fov_b = st.d_fov_b.data();
  cin.fvv_a = st.d_fvv_a.data();
  cin.fvv_b = st.d_fvv_b.data();
  cin.goooo_aa = st.d_goooo_aa.data();
  cin.goooo_ab = st.d_goooo_ab.data();
  cin.goooo_bb = st.d_goooo_bb.data();
  cin.gooov_aa = st.d_gooov_aa.data();
  cin.gooov_ab = st.d_gooov_ab.data();
  cin.gooov_ba = st.d_gooov_ba.data();
  cin.gooov_bb = st.d_gooov_bb.data();
  cin.goovv_aa = st.d_goovv_aa.data();
  cin.goovv_ab = st.d_goovv_ab.data();
  cin.goovv_bb = st.d_goovv_bb.data();
  cin.govov_aa = st.d_govov_aa.data();
  cin.govov_ab = st.d_govov_ab.data();
  cin.govov_ba = st.d_govov_ba.data();
  cin.govov_bb = st.d_govov_bb.data();
  cin.t1a = st.d_t1a.data();
  cin.t1b = st.d_t1b.data();
  cin.t2aa = st.d_t2aa.data();
  cin.t2ab = st.d_t2ab.data();
  cin.t2bb = st.d_t2bb.data();
  const auto cout = core_aot::run_df_uccsd_core_primal_cuda(
      oa, ob, va, vb, 0, cin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
      st.ctx.stream, st.ctx.d_nonfinite.data());
  work_acc += core_aot::df_uccsd_core_primal_contraction_work(oa, ob, va, vb, 0);

  download_into(e_host, cout.correlation_energy, st.ctx.stream);
  launch_axpy(d_r1a.data(), cout.r1a, s1a, st.ctx.stream);
  launch_axpy(d_r1b.data(), cout.r1b, s1b, st.ctx.stream);
  launch_axpy(d_r2aa.data(), cout.r2aa, s2aa, st.ctx.stream);
  launch_axpy(d_r2ab.data(), cout.r2ab, s2ab, st.ctx.stream);
  launch_axpy(d_r2bb.data(), cout.r2bb, s2bb, st.ctx.stream);

  if (n_aux > 0) {
    build_uhf_tau_host(oa, ob, va, vb, t1a, t1b, t2aa, t2ab, t2bb, tau_aa, tau_ab, tau_bb);
    upload_into(st.d_tau_aa, tau_aa, st.ctx.stream);
    upload_into(st.d_tau_ab, tau_ab, st.ctx.stream);
    upload_into(st.d_tau_bb, tau_bb, st.ctx.stream);

    for (std::size_t p0 = 0; p0 < n_aux; p0 += aux_tile) {
      const std::size_t ps = std::min(aux_tile, n_aux - p0);
      core_aot::df_uccsd_ovvv_tile_primal_Inputs oin{};
      oin.ba_ov = st.d_ba_ov.data() + p0 * s1a;
      oin.ba_vv = st.d_ba_vv.data() + p0 * va * va;
      oin.bb_ov = st.d_bb_ov.data() + p0 * s1b;
      oin.bb_vv = st.d_bb_vv.data() + p0 * vb * vb;
      oin.t1a = st.d_t1a.data();
      oin.t1b = st.d_t1b.data();
      oin.t2aa = st.d_t2aa.data();
      oin.t2ab = st.d_t2ab.data();
      oin.t2bb = st.d_t2bb.data();
      const auto oout = core_aot::run_df_uccsd_ovvv_tile_primal_cuda(
          oa, ob, va, vb, ps, oin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
          st.ctx.stream, st.ctx.d_nonfinite.data());
      work_acc += core_aot::df_uccsd_ovvv_tile_primal_contraction_work(oa, ob, va, vb, ps);
      launch_axpy(d_r1a.data(), oout.r1a, s1a, st.ctx.stream);
      launch_axpy(d_r1b.data(), oout.r1b, s1b, st.ctx.stream);
      launch_axpy(d_r2aa.data(), oout.r2aa, s2aa, st.ctx.stream);
      launch_axpy(d_r2ab.data(), oout.r2ab, s2ab, st.ctx.stream);
      launch_axpy(d_r2bb.data(), oout.r2bb, s2bb, st.ctx.stream);

      ladder_aot::ucc_df_ladder_primal_Inputs lin{};
      lin.fit_left_alpha = st.d_ba_vv.data() + p0 * va * va;
      lin.fit_left_beta = st.d_bb_vv.data() + p0 * vb * vb;
      lin.raw_right_alpha = st.d_ba_vv.data() + p0 * va * va;
      lin.raw_right_beta = st.d_bb_vv.data() + p0 * vb * vb;
      lin.tau_aa = st.d_tau_aa.data();
      lin.tau_ab = st.d_tau_ab.data();
      lin.tau_bb = st.d_tau_bb.data();
      const auto lout = ladder_aot::run_ucc_df_ladder_primal_cuda(
          oa, ob, va, vb, ps, lin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
          st.ctx.stream, st.ctx.d_nonfinite.data());
      work_acc += ladder_aot::ucc_df_ladder_primal_contraction_work(oa, ob, va, vb, ps);
      launch_axpy(d_r2aa.data(), lout.r2aa, s2aa, st.ctx.stream);
      launch_axpy(d_r2ab.data(), lout.r2ab, s2ab, st.ctx.stream);
      launch_axpy(d_r2bb.data(), lout.r2bb, s2bb, st.ctx.stream);
    }
  }

  r1a.assign(s1a, 0.0);
  r1b.assign(s1b, 0.0);
  r2aa.assign(s2aa, 0.0);
  r2ab.assign(s2ab, 0.0);
  r2bb.assign(s2bb, 0.0);
  download_into(r1a, d_r1a.data(), st.ctx.stream);
  download_into(r1b, d_r1b.data(), st.ctx.stream);
  download_into(r2aa, d_r2aa.data(), st.ctx.stream);
  download_into(r2ab, d_r2ab.data(), st.ctx.stream);
  download_into(r2bb, d_r2bb.data(), st.ctx.stream);
  st.ctx.sync_and_check_finite("UhfCcsdCudaEngine::eval_residuals");
  sync_guard.dismiss();
  e_conv_out = e_host[0];
}

void UhfCcsdCudaEngine::eval_residual_vjp(
    std::span<const double> t1a, std::span<const double> t1b, std::span<const double> t2aa,
    std::span<const double> t2ab, std::span<const double> t2bb, double bar_energy,
    std::span<const double> bar_r1a, std::span<const double> bar_r1b,
    std::span<const double> bar_r2aa, std::span<const double> bar_r2ab,
    std::span<const double> bar_r2bb, std::size_t aux_tile, std::vector<double>& bar_t1a,
    std::vector<double>& bar_t1b, std::vector<double>& bar_t2aa, std::vector<double>& bar_t2ab,
    std::vector<double>& bar_t2bb, UccsdIntegralCotangentsView* bg, std::size_t& work_acc) {
  namespace core_aot = generativeqc::cc::df_uccsd_core_cuda_aot;
  namespace ladder_aot = generativeqc::cc::ucc_df_ladder_cuda_aot;
  auto& st = *impl_;
  const std::size_t oa = st.oa, ob = st.ob, va = st.va, vb = st.vb, n_aux = st.n_aux;
  const std::size_t s1a = oa * va, s1b = ob * vb;
  const std::size_t s2aa = oa * oa * va * va, s2ab = oa * ob * va * vb, s2bb = ob * ob * vb * vb;
  const bool do_p = (bg != nullptr);

  // Declare all local host and device DMA buffers before entry_sync_guard so
  // exception unwinding drains st.ctx.stream before freeing any buffer.
  std::vector<double> h_foo_a, h_foo_b, h_fov_a, h_fov_b, h_fvv_a, h_fvv_b;
  std::vector<double> h_goooo_aa, h_goooo_ab, h_goooo_bb;
  std::vector<double> h_gooov_aa, h_gooov_ab, h_gooov_ba, h_gooov_bb;
  std::vector<double> h_goovv_aa, h_goovv_ab, h_goovv_bb;
  std::vector<double> h_govov_aa, h_govov_ab, h_govov_ba, h_govov_bb;
  std::vector<double> tau_aa, tau_ab, tau_bb;
  std::vector<double> bar_tau_aa, bar_tau_ab, bar_tau_bb;
  std::vector<double> h_bba_ov, h_bba_vv, h_bbb_ov, h_bbb_vv;
  CcDeviceBuffer<double> d_bt1a, d_bt1b, d_bt2aa, d_bt2ab, d_bt2bb;
  CcDeviceBuffer<double> d_bar_tau_aa, d_bar_tau_ab, d_bar_tau_bb;
  CcDeviceBuffer<double> d_bar_ba_ov, d_bar_ba_vv, d_bar_bb_ov, d_bar_bb_vv;
  StreamSyncOnUnwind entry_sync_guard(st.ctx.stream);
  upload_into(st.d_t1a, t1a, st.ctx.stream);
  upload_into(st.d_t1b, t1b, st.ctx.stream);
  upload_into(st.d_t2aa, t2aa, st.ctx.stream);
  upload_into(st.d_t2ab, t2ab, st.ctx.stream);
  upload_into(st.d_t2bb, t2bb, st.ctx.stream);
  upload_into(st.d_br1a, bar_r1a, st.ctx.stream);
  upload_into(st.d_br1b, bar_r1b, st.ctx.stream);
  upload_into(st.d_br2aa, bar_r2aa, st.ctx.stream);
  upload_into(st.d_br2ab, bar_r2ab, st.ctx.stream);
  upload_into(st.d_br2bb, bar_r2bb, st.ctx.stream);
  check_cuda(cudaMemcpyAsync(st.d_bar_e.data(), &bar_energy, sizeof(double), cudaMemcpyHostToDevice,
                             st.ctx.stream),
             "cudaMemcpyAsync bar_energy");

  const std::size_t slice_max = std::min(aux_tile, n_aux);
  std::size_t need_arena = core_aot::df_uccsd_core_amp_vjp_arena_elements(oa, ob, va, vb, 0);
  if (do_p) {
    need_arena =
        std::max(need_arena, core_aot::df_uccsd_core_param_vjp_arena_elements(oa, ob, va, vb, 0));
  }
  if (n_aux > 0) {
    need_arena = std::max(
        need_arena, core_aot::df_uccsd_ovvv_tile_amp_vjp_arena_elements(oa, ob, va, vb, slice_max));
    need_arena = std::max(
        need_arena, ladder_aot::ucc_df_ladder_tau_vjp_arena_elements(oa, ob, va, vb, slice_max));
    if (do_p) {
      need_arena = std::max(need_arena, core_aot::df_uccsd_ovvv_tile_factor_vjp_arena_elements(
                                            oa, ob, va, vb, slice_max));
      need_arena = std::max(need_arena, ladder_aot::ucc_df_ladder_factor_vjp_arena_elements(
                                            oa, ob, va, vb, slice_max));
    }
  }
  st.d_arena.ensure_capacity(need_arena);

  d_bt1a = make_zero_buf(s1a, st.ctx.stream);
  d_bt1b = make_zero_buf(s1b, st.ctx.stream);
  d_bt2aa = make_zero_buf(s2aa, st.ctx.stream);
  d_bt2ab = make_zero_buf(s2ab, st.ctx.stream);
  d_bt2bb = make_zero_buf(s2bb, st.ctx.stream);

  {
    core_aot::df_uccsd_core_amp_vjp_Inputs ain{};
    ain.bar_correlation_energy = st.d_bar_e.data();
    ain.bar_r1a = st.d_br1a.data();
    ain.bar_r1b = st.d_br1b.data();
    ain.bar_r2aa = st.d_br2aa.data();
    ain.bar_r2ab = st.d_br2ab.data();
    ain.bar_r2bb = st.d_br2bb.data();
    ain.foo_a = st.d_foo_a.data();
    ain.foo_b = st.d_foo_b.data();
    ain.fov_a = st.d_fov_a.data();
    ain.fov_b = st.d_fov_b.data();
    ain.fvv_a = st.d_fvv_a.data();
    ain.fvv_b = st.d_fvv_b.data();
    ain.goooo_aa = st.d_goooo_aa.data();
    ain.goooo_ab = st.d_goooo_ab.data();
    ain.goooo_bb = st.d_goooo_bb.data();
    ain.gooov_aa = st.d_gooov_aa.data();
    ain.gooov_ab = st.d_gooov_ab.data();
    ain.gooov_ba = st.d_gooov_ba.data();
    ain.gooov_bb = st.d_gooov_bb.data();
    ain.goovv_aa = st.d_goovv_aa.data();
    ain.goovv_ab = st.d_goovv_ab.data();
    ain.goovv_bb = st.d_goovv_bb.data();
    ain.govov_aa = st.d_govov_aa.data();
    ain.govov_ab = st.d_govov_ab.data();
    ain.govov_ba = st.d_govov_ba.data();
    ain.govov_bb = st.d_govov_bb.data();
    ain.t1a = st.d_t1a.data();
    ain.t1b = st.d_t1b.data();
    ain.t2aa = st.d_t2aa.data();
    ain.t2ab = st.d_t2ab.data();
    ain.t2bb = st.d_t2bb.data();
    const auto aout = core_aot::run_df_uccsd_core_amp_vjp_cuda(
        oa, ob, va, vb, 0, ain, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
        st.ctx.stream, st.ctx.d_nonfinite.data());
    work_acc += core_aot::df_uccsd_core_amp_vjp_contraction_work(oa, ob, va, vb, 0);
    launch_axpy(d_bt1a.data(), aout.bar_t1a, s1a, st.ctx.stream);
    launch_axpy(d_bt1b.data(), aout.bar_t1b, s1b, st.ctx.stream);
    launch_axpy(d_bt2aa.data(), aout.bar_t2aa, s2aa, st.ctx.stream);
    launch_axpy(d_bt2ab.data(), aout.bar_t2ab, s2ab, st.ctx.stream);
    launch_axpy(d_bt2bb.data(), aout.bar_t2bb, s2bb, st.ctx.stream);
  }

  if (do_p) {
    core_aot::df_uccsd_core_param_vjp_Inputs pin{};
    pin.bar_correlation_energy = st.d_bar_e.data();
    pin.bar_r1a = st.d_br1a.data();
    pin.bar_r1b = st.d_br1b.data();
    pin.bar_r2aa = st.d_br2aa.data();
    pin.bar_r2ab = st.d_br2ab.data();
    pin.bar_r2bb = st.d_br2bb.data();
    pin.t1a = st.d_t1a.data();
    pin.t1b = st.d_t1b.data();
    pin.t2aa = st.d_t2aa.data();
    pin.t2ab = st.d_t2ab.data();
    pin.t2bb = st.d_t2bb.data();
    const auto pout = core_aot::run_df_uccsd_core_param_vjp_cuda(
        oa, ob, va, vb, 0, pin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
        st.ctx.stream, st.ctx.d_nonfinite.data());
    work_acc += core_aot::df_uccsd_core_param_vjp_contraction_work(oa, ob, va, vb, 0);
    auto dl = [&](std::vector<double>& h, const double* d, std::size_t n) {
      h.assign(n, 0.0);
      download_into(h, d, st.ctx.stream);
    };
    dl(h_foo_a, pout.bar_foo_a, bg->bar_foo_a.size());
    dl(h_foo_b, pout.bar_foo_b, bg->bar_foo_b.size());
    dl(h_fov_a, pout.bar_fov_a, bg->bar_fov_a.size());
    dl(h_fov_b, pout.bar_fov_b, bg->bar_fov_b.size());
    dl(h_fvv_a, pout.bar_fvv_a, bg->bar_fvv_a.size());
    dl(h_fvv_b, pout.bar_fvv_b, bg->bar_fvv_b.size());
    dl(h_goooo_aa, pout.bar_goooo_aa, bg->bar_goooo_aa.size());
    dl(h_goooo_ab, pout.bar_goooo_ab, bg->bar_goooo_ab.size());
    dl(h_goooo_bb, pout.bar_goooo_bb, bg->bar_goooo_bb.size());
    dl(h_gooov_aa, pout.bar_gooov_aa, bg->bar_gooov_aa.size());
    dl(h_gooov_ab, pout.bar_gooov_ab, bg->bar_gooov_ab.size());
    dl(h_gooov_ba, pout.bar_gooov_ba, bg->bar_gooov_ba.size());
    dl(h_gooov_bb, pout.bar_gooov_bb, bg->bar_gooov_bb.size());
    dl(h_goovv_aa, pout.bar_goovv_aa, bg->bar_goovv_aa.size());
    dl(h_goovv_ab, pout.bar_goovv_ab, bg->bar_goovv_ab.size());
    dl(h_goovv_bb, pout.bar_goovv_bb, bg->bar_goovv_bb.size());
    dl(h_govov_aa, pout.bar_govov_aa, bg->bar_govov_aa.size());
    dl(h_govov_ab, pout.bar_govov_ab, bg->bar_govov_ab.size());
    dl(h_govov_ba, pout.bar_govov_ba, bg->bar_govov_ba.size());
    dl(h_govov_bb, pout.bar_govov_bb, bg->bar_govov_bb.size());
  }

  d_bar_tau_aa = make_zero_buf(s2aa, st.ctx.stream);
  d_bar_tau_ab = make_zero_buf(s2ab, st.ctx.stream);
  d_bar_tau_bb = make_zero_buf(s2bb, st.ctx.stream);
  if (do_p && n_aux > 0) {
    d_bar_ba_ov = make_zero_buf(n_aux * s1a, st.ctx.stream);
    d_bar_ba_vv = make_zero_buf(n_aux * va * va, st.ctx.stream);
    d_bar_bb_ov = make_zero_buf(n_aux * s1b, st.ctx.stream);
    d_bar_bb_vv = make_zero_buf(n_aux * vb * vb, st.ctx.stream);
    build_uhf_tau_host(oa, ob, va, vb, t1a, t1b, t2aa, t2ab, t2bb, tau_aa, tau_ab, tau_bb);
    upload_into(st.d_tau_aa, tau_aa, st.ctx.stream);
    upload_into(st.d_tau_ab, tau_ab, st.ctx.stream);
    upload_into(st.d_tau_bb, tau_bb, st.ctx.stream);
  }

  if (n_aux > 0) {
    for (std::size_t p0 = 0; p0 < n_aux; p0 += aux_tile) {
      const std::size_t ps = std::min(aux_tile, n_aux - p0);
      // 1. Auxiliary-tiled ovvv amplitude VJP
      {
        core_aot::df_uccsd_ovvv_tile_amp_vjp_Inputs oin{};
        oin.ba_ov = st.d_ba_ov.data() + p0 * s1a;
        oin.ba_vv = st.d_ba_vv.data() + p0 * va * va;
        oin.bar_r1a = st.d_br1a.data();
        oin.bar_r1b = st.d_br1b.data();
        oin.bar_r2aa = st.d_br2aa.data();
        oin.bar_r2ab = st.d_br2ab.data();
        oin.bar_r2bb = st.d_br2bb.data();
        oin.bb_ov = st.d_bb_ov.data() + p0 * s1b;
        oin.bb_vv = st.d_bb_vv.data() + p0 * vb * vb;
        oin.t1a = st.d_t1a.data();
        oin.t1b = st.d_t1b.data();
        oin.t2aa = st.d_t2aa.data();
        oin.t2ab = st.d_t2ab.data();
        oin.t2bb = st.d_t2bb.data();
        const auto oout = core_aot::run_df_uccsd_ovvv_tile_amp_vjp_cuda(
            oa, ob, va, vb, ps, oin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc += core_aot::df_uccsd_ovvv_tile_amp_vjp_contraction_work(oa, ob, va, vb, ps);
        launch_axpy(d_bt1a.data(), oout.bar_t1a, s1a, st.ctx.stream);
        launch_axpy(d_bt1b.data(), oout.bar_t1b, s1b, st.ctx.stream);
        launch_axpy(d_bt2aa.data(), oout.bar_t2aa, s2aa, st.ctx.stream);
        launch_axpy(d_bt2ab.data(), oout.bar_t2ab, s2ab, st.ctx.stream);
        launch_axpy(d_bt2bb.data(), oout.bar_t2bb, s2bb, st.ctx.stream);
      }
      if (do_p) {
        core_aot::df_uccsd_ovvv_tile_factor_vjp_Inputs fin{};
        fin.ba_ov = st.d_ba_ov.data() + p0 * s1a;
        fin.ba_vv = st.d_ba_vv.data() + p0 * va * va;
        fin.bar_r1a = st.d_br1a.data();
        fin.bar_r1b = st.d_br1b.data();
        fin.bar_r2aa = st.d_br2aa.data();
        fin.bar_r2ab = st.d_br2ab.data();
        fin.bar_r2bb = st.d_br2bb.data();
        fin.bb_ov = st.d_bb_ov.data() + p0 * s1b;
        fin.bb_vv = st.d_bb_vv.data() + p0 * vb * vb;
        fin.t1a = st.d_t1a.data();
        fin.t1b = st.d_t1b.data();
        fin.t2aa = st.d_t2aa.data();
        fin.t2ab = st.d_t2ab.data();
        fin.t2bb = st.d_t2bb.data();
        const auto fout = core_aot::run_df_uccsd_ovvv_tile_factor_vjp_cuda(
            oa, ob, va, vb, ps, fin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc += core_aot::df_uccsd_ovvv_tile_factor_vjp_contraction_work(oa, ob, va, vb, ps);
        launch_axpy(d_bar_ba_ov.data() + p0 * s1a, fout.bar_ba_ov, ps * s1a, st.ctx.stream);
        launch_axpy(d_bar_ba_vv.data() + p0 * va * va, fout.bar_ba_vv, ps * va * va, st.ctx.stream);
        launch_axpy(d_bar_bb_ov.data() + p0 * s1b, fout.bar_bb_ov, ps * s1b, st.ctx.stream);
        launch_axpy(d_bar_bb_vv.data() + p0 * vb * vb, fout.bar_bb_vv, ps * vb * vb, st.ctx.stream);
      }

      // 2. Auxiliary-tiled bare 4-virtual DF ladder tau & factor VJPs
      {
        ladder_aot::ucc_df_ladder_tau_vjp_Inputs lin{};
        lin.bar_r2aa = st.d_br2aa.data();
        lin.bar_r2ab = st.d_br2ab.data();
        lin.bar_r2bb = st.d_br2bb.data();
        lin.fit_left_alpha = st.d_ba_vv.data() + p0 * va * va;
        lin.fit_left_beta = st.d_bb_vv.data() + p0 * vb * vb;
        lin.raw_right_alpha = st.d_ba_vv.data() + p0 * va * va;
        lin.raw_right_beta = st.d_bb_vv.data() + p0 * vb * vb;
        const auto lout = ladder_aot::run_ucc_df_ladder_tau_vjp_cuda(
            oa, ob, va, vb, ps, lin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc += ladder_aot::ucc_df_ladder_tau_vjp_contraction_work(oa, ob, va, vb, ps);
        launch_axpy(d_bar_tau_aa.data(), lout.bar_tau_aa, s2aa, st.ctx.stream);
        launch_axpy(d_bar_tau_ab.data(), lout.bar_tau_ab, s2ab, st.ctx.stream);
        launch_axpy(d_bar_tau_bb.data(), lout.bar_tau_bb, s2bb, st.ctx.stream);
      }
      if (do_p) {
        ladder_aot::ucc_df_ladder_factor_vjp_Inputs fin{};
        fin.bar_r2aa = st.d_br2aa.data();
        fin.bar_r2ab = st.d_br2ab.data();
        fin.bar_r2bb = st.d_br2bb.data();
        fin.fit_left_alpha = st.d_ba_vv.data() + p0 * va * va;
        fin.fit_left_beta = st.d_bb_vv.data() + p0 * vb * vb;
        fin.raw_right_alpha = st.d_ba_vv.data() + p0 * va * va;
        fin.raw_right_beta = st.d_bb_vv.data() + p0 * vb * vb;
        fin.tau_aa = st.d_tau_aa.data();
        fin.tau_ab = st.d_tau_ab.data();
        fin.tau_bb = st.d_tau_bb.data();
        const auto fout = ladder_aot::run_ucc_df_ladder_factor_vjp_cuda(
            oa, ob, va, vb, ps, fin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc += ladder_aot::ucc_df_ladder_factor_vjp_contraction_work(oa, ob, va, vb, ps);
        launch_axpy(d_bar_ba_vv.data() + p0 * va * va, fout.bar_fit_left_alpha, ps * va * va,
                    st.ctx.stream);
        launch_axpy(d_bar_ba_vv.data() + p0 * va * va, fout.bar_raw_right_alpha, ps * va * va,
                    st.ctx.stream);
        launch_axpy(d_bar_bb_vv.data() + p0 * vb * vb, fout.bar_fit_left_beta, ps * vb * vb,
                    st.ctx.stream);
        launch_axpy(d_bar_bb_vv.data() + p0 * vb * vb, fout.bar_raw_right_beta, ps * vb * vb,
                    st.ctx.stream);
      }
    }
  }

  bar_t1a.assign(s1a, 0.0);
  bar_t1b.assign(s1b, 0.0);
  bar_t2aa.assign(s2aa, 0.0);
  bar_t2ab.assign(s2ab, 0.0);
  bar_t2bb.assign(s2bb, 0.0);
  bar_tau_aa.assign(s2aa, 0.0);
  bar_tau_ab.assign(s2ab, 0.0);
  bar_tau_bb.assign(s2bb, 0.0);
  download_into(bar_t1a, d_bt1a.data(), st.ctx.stream);
  download_into(bar_t1b, d_bt1b.data(), st.ctx.stream);
  download_into(bar_t2aa, d_bt2aa.data(), st.ctx.stream);
  download_into(bar_t2ab, d_bt2ab.data(), st.ctx.stream);
  download_into(bar_t2bb, d_bt2bb.data(), st.ctx.stream);
  download_into(bar_tau_aa, d_bar_tau_aa.data(), st.ctx.stream);
  download_into(bar_tau_ab, d_bar_tau_ab.data(), st.ctx.stream);
  download_into(bar_tau_bb, d_bar_tau_bb.data(), st.ctx.stream);
  if (do_p && n_aux > 0) {
    h_bba_ov.assign(n_aux * s1a, 0.0);
    h_bba_vv.assign(n_aux * va * va, 0.0);
    h_bbb_ov.assign(n_aux * s1b, 0.0);
    h_bbb_vv.assign(n_aux * vb * vb, 0.0);
    download_into(h_bba_ov, d_bar_ba_ov.data(), st.ctx.stream);
    download_into(h_bba_vv, d_bar_ba_vv.data(), st.ctx.stream);
    download_into(h_bbb_ov, d_bar_bb_ov.data(), st.ctx.stream);
    download_into(h_bbb_vv, d_bar_bb_vv.data(), st.ctx.stream);
  }
  st.ctx.sync_and_check_finite("UhfCcsdCudaEngine::eval_residual_vjp");
  entry_sync_guard.dismiss();

  // Pull back bar_tau -> (bar_t1, bar_t2).
  if (n_aux > 0) {
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < oa; ++j)
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t b = 0; b < va; ++b) {
            const std::size_t idx = ((i * oa + j) * va + a) * va + b;
            const double wt = bar_tau_aa[idx];
            bar_t2aa[idx] += wt;
            if (wt != 0.0) {
              bar_t1a[i * va + a] += wt * t1a[j * va + b];
              bar_t1a[j * va + b] += wt * t1a[i * va + a];
              bar_t1a[i * va + b] -= wt * t1a[j * va + a];
              bar_t1a[j * va + a] -= wt * t1a[i * va + b];
            }
          }
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t a = 0; a < vb; ++a)
          for (std::size_t b = 0; b < vb; ++b) {
            const std::size_t idx = ((i * ob + j) * vb + a) * vb + b;
            const double wt = bar_tau_bb[idx];
            bar_t2bb[idx] += wt;
            if (wt != 0.0) {
              bar_t1b[i * vb + a] += wt * t1b[j * vb + b];
              bar_t1b[j * vb + b] += wt * t1b[i * vb + a];
              bar_t1b[i * vb + b] -= wt * t1b[j * vb + a];
              bar_t1b[j * vb + a] -= wt * t1b[i * vb + b];
            }
          }
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t b = 0; b < vb; ++b) {
            const std::size_t idx = ((i * ob + j) * va + a) * vb + b;
            const double wt = bar_tau_ab[idx];
            bar_t2ab[idx] += wt;
            if (wt != 0.0) {
              bar_t1a[i * va + a] += wt * t1b[j * vb + b];
              bar_t1b[j * vb + b] += wt * t1a[i * va + a];
            }
          }
  }

  if (do_p) {
    auto acc = [](std::span<double> dst, const std::vector<double>& src) {
      for (std::size_t k = 0; k < dst.size(); ++k) dst[k] += src[k];
    };
    acc(bg->bar_foo_a, h_foo_a);
    acc(bg->bar_foo_b, h_foo_b);
    acc(bg->bar_fov_a, h_fov_a);
    acc(bg->bar_fov_b, h_fov_b);
    acc(bg->bar_fvv_a, h_fvv_a);
    acc(bg->bar_fvv_b, h_fvv_b);
    acc(bg->bar_goooo_aa, h_goooo_aa);
    acc(bg->bar_goooo_ab, h_goooo_ab);
    acc(bg->bar_goooo_bb, h_goooo_bb);
    acc(bg->bar_gooov_aa, h_gooov_aa);
    acc(bg->bar_gooov_ab, h_gooov_ab);
    acc(bg->bar_gooov_ba, h_gooov_ba);
    acc(bg->bar_gooov_bb, h_gooov_bb);
    acc(bg->bar_goovv_aa, h_goovv_aa);
    acc(bg->bar_goovv_ab, h_goovv_ab);
    acc(bg->bar_goovv_bb, h_goovv_bb);
    acc(bg->bar_govov_aa, h_govov_aa);
    acc(bg->bar_govov_ab, h_govov_ab);
    acc(bg->bar_govov_ba, h_govov_ba);
    acc(bg->bar_govov_bb, h_govov_bb);
    if (n_aux > 0) {
      acc(bg->bar_ba_ov, h_bba_ov);
      acc(bg->bar_ba_vv, h_bba_vv);
      acc(bg->bar_bb_ov, h_bbb_ov);
      acc(bg->bar_bb_vv, h_bbb_vv);
    }
  }
}

void UhfCcsdCudaEngine::eval_triples(
    std::span<const double> eps_oa, std::span<const double> eps_va, std::span<const double> eps_ob,
    std::span<const double> eps_vb, std::span<const double> t1a, std::span<const double> t1b,
    std::span<const double> t2aa, std::span<const double> t2ab, std::span<const double> t2bb,
    std::span<const double> fov_a, std::span<const double> fov_b, bool do_rev,
    std::span<const double> w_occ_a, std::span<const double> w_occ_b, double& e_total_out,
    std::array<double, 4>& sector_energies_out, std::array<double, 4>& sector_triples_out,
    std::vector<double>& e_occ_a_out, std::vector<double>& e_occ_b_out,
    std::vector<double>* bar_t1a, std::vector<double>* bar_t1b, std::vector<double>* bar_t2aa,
    std::vector<double>* bar_t2ab, std::vector<double>* bar_t2bb, UccsdIntegralCotangentsView* bg,
    std::size_t& work_acc) {
  (void)fov_a;
  (void)fov_b;
  namespace ss_aot = generativeqc::cc::uhf_triples_ss_cuda_aot;
  namespace aab_aot = generativeqc::cc::uhf_triples_aab_cuda_aot;
  auto& st = *impl_;
  const std::size_t oa = st.oa, ob = st.ob, va = st.va, vb = st.vb, n_aux = st.n_aux;

  e_total_out = 0.0;
  sector_energies_out.fill(0.0);
  sector_triples_out.fill(0.0);
  e_occ_a_out.assign(oa, 0.0);
  e_occ_b_out.assign(ob, 0.0);

  // Declare all local device buffers and host DMA buffers before entry_sync_guard
  // so unwinding drains st.ctx.stream before freeing any device or host storage.
  CcDeviceBuffer<double> d_eps_va, d_eps_vb;
  CcDeviceBuffer<double> d_sec_e, d_e_occ_a, d_e_occ_b;
  CcDeviceBuffer<double> d_bt1a, d_bt1b, d_bt2aa, d_bt2ab, d_bt2bb;
  CcDeviceBuffer<double> d_beoa, d_beob, d_beva, d_bevb;
  CcDeviceBuffer<double> d_bfov_a, d_bfov_b;
  CcDeviceBuffer<double> d_bgoovv_aa, d_bgoovv_ab, d_bgoovv_bb;
  CcDeviceBuffer<double> d_bgooov_aa, d_bgooov_ab, d_bgooov_ba, d_bgooov_bb;
  CcDeviceBuffer<double> d_bba_ov, d_bba_vv, d_bbb_ov, d_bbb_vv;
  CcDeviceBuffer<double> d_c_tmp, d_bar_c_tmp;
  CcDeviceBuffer<double> d_t2ba, d_goovv_ba, d_bt2_ba, d_bgoovv_ba;
  std::vector<double> t2ba, goovv_ba;
  std::vector<double> sec_e_h(4, 0.0);
  std::vector<double> h_bt1a, h_bt1b, h_bt2aa, h_bt2ab, h_bt2bb, h_bt2ba;
  std::vector<double> h_beoa, h_beob, h_beva, h_bevb, h_bfov_a, h_bfov_b;
  std::vector<double> h_bgoovv_aa, h_bgoovv_ab, h_bgoovv_bb, h_bgoovv_ba;
  std::vector<double> h_bgooov_aa, h_bgooov_ab, h_bgooov_ba, h_bgooov_bb;
  std::vector<double> h_bba_ov, h_bba_vv, h_bbb_ov, h_bbb_vv;
  StreamSyncOnUnwind entry_sync_guard(st.ctx.stream);
  upload_into(st.d_t1a, t1a, st.ctx.stream);
  upload_into(st.d_t1b, t1b, st.ctx.stream);
  upload_into(st.d_t2aa, t2aa, st.ctx.stream);
  upload_into(st.d_t2ab, t2ab, st.ctx.stream);
  upload_into(st.d_t2bb, t2bb, st.ctx.stream);
  d_eps_va = upload_span(eps_va, st.ctx.stream);
  d_eps_vb = upload_span(eps_vb, st.ctx.stream);

  const double min_eva =
      min_finite_val(eps_va, "singular or non-finite triples energy denominator");
  const double min_evb =
      min_finite_val(eps_vb, "singular or non-finite triples energy denominator");

  d_sec_e = make_zero_buf(4, st.ctx.stream);
  d_e_occ_a = make_zero_buf(oa, st.ctx.stream);
  d_e_occ_b = make_zero_buf(ob, st.ctx.stream);

  if (do_rev) {
    d_bt1a = make_zero_buf(oa * va, st.ctx.stream);
    d_bt1b = make_zero_buf(ob * vb, st.ctx.stream);
    d_bt2aa = make_zero_buf(oa * oa * va * va, st.ctx.stream);
    d_bt2ab = make_zero_buf(oa * ob * va * vb, st.ctx.stream);
    d_bt2bb = make_zero_buf(ob * ob * vb * vb, st.ctx.stream);
    d_beoa = make_zero_buf(oa, st.ctx.stream);
    d_beob = make_zero_buf(ob, st.ctx.stream);
    d_beva = make_zero_buf(va, st.ctx.stream);
    d_bevb = make_zero_buf(vb, st.ctx.stream);
    d_bfov_a = make_zero_buf(oa * va, st.ctx.stream);
    d_bfov_b = make_zero_buf(ob * vb, st.ctx.stream);
    d_bgoovv_aa = make_zero_buf(oa * oa * va * va, st.ctx.stream);
    d_bgoovv_ab = make_zero_buf(oa * ob * va * vb, st.ctx.stream);
    d_bgoovv_bb = make_zero_buf(ob * ob * vb * vb, st.ctx.stream);
    d_bgooov_aa = make_zero_buf(oa * oa * oa * va, st.ctx.stream);
    d_bgooov_ab = make_zero_buf(oa * ob * oa * vb, st.ctx.stream);
    d_bgooov_ba = make_zero_buf(ob * oa * ob * va, st.ctx.stream);
    d_bgooov_bb = make_zero_buf(ob * ob * ob * vb, st.ctx.stream);
    d_bba_ov = make_zero_buf(n_aux * oa * va, st.ctx.stream);
    d_bba_vv = make_zero_buf(n_aux * va * va, st.ctx.stream);
    d_bbb_ov = make_zero_buf(n_aux * ob * vb, st.ctx.stream);
    d_bbb_vv = make_zero_buf(n_aux * vb * vb, st.ctx.stream);
  }

  // Reusable per-occupied O(V^3) chemists' scratch on GPU.
  const std::size_t vmax = std::max(va, vb);
  d_c_tmp = CcDeviceBuffer<double>(vmax * vmax * vmax);
  d_bar_c_tmp = CcDeviceBuffer<double>(do_rev ? vmax * vmax * vmax : 0);

  const double one = 1.0, zero = 0.0;
  auto build_govvv_slab_gpu = [&](std::size_t o_s, std::size_t v_s, std::size_t v_t, std::size_t m,
                                  bool same_spin, const double* d_b_ov_s, const double* d_b_vv_t,
                                  double* d_g_dst) {
    const std::size_t vtt = v_t * v_t;
    if (v_s == 0 || vtt == 0 || n_aux == 0) return;
    cc_col_gemm(st.ctx.blas_ctx.handle(), false, true, static_cast<int>(vtt), static_cast<int>(v_s),
                static_cast<int>(n_aux), one, d_b_vv_t, static_cast<int>(vtt), d_b_ov_s + m * v_s,
                static_cast<int>(o_s * v_s), zero, d_c_tmp.data(), static_cast<int>(vtt),
                "cc_col_gemm uhf triples govvv slab");
    const std::size_t total = v_t * v_s * v_t;
    constexpr unsigned int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    k_c_to_govvv_slab<<<blocks, kThreads, 0, st.ctx.stream>>>(d_c_tmp.data(), d_g_dst, v_s, v_t,
                                                              same_spin);
  };

  auto pullback_govvv_slab_gpu = [&](std::size_t o_s, std::size_t v_s, std::size_t v_t,
                                     std::size_t m, bool same_spin, const double* d_bar_g,
                                     const double* d_b_ov_s, const double* d_b_vv_t,
                                     double* d_bar_b_ov_s, double* d_bar_b_vv_t) {
    const std::size_t vtt = v_t * v_t;
    if (v_s == 0 || vtt == 0 || n_aux == 0) return;
    const std::size_t total = v_s * vtt;
    constexpr unsigned int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    k_bar_govvv_to_bar_c_slab<<<blocks, kThreads, 0, st.ctx.stream>>>(d_bar_g, d_bar_c_tmp.data(),
                                                                      v_s, v_t, same_spin);
    cc_col_gemm(st.ctx.blas_ctx.handle(), true, false, static_cast<int>(v_s),
                static_cast<int>(n_aux), static_cast<int>(vtt), one, d_bar_c_tmp.data(),
                static_cast<int>(vtt), d_b_vv_t, static_cast<int>(vtt), one, d_bar_b_ov_s + m * v_s,
                static_cast<int>(o_s * v_s), "cc_col_gemm uhf triples pullback bar_b_ov");
    cc_col_gemm(st.ctx.blas_ctx.handle(), false, false, static_cast<int>(vtt),
                static_cast<int>(n_aux), static_cast<int>(v_s), one, d_bar_c_tmp.data(),
                static_cast<int>(vtt), d_b_ov_s + m * v_s, static_cast<int>(o_s * v_s), one,
                d_bar_b_vv_t, static_cast<int>(vtt), "cc_col_gemm uhf triples pullback bar_b_vv");
  };

  // Same-spin channels: 0 (aaa) and 3 (bbb).
  auto eval_same_spin_gpu = [&](std::size_t o, std::size_t v, std::span<const double> eps_o,
                                std::span<const double> eps_v, double min_ev, const double* d_eps_v,
                                const double* d_t1, const double* d_t2, const double* d_fov,
                                const double* d_goovv, const double* d_gooov, const double* d_b_ov,
                                const double* d_b_vv, double* d_e_occ_s, std::size_t sec_idx,
                                std::span<const double> w_occ, double* d_bt1, double* d_bt2,
                                double* d_beo, double* d_bev, double* d_bfov, double* d_bgoovv,
                                double* d_bgooov, double* d_bar_b_ov, double* d_bar_b_vv) {
    if (o < 3 || v < 3) return;
    const std::size_t vv = v * v, vvv = v * vv, ov = o * v;
    std::vector<double> eo_sum_h, w_h;
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t j = i + 1; j < o; ++j)
        for (std::size_t k = j + 1; k < o; ++k) {
          const double es = eps_o[i] + eps_o[j] + eps_o[k];
          check_denom_3d_fast(es, eps_v, eps_v, eps_v, min_ev, min_ev, min_ev,
                              "singular or non-finite same-spin triples energy denominator");
          eo_sum_h.push_back(es);
          if (do_rev) {
            w_h.push_back(w_occ.empty() ? 1.0 : ((w_occ[i] + w_occ[j] + w_occ[k]) / 3.0));
          }
        }
    sector_triples_out[sec_idx] = static_cast<double>(eo_sum_h.size());
    CcDeviceBuffer<double> d_eo_sum, d_w;
    CcDeviceBuffer<double> d_gi, d_gj, d_gk, d_bgi, d_bgj;
    StreamSyncOnUnwind channel_guard(st.ctx.stream);
    d_eo_sum = upload_span(eo_sum_h, st.ctx.stream);
    if (do_rev) d_w = upload_span(w_h, st.ctx.stream);

    std::size_t arena_sz = ss_aot::uhf_triple_ss_primal_arena_elements(o, v);
    if (do_rev) arena_sz = std::max(arena_sz, ss_aot::uhf_triple_ss_vjp_arena_elements(o, v));
    st.d_arena.ensure_capacity(arena_sz);
    const std::size_t p_work = ss_aot::uhf_triple_ss_primal_contraction_work(o, v);
    const std::size_t v_work = do_rev ? ss_aot::uhf_triple_ss_vjp_contraction_work(o, v) : 0;

    d_gi = CcDeviceBuffer<double>(vvv);
    d_gj = CcDeviceBuffer<double>(vvv);
    d_gk = CcDeviceBuffer<double>(vvv);
    if (do_rev) {
      d_bgi = CcDeviceBuffer<double>(vvv);
      d_bgj = CcDeviceBuffer<double>(vvv);
    }

    std::size_t idx = 0;
    for (std::size_t i = 0; i < o; ++i) {
      build_govvv_slab_gpu(o, v, v, i, true, d_b_ov, d_b_vv, d_gi.data());
      if (do_rev)
        check_cuda(cudaMemsetAsync(d_bgi.data(), 0, vvv * sizeof(double), st.ctx.stream),
                   "zero d_bgi");
      for (std::size_t j = i + 1; j < o; ++j) {
        build_govvv_slab_gpu(o, v, v, j, true, d_b_ov, d_b_vv, d_gj.data());
        if (do_rev)
          check_cuda(cudaMemsetAsync(d_bgj.data(), 0, vvv * sizeof(double), st.ctx.stream),
                     "zero d_bgj");
        for (std::size_t k = j + 1; k < o; ++k) {
          build_govvv_slab_gpu(o, v, v, k, true, d_b_ov, d_b_vv, d_gk.data());
          ss_aot::uhf_triple_ss_primal_Inputs pin{};
          pin.e_o_sum = d_eo_sum.data() + idx;
          pin.eps_v = d_eps_v;
          pin.fov_i = d_fov + i * v;
          pin.fov_j = d_fov + j * v;
          pin.fov_k = d_fov + k * v;
          pin.gooov_ij = d_gooov + (i * o + j) * ov;
          pin.gooov_jk = d_gooov + (j * o + k) * ov;
          pin.gooov_ki = d_gooov + (k * o + i) * ov;
          pin.goovv_ij = d_goovv + (i * o + j) * vv;
          pin.goovv_jk = d_goovv + (j * o + k) * vv;
          pin.goovv_ki = d_goovv + (k * o + i) * vv;
          pin.govvv_i = d_gi.data();
          pin.govvv_j = d_gj.data();
          pin.govvv_k = d_gk.data();
          pin.t1_i = d_t1 + i * v;
          pin.t1_j = d_t1 + j * v;
          pin.t1_k = d_t1 + k * v;
          pin.t2_i = d_t2 + i * o * vv;
          pin.t2_j = d_t2 + j * o * vv;
          pin.t2_k = d_t2 + k * o * vv;
          pin.t2_ij = d_t2 + (i * o + j) * vv;
          pin.t2_jk = d_t2 + (j * o + k) * vv;
          pin.t2_ki = d_t2 + (k * o + i) * vv;
          const auto pout = ss_aot::run_uhf_triple_ss_primal_cuda(
              o, v, pin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
              st.ctx.stream, st.ctx.d_nonfinite.data());
          k_cc_accum_uhf_triple_energy<<<1, 1, 0, st.ctx.stream>>>(
              pout.e_triple, i, j, k, d_sec_e.data() + sec_idx, d_e_occ_s, d_e_occ_s);
          work_acc += p_work;

          if (do_rev) {
            ss_aot::uhf_triple_ss_vjp_Inputs vin{};
            vin.bar_e_triple = d_w.data() + idx;
            vin.e_o_sum = pin.e_o_sum;
            vin.eps_v = pin.eps_v;
            vin.fov_i = pin.fov_i;
            vin.fov_j = pin.fov_j;
            vin.fov_k = pin.fov_k;
            vin.gooov_ij = pin.gooov_ij;
            vin.gooov_jk = pin.gooov_jk;
            vin.gooov_ki = pin.gooov_ki;
            vin.goovv_ij = pin.goovv_ij;
            vin.goovv_jk = pin.goovv_jk;
            vin.goovv_ki = pin.goovv_ki;
            vin.govvv_i = pin.govvv_i;
            vin.govvv_j = pin.govvv_j;
            vin.govvv_k = pin.govvv_k;
            vin.t1_i = pin.t1_i;
            vin.t1_j = pin.t1_j;
            vin.t1_k = pin.t1_k;
            vin.t2_i = pin.t2_i;
            vin.t2_j = pin.t2_j;
            vin.t2_k = pin.t2_k;
            vin.t2_ij = pin.t2_ij;
            vin.t2_jk = pin.t2_jk;
            vin.t2_ki = pin.t2_ki;
            const auto vout = ss_aot::run_uhf_triple_ss_vjp_cuda(
                o, v, vin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
                st.ctx.stream, st.ctx.d_nonfinite.data());
            work_acc += v_work;
            k_cc_accum_diag_o_triple<<<1, 1, 0, st.ctx.stream>>>(vout.bar_e_o_sum, i, j, k, d_beo,
                                                                 d_beo);
            launch_axpy(d_bev, vout.bar_eps_v, v, st.ctx.stream);
            launch_axpy(d_bfov + i * v, vout.bar_fov_i, v, st.ctx.stream);
            launch_axpy(d_bfov + j * v, vout.bar_fov_j, v, st.ctx.stream);
            launch_axpy(d_bfov + k * v, vout.bar_fov_k, v, st.ctx.stream);
            launch_axpy(d_bgooov + (i * o + j) * ov, vout.bar_gooov_ij, ov, st.ctx.stream);
            launch_axpy(d_bgooov + (j * o + k) * ov, vout.bar_gooov_jk, ov, st.ctx.stream);
            launch_axpy(d_bgooov + (k * o + i) * ov, vout.bar_gooov_ki, ov, st.ctx.stream);
            launch_axpy(d_bgoovv + (i * o + j) * vv, vout.bar_goovv_ij, vv, st.ctx.stream);
            launch_axpy(d_bgoovv + (j * o + k) * vv, vout.bar_goovv_jk, vv, st.ctx.stream);
            launch_axpy(d_bgoovv + (k * o + i) * vv, vout.bar_goovv_ki, vv, st.ctx.stream);
            launch_axpy(d_bgi.data(), vout.bar_govvv_i, vvv, st.ctx.stream);
            launch_axpy(d_bgj.data(), vout.bar_govvv_j, vvv, st.ctx.stream);
            pullback_govvv_slab_gpu(o, v, v, k, true, vout.bar_govvv_k, d_b_ov, d_b_vv, d_bar_b_ov,
                                    d_bar_b_vv);
            launch_axpy(d_bt1 + i * v, vout.bar_t1_i, v, st.ctx.stream);
            launch_axpy(d_bt1 + j * v, vout.bar_t1_j, v, st.ctx.stream);
            launch_axpy(d_bt1 + k * v, vout.bar_t1_k, v, st.ctx.stream);
            launch_axpy(d_bt2 + i * o * vv, vout.bar_t2_i, o * vv, st.ctx.stream);
            launch_axpy(d_bt2 + j * o * vv, vout.bar_t2_j, o * vv, st.ctx.stream);
            launch_axpy(d_bt2 + k * o * vv, vout.bar_t2_k, o * vv, st.ctx.stream);
            launch_axpy(d_bt2 + (i * o + j) * vv, vout.bar_t2_ij, vv, st.ctx.stream);
            launch_axpy(d_bt2 + (j * o + k) * vv, vout.bar_t2_jk, vv, st.ctx.stream);
            launch_axpy(d_bt2 + (k * o + i) * vv, vout.bar_t2_ki, vv, st.ctx.stream);
          }
          ++idx;
        }
        if (do_rev) {
          pullback_govvv_slab_gpu(o, v, v, j, true, d_bgj.data(), d_b_ov, d_b_vv, d_bar_b_ov,
                                  d_bar_b_vv);
        }
      }
      if (do_rev) {
        pullback_govvv_slab_gpu(o, v, v, i, true, d_bgi.data(), d_b_ov, d_b_vv, d_bar_b_ov,
                                d_bar_b_vv);
      }
    }
    // Drain queued kernels and H2D DMAs before channel-local device and host
    // buffers (d_eo_sum, d_w, d_gi/gj/gk/bgi/bgj, eo_sum_h, w_h) are freed.
    check_cuda(cudaStreamSynchronize(st.ctx.stream), "UhfCcsdCudaEngine::eval_triples(same-spin)");
    channel_guard.dismiss();
  };

  // Channel 0: aaa
  eval_same_spin_gpu(oa, va, eps_oa, eps_va, min_eva, d_eps_va.data(), st.d_t1a.data(),
                     st.d_t2aa.data(), st.d_fov_a.data(), st.d_goovv_aa.data(),
                     st.d_gooov_aa.data(), st.d_ba_ov.data(), st.d_ba_vv.data(), d_e_occ_a.data(),
                     0, w_occ_a, d_bt1a.data(), d_bt2aa.data(), d_beoa.data(), d_beva.data(),
                     d_bfov_a.data(), d_bgoovv_aa.data(), d_bgooov_aa.data(), d_bba_ov.data(),
                     d_bba_vv.data());

  // Channel 3: bbb
  eval_same_spin_gpu(ob, vb, eps_ob, eps_vb, min_evb, d_eps_vb.data(), st.d_t1b.data(),
                     st.d_t2bb.data(), st.d_fov_b.data(), st.d_goovv_bb.data(),
                     st.d_gooov_bb.data(), st.d_bb_ov.data(), st.d_bb_vv.data(), d_e_occ_b.data(),
                     3, w_occ_b, d_bt1b.data(), d_bt2bb.data(), d_beob.data(), d_bevb.data(),
                     d_bfov_b.data(), d_bgoovv_bb.data(), d_bgooov_bb.data(), d_bbb_ov.data(),
                     d_bbb_vv.data());

  // Mixed-spin channels: 1 (aab) and 2 (abb via spin-flip).
  auto eval_mixed_gpu = [&](std::size_t omaj, std::size_t omin, std::size_t vmaj, std::size_t vmin,
                            std::span<const double> eps_omaj, std::span<const double> eps_omin,
                            std::span<const double> eps_vmaj, std::span<const double> eps_vmin,
                            double min_evmaj, double min_evmin, const double* d_eps_vmaj,
                            const double* d_eps_vmin, const double* d_t1_maj,
                            const double* d_t1_min, const double* d_fov_maj,
                            const double* d_fov_min, const double* d_t2_mm,
                            std::span<const double> t2_mn_host, const double* d_t2_mn,
                            const double* d_goovv_mm, const double* d_goovv_mn,
                            const double* d_gooov_mm, const double* d_gooov_mn,
                            const double* d_gooov_nm, const double* d_b_ov_maj,
                            const double* d_b_vv_maj, const double* d_b_ov_min,
                            const double* d_b_vv_min, double* d_e_occ_maj, double* d_e_occ_min,
                            std::size_t sec_idx, std::span<const double> w_maj,
                            std::span<const double> w_min, double* d_bt1_maj, double* d_bt1_min,
                            double* d_bfov_maj, double* d_bfov_min, double* d_beo_maj,
                            double* d_beo_min, double* d_bev_maj, double* d_bev_min,
                            double* d_bt2_mm, double* d_bt2_mn, double* d_bgoovv_mm,
                            double* d_bgoovv_mn, double* d_bgooov_mm, double* d_bgooov_mn,
                            double* d_bgooov_nm, double* d_bar_b_ov_maj, double* d_bar_b_vv_maj,
                            double* d_bar_b_ov_min, double* d_bar_b_vv_min) {
    if (omaj < 2 || omin < 1 || vmaj < 2 || vmin < 1) return;
    const std::size_t vmm = vmaj * vmaj, vmn = vmaj * vmin;
    const std::size_t vmmm = vmm * vmaj, vmn_n = vmin * vmn, vnm_m = vmaj * vmin * vmaj;
    const std::size_t om_vm = omaj * vmaj, om_vn = omaj * vmin, on_vm = omin * vmaj;

    std::vector<double> eo_sum_h, w_h;
    for (std::size_t i = 0; i < omaj; ++i)
      for (std::size_t j = i + 1; j < omaj; ++j)
        for (std::size_t k = 0; k < omin; ++k) {
          const double es = eps_omaj[i] + eps_omaj[j] + eps_omin[k];
          check_denom_3d_fast(es, eps_vmaj, eps_vmaj, eps_vmin, min_evmaj, min_evmaj, min_evmin,
                              "singular or non-finite mixed-spin triples energy denominator");
          eo_sum_h.push_back(es);
          if (do_rev) {
            w_h.push_back(
                (w_maj.empty() || w_min.empty()) ? 1.0 : ((w_maj[i] + w_maj[j] + w_min[k]) / 3.0));
          }
        }
    sector_triples_out[sec_idx] = static_cast<double>(eo_sum_h.size());
    std::vector<double> t2_mn_by_k(omin * omaj * vmn, 0.0);
    for (std::size_t i = 0; i < omaj; ++i)
      for (std::size_t k = 0; k < omin; ++k)
        std::copy_n(t2_mn_host.data() + (i * omin + k) * vmn, vmn,
                    t2_mn_by_k.data() + (k * omaj + i) * vmn);

    CcDeviceBuffer<double> d_eo_sum, d_w, d_t2_mn_by_k, d_bt2_mn_by_k;
    CcDeviceBuffer<double> d_gaa_i, d_gab_i, d_gaa_j, d_gab_j, d_gba_k;
    CcDeviceBuffer<double> d_bgaa_i, d_bgab_i, d_bgaa_j, d_bgab_j;
    StreamSyncOnUnwind channel_guard(st.ctx.stream);
    d_eo_sum = upload_span(eo_sum_h, st.ctx.stream);
    if (do_rev) d_w = upload_span(w_h, st.ctx.stream);
    d_t2_mn_by_k = upload_span(t2_mn_by_k, st.ctx.stream);
    if (do_rev) d_bt2_mn_by_k = make_zero_buf(omin * omaj * vmn, st.ctx.stream);

    std::size_t arena_sz = aab_aot::uhf_triple_aab_primal_arena_elements(omaj, omin, vmaj, vmin);
    if (do_rev) {
      arena_sz =
          std::max(arena_sz, aab_aot::uhf_triple_aab_vjp_arena_elements(omaj, omin, vmaj, vmin));
    }
    st.d_arena.ensure_capacity(arena_sz);
    const std::size_t p_work =
        aab_aot::uhf_triple_aab_primal_contraction_work(omaj, omin, vmaj, vmin);
    const std::size_t v_work =
        do_rev ? aab_aot::uhf_triple_aab_vjp_contraction_work(omaj, omin, vmaj, vmin) : 0;

    d_gaa_i = CcDeviceBuffer<double>(vmmm);
    d_gab_i = CcDeviceBuffer<double>(vmn_n);
    d_gaa_j = CcDeviceBuffer<double>(vmmm);
    d_gab_j = CcDeviceBuffer<double>(vmn_n);
    d_gba_k = CcDeviceBuffer<double>(vnm_m);
    if (do_rev) {
      d_bgaa_i = CcDeviceBuffer<double>(vmmm);
      d_bgab_i = CcDeviceBuffer<double>(vmn_n);
      d_bgaa_j = CcDeviceBuffer<double>(vmmm);
      d_bgab_j = CcDeviceBuffer<double>(vmn_n);
    }

    std::size_t idx = 0;
    for (std::size_t i = 0; i < omaj; ++i) {
      build_govvv_slab_gpu(omaj, vmaj, vmaj, i, true, d_b_ov_maj, d_b_vv_maj, d_gaa_i.data());
      build_govvv_slab_gpu(omaj, vmaj, vmin, i, false, d_b_ov_maj, d_b_vv_min, d_gab_i.data());
      if (do_rev) {
        check_cuda(cudaMemsetAsync(d_bgaa_i.data(), 0, vmmm * sizeof(double), st.ctx.stream),
                   "zero d_bgaa_i");
        check_cuda(cudaMemsetAsync(d_bgab_i.data(), 0, vmn_n * sizeof(double), st.ctx.stream),
                   "zero d_bgab_i");
      }
      for (std::size_t j = i + 1; j < omaj; ++j) {
        build_govvv_slab_gpu(omaj, vmaj, vmaj, j, true, d_b_ov_maj, d_b_vv_maj, d_gaa_j.data());
        build_govvv_slab_gpu(omaj, vmaj, vmin, j, false, d_b_ov_maj, d_b_vv_min, d_gab_j.data());
        if (do_rev) {
          check_cuda(cudaMemsetAsync(d_bgaa_j.data(), 0, vmmm * sizeof(double), st.ctx.stream),
                     "zero d_bgaa_j");
          check_cuda(cudaMemsetAsync(d_bgab_j.data(), 0, vmn_n * sizeof(double), st.ctx.stream),
                     "zero d_bgab_j");
        }
        for (std::size_t k = 0; k < omin; ++k) {
          build_govvv_slab_gpu(omin, vmin, vmaj, k, false, d_b_ov_min, d_b_vv_maj, d_gba_k.data());
          aab_aot::uhf_triple_aab_primal_Inputs pin{};
          pin.e_o_sum = d_eo_sum.data() + idx;
          pin.eps_va = d_eps_vmaj;
          pin.eps_vb = d_eps_vmin;
          pin.fov_a_i = d_fov_maj + i * vmaj;
          pin.fov_a_j = d_fov_maj + j * vmaj;
          pin.fov_b_k = d_fov_min + k * vmin;
          pin.gooov_aa_ij = d_gooov_mm + (i * omaj + j) * om_vm;
          pin.gooov_ab_ik = d_gooov_mn + (i * omin + k) * om_vn;
          pin.gooov_ab_jk = d_gooov_mn + (j * omin + k) * om_vn;
          pin.gooov_ba_ki = d_gooov_nm + (k * omaj + i) * on_vm;
          pin.gooov_ba_kj = d_gooov_nm + (k * omaj + j) * on_vm;
          pin.goovv_aa_ij = d_goovv_mm + (i * omaj + j) * vmm;
          pin.goovv_ab_ik = d_goovv_mn + (i * omin + k) * vmn;
          pin.goovv_ab_jk = d_goovv_mn + (j * omin + k) * vmn;
          pin.govvv_aa_i = d_gaa_i.data();
          pin.govvv_aa_j = d_gaa_j.data();
          pin.govvv_ab_i = d_gab_i.data();
          pin.govvv_ab_j = d_gab_j.data();
          pin.govvv_ba_k = d_gba_k.data();
          pin.t1a_i = d_t1_maj + i * vmaj;
          pin.t1a_j = d_t1_maj + j * vmaj;
          pin.t1b_k = d_t1_min + k * vmin;
          pin.t2aa_i = d_t2_mm + i * omaj * vmm;
          pin.t2aa_ij = d_t2_mm + (i * omaj + j) * vmm;
          pin.t2aa_j = d_t2_mm + j * omaj * vmm;
          pin.t2ab_i = d_t2_mn + i * omin * vmn;
          pin.t2ab_ik = d_t2_mn + (i * omin + k) * vmn;
          pin.t2ab_j = d_t2_mn + j * omin * vmn;
          pin.t2ab_jk = d_t2_mn + (j * omin + k) * vmn;
          pin.t2ab_k = d_t2_mn_by_k.data() + k * omaj * vmn;

          const auto pout = aab_aot::run_uhf_triple_aab_primal_cuda(
              omaj, omin, vmaj, vmin, pin, st.d_arena.data(), st.d_arena.size(),
              st.ctx.blas_ctx.handle(), st.ctx.stream, st.ctx.d_nonfinite.data());
          k_cc_accum_uhf_triple_energy<<<1, 1, 0, st.ctx.stream>>>(
              pout.e_triple, i, j, k, d_sec_e.data() + sec_idx, d_e_occ_maj, d_e_occ_min);
          work_acc += p_work;

          if (do_rev) {
            aab_aot::uhf_triple_aab_vjp_Inputs vin{};
            vin.bar_e_triple = d_w.data() + idx;
            vin.e_o_sum = pin.e_o_sum;
            vin.eps_va = pin.eps_va;
            vin.eps_vb = pin.eps_vb;
            vin.fov_a_i = pin.fov_a_i;
            vin.fov_a_j = pin.fov_a_j;
            vin.fov_b_k = pin.fov_b_k;
            vin.gooov_aa_ij = pin.gooov_aa_ij;
            vin.gooov_ab_ik = pin.gooov_ab_ik;
            vin.gooov_ab_jk = pin.gooov_ab_jk;
            vin.gooov_ba_ki = pin.gooov_ba_ki;
            vin.gooov_ba_kj = pin.gooov_ba_kj;
            vin.goovv_aa_ij = pin.goovv_aa_ij;
            vin.goovv_ab_ik = pin.goovv_ab_ik;
            vin.goovv_ab_jk = pin.goovv_ab_jk;
            vin.govvv_aa_i = pin.govvv_aa_i;
            vin.govvv_aa_j = pin.govvv_aa_j;
            vin.govvv_ab_i = pin.govvv_ab_i;
            vin.govvv_ab_j = pin.govvv_ab_j;
            vin.govvv_ba_k = pin.govvv_ba_k;
            vin.t1a_i = pin.t1a_i;
            vin.t1a_j = pin.t1a_j;
            vin.t1b_k = pin.t1b_k;
            vin.t2aa_i = pin.t2aa_i;
            vin.t2aa_ij = pin.t2aa_ij;
            vin.t2aa_j = pin.t2aa_j;
            vin.t2ab_i = pin.t2ab_i;
            vin.t2ab_ik = pin.t2ab_ik;
            vin.t2ab_j = pin.t2ab_j;
            vin.t2ab_jk = pin.t2ab_jk;
            vin.t2ab_k = pin.t2ab_k;
            const auto vout = aab_aot::run_uhf_triple_aab_vjp_cuda(
                omaj, omin, vmaj, vmin, vin, st.d_arena.data(), st.d_arena.size(),
                st.ctx.blas_ctx.handle(), st.ctx.stream, st.ctx.d_nonfinite.data());
            work_acc += v_work;

            k_cc_accum_diag_o_triple<<<1, 1, 0, st.ctx.stream>>>(vout.bar_e_o_sum, i, j, k,
                                                                 d_beo_maj, d_beo_min);
            launch_axpy(d_bev_maj, vout.bar_eps_va, vmaj, st.ctx.stream);
            launch_axpy(d_bev_min, vout.bar_eps_vb, vmin, st.ctx.stream);
            launch_axpy(d_bfov_maj + i * vmaj, vout.bar_fov_a_i, vmaj, st.ctx.stream);
            launch_axpy(d_bfov_maj + j * vmaj, vout.bar_fov_a_j, vmaj, st.ctx.stream);
            launch_axpy(d_bfov_min + k * vmin, vout.bar_fov_b_k, vmin, st.ctx.stream);
            launch_axpy(d_bgooov_mm + (i * omaj + j) * om_vm, vout.bar_gooov_aa_ij, om_vm,
                        st.ctx.stream);
            launch_axpy(d_bgooov_mn + (i * omin + k) * om_vn, vout.bar_gooov_ab_ik, om_vn,
                        st.ctx.stream);
            launch_axpy(d_bgooov_mn + (j * omin + k) * om_vn, vout.bar_gooov_ab_jk, om_vn,
                        st.ctx.stream);
            launch_axpy(d_bgooov_nm + (k * omaj + i) * on_vm, vout.bar_gooov_ba_ki, on_vm,
                        st.ctx.stream);
            launch_axpy(d_bgooov_nm + (k * omaj + j) * on_vm, vout.bar_gooov_ba_kj, on_vm,
                        st.ctx.stream);
            launch_axpy(d_bgoovv_mm + (i * omaj + j) * vmm, vout.bar_goovv_aa_ij, vmm,
                        st.ctx.stream);
            launch_axpy(d_bgoovv_mn + (i * omin + k) * vmn, vout.bar_goovv_ab_ik, vmn,
                        st.ctx.stream);
            launch_axpy(d_bgoovv_mn + (j * omin + k) * vmn, vout.bar_goovv_ab_jk, vmn,
                        st.ctx.stream);
            launch_axpy(d_bgaa_i.data(), vout.bar_govvv_aa_i, vmmm, st.ctx.stream);
            launch_axpy(d_bgaa_j.data(), vout.bar_govvv_aa_j, vmmm, st.ctx.stream);
            launch_axpy(d_bgab_i.data(), vout.bar_govvv_ab_i, vmn_n, st.ctx.stream);
            launch_axpy(d_bgab_j.data(), vout.bar_govvv_ab_j, vmn_n, st.ctx.stream);
            pullback_govvv_slab_gpu(omin, vmin, vmaj, k, false, vout.bar_govvv_ba_k, d_b_ov_min,
                                    d_b_vv_maj, d_bar_b_ov_min, d_bar_b_vv_maj);
            launch_axpy(d_bt1_maj + i * vmaj, vout.bar_t1a_i, vmaj, st.ctx.stream);
            launch_axpy(d_bt1_maj + j * vmaj, vout.bar_t1a_j, vmaj, st.ctx.stream);
            launch_axpy(d_bt1_min + k * vmin, vout.bar_t1b_k, vmin, st.ctx.stream);
            launch_axpy(d_bt2_mm + i * omaj * vmm, vout.bar_t2aa_i, omaj * vmm, st.ctx.stream);
            launch_axpy(d_bt2_mm + (i * omaj + j) * vmm, vout.bar_t2aa_ij, vmm, st.ctx.stream);
            launch_axpy(d_bt2_mm + j * omaj * vmm, vout.bar_t2aa_j, omaj * vmm, st.ctx.stream);
            launch_axpy(d_bt2_mn + i * omin * vmn, vout.bar_t2ab_i, omin * vmn, st.ctx.stream);
            launch_axpy(d_bt2_mn + (i * omin + k) * vmn, vout.bar_t2ab_ik, vmn, st.ctx.stream);
            launch_axpy(d_bt2_mn + j * omin * vmn, vout.bar_t2ab_j, omin * vmn, st.ctx.stream);
            launch_axpy(d_bt2_mn + (j * omin + k) * vmn, vout.bar_t2ab_jk, vmn, st.ctx.stream);
            launch_axpy(d_bt2_mn_by_k.data() + k * omaj * vmn, vout.bar_t2ab_k, omaj * vmn,
                        st.ctx.stream);
          }
          ++idx;
        }
        if (do_rev) {
          pullback_govvv_slab_gpu(omaj, vmaj, vmaj, j, true, d_bgaa_j.data(), d_b_ov_maj,
                                  d_b_vv_maj, d_bar_b_ov_maj, d_bar_b_vv_maj);
          pullback_govvv_slab_gpu(omaj, vmaj, vmin, j, false, d_bgab_j.data(), d_b_ov_maj,
                                  d_b_vv_min, d_bar_b_ov_maj, d_bar_b_vv_min);
        }
      }
      if (do_rev) {
        pullback_govvv_slab_gpu(omaj, vmaj, vmaj, i, true, d_bgaa_i.data(), d_b_ov_maj, d_b_vv_maj,
                                d_bar_b_ov_maj, d_bar_b_vv_maj);
        pullback_govvv_slab_gpu(omaj, vmaj, vmin, i, false, d_bgab_i.data(), d_b_ov_maj, d_b_vv_min,
                                d_bar_b_ov_maj, d_bar_b_vv_min);
      }
    }
    if (do_rev) {
      for (std::size_t i = 0; i < omaj; ++i)
        for (std::size_t k = 0; k < omin; ++k)
          launch_axpy(d_bt2_mn + (i * omin + k) * vmn, d_bt2_mn_by_k.data() + (k * omaj + i) * vmn,
                      vmn, st.ctx.stream);
    }
    // Drain queued kernels and H2D DMAs before channel-local device and host
    // buffers are freed on lambda return.
    check_cuda(cudaStreamSynchronize(st.ctx.stream), "UhfCcsdCudaEngine::eval_triples(mixed-spin)");
    channel_guard.dismiss();
  };

  // Channel 1: aab (direct)
  eval_mixed_gpu(
      oa, ob, va, vb, eps_oa, eps_ob, eps_va, eps_vb, min_eva, min_evb, d_eps_va.data(),
      d_eps_vb.data(), st.d_t1a.data(), st.d_t1b.data(), st.d_fov_a.data(), st.d_fov_b.data(),
      st.d_t2aa.data(), t2ab, st.d_t2ab.data(), st.d_goovv_aa.data(), st.d_goovv_ab.data(),
      st.d_gooov_aa.data(), st.d_gooov_ab.data(), st.d_gooov_ba.data(), st.d_ba_ov.data(),
      st.d_ba_vv.data(), st.d_bb_ov.data(), st.d_bb_vv.data(), d_e_occ_a.data(), d_e_occ_b.data(),
      1, w_occ_a, w_occ_b, d_bt1a.data(), d_bt1b.data(), d_bfov_a.data(), d_bfov_b.data(),
      d_beoa.data(), d_beob.data(), d_beva.data(), d_bevb.data(), d_bt2aa.data(), d_bt2ab.data(),
      d_bgoovv_aa.data(), d_bgoovv_ab.data(), d_bgooov_aa.data(), d_bgooov_ab.data(),
      d_bgooov_ba.data(), d_bba_ov.data(), d_bba_vv.data(), d_bbb_ov.data(), d_bbb_vv.data());

  // Channel 2: abb via exact alpha<->beta spin flip.
  // Host and device spin-flipped buffers are declared above entry_sync_guard so
  // async transfers and eval_mixed_gpu kernels never outlive them.
  if (ob >= 2 && oa >= 1 && vb >= 2 && va >= 1) {
    t2ba.assign(ob * oa * vb * va, 0.0);
    std::vector<double> goovv_ab_host(oa * ob * va * vb, 0.0);
    {
      StreamSyncOnUnwind pre_abb_guard(st.ctx.stream);
      download_into(goovv_ab_host, st.d_goovv_ab.data(), st.ctx.stream);
      st.ctx.sync_and_check_finite("UhfCcsdCudaEngine::eval_triples(pre-abb)");
      pre_abb_guard.dismiss();
    }
    goovv_ba.assign(ob * oa * vb * va, 0.0);
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t k = 0; k < ob; ++k)
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t c = 0; c < vb; ++c) {
            const std::size_t ab_idx = ((i * ob + k) * va + a) * vb + c;
            const std::size_t ba_idx = ((k * oa + i) * vb + c) * va + a;
            t2ba[ba_idx] = t2ab[ab_idx];
            goovv_ba[ba_idx] = goovv_ab_host[ab_idx];
          }
    d_t2ba = upload_span(t2ba, st.ctx.stream);
    d_goovv_ba = upload_span(goovv_ba, st.ctx.stream);
    if (do_rev) {
      d_bt2_ba = make_zero_buf(ob * oa * vb * va, st.ctx.stream);
      d_bgoovv_ba = make_zero_buf(ob * oa * vb * va, st.ctx.stream);
    }
    eval_mixed_gpu(
        ob, oa, vb, va, eps_ob, eps_oa, eps_vb, eps_va, min_evb, min_eva, d_eps_vb.data(),
        d_eps_va.data(), st.d_t1b.data(), st.d_t1a.data(), st.d_fov_b.data(), st.d_fov_a.data(),
        st.d_t2bb.data(), t2ba, d_t2ba.data(), st.d_goovv_bb.data(), d_goovv_ba.data(),
        st.d_gooov_bb.data(), st.d_gooov_ba.data(), st.d_gooov_ab.data(), st.d_bb_ov.data(),
        st.d_bb_vv.data(), st.d_ba_ov.data(), st.d_ba_vv.data(), d_e_occ_b.data(), d_e_occ_a.data(),
        2, w_occ_b, w_occ_a, d_bt1b.data(), d_bt1a.data(), d_bfov_b.data(), d_bfov_a.data(),
        d_beob.data(), d_beoa.data(), d_bevb.data(), d_beva.data(), d_bt2bb.data(), d_bt2_ba.data(),
        d_bgoovv_bb.data(), d_bgoovv_ba.data(), d_bgooov_bb.data(), d_bgooov_ba.data(),
        d_bgooov_ab.data(), d_bbb_ov.data(), d_bbb_vv.data(), d_bba_ov.data(), d_bba_vv.data());
  }

  download_into(sec_e_h, d_sec_e.data(), st.ctx.stream);
  download_into(e_occ_a_out, d_e_occ_a.data(), st.ctx.stream);
  download_into(e_occ_b_out, d_e_occ_b.data(), st.ctx.stream);
  if (do_rev) {
    auto dl = [&](std::vector<double>& h, const CcDeviceBuffer<double>& d) {
      h.assign(d.size(), 0.0);
      download_into(h, d.data(), st.ctx.stream);
    };
    dl(h_bt1a, d_bt1a);
    dl(h_bt1b, d_bt1b);
    dl(h_bt2aa, d_bt2aa);
    dl(h_bt2ab, d_bt2ab);
    dl(h_bt2bb, d_bt2bb);
    dl(h_bt2ba, d_bt2_ba);
    dl(h_beoa, d_beoa);
    dl(h_beob, d_beob);
    dl(h_beva, d_beva);
    dl(h_bevb, d_bevb);
    dl(h_bfov_a, d_bfov_a);
    dl(h_bfov_b, d_bfov_b);
    dl(h_bgoovv_aa, d_bgoovv_aa);
    dl(h_bgoovv_ab, d_bgoovv_ab);
    dl(h_bgoovv_bb, d_bgoovv_bb);
    dl(h_bgoovv_ba, d_bgoovv_ba);
    dl(h_bgooov_aa, d_bgooov_aa);
    dl(h_bgooov_ab, d_bgooov_ab);
    dl(h_bgooov_ba, d_bgooov_ba);
    dl(h_bgooov_bb, d_bgooov_bb);
    dl(h_bba_ov, d_bba_ov);
    dl(h_bba_vv, d_bba_vv);
    dl(h_bbb_ov, d_bbb_ov);
    dl(h_bbb_vv, d_bbb_vv);
  }
  st.ctx.sync_and_check_finite("UhfCcsdCudaEngine::eval_triples");
  entry_sync_guard.dismiss();

  for (std::size_t s = 0; s < 4; ++s) {
    sector_energies_out[s] = sec_e_h[s];
    e_total_out += sec_e_h[s];
  }

  if (do_rev) {
    auto acc_vec = [](std::vector<double>& dst, const std::vector<double>& src) {
      for (std::size_t k = 0; k < src.size(); ++k) dst[k] += src[k];
    };
    auto acc_span = [](std::span<double> dst, const std::vector<double>& src) {
      for (std::size_t k = 0; k < src.size(); ++k) dst[k] += src[k];
    };
    acc_vec(*bar_t1a, h_bt1a);
    acc_vec(*bar_t1b, h_bt1b);
    acc_vec(*bar_t2aa, h_bt2aa);
    acc_vec(*bar_t2ab, h_bt2ab);
    acc_vec(*bar_t2bb, h_bt2bb);
    for (std::size_t i = 0; i < oa; ++i) bg->bar_foo_a[i * oa + i] += h_beoa[i];
    for (std::size_t i = 0; i < ob; ++i) bg->bar_foo_b[i * ob + i] += h_beob[i];
    for (std::size_t a = 0; a < va; ++a) bg->bar_fvv_a[a * va + a] += h_beva[a];
    for (std::size_t c = 0; c < vb; ++c) bg->bar_fvv_b[c * vb + c] += h_bevb[c];
    acc_span(bg->bar_fov_a, h_bfov_a);
    acc_span(bg->bar_fov_b, h_bfov_b);
    acc_span(bg->bar_goovv_aa, h_bgoovv_aa);
    acc_span(bg->bar_goovv_ab, h_bgoovv_ab);
    acc_span(bg->bar_goovv_bb, h_bgoovv_bb);
    acc_span(bg->bar_gooov_aa, h_bgooov_aa);
    acc_span(bg->bar_gooov_ab, h_bgooov_ab);
    acc_span(bg->bar_gooov_ba, h_bgooov_ba);
    acc_span(bg->bar_gooov_bb, h_bgooov_bb);
    acc_span(bg->bar_ba_ov, h_bba_ov);
    acc_span(bg->bar_ba_vv, h_bba_vv);
    acc_span(bg->bar_bb_ov, h_bbb_ov);
    acc_span(bg->bar_bb_vv, h_bbb_vv);
    if (!h_bt2ba.empty()) {
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t k = 0; k < ob; ++k)
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t c = 0; c < vb; ++c) {
              const std::size_t ab_idx = ((i * ob + k) * va + a) * vb + c;
              const std::size_t ba_idx = ((k * oa + i) * vb + c) * va + a;
              (*bar_t2ab)[ab_idx] += h_bt2ba[ba_idx];
              bg->bar_goovv_ab[ab_idx] += h_bgoovv_ba[ba_idx];
            }
    }
  }
}

}  // namespace generativeqc::f12::detail
