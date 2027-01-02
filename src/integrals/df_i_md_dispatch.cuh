#ifndef GENERATIVEQC_INTEGRALS_DF_I_MD_DISPATCH_CUH
#define GENERATIVEQC_INTEGRALS_DF_I_MD_DISPATCH_CUH

// Compact L-bucketed task scheduler and dynamic shared-memory dispatcher for
// derivative-only `df_i_md_kernels.cuh`. Included by `df_i_shell_adapter.cuh`.

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "integrals/df_i_md_kernels.cuh"

namespace generativeqc::integrals {
namespace {

inline void md_check_cuda(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("df_i_md_cuda: ") + context + ": " +
                             cudaGetErrorString(status));
  }
}

// Pre-grouped orbital shell pairs by (la + lb) class so per-slab bucket task lists
// pack linearly without inner-loop branching and compute exact shmem metrics in O(1).
struct MdPairGroups {
  // grp 0: lab <= 3, grp 1: 4 <= lab <= 6, grp 2: lab >= 7
  std::array<std::vector<std::uint32_t>, 3> pair_ids{};
  std::array<std::uint64_t, 3> lpair_mask{};  // bit (la * 7 + lb) set if (la, lb) occurs
  std::size_t total_pairs{0};

  void build(std::size_t n_pairs, const std::int32_t* pair_sa, const std::int32_t* pair_sb,
             const std::int32_t* angular) {
    if (n_pairs > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
      throw std::runtime_error("df_i_md_cuda: orbital shell pair count exceeds uint32 range");
    }
    std::array<std::size_t, 3> counts{0, 0, 0};
    for (std::size_t p = 0; p < n_pairs; ++p) {
      const int la = angular[pair_sa[p]];
      const int lb = angular[pair_sb[p]];
      if (la < 0 || la > kMdMaxL || lb < 0 || lb > kMdMaxL) {
        throw std::invalid_argument("df_i_md_cuda: orbital shell angular momentum out of range");
      }
      const int lab = la + lb;
      const int g = (lab <= 3) ? 0 : ((lab <= 6) ? 1 : 2);
      ++counts[g];
    }
    for (int g = 0; g < 3; ++g) {
      pair_ids[g].clear();
      pair_ids[g].reserve(counts[g]);
      lpair_mask[g] = 0ULL;
    }
    total_pairs = n_pairs;
    for (std::size_t p = 0; p < n_pairs; ++p) {
      const int la = angular[pair_sa[p]];
      const int lb = angular[pair_sb[p]];
      const int lab = la + lb;
      const int g = (lab <= 3) ? 0 : ((lab <= 6) ? 1 : 2);
      pair_ids[g].push_back(static_cast<std::uint32_t>(p));
      lpair_mask[g] |= (1ULL << (la * 7 + lb));
    }
  }
};

struct MdSlabBucketLayout {
  std::array<std::size_t, 3> offsets{0, 0, 0};
  std::array<std::size_t, 3> counts{0, 0, 0};
  std::array<MdBucketMetrics, 3> metrics{};
  std::size_t total_tasks{0};
};

// Pack all (pair_idx, sc_local) tasks for an aux slab into 3 contiguous L-buckets inside `h_tasks`.
// `h_tasks` must have capacity >= groups.total_pairs * n_slab_aux.
inline MdSlabBucketLayout pack_md_slab_buckets(const MdPairGroups& groups, int p0_shell,
                                               int n_slab_aux, const std::int32_t* angular,
                                               bool need_stg, std::uint64_t* h_tasks) {
  MdSlabBucketLayout plan{};
  if (n_slab_aux <= 0) return plan;
  std::array<std::array<std::uint32_t, 3>, 3> grp_lc_mask{};

  std::array<std::size_t, 3> n_aux_for_grp{0, 0, 0};
  for (int sc_l = 0; sc_l < n_slab_aux; ++sc_l) {
    const int lc = angular[p0_shell + sc_l];
    if (lc < 0 || lc > kMdMaxL) {
      throw std::invalid_argument("df_i_md_cuda: auxiliary shell angular momentum out of range");
    }
    if (lc <= 3) {
      ++n_aux_for_grp[0];
    } else if (lc == 4) {
      ++n_aux_for_grp[1];
    } else {
      ++n_aux_for_grp[2];
    }
  }

  const std::size_t n0 = groups.pair_ids[0].size();
  const std::size_t n1 = groups.pair_ids[1].size();
  const std::size_t n2 = groups.pair_ids[2].size();
  plan.counts[0] = n_aux_for_grp[0] * n0;
  plan.counts[1] = n_aux_for_grp[0] * n1 + n_aux_for_grp[1] * (n0 + n1);
  plan.counts[2] = (n_aux_for_grp[0] + n_aux_for_grp[1]) * n2 + n_aux_for_grp[2] * (n0 + n1 + n2);
  plan.offsets[0] = 0;
  plan.offsets[1] = plan.counts[0];
  plan.offsets[2] = plan.offsets[1] + plan.counts[1];
  plan.total_tasks = plan.offsets[2] + plan.counts[2];

  std::array<std::size_t, 3> cur = plan.offsets;
  auto emit_grp = [&](int b, int g, std::uint64_t sc_hi, int lc) {
    const auto& ids = groups.pair_ids[g];
    if (ids.empty()) return;
    std::uint64_t* dst = h_tasks + cur[b];
    for (std::size_t i = 0; i < ids.size(); ++i) {
      dst[i] = sc_hi | static_cast<std::uint64_t>(ids[i]);
    }
    cur[b] += ids.size();
    grp_lc_mask[b][g] |= (1u << lc);
  };

  for (int sc_l = 0; sc_l < n_slab_aux; ++sc_l) {
    const int lc = angular[p0_shell + sc_l];
    const std::uint64_t sc_hi = static_cast<std::uint64_t>(static_cast<std::uint32_t>(sc_l)) << 32;
    if (lc <= 3) {
      emit_grp(0, 0, sc_hi, lc);
      emit_grp(1, 1, sc_hi, lc);
      emit_grp(2, 2, sc_hi, lc);
    } else if (lc == 4) {
      emit_grp(1, 0, sc_hi, lc);
      emit_grp(1, 1, sc_hi, lc);
      emit_grp(2, 2, sc_hi, lc);
    } else {
      emit_grp(2, 0, sc_hi, lc);
      emit_grp(2, 1, sc_hi, lc);
      emit_grp(2, 2, sc_hi, lc);
    }
  }

  for (int b = 0; b < 3; ++b) {
    if (plan.counts[b] == 0) continue;
    for (int g = 0; g < 3; ++g) {
      const std::uint32_t lcm = grp_lc_mask[b][g];
      const std::uint64_t lpm = groups.lpair_mask[g];
      if (lcm == 0u || lpm == 0ULL) continue;
      for (int lc = 0; lc <= kMdMaxL; ++lc) {
        if ((lcm & (1u << lc)) == 0u) continue;
        for (int la = 0; la <= kMdMaxL; ++la) {
          for (int lb = 0; lb <= kMdMaxL; ++lb) {
            if ((lpm & (1ULL << (la * 7 + lb))) == 0ULL) continue;
            plan.metrics[b].include_deriv(la, lb, lc, need_stg);
          }
        }
      }
    }
  }
  return plan;
}

template <bool IsCoulombOnly>
inline void launch_md_3c_deriv_buckets(
    cudaStream_t stream, int p0_shell, const MdSlabBucketLayout& plan, std::uint64_t n_pair_cart,
    const std::uint64_t* d_tasks, const std::int32_t* d_pair_sa, const std::int32_t* d_pair_sb,
    const std::int32_t* d_pair_cart_off, const std::int32_t* d_slab_aux_cart_off,
    const std::int32_t* d_angular, const std::int32_t* d_atom, const std::int32_t* d_prim_off,
    const double* d_exp, const double* d_rad, const double* d_ctr, int op,
    const MdDeviceSlater& slater, const double* d_w_cart, double* d_grad, int* d_nonfinite) {
  if (plan.total_tasks == 0) return;
  constexpr std::size_t kMaxGridX = 0x7FFFFFFFu;
  auto launch_one = [&]<int BlockThreads>(int b) {
    const std::size_t count = plan.counts[b];
    if (count == 0) return;
    const MdDerivShmemLayout sh = build_md_deriv_shmem(plan.metrics[b]);
    ensure_md_dyn_shmem(k_md_3c_deriv_bucket<BlockThreads, IsCoulombOnly>, sh.total_bytes);
    for (std::size_t off = 0; off < count; off += kMaxGridX) {
      const std::size_t chunk = std::min(kMaxGridX, count - off);
      k_md_3c_deriv_bucket<BlockThreads, IsCoulombOnly>
          <<<static_cast<unsigned>(chunk), BlockThreads, sh.total_bytes, stream>>>(
              p0_shell, static_cast<std::uint64_t>(chunk), n_pair_cart,
              d_tasks + plan.offsets[b] + off, d_pair_sa, d_pair_sb, d_pair_cart_off,
              d_slab_aux_cart_off, d_angular, d_atom, d_prim_off, d_exp, d_rad, d_ctr, op, slater,
              sh, d_w_cart, d_grad, d_nonfinite);
      md_check_cuda(cudaGetLastError(), "k_md_3c_deriv_bucket");
    }
  };
  launch_one.template operator()<32>(0);
  launch_one.template operator()<64>(1);
  launch_one.template operator()<128>(2);
}

template <bool IsCoulombOnly>
inline void launch_md_metric_deriv(cudaStream_t stream, std::size_t n_pairs, int max_aux_l,
                                   const std::int32_t* d_pair_sa, const std::int32_t* d_pair_sc,
                                   const std::int32_t* d_pair_cart_off,
                                   const std::int32_t* d_angular, const std::int32_t* d_atom,
                                   const std::int32_t* d_prim_off, const double* d_exp,
                                   const double* d_rad, const double* d_ctr, int op,
                                   const MdDeviceSlater& slater, const double* d_w_cart,
                                   double* d_grad, int* d_nonfinite) {
  if (n_pairs == 0) return;
  const int max_M = 2 * max_aux_l + 1;
  int r_elems = md_tet_count(max_M + 1);
  if constexpr (!IsCoulombOnly) r_elems = std::max(r_elems, 16 * (max_M + 1));
  const std::size_t sh_bytes = static_cast<std::size_t>(4 * r_elems) * sizeof(double);
  ensure_md_dyn_shmem(k_md_metric_deriv<IsCoulombOnly>, sh_bytes);
  constexpr std::size_t kMaxGridX = 0x7FFFFFFFu;
  for (std::size_t off = 0; off < n_pairs; off += kMaxGridX) {
    const std::size_t chunk = std::min(kMaxGridX, n_pairs - off);
    k_md_metric_deriv<IsCoulombOnly><<<static_cast<unsigned>(chunk), 64, sh_bytes, stream>>>(
        static_cast<std::uint64_t>(chunk), d_pair_sa + off, d_pair_sc + off, d_pair_cart_off + off,
        d_angular, d_atom, d_prim_off, d_exp, d_rad, d_ctr, op, slater,
        static_cast<std::size_t>(r_elems), d_w_cart, d_grad, d_nonfinite);
    md_check_cuda(cudaGetLastError(), "k_md_metric_deriv");
  }
}

}  // namespace
}  // namespace generativeqc::integrals

#endif  // GENERATIVEQC_INTEGRALS_DF_I_MD_DISPATCH_CUH
