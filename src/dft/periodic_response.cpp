#include "dft/periodic_response.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "core/finite_reductions.hpp"
#include "core/periodic_cell.hpp"
#include "dft/periodic_response_cuda.hpp"
#include "integrals/periodic_gaussian.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::dft {
namespace {

using Cplx = std::complex<double>;
using CMat = std::vector<Cplx>;

constexpr double kZeroNormEps = 1.0e-15;

inline double wrap_q_mhalf_half(double x) noexcept {
  double w = x - std::round(x);
  if (std::abs(w - 0.5) <= 1.0e-11) w = -0.5;
  if (std::abs(w) <= 1.0e-12) w = 0.0;
  return w;
}

/** Complex matrix multiply C[m x n] = A[m x k] * B[k x n] via OpenBLAS DGEMM
 * on deinterleaved real/imag panels (with scalar fast path for tiny matrices). */
CMat matmul_nn(const CMat& a, std::size_t m, std::size_t k, const CMat& b, std::size_t n) {
  CMat out(m * n, {0.0, 0.0});
  if (m == 0 || k == 0 || n == 0) return out;
  if (m * k * n < 512u) {
    for (std::size_t i = 0; i < m; ++i) {
      const Cplx* arow = a.data() + i * k;
      Cplx* orow = out.data() + i * n;
      for (std::size_t p = 0; p < k; ++p) {
        const Cplx aip = arow[p];
        if (aip == Cplx{0.0, 0.0}) continue;
        const Cplx* brow = b.data() + p * n;
        for (std::size_t j = 0; j < n; ++j) orow[j] += aip * brow[j];
      }
    }
    return out;
  }
  const std::size_t mk = m * k;
  const std::size_t kn = k * n;
  const std::size_t mn = m * n;
  std::vector<double> ar(mk), ai(mk), br(kn), bi(kn), cr(mn, 0.0), ci(mn, 0.0);
  bool a_has_im = false;
  bool b_has_im = false;
  for (std::size_t i = 0; i < mk; ++i) {
    ar[i] = a[i].real();
    ai[i] = a[i].imag();
    if (ai[i] != 0.0) a_has_im = true;
  }
  for (std::size_t i = 0; i < kn; ++i) {
    br[i] = b[i].real();
    bi[i] = b[i].imag();
    if (bi[i] != 0.0) b_has_im = true;
  }
  tensor::cpu_gemm('N', 'N', m, n, k, ar.data(), br.data(), cr.data(), 1.0, 0.0);
  if (a_has_im && b_has_im) {
    tensor::cpu_gemm('N', 'N', m, n, k, ai.data(), bi.data(), cr.data(), -1.0, 1.0);
  }
  if (b_has_im) {
    tensor::cpu_gemm('N', 'N', m, n, k, ar.data(), bi.data(), ci.data(), 1.0, 0.0);
  }
  if (a_has_im) {
    tensor::cpu_gemm('N', 'N', m, n, k, ai.data(), br.data(), ci.data(), 1.0, b_has_im ? 1.0 : 0.0);
  }
  for (std::size_t i = 0; i < mn; ++i) out[i] = {cr[i], ci[i]};
  return out;
}

/** Complex matrix multiply C[m x n] = A^H[m x k] * B[k x n] where A is [k x m]. */
CMat matmul_hn(const CMat& a, std::size_t k, std::size_t m, const CMat& b, std::size_t n) {
  CMat out(m * n, {0.0, 0.0});
  if (m == 0 || k == 0 || n == 0) return out;
  if (m * k * n < 512u) {
    for (std::size_t p = 0; p < k; ++p) {
      const Cplx* arow = a.data() + p * m;
      const Cplx* brow = b.data() + p * n;
      for (std::size_t i = 0; i < m; ++i) {
        const Cplx a_conj = std::conj(arow[i]);
        if (a_conj == Cplx{0.0, 0.0}) continue;
        Cplx* orow = out.data() + i * n;
        for (std::size_t j = 0; j < n; ++j) orow[j] += a_conj * brow[j];
      }
    }
    return out;
  }
  const std::size_t km = k * m;
  const std::size_t kn = k * n;
  const std::size_t mn = m * n;
  std::vector<double> ar(km), ai(km), br(kn), bi(kn), cr(mn, 0.0), ci(mn, 0.0);
  bool a_has_im = false;
  bool b_has_im = false;
  for (std::size_t i = 0; i < km; ++i) {
    ar[i] = a[i].real();
    ai[i] = a[i].imag();
    if (ai[i] != 0.0) a_has_im = true;
  }
  for (std::size_t i = 0; i < kn; ++i) {
    br[i] = b[i].real();
    bi[i] = b[i].imag();
    if (bi[i] != 0.0) b_has_im = true;
  }
  tensor::cpu_gemm('T', 'N', m, n, k, ar.data(), br.data(), cr.data(), 1.0, 0.0);
  if (a_has_im && b_has_im) {
    tensor::cpu_gemm('T', 'N', m, n, k, ai.data(), bi.data(), cr.data(), 1.0, 1.0);
  }
  if (b_has_im) {
    tensor::cpu_gemm('T', 'N', m, n, k, ar.data(), bi.data(), ci.data(), 1.0, 0.0);
  }
  if (a_has_im) {
    tensor::cpu_gemm('T', 'N', m, n, k, ai.data(), br.data(), ci.data(), -1.0,
                     b_has_im ? 1.0 : 0.0);
  }
  for (std::size_t i = 0; i < mn; ++i) out[i] = {cr[i], ci[i]};
  return out;
}

/** Complex matrix multiply C[m x n] = A[m x k] * B^H[k x n] where B is [n x k]. */
CMat matmul_nh(const CMat& a, std::size_t m, std::size_t k, const CMat& b, std::size_t n) {
  CMat out(m * n, {0.0, 0.0});
  if (m == 0 || k == 0 || n == 0) return out;
  if (m * k * n < 512u) {
    for (std::size_t i = 0; i < m; ++i) {
      const Cplx* arow = a.data() + i * k;
      Cplx* orow = out.data() + i * n;
      for (std::size_t j = 0; j < n; ++j) {
        const Cplx* brow = b.data() + j * k;
        Cplx acc{0.0, 0.0};
        for (std::size_t p = 0; p < k; ++p) acc += arow[p] * std::conj(brow[p]);
        orow[j] = acc;
      }
    }
    return out;
  }
  const std::size_t mk = m * k;
  const std::size_t nk = n * k;
  const std::size_t mn = m * n;
  std::vector<double> ar(mk), ai(mk), br(nk), bi(nk), cr(mn, 0.0), ci(mn, 0.0);
  bool a_has_im = false;
  bool b_has_im = false;
  for (std::size_t i = 0; i < mk; ++i) {
    ar[i] = a[i].real();
    ai[i] = a[i].imag();
    if (ai[i] != 0.0) a_has_im = true;
  }
  for (std::size_t i = 0; i < nk; ++i) {
    br[i] = b[i].real();
    bi[i] = b[i].imag();
    if (bi[i] != 0.0) b_has_im = true;
  }
  tensor::cpu_gemm('N', 'T', m, n, k, ar.data(), br.data(), cr.data(), 1.0, 0.0);
  if (a_has_im && b_has_im) {
    tensor::cpu_gemm('N', 'T', m, n, k, ai.data(), bi.data(), cr.data(), 1.0, 1.0);
  }
  if (a_has_im) {
    tensor::cpu_gemm('N', 'T', m, n, k, ai.data(), br.data(), ci.data(), 1.0, 0.0);
  }
  if (b_has_im) {
    tensor::cpu_gemm('N', 'T', m, n, k, ar.data(), bi.data(), ci.data(), -1.0,
                     a_has_im ? 1.0 : 0.0);
  }
  for (std::size_t i = 0; i < mn; ++i) out[i] = {cr[i], ci[i]};
  return out;
}

/** Deinterleaved real/imag tile buffers for BLAS3 periodic response XC contractions. */
struct ResponseAoTilePanels {
  std::size_t max_count{0};
  std::size_t nbf{0};
  bool is_real{false};
  std::vector<double> phi_r, phi_i;
  std::vector<double> gx_r, gx_i, gy_r, gy_i, gz_r, gz_i;

  void load(const Cplx* phi, const Cplx* gx, const Cplx* gy, const Cplx* gz, std::size_t count,
            std::size_t n) {
    if (count == 0u || n == 0u) {
      is_real = true;
      return;
    }
    if (count > max_count || n != nbf) {
      max_count = std::max(max_count, count);
      nbf = n;
      const std::size_t cn = max_count * nbf;
      phi_r.resize(cn);
      phi_i.resize(cn);
      gx_r.resize(cn);
      gx_i.resize(cn);
      gy_r.resize(cn);
      gy_i.resize(cn);
      gz_r.resize(cn);
      gz_i.resize(cn);
    }
    const std::size_t cn = count * n;
    bool any_imag = false;
    for (std::size_t idx = 0; idx < cn; ++idx) {
      const double pi = phi[idx].imag();
      const double xi = gx[idx].imag();
      const double yi = gy[idx].imag();
      const double zi = gz[idx].imag();
      phi_r[idx] = phi[idx].real();
      phi_i[idx] = pi;
      gx_r[idx] = gx[idx].real();
      gx_i[idx] = xi;
      gy_r[idx] = gy[idx].real();
      gy_i[idx] = yi;
      gz_r[idx] = gz[idx].real();
      gz_i[idx] = zi;
      if (pi != 0.0 || xi != 0.0 || yi != 0.0 || zi != 0.0) any_imag = true;
    }
    is_real = !any_imag;
  }
};

void deinterleave_cmat_list(const std::vector<CMat>& src, std::vector<std::vector<double>>& re,
                            std::vector<std::vector<double>>& im,
                            std::vector<std::uint8_t>& is_real) {
  re.resize(src.size());
  im.resize(src.size());
  is_real.assign(src.size(), 1u);
  for (std::size_t m = 0; m < src.size(); ++m) {
    const std::size_t len = src[m].size();
    re[m].resize(len);
    im[m].resize(len);
    bool any_im = false;
    for (std::size_t i = 0; i < len; ++i) {
      re[m][i] = src[m][i].real();
      im[m][i] = src[m][i].imag();
      if (im[m][i] != 0.0) any_im = true;
    }
    is_real[m] = any_im ? 0u : 1u;
  }
}

/** Extract column slice [col_begin, col_begin + ncols) of C[nbf x nmo]. */
CMat extract_mo_block(const CMat& coeff, std::size_t nbf, std::size_t nmo, std::size_t col_begin,
                      std::size_t ncols) {
  CMat out(nbf * ncols, {0.0, 0.0});
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t j = 0; j < ncols; ++j) {
      out[mu * ncols + j] = coeff[mu * nmo + col_begin + j];
    }
  }
  return out;
}

/** Build Hermitian spin-paired density D = 2 * C_o * C_o^H [nbf x nbf]. */
CMat build_rks_density(const CMat& c_occ, std::size_t nbf, std::size_t nocc) {
  auto d = matmul_nh(c_occ, nbf, nocc, c_occ, nbf);
  for (auto& v : d) v *= 2.0;
  for (std::size_t i = 0; i < nbf; ++i) {
    d[i * nbf + i] = {d[i * nbf + i].real(), 0.0};
    for (std::size_t j = 0; j < i; ++j) {
      const auto s = 0.5 * (d[i * nbf + j] + std::conj(d[j * nbf + i]));
      d[i * nbf + j] = s;
      d[j * nbf + i] = std::conj(s);
    }
  }
  return d;
}

/** Build Hermitian energy-weighted density W = 2 * sum_{i < nocc} eps_i C_i C_i^H [nbf x nbf]. */
CMat build_rks_ewd(const CMat& c_occ, const std::vector<double>& eps, std::size_t nbf,
                   std::size_t nocc) {
  CMat scaled = c_occ;
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t i = 0; i < nocc; ++i) {
      scaled[mu * nocc + i] *= 2.0 * eps[i];
    }
  }
  auto w = matmul_nh(scaled, nbf, nocc, c_occ, nbf);
  for (std::size_t i = 0; i < nbf; ++i) {
    w[i * nbf + i] = {w[i * nbf + i].real(), 0.0};
    for (std::size_t j = 0; j < i; ++j) {
      const auto s = 0.5 * (w[i * nbf + j] + std::conj(w[j * nbf + i]));
      w[i * nbf + j] = s;
      w[j * nbf + i] = std::conj(s);
    }
  }
  return w;
}

/** Precomputed per-grid-point XC potential & symmetric 5x5 local XC Hessian wrt
 * (rho, gx, gy, gz, tk = 2 * tau) on a fixed periodic Becke grid. */
struct PeriodicXcKernelCache {
  std::size_t npts{};
  std::size_t nbf{};
  bool needs_tau{false};
  std::vector<double> weights;
  /** Unperturbed point potentials (vr, vgx, vgy, vgz, vt) * wg [npts * 5]. */
  std::vector<double> vxc0_w;
  /** Symmetric 5x5 local XC Hessian * wg [npts * 25]. */
  std::vector<double> hess_w;
};

constexpr std::size_t kMaxResponseAoCacheBytes = 128ull * 1024ull * 1024ull;
constexpr std::size_t kResponseAoTilePoints = 2048u;

generativeqc_status classify_response_error_status(const std::string& detail) noexcept {
  if (detail.find("memory budget") != std::string::npos ||
      detail.find("maximum_bytes") != std::string::npos ||
      detail.find("out of memory") != std::string::npos ||
      detail.find("overflows size_t") != std::string::npos ||
      detail.find("byte count overflowed") != std::string::npos) {
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  }
  if (detail.find("not implemented") != std::string::npos ||
      detail.find("not supported") != std::string::npos ||
      detail.find("currently supports") != std::string::npos ||
      detail.find("currently requires") != std::string::npos) {
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  if (detail.find("did not converge") != std::string::npos) {
    return GENERATIVEQC_STATUS_NOT_CONVERGED;
  }
  return GENERATIVEQC_STATUS_INTERNAL_ERROR;
}

/** Bounded Bloch AO grid provider: caches full-grid arrays when within
 * `cache_budget_bytes` (matching SCF's 128 MiB cap), and otherwise streams
 * byte-capped tiles whose point count is bounded by `cache_budget_bytes` so
 * response never exceeds its AO memory allowance regardless of nk and nbf. */
struct ResponseBlochAoProvider {
  const core::PeriodicCell* cell{nullptr};
  const core::System* orbital_system{nullptr};
  const detail::PeriodicUnitCellGrid* grid{nullptr};
  const std::vector<core::PeriodicKPoint>* kpoints{nullptr};
  double screening_tolerance{1.0e-13};
  bool cached{false};
  std::size_t max_tile_points{kResponseAoTilePoints};
  std::vector<CMat> val_k, gx_k, gy_k, gz_k;

  bool init(const core::PeriodicCell& cell_in, const core::System& sys_in,
            const detail::PeriodicUnitCellGrid& grid_in,
            const std::vector<core::PeriodicKPoint>& kpts_in, std::size_t nbf, double screening_tol,
            std::size_t cache_budget_bytes, std::string& error) {
    cell = &cell_in;
    orbital_system = &sys_in;
    grid = &grid_in;
    kpoints = &kpts_in;
    screening_tolerance = screening_tol;
    const std::size_t nk = kpts_in.size();
    const std::size_t npts = grid_in.size();
    constexpr std::size_t kPerPoint = 4u * sizeof(Cplx);
    if (nk > 0u && nbf > 0u && nbf <= cache_budget_bytes / kPerPoint &&
        nk <= (cache_budget_bytes / kPerPoint) / nbf) {
      const std::size_t max_pts_in_budget = ((cache_budget_bytes / kPerPoint) / nbf) / nk;
      max_tile_points =
          std::max<std::size_t>(1u, std::min(kResponseAoTilePoints, max_pts_in_budget));
      cached = (npts > 0u && npts <= max_pts_in_budget);
    } else {
      max_tile_points = 1u;
      cached = false;
    }
    if (cached) {
      return detail::evaluate_periodic_bloch_ao_grid_cpu(
          cell_in, sys_in, grid_in, kpts_in, screening_tol, val_k, gx_k, gy_k, gz_k, error);
    }
    return true;
  }

  bool get_tile(std::size_t g0, std::size_t tile_n, std::vector<CMat>& t_val,
                std::vector<CMat>& t_gx, std::vector<CMat>& t_gy, std::vector<CMat>& t_gz,
                const std::vector<CMat>*& p_val, const std::vector<CMat>*& p_gx,
                const std::vector<CMat>*& p_gy, const std::vector<CMat>*& p_gz, std::size_t& base_g,
                std::string& error) const {
    if (cached) {
      p_val = &val_k;
      p_gx = &gx_k;
      p_gy = &gy_k;
      p_gz = &gz_k;
      base_g = g0;
      return true;
    }
    if (!detail::evaluate_periodic_bloch_ao_grid_slice_cpu(*cell, *orbital_system, *grid, g0,
                                                           tile_n, *kpoints, screening_tolerance,
                                                           t_val, t_gx, t_gy, t_gz, error)) {
      return false;
    }
    p_val = &t_val;
    p_gx = &t_gx;
    p_gy = &t_gy;
    p_gz = &t_gz;
    base_g = 0u;
    return true;
  }
};

/** Precompute unperturbed XC potentials and symmetric 5x5 local XC Hessians on `grid`. */
bool build_periodic_xc_kernel_cache(const detail::PeriodicUnitCellGrid& grid,
                                    const std::vector<core::PeriodicKPoint>& kpoints,
                                    std::size_t nbf, const ResponseBlochAoProvider& ao_k,
                                    const std::vector<CMat>& densities_k,
                                    const PeriodicRksOptions& options, PeriodicXcKernelCache& out,
                                    std::string& error) {
  const std::size_t npts = grid.size();
  const std::size_t nk = kpoints.size();
  const bool is_program = (options.xc_functional == PeriodicXcFunctional::Program);
  const bool is_r2scan = (options.xc_functional == PeriodicXcFunctional::R2scan);
  const bool needs_tau = is_r2scan || (is_program && options.semilocal_program != nullptr &&
                                       (options.semilocal_program->ingredient_mask & 8u) != 0u);

  out = {};
  out.npts = npts;
  out.nbf = nbf;
  out.needs_tau = needs_tau;
  out.weights = grid.weights;
  out.vxc0_w.assign(npts * 5u, 0.0);
  out.hess_w.assign(npts * 25u, 0.0);

  const int ndim = needs_tau ? 5 : 4;
  const std::size_t tile_step = std::max<std::size_t>(1u, ao_k.max_tile_points);
  std::vector<std::vector<double>> d_re, d_im;
  std::vector<std::uint8_t> d_is_real;
  deinterleave_cmat_list(densities_k, d_re, d_im, d_is_real);
  ResponseAoTilePanels ao_buf;
  std::vector<double> tmp_r, tmp_i;
  std::vector<double> tile_rho, tile_grx, tile_gry, tile_grz, tile_tk;
  std::vector<CMat> t_val, t_gx, t_gy, t_gz;
  for (std::size_t g0 = 0; g0 < npts; g0 += tile_step) {
    const std::size_t tile_n = std::min(tile_step, npts - g0);
    const std::vector<CMat>* p_val = nullptr;
    const std::vector<CMat>* p_gx = nullptr;
    const std::vector<CMat>* p_gy = nullptr;
    const std::vector<CMat>* p_gz = nullptr;
    std::size_t base_g = 0u;
    if (!ao_k.get_tile(g0, tile_n, t_val, t_gx, t_gy, t_gz, p_val, p_gx, p_gy, p_gz, base_g,
                       error)) {
      return false;
    }
    const auto& val_k = *p_val;
    const auto& gx_k = *p_gx;
    const auto& gy_k = *p_gy;
    const auto& gz_k = *p_gz;

    tile_rho.assign(tile_n, 0.0);
    tile_grx.assign(tile_n, 0.0);
    tile_gry.assign(tile_n, 0.0);
    tile_grz.assign(tile_n, 0.0);
    tile_tk.assign(tile_n, 0.0);
    const std::size_t tn = tile_n * nbf;
    if (tmp_r.size() < tn) {
      tmp_r.resize(tn);
      tmp_i.resize(tn);
    }

    const std::size_t tile_off = base_g * nbf;
    for (std::size_t m = 0; m < nk; ++m) {
      const double wk = kpoints[m].weight;
      ao_buf.load(val_k[m].data() + tile_off, gx_k[m].data() + tile_off, gy_k[m].data() + tile_off,
                  gz_k[m].data() + tile_off, tile_n, nbf);
      if (ao_buf.is_real) {
        tensor::cpu_gemm('N', 'T', tile_n, nbf, nbf, ao_buf.phi_r.data(), d_re[m].data(),
                         tmp_r.data(), 1.0, 0.0);
        for (std::size_t lg = 0; lg < tile_n; ++lg) {
          const std::size_t off = lg * nbf;
          double rk = 0.0, gxk = 0.0, gyk = 0.0, gzk = 0.0;
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            const double sr = tmp_r[off + mu];
            rk += ao_buf.phi_r[off + mu] * sr;
            gxk += ao_buf.gx_r[off + mu] * sr;
            gyk += ao_buf.gy_r[off + mu] * sr;
            gzk += ao_buf.gz_r[off + mu] * sr;
          }
          tile_rho[lg] += wk * rk;
          tile_grx[lg] += 2.0 * wk * gxk;
          tile_gry[lg] += 2.0 * wk * gyk;
          tile_grz[lg] += 2.0 * wk * gzk;
        }
        if (needs_tau) {
          const double* gr_ptrs[3]{ao_buf.gx_r.data(), ao_buf.gy_r.data(), ao_buf.gz_r.data()};
          for (int dir = 0; dir < 3; ++dir) {
            tensor::cpu_gemm('N', 'T', tile_n, nbf, nbf, gr_ptrs[dir], d_re[m].data(), tmp_r.data(),
                             1.0, 0.0);
            for (std::size_t lg = 0; lg < tile_n; ++lg) {
              const std::size_t off = lg * nbf;
              double tkk = 0.0;
              for (std::size_t mu = 0; mu < nbf; ++mu) {
                tkk += gr_ptrs[dir][off + mu] * tmp_r[off + mu];
              }
              tile_tk[lg] += wk * tkk;
            }
          }
        }
      } else {
        tensor::cpu_gemm('N', 'T', tile_n, nbf, nbf, ao_buf.phi_r.data(), d_re[m].data(),
                         tmp_r.data(), 1.0, 0.0);
        if (!d_is_real[m]) {
          tensor::cpu_gemm('N', 'T', tile_n, nbf, nbf, ao_buf.phi_i.data(), d_im[m].data(),
                           tmp_r.data(), 1.0, 1.0);
          tensor::cpu_gemm('N', 'T', tile_n, nbf, nbf, ao_buf.phi_r.data(), d_im[m].data(),
                           tmp_i.data(), 1.0, 0.0);
          tensor::cpu_gemm('N', 'T', tile_n, nbf, nbf, ao_buf.phi_i.data(), d_re[m].data(),
                           tmp_i.data(), -1.0, 1.0);
        } else {
          tensor::cpu_gemm('N', 'T', tile_n, nbf, nbf, ao_buf.phi_i.data(), d_re[m].data(),
                           tmp_i.data(), -1.0, 0.0);
        }
        for (std::size_t lg = 0; lg < tile_n; ++lg) {
          const std::size_t off = lg * nbf;
          double rk = 0.0, gxk = 0.0, gyk = 0.0, gzk = 0.0;
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            const double sr = tmp_r[off + mu];
            const double si = tmp_i[off + mu];
            rk += ao_buf.phi_r[off + mu] * sr - ao_buf.phi_i[off + mu] * si;
            gxk += ao_buf.gx_r[off + mu] * sr - ao_buf.gx_i[off + mu] * si;
            gyk += ao_buf.gy_r[off + mu] * sr - ao_buf.gy_i[off + mu] * si;
            gzk += ao_buf.gz_r[off + mu] * sr - ao_buf.gz_i[off + mu] * si;
          }
          tile_rho[lg] += wk * rk;
          tile_grx[lg] += 2.0 * wk * gxk;
          tile_gry[lg] += 2.0 * wk * gyk;
          tile_grz[lg] += 2.0 * wk * gzk;
        }
        if (needs_tau) {
          const double* gr_ptrs[3]{ao_buf.gx_r.data(), ao_buf.gy_r.data(), ao_buf.gz_r.data()};
          const double* gi_ptrs[3]{ao_buf.gx_i.data(), ao_buf.gy_i.data(), ao_buf.gz_i.data()};
          for (int dir = 0; dir < 3; ++dir) {
            tensor::cpu_gemm('N', 'T', tile_n, nbf, nbf, gr_ptrs[dir], d_re[m].data(), tmp_r.data(),
                             1.0, 0.0);
            if (!d_is_real[m]) {
              tensor::cpu_gemm('N', 'T', tile_n, nbf, nbf, gi_ptrs[dir], d_im[m].data(),
                               tmp_r.data(), 1.0, 1.0);
              tensor::cpu_gemm('N', 'T', tile_n, nbf, nbf, gr_ptrs[dir], d_im[m].data(),
                               tmp_i.data(), 1.0, 0.0);
              tensor::cpu_gemm('N', 'T', tile_n, nbf, nbf, gi_ptrs[dir], d_re[m].data(),
                               tmp_i.data(), -1.0, 1.0);
            } else {
              tensor::cpu_gemm('N', 'T', tile_n, nbf, nbf, gi_ptrs[dir], d_re[m].data(),
                               tmp_i.data(), -1.0, 0.0);
            }
            for (std::size_t lg = 0; lg < tile_n; ++lg) {
              const std::size_t off = lg * nbf;
              double tkk = 0.0;
              for (std::size_t mu = 0; mu < nbf; ++mu) {
                tkk += gr_ptrs[dir][off + mu] * tmp_r[off + mu] -
                       gi_ptrs[dir][off + mu] * tmp_i[off + mu];
              }
              tile_tk[lg] += wk * tkk;
            }
          }
        }
      }
    }

    for (std::size_t lg = 0; lg < tile_n; ++lg) {
      const std::size_t g = g0 + lg;
      const double wg = grid.weights[g];
      if (wg == 0.0) continue;
      const double rho = tile_rho[lg];
      if (!(rho > 1.0e-12)) continue;
      const double grx = tile_grx[lg];
      const double gry = tile_gry[lg];
      const double grz = tile_grz[lg];
      const double tk = (tile_tk[lg] < 0.0) ? 0.0 : tile_tk[lg];

      double exc_pt = 0.0, vr = 0.0, vgx = 0.0, vgy = 0.0, vgz = 0.0, vt = 0.0;
      if (!detail::evaluate_periodic_xc_point_rks_pub(
              options.xc_functional, options.exchange_sr_omega, options.semilocal_program, rho, grx,
              gry, grz, 0.5 * tk, exc_pt, vr, vgx, vgy, vgz, vt)) {
        error = "periodic response XC point evaluator failed while building kernel cache";
        return false;
      }
      out.vxc0_w[5u * g + 0u] = wg * vr;
      out.vxc0_w[5u * g + 1u] = wg * vgx;
      out.vxc0_w[5u * g + 2u] = wg * vgy;
      out.vxc0_w[5u * g + 3u] = wg * vgz;
      out.vxc0_w[5u * g + 4u] = needs_tau ? (wg * vt) : 0.0;

      double h5[5][5];
      detail::compute_periodic_xc_hessian_5x5_rks_cpu(
          options.xc_functional, options.exchange_sr_omega, options.semilocal_program, needs_tau,
          rho, grx, gry, grz, tk, h5);
      double* hdst = out.hess_w.data() + 25u * g;
      for (int i = 0; i < ndim; ++i) {
        for (int j = 0; j < ndim; ++j) {
          hdst[5 * i + j] = wg * h5[i][j];
        }
      }
    }
  }
  return true;
}

/** Apply linearized XC kernel f_xc to complex density perturbation delta_d_kq[m] (row at k_m + q,
 * col at k_m), producing delta_vxc_kq[m] (row at k_m + q, col at k_m). Works for q = 0 and q != 0.
 */
bool apply_periodic_xc_kernel_kq(const PeriodicXcKernelCache& cache,
                                 const std::vector<core::PeriodicKPoint>& kpoints,
                                 const ResponseBlochAoProvider& ao_bra,
                                 const ResponseBlochAoProvider& ao_ket,
                                 const std::vector<CMat>& delta_d_kq,
                                 std::vector<CMat>& delta_vxc_kq, std::string& error) {
  const std::size_t nk = kpoints.size();
  const std::size_t nbf = cache.nbf;
  const std::size_t nbf2 = nbf * nbf;
  const std::size_t npts = cache.npts;
  const bool needs_tau = cache.needs_tau;
  const int ndim = needs_tau ? 5 : 4;
  const bool same_provider = (&ao_bra == &ao_ket);

  delta_vxc_kq.assign(nk, CMat(nbf2, {0.0, 0.0}));
  if (npts == 0u || nbf == 0u || nk == 0u) return true;
  std::vector<std::vector<double>> dd_re, dd_im;
  std::vector<std::uint8_t> dd_is_real;
  deinterleave_cmat_list(delta_d_kq, dd_re, dd_im, dd_is_real);
  std::vector<std::vector<double>> vxc_re(nk, std::vector<double>(nbf2, 0.0));
  std::vector<std::vector<double>> vxc_im(nk, std::vector<double>(nbf2, 0.0));

  const std::size_t tile_step = std::max<std::size_t>(
      1u, same_provider ? ao_bra.max_tile_points
                        : std::min(ao_bra.max_tile_points, ao_ket.max_tile_points));
  ResponseAoTilePanels bra_buf, ket_buf_storage;
  std::vector<double> s_r, s_i, b_r, b_i;
  std::vector<double> dx_r, dx_i, dv_r, dv_i;
  std::vector<CMat> tb_val, tb_gx, tb_gy, tb_gz;
  std::vector<CMat> tk_val, tk_gx, tk_gy, tk_gz;

  auto compute_ket_dd = [&](const double* kr, const double* ki, bool ket_real, const double* dr,
                            const double* di, bool dd_real, std::size_t count) {
    // S[lg, mu] = sum_nu dd[mu, nu] * conj(ket[lg, nu]):
    //   s_r = kr * dr^T + ki * di^T
    //   s_i = kr * di^T - ki * dr^T
    tensor::cpu_gemm('N', 'T', count, nbf, nbf, kr, dr, s_r.data(), 1.0, 0.0);
    if (!ket_real && !dd_real) {
      tensor::cpu_gemm('N', 'T', count, nbf, nbf, ki, di, s_r.data(), 1.0, 1.0);
    }
    if (!dd_real) {
      tensor::cpu_gemm('N', 'T', count, nbf, nbf, kr, di, s_i.data(), 1.0, 0.0);
      if (!ket_real) {
        tensor::cpu_gemm('N', 'T', count, nbf, nbf, ki, dr, s_i.data(), -1.0, 1.0);
      }
    } else if (!ket_real) {
      tensor::cpu_gemm('N', 'T', count, nbf, nbf, ki, dr, s_i.data(), -1.0, 0.0);
    } else {
      std::fill(s_i.begin(), s_i.begin() + static_cast<std::ptrdiff_t>(count * nbf), 0.0);
    }
  };

  for (std::size_t g0 = 0; g0 < npts; g0 += tile_step) {
    const std::size_t tile_n = std::min(tile_step, npts - g0);
    bool any_active = false;
    for (std::size_t lg = 0; lg < tile_n; ++lg) {
      const std::size_t g = g0 + lg;
      if (cache.weights[g] == 0.0) continue;
      const double* h5 = cache.hess_w.data() + 25u * g;
      if (h5[0] != 0.0 || h5[6] != 0.0 || h5[12] != 0.0 || h5[18] != 0.0) {
        any_active = true;
        break;
      }
    }
    if (!any_active) continue;

    const std::vector<CMat>* pb_val = nullptr;
    const std::vector<CMat>* pb_gx = nullptr;
    const std::vector<CMat>* pb_gy = nullptr;
    const std::vector<CMat>* pb_gz = nullptr;
    std::size_t base_b = 0u;
    if (!ao_bra.get_tile(g0, tile_n, tb_val, tb_gx, tb_gy, tb_gz, pb_val, pb_gx, pb_gy, pb_gz,
                         base_b, error)) {
      return false;
    }
    const std::vector<CMat>* pk_val = pb_val;
    const std::vector<CMat>* pk_gx = pb_gx;
    const std::vector<CMat>* pk_gy = pb_gy;
    const std::vector<CMat>* pk_gz = pb_gz;
    std::size_t base_k = base_b;
    if (!same_provider) {
      if (!ao_ket.get_tile(g0, tile_n, tk_val, tk_gx, tk_gy, tk_gz, pk_val, pk_gx, pk_gy, pk_gz,
                           base_k, error)) {
        return false;
      }
    }
    const auto& val_bra_k = *pb_val;
    const auto& gx_bra_k = *pb_gx;
    const auto& gy_bra_k = *pb_gy;
    const auto& gz_bra_k = *pb_gz;
    const auto& val_ket_k = *pk_val;
    const auto& gx_ket_k = *pk_gx;
    const auto& gy_ket_k = *pk_gy;
    const auto& gz_ket_k = *pk_gz;

    const std::size_t tn = tile_n * nbf;
    if (s_r.size() < tn) {
      s_r.resize(tn);
      s_i.resize(tn);
      b_r.resize(tn);
      b_i.resize(tn);
    }
    dx_r.assign(5u * tile_n, 0.0);
    dx_i.assign(5u * tile_n, 0.0);
    dv_r.assign(5u * tile_n, 0.0);
    dv_i.assign(5u * tile_n, 0.0);

    const std::size_t off_b = base_b * nbf;
    const std::size_t off_k = base_k * nbf;

    // 1. Evaluate complex density perturbations (drho, dgx, dgy, dgz, dtk) on the tile.
    for (std::size_t m = 0; m < nk; ++m) {
      const double wk = kpoints[m].weight;
      bra_buf.load(val_bra_k[m].data() + off_b, gx_bra_k[m].data() + off_b,
                   gy_bra_k[m].data() + off_b, gz_bra_k[m].data() + off_b, tile_n, nbf);
      const ResponseAoTilePanels* ket_buf = &bra_buf;
      if (!same_provider) {
        ket_buf_storage.load(val_ket_k[m].data() + off_k, gx_ket_k[m].data() + off_k,
                             gy_ket_k[m].data() + off_k, gz_ket_k[m].data() + off_k, tile_n, nbf);
        ket_buf = &ket_buf_storage;
      }
      const bool dd_real = (dd_is_real[m] != 0u);
      // s0 = ket_val * conj(dd)^H -> S_0[lg, mu] = sum_nu dd[mu, nu] * conj(pk[lg, nu]).
      compute_ket_dd(ket_buf->phi_r.data(), ket_buf->phi_i.data(), ket_buf->is_real,
                     dd_re[m].data(), dd_im[m].data(), dd_real, tile_n);
      for (std::size_t lg = 0; lg < tile_n; ++lg) {
        const std::size_t off = lg * nbf;
        double rr = 0.0, ri = 0.0, gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0, gzr = 0.0, gzi = 0.0;
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          const double sr = s_r[off + mu];
          const double si = s_i[off + mu];
          rr += bra_buf.phi_r[off + mu] * sr - bra_buf.phi_i[off + mu] * si;
          ri += bra_buf.phi_r[off + mu] * si + bra_buf.phi_i[off + mu] * sr;
          gxr += bra_buf.gx_r[off + mu] * sr - bra_buf.gx_i[off + mu] * si;
          gxi += bra_buf.gx_r[off + mu] * si + bra_buf.gx_i[off + mu] * sr;
          gyr += bra_buf.gy_r[off + mu] * sr - bra_buf.gy_i[off + mu] * si;
          gyi += bra_buf.gy_r[off + mu] * si + bra_buf.gy_i[off + mu] * sr;
          gzr += bra_buf.gz_r[off + mu] * sr - bra_buf.gz_i[off + mu] * si;
          gzi += bra_buf.gz_r[off + mu] * si + bra_buf.gz_i[off + mu] * sr;
        }
        dx_r[5u * lg + 0u] += wk * rr;
        dx_i[5u * lg + 0u] += wk * ri;
        dx_r[5u * lg + 1u] += wk * gxr;
        dx_i[5u * lg + 1u] += wk * gxi;
        dx_r[5u * lg + 2u] += wk * gyr;
        dx_i[5u * lg + 2u] += wk * gyi;
        dx_r[5u * lg + 3u] += wk * gzr;
        dx_i[5u * lg + 3u] += wk * gzi;
      }

      // s_dir for x, y, z gradient contractions.
      const double* kgr[3]{ket_buf->gx_r.data(), ket_buf->gy_r.data(), ket_buf->gz_r.data()};
      const double* kgi[3]{ket_buf->gx_i.data(), ket_buf->gy_i.data(), ket_buf->gz_i.data()};
      const double* bgr[3]{bra_buf.gx_r.data(), bra_buf.gy_r.data(), bra_buf.gz_r.data()};
      const double* bgi[3]{bra_buf.gx_i.data(), bra_buf.gy_i.data(), bra_buf.gz_i.data()};
      for (int dir = 0; dir < 3; ++dir) {
        compute_ket_dd(kgr[dir], kgi[dir], ket_buf->is_real, dd_re[m].data(), dd_im[m].data(),
                       dd_real, tile_n);
        for (std::size_t lg = 0; lg < tile_n; ++lg) {
          const std::size_t off = lg * nbf;
          double gr = 0.0, gi = 0.0, tr = 0.0, ti = 0.0;
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            const double sr = s_r[off + mu];
            const double si = s_i[off + mu];
            gr += bra_buf.phi_r[off + mu] * sr - bra_buf.phi_i[off + mu] * si;
            gi += bra_buf.phi_r[off + mu] * si + bra_buf.phi_i[off + mu] * sr;
            if (needs_tau) {
              tr += bgr[dir][off + mu] * sr - bgi[dir][off + mu] * si;
              ti += bgr[dir][off + mu] * si + bgi[dir][off + mu] * sr;
            }
          }
          dx_r[5u * lg + static_cast<std::size_t>(1 + dir)] += wk * gr;
          dx_i[5u * lg + static_cast<std::size_t>(1 + dir)] += wk * gi;
          if (needs_tau) {
            dx_r[5u * lg + 4u] += wk * tr;
            dx_i[5u * lg + 4u] += wk * ti;
          }
        }
      }
    }

    // 2. Contract pointwise real 5x5 XC kernel Hessian with complex dx -> dv.
    bool any_nonzero_dv4 = false;
    bool any_imag_dv = false;
    for (std::size_t lg = 0; lg < tile_n; ++lg) {
      const std::size_t g = g0 + lg;
      if (cache.weights[g] == 0.0) continue;
      const double* h5 = cache.hess_w.data() + 25u * g;
      if (h5[0] == 0.0 && h5[6] == 0.0 && h5[12] == 0.0 && h5[18] == 0.0) continue;
      for (int i = 0; i < ndim; ++i) {
        double acc_r = 0.0;
        double acc_i = 0.0;
        for (int j = 0; j < ndim; ++j) {
          const double hij = h5[5 * i + j];
          acc_r += hij * dx_r[5u * lg + static_cast<std::size_t>(j)];
          acc_i += hij * dx_i[5u * lg + static_cast<std::size_t>(j)];
        }
        dv_r[5u * lg + static_cast<std::size_t>(i)] = acc_r;
        dv_i[5u * lg + static_cast<std::size_t>(i)] = acc_i;
        if (acc_i != 0.0) any_imag_dv = true;
      }
      if (needs_tau && (dv_r[5u * lg + 4u] != 0.0 || dv_i[5u * lg + 4u] != 0.0)) {
        any_nonzero_dv4 = true;
      }
    }

    // 3. Accumulate dV_xc[m] = A^T * Phi_ket + Phi_bra^H * B (+ tau terms) via BLAS3 GEMM.
    for (std::size_t m = 0; m < nk; ++m) {
      if (nk > 1u) {
        bra_buf.load(val_bra_k[m].data() + off_b, gx_bra_k[m].data() + off_b,
                     gy_bra_k[m].data() + off_b, gz_bra_k[m].data() + off_b, tile_n, nbf);
        if (!same_provider) {
          ket_buf_storage.load(val_ket_k[m].data() + off_k, gx_ket_k[m].data() + off_k,
                               gy_ket_k[m].data() + off_k, gz_ket_k[m].data() + off_k, tile_n, nbf);
        }
      }
      const ResponseAoTilePanels* ket_buf = same_provider ? &bra_buf : &ket_buf_storage;
      const bool bra_real = bra_buf.is_real;
      const bool ket_real = ket_buf->is_real;
      const bool all_real = bra_real && ket_real && !any_imag_dv;

      if (all_real) {
        for (std::size_t lg = 0; lg < tile_n; ++lg) {
          const double d0 = dv_r[5u * lg + 0u];
          const double d1 = dv_r[5u * lg + 1u];
          const double d2 = dv_r[5u * lg + 2u];
          const double d3 = dv_r[5u * lg + 3u];
          const std::size_t off = lg * nbf;
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            s_r[off + mu] = d0 * bra_buf.phi_r[off + mu] + d1 * bra_buf.gx_r[off + mu] +
                            d2 * bra_buf.gy_r[off + mu] + d3 * bra_buf.gz_r[off + mu];
            b_r[off + mu] = d1 * ket_buf->gx_r[off + mu] + d2 * ket_buf->gy_r[off + mu] +
                            d3 * ket_buf->gz_r[off + mu];
          }
        }
        tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, s_r.data(), ket_buf->phi_r.data(),
                         vxc_re[m].data(), 1.0, 1.0);
        tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, bra_buf.phi_r.data(), b_r.data(),
                         vxc_re[m].data(), 1.0, 1.0);
        if (any_nonzero_dv4) {
          const double* bgr[3]{bra_buf.gx_r.data(), bra_buf.gy_r.data(), bra_buf.gz_r.data()};
          const double* kgr[3]{ket_buf->gx_r.data(), ket_buf->gy_r.data(), ket_buf->gz_r.data()};
          for (int dir = 0; dir < 3; ++dir) {
            for (std::size_t lg = 0; lg < tile_n; ++lg) {
              const double d4 = dv_r[5u * lg + 4u];
              const std::size_t off = lg * nbf;
              for (std::size_t nu = 0; nu < nbf; ++nu) b_r[off + nu] = d4 * kgr[dir][off + nu];
            }
            tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, bgr[dir], b_r.data(), vxc_re[m].data(),
                             1.0, 1.0);
          }
        }
      } else {
        for (std::size_t lg = 0; lg < tile_n; ++lg) {
          const double d0r = dv_r[5u * lg + 0u], d0i = dv_i[5u * lg + 0u];
          const double d1r = dv_r[5u * lg + 1u], d1i = dv_i[5u * lg + 1u];
          const double d2r = dv_r[5u * lg + 2u], d2i = dv_i[5u * lg + 2u];
          const double d3r = dv_r[5u * lg + 3u], d3i = dv_i[5u * lg + 3u];
          const std::size_t off = lg * nbf;
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            // A = dv0*conj(pb) + dv1*conj(gxb) + dv2*conj(gyb) + dv3*conj(gzb)
            s_r[off + mu] = (d0r * bra_buf.phi_r[off + mu] + d0i * bra_buf.phi_i[off + mu]) +
                            (d1r * bra_buf.gx_r[off + mu] + d1i * bra_buf.gx_i[off + mu]) +
                            (d2r * bra_buf.gy_r[off + mu] + d2i * bra_buf.gy_i[off + mu]) +
                            (d3r * bra_buf.gz_r[off + mu] + d3i * bra_buf.gz_i[off + mu]);
            s_i[off + mu] = (d0i * bra_buf.phi_r[off + mu] - d0r * bra_buf.phi_i[off + mu]) +
                            (d1i * bra_buf.gx_r[off + mu] - d1r * bra_buf.gx_i[off + mu]) +
                            (d2i * bra_buf.gy_r[off + mu] - d2r * bra_buf.gy_i[off + mu]) +
                            (d3i * bra_buf.gz_r[off + mu] - d3r * bra_buf.gz_i[off + mu]);
            // B = dv1*gxk + dv2*gyk + dv3*gzk
            b_r[off + mu] = (d1r * ket_buf->gx_r[off + mu] - d1i * ket_buf->gx_i[off + mu]) +
                            (d2r * ket_buf->gy_r[off + mu] - d2i * ket_buf->gy_i[off + mu]) +
                            (d3r * ket_buf->gz_r[off + mu] - d3i * ket_buf->gz_i[off + mu]);
            b_i[off + mu] = (d1r * ket_buf->gx_i[off + mu] + d1i * ket_buf->gx_r[off + mu]) +
                            (d2r * ket_buf->gy_i[off + mu] + d2i * ket_buf->gy_r[off + mu]) +
                            (d3r * ket_buf->gz_i[off + mu] + d3i * ket_buf->gz_r[off + mu]);
          }
        }
        // V += A^T * Phi_ket
        tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, s_r.data(), ket_buf->phi_r.data(),
                         vxc_re[m].data(), 1.0, 1.0);
        if (!ket_real) {
          tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, s_i.data(), ket_buf->phi_i.data(),
                           vxc_re[m].data(), -1.0, 1.0);
          tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, s_r.data(), ket_buf->phi_i.data(),
                           vxc_im[m].data(), 1.0, 1.0);
        }
        tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, s_i.data(), ket_buf->phi_r.data(),
                         vxc_im[m].data(), 1.0, 1.0);
        // V += Phi_bra^H * B
        tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, bra_buf.phi_r.data(), b_r.data(),
                         vxc_re[m].data(), 1.0, 1.0);
        if (!bra_real) {
          tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, bra_buf.phi_i.data(), b_i.data(),
                           vxc_re[m].data(), 1.0, 1.0);
          tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, bra_buf.phi_i.data(), b_r.data(),
                           vxc_im[m].data(), -1.0, 1.0);
        }
        tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, bra_buf.phi_r.data(), b_i.data(),
                         vxc_im[m].data(), 1.0, 1.0);

        if (any_nonzero_dv4) {
          const double* bgr[3]{bra_buf.gx_r.data(), bra_buf.gy_r.data(), bra_buf.gz_r.data()};
          const double* bgi[3]{bra_buf.gx_i.data(), bra_buf.gy_i.data(), bra_buf.gz_i.data()};
          const double* kgr[3]{ket_buf->gx_r.data(), ket_buf->gy_r.data(), ket_buf->gz_r.data()};
          const double* kgi[3]{ket_buf->gx_i.data(), ket_buf->gy_i.data(), ket_buf->gz_i.data()};
          for (int dir = 0; dir < 3; ++dir) {
            for (std::size_t lg = 0; lg < tile_n; ++lg) {
              const double d4r = dv_r[5u * lg + 4u];
              const double d4i = dv_i[5u * lg + 4u];
              const std::size_t off = lg * nbf;
              for (std::size_t nu = 0; nu < nbf; ++nu) {
                b_r[off + nu] = d4r * kgr[dir][off + nu] - d4i * kgi[dir][off + nu];
                b_i[off + nu] = d4r * kgi[dir][off + nu] + d4i * kgr[dir][off + nu];
              }
            }
            tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, bgr[dir], b_r.data(), vxc_re[m].data(),
                             1.0, 1.0);
            if (!bra_real) {
              tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, bgi[dir], b_i.data(), vxc_re[m].data(),
                               1.0, 1.0);
              tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, bgi[dir], b_r.data(), vxc_im[m].data(),
                               -1.0, 1.0);
            }
            tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, bgr[dir], b_i.data(), vxc_im[m].data(),
                             1.0, 1.0);
          }
        }
      }
    }
  }
  for (std::size_t m = 0; m < nk; ++m) {
    for (std::size_t idx = 0; idx < nbf2; ++idx) {
      delta_vxc_kq[m][idx] = {vxc_re[m][idx], vxc_im[m][idx]};
    }
  }
  return true;
}

#if GENERATIVEQC_HAS_CUDA
/** Apply linearized XC kernel f_xc on CUDA (using device-resident AO tables when cached,
 * or bounded streamed tiles otherwise). */
bool apply_periodic_xc_kernel_kq_cuda(PeriodicResponseCudaEngine& cuda_engine,
                                      const PeriodicXcKernelCache& cache,
                                      const ResponseBlochAoProvider& ao_bra,
                                      const ResponseBlochAoProvider& ao_ket,
                                      const std::vector<CMat>& delta_d_kq,
                                      std::vector<CMat>& delta_vxc_kq, std::string& error) {
  const bool same_provider = (&ao_bra == &ao_ket);
  if (ao_bra.cached && ao_ket.cached) {
    return cuda_engine.apply_xc_kernel_kq_cached(delta_d_kq, delta_vxc_kq, error);
  }
  if (!cuda_engine.begin_xc_tiles(delta_d_kq, error)) return false;
  const std::size_t npts = cache.npts;
  const std::size_t tile_step = std::max<std::size_t>(
      1u, same_provider ? ao_bra.max_tile_points
                        : std::min(ao_bra.max_tile_points, ao_ket.max_tile_points));
  std::vector<CMat> tb_val, tb_gx, tb_gy, tb_gz;
  std::vector<CMat> tk_val, tk_gx, tk_gy, tk_gz;
  for (std::size_t g0 = 0; g0 < npts; g0 += tile_step) {
    const std::size_t tile_n = std::min(tile_step, npts - g0);
    const std::vector<CMat>* pb_val = nullptr;
    const std::vector<CMat>* pb_gx = nullptr;
    const std::vector<CMat>* pb_gy = nullptr;
    const std::vector<CMat>* pb_gz = nullptr;
    std::size_t base_b = 0u;
    if (!ao_bra.get_tile(g0, tile_n, tb_val, tb_gx, tb_gy, tb_gz, pb_val, pb_gx, pb_gy, pb_gz,
                         base_b, error)) {
      return false;
    }
    const std::vector<CMat>* pk_val = pb_val;
    const std::vector<CMat>* pk_gx = pb_gx;
    const std::vector<CMat>* pk_gy = pb_gy;
    const std::vector<CMat>* pk_gz = pb_gz;
    std::size_t base_k = base_b;
    if (!same_provider) {
      if (!ao_ket.get_tile(g0, tile_n, tk_val, tk_gx, tk_gy, tk_gz, pk_val, pk_gx, pk_gy, pk_gz,
                           base_k, error)) {
        return false;
      }
    }
    // Extract contiguous [0..tile_n) slice views if a provider returned a full cached buffer.
    auto slice_if_needed = [&](const std::vector<CMat>* src, std::size_t base,
                               std::vector<CMat>& tmp) -> const std::vector<CMat>& {
      if (base == 0u && (*src)[0].size() == tile_n * cache.nbf) return *src;
      tmp.resize(src->size());
      const std::size_t stride = tile_n * cache.nbf;
      const std::size_t off = base * cache.nbf;
      for (std::size_t m = 0; m < src->size(); ++m) {
        tmp[m].assign((*src)[m].begin() + static_cast<std::ptrdiff_t>(off),
                      (*src)[m].begin() + static_cast<std::ptrdiff_t>(off + stride));
      }
      return tmp;
    };
    std::vector<CMat> sb_v, sb_x, sb_y, sb_z, sk_v, sk_x, sk_y, sk_z;
    const auto& vb = slice_if_needed(pb_val, base_b, sb_v);
    const auto& xb = slice_if_needed(pb_gx, base_b, sb_x);
    const auto& yb = slice_if_needed(pb_gy, base_b, sb_y);
    const auto& zb = slice_if_needed(pb_gz, base_b, sb_z);
    const auto& vk = same_provider ? vb : slice_if_needed(pk_val, base_k, sk_v);
    const auto& xk = same_provider ? xb : slice_if_needed(pk_gx, base_k, sk_x);
    const auto& yk = same_provider ? yb : slice_if_needed(pk_gy, base_k, sk_y);
    const auto& zk = same_provider ? zb : slice_if_needed(pk_gz, base_k, sk_z);
    if (!cuda_engine.accumulate_xc_tile(g0, tile_n, same_provider, vb, xb, yb, zb, vk, xk, yk, zk,
                                        error)) {
      return false;
    }
  }
  return cuda_engine.finish_xc_tiles(delta_vxc_kq, error);
}
#endif

/** Integrate ground-state unperturbed V_xc(k_m + q) on the fixed Becke grid using cached vxc0_w. */
bool integrate_vxc0_at_kpoints(const PeriodicXcKernelCache& cache,
                               const ResponseBlochAoProvider& ao_k, std::vector<CMat>& vxc_k_out,
                               std::string& error) {
  const std::size_t nk = ao_k.kpoints->size();
  const std::size_t nbf = cache.nbf;
  const std::size_t npts = cache.npts;
  const bool needs_tau = cache.needs_tau;
  vxc_k_out.assign(nk, CMat(nbf * nbf, {0.0, 0.0}));
  if (npts == 0u || nbf == 0u || nk == 0u) return true;
  const std::size_t nbf2 = nbf * nbf;
  std::vector<std::vector<double>> vxc_re(nk, std::vector<double>(nbf2, 0.0));
  std::vector<std::vector<double>> vxc_im(nk, std::vector<double>(nbf2, 0.0));
  ResponseAoTilePanels ao_buf;
  std::vector<double> tmp_r, tmp_i;
  std::vector<double> h_r(nbf2, 0.0), h_i(nbf2, 0.0);

  const std::size_t tile_step = std::max<std::size_t>(1u, ao_k.max_tile_points);
  std::vector<CMat> t_val, t_gx, t_gy, t_gz;
  for (std::size_t g0 = 0; g0 < npts; g0 += tile_step) {
    const std::size_t tile_n = std::min(tile_step, npts - g0);
    bool any_nonzero = false;
    bool any_nonzero_vt = false;
    for (std::size_t lg = 0; lg < tile_n; ++lg) {
      const std::size_t g = g0 + lg;
      if (cache.vxc0_w[5u * g + 0u] != 0.0 || cache.vxc0_w[5u * g + 1u] != 0.0 ||
          cache.vxc0_w[5u * g + 2u] != 0.0 || cache.vxc0_w[5u * g + 3u] != 0.0 ||
          cache.vxc0_w[5u * g + 4u] != 0.0) {
        any_nonzero = true;
      }
      if (needs_tau && cache.vxc0_w[5u * g + 4u] != 0.0) any_nonzero_vt = true;
    }
    if (!any_nonzero) continue;

    const std::vector<CMat>* p_val = nullptr;
    const std::vector<CMat>* p_gx = nullptr;
    const std::vector<CMat>* p_gy = nullptr;
    const std::vector<CMat>* p_gz = nullptr;
    std::size_t base_g = 0u;
    if (!ao_k.get_tile(g0, tile_n, t_val, t_gx, t_gy, t_gz, p_val, p_gx, p_gy, p_gz, base_g,
                       error)) {
      return false;
    }
    const auto& val_k = *p_val;
    const auto& gx_k = *p_gx;
    const auto& gy_k = *p_gy;
    const auto& gz_k = *p_gz;

    const std::size_t tn = tile_n * nbf;
    if (tmp_r.size() < tn) {
      tmp_r.resize(tn);
      tmp_i.resize(tn);
    }
    const std::size_t tile_off = base_g * nbf;

    for (std::size_t m = 0; m < nk; ++m) {
      ao_buf.load(val_k[m].data() + tile_off, gx_k[m].data() + tile_off, gy_k[m].data() + tile_off,
                  gz_k[m].data() + tile_off, tile_n, nbf);
      if (ao_buf.is_real) {
        for (std::size_t lg = 0; lg < tile_n; ++lg) {
          const std::size_t g = g0 + lg;
          const double r05 = 0.5 * cache.vxc0_w[5u * g + 0u];
          const double vgx = cache.vxc0_w[5u * g + 1u];
          const double vgy = cache.vxc0_w[5u * g + 2u];
          const double vgz = cache.vxc0_w[5u * g + 3u];
          const std::size_t off = lg * nbf;
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            tmp_r[off + mu] = r05 * ao_buf.phi_r[off + mu] + vgx * ao_buf.gx_r[off + mu] +
                              vgy * ao_buf.gy_r[off + mu] + vgz * ao_buf.gz_r[off + mu];
          }
        }
        tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, tmp_r.data(), ao_buf.phi_r.data(), h_r.data(),
                         1.0, 0.0);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          for (std::size_t nu = 0; nu < nbf; ++nu) {
            vxc_re[m][mu * nbf + nu] += h_r[mu * nbf + nu] + h_r[nu * nbf + mu];
          }
        }
        if (any_nonzero_vt) {
          const double* gr_ptrs[3]{ao_buf.gx_r.data(), ao_buf.gy_r.data(), ao_buf.gz_r.data()};
          for (int dir = 0; dir < 3; ++dir) {
            for (std::size_t lg = 0; lg < tile_n; ++lg) {
              const double vt = cache.vxc0_w[5u * (g0 + lg) + 4u];
              const std::size_t off = lg * nbf;
              for (std::size_t mu = 0; mu < nbf; ++mu)
                tmp_r[off + mu] = vt * gr_ptrs[dir][off + mu];
            }
            tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, tmp_r.data(), gr_ptrs[dir],
                             vxc_re[m].data(), 1.0, 1.0);
          }
        }
      } else {
        for (std::size_t lg = 0; lg < tile_n; ++lg) {
          const std::size_t g = g0 + lg;
          const double r05 = 0.5 * cache.vxc0_w[5u * g + 0u];
          const double vgx = cache.vxc0_w[5u * g + 1u];
          const double vgy = cache.vxc0_w[5u * g + 2u];
          const double vgz = cache.vxc0_w[5u * g + 3u];
          const std::size_t off = lg * nbf;
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            tmp_r[off + mu] = r05 * ao_buf.phi_r[off + mu] + vgx * ao_buf.gx_r[off + mu] +
                              vgy * ao_buf.gy_r[off + mu] + vgz * ao_buf.gz_r[off + mu];
            tmp_i[off + mu] = r05 * ao_buf.phi_i[off + mu] + vgx * ao_buf.gx_i[off + mu] +
                              vgy * ao_buf.gy_i[off + mu] + vgz * ao_buf.gz_i[off + mu];
          }
        }
        tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, tmp_r.data(), ao_buf.phi_r.data(), h_r.data(),
                         1.0, 0.0);
        tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, tmp_i.data(), ao_buf.phi_i.data(), h_r.data(),
                         1.0, 1.0);
        tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, tmp_r.data(), ao_buf.phi_i.data(), h_i.data(),
                         1.0, 0.0);
        tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, tmp_i.data(), ao_buf.phi_r.data(), h_i.data(),
                         -1.0, 1.0);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          for (std::size_t nu = 0; nu < nbf; ++nu) {
            vxc_re[m][mu * nbf + nu] += h_r[mu * nbf + nu] + h_r[nu * nbf + mu];
            vxc_im[m][mu * nbf + nu] += h_i[mu * nbf + nu] - h_i[nu * nbf + mu];
          }
        }
        if (any_nonzero_vt) {
          const double* gr_ptrs[3]{ao_buf.gx_r.data(), ao_buf.gy_r.data(), ao_buf.gz_r.data()};
          const double* gi_ptrs[3]{ao_buf.gx_i.data(), ao_buf.gy_i.data(), ao_buf.gz_i.data()};
          for (int dir = 0; dir < 3; ++dir) {
            for (std::size_t lg = 0; lg < tile_n; ++lg) {
              const double vt = cache.vxc0_w[5u * (g0 + lg) + 4u];
              const std::size_t off = lg * nbf;
              for (std::size_t mu = 0; mu < nbf; ++mu) {
                tmp_r[off + mu] = vt * gr_ptrs[dir][off + mu];
                tmp_i[off + mu] = vt * gi_ptrs[dir][off + mu];
              }
            }
            tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, tmp_r.data(), gr_ptrs[dir],
                             vxc_re[m].data(), 1.0, 1.0);
            tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, tmp_i.data(), gi_ptrs[dir],
                             vxc_re[m].data(), 1.0, 1.0);
            tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, tmp_r.data(), gi_ptrs[dir],
                             vxc_im[m].data(), 1.0, 1.0);
            tensor::cpu_gemm('T', 'N', nbf, nbf, tile_n, tmp_i.data(), gr_ptrs[dir],
                             vxc_im[m].data(), -1.0, 1.0);
          }
        }
      }
    }
  }
  for (std::size_t m = 0; m < nk; ++m) {
    auto& vm = vxc_k_out[m];
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      vm[mu * nbf + mu] = {vxc_re[m][mu * nbf + mu], 0.0};
      for (std::size_t nu = 0; nu < mu; ++nu) {
        const Cplx avg{0.5 * (vxc_re[m][mu * nbf + nu] + vxc_re[m][nu * nbf + mu]),
                       0.5 * (vxc_im[m][mu * nbf + nu] - vxc_im[m][nu * nbf + mu])};
        vm[mu * nbf + nu] = avg;
        vm[nu * nbf + mu] = std::conj(avg);
      }
    }
  }
  return true;
}

/** Displace atom positions of a System copy along `direction` by `step`. */
core::System displace_system_atoms(const core::System& base, const std::vector<double>& direction,
                                   double step) {
  core::System moved = base;
  const std::size_t nat = moved.atoms.size();
  for (std::size_t i = 0; i < nat; ++i) {
    moved.atoms[i].position[0] += step * direction[3u * i + 0u];
    moved.atoms[i].position[1] += step * direction[3u * i + 1u];
    moved.atoms[i].position[2] += step * direction[3u * i + 2u];
  }
  return moved;
}

struct CpksGroundStateContext {
  core::PeriodicCell cell;
  std::vector<core::PeriodicKPoint> kpoints;
  std::size_t nk{};
  std::size_t nbf{};
  std::size_t nbf2{};
  std::size_t nocc{};
  core::System generated_aux0;
  const core::System* aux0_ptr{nullptr};
  const std::vector<CMat>* d0_k{nullptr};
  std::vector<CMat> s0_k, f0_k;
  std::vector<CMat> c_occ_k, c_virt_k, w0_k;
  std::vector<std::vector<double>> eps_occ_k, eps_virt_k;
  std::vector<std::size_t> nvirt_k;
  bool is_pbe0{false};
  bool is_hse06{false};
  bool has_exx{false};
  double ax{0.0};
  double madelung_const{0.0};
  integrals::PeriodicRsGdfKPoints df0;
  std::vector<double> c0;
  integrals::PeriodicRsGdfKPointsExchange exx_df0;
  detail::PeriodicUnitCellGrid grid;
  ResponseBlochAoProvider ao_k;
  PeriodicXcKernelCache xc_cache;
};

// Build the reusable unperturbed CPKS ground-state & linear-response kernel context once
// (shared across all 3 * nat Cartesian modes during Gamma-point DFPT).
bool build_cpks_ground_state_context(const core::System& orbital_system,
                                     const core::System* auxiliary_basis,
                                     const PeriodicRksOptions& rks_options,
                                     const PeriodicRksResult& converged_scf,
                                     CpksGroundStateContext& ctx,
                                     generativeqc_status& failure_status, std::string& error) {
  ctx = {};
  failure_status = GENERATIVEQC_STATUS_SUCCESS;
  if (!core::PeriodicCell::create(orbital_system.periodic.lattice, orbital_system.periodic.pbc,
                                  ctx.cell, error)) {
    failure_status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    return false;
  }
  ctx.kpoints = converged_scf.scf_kpoints;
  ctx.nk = ctx.kpoints.size();
  double wsum = 0.0;
  for (const auto& kp : ctx.kpoints) wsum += kp.weight;
  if (!(wsum > 0.0) || !std::isfinite(wsum)) {
    failure_status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    error = "periodic CPKS HVP k-point weights must have a positive finite sum";
    return false;
  }
  for (auto& kp : ctx.kpoints) kp.weight /= wsum;

  ctx.nbf = converged_scf.nbf;
  ctx.nbf2 = ctx.nbf * ctx.nbf;
  if (orbital_system.electron_count <= 0 || (orbital_system.electron_count % 2) != 0) {
    failure_status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    error = "periodic CPKS HVP requires an even positive electron count";
    return false;
  }
  ctx.nocc = static_cast<std::size_t>(orbital_system.electron_count / 2);

  // Resolve auxiliary basis (auto-generated even-tempered when not explicitly supplied).
  ctx.aux0_ptr = auxiliary_basis;
  if (ctx.aux0_ptr == nullptr) {
    if (!integrals::make_even_tempered_auxiliary_basis(orbital_system, ctx.generated_aux0, error)) {
      failure_status = classify_response_error_status(error);
      return false;
    }
    ctx.aux0_ptr = &ctx.generated_aux0;
  }

  // 1. Reconstruct converged unperturbed S_0(k), F_0(k), C_0(k), eps_0(k), D_0(k), W_0(k).
  ctx.d0_k = &converged_scf.scf_densities_k;
  if (!detail::evaluate_periodic_rks_fixed_density_fock_and_forces_cpu(
          orbital_system, ctx.aux0_ptr, ctx.kpoints, *ctx.d0_k, nullptr, rks_options, &ctx.s0_k,
          &ctx.f0_k, nullptr, error)) {
    failure_status = classify_response_error_status(error);
    return false;
  }

  ctx.c_occ_k.resize(ctx.nk);
  ctx.c_virt_k.resize(ctx.nk);
  ctx.w0_k.resize(ctx.nk);
  ctx.eps_occ_k.resize(ctx.nk);
  ctx.eps_virt_k.resize(ctx.nk);
  ctx.nvirt_k.assign(ctx.nk, 0u);
  for (std::size_t m = 0; m < ctx.nk; ++m) {
    CMat x_m;
    std::size_t nmo = 0;
    if (!detail::build_periodic_canonical_orthogonalizer_complex_pub(
            ctx.s0_k[m], ctx.nbf, rks_options.overlap_lindep_threshold, x_m, nmo, error)) {
      failure_status = classify_response_error_status(error);
      return false;
    }
    if (ctx.nocc > nmo) {
      failure_status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      error = "periodic CPKS HVP basis has fewer independent orbitals than occupied pairs";
      return false;
    }
    std::vector<double> eps_m;
    CMat coeff_m;
    detail::solve_canonical_roothaan_complex_pub(ctx.f0_k[m], x_m, ctx.nbf, nmo, eps_m, coeff_m);
    const std::size_t nvirt = nmo - ctx.nocc;
    ctx.nvirt_k[m] = nvirt;
    ctx.c_occ_k[m] = extract_mo_block(coeff_m, ctx.nbf, nmo, 0u, ctx.nocc);
    ctx.c_virt_k[m] = extract_mo_block(coeff_m, ctx.nbf, nmo, ctx.nocc, nvirt);
    ctx.eps_occ_k[m].assign(eps_m.begin(), eps_m.begin() + static_cast<std::ptrdiff_t>(ctx.nocc));
    ctx.eps_virt_k[m].assign(eps_m.begin() + static_cast<std::ptrdiff_t>(ctx.nocc), eps_m.end());
    if (nvirt > 0u && (ctx.eps_virt_k[m][0] - ctx.eps_occ_k[m][ctx.nocc - 1u]) <= 1.0e-6) {
      failure_status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
      error = "periodic CPKS HVP requires a strictly positive HOMO-LUMO gap";
      return false;
    }
    ctx.w0_k[m] = build_rks_ewd(ctx.c_occ_k[m], ctx.eps_occ_k[m], ctx.nbf, ctx.nocc);
  }

  // 2. Build linear-response Fock operator K[delta_D] = dJ[dD] - (ax/2) dK[dD] + dV_xc[dD].
  const bool is_program = (rks_options.xc_functional == PeriodicXcFunctional::Program);
  ctx.is_pbe0 = (rks_options.xc_functional == PeriodicXcFunctional::Pbe0) ||
                (is_program && rks_options.exact_exchange_fraction > 0.0);
  ctx.is_hse06 = (rks_options.xc_functional == PeriodicXcFunctional::Hse06);
  ctx.has_exx = ctx.is_pbe0 || ctx.is_hse06;
  ctx.ax = is_program ? rks_options.exact_exchange_fraction : (ctx.has_exx ? 0.25 : 0.0);

  integrals::PeriodicGaussianOptions gopt;
  gopt.screening_tolerance = rks_options.screening_tolerance;
  gopt.ewald_eta_override = rks_options.ewald_eta_override;
  gopt.df_omega_override = rks_options.df_omega_override;
  gopt.df_metric_threshold = rks_options.df_metric_threshold;
  gopt.df_memory_budget_bytes = rks_options.df_memory_budget_bytes;

  if (!integrals::build_periodic_rs_gdf_kpoints(ctx.cell, orbital_system, *ctx.aux0_ptr,
                                                ctx.kpoints, ctx.s0_k, gopt, ctx.df0, error)) {
    failure_status = classify_response_error_status(error);
    return false;
  }
  ctx.c0 = converged_scf.scf_df_coeffs;
  if (ctx.c0.empty() && !ctx.df0.build_fitted_coefficients(*ctx.d0_k, ctx.c0, error)) {
    failure_status = classify_response_error_status(error);
    return false;
  }

  if (ctx.has_exx) {
    integrals::PeriodicGaussianOptions gopt_exx = gopt;
    if (ctx.is_hse06) gopt_exx.exchange_sr_omega = rks_options.exchange_sr_omega;
    if (ctx.is_pbe0) {
      std::array<std::size_t, 3> kmesh{1u, 1u, 1u};
      if (!integrals::infer_uniform_kpoint_mesh(ctx.kpoints, kmesh, error)) {
        failure_status = classify_response_error_status(error);
        return false;
      }
      if (!integrals::evaluate_periodic_madelung_constant(
              ctx.cell, kmesh, rks_options.ewald_eta_override, rks_options.screening_tolerance,
              ctx.madelung_const, nullptr, error)) {
        failure_status = classify_response_error_status(error);
        return false;
      }
    }
    if (!integrals::build_periodic_rs_gdf_kpoints_exchange(ctx.cell, orbital_system, *ctx.aux0_ptr,
                                                           ctx.kpoints, ctx.s0_k, gopt_exx,
                                                           ctx.exx_df0, error)) {
      failure_status = classify_response_error_status(error);
      return false;
    }
  }

  if (!detail::build_periodic_becke_grid(ctx.cell, orbital_system, rks_options.grid_spec,
                                         rks_options.grid_level, ctx.grid, error)) {
    failure_status = classify_response_error_status(error);
    return false;
  }
  if (!ctx.ao_k.init(ctx.cell, orbital_system, ctx.grid, ctx.kpoints, ctx.nbf,
                     rks_options.screening_tolerance, kMaxResponseAoCacheBytes, error)) {
    failure_status = classify_response_error_status(error);
    return false;
  }
  if (!build_periodic_xc_kernel_cache(ctx.grid, ctx.kpoints, ctx.nbf, ctx.ao_k, *ctx.d0_k,
                                      rks_options, ctx.xc_cache, error)) {
    failure_status = classify_response_error_status(error);
    return false;
  }
  return true;
}

#if GENERATIVEQC_HAS_CUDA
bool init_cpks_cuda_engine(const PeriodicResponseOptions& response_options,
                           const CpksGroundStateContext& ctx,
                           PeriodicResponseCudaEngine& cuda_engine,
                           generativeqc_status& failure_status, std::string& error) {
  const std::size_t cuda_tile =
      ctx.ao_k.cached ? ctx.xc_cache.npts : std::max<std::size_t>(1u, ctx.ao_k.max_tile_points);
  if (!cuda_engine.init(response_options.device_id, error) ||
      !cuda_engine.upload_k0_gdf(ctx.nbf, ctx.df0.nbf_pair, ctx.df0.metric_rank, ctx.kpoints,
                                 ctx.df0.three_center_fit_re, ctx.df0.three_center_fit_im, error) ||
      !cuda_engine.init_xc_kernel(ctx.nk, ctx.nbf, ctx.xc_cache.npts, cuda_tile,
                                  ctx.xc_cache.needs_tau, ctx.kpoints, ctx.xc_cache.hess_w,
                                  error)) {
    failure_status = classify_response_error_status(error);
    return false;
  }
  if (ctx.ao_k.cached) {
    if (!cuda_engine.upload_xc_ao_cached(true, ctx.ao_k.val_k, ctx.ao_k.gx_k, ctx.ao_k.gy_k,
                                         ctx.ao_k.gz_k, ctx.ao_k.val_k, ctx.ao_k.gx_k,
                                         ctx.ao_k.gy_k, ctx.ao_k.gz_k, error)) {
      failure_status = classify_response_error_status(error);
      return false;
    }
  }
  return true;
}
#endif

bool solve_periodic_cpks_hvp_with_context(
    const core::System& orbital_system, const core::System* auxiliary_basis,
    const PeriodicRksOptions& rks_options,
    const std::optional<methods::named_ks::Dispersion>& dispersion,
    const std::vector<double>& unit_dir, double dir_norm,
    const PeriodicResponseOptions& response_options, const CpksGroundStateContext& ctx,
    PeriodicCpksHvpResult& result, std::string& error
#if GENERATIVEQC_HAS_CUDA
    ,
    PeriodicResponseCudaEngine* shared_cuda_engine = nullptr
#endif
);

}  // namespace

bool solve_periodic_cpks_hvp(const core::System& orbital_system,
                             const core::System* auxiliary_basis,
                             const PeriodicRksOptions& rks_options,
                             const PeriodicRksResult& converged_scf,
                             const std::optional<methods::named_ks::Dispersion>& dispersion,
                             const std::vector<double>& direction,
                             const PeriodicResponseOptions& response_options,
                             PeriodicCpksHvpResult& result, std::string& error) {
  result = {};
  if (!orbital_system.periodic.enabled) {
    result.failure_status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    error = "periodic CPKS HVP requires a periodic system";
    return false;
  }
  if (!converged_scf.converged || converged_scf.scf_kpoints.empty() ||
      converged_scf.scf_densities_k.size() != converged_scf.scf_kpoints.size()) {
    result.failure_status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    error = "periodic CPKS HVP requires a converged periodic SCF state";
    return false;
  }
  if (converged_scf.unrestricted || rks_options.unrestricted) {
    result.failure_status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    error = "periodic CPKS HVP currently requires closed-shell periodic RKS";
    return false;
  }
  if (rks_options.occupation_scheme != core::PeriodicOccupationScheme::Fixed) {
    result.failure_status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    error =
        "periodic CPKS HVP currently requires gapped fixed-occupation periodic RKS "
        "(use finite-difference HVP for smeared metallic systems)";
    return false;
  }
  const std::size_t nat = orbital_system.atoms.size();
  const std::size_t n3 = 3u * nat;
  if (nat == 0u || direction.size() != n3) {
    result.failure_status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    error = "periodic CPKS HVP direction length must equal 3 * natoms";
    return false;
  }
  if (!(response_options.tolerance > 0.0) || !std::isfinite(response_options.tolerance) ||
      response_options.max_iterations == 0u) {
    result.failure_status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    error = "periodic CPKS HVP requires finite positive tolerance and max_iterations >= 1";
    return false;
  }
  // Overflow-safe scaled Euclidean norm so huge finite directions (e.g. 1e308)
  // never overflow to infinity and corrupt unit_dir / final scaling with NaNs.
  double dir_max_abs = 0.0;
  if (!core::finite_max_abs(direction, dir_max_abs)) {
    result.failure_status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    error = "periodic CPKS HVP direction contains non-finite values";
    return false;
  }
  result.hvp.assign(n3, 0.0);
  if (dir_max_abs <= kZeroNormEps) {
    result.converged = true;
    result.iterations = 0u;
    result.residual = 0.0;
    return true;
  }
  double scaled_sq = 0.0;
  for (double v : direction) {
    const double s = v / dir_max_abs;
    scaled_sq += s * s;
  }
  const double scaled_norm = std::sqrt(scaled_sq);
  const double dir_norm = dir_max_abs * scaled_norm;
  if (!std::isfinite(dir_norm) || !(dir_norm > 0.0)) {
    result.failure_status = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    error = "periodic CPKS HVP direction Euclidean norm overflowed FP64";
    return false;
  }
  std::vector<double> unit_dir(n3);
  for (std::size_t i = 0; i < n3; ++i) unit_dir[i] = (direction[i] / dir_max_abs) / scaled_norm;

  CpksGroundStateContext ctx;
  generativeqc_status ctx_status = GENERATIVEQC_STATUS_SUCCESS;
  if (!build_cpks_ground_state_context(orbital_system, auxiliary_basis, rks_options, converged_scf,
                                       ctx, ctx_status, error)) {
    result.failure_status = ctx_status;
    return false;
  }
  return solve_periodic_cpks_hvp_with_context(orbital_system, auxiliary_basis, rks_options,
                                              dispersion, unit_dir, dir_norm, response_options, ctx,
                                              result, error);
}

namespace {

bool solve_periodic_cpks_hvp_with_context(
    const core::System& orbital_system, const core::System* auxiliary_basis,
    const PeriodicRksOptions& rks_options,
    const std::optional<methods::named_ks::Dispersion>& dispersion,
    const std::vector<double>& unit_dir, double dir_norm,
    const PeriodicResponseOptions& response_options, const CpksGroundStateContext& ctx,
    PeriodicCpksHvpResult& result, std::string& error
#if GENERATIVEQC_HAS_CUDA
    ,
    PeriodicResponseCudaEngine* shared_cuda_engine
#endif
) {
  result = {};
  const std::size_t n3 = unit_dir.size();
  result.hvp.assign(n3, 0.0);
  const std::size_t nk = ctx.nk;
  const std::size_t nbf = ctx.nbf;
  const std::size_t nbf2 = ctx.nbf2;
  const std::size_t nocc = ctx.nocc;
  const auto& kpoints = ctx.kpoints;
  const auto& d0_k = *ctx.d0_k;
  const auto& s0_k = ctx.s0_k;
  const auto& f0_k = ctx.f0_k;
  const auto& c_occ_k = ctx.c_occ_k;
  const auto& c_virt_k = ctx.c_virt_k;
  const auto& eps_occ_k = ctx.eps_occ_k;
  const auto& eps_virt_k = ctx.eps_virt_k;
  const auto& nvirt_k = ctx.nvirt_k;
  const auto& w0_k = ctx.w0_k;

  // 3. Build fixed-density skeleton perturbations (S^(1), F_skel^(1), H_skel * v).
  //    For all-electron semilocal RKS without dispersion, assemble every derivative 100%
  //    analytically from q = 0 primitive-cell DFPT operators (zero geometry FD and zero
  //    density-response FD). For hybrids, ECPs, and dispersion-corrected methods, use
  //    fixed-density central finite differences around R0 (zero SCF).
  const bool analytic_semilocal_cpks =
      (!ctx.has_exx && orbital_system.ecp_terms.empty() && !dispersion.has_value());
  std::vector<CMat> s1_k(nk, CMat(nbf2, {0.0, 0.0}));
  std::vector<CMat> f1_skel_k(nk, CMat(nbf2, {0.0, 0.0}));
  std::vector<double> hvp_skel(n3, 0.0);
  integrals::PeriodicQPointDfptIntegrals analytic_dfpt_ints;
  std::vector<std::vector<CMat>> analytic_f1_skel_modes;

  if (analytic_semilocal_cpks) {
    const std::array<double, 3> q_zero{0.0, 0.0, 0.0};
    CMat phi_ion_0;
    if (!integrals::evaluate_periodic_ion_ewald_qpoint_hessian(
            ctx.cell, orbital_system.atoms, q_zero, rks_options.ewald_eta_override,
            rks_options.screening_tolerance, phi_ion_0, error)) {
      result.failure_status = classify_response_error_status(error);
      return false;
    }
    integrals::PeriodicGaussianOptions gopt_q0;
    gopt_q0.screening_tolerance = rks_options.screening_tolerance;
    gopt_q0.ewald_eta_override = rks_options.ewald_eta_override;
    gopt_q0.df_omega_override = rks_options.df_omega_override;
    gopt_q0.df_metric_threshold = rks_options.df_metric_threshold;
    gopt_q0.df_memory_budget_bytes = rks_options.df_memory_budget_bytes;
    bool df_budget_exceeded = false;
    if (!integrals::build_periodic_qpoint_dfpt_integrals(
            ctx.cell, orbital_system, *ctx.aux0_ptr, kpoints, q_zero, d0_k, w0_k, ctx.c0, gopt_q0,
            analytic_dfpt_ints, error, &df_budget_exceeded)) {
      result.failure_status = df_budget_exceeded ? GENERATIVEQC_STATUS_OUT_OF_MEMORY
                                                 : classify_response_error_status(error);
      return false;
    }
    std::vector<std::vector<CMat>> vxc1_skel_0;
    CMat phi_xc_skel_0;
    if (!detail::evaluate_periodic_becke_xc_qpoint_skeleton_cpu(
            ctx.cell, orbital_system, ctx.grid, kpoints, q_zero, d0_k, rks_options, vxc1_skel_0,
            phi_xc_skel_0, error)) {
      result.failure_status = classify_response_error_status(error);
      return false;
    }
    analytic_f1_skel_modes.assign(n3, std::vector<CMat>(nk, CMat(nbf2, {0.0, 0.0})));
    for (std::size_t mode = 0; mode < n3; ++mode) {
      const double v_b = unit_dir[mode];
      for (std::size_t m = 0; m < nk; ++m) {
        for (std::size_t i = 0; i < nbf2; ++i) {
          const Cplx f1_ij = analytic_dfpt_ints.h1_kq[mode][m][i] +
                             analytic_dfpt_ints.j1_skel_kq[mode][m][i] + vxc1_skel_0[mode][m][i];
          analytic_f1_skel_modes[mode][m][i] = f1_ij;
          if (v_b != 0.0) {
            s1_k[m][i] += v_b * analytic_dfpt_ints.s1_kq[mode][m][i];
            f1_skel_k[m][i] += v_b * f1_ij;
          }
        }
      }
      if (v_b != 0.0) {
        for (std::size_t a = 0; a < n3; ++a) {
          const std::size_t ab = a * n3 + mode;
          const Cplx phi_skel_ab = phi_ion_0[ab] + analytic_dfpt_ints.phi_1e_q[ab] +
                                   analytic_dfpt_ints.phi_df_skel_q[ab] + phi_xc_skel_0[ab];
          hvp_skel[a] += phi_skel_ab.real() * v_b;
        }
      }
    }
    // Enforce exact Hermiticity on directional q = 0 operators S^(1) and F_skel^(1).
    for (std::size_t m = 0; m < nk; ++m) {
      for (std::size_t i = 0; i < nbf; ++i) {
        s1_k[m][i * nbf + i] = {s1_k[m][i * nbf + i].real(), 0.0};
        f1_skel_k[m][i * nbf + i] = {f1_skel_k[m][i * nbf + i].real(), 0.0};
        for (std::size_t j = 0; j < i; ++j) {
          const auto ss = 0.5 * (s1_k[m][i * nbf + j] + std::conj(s1_k[m][j * nbf + i]));
          s1_k[m][i * nbf + j] = ss;
          s1_k[m][j * nbf + i] = std::conj(ss);
          const auto fs = 0.5 * (f1_skel_k[m][i * nbf + j] + std::conj(f1_skel_k[m][j * nbf + i]));
          f1_skel_k[m][i * nbf + j] = fs;
          f1_skel_k[m][j * nbf + i] = std::conj(fs);
        }
      }
    }
  } else {
    // Fixed-density skeleton directional derivatives at R0 +/- h * unit_dir (ZERO SCF!).
    constexpr double kGeomStep = 1.0e-4;
    const core::System orb_p = displace_system_atoms(orbital_system, unit_dir, +kGeomStep);
    const core::System orb_m = displace_system_atoms(orbital_system, unit_dir, -kGeomStep);
    core::System aux_p_storage, aux_m_storage;
    const core::System* aux_p_ptr = nullptr;
    const core::System* aux_m_ptr = nullptr;
    if (auxiliary_basis != nullptr) {
      aux_p_storage = displace_system_atoms(*auxiliary_basis, unit_dir, +kGeomStep);
      aux_m_storage = displace_system_atoms(*auxiliary_basis, unit_dir, -kGeomStep);
      aux_p_ptr = &aux_p_storage;
      aux_m_ptr = &aux_m_storage;
    }

    std::vector<CMat> sp_k, sm_k, fp_k, fm_k;
    std::vector<double> forces_p, forces_m;
    if (!detail::evaluate_periodic_rks_fixed_density_fock_and_forces_cpu(
            orb_p, aux_p_ptr, kpoints, d0_k, &w0_k, rks_options, &sp_k, &fp_k, &forces_p, error) ||
        !detail::evaluate_periodic_rks_fixed_density_fock_and_forces_cpu(
            orb_m, aux_m_ptr, kpoints, d0_k, &w0_k, rks_options, &sm_k, &fm_k, &forces_m, error)) {
      result.failure_status = classify_response_error_status(error);
      return false;
    }

    if (dispersion.has_value()) {
      dispersion::PeriodicDispersionResult disp_p, disp_m;
      bool disp_oom = false;
      bool disp_ok = false;
#if GENERATIVEQC_HAS_CUDA
      if (response_options.use_cuda) {
        disp_ok = dispersion::evaluate_periodic_dispersion_cuda(
                      ctx.cell, orb_p, *dispersion, response_options.device_id, true, false, disp_p,
                      error, response_options.dispersion_maximum_bytes, &disp_oom) &&
                  dispersion::evaluate_periodic_dispersion_cuda(
                      ctx.cell, orb_m, *dispersion, response_options.device_id, true, false, disp_m,
                      error, response_options.dispersion_maximum_bytes, &disp_oom);
      } else
#endif
      {
        disp_ok = dispersion::evaluate_periodic_dispersion(
                      ctx.cell, orb_p, *dispersion, true, false, disp_p, error,
                      response_options.dispersion_maximum_bytes, &disp_oom) &&
                  dispersion::evaluate_periodic_dispersion(
                      ctx.cell, orb_m, *dispersion, true, false, disp_m, error,
                      response_options.dispersion_maximum_bytes, &disp_oom);
      }
      if (!disp_ok) {
        result.failure_status =
            disp_oom ? GENERATIVEQC_STATUS_OUT_OF_MEMORY : classify_response_error_status(error);
        return false;
      }
      for (std::size_t i = 0; i < n3; ++i) {
        forces_p[i] += disp_p.forces[i];
        forces_m[i] += disp_m.forces[i];
      }
    }

    const double inv_2h = 0.5 / kGeomStep;
    for (std::size_t m = 0; m < nk; ++m) {
      for (std::size_t i = 0; i < nbf2; ++i) {
        s1_k[m][i] = (sp_k[m][i] - sm_k[m][i]) * inv_2h;
        f1_skel_k[m][i] = (fp_k[m][i] - fm_k[m][i]) * inv_2h;
      }
    }
    for (std::size_t i = 0; i < n3; ++i) {
      hvp_skel[i] = -(forces_p[i] - forces_m[i]) * inv_2h;
    }
  }

#if GENERATIVEQC_HAS_CUDA
  PeriodicResponseCudaEngine local_cuda_engine;
  PeriodicResponseCudaEngine* cuda_engine = shared_cuda_engine;
  bool use_cuda_kernel = false;
  if (response_options.use_cuda) {
    if (cuda_engine == nullptr) {
      if (!init_cpks_cuda_engine(response_options, ctx, local_cuda_engine, result.failure_status,
                                 error)) {
        return false;
      }
      cuda_engine = &local_cuda_engine;
    }
    use_cuda_kernel = true;
  }
#endif

  auto apply_kernel_k = [&](const std::vector<CMat>& delta_d_k,
                            std::vector<CMat>& delta_f_resp_k) -> bool {
    std::vector<CMat> dj_k, dk_k, dvxc_k;
#if GENERATIVEQC_HAS_CUDA
    if (use_cuda_kernel) {
      if (!cuda_engine->apply_coulomb_j_k0(delta_d_k, dj_k, error)) return false;
      if (ctx.has_exx && !ctx.exx_df0.build_exchange_k(delta_d_k, dk_k, error)) return false;
      if (!apply_periodic_xc_kernel_kq_cuda(*cuda_engine, ctx.xc_cache, ctx.ao_k, ctx.ao_k,
                                            delta_d_k, dvxc_k, error)) {
        return false;
      }
    } else
#endif
    {
      if (!ctx.df0.build_coulomb_j(delta_d_k, dj_k, error)) return false;
      if (ctx.has_exx && !ctx.exx_df0.build_exchange_k(delta_d_k, dk_k, error)) return false;
      if (!apply_periodic_xc_kernel_kq(ctx.xc_cache, kpoints, ctx.ao_k, ctx.ao_k, delta_d_k, dvxc_k,
                                       error)) {
        return false;
      }
    }
    delta_f_resp_k.assign(nk, CMat(nbf2, {0.0, 0.0}));
    for (std::size_t m = 0; m < nk; ++m) {
      CMat s_dd_s;
      if (ctx.has_exx && ctx.is_pbe0 && ctx.madelung_const != 0.0) {
        const auto s_dd = matmul_nn(s0_k[m], nbf, nbf, delta_d_k[m], nbf);
        s_dd_s = matmul_nn(s_dd, nbf, nbf, s0_k[m], nbf);
      }
      for (std::size_t i = 0; i < nbf2; ++i) {
        Cplx v = dj_k[m][i] + dvxc_k[m][i];
        if (ctx.has_exx) {
          v -= 0.5 * ctx.ax * dk_k[m][i];
          if (ctx.is_pbe0 && ctx.madelung_const != 0.0) {
            v -= 0.5 * ctx.ax * ctx.madelung_const * s_dd_s[i];
          }
        }
        delta_f_resp_k[m][i] = v;
      }
      // Enforce exact Hermiticity.
      for (std::size_t i = 0; i < nbf; ++i) {
        delta_f_resp_k[m][i * nbf + i] = {delta_f_resp_k[m][i * nbf + i].real(), 0.0};
        for (std::size_t j = 0; j < i; ++j) {
          const auto s =
              0.5 * (delta_f_resp_k[m][i * nbf + j] + std::conj(delta_f_resp_k[m][j * nbf + i]));
          delta_f_resp_k[m][i * nbf + j] = s;
          delta_f_resp_k[m][j * nbf + i] = std::conj(s);
        }
      }
    }
    return true;
  };

  // 4. Matrix-free Sternheimer PCG for U_{ai}(k) (virtual x occupied).
  std::vector<CMat> delta_d_oo_k(nk, CMat(nbf2, {0.0, 0.0}));
  for (std::size_t m = 0; m < nk; ++m) {
    const auto s1_co = matmul_nn(s1_k[m], nbf, nbf, c_occ_k[m], nocc);
    const auto s1_oo = matmul_hn(c_occ_k[m], nbf, nocc, s1_co, nocc);
    const auto co_s1oo = matmul_nn(c_occ_k[m], nbf, nocc, s1_oo, nocc);
    delta_d_oo_k[m] = matmul_nh(co_s1oo, nbf, nocc, c_occ_k[m], nbf);
    for (auto& v : delta_d_oo_k[m]) v *= -2.0;
  }

  std::vector<CMat> k_oo_k;
  if (!apply_kernel_k(delta_d_oo_k, k_oo_k)) {
    result.failure_status = classify_response_error_status(error);
    return false;
  }

  // Build RHS B_{ai}(k) = -(C_v^H (F_skel^(1) + K[dD_oo]) C_o - (C_v^H S^(1) C_o) diag(eps_o)).
  std::vector<CMat> rhs_k(nk);
  std::size_t total_vo = 0;
  for (std::size_t m = 0; m < nk; ++m) {
    const std::size_t nv = nvirt_k[m];
    total_vo += nv * nocc;
    rhs_k[m].assign(nv * nocc, {0.0, 0.0});
    if (nv == 0u) continue;
    CMat f_eff(nbf2);
    for (std::size_t i = 0; i < nbf2; ++i) f_eff[i] = f1_skel_k[m][i] + k_oo_k[m][i];
    const auto f_co = matmul_nn(f_eff, nbf, nbf, c_occ_k[m], nocc);
    const auto f_vo = matmul_hn(c_virt_k[m], nbf, nv, f_co, nocc);
    const auto s_co = matmul_nn(s1_k[m], nbf, nbf, c_occ_k[m], nocc);
    const auto s_vo = matmul_hn(c_virt_k[m], nbf, nv, s_co, nocc);
    for (std::size_t a = 0; a < nv; ++a) {
      for (std::size_t i = 0; i < nocc; ++i) {
        rhs_k[m][a * nocc + i] = -(f_vo[a * nocc + i] - s_vo[a * nocc + i] * eps_occ_k[m][i]);
      }
    }
  }

  auto build_dd_ov = [&](const std::vector<CMat>& u_k) {
    std::vector<CMat> dd(nk, CMat(nbf2, {0.0, 0.0}));
    for (std::size_t m = 0; m < nk; ++m) {
      const std::size_t nv = nvirt_k[m];
      if (nv == 0u) continue;
      const auto cv_u = matmul_nn(c_virt_k[m], nbf, nv, u_k[m], nocc);
      const auto term = matmul_nh(cv_u, nbf, nocc, c_occ_k[m], nbf);
      for (std::size_t i = 0; i < nbf; ++i) {
        for (std::size_t j = 0; j < nbf; ++j) {
          dd[m][i * nbf + j] = 2.0 * (term[i * nbf + j] + std::conj(term[j * nbf + i]));
        }
      }
    }
    return dd;
  };

  auto apply_sternheimer = [&](const std::vector<CMat>& u_k, std::vector<CMat>& au_k) -> bool {
    const auto dd_ov = build_dd_ov(u_k);
    std::vector<CMat> k_ov;
    if (!apply_kernel_k(dd_ov, k_ov)) return false;
    au_k.resize(nk);
    for (std::size_t m = 0; m < nk; ++m) {
      const std::size_t nv = nvirt_k[m];
      au_k[m].assign(nv * nocc, {0.0, 0.0});
      if (nv == 0u) continue;
      const auto k_co = matmul_nn(k_ov[m], nbf, nbf, c_occ_k[m], nocc);
      const auto k_vo = matmul_hn(c_virt_k[m], nbf, nv, k_co, nocc);
      for (std::size_t a = 0; a < nv; ++a) {
        for (std::size_t i = 0; i < nocc; ++i) {
          const double gap = eps_virt_k[m][a] - eps_occ_k[m][i];
          au_k[m][a * nocc + i] = gap * u_k[m][a * nocc + i] + k_vo[a * nocc + i];
        }
      }
    }
    return true;
  };

  auto dot_vo = [&](const std::vector<CMat>& x_k, const std::vector<CMat>& y_k) -> double {
    double acc = 0.0;
    for (std::size_t m = 0; m < nk; ++m) {
      const double wk = kpoints[m].weight;
      double loc = 0.0;
      for (std::size_t i = 0; i < x_k[m].size(); ++i) {
        loc += (std::conj(x_k[m][i]) * y_k[m][i]).real();
      }
      acc += wk * loc;
    }
    return acc;
  };

  auto apply_precond = [&](const std::vector<CMat>& r_k, std::vector<CMat>& z_k) {
    z_k.resize(nk);
    for (std::size_t m = 0; m < nk; ++m) {
      const std::size_t nv = nvirt_k[m];
      z_k[m].assign(nv * nocc, {0.0, 0.0});
      for (std::size_t a = 0; a < nv; ++a) {
        for (std::size_t i = 0; i < nocc; ++i) {
          const double inv_gap = 1.0 / (eps_virt_k[m][a] - eps_occ_k[m][i]);
          z_k[m][a * nocc + i] = r_k[m][a * nocc + i] * inv_gap;
        }
      }
    }
  };

  std::vector<CMat> u_k(nk);
  for (std::size_t m = 0; m < nk; ++m) u_k[m].assign(nvirt_k[m] * nocc, {0.0, 0.0});

  unsigned iters = 0;
  double res_norm = std::sqrt(std::max(0.0, dot_vo(rhs_k, rhs_k)));
  const double rhs_norm = res_norm;
  const double target = response_options.tolerance * std::max(1.0, rhs_norm);
  bool converged = (total_vo == 0u || res_norm <= target);

  if (!converged) {
    std::vector<CMat> r_k = rhs_k;
    std::vector<CMat> z_k, p_k, ap_k;
    apply_precond(r_k, z_k);
    p_k = z_k;
    double rz = dot_vo(r_k, z_k);

    for (unsigned it = 1u; it <= response_options.max_iterations; ++it) {
      iters = it;
      if (!apply_sternheimer(p_k, ap_k)) {
        result.failure_status = classify_response_error_status(error);
        return false;
      }
      const double pap = dot_vo(p_k, ap_k);
      if (!(pap > 1.0e-30) || !std::isfinite(pap)) {
        result.failure_status = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
        error = "periodic CPKS Sternheimer PCG encountered non-positive curvature";
        return false;
      }
      const double alpha = rz / pap;
      for (std::size_t m = 0; m < nk; ++m) {
        for (std::size_t i = 0; i < u_k[m].size(); ++i) {
          u_k[m][i] += alpha * p_k[m][i];
          r_k[m][i] -= alpha * ap_k[m][i];
        }
      }
      res_norm = std::sqrt(std::max(0.0, dot_vo(r_k, r_k)));
      if (res_norm <= target) {
        converged = true;
        break;
      }
      apply_precond(r_k, z_k);
      const double rz_new = dot_vo(r_k, z_k);
      const double beta = rz_new / std::max(rz, 1.0e-300);
      for (std::size_t m = 0; m < nk; ++m) {
        for (std::size_t i = 0; i < p_k[m].size(); ++i) {
          p_k[m][i] = z_k[m][i] + beta * p_k[m][i];
        }
      }
      rz = rz_new;
    }
  }
  if (!converged) {
    result.failure_status = GENERATIVEQC_STATUS_NOT_CONVERGED;
    error = "periodic CPKS Sternheimer linear solver did not converge within max_iterations";
    return false;
  }

  // 5. Reconstruct total delta_D(k), delta_F(k), and gauge-invariant delta_W(k).
  const auto dd_ov_k = build_dd_ov(u_k);
  std::vector<CMat> delta_d_k(nk, CMat(nbf2, {0.0, 0.0}));
  for (std::size_t m = 0; m < nk; ++m) {
    for (std::size_t i = 0; i < nbf2; ++i) {
      delta_d_k[m][i] = delta_d_oo_k[m][i] + dd_ov_k[m][i];
    }
  }
  std::vector<CMat> k_total_k;
  if (!apply_kernel_k(delta_d_k, k_total_k)) {
    result.failure_status = classify_response_error_status(error);
    return false;
  }

  std::vector<CMat> delta_w_k(nk, CMat(nbf2, {0.0, 0.0}));
  for (std::size_t m = 0; m < nk; ++m) {
    CMat df_tot(nbf2);
    for (std::size_t i = 0; i < nbf2; ++i) df_tot[i] = f1_skel_k[m][i] + k_total_k[m][i];
    const auto f0_d0 = matmul_nn(f0_k[m], nbf, nbf, d0_k[m], nbf);
    const auto d0_f0 = matmul_nn(d0_k[m], nbf, nbf, f0_k[m], nbf);
    const auto t1 = matmul_nn(delta_d_k[m], nbf, nbf, f0_d0, nbf);
    const auto t2 = matmul_nn(d0_f0, nbf, nbf, delta_d_k[m], nbf);
    const auto d0_df = matmul_nn(d0_k[m], nbf, nbf, df_tot, nbf);
    const auto t3 = matmul_nn(d0_df, nbf, nbf, d0_k[m], nbf);
    for (std::size_t i = 0; i < nbf2; ++i) {
      delta_w_k[m][i] = 0.5 * (t1[i] + t2[i] + t3[i]);
    }
  }

  // 6. Exact response force derivative at fixed R0:
  //    - For all-electron semilocal RKS without dispersion, contract directly with analytic
  //      mode derivatives: h_resp[a] = sum_k w_k Re(Tr[dD^H F_skel,a^(1)] - Tr[dW^H S_a^(1)]).
  //    - For hybrids, ECPs, and dispersion, evaluate -d/d(eta) f(R0; D0 + eta dD, W0 + eta dW).
  std::vector<double> hvp_resp(n3, 0.0);
  if (analytic_semilocal_cpks) {
    for (std::size_t a = 0; a < n3; ++a) {
      double acc = 0.0;
      for (std::size_t m = 0; m < nk; ++m) {
        const double wk = kpoints[m].weight;
        const auto* ddm = delta_d_k[m].data();
        const auto* dwm = delta_w_k[m].data();
        const auto* fa = analytic_f1_skel_modes[a][m].data();
        const auto* sa = analytic_dfpt_ints.s1_kq[a][m].data();
        double loc = 0.0;
        for (std::size_t idx = 0; idx < nbf2; ++idx) {
          loc += (std::conj(ddm[idx]) * fa[idx] - std::conj(dwm[idx]) * sa[idx]).real();
        }
        acc += wk * loc;
      }
      hvp_resp[a] = acc;
    }
  } else {
    // Gate on both delta_D and delta_W: even when delta_D == 0 (e.g. minimal basis
    // with nvirt == 0 and S_v^(1) == 0), delta_W = 0.5 * D0 * F_skel,v^(1) * D0 is
    // nonzero and contributes -Tr[delta_W^H S_a^(1)] to the response HVP.
    double dd_max = 0.0;
    double dw_max = 0.0;
    for (std::size_t m = 0; m < nk; ++m) {
      for (const auto& v : delta_d_k[m]) (void)core::update_finite_max_abs(dd_max, std::abs(v));
      for (const auto& v : delta_w_k[m]) (void)core::update_finite_max_abs(dw_max, std::abs(v));
    }
    const double resp_max = std::max(dd_max, dw_max);
    if (resp_max > 1.0e-15) {
      // Scale eta_step to keep nonlinear density perturbations |eta * dD| <= 1e-5 while
      // avoiding FP64 cancellation when |dD| is tiny or zero (the Pulay term in W is linear).
      const double eta_step = (dd_max > 1.0e-15)
                                  ? std::min(1.0e-5 / dd_max, 1.0 / std::max(1.0, dw_max))
                                  : (1.0 / dw_max);
      std::vector<CMat> dp_k(nk, CMat(nbf2)), dm_k(nk, CMat(nbf2));
      std::vector<CMat> wp_k(nk, CMat(nbf2)), wm_k(nk, CMat(nbf2));
      for (std::size_t m = 0; m < nk; ++m) {
        for (std::size_t i = 0; i < nbf2; ++i) {
          dp_k[m][i] = d0_k[m][i] + eta_step * delta_d_k[m][i];
          dm_k[m][i] = d0_k[m][i] - eta_step * delta_d_k[m][i];
          wp_k[m][i] = w0_k[m][i] + eta_step * delta_w_k[m][i];
          wm_k[m][i] = w0_k[m][i] - eta_step * delta_w_k[m][i];
        }
      }
      std::vector<double> fp_resp, fm_resp;
      if (!detail::evaluate_periodic_rks_fixed_density_fock_and_forces_cpu(
              orbital_system, ctx.aux0_ptr, kpoints, dp_k, &wp_k, rks_options, nullptr, nullptr,
              &fp_resp, error) ||
          !detail::evaluate_periodic_rks_fixed_density_fock_and_forces_cpu(
              orbital_system, ctx.aux0_ptr, kpoints, dm_k, &wm_k, rks_options, nullptr, nullptr,
              &fm_resp, error)) {
        result.failure_status = classify_response_error_status(error);
        return false;
      }
      const double inv_2eta = 0.5 / eta_step;
      for (std::size_t i = 0; i < n3; ++i) {
        hvp_resp[i] = -(fp_resp[i] - fm_resp[i]) * inv_2eta;
      }
    }
  }

  for (std::size_t i = 0; i < n3; ++i) {
    result.hvp[i] = dir_norm * (hvp_skel[i] + hvp_resp[i]);
    if (!std::isfinite(result.hvp[i])) {
      result.failure_status = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
      error = "periodic CPKS HVP produced non-finite output after rescaling";
      return false;
    }
  }
  result.converged = true;
  result.iterations = iters;
  result.residual = res_norm;
  return true;
}

}  // namespace

bool solve_periodic_dfpt_qpoint(const core::System& orbital_system,
                                const core::System* auxiliary_basis,
                                const PeriodicRksOptions& rks_options,
                                const PeriodicRksResult& converged_scf,
                                const std::optional<methods::named_ks::Dispersion>& dispersion,
                                const std::array<double, 3>& q_fractional,
                                const PeriodicResponseOptions& response_options,
                                PeriodicDfptQPointResult& result, std::string& error) {
  result = {};
  if (!orbital_system.periodic.enabled) {
    result.failure_status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    error = "periodic q-point DFPT requires a periodic system";
    return false;
  }
  if (!converged_scf.converged || converged_scf.scf_kpoints.empty() ||
      converged_scf.scf_densities_k.size() != converged_scf.scf_kpoints.size()) {
    result.failure_status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    error = "periodic q-point DFPT requires a converged periodic SCF state";
    return false;
  }
  if (converged_scf.unrestricted || rks_options.unrestricted) {
    result.failure_status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    error = "primitive-cell periodic DFPT currently requires closed-shell periodic RKS";
    return false;
  }
  if (rks_options.occupation_scheme != core::PeriodicOccupationScheme::Fixed) {
    result.failure_status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    error = "primitive-cell periodic DFPT currently requires gapped fixed-occupation periodic RKS";
    return false;
  }
  for (double qv : q_fractional) {
    if (!std::isfinite(qv)) {
      result.failure_status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      error = "periodic q-point DFPT wavevector must be finite";
      return false;
    }
  }
  if (!(response_options.tolerance > 0.0) || !std::isfinite(response_options.tolerance) ||
      response_options.max_iterations == 0u) {
    result.failure_status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    error = "periodic q-point DFPT requires finite positive tolerance and max_iterations >= 1";
    return false;
  }

  const std::size_t nat = orbital_system.atoms.size();
  const std::size_t nmodes = 3u * nat;
  result.natoms = nat;
  result.force_constants_q.assign(nmodes * nmodes, {0.0, 0.0});

  const std::array<double, 3> q_frac{
      wrap_q_mhalf_half(q_fractional[0]),
      wrap_q_mhalf_half(q_fractional[1]),
      wrap_q_mhalf_half(q_fractional[2]),
  };
  const bool q_is_zero = (std::abs(q_frac[0]) <= 1.0e-12 && std::abs(q_frac[1]) <= 1.0e-12 &&
                          std::abs(q_frac[2]) <= 1.0e-12);

  const bool is_program = (rks_options.xc_functional == PeriodicXcFunctional::Program);
  const bool has_exx = (rks_options.xc_functional == PeriodicXcFunctional::Pbe0) ||
                       (rks_options.xc_functional == PeriodicXcFunctional::Hse06) ||
                       (is_program && rks_options.exact_exchange_fraction > 0.0);
  const bool can_use_analytic_dfpt =
      (!has_exx && orbital_system.ecp_terms.empty() && !dispersion.has_value());

  // Case 1: Gamma-point (q = 0) fallback for hybrids, ECPs, and dispersion-corrected methods via
  // CPKS HVP across all 3 * nat modes (hoisting shared ground-state DF, grid, AO, and XC kernel
  // setup once outside the mode loop). All-electron semilocal RKS at BOTH q = 0 and q != 0 uses
  // the 100% analytic zero-FD primitive-cell DFPT path below.
  if (q_is_zero && !can_use_analytic_dfpt) {
    CpksGroundStateContext ctx;
    generativeqc_status ctx_status = GENERATIVEQC_STATUS_SUCCESS;
    if (!build_cpks_ground_state_context(orbital_system, auxiliary_basis, rks_options,
                                         converged_scf, ctx, ctx_status, error)) {
      result.failure_status = ctx_status;
      return false;
    }
#if GENERATIVEQC_HAS_CUDA
    // Hoist CUDA engine creation and ground-state GDF/XC/AO H2D uploads once
    // across all 3 * nat vibrational modes instead of repeating them per mode.
    PeriodicResponseCudaEngine shared_cuda_engine;
    PeriodicResponseCudaEngine* shared_cuda_engine_ptr = nullptr;
    if (response_options.use_cuda) {
      if (!init_cpks_cuda_engine(response_options, ctx, shared_cuda_engine, result.failure_status,
                                 error)) {
        return false;
      }
      shared_cuda_engine_ptr = &shared_cuda_engine;
    }
#endif
    unsigned total_iters = 0;
    double max_res = 0.0;
    std::vector<double> unit(nmodes, 0.0);
    for (std::size_t b = 0; b < nmodes; ++b) {
      std::fill(unit.begin(), unit.end(), 0.0);
      unit[b] = 1.0;
      PeriodicCpksHvpResult hvp_res;
      if (!solve_periodic_cpks_hvp_with_context(orbital_system, auxiliary_basis, rks_options,
                                                dispersion, unit, 1.0, response_options, ctx,
                                                hvp_res, error
#if GENERATIVEQC_HAS_CUDA
                                                ,
                                                shared_cuda_engine_ptr
#endif
                                                )) {
        result.failure_status = hvp_res.failure_status;
        return false;
      }
      total_iters += hvp_res.iterations;
      max_res = std::max(max_res, hvp_res.residual);
      for (std::size_t a = 0; a < nmodes; ++a) {
        result.force_constants_q[a * nmodes + b] = {hvp_res.hvp[a], 0.0};
      }
    }
    // Record pre-symmetrization asymmetry max |Phi_raw - Phi_raw^T| before symmetrizing.
    double raw_sym_err = 0.0;
    for (std::size_t a = 0; a < nmodes; ++a) {
      for (std::size_t b = 0; b < a; ++b) {
        const double diff = std::abs(result.force_constants_q[a * nmodes + b].real() -
                                     result.force_constants_q[b * nmodes + a].real());
        raw_sym_err = std::max(raw_sym_err, diff);
        const double sym = 0.5 * (result.force_constants_q[a * nmodes + b].real() +
                                  result.force_constants_q[b * nmodes + a].real());
        result.force_constants_q[a * nmodes + b] = {sym, 0.0};
        result.force_constants_q[b * nmodes + a] = {sym, 0.0};
      }
    }
    result.converged = true;
    result.total_iterations = total_iters;
    result.max_residual = max_res;
    result.raw_symmetry_error = raw_sym_err;
    return true;
  }

  // Case 2: 100% analytic primitive-cell DFPT (all-electron semilocal RKS at both q = 0 and
  // nonzero q, with zero finite differences and zero supercell expansion).
  if (has_exx) {
    result.failure_status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    error =
        "nonzero-q primitive-cell DFPT currently supports semilocal periodic RKS functionals "
        "(use supercell finite differences or q=0 CPKS for periodic hybrids)";
    return false;
  }
  if (!orbital_system.ecp_terms.empty()) {
    result.failure_status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    error =
        "nonzero-q primitive-cell DFPT currently supports all-electron periodic semilocal RKS "
        "(use supercell finite differences or q=0 CPKS for periodic ECP systems)";
    return false;
  }
  if (dispersion.has_value()) {
    result.failure_status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    error =
        "nonzero-q primitive-cell DFPT does not yet include q-modulated dispersion force constants "
        "(use supercell finite differences or q=0 CPKS for dispersion-corrected methods)";
    return false;
  }

  core::PeriodicCell cell;
  if (!core::PeriodicCell::create(orbital_system.periodic.lattice, orbital_system.periodic.pbc,
                                  cell, error)) {
    result.failure_status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    return false;
  }
  std::vector<core::PeriodicKPoint> kpoints = converged_scf.scf_kpoints;
  const std::size_t nk = kpoints.size();
  double wsum = 0.0;
  for (const auto& kp : kpoints) wsum += kp.weight;
  if (!(wsum > 0.0) || !std::isfinite(wsum)) {
    result.failure_status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    error = "periodic DFPT k-point weights must have a positive finite sum";
    return false;
  }
  for (auto& kp : kpoints) kp.weight /= wsum;

  std::vector<core::PeriodicKPoint> kpoints_plus_q = kpoints;
  for (std::size_t m = 0; m < nk; ++m) {
    for (int d = 0; d < 3; ++d) kpoints_plus_q[m].fractional[d] += q_frac[d];
  }

  const std::size_t nbf = converged_scf.nbf;
  const std::size_t nbf2 = nbf * nbf;
  if (orbital_system.electron_count <= 0 || (orbital_system.electron_count % 2) != 0) {
    result.failure_status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    error = "periodic q-point DFPT requires an even positive electron count";
    return false;
  }
  const std::size_t nocc = static_cast<std::size_t>(orbital_system.electron_count / 2);

  core::System generated_aux;
  const core::System* aux_ptr = auxiliary_basis;
  if (aux_ptr == nullptr) {
    if (!integrals::make_even_tempered_auxiliary_basis(orbital_system, generated_aux, error)) {
      result.failure_status = classify_response_error_status(error);
      return false;
    }
    aux_ptr = &generated_aux;
  }

  integrals::PeriodicGaussianOptions gopt;
  gopt.screening_tolerance = rks_options.screening_tolerance;
  gopt.ewald_eta_override = rks_options.ewald_eta_override;
  gopt.df_omega_override = rks_options.df_omega_override;
  gopt.df_metric_threshold = rks_options.df_metric_threshold;
  gopt.df_memory_budget_bytes = rks_options.df_memory_budget_bytes;

  // 1. Reconstruct converged unperturbed states at {k_m} AND non-SCF states at {k_m + q}.
  const auto& d0_k = converged_scf.scf_densities_k;
  std::vector<CMat> s0_k, f0_k;
  if (!detail::evaluate_periodic_rks_fixed_density_fock_and_forces_cpu(
          orbital_system, aux_ptr, kpoints, d0_k, nullptr, rks_options, &s0_k, &f0_k, nullptr,
          error)) {
    result.failure_status = classify_response_error_status(error);
    return false;
  }

  // Obtain converged q=0 auxiliary fitting coefficients c0.
  std::vector<double> c0 = converged_scf.scf_df_coeffs;
  if (c0.empty()) {
    integrals::PeriodicRsGdfKPoints df0;
    if (!integrals::build_periodic_rs_gdf_kpoints(cell, orbital_system, *aux_ptr, kpoints, s0_k,
                                                  gopt, df0, error) ||
        !df0.build_fitted_coefficients(d0_k, c0, error)) {
      result.failure_status = classify_response_error_status(error);
      return false;
    }
  }

  // Build fixed Becke grid and bounded Bloch AO providers at {k_m} (and {k_m + q} when q != 0).
  detail::PeriodicUnitCellGrid grid;
  if (!detail::build_periodic_becke_grid(cell, orbital_system, rks_options.grid_spec,
                                         rks_options.grid_level, grid, error)) {
    result.failure_status = classify_response_error_status(error);
    return false;
  }
  ResponseBlochAoProvider ao_k, ao_kpq_storage;
  const std::size_t ao_budget =
      q_is_zero ? kMaxResponseAoCacheBytes : kMaxResponseAoCacheBytes / 2u;
  if (!ao_k.init(cell, orbital_system, grid, kpoints, nbf, rks_options.screening_tolerance,
                 ao_budget, error)) {
    result.failure_status = classify_response_error_status(error);
    return false;
  }
  if (!q_is_zero && !ao_kpq_storage.init(cell, orbital_system, grid, kpoints_plus_q, nbf,
                                         rks_options.screening_tolerance, ao_budget, error)) {
    result.failure_status = classify_response_error_status(error);
    return false;
  }
  const ResponseBlochAoProvider& ao_kpq = q_is_zero ? ao_k : ao_kpq_storage;
  PeriodicXcKernelCache xc_cache;
  if (!build_periodic_xc_kernel_cache(grid, kpoints, nbf, ao_k, d0_k, rks_options, xc_cache,
                                      error)) {
    result.failure_status = classify_response_error_status(error);
    return false;
  }

  // Non-SCF Fock at {k_m + q} using exact converged density (at q = 0, reuse s0_k and f0_k).
  std::vector<CMat> s0_kpq;
  std::vector<CMat> f0_kpq;
  if (q_is_zero) {
    s0_kpq = s0_k;
    f0_kpq = f0_k;
  } else {
    integrals::PeriodicOneElectronKPoints one_e_kpq;
    if (!integrals::build_periodic_one_electron_kpoints(cell, orbital_system, kpoints_plus_q, gopt,
                                                        one_e_kpq, error)) {
      result.failure_status = classify_response_error_status(error);
      return false;
    }
    integrals::PeriodicRsGdfKPoints df_kpq;
    std::vector<CMat> j0_kpq, vxc0_kpq;
    if (!integrals::build_periodic_rs_gdf_kpoints(cell, orbital_system, *aux_ptr, kpoints_plus_q,
                                                  one_e_kpq.overlap_k, gopt, df_kpq, error) ||
        !df_kpq.build_coulomb_j_from_fitted_coefficients(c0, j0_kpq, error) ||
        !integrate_vxc0_at_kpoints(xc_cache, ao_kpq, vxc0_kpq, error)) {
      result.failure_status = classify_response_error_status(error);
      return false;
    }
    s0_kpq = std::move(one_e_kpq.overlap_k);
    f0_kpq.assign(nk, CMat(nbf2, {0.0, 0.0}));
    for (std::size_t m = 0; m < nk; ++m) {
      for (std::size_t i = 0; i < nbf2; ++i) {
        f0_kpq[m][i] =
            one_e_kpq.kinetic_k[m][i] + one_e_kpq.nuclear_k[m][i] + j0_kpq[m][i] + vxc0_kpq[m][i];
      }
      for (std::size_t i = 0; i < nbf; ++i) {
        f0_kpq[m][i * nbf + i] = {f0_kpq[m][i * nbf + i].real(), 0.0};
        for (std::size_t j = 0; j < i; ++j) {
          const auto s = 0.5 * (f0_kpq[m][i * nbf + j] + std::conj(f0_kpq[m][j * nbf + i]));
          f0_kpq[m][i * nbf + j] = s;
          f0_kpq[m][j * nbf + i] = std::conj(s);
        }
      }
    }
  }

  // Canonical MO decompositions at {k_m} and {k_m + q}.
  std::vector<CMat> c_occ_k(nk), c_virt_k(nk), w0_k(nk);
  std::vector<CMat> c_occ_kpq(nk), c_virt_kpq(nk), d0_kpq(nk);
  std::vector<std::vector<double>> eps_occ_k(nk), eps_virt_k(nk);
  std::vector<std::vector<double>> eps_occ_kpq(nk), eps_virt_kpq(nk);
  std::vector<std::size_t> nvirt_k(nk, 0u), nvirt_kpq(nk, 0u);

  for (std::size_t m = 0; m < nk; ++m) {
    CMat x_k, x_kpq;
    std::size_t nmo_k = 0, nmo_kpq = 0;
    if (!detail::build_periodic_canonical_orthogonalizer_complex_pub(
            s0_k[m], nbf, rks_options.overlap_lindep_threshold, x_k, nmo_k, error) ||
        !detail::build_periodic_canonical_orthogonalizer_complex_pub(
            s0_kpq[m], nbf, rks_options.overlap_lindep_threshold, x_kpq, nmo_kpq, error)) {
      result.failure_status = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
      return false;
    }
    if (nocc > nmo_k || nocc > nmo_kpq) {
      result.failure_status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      error = "periodic q-point DFPT basis has fewer independent orbitals than occupied pairs";
      return false;
    }
    std::vector<double> eps_m, eps_mp;
    CMat coeff_m, coeff_mp;
    detail::solve_canonical_roothaan_complex_pub(f0_k[m], x_k, nbf, nmo_k, eps_m, coeff_m);
    detail::solve_canonical_roothaan_complex_pub(f0_kpq[m], x_kpq, nbf, nmo_kpq, eps_mp, coeff_mp);

    nvirt_k[m] = nmo_k - nocc;
    nvirt_kpq[m] = nmo_kpq - nocc;
    c_occ_k[m] = extract_mo_block(coeff_m, nbf, nmo_k, 0u, nocc);
    c_virt_k[m] = extract_mo_block(coeff_m, nbf, nmo_k, nocc, nvirt_k[m]);
    eps_occ_k[m].assign(eps_m.begin(), eps_m.begin() + static_cast<std::ptrdiff_t>(nocc));
    eps_virt_k[m].assign(eps_m.begin() + static_cast<std::ptrdiff_t>(nocc), eps_m.end());
    w0_k[m] = build_rks_ewd(c_occ_k[m], eps_occ_k[m], nbf, nocc);

    c_occ_kpq[m] = extract_mo_block(coeff_mp, nbf, nmo_kpq, 0u, nocc);
    c_virt_kpq[m] = extract_mo_block(coeff_mp, nbf, nmo_kpq, nocc, nvirt_kpq[m]);
    eps_occ_kpq[m].assign(eps_mp.begin(), eps_mp.begin() + static_cast<std::ptrdiff_t>(nocc));
    eps_virt_kpq[m].assign(eps_mp.begin() + static_cast<std::ptrdiff_t>(nocc), eps_mp.end());
    d0_kpq[m] = build_rks_density(c_occ_kpq[m], nbf, nocc);

    if ((nvirt_kpq[m] > 0u && (eps_virt_kpq[m][0] - eps_occ_k[m][nocc - 1u]) <= 1.0e-6) ||
        (nvirt_k[m] > 0u && (eps_virt_k[m][0] - eps_occ_kpq[m][nocc - 1u]) <= 1.0e-6)) {
      result.failure_status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
      error = "periodic q-point DFPT requires a strictly positive indirect band gap at k and k+q";
      return false;
    }
  }

  // 2. Build exact primitive-cell q-point integral bundles (ion Ewald, 1e, RS-GDF, Becke XC).
  CMat phi_ion_q;
  if (!integrals::evaluate_periodic_ion_ewald_qpoint_hessian(
          cell, orbital_system.atoms, q_frac, rks_options.ewald_eta_override,
          rks_options.screening_tolerance, phi_ion_q, error)) {
    result.failure_status = classify_response_error_status(error);
    return false;
  }

  integrals::PeriodicQPointDfptIntegrals dfpt_ints;
  bool df_budget_exceeded = false;
  if (!integrals::build_periodic_qpoint_dfpt_integrals(cell, orbital_system, *aux_ptr, kpoints,
                                                       q_frac, d0_k, w0_k, c0, gopt, dfpt_ints,
                                                       error, &df_budget_exceeded)) {
    result.failure_status = df_budget_exceeded ? GENERATIVEQC_STATUS_OUT_OF_MEMORY
                                               : classify_response_error_status(error);
    return false;
  }

  std::vector<std::vector<CMat>> vxc1_skel_kq;
  CMat phi_xc_skel_q;
  if (!detail::evaluate_periodic_becke_xc_qpoint_skeleton_cpu(cell, orbital_system, grid, kpoints,
                                                              q_frac, d0_k, rks_options,
                                                              vxc1_skel_kq, phi_xc_skel_q, error)) {
    result.failure_status = classify_response_error_status(error);
    return false;
  }

  // Assemble total skeleton first-order Fock perturbations F_skel^(1)(k_m + q, k_m; mode).
  std::vector<std::vector<CMat>> f1_skel_kq(nmodes, std::vector<CMat>(nk, CMat(nbf2, {0.0, 0.0})));
  for (std::size_t mode = 0; mode < nmodes; ++mode) {
    for (std::size_t m = 0; m < nk; ++m) {
      for (std::size_t i = 0; i < nbf2; ++i) {
        f1_skel_kq[mode][m][i] = dfpt_ints.h1_kq[mode][m][i] + dfpt_ints.j1_skel_kq[mode][m][i] +
                                 vxc1_skel_kq[mode][m][i];
      }
    }
  }

  // Linearized q-kernel K^q[dD^q] = dJ^q[dD^q] + dV_xc^q[dD^q].
#if GENERATIVEQC_HAS_CUDA
  PeriodicResponseCudaEngine cuda_engine_q;
  bool use_cuda_kernel_q = false;
  if (response_options.use_cuda) {
    const bool both_cached = ao_kpq.cached && ao_k.cached;
    const std::size_t cuda_tile =
        both_cached
            ? xc_cache.npts
            : std::max<std::size_t>(1u, std::min(ao_kpq.max_tile_points, ao_k.max_tile_points));
    if (!cuda_engine_q.init(response_options.device_id, error) ||
        !cuda_engine_q.upload_q_gdf(nbf, dfpt_ints.q_gdf.rank, kpoints, dfpt_ints.q_gdf.l_kq,
                                    error) ||
        !cuda_engine_q.init_xc_kernel(nk, nbf, xc_cache.npts, cuda_tile, xc_cache.needs_tau,
                                      kpoints, xc_cache.hess_w, error)) {
      result.failure_status = classify_response_error_status(error);
      return false;
    }
    if (both_cached) {
      const bool same_ao = (&ao_kpq == &ao_k) || q_is_zero;
      if (!cuda_engine_q.upload_xc_ao_cached(same_ao, ao_kpq.val_k, ao_kpq.gx_k, ao_kpq.gy_k,
                                             ao_kpq.gz_k, ao_k.val_k, ao_k.gx_k, ao_k.gy_k,
                                             ao_k.gz_k, error)) {
        result.failure_status = classify_response_error_status(error);
        return false;
      }
    }
    use_cuda_kernel_q = true;
  }
#endif

  auto apply_kernel_q = [&](const std::vector<CMat>& dd_kq, std::vector<CMat>& df_resp_kq) -> bool {
    std::vector<CMat> dj_kq, dvxc_kq;
#if GENERATIVEQC_HAS_CUDA
    if (use_cuda_kernel_q) {
      if (!cuda_engine_q.apply_coulomb_j_q(dd_kq, dj_kq, error)) return false;
      if (!apply_periodic_xc_kernel_kq_cuda(cuda_engine_q, xc_cache, ao_kpq, ao_k, dd_kq, dvxc_kq,
                                            error)) {
        return false;
      }
    } else
#endif
    {
      if (!dfpt_ints.q_gdf.apply_coulomb_j_q(dd_kq, dj_kq, error)) return false;
      if (!apply_periodic_xc_kernel_kq(xc_cache, kpoints, ao_kpq, ao_k, dd_kq, dvxc_kq, error)) {
        return false;
      }
    }
    df_resp_kq.assign(nk, CMat(nbf2, {0.0, 0.0}));
    for (std::size_t m = 0; m < nk; ++m) {
      for (std::size_t i = 0; i < nbf2; ++i) {
        df_resp_kq[m][i] = dj_kq[m][i] + dvxc_kq[m][i];
      }
    }
    return true;
  };

  struct CoupledUV {
    std::vector<CMat> u_k;  // [nk][nvirt(k+q) x nocc(k)]
    std::vector<CMat> v_k;  // [nk][nocc(k+q) x nvirt(k)]
  };

  auto make_zero_uv = [&]() {
    CoupledUV uv;
    uv.u_k.resize(nk);
    uv.v_k.resize(nk);
    for (std::size_t m = 0; m < nk; ++m) {
      uv.u_k[m].assign(nvirt_kpq[m] * nocc, {0.0, 0.0});
      uv.v_k[m].assign(nocc * nvirt_k[m], {0.0, 0.0});
    }
    return uv;
  };

  auto build_dd_ov_q = [&](const CoupledUV& uv) {
    std::vector<CMat> dd(nk, CMat(nbf2, {0.0, 0.0}));
    for (std::size_t m = 0; m < nk; ++m) {
      if (nvirt_kpq[m] > 0u) {
        const auto cv_u = matmul_nn(c_virt_kpq[m], nbf, nvirt_kpq[m], uv.u_k[m], nocc);
        const auto t1 = matmul_nh(cv_u, nbf, nocc, c_occ_k[m], nbf);
        for (std::size_t i = 0; i < nbf2; ++i) dd[m][i] += 2.0 * t1[i];
      }
      if (nvirt_k[m] > 0u) {
        const auto co_v = matmul_nn(c_occ_kpq[m], nbf, nocc, uv.v_k[m], nvirt_k[m]);
        const auto t2 = matmul_nh(co_v, nbf, nvirt_k[m], c_virt_k[m], nbf);
        for (std::size_t i = 0; i < nbf2; ++i) dd[m][i] += 2.0 * t2[i];
      }
    }
    return dd;
  };

  auto apply_sternheimer_q = [&](const CoupledUV& uv, CoupledUV& auv) -> bool {
    const auto dd_ov = build_dd_ov_q(uv);
    std::vector<CMat> k_ov;
    if (!apply_kernel_q(dd_ov, k_ov)) return false;
    auv = make_zero_uv();
    for (std::size_t m = 0; m < nk; ++m) {
      if (nvirt_kpq[m] > 0u) {
        const auto k_co = matmul_nn(k_ov[m], nbf, nbf, c_occ_k[m], nocc);
        const auto k_vo = matmul_hn(c_virt_kpq[m], nbf, nvirt_kpq[m], k_co, nocc);
        for (std::size_t a = 0; a < nvirt_kpq[m]; ++a) {
          for (std::size_t i = 0; i < nocc; ++i) {
            const double gap = eps_virt_kpq[m][a] - eps_occ_k[m][i];
            auv.u_k[m][a * nocc + i] = gap * uv.u_k[m][a * nocc + i] + k_vo[a * nocc + i];
          }
        }
      }
      if (nvirt_k[m] > 0u) {
        const auto k_cv = matmul_nn(k_ov[m], nbf, nbf, c_virt_k[m], nvirt_k[m]);
        const auto k_ov_blk = matmul_hn(c_occ_kpq[m], nbf, nocc, k_cv, nvirt_k[m]);
        for (std::size_t j = 0; j < nocc; ++j) {
          for (std::size_t b = 0; b < nvirt_k[m]; ++b) {
            const double gap = eps_virt_k[m][b] - eps_occ_kpq[m][j];
            auv.v_k[m][j * nvirt_k[m] + b] =
                gap * uv.v_k[m][j * nvirt_k[m] + b] + k_ov_blk[j * nvirt_k[m] + b];
          }
        }
      }
    }
    return true;
  };

  auto dot_uv = [&](const CoupledUV& x, const CoupledUV& y) -> Cplx {
    Cplx acc{0.0, 0.0};
    for (std::size_t m = 0; m < nk; ++m) {
      const double wk = kpoints[m].weight;
      Cplx loc{0.0, 0.0};
      for (std::size_t i = 0; i < x.u_k[m].size(); ++i) loc += std::conj(x.u_k[m][i]) * y.u_k[m][i];
      for (std::size_t i = 0; i < x.v_k[m].size(); ++i) loc += std::conj(x.v_k[m][i]) * y.v_k[m][i];
      acc += wk * loc;
    }
    return acc;
  };

  auto precond_uv = [&](const CoupledUV& r) {
    auto z = make_zero_uv();
    for (std::size_t m = 0; m < nk; ++m) {
      for (std::size_t a = 0; a < nvirt_kpq[m]; ++a) {
        for (std::size_t i = 0; i < nocc; ++i) {
          z.u_k[m][a * nocc + i] = r.u_k[m][a * nocc + i] / (eps_virt_kpq[m][a] - eps_occ_k[m][i]);
        }
      }
      for (std::size_t j = 0; j < nocc; ++j) {
        for (std::size_t b = 0; b < nvirt_k[m]; ++b) {
          z.v_k[m][j * nvirt_k[m] + b] =
              r.v_k[m][j * nvirt_k[m] + b] / (eps_virt_k[m][b] - eps_occ_kpq[m][j]);
        }
      }
    }
    return z;
  };

  // 3. Solve coupled (U^q, V^q) Sternheimer linear response for each of the 3 * nat modes.
  std::vector<std::vector<CMat>> delta_d_modes(nmodes);
  std::vector<std::vector<CMat>> delta_w_modes(nmodes);
  unsigned total_iters = 0;
  double max_res = 0.0;

  std::size_t total_dof = 0;
  for (std::size_t m = 0; m < nk; ++m) total_dof += (nvirt_kpq[m] + nvirt_k[m]) * nocc;

  for (std::size_t mode = 0; mode < nmodes; ++mode) {
    // Orthogonalization density perturbation delta_D_oo = -2 C_o(k+q) S^(1)_oo C_o(k)^H.
    std::vector<CMat> dd_oo(nk, CMat(nbf2, {0.0, 0.0}));
    for (std::size_t m = 0; m < nk; ++m) {
      const auto s1_co = matmul_nn(dfpt_ints.s1_kq[mode][m], nbf, nbf, c_occ_k[m], nocc);
      const auto s1_oo = matmul_hn(c_occ_kpq[m], nbf, nocc, s1_co, nocc);
      const auto co_s1oo = matmul_nn(c_occ_kpq[m], nbf, nocc, s1_oo, nocc);
      dd_oo[m] = matmul_nh(co_s1oo, nbf, nocc, c_occ_k[m], nbf);
      for (auto& v : dd_oo[m]) v *= -2.0;
    }

    std::vector<CMat> k_oo;
    if (!apply_kernel_q(dd_oo, k_oo)) {
      result.failure_status = classify_response_error_status(error);
      return false;
    }

    CoupledUV rhs = make_zero_uv();
    for (std::size_t m = 0; m < nk; ++m) {
      CMat f_eff(nbf2);
      for (std::size_t i = 0; i < nbf2; ++i) f_eff[i] = f1_skel_kq[mode][m][i] + k_oo[m][i];
      if (nvirt_kpq[m] > 0u) {
        const auto f_co = matmul_nn(f_eff, nbf, nbf, c_occ_k[m], nocc);
        const auto f_vo = matmul_hn(c_virt_kpq[m], nbf, nvirt_kpq[m], f_co, nocc);
        const auto s_co = matmul_nn(dfpt_ints.s1_kq[mode][m], nbf, nbf, c_occ_k[m], nocc);
        const auto s_vo = matmul_hn(c_virt_kpq[m], nbf, nvirt_kpq[m], s_co, nocc);
        for (std::size_t a = 0; a < nvirt_kpq[m]; ++a) {
          for (std::size_t i = 0; i < nocc; ++i) {
            rhs.u_k[m][a * nocc + i] = -(f_vo[a * nocc + i] - s_vo[a * nocc + i] * eps_occ_k[m][i]);
          }
        }
      }
      if (nvirt_k[m] > 0u) {
        const auto f_cv = matmul_nn(f_eff, nbf, nbf, c_virt_k[m], nvirt_k[m]);
        const auto f_ov = matmul_hn(c_occ_kpq[m], nbf, nocc, f_cv, nvirt_k[m]);
        const auto s_cv = matmul_nn(dfpt_ints.s1_kq[mode][m], nbf, nbf, c_virt_k[m], nvirt_k[m]);
        const auto s_ov = matmul_hn(c_occ_kpq[m], nbf, nocc, s_cv, nvirt_k[m]);
        for (std::size_t j = 0; j < nocc; ++j) {
          for (std::size_t b = 0; b < nvirt_k[m]; ++b) {
            rhs.v_k[m][j * nvirt_k[m] + b] =
                -(f_ov[j * nvirt_k[m] + b] - eps_occ_kpq[m][j] * s_ov[j * nvirt_k[m] + b]);
          }
        }
      }
    }

    CoupledUV sol = make_zero_uv();
    double res_norm = std::sqrt(std::max(0.0, dot_uv(rhs, rhs).real()));
    const double target = response_options.tolerance * std::max(1.0, res_norm);
    bool mode_conv = (total_dof == 0u || res_norm <= target);
    unsigned mode_iters = 0;

    if (!mode_conv) {
      CoupledUV r = rhs;
      CoupledUV z = precond_uv(r);
      CoupledUV p = z;
      double rz = dot_uv(r, z).real();
      CoupledUV ap;
      for (unsigned it = 1u; it <= response_options.max_iterations; ++it) {
        mode_iters = it;
        if (!apply_sternheimer_q(p, ap)) {
          result.failure_status = classify_response_error_status(error);
          return false;
        }
        const double pap = dot_uv(p, ap).real();
        if (!(pap > 1.0e-30) || !std::isfinite(pap)) {
          result.failure_status = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
          error = "periodic q-point DFPT Sternheimer PCG encountered non-positive curvature";
          return false;
        }
        const double alpha = rz / pap;
        for (std::size_t m = 0; m < nk; ++m) {
          for (std::size_t i = 0; i < sol.u_k[m].size(); ++i) {
            sol.u_k[m][i] += alpha * p.u_k[m][i];
            r.u_k[m][i] -= alpha * ap.u_k[m][i];
          }
          for (std::size_t i = 0; i < sol.v_k[m].size(); ++i) {
            sol.v_k[m][i] += alpha * p.v_k[m][i];
            r.v_k[m][i] -= alpha * ap.v_k[m][i];
          }
        }
        res_norm = std::sqrt(std::max(0.0, dot_uv(r, r).real()));
        if (res_norm <= target) {
          mode_conv = true;
          break;
        }
        z = precond_uv(r);
        const double rz_new = dot_uv(r, z).real();
        const double beta = rz_new / std::max(rz, 1.0e-300);
        for (std::size_t m = 0; m < nk; ++m) {
          for (std::size_t i = 0; i < p.u_k[m].size(); ++i) {
            p.u_k[m][i] = z.u_k[m][i] + beta * p.u_k[m][i];
          }
          for (std::size_t i = 0; i < p.v_k[m].size(); ++i) {
            p.v_k[m][i] = z.v_k[m][i] + beta * p.v_k[m][i];
          }
        }
        rz = rz_new;
      }
    }
    if (!mode_conv) {
      result.failure_status = GENERATIVEQC_STATUS_NOT_CONVERGED;
      error = "periodic q-point DFPT Sternheimer solver did not converge within max_iterations";
      return false;
    }
    total_iters += mode_iters;
    max_res = std::max(max_res, res_norm);

    const auto dd_ov = build_dd_ov_q(sol);
    delta_d_modes[mode].assign(nk, CMat(nbf2, {0.0, 0.0}));
    for (std::size_t m = 0; m < nk; ++m) {
      for (std::size_t i = 0; i < nbf2; ++i) {
        delta_d_modes[mode][m][i] = dd_oo[m][i] + dd_ov[m][i];
      }
    }
    std::vector<CMat> k_tot;
    if (!apply_kernel_q(delta_d_modes[mode], k_tot)) {
      result.failure_status = classify_response_error_status(error);
      return false;
    }

    // Exact gauge-invariant energy-weighted density response delta_W^q(k_m + q, k_m).
    delta_w_modes[mode].assign(nk, CMat(nbf2, {0.0, 0.0}));
    for (std::size_t m = 0; m < nk; ++m) {
      CMat df_tot(nbf2);
      for (std::size_t i = 0; i < nbf2; ++i) {
        df_tot[i] = f1_skel_kq[mode][m][i] + k_tot[m][i];
      }
      const auto f0_d0 = matmul_nn(f0_k[m], nbf, nbf, d0_k[m], nbf);
      const auto d0_f0_p = matmul_nn(d0_kpq[m], nbf, nbf, f0_kpq[m], nbf);
      const auto t1 = matmul_nn(delta_d_modes[mode][m], nbf, nbf, f0_d0, nbf);
      const auto t2 = matmul_nn(d0_f0_p, nbf, nbf, delta_d_modes[mode][m], nbf);
      const auto d0p_df = matmul_nn(d0_kpq[m], nbf, nbf, df_tot, nbf);
      const auto t3 = matmul_nn(d0p_df, nbf, nbf, d0_k[m], nbf);
      for (std::size_t i = 0; i < nbf2; ++i) {
        delta_w_modes[mode][m][i] = 0.5 * (t1[i] + t2[i] + t3[i]);
      }
    }
  }

  // 4. Assemble complete Hermitian force-constant matrix Phi(q):
  //    Phi_{a,b}(q) = Phi^ion + Phi^1e + Phi^(DF,skel) + Phi^(xc,skel)
  //                 + sum_k w_k ( Tr[dD_a^H F_skel,b^(1)] - Tr[dW_a^H S_b^(1)] ).
  for (std::size_t a = 0; a < nmodes; ++a) {
    for (std::size_t b = 0; b < nmodes; ++b) {
      Cplx resp{0.0, 0.0};
      for (std::size_t m = 0; m < nk; ++m) {
        const double wk = kpoints[m].weight;
        Cplx loc{0.0, 0.0};
        const auto* dda = delta_d_modes[a][m].data();
        const auto* dwa = delta_w_modes[a][m].data();
        const auto* fb = f1_skel_kq[b][m].data();
        const auto* sb = dfpt_ints.s1_kq[b][m].data();
        for (std::size_t idx = 0; idx < nbf2; ++idx) {
          loc += std::conj(dda[idx]) * fb[idx] - std::conj(dwa[idx]) * sb[idx];
        }
        resp += wk * loc;
      }
      const std::size_t ab = a * nmodes + b;
      result.force_constants_q[ab] = phi_ion_q[ab] + dfpt_ints.phi_1e_q[ab] +
                                     dfpt_ints.phi_df_skel_q[ab] + phi_xc_skel_q[ab] + resp;
    }
  }

  // Record pre-symmetrization Hermiticity residual max |Phi_raw - Phi_raw^H|
  // (and imaginary part at q = 0) before enforcing exact symmetry.
  double raw_sym_err = 0.0;
  for (std::size_t a = 0; a < nmodes; ++a) {
    (void)core::update_finite_max_abs(raw_sym_err,
                                      2.0 * result.force_constants_q[a * nmodes + a].imag());
    result.force_constants_q[a * nmodes + a] = {result.force_constants_q[a * nmodes + a].real(),
                                                0.0};
    for (std::size_t b = 0; b < a; ++b) {
      const auto fab = result.force_constants_q[a * nmodes + b];
      const auto fba = result.force_constants_q[b * nmodes + a];
      if (q_is_zero) {
        (void)core::update_finite_max_abs(raw_sym_err, fab.real() - fba.real());
        (void)core::update_finite_max_abs(raw_sym_err, fab.imag());
        (void)core::update_finite_max_abs(raw_sym_err, fba.imag());
        const double sym = 0.5 * (fab.real() + fba.real());
        result.force_constants_q[a * nmodes + b] = {sym, 0.0};
        result.force_constants_q[b * nmodes + a] = {sym, 0.0};
      } else {
        const double diff = std::abs(fab - std::conj(fba));
        (void)core::update_finite_max_abs(raw_sym_err, diff);
        const auto sym = 0.5 * (fab + std::conj(fba));
        result.force_constants_q[a * nmodes + b] = sym;
        result.force_constants_q[b * nmodes + a] = std::conj(sym);
      }
    }
  }

  result.converged = true;
  result.total_iterations = total_iters;
  result.max_residual = max_res;
  result.raw_symmetry_error = raw_sym_err;
  return true;
}

}  // namespace generativeqc::dft
