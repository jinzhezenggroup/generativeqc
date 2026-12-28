#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "posthf/f12_cabs_projector.hpp"

namespace generativeqc::f12::detail {

// Host counterpart to the split GEMM. In particular, round only *after* adding beta*C:
// in a Schur complement each summand can exceed the residual by eight orders of magnitude.
inline void cabs_gemm_hilo_cpu(bool ta, bool tb, std::size_t m, std::size_t n, std::size_t k,
                               double alpha, const double* a, const double* al, std::size_t lda,
                               const double* b, const double* bl, std::size_t ldb, double beta,
                               double* c, double* cl, std::size_t ldc) {
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      double hi = 0, lo = 0;
      for (std::size_t p = 0; p < k; ++p) {
        const auto x = ta ? p * lda + i : i * lda + p;
        const auto y = tb ? j * ldb + p : p * ldb + j;
        const double prod = a[x] * b[y];
        const double sum = hi + prod, v = sum - hi;
        double t = lo + std::fma(a[x], b[y], -prod) + ((hi - (sum - v)) + (prod - v));
        if (al) t = std::fma(al[x], b[y], t);
        if (bl) t = std::fma(a[x], bl[y], t);
        hi = sum + t;
        lo = (sum - hi) + t;
      }
      const auto z = i * ldc + j;
      const double ph = alpha * hi;
      const double pl = std::fma(alpha, lo, std::fma(alpha, hi, -ph));
      const double ch = beta == 0 ? 0 : beta * c[z];
      const double low = beta == 0 ? 0 : std::fma(beta, cl ? cl[z] : 0, std::fma(beta, c[z], -ch));
      const double s = ph + ch, v = s - ph;
      const double t = (pl + low) + ((ph - (s - v)) + (ch - v));
      c[z] = s + t;
      if (cl) cl[z] = (s - c[z]) + t;
    }
  }
}

enum class CabsObjective { individual_vectors, invariant_subspace };

// Only a resolved vector objective has a physical retained rotation. The
// subspace check must also apply to well-conditioned and reduced OBS paths.
inline bool needs_cabs_vector_rotation(CabsObjective objective, double lp, double lq, double mpq,
                                       double mqp, double skew,
                                       bool check_degenerate_vector_seed = false) {
  if (!std::isfinite(mpq) || !std::isfinite(mqp) || !std::isfinite(skew)) {
    throw std::runtime_error("nonfinite CABS frame adjoint");
  }
  const bool vectors = objective == CabsObjective::individual_vectors;
  if (vectors) {
    if (std::abs(lq - lp) > 1.e-12 * std::max(1., lp + lq)) return true;
    // Legacy MO vector pullbacks freeze unresolved rotations. The refined
    // projector has always rejected a non-invariant seed in this case.
    if (!check_degenerate_vector_seed) return false;
  }
  if (std::abs(skew) > 1.e-9 * std::max({1., std::abs(mpq), std::abs(mqp)})) {
    throw std::runtime_error(vectors ? "non-invariant CABS gradient at a degenerate eigenvalue"
                                     : "CABS gradient violates retained subspace invariance");
  }
  return false;
}

// Optional diagnostic for separating the derivative of the retained frame
// from the response to mixing with discarded eigenvectors.
struct CabsFrameTrace {
  double max_skew{};
  std::vector<double> rotation, coupling;
};

// For complete OBS, A=[-P;I], P=Soo^{-1}Sox. C=A U_keep lambda_keep^{-1/2}.
// dE/dS = sym(( -[Soo^{-1} G_top;0] + C B + D H ) C^T), G=dE/dC.
// D=A U_drop is NOT normalised. The moving retained subspace contributes
// H(d,k)=(D^T G)(d,k)/(lambda_k-lambda_d). Dropping this term differentiates a
// *fixed* subspace. No discarded eigenvalue is inverted, including exact zeroes.
template <class Gemm>
void accumulate_cabs_frame_gradient(const AccurateCabsProjector& frame,
                                    std::span<const double> overlap, std::span<const double> ds,
                                    std::size_t no, std::size_t nx, std::span<const double> top,
                                    std::span<const double> top_lo, std::span<const double> bottom,
                                    std::span<const double> bottom_lo, std::span<double> grad,
                                    const tensor::CpuLinalgPlan& plan, Gemm gemm,
                                    CabsFrameTrace* trace = nullptr,
                                    CabsObjective objective = CabsObjective::individual_vectors) {
  const std::size_t nr = no + nx, nk = frame.kept_cabs.size();
  if (nk == 0) return;
  if (nk > nx || top.size() != no * nk || bottom.size() != nx * nk || top_lo.size() != top.size() ||
      bottom_lo.size() != bottom.size() || ds.size() != grad.size() * nr * nr ||
      overlap.size() != nr * nr) {
    throw std::invalid_argument("inconsistent CABS projector pullback dimensions");
  }
  const auto& lambda = frame.cabs_eig.values;
  auto stack = [](const auto& a, const auto& b) {
    std::vector<double> out;
    out.reserve(a.size() + b.size());
    out.insert(out.end(), a.begin(), a.end());
    out.insert(out.end(), b.begin(), b.end());
    return out;
  };
  const auto c = stack(frame.c_cabs_top, frame.v_cabs);
  const auto cl = stack(frame.c_cabs_top_lo, frame.v_cabs_lo);
  const auto g = stack(top, bottom);
  const auto gl = stack(top_lo, bottom_lo);
  auto x = solve_cabs_obs_overlap(overlap, no, nr, top, top_lo, nk, plan, gemm);
  x.hi.resize(nr * nk, 0.0);
  x.lo.resize(nr * nk, 0.0);
  std::vector<double> m(nk * nk), ml(nk * nk), b(nk * nk), bl(nk * nk);
  const bool vectors = objective == CabsObjective::individual_vectors;
  std::vector<double> rotation(trace && vectors ? nk * nk : 0);
  gemm(true, false, nk, nk, nr, 1., c.data(), cl.data(), nk, g.data(), gl.data(), nk, 0., m.data(),
       ml.data(), nk);
  for (std::size_t i = 0; i < nk; ++i) {
    for (std::size_t j = i; j < nk; ++j) {
      const std::size_t ij = i * nk + j, ji = j * nk + i;
      const double li = lambda[frame.kept_cabs[i]], lj = lambda[frame.kept_cabs[j]];
      // Symmetric (gauge-invariant) part has a finite limit even at degeneracy.
      double bij = -0.25 * m[ij], blo = -0.25 * (ml[ij] + ml[ji]);
      cabs_projector::add(bij, blo, -0.25 * m[ji]);
      const double skew = (m[ij] - m[ji]) + (ml[ij] - ml[ji]);
      if (!std::isfinite(bij) || !std::isfinite(blo)) {
        throw std::runtime_error("nonfinite CABS frame adjoint");
      }
      if (trace) trace->max_skew = std::max(trace->max_skew, std::abs(skew));
      // In a scalar CABS contraction C and C*U represent the same subspace.
      // Its cotangent has no rotational part. Check that identity before
      // projecting, without ever dividing its roundoff by a retained gap.
      // For vector objectives use the spectrum alone to preserve additivity.
      if (needs_cabs_vector_rotation(objective, li, lj, m[ij], m[ji], skew,
                                     /*check_degenerate_vector_seed=*/true)) {
        const double change = 0.25 * skew * (li + lj) / (lj - li);
        if (trace) rotation[ij] = rotation[ji] = change;
        cabs_projector::add(bij, blo, change);
      }
      b[ij] = b[ji] = bij;
      bl[ij] = bl[ji] = blo;
    }
  }
  auto trace_block = [&](const double* left, const double* left_lo, std::size_t width,
                         const double* block, const double* block_lo, std::vector<double>& out) {
    CabsProjectorMatrix u{std::vector<double>(nr * nk), std::vector<double>(nr * nk)};
    CabsProjectorMatrix a{std::vector<double>(nr * nr), std::vector<double>(nr * nr)};
    gemm(false, false, nr, nk, width, 1., left, left_lo, width, block, block_lo, nk, 0.,
         u.hi.data(), u.lo.data(), nk);
    gemm(false, true, nr, nr, nk, 1., u.hi.data(), u.lo.data(), nk, c.data(), cl.data(), nk, 0.,
         a.hi.data(), a.lo.data(), nr);
    cabs_projector::symmetrize(a, nr);
    out.resize(grad.size());
    for (std::size_t k = 0; k < grad.size(); ++k) {
      long double sum = 0;
      for (std::size_t i = 0; i < a.hi.size(); ++i) {
        sum += (static_cast<long double>(a.hi[i]) + a.lo[i]) * ds[k * a.hi.size() + i];
      }
      out[k] = static_cast<double>(sum);
    }
  };
  if (trace) {
    trace->rotation.assign(grad.size(), 0.);
    if (vectors) trace_block(c.data(), cl.data(), nk, rotation.data(), nullptr, trace->rotation);
  }
  gemm(false, false, nr, nk, nk, 1., c.data(), cl.data(), nk, b.data(), bl.data(), nk, -1.,
       x.hi.data(), x.lo.data(), nk);
  if (const std::size_t nd = nx - nk; nd != 0) {
    std::vector<std::size_t> dropped;
    for (std::size_t i = 0; i < nx; ++i) {
      if (!std::binary_search(frame.kept_cabs.begin(), frame.kept_cabs.end(), i))
        dropped.push_back(i);
    }
    if (dropped.size() != nd) throw std::logic_error("invalid CABS rank selection");
    std::vector<double> d(nr * nd), dl(nr * nd), h(nd * nk), hl(nd * nk);
    for (std::size_t i = 0; i < nx; ++i) {
      for (std::size_t j = 0; j < nd; ++j) {
        d[(no + i) * nd + j] = frame.cabs_eig.vectors[i * nx + dropped[j]];
      }
    }
    gemm(false, false, no, nd, nx, -1., frame.projector_hi.data(), frame.projector_lo.data(), nx,
         d.data() + no * nd, nullptr, nd, 0., d.data(), dl.data(), nd);
    gemm(true, false, nd, nk, nr, 1., d.data(), dl.data(), nd, g.data(), gl.data(), nk, 0.,
         h.data(), hl.data(), nk);
    for (std::size_t i = 0; i < nd; ++i) {
      for (std::size_t k = 0; k < nk; ++k) {
        const double gap = lambda[frame.kept_cabs[k]] - lambda[dropped[i]];
        if (!std::isfinite(gap) || gap <= 0.) throw std::runtime_error("invalid CABS rank gap");
        const auto j = i * nk + k;
        const double q = h[j] / gap;
        hl[j] = (std::fma(-q, gap, h[j]) + hl[j]) / gap;
        h[j] = q;
      }
    }
    if (trace) trace_block(d.data(), dl.data(), nd, h.data(), hl.data(), trace->coupling);
    gemm(false, false, nr, nk, nd, 1., d.data(), dl.data(), nd, h.data(), hl.data(), nk, 1.,
         x.hi.data(), x.lo.data(), nk);
  }
  std::vector<double> bar(nr * nr), bar_lo(nr * nr);
  gemm(false, true, nr, nr, nk, 1., x.hi.data(), x.lo.data(), nk, c.data(), cl.data(), nk, 0.,
       bar.data(), bar_lo.data(), nr);
  CabsProjectorMatrix symmetric_bar{std::move(bar), std::move(bar_lo)};
  cabs_projector::symmetrize(symmetric_bar, nr);
  for (std::size_t a = 0; a < grad.size(); ++a) {
    double hi = 0., lo = 0.;
    // Apply the adjoint of the symmetry projection before contracting each derivative.
    for (std::size_t i = 0; i < symmetric_bar.hi.size(); ++i) {
      const double v = ds[a * symmetric_bar.hi.size() + i];
      if (v == 0.) continue;
      const double p = symmetric_bar.hi[i] * v, s = hi + p, z = s - hi;
      const double t = lo + ((hi - (s - z)) + (p - z)) +
                       std::fma(symmetric_bar.lo[i], v, std::fma(symmetric_bar.hi[i], v, -p));
      hi = s + t;
      lo = (s - hi) + t;
    }
    grad[a] += hi + lo;
  }
}

}  // namespace generativeqc::f12::detail
