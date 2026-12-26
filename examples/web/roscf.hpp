#pragma once

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "dft/ao_grid.hpp"
#include "dft/grid.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "runtime/web_job_progress.hpp"
#include "runtime/web_threads.hpp"
#include "scf/density_fitting.hpp"
#include "scf/fock_build.hpp"
#include "scf/reference/linalg.hpp"
#include "tddft.hpp"

namespace web_roscf {

struct RoscfResult {
  double energy{0.0};
  std::size_t iterations{0};
  double orbital_gradient_rms{0.0};
  bool converged{false};
  std::size_t n_alpha{0};
  std::size_t n_beta{0};
  // Shared canonical ROHF/ROKS orbitals (row-major nao x nao: vectors[ao * nao + mo]).
  generativeqc::scf::reference::EigenResult orbitals;
  // Spin-resolved Fock eigenvalues projected on shared orbitals (for diagnostics).
  std::vector<double> forces;  // length 3 * natom in Eh/Bohr when requested.
};

namespace detail {

inline Eigen::MatrixXd to_eigen_rm(std::span<const double> buf, Eigen::Index n) {
  Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> m(
      buf.data(), n, n);
  return m;
}

inline std::vector<double> to_std_rm(const Eigen::MatrixXd& m) {
  const auto n = m.rows();
  std::vector<double> out(static_cast<std::size_t>(n * n));
  Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(out.data(), n,
                                                                                     n) = m;
  return out;
}

/** Build symmetric orthogonalizer X = S^(-1/2) in FP64, rejecting near-singular overlap. */
inline Eigen::MatrixXd symmetric_orthogonalizer(const Eigen::MatrixXd& s_mat) {
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(s_mat);
  if (eig.info() != Eigen::Success) {
    throw std::runtime_error("ROHF/ROKS overlap diagonalization failed.");
  }
  const Eigen::VectorXd evals = eig.eigenvalues();
  const Eigen::MatrixXd& evecs = eig.eigenvectors();
  Eigen::VectorXd inv_sqrt(evals.size());
  for (Eigen::Index i = 0; i < evals.size(); ++i) {
    if (evals[i] <= 1e-10) {
      throw std::invalid_argument(
          "ROHF/ROKS overlap matrix is rank-deficient or linearly dependent.");
    }
    inv_sqrt[i] = 1.0 / std::sqrt(evals[i]);
  }
  return evecs * inv_sqrt.asDiagonal() * evecs.transpose();
}

/** Overflow-safe check that a dense Cartesian ERI tensor (plus spherical output
 * when basis_representation is spherical) fits within `budget_bytes`. */
inline bool dense_eri_fits_budget(const generativeqc::core::System& system, std::size_t nao,
                                  std::uint64_t budget_bytes) {
  const std::uint64_t cart =
      static_cast<std::uint64_t>(generativeqc::molecule::cartesian_ao_count(system));
  if (cart == 0) return false;
  constexpr std::uint64_t kMaxU64 = std::numeric_limits<std::uint64_t>::max();
  if (cart > kMaxU64 / cart) return false;
  const std::uint64_t cart2 = cart * cart;
  if (cart2 > kMaxU64 / cart2) return false;
  const std::uint64_t cart4 = cart2 * cart2;
  if (cart4 > kMaxU64 / sizeof(double)) return false;
  std::uint64_t total = cart4 * sizeof(double);
  if (system.basis_representation == generativeqc::core::kSphericalBasis) {
    const std::uint64_t n = static_cast<std::uint64_t>(nao);
    if (n > kMaxU64 / n) return false;
    const std::uint64_t n2 = n * n;
    if (n2 > kMaxU64 / n2) return false;
    const std::uint64_t n4 = n2 * n2;
    if (n4 > kMaxU64 / sizeof(double)) return false;
    const std::uint64_t sph_bytes = n4 * sizeof(double);
    if (total > kMaxU64 - sph_bytes) return false;
    total += sph_bytes;
  }
  return total <= budget_bytes;
}

/** Re-orthonormalize a warm-start MO matrix C in metric S via Lowdin S_mo^(-1/2). */
inline Eigen::MatrixXd orthonormalize_mo(const Eigen::MatrixXd& c_in,
                                         const Eigen::MatrixXd& s_mat) {
  const Eigen::MatrixXd sm = c_in.transpose() * s_mat * c_in;
  const Eigen::MatrixXd sm_sym = 0.5 * (sm + sm.transpose());
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(sm_sym);
  if (eig.info() != Eigen::Success) return c_in;
  Eigen::VectorXd inv_sqrt(sm.rows());
  for (Eigen::Index i = 0; i < sm.rows(); ++i) {
    if (eig.eigenvalues()[i] <= 1e-10) return Eigen::MatrixXd();
    inv_sqrt[i] = 1.0 / std::sqrt(eig.eigenvalues()[i]);
  }
  return c_in * eig.eigenvectors() * inv_sqrt.asDiagonal() * eig.eigenvectors().transpose();
}

/** Standard Pulay DIIS extrapolation for a symmetric effective Fock matrix. */
class RoscfDiis {
 public:
  explicit RoscfDiis(std::size_t max_size = 8) : max_size_(max_size) {}

  void clear() {
    focks_.clear();
    errors_.clear();
  }

  Eigen::MatrixXd update(const Eigen::MatrixXd& fock, const Eigen::MatrixXd& err) {
    focks_.push_back(fock);
    errors_.push_back(err);
    if (focks_.size() > max_size_) {
      focks_.erase(focks_.begin());
      errors_.erase(errors_.begin());
    }
    const auto m = static_cast<Eigen::Index>(focks_.size());
    if (m < 2) return fock;

    Eigen::MatrixXd b = Eigen::MatrixXd::Zero(m + 1, m + 1);
    for (Eigen::Index i = 0; i < m; ++i) {
      for (Eigen::Index j = i; j < m; ++j) {
        const double val = errors_[static_cast<std::size_t>(i)]
                               .cwiseProduct(errors_[static_cast<std::size_t>(j)])
                               .sum();
        b(i, j) = val;
        b(j, i) = val;
      }
      b(i, m) = -1.0;
      b(m, i) = -1.0;
    }
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(m + 1);
    rhs[m] = -1.0;

    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(b);
    if (!qr.isInvertible()) return fock;
    const Eigen::VectorXd coeff = qr.solve(rhs);
    if (!coeff.allFinite()) return fock;

    Eigen::MatrixXd out = Eigen::MatrixXd::Zero(fock.rows(), fock.cols());
    for (Eigen::Index i = 0; i < m; ++i) {
      out.noalias() += coeff[i] * focks_[static_cast<std::size_t>(i)];
    }
    return out;
  }

 private:
  std::size_t max_size_;
  std::vector<Eigen::MatrixXd> focks_;
  std::vector<Eigen::MatrixXd> errors_;
};

/** Spin-polarized DFT XC evaluator for ROKS (reuses ResponseMethodSpec::eval_point on
 * Treutler/Lebedev grid with optional AO cache). Supports LDA, GGA, and meta-GGA functionals. */
class RoksXcEvaluator {
 public:
  RoksXcEvaluator(const generativeqc::core::System& system,
                  const web_spectra::ResponseMethodSpec& spec)
      : basis_(system), grid_(system, spec.grid_spec), spec_(spec), nao_(basis_.nao) {
    order_ = (spec_.ingredient_mask & 14U) ? 1U : 0U;
    need_tau_ = (spec_.ingredient_mask & 8U) != 0U;
    const std::size_t jets = (order_ == 0U) ? 1U : 4U;
    const std::size_t npts = grid_.point_count();
    const std::size_t cache_bytes = jets * npts * nao_ * sizeof(double);
    if (cache_bytes <= (32ULL << 20)) {
      ao_cache_.resize(jets * npts * nao_);
      constexpr std::size_t tile = 256;
      const std::size_t ntiles = (npts + tile - 1) / tile;
      const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(ntiles);
      generativeqc::runtime::web_threads::run_parallel(
          nthreads, [&](unsigned tid, unsigned workers) {
            std::vector<double> local(jets * tile * nao_);
            for (std::size_t t = tid; t < ntiles; t += workers) {
              const std::size_t begin = t * tile;
              const std::size_t count = std::min(tile, npts - begin);
              basis_.evaluate(grid_.points().data() + 3 * begin, count, order_, 0, nao_,
                              local.data(), jets * count * nao_);
              for (std::size_t j = 0; j < jets; ++j) {
                std::memcpy(ao_cache_.data() + (j * npts + begin) * nao_,
                            local.data() + j * count * nao_, count * nao_ * sizeof(double));
              }
            }
          });
      has_cache_ = true;
    }
  }

  struct XcOutput {
    double energy{0.0};
    Eigen::MatrixXd v_alpha;
    Eigen::MatrixXd v_beta;
  };

  XcOutput evaluate(const Eigen::MatrixXd& pa, const Eigen::MatrixXd& pb) const {
    const auto n = static_cast<Eigen::Index>(nao_);
    const std::size_t npts = grid_.point_count();
    const std::size_t jets = (order_ == 0U) ? 1U : 4U;
    const double* weights = grid_.weights().data();

    constexpr std::size_t tile = 256;
    const std::size_t ntiles = (npts + tile - 1) / tile;
    const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(ntiles);
    std::vector<double> t_energy(nthreads, 0.0);
    std::vector<Eigen::MatrixXd> t_va(nthreads, Eigen::MatrixXd::Zero(n, n));
    std::vector<Eigen::MatrixXd> t_vb(nthreads, Eigen::MatrixXd::Zero(n, n));

    generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned workers) {
      std::vector<double> ao_buf;
      if (!has_cache_) ao_buf.resize(jets * tile * nao_);
      Eigen::MatrixXd ppa(tile, n), ppb(tile, n);
      Eigen::MatrixXd dpa[3], dpb[3];
      if (need_tau_) {
        for (int k = 0; k < 3; ++k) {
          dpa[k].resize(tile, n);
          dpb[k].resize(tile, n);
        }
      }
      Eigen::MatrixXd w0a(tile, n), w0b(tile, n);
      Eigen::MatrixXd wka[3], wkb[3];
      if (need_tau_) {
        for (int k = 0; k < 3; ++k) {
          wka[k].resize(tile, n);
          wkb[k].resize(tile, n);
        }
      }
      double e_loc = 0.0;
      Eigen::MatrixXd va_loc = Eigen::MatrixXd::Zero(n, n);
      Eigen::MatrixXd vb_loc = Eigen::MatrixXd::Zero(n, n);
      Eigen::MatrixXd vta_loc, vtb_loc;
      if (need_tau_) {
        vta_loc = Eigen::MatrixXd::Zero(n, n);
        vtb_loc = Eigen::MatrixXd::Zero(n, n);
      }

      for (std::size_t t = tid; t < ntiles; t += workers) {
        const std::size_t begin = t * tile;
        const std::size_t count = std::min(tile, npts - begin);
        const auto c_idx = static_cast<Eigen::Index>(count);
        const double* phi_ptr = nullptr;
        const double* dphi_ptr[3]{nullptr, nullptr, nullptr};
        if (has_cache_) {
          phi_ptr = ao_cache_.data() + begin * nao_;
          if (order_ >= 1U) {
            for (int k = 0; k < 3; ++k)
              dphi_ptr[k] =
                  ao_cache_.data() + ((static_cast<std::size_t>(k) + 1) * npts + begin) * nao_;
          }
        } else {
          basis_.evaluate(grid_.points().data() + 3 * begin, count, order_, 0, nao_, ao_buf.data(),
                          jets * count * nao_);
          phi_ptr = ao_buf.data();
          if (order_ >= 1U) {
            for (int k = 0; k < 3; ++k)
              dphi_ptr[k] = ao_buf.data() + (static_cast<std::size_t>(k) + 1) * count * nao_;
          }
        }

        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
            phi(phi_ptr, c_idx, n);
        ppa.topRows(c_idx).noalias() = phi * pa;
        ppb.topRows(c_idx).noalias() = phi * pb;
        if (need_tau_) {
          for (int k = 0; k < 3; ++k) {
            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                dk(dphi_ptr[k], c_idx, n);
            dpa[k].topRows(c_idx).noalias() = dk * pa;
            dpb[k].topRows(c_idx).noalias() = dk * pb;
          }
        }

        bool tile_nonzero = false;
        for (Eigen::Index p = 0; p < c_idx; ++p) {
          const std::size_t g = begin + static_cast<std::size_t>(p);
          const double wt = weights[g];
          const double ra = std::max(0.0, phi.row(p).dot(ppa.row(p)));
          const double rb = std::max(0.0, phi.row(p).dot(ppb.row(p)));
          if (ra + rb <= 1e-18 || wt == 0.0) {
            w0a.row(p).setZero();
            w0b.row(p).setZero();
            if (need_tau_) {
              for (int k = 0; k < 3; ++k) {
                wka[k].row(p).setZero();
                wkb[k].row(p).setZero();
              }
            }
            continue;
          }
          const double rho[2] = {ra, rb};
          double grad[2][3]{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
          if (order_ >= 1U) {
            for (int k = 0; k < 3; ++k) {
              Eigen::Map<const Eigen::RowVectorXd> dkp(
                  dphi_ptr[k] + static_cast<std::size_t>(p) * nao_, n);
              grad[0][k] = 2.0 * dkp.dot(ppa.row(p));
              grad[1][k] = 2.0 * dkp.dot(ppb.row(p));
            }
          }
          double tau[2]{0.0, 0.0};
          if (need_tau_) {
            for (int k = 0; k < 3; ++k) {
              Eigen::Map<const Eigen::RowVectorXd> dkp(
                  dphi_ptr[k] + static_cast<std::size_t>(p) * nao_, n);
              tau[0] += 0.5 * dkp.dot(dpa[k].row(p));
              tau[1] += 0.5 * dkp.dot(dpb[k].row(p));
            }
            tau[0] = std::max(0.0, tau[0]);
            tau[1] = std::max(0.0, tau[1]);
          }
          const auto v = spec_.eval_point(rho, grad, tau);
          if (!std::isfinite(v.energy) || !std::isfinite(v.rho[0]) || !std::isfinite(v.rho[1])) {
            w0a.row(p).setZero();
            w0b.row(p).setZero();
            if (need_tau_) {
              for (int k = 0; k < 3; ++k) {
                wka[k].row(p).setZero();
                wkb[k].row(p).setZero();
              }
            }
            continue;
          }
          tile_nonzero = true;
          e_loc += wt * v.energy;
          w0a.row(p) = (0.5 * wt * v.rho[0]) * phi.row(p);
          w0b.row(p) = (0.5 * wt * v.rho[1]) * phi.row(p);
          if (order_ >= 1U) {
            for (int k = 0; k < 3; ++k) {
              Eigen::Map<const Eigen::RowVectorXd> dkp(
                  dphi_ptr[k] + static_cast<std::size_t>(p) * nao_, n);
              w0a.row(p).noalias() += (wt * v.gradient[0][k]) * dkp;
              w0b.row(p).noalias() += (wt * v.gradient[1][k]) * dkp;
            }
          }
          if (need_tau_) {
            for (int k = 0; k < 3; ++k) {
              Eigen::Map<const Eigen::RowVectorXd> dkp(
                  dphi_ptr[k] + static_cast<std::size_t>(p) * nao_, n);
              // SemilocalPointValue::kinetic[s] already carries the 1/2 factor (0.5 * dE_xc/dtau_s)
              // for weak-form AO assembly, and vta_loc/vtb_loc are added directly without
              // transpose-doubling (unlike w0a/w0b).
              wka[k].row(p) = (wt * v.kinetic[0]) * dkp;
              wkb[k].row(p) = (wt * v.kinetic[1]) * dkp;
            }
          }
        }
        if (tile_nonzero) {
          va_loc.noalias() += phi.transpose() * w0a.topRows(c_idx);
          vb_loc.noalias() += phi.transpose() * w0b.topRows(c_idx);
          if (need_tau_) {
            for (int k = 0; k < 3; ++k) {
              Eigen::Map<
                  const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                  dk(dphi_ptr[k], c_idx, n);
              vta_loc.noalias() += dk.transpose() * wka[k].topRows(c_idx);
              vtb_loc.noalias() += dk.transpose() * wkb[k].topRows(c_idx);
            }
          }
        }
      }
      t_energy[tid] = e_loc;
      t_va[tid] = va_loc + va_loc.transpose();
      t_vb[tid] = vb_loc + vb_loc.transpose();
      if (need_tau_) {
        t_va[tid].noalias() += vta_loc;
        t_vb[tid].noalias() += vtb_loc;
      }
    });

    XcOutput out;
    out.v_alpha = Eigen::MatrixXd::Zero(n, n);
    out.v_beta = Eigen::MatrixXd::Zero(n, n);
    for (unsigned t = 0; t < nthreads; ++t) {
      out.energy += t_energy[t];
      out.v_alpha.noalias() += t_va[t];
      out.v_beta.noalias() += t_vb[t];
    }
    out.v_alpha = 0.5 * (out.v_alpha + out.v_alpha.transpose());
    out.v_beta = 0.5 * (out.v_beta + out.v_beta.transpose());
    return out;
  }

 private:
  generativeqc::dft::AoBasis basis_;
  generativeqc::dft::MolecularGrid grid_;
  web_spectra::ResponseMethodSpec spec_;
  std::size_t nao_{};
  unsigned order_{0};
  bool need_tau_{false};
  bool has_cache_{false};
  std::vector<double> ao_cache_;
};

/** Exact Guest-Saunders / Roothaan canonical ROHF/ROKS single-point solver. */
inline RoscfResult solve_roscf_single(const generativeqc::core::System& system,
                                      std::string_view method_name, unsigned grid_level,
                                      const generativeqc::core::System* auxiliary,
                                      unsigned max_iter, double energy_tol, double grad_tol,
                                      const Eigen::MatrixXd* warm_mo = nullptr,
                                      bool report_progress = false) {
  const int n_elec = system.electron_count;
  const int spin_excess = static_cast<int>(system.multiplicity) - 1;
  if (n_elec <= 0 || spin_excess <= 0 || spin_excess > n_elec || ((n_elec + spin_excess) & 1) != 0)
    throw std::invalid_argument(
        "ROHF/ROKS requires an open-shell spin multiplicity > 1 consistent with electron count.");

  const std::size_t n_alpha = static_cast<std::size_t>((n_elec + spin_excess) / 2);
  const std::size_t n_beta = static_cast<std::size_t>(n_elec) - n_alpha;
  const std::size_t n_closed = n_beta;
  const std::size_t n_open = n_alpha - n_beta;

  const auto spec = web_spectra::resolve_response_method(method_name, grid_level, true);
  if (spec.has_nonlocal_correlation) {
    throw std::invalid_argument(
        "ROKS currently supports semilocal, global-hybrid, and range-separated functionals "
        "without nonlocal VV10 correlation.");
  }
  if (spec.has_dispersion) {
    throw std::invalid_argument(
        "ROKS currently supports pure electronic functionals without dispersion (D3/D4) or "
        "composite 3c corrections; use unrestricted UKS for dispersion-corrected methods.");
  }
  if (spec.has_pt2) {
    throw std::invalid_argument(
        "ROKS does not support double-hybrid (PT2) functionals; use unrestricted UKS instead.");
  }

  unsigned max_l = 0;
  for (const auto& sh : system.shells) max_l = std::max(max_l, sh.angular_momentum);
  auto ints = generativeqc::integrals::build_integrals(system, false, false);
  const std::size_t nao = ints.nbf;
  const auto n = static_cast<Eigen::Index>(nao);
  if (n_alpha > nao) throw std::invalid_argument("ROHF/ROKS electrons exceed basis size.");
  const std::size_t n_virt = nao - n_alpha;

  const Eigen::MatrixXd s_mat =
      0.5 * (to_eigen_rm(ints.overlap, n) + to_eigen_rm(ints.overlap, n).transpose());
  const Eigen::MatrixXd hcore =
      0.5 * (to_eigen_rm(ints.hcore, n) + to_eigen_rm(ints.hcore, n).transpose());
  const Eigen::MatrixXd x_mat = symmetric_orthogonalizer(s_mat);

  // Prepare native J/K provider (DF -> Packed -> Direct -> bounded Dense).
  std::optional<generativeqc::scf::DensityFittingThreeCenter> df_b;
  std::optional<generativeqc::integrals::PackedSphericalEri> packed_eri;
  std::unique_ptr<generativeqc::integrals::CoulombShellStream> stream;
  std::vector<double> lr_eri;

  const bool need_k = std::abs(spec.c_hf_full) > 1e-14;
  const bool need_lr_k = std::abs(spec.c_hf_lr) > 1e-14 && spec.range_omega > 0.0;

  auto fock_spec = generativeqc::scf::make_hf_fock_spec(
      generativeqc::scf::FockSpin::Unrestricted, generativeqc::scf::FockApproximation::Exact);
  fock_spec.derivative_order = 0;
  fock_spec.exchange.present = need_k;
  const auto fock_strat =
      generativeqc::scf::resolve_fock_build(fock_spec, generativeqc::scf::FockBackend::Cpu);

  constexpr std::uint64_t kEriBudgetBytes =
#ifdef __EMSCRIPTEN_PTHREADS__
      256ULL << 20;
#else
      128ULL << 20;
#endif
  if (auxiliary && max_l <= 3) {
    auto raw_df =
        generativeqc::integrals::build_density_fitting_integrals(system, *auxiliary, false, 0.0);
    auto metric = generativeqc::scf::factor_density_fitting_metric(raw_df.metric, raw_df.naux);
    df_b = generativeqc::scf::orthonormalize_density_fitting_three_center(raw_df.three_center,
                                                                          raw_df.nbf, metric, true);
  } else {
    bool fits_packed = false;
    if (system.basis_representation == generativeqc::core::kSphericalBasis && max_l <= 4) {
      try {
        fits_packed =
            generativeqc::integrals::PackedSphericalEri::required_bytes(nao) <= kEriBudgetBytes;
      } catch (const std::overflow_error&) {
        fits_packed = false;
      }
    }
    if (fits_packed) {
      packed_eri.emplace(generativeqc::integrals::build_packed_coulomb_eri(
          system, static_cast<std::size_t>(kEriBudgetBytes)));
    } else if (max_l <= 3) {
      stream =
          std::make_unique<generativeqc::integrals::CoulombShellStream>(system, 1e-12, 64ULL << 20);
    } else if (dense_eri_fits_budget(system, nao, 128ULL << 20)) {
      ints = generativeqc::integrals::build_integrals(system, false, true);
    } else {
      throw std::length_error(
          "ROHF/ROKS high-angular-momentum (g-shell) ERI storage exceeds browser memory budget; "
          "use a smaller basis or spherical shells.");
    }
  }
  if (need_lr_k) {
    if (!dense_eri_fits_budget(system, nao, 128ULL << 20))
      throw std::length_error("Range-separated ROKS exceeds browser ERI memory budget.");
    lr_eri = generativeqc::integrals::build_range_eri(
        system, generativeqc::integrals::CoulombRange::Long, spec.range_omega);
  }

  std::optional<RoksXcEvaluator> xc_eval;
  if (spec.is_dft) xc_eval.emplace(system, spec);

  // Initial shared orthonormal MO matrix C.
  Eigen::MatrixXd c_mat;
  if (warm_mo && warm_mo->rows() == n && warm_mo->cols() == n) {
    c_mat = orthonormalize_mo(*warm_mo, s_mat);
  }
  if (c_mat.rows() != n) {
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> h_eig(x_mat.transpose() * hcore * x_mat);
    if (h_eig.info() != Eigen::Success)
      throw std::runtime_error("ROHF/ROKS core Hamiltonian diagonalization failed.");
    c_mat = x_mat * h_eig.eigenvectors();
  }

  const unsigned iter_limit = max_iter > 0 ? max_iter : 150u;
  const double e_tol = energy_tol > 0.0 ? energy_tol : 1e-9;
  const double g_tol = grad_tol > 0.0 ? grad_tol : 1e-7;
  const std::size_t n_rot =
      std::max<std::size_t>(1, n_closed * n_open + n_closed * n_virt + n_open * n_virt);

  RoscfDiis diis(8);
  double prev_energy = std::numeric_limits<double>::quiet_NaN();
  double final_energy = 0.0;
  double final_grad_rms = 0.0;
  bool converged = false;
  Eigen::VectorXd final_evals = Eigen::VectorXd::Zero(n);
  unsigned iter = 0;

  for (iter = 0; iter < iter_limit; ++iter) {
    if (report_progress) {
      generativeqc::runtime::web_job_progress::report(
          generativeqc::runtime::web_job_progress::Phase::ScfIteration, iter + 1);
    }
    const auto ca_occ = c_mat.leftCols(static_cast<Eigen::Index>(n_alpha));
    const auto cb_occ = c_mat.leftCols(static_cast<Eigen::Index>(n_beta));
    const Eigen::MatrixXd pa = ca_occ * ca_occ.transpose();
    const Eigen::MatrixXd pb =
        n_beta ? (cb_occ * cb_occ.transpose()).eval() : Eigen::MatrixXd::Zero(n, n);
    const Eigen::MatrixXd ptot = pa + pb;

    // Build Coulomb J[ptot] and exact exchange K[pa], K[pb].
    Eigen::MatrixXd j_mat = Eigen::MatrixXd::Zero(n, n);
    Eigen::MatrixXd ka_mat = Eigen::MatrixXd::Zero(n, n);
    Eigen::MatrixXd kb_mat = Eigen::MatrixXd::Zero(n, n);
    if (df_b) {
      const auto naux = static_cast<Eigen::Index>(df_b->naux);
      const std::size_t n2 = nao * nao;
      const bool has_aux_major = df_b->auxiliary_major_values.size() == df_b->naux * n2;
      const auto pt_flat = to_std_rm(ptot);
      const Eigen::Map<const Eigen::VectorXd> pt_vec(pt_flat.data(), static_cast<Eigen::Index>(n2));
      Eigen::VectorXd j_vec;
      if (has_aux_major) {
        const Eigen::Map<
            const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
            b_mat(df_b->auxiliary_major_values.data(), naux, static_cast<Eigen::Index>(n2));
        j_vec = b_mat.transpose() * (b_mat * pt_vec);
      } else {
        const Eigen::Map<
            const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
            b_pair(df_b->values.data(), static_cast<Eigen::Index>(n2), naux);
        j_vec = b_pair * (b_pair.transpose() * pt_vec);
      }
      j_mat =
          Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
              j_vec.data(), n, n);
      if (need_k) {
        auto build_df_k = [&](const Eigen::MatrixXd& c_occ) -> Eigen::MatrixXd {
          const Eigen::Index no = c_occ.cols();
          if (no == 0) return Eigen::MatrixXd::Zero(n, n);
          Eigen::MatrixXd k_out = Eigen::MatrixXd::Zero(n, n);
          Eigen::MatrixXd tmp(n, no);
          if (has_aux_major) {
            for (Eigen::Index q = 0; q < naux; ++q) {
              Eigen::Map<
                  const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                  bq(df_b->auxiliary_major_values.data() + static_cast<std::size_t>(q) * n2, n, n);
              tmp.noalias() = bq * c_occ;
              k_out.noalias() += tmp * tmp.transpose();
            }
          } else {
            Eigen::MatrixXd bq(n, n);
            for (Eigen::Index q = 0; q < naux; ++q) {
              for (Eigen::Index mu = 0; mu < n; ++mu) {
                for (Eigen::Index nu = 0; nu < n; ++nu) {
                  bq(mu, nu) = df_b->values[(static_cast<std::size_t>(mu * n + nu)) * df_b->naux +
                                            static_cast<std::size_t>(q)];
                }
              }
              tmp.noalias() = bq * c_occ;
              k_out.noalias() += tmp * tmp.transpose();
            }
          }
          return k_out;
        };
        ka_mat = build_df_k(ca_occ);
        kb_mat = build_df_k(cb_occ);
      }
    } else {
      const auto pa_vec = to_std_rm(pa);
      const auto pb_vec = to_std_rm(pb);
      generativeqc::scf::DirectJkMatrices jk;
      if (packed_eri) {
        jk = generativeqc::scf::build_packed_spherical_jk(fock_strat, *packed_eri, pa_vec, pb_vec);
      } else if (stream) {
        jk = generativeqc::scf::build_shell_direct_jk(fock_strat, *stream, pa_vec, pb_vec);
      } else {
        jk = generativeqc::scf::build_exact_direct_jk(fock_strat, nao, ints.eri, pa_vec, pb_vec);
      }
      j_mat = to_eigen_rm(jk.coulomb, n);
      if (need_k) {
        ka_mat = to_eigen_rm(jk.exchange_alpha, n);
        kb_mat = to_eigen_rm(jk.exchange_beta, n);
      }
    }

    Eigen::MatrixXd klr_a = Eigen::MatrixXd::Zero(n, n);
    Eigen::MatrixXd klr_b = Eigen::MatrixXd::Zero(n, n);
    if (need_lr_k) {
      auto lr_spec = generativeqc::scf::make_hf_fock_spec(
          generativeqc::scf::FockSpin::Unrestricted, generativeqc::scf::FockApproximation::Exact);
      lr_spec.derivative_order = 0;
      lr_spec.coulomb.present = false;
      const auto lr_strat =
          generativeqc::scf::resolve_fock_build(lr_spec, generativeqc::scf::FockBackend::Cpu);
      const auto jk_lr = generativeqc::scf::build_exact_direct_jk(lr_strat, nao, lr_eri,
                                                                  to_std_rm(pa), to_std_rm(pb));
      klr_a = to_eigen_rm(jk_lr.exchange_alpha, n);
      klr_b = to_eigen_rm(jk_lr.exchange_beta, n);
    }

    double e_xc = 0.0;
    Eigen::MatrixXd vxc_a = Eigen::MatrixXd::Zero(n, n);
    Eigen::MatrixXd vxc_b = Eigen::MatrixXd::Zero(n, n);
    if (xc_eval) {
      auto xc = xc_eval->evaluate(pa, pb);
      e_xc = xc.energy;
      vxc_a = std::move(xc.v_alpha);
      vxc_b = std::move(xc.v_beta);
    }

    const Eigen::MatrixXd f_a =
        hcore + j_mat - spec.c_hf_full * ka_mat - spec.c_hf_lr * klr_a + vxc_a;
    const Eigen::MatrixXd f_b =
        hcore + j_mat - spec.c_hf_full * kb_mat - spec.c_hf_lr * klr_b + vxc_b;

    const double e_1e = ptot.cwiseProduct(hcore).sum();
    const double e_j = 0.5 * ptot.cwiseProduct(j_mat).sum();
    const double e_k =
        -0.5 * spec.c_hf_full * (pa.cwiseProduct(ka_mat).sum() + pb.cwiseProduct(kb_mat).sum()) -
        0.5 * spec.c_hf_lr * (pa.cwiseProduct(klr_a).sum() + pb.cwiseProduct(klr_b).sum());
    final_energy = ints.nuclear_repulsion + e_1e + e_j + e_k + e_xc;

    // Guest-Saunders / Roothaan canonical effective Fock in shared MO basis:
    //   c-c, o-o, v-v, c-v: F_c = 0.5*(F_a + F_b)
    //   c-o: F_b   (variational condition F_b[c,o] = 0)
    //   o-v: F_a   (variational condition F_a[o,v] = 0)
    const Eigen::MatrixXd fa_mo = c_mat.transpose() * f_a * c_mat;
    const Eigen::MatrixXd fb_mo = c_mat.transpose() * f_b * c_mat;
    const Eigen::MatrixXd fc_mo = 0.5 * (fa_mo + fb_mo);

    const auto nc = static_cast<Eigen::Index>(n_closed);
    const auto no = static_cast<Eigen::Index>(n_open);
    const auto na = static_cast<Eigen::Index>(n_alpha);
    const auto nv = static_cast<Eigen::Index>(n_virt);

    // When n_closed == 0 (pure high-spin open shell with n_beta == 0, e.g. H, H2+, He+),
    // the energy depends solely on P_alpha, so F_alpha is the exact variational Fock matrix
    // across all blocks; mixing in F_beta (evaluated at rho_beta == 0) injects unphysical
    // zero-density XC potentials into o-o/v-v eigenvalues and can break SCF convergence.
    Eigen::MatrixXd feff_mo = (nc == 0) ? fa_mo : fc_mo;
    if (nc > 0 && no > 0) {
      feff_mo.block(0, nc, nc, no) = fb_mo.block(0, nc, nc, no);
      feff_mo.block(nc, 0, no, nc) = fb_mo.block(nc, 0, no, nc);
    }
    if (nc > 0 && no > 0 && nv > 0) {
      feff_mo.block(nc, na, no, nv) = fa_mo.block(nc, na, no, nv);
      feff_mo.block(na, nc, nv, no) = fa_mo.block(na, nc, nv, no);
    }
    feff_mo = 0.5 * (feff_mo + feff_mo.transpose());

    // Exact variational orbital gradient blocks: c-o (F_b), c-v (F_c), o-v (F_a).
    Eigen::MatrixXd g_mo = Eigen::MatrixXd::Zero(n, n);
    double g2 = 0.0;
    if (nc > 0 && no > 0) {
      g_mo.block(0, nc, nc, no) = fb_mo.block(0, nc, nc, no);
      g_mo.block(nc, 0, no, nc) = -fb_mo.block(nc, 0, no, nc);
      g2 += fb_mo.block(0, nc, nc, no).squaredNorm();
    }
    if (nc > 0 && nv > 0) {
      g_mo.block(0, na, nc, nv) = fc_mo.block(0, na, nc, nv);
      g_mo.block(na, 0, nv, nc) = -fc_mo.block(na, 0, nv, nc);
      g2 += fc_mo.block(0, na, nc, nv).squaredNorm();
    }
    if (no > 0 && nv > 0) {
      g_mo.block(nc, na, no, nv) = fa_mo.block(nc, na, no, nv);
      g_mo.block(na, nc, nv, no) = -fa_mo.block(na, nc, nv, no);
      g2 += fa_mo.block(nc, na, no, nv).squaredNorm();
    }
    final_grad_rms = std::sqrt(g2 / static_cast<double>(n_rot));

    if (iter > 0 && std::isfinite(prev_energy) && std::abs(final_energy - prev_energy) < e_tol &&
        final_grad_rms < g_tol) {
      // Canonicalize within each invariant block (c-c, o-o, v-v) to produce clean eigenvalues.
      Eigen::MatrixXd c_canon = c_mat;
      final_evals.resize(n);
      auto diag_subspace = [&](Eigen::Index off, Eigen::Index len) {
        if (len <= 0) return;
        const Eigen::MatrixXd sub = feff_mo.block(off, off, len, len);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> se(0.5 * (sub + sub.transpose()));
        if (se.info() == Eigen::Success) {
          c_canon.middleCols(off, len) = c_mat.middleCols(off, len) * se.eigenvectors();
          final_evals.segment(off, len) = se.eigenvalues();
        }
      };
      diag_subspace(0, nc);
      diag_subspace(nc, no);
      diag_subspace(na, nv);
      c_mat = std::move(c_canon);
      converged = true;
      ++iter;
      break;
    }
    prev_energy = final_energy;

    // Transform effective Fock and error back to AO / orthogonal basis for Pulay DIIS.
    const Eigen::MatrixXd sc = s_mat * c_mat;
    const Eigen::MatrixXd feff_ao = sc * feff_mo * sc.transpose();
    const Eigen::MatrixXd err_orth = x_mat.transpose() * (sc * g_mo * sc.transpose()) * x_mat;
    const Eigen::MatrixXd feff_extrap = diis.update(feff_ao, err_orth);

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> f_eig(
        0.5 * (x_mat.transpose() * feff_extrap * x_mat +
               (x_mat.transpose() * feff_extrap * x_mat).transpose()));
    if (f_eig.info() != Eigen::Success) {
      throw std::runtime_error("ROHF/ROKS effective Fock diagonalization failed.");
    }
    c_mat = x_mat * f_eig.eigenvectors();
    final_evals = f_eig.eigenvalues();
  }

  if (!converged) {
    throw std::runtime_error("ROHF/ROKS SCF did not converge within the iteration limit.");
  }

  RoscfResult out;
  out.energy = final_energy;
  out.iterations = iter;
  out.orbital_gradient_rms = final_grad_rms;
  out.converged = true;
  out.n_alpha = n_alpha;
  out.n_beta = n_beta;
  out.orbitals.values.assign(final_evals.data(), final_evals.data() + final_evals.size());
  out.orbitals.vectors = to_std_rm(c_mat);
  return out;
}

}  // namespace detail

/** Evaluate ROHF or ROKS single-point energy, shared canonical orbitals, and optional
 * warm-started central-FD nuclear forces (exact to < 1e-7 Eh/Bohr for geometry optimization
 * and harmonic frequencies, with zero spin contamination <S^2> = S(S+1)). */
inline RoscfResult evaluate_roscf(const generativeqc::core::System& system,
                                  std::string_view method_name, unsigned grid_level,
                                  const generativeqc::core::System* auxiliary, bool compute_forces,
                                  unsigned max_iter = 0, double energy_tol = 0.0,
                                  double grad_tol = 0.0, bool report_progress = true) {
  const double e_tol = compute_forces ? std::min(energy_tol > 0.0 ? energy_tol : 1e-11, 1e-11)
                                      : (energy_tol > 0.0 ? energy_tol : 1e-9);
  const double g_tol = compute_forces ? std::min(grad_tol > 0.0 ? grad_tol : 1e-8, 1e-8)
                                      : (grad_tol > 0.0 ? grad_tol : 1e-7);
  auto res = detail::solve_roscf_single(system, method_name, grid_level, auxiliary, max_iter, e_tol,
                                        g_tol, nullptr, report_progress);
  if (!compute_forces) return res;

  const std::size_t natom = system.atoms.size();
  res.forces.assign(3 * natom, 0.0);
  if (natom <= 1) return res;  // Translational invariance: isolated atom force is identically zero.

  const auto nao = static_cast<Eigen::Index>(res.orbitals.values.size());
  const Eigen::MatrixXd warm_c = detail::to_eigen_rm(res.orbitals.vectors, nao);
  constexpr double step = 5e-4;  // Bohr: optimal balance of truncation vs SCF precision in FP64.
  const std::size_t dim = 3 * natom;
  const std::size_t total_disp = 2 * dim;
  std::vector<double> energies(total_disp, 0.0);
  const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(total_disp);

  auto eval_disp = [&](std::size_t task) {
    const std::size_t coord = task / 2;
    const double delta = (task % 2 == 0) ? step : -step;
    auto moved = system;
    moved.atoms[coord / 3].position[coord % 3] += delta;
    std::optional<generativeqc::core::System> moved_aux;
    if (auxiliary) {
      moved_aux = *auxiliary;
      moved_aux->atoms[coord / 3].position[coord % 3] += delta;
    }
    const auto d_res = detail::solve_roscf_single(moved, method_name, grid_level,
                                                  moved_aux ? &(*moved_aux) : nullptr, max_iter,
                                                  1e-11, 1e-8, &warm_c, false);
    energies[task] = d_res.energy;
  };

  if (nthreads <= 1U) {
    for (std::size_t task = 0; task < total_disp; ++task) eval_disp(task);
  } else {
    generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned workers) {
      for (std::size_t task = tid; task < total_disp; task += workers) eval_disp(task);
    });
  }

  // Assemble forces F = -dE/dR and enforce zero net translational force.
  double net[3]{0.0, 0.0, 0.0};
  for (std::size_t c = 0; c < dim; ++c) {
    res.forces[c] = -(energies[2 * c] - energies[2 * c + 1]) / (2.0 * step);
    net[c % 3] += res.forces[c];
  }
  for (std::size_t a = 0; a < natom; ++a) {
    for (int k = 0; k < 3; ++k) res.forces[3 * a + k] -= net[k] / static_cast<double>(natom);
  }
  return res;
}

}  // namespace web_roscf
