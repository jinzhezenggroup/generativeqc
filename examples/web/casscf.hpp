#pragma once

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "runtime/web_job_progress.hpp"
#include "runtime/web_threads.hpp"
#include "scf/density_fitting.hpp"
#include "scf/fock_build.hpp"
#include "scf/reference/linalg.hpp"

namespace web_casscf {

struct CasscfResult {
  double energy{0.0};
  double rhf_energy{0.0};
  std::size_t macro_iterations{0};
  double orbital_gradient_rms{0.0};
  bool converged{false};
  std::size_t active_electrons{0};
  std::size_t active_orbitals{0};
  std::size_t core_orbitals{0};
  std::size_t determinants{0};
  double spin_squared{0.0};
  std::vector<double> natural_occupations;  // length active_orbitals, descending
  std::vector<double> full_occupations;  // length nao (2 for core, nat_occ for active, 0 for virt)
  // Natural orbitals in AO basis (row-major nao x nao: vectors[ao * nao + mo])
  generativeqc::scf::reference::EigenResult orbitals;
  std::vector<double> forces;  // length 3 * natom in Eh/Bohr when requested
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

inline std::size_t n_choose_k(std::size_t n, std::size_t k) {
  if (k > n) return 0;
  if (k == 0 || k == n) return 1;
  k = std::min(k, n - k);
  std::size_t res = 1;
  for (std::size_t i = 1; i <= k; ++i) {
    res = res * (n - k + i) / i;
  }
  return res;
}

/** Enumerate all n-bit determinants with exactly k set bits in lexicographic order. */
inline std::vector<std::uint32_t> enumerate_strings(std::size_t n, std::size_t k) {
  std::vector<std::uint32_t> out;
  if (k == 0) {
    out.push_back(0u);
    return out;
  }
  if (k > n) return out;
  out.reserve(n_choose_k(n, k));
  std::uint32_t v = (1u << k) - 1u;
  const std::uint32_t limit = 1u << n;
  while (v < limit) {
    out.push_back(v);
    const std::uint32_t t = v | (v - 1u);
    v = (t + 1u) | (((~t & -~t) - 1u) >> (__builtin_ctz(v) + 1));
  }
  return out;
}

/** Compute fermionic phase sign (+1 or -1) for E_{pq} = a_p^\dagger a_q acting on bitmask `s`.
 * Returns 0 if annihilating q or creating p yields zero. */
inline int single_excitation(std::uint32_t s, std::size_t p, std::size_t q, std::uint32_t& out) {
  if (((s >> q) & 1u) == 0u) return 0;
  std::uint32_t s1 = s ^ (1u << q);
  if (((s1 >> p) & 1u) != 0u) return 0;
  out = s1 | (1u << p);
  // Count occupied orbitals strictly below q in s, plus strictly below p in s1.
  const std::uint32_t mask_q = (1u << q) - 1u;
  const std::uint32_t mask_p = (1u << p) - 1u;
  const int par = (__builtin_popcount(s & mask_q) + __builtin_popcount(s1 & mask_p)) & 1;
  return par ? -1 : 1;
}

struct ExcitationEntry {
  std::uint32_t src;
  std::uint32_t dst;
  double sign;
};

struct SpinStringSpace {
  std::size_t norb{0};
  std::size_t nelec{0};
  std::vector<std::uint32_t> strings;
  // For each flattened pair pq = p * norb + q, all nonzero E_{pq} |src> = sign * |dst>.
  std::vector<std::vector<ExcitationEntry>> exc;

  SpinStringSpace(std::size_t m, std::size_t ne) : norb(m), nelec(ne) {
    strings = enumerate_strings(m, ne);
    std::vector<int> lookup(1u << m, -1);
    for (std::size_t i = 0; i < strings.size(); ++i) lookup[strings[i]] = static_cast<int>(i);
    exc.resize(m * m);
    for (std::size_t p = 0; p < m; ++p) {
      for (std::size_t q = 0; q < m; ++q) {
        auto& list = exc[p * m + q];
        for (std::size_t i = 0; i < strings.size(); ++i) {
          std::uint32_t dst_mask = 0;
          const int sgn = single_excitation(strings[i], p, q, dst_mask);
          if (sgn != 0) {
            list.push_back({static_cast<std::uint32_t>(i),
                            static_cast<std::uint32_t>(lookup[dst_mask]),
                            static_cast<double>(sgn)});
          }
        }
      }
    }
  }
};

struct FciSolution {
  double energy{0.0};  // Active-space electronic energy (excluding E_nuc + E_core)
  double spin_squared{0.0};
  Eigen::VectorXd ci;    // Length na_str * nb_str (row-major [ia * nb_str + ib])
  Eigen::MatrixXd rdm1;  // m x m spin-traced 1-RDM
  Eigen::MatrixXd rdm2;  // (m*m) x (m*m) spin-traced 2-RDM: rdm2(p*m+q, r*m+s) = <e_{pq,rs}>
};

/** Knowles-Handy determinant-driven exact FCI solver with spin-purity enforcement. */
class KnowlesHandyFci {
 public:
  KnowlesHandyFci(std::size_t norb, std::size_t n_alpha, std::size_t n_beta, unsigned multiplicity)
      : m_(norb),
        na_e_(n_alpha),
        nb_e_(n_beta),
        mult_(multiplicity),
        alpha_(norb, n_alpha),
        beta_(norb, n_beta),
        na_(alpha_.strings.size()),
        nb_(beta_.strings.size()),
        ndet_(na_ * nb_) {
    const double s = 0.5 * static_cast<double>(multiplicity - 1);
    s2_target_ = s * (s + 1.0);
  }

  [[nodiscard]] std::size_t determinant_count() const noexcept { return ndet_; }

  /** Compute S^2 * c using S^2 = S_z(S_z+1) + N_beta - sum_{p,q} E^alpha_{pq} E^beta_{qp}. */
  Eigen::VectorXd apply_s2(const Eigen::VectorXd& c) const {
    const double sz = 0.5 * (static_cast<double>(na_e_) - static_cast<double>(nb_e_));
    const double diag_const = sz * (sz + 1.0) + static_cast<double>(nb_e_);
    Eigen::VectorXd out = diag_const * c;
    const auto na_i = static_cast<Eigen::Index>(na_);
    const auto nb_i = static_cast<Eigen::Index>(nb_);
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> c_mat(
        c.data(), na_i, nb_i);
    Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> out_mat(
        out.data(), na_i, nb_i);

    for (std::size_t p = 0; p < m_; ++p) {
      for (std::size_t q = 0; q < m_; ++q) {
        const auto& ea = alpha_.exc[p * m_ + q];
        const auto& eb = beta_.exc[q * m_ + p];
        if (ea.empty() || eb.empty()) continue;
        for (const auto& a : ea) {
          for (const auto& b : eb) {
            out_mat(static_cast<Eigen::Index>(a.dst), static_cast<Eigen::Index>(b.dst)) -=
                (a.sign * b.sign) *
                c_mat(static_cast<Eigen::Index>(a.src), static_cast<Eigen::Index>(b.src));
          }
        }
      }
    }
    return out;
  }

  /** Symmetrize CI matrix for pure singlet states (na == nb, S=0: c(I,J) = c(J,I)). */
  void project_singlet(Eigen::VectorXd& c) const {
    if (mult_ != 1u || na_ != nb_) return;
    const auto n = static_cast<Eigen::Index>(na_);
    Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> cm(c.data(),
                                                                                          n, n);
    cm = 0.5 * (cm + cm.transpose()).eval();
  }

  /** Build D(pq, det) = (E^alpha_{pq} + E^beta_{pq}) |c> for all pq in [0, m^2). */
  Eigen::MatrixXd build_d_matrix(const Eigen::VectorXd& c) const {
    const std::size_t m2 = m_ * m_;
    Eigen::MatrixXd d_mat =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(m2), static_cast<Eigen::Index>(ndet_));
    const auto na_i = static_cast<Eigen::Index>(na_);
    const auto nb_i = static_cast<Eigen::Index>(nb_);
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> c_mat(
        c.data(), na_i, nb_i);
    for (std::size_t pq = 0; pq < m2; ++pq) {
      const auto row = static_cast<Eigen::Index>(pq);
      // Alpha excitation: dst_a <- src_a for all ib
      for (const auto& e : alpha_.exc[pq]) {
        const std::size_t dst_off = static_cast<std::size_t>(e.dst) * nb_;
        for (std::size_t ib = 0; ib < nb_; ++ib) {
          d_mat(row, static_cast<Eigen::Index>(dst_off + ib)) +=
              e.sign * c_mat(static_cast<Eigen::Index>(e.src), static_cast<Eigen::Index>(ib));
        }
      }
      // Beta excitation: dst_b <- src_b for all ia
      for (const auto& e : beta_.exc[pq]) {
        for (std::size_t ia = 0; ia < na_; ++ia) {
          d_mat(row, static_cast<Eigen::Index>(ia * nb_ + e.dst)) +=
              e.sign * c_mat(static_cast<Eigen::Index>(ia), static_cast<Eigen::Index>(e.src));
        }
      }
    }
    return d_mat;
  }

  /** Exact Knowles-Handy sigma = H * c action via one dense (m^2 x m^2) * (m^2 x ndet) GEMM. */
  Eigen::VectorXd apply_h(const Eigen::VectorXd& c, const Eigen::VectorXd& k_eff_flat,
                          const Eigen::MatrixXd& g_act_mat) const {
    const std::size_t m2 = m_ * m_;
    const Eigen::MatrixXd d_mat = build_d_matrix(c);
    // 1-body contribution: k_eff^T * D
    Eigen::VectorXd sigma = (d_mat.transpose() * k_eff_flat).eval();
    // 2-body intermediate: G(rs, det) = 0.5 * sum_{pq} (pq|rs) D(pq, det)
    const Eigen::MatrixXd g_int = 0.5 * (g_act_mat * d_mat);

    const auto na_i = static_cast<Eigen::Index>(na_);
    const auto nb_i = static_cast<Eigen::Index>(nb_);
    Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> s_mat(
        sigma.data(), na_i, nb_i);
    // Scatter sigma += sum_{rs} E_{rs}^\dagger G(rs, .) = sum_{rs} E_{sr} G(rs, .)
    for (std::size_t r = 0; r < m_; ++r) {
      for (std::size_t s = 0; s < m_; ++s) {
        const auto rs = static_cast<Eigen::Index>(r * m_ + s);
        const std::size_t sr = s * m_ + r;
        for (const auto& e : alpha_.exc[sr]) {
          const std::size_t src_off = static_cast<std::size_t>(e.src) * nb_;
          for (std::size_t ib = 0; ib < nb_; ++ib) {
            s_mat(static_cast<Eigen::Index>(e.dst), static_cast<Eigen::Index>(ib)) +=
                e.sign * g_int(rs, static_cast<Eigen::Index>(src_off + ib));
          }
        }
        for (const auto& e : beta_.exc[sr]) {
          for (std::size_t ia = 0; ia < na_; ++ia) {
            s_mat(static_cast<Eigen::Index>(ia), static_cast<Eigen::Index>(e.dst)) +=
                e.sign * g_int(rs, static_cast<Eigen::Index>(ia * nb_ + e.src));
          }
        }
      }
    }
    return sigma;
  }

  /** Diagonal Hamiltonian elements H_{II} for Davidson preconditioning & initial guess. */
  Eigen::VectorXd build_diagonal(const Eigen::MatrixXd& h_eff,
                                 const Eigen::MatrixXd& g_act_mat) const {
    Eigen::MatrixXd j_mat(static_cast<Eigen::Index>(m_), static_cast<Eigen::Index>(m_));
    Eigen::MatrixXd k_mat(static_cast<Eigen::Index>(m_), static_cast<Eigen::Index>(m_));
    for (std::size_t p = 0; p < m_; ++p) {
      for (std::size_t q = 0; q < m_; ++q) {
        j_mat(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(q)) =
            g_act_mat(static_cast<Eigen::Index>(p * m_ + p), static_cast<Eigen::Index>(q * m_ + q));
        k_mat(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(q)) =
            g_act_mat(static_cast<Eigen::Index>(p * m_ + q), static_cast<Eigen::Index>(q * m_ + p));
      }
    }
    Eigen::VectorXd diag(static_cast<Eigen::Index>(ndet_));
    std::vector<std::size_t> occ_a(na_e_), occ_b(nb_e_);
    for (std::size_t ia = 0; ia < na_; ++ia) {
      const std::uint32_t sa = alpha_.strings[ia];
      std::size_t ka = 0;
      for (std::size_t p = 0; p < m_; ++p)
        if ((sa >> p) & 1u) occ_a[ka++] = p;
      double ea = 0.0;
      for (std::size_t i = 0; i < na_e_; ++i) {
        const auto pi = static_cast<Eigen::Index>(occ_a[i]);
        ea += h_eff(pi, pi);
        for (std::size_t j = i + 1; j < na_e_; ++j) {
          const auto pj = static_cast<Eigen::Index>(occ_a[j]);
          ea += j_mat(pi, pj) - k_mat(pi, pj);
        }
      }
      for (std::size_t ib = 0; ib < nb_; ++ib) {
        const std::uint32_t sb = beta_.strings[ib];
        std::size_t kb = 0;
        for (std::size_t p = 0; p < m_; ++p)
          if ((sb >> p) & 1u) occ_b[kb++] = p;
        double e = ea;
        for (std::size_t i = 0; i < nb_e_; ++i) {
          const auto pi = static_cast<Eigen::Index>(occ_b[i]);
          e += h_eff(pi, pi);
          for (std::size_t j = i + 1; j < nb_e_; ++j) {
            const auto pj = static_cast<Eigen::Index>(occ_b[j]);
            e += j_mat(pi, pj) - k_mat(pi, pj);
          }
          for (std::size_t j = 0; j < na_e_; ++j) {
            e += j_mat(pi, static_cast<Eigen::Index>(occ_a[j]));
          }
        }
        diag[static_cast<Eigen::Index>(ia * nb_ + ib)] = e;
      }
    }
    return diag;
  }

  /** Solve exact ground-state FCI in the requested spin sector via Davidson iteration. */
  FciSolution solve(const Eigen::MatrixXd& h_eff, const Eigen::MatrixXd& g_act_mat,
                    const Eigen::VectorXd* warm_ci = nullptr, double tol = 1e-10) const {
    const std::size_t m2 = m_ * m_;
    Eigen::VectorXd k_eff_flat(static_cast<Eigen::Index>(m2));
    for (std::size_t p = 0; p < m_; ++p) {
      for (std::size_t q = 0; q < m_; ++q) {
        double v = h_eff(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(q));
        for (std::size_t r = 0; r < m_; ++r) {
          v -= 0.5 * g_act_mat(static_cast<Eigen::Index>(p * m_ + r),
                               static_cast<Eigen::Index>(r * m_ + q));
        }
        k_eff_flat[static_cast<Eigen::Index>(p * m_ + q)] = v;
      }
    }

    const double spin_shift = 0.5;
    auto apply_shifted = [&](const Eigen::VectorXd& v) -> Eigen::VectorXd {
      Eigen::VectorXd hv = apply_h(v, k_eff_flat, g_act_mat);
      if (spin_shift > 0.0) {
        const Eigen::VectorXd s2v = apply_s2(v);
        hv.noalias() += spin_shift * (s2v - s2_target_ * v);
      }
      project_singlet(hv);
      return hv;
    };

    const Eigen::VectorXd diag = build_diagonal(h_eff, g_act_mat);

    // Build initial guess subspace (warm CI or lowest diagonal determinants).
    std::vector<Eigen::VectorXd> basis;
    std::vector<Eigen::VectorXd> h_basis;
    const std::size_t max_sub = std::min<std::size_t>(ndet_, 32);

    auto add_vec = [&](Eigen::VectorXd v) {
      project_singlet(v);
      for (int pass = 0; pass < 2; ++pass) {
        for (const auto& b : basis) v.noalias() -= b.dot(v) * b;
      }
      const double norm = v.norm();
      if (norm > 1e-12) {
        v /= norm;
        h_basis.push_back(apply_shifted(v));
        basis.push_back(std::move(v));
      }
    };

    if (warm_ci && warm_ci->size() == static_cast<Eigen::Index>(ndet_)) {
      add_vec(*warm_ci);
    }
    // Seed with lowest-energy determinants so degenerate configurations (e.g. C2) are covered.
    std::vector<std::size_t> order(ndet_);
    for (std::size_t i = 0; i < ndet_; ++i) order[i] = i;
    const std::size_t n_seed = std::min<std::size_t>(ndet_, warm_ci ? 2 : 4);
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(n_seed),
                      order.end(), [&](std::size_t a, std::size_t b) {
                        return diag[static_cast<Eigen::Index>(a)] <
                               diag[static_cast<Eigen::Index>(b)];
                      });
    for (std::size_t s = 0; s < n_seed; ++s) {
      Eigen::VectorXd e = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(ndet_));
      e[static_cast<Eigen::Index>(order[s])] = 1.0;
      add_vec(std::move(e));
    }

    Eigen::VectorXd c_best = basis.front();
    double e_best = 0.0;

    for (std::size_t iter = 0; iter < 80; ++iter) {
      const auto k = static_cast<Eigen::Index>(basis.size());
      Eigen::MatrixXd h_sub(k, k);
      for (Eigen::Index i = 0; i < k; ++i) {
        for (Eigen::Index j = i; j < k; ++j) {
          const double v =
              basis[static_cast<std::size_t>(i)].dot(h_basis[static_cast<std::size_t>(j)]);
          h_sub(i, j) = v;
          h_sub(j, i) = v;
        }
      }
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> se(h_sub);
      if (se.info() != Eigen::Success)
        throw std::runtime_error("CASSCF FCI Davidson subspace diagonalization failed.");
      e_best = se.eigenvalues()[0];
      const Eigen::VectorXd y = se.eigenvectors().col(0);

      c_best = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(ndet_));
      Eigen::VectorXd hc = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(ndet_));
      for (Eigen::Index i = 0; i < k; ++i) {
        c_best.noalias() += y[i] * basis[static_cast<std::size_t>(i)];
        hc.noalias() += y[i] * h_basis[static_cast<std::size_t>(i)];
      }
      Eigen::VectorXd r = hc - e_best * c_best;
      project_singlet(r);
      const double rnorm = r.norm();
      if (rnorm < tol || basis.size() == ndet_) break;

      Eigen::VectorXd t(static_cast<Eigen::Index>(ndet_));
      for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(ndet_); ++i) {
        const double denom = diag[i] - e_best;
        const double safe = (std::abs(denom) > 1e-4) ? denom : (denom >= 0.0 ? 1e-4 : -1e-4);
        t[i] = -r[i] / safe;
      }
      if (basis.size() >= max_sub) {
        // Restart subspace retaining current best vector + top 3 Ritz vectors.
        const Eigen::Index keep = std::min<Eigen::Index>(k, 4);
        std::vector<Eigen::VectorXd> new_b, new_hb;
        for (Eigen::Index col = 0; col < keep; ++col) {
          Eigen::VectorXd vb = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(ndet_));
          Eigen::VectorXd vhb = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(ndet_));
          for (Eigen::Index i = 0; i < k; ++i) {
            const double w = se.eigenvectors()(i, col);
            vb.noalias() += w * basis[static_cast<std::size_t>(i)];
            vhb.noalias() += w * h_basis[static_cast<std::size_t>(i)];
          }
          new_b.push_back(std::move(vb));
          new_hb.push_back(std::move(vhb));
        }
        basis = std::move(new_b);
        h_basis = std::move(new_hb);
      }
      add_vec(std::move(t));
    }

    c_best /= c_best.norm();
    const double s2 = c_best.dot(apply_s2(c_best));

    // Exact spin-traced 1-RDM and 2-RDM from D(pq, det) = E_{pq} |c>.
    const Eigen::MatrixXd d_mat = build_d_matrix(c_best);
    const Eigen::VectorXd rdm1_flat = d_mat * c_best;
    Eigen::MatrixXd rdm1(static_cast<Eigen::Index>(m_), static_cast<Eigen::Index>(m_));
    for (std::size_t p = 0; p < m_; ++p)
      for (std::size_t q = 0; q < m_; ++q)
        rdm1(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(q)) =
            rdm1_flat[static_cast<Eigen::Index>(p * m_ + q)];
    rdm1 = 0.5 * (rdm1 + rdm1.transpose());

    // d_mat(p*m + q, I) = <I | E_{pq} | c>. Because E_{pq}^dagger = E_{qp} and c is real,
    // <c | E_{pq} E_{rs} | c> = <c | E_{qp}^dagger E_{rs} | c>
    //                         = sum_I d_mat(q*m + p, I) * d_mat(r*m + s, I).
    Eigen::MatrixXd d_mat_t(d_mat.rows(), d_mat.cols());
    for (std::size_t p = 0; p < m_; ++p)
      for (std::size_t q = 0; q < m_; ++q)
        d_mat_t.row(static_cast<Eigen::Index>(p * m_ + q)) =
            d_mat.row(static_cast<Eigen::Index>(q * m_ + p));
    Eigen::MatrixXd rdm2 = d_mat_t * d_mat.transpose();
    for (std::size_t p = 0; p < m_; ++p) {
      for (std::size_t q = 0; q < m_; ++q) {
        for (std::size_t s = 0; s < m_; ++s) {
          rdm2(static_cast<Eigen::Index>(p * m_ + q), static_cast<Eigen::Index>(q * m_ + s)) -=
              rdm1(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(s));
        }
      }
    }

    // Exact unshifted active-space electronic energy from 1-RDM & 2-RDM.
    const double e_act = rdm1.cwiseProduct(h_eff).sum() + 0.5 * rdm2.cwiseProduct(g_act_mat).sum();

    return {e_act, s2, std::move(c_best), std::move(rdm1), std::move(rdm2)};
  }

 private:
  std::size_t m_{0};
  std::size_t na_e_{0};
  std::size_t nb_e_{0};
  unsigned mult_{1};
  double s2_target_{0.0};
  SpinStringSpace alpha_;
  SpinStringSpace beta_;
  std::size_t na_{0};
  std::size_t nb_{0};
  std::size_t ndet_{0};
};

/** Exact orthogonal matrix exponential exp(K) for real skew-symmetric K = -K^T via
 * scaling-and-squaring with Taylor series (accurate to machine precision for ||K|| <= 1). */
inline Eigen::MatrixXd skew_matrix_exp(const Eigen::MatrixXd& k_mat) {
  const Eigen::Index n = k_mat.rows();
  const double norm = k_mat.norm();
  if (norm < 1e-16) return Eigen::MatrixXd::Identity(n, n);
  int s = 0;
  double scale = norm;
  while (scale > 0.25) {
    scale *= 0.5;
    ++s;
  }
  const Eigen::MatrixXd a = k_mat / std::ldexp(1.0, s);
  Eigen::MatrixXd term = Eigen::MatrixXd::Identity(n, n);
  Eigen::MatrixXd u = term;
  for (int order = 1; order <= 12; ++order) {
    term = (term * a) / static_cast<double>(order);
    u.noalias() += term;
    if (term.norm() < 1e-16) break;
  }
  for (int i = 0; i < s; ++i) u = (u * u).eval();
  // Polar re-orthonormalization to eliminate rounding drift.
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(u, Eigen::ComputeFullU | Eigen::ComputeFullV);
  return svd.matrixU() * svd.matrixV().transpose();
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

/** Integral helper supporting exact PackedSphericalEri (fast for small/medium systems)
 * and DF three-center B-tensor, providing AO J/K builds and active-space MO integrals
 * (p u | v w) where p in [0, nao) and u, v, w in active space [0, m). */
class CasscfIntegralProvider {
 public:
  CasscfIntegralProvider(const generativeqc::core::System& system,
                         const generativeqc::core::System* auxiliary)
      : nao_(0) {
    unsigned max_l = 0;
    for (const auto& sh : system.shells) max_l = std::max(max_l, sh.angular_momentum);
    const auto ints = generativeqc::integrals::build_integrals(system, false, false);
    nao_ = ints.nbf;
    const auto n = static_cast<Eigen::Index>(nao_);
    s_ = 0.5 * (to_eigen_rm(ints.overlap, n) + to_eigen_rm(ints.overlap, n).transpose());
    hcore_ = 0.5 * (to_eigen_rm(ints.hcore, n) + to_eigen_rm(ints.hcore, n).transpose());
    e_nuc_ = ints.nuclear_repulsion;

    auto fspec = generativeqc::scf::make_hf_fock_spec(generativeqc::scf::FockSpin::Restricted,
                                                      generativeqc::scf::FockApproximation::Exact);
    fspec.derivative_order = 0;
    fstrat_ = generativeqc::scf::resolve_fock_build(fspec, generativeqc::scf::FockBackend::Cpu);
    auto jspec = fspec;
    jspec.exchange.present = false;
    jspec.exchange.coefficient = 0.0;
    jstrat_ = generativeqc::scf::resolve_fock_build(jspec, generativeqc::scf::FockBackend::Cpu);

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
      df_b_ = generativeqc::scf::orthonormalize_density_fitting_three_center(
          raw_df.three_center, raw_df.nbf, metric, true);
    } else {
      bool fits_packed = false;
      if (system.basis_representation == generativeqc::core::kSphericalBasis && max_l <= 4) {
        try {
          fits_packed =
              generativeqc::integrals::PackedSphericalEri::required_bytes(nao_) <= kEriBudgetBytes;
        } catch (const std::overflow_error&) {
          fits_packed = false;
        }
      }
      if (fits_packed) {
        packed_.emplace(generativeqc::integrals::build_packed_coulomb_eri(
            system, static_cast<std::size_t>(kEriBudgetBytes)));
      } else if (max_l <= 3) {
        stream_ = std::make_unique<generativeqc::integrals::CoulombShellStream>(system, 1e-12,
                                                                                64ULL << 20);
      } else if (dense_eri_fits_budget(system, nao_, 128ULL << 20)) {
        auto dense_ints = generativeqc::integrals::build_integrals(system, false, true);
        dense_eri_ = std::move(dense_ints.eri);
      } else {
        throw std::length_error(
            "CASSCF high-angular-momentum (g-shell) ERI storage exceeds browser memory budget; "
            "use a smaller basis or spherical shells.");
      }
    }
  }

  [[nodiscard]] std::size_t nao() const noexcept { return nao_; }
  [[nodiscard]] double nuclear_repulsion() const noexcept { return e_nuc_; }
  [[nodiscard]] const Eigen::MatrixXd& overlap() const noexcept { return s_; }
  [[nodiscard]] const Eigen::MatrixXd& hcore() const noexcept { return hcore_; }

  /** Build Coulomb-only J[D] for a symmetric AO matrix D.
   * Skips exchange assembly completely: O(naux * N^2) in DF mode instead of
   * O(naux * N^3), and omits K contractions in packed/direct/dense ERI mode. */
  Eigen::MatrixXd build_j(const Eigen::MatrixXd& d_mat) const {
    const auto n = static_cast<Eigen::Index>(nao_);
    if (d_mat.norm() < 1e-16) {
      return Eigen::MatrixXd::Zero(n, n);
    }
    if (df_b_) {
      const auto naux = static_cast<Eigen::Index>(df_b_->naux);
      const std::size_t n2 = nao_ * nao_;
      const bool has_aux = df_b_->auxiliary_major_values.size() == df_b_->naux * n2;
      const auto d_flat = to_std_rm(d_mat);
      const Eigen::Map<const Eigen::VectorXd> dv(d_flat.data(), static_cast<Eigen::Index>(n2));
      Eigen::VectorXd jv;
      if (has_aux) {
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> bm(
            df_b_->auxiliary_major_values.data(), naux, static_cast<Eigen::Index>(n2));
        jv = bm.transpose() * (bm * dv);
      } else {
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> bp(
            df_b_->values.data(), static_cast<Eigen::Index>(n2), naux);
        jv = bp * (bp.transpose() * dv);
      }
      Eigen::MatrixXd j_out =
          Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
              jv.data(), n, n);
      return 0.5 * (j_out + j_out.transpose());
    }

    const auto d_vec = to_std_rm(d_mat);
    generativeqc::scf::DirectJkMatrices jk;
    if (packed_) {
      jk = generativeqc::scf::build_packed_spherical_jk(jstrat_, *packed_, d_vec);
    } else if (stream_) {
      jk = generativeqc::scf::build_shell_direct_jk(jstrat_, *stream_, d_vec);
    } else {
      jk = generativeqc::scf::build_exact_direct_jk(jstrat_, nao_, dense_eri_, d_vec);
    }
    Eigen::MatrixXd j_out = to_eigen_rm(jk.coulomb, n);
    return 0.5 * (j_out + j_out.transpose());
  }

  /** Build J[D] and K[D] for a symmetric AO matrix D (note: standard chemist's J and K,
   * so closed-shell Fock with total density D_tot = 2 P is h + J[D_tot] - 0.5 * K[D_tot]). */
  std::pair<Eigen::MatrixXd, Eigen::MatrixXd> build_jk(const Eigen::MatrixXd& d_mat) const {
    const auto n = static_cast<Eigen::Index>(nao_);
    if (d_mat.norm() < 1e-16) {
      return {Eigen::MatrixXd::Zero(n, n), Eigen::MatrixXd::Zero(n, n)};
    }
    if (df_b_) {
      const auto naux = static_cast<Eigen::Index>(df_b_->naux);
      const std::size_t n2 = nao_ * nao_;
      const bool has_aux = df_b_->auxiliary_major_values.size() == df_b_->naux * n2;
      const auto d_flat = to_std_rm(d_mat);
      const Eigen::Map<const Eigen::VectorXd> dv(d_flat.data(), static_cast<Eigen::Index>(n2));
      Eigen::VectorXd jv;
      if (has_aux) {
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> bm(
            df_b_->auxiliary_major_values.data(), naux, static_cast<Eigen::Index>(n2));
        jv = bm.transpose() * (bm * dv);
      } else {
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> bp(
            df_b_->values.data(), static_cast<Eigen::Index>(n2), naux);
        jv = bp * (bp.transpose() * dv);
      }
      Eigen::MatrixXd j_out =
          Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
              jv.data(), n, n);
      Eigen::MatrixXd k_out = Eigen::MatrixXd::Zero(n, n);
      Eigen::MatrixXd bq(n, n);
      for (Eigen::Index q = 0; q < naux; ++q) {
        if (has_aux) {
          bq = Eigen::Map<
              const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
              df_b_->auxiliary_major_values.data() + static_cast<std::size_t>(q) * n2, n, n);
        } else {
          for (Eigen::Index mu = 0; mu < n; ++mu)
            for (Eigen::Index nu = 0; nu < n; ++nu)
              bq(mu, nu) = df_b_->values[(static_cast<std::size_t>(mu * n + nu)) * df_b_->naux +
                                         static_cast<std::size_t>(q)];
        }
        k_out.noalias() += bq * d_mat * bq;
      }
      return {0.5 * (j_out + j_out.transpose()), 0.5 * (k_out + k_out.transpose())};
    }

    const auto d_vec = to_std_rm(d_mat);
    generativeqc::scf::DirectJkMatrices jk;
    if (packed_) {
      jk = generativeqc::scf::build_packed_spherical_jk(fstrat_, *packed_, d_vec);
    } else if (stream_) {
      jk = generativeqc::scf::build_shell_direct_jk(fstrat_, *stream_, d_vec);
    } else {
      jk = generativeqc::scf::build_exact_direct_jk(fstrat_, nao_, dense_eri_, d_vec);
    }
    Eigen::MatrixXd j_out = to_eigen_rm(jk.coulomb, n);
    Eigen::MatrixXd k_out = to_eigen_rm(jk.exchange_alpha, n);
    return {0.5 * (j_out + j_out.transpose()), 0.5 * (k_out + k_out.transpose())};
  }

  /** Build the generalized active Coulomb matrices J_vw[mu, nu] = (mu nu | v w) for all
   * unique active pairs v <= w, then project to (p u | v w) for p in [0, nao), u in active.
   * For m <= 10, there are at most 55 symmetric active pair densities D_vw = 0.5*(c_v c_w^T + c_w
   * c_v^T), reusing the exact same fast J builder (zero 4-index O(N^5) memory explosion!). */
  void build_active_integrals(const Eigen::MatrixXd& c_all, std::size_t n_core, std::size_t m,
                              Eigen::MatrixXd& g_act_mat,
                              std::vector<Eigen::MatrixXd>& pu_vw) const {
    const auto n = static_cast<Eigen::Index>(nao_);
    const auto nc = static_cast<Eigen::Index>(n_core);
    const auto mi = static_cast<Eigen::Index>(m);
    const Eigen::MatrixXd c_act = c_all.middleCols(nc, mi);

    g_act_mat = Eigen::MatrixXd::Zero(mi * mi, mi * mi);
    pu_vw.assign(m * m, Eigen::MatrixXd::Zero(n, mi));

    // Only build J[D_vw] for v <= w (symmetric in v <-> w).
    for (std::size_t v = 0; v < m; ++v) {
      for (std::size_t w = v; w < m; ++w) {
        const Eigen::MatrixXd d_vw =
            0.5 * (c_act.col(static_cast<Eigen::Index>(v)) *
                       c_act.col(static_cast<Eigen::Index>(w)).transpose() +
                   c_act.col(static_cast<Eigen::Index>(w)) *
                       c_act.col(static_cast<Eigen::Index>(v)).transpose());
        // Note: build_j computes Coulomb-only J[D]_mn = sum_{ls} (mn|ls) D_ls = (mn|vw),
        // skipping the unused O(naux * N^3) / ERI exchange contraction K[D_vw].
        const Eigen::MatrixXd j_vw = build_j(d_vw);
        const Eigen::MatrixXd p_u = c_all.transpose() * j_vw * c_act;  // nao x m
        pu_vw[v * m + w] = p_u;
        if (w != v) pu_vw[w * m + v] = p_u;

        // Extract active block (t u | v w) = p_u(nc + t, u)
        for (std::size_t t = 0; t < m; ++t) {
          for (std::size_t u = 0; u < m; ++u) {
            const double val = p_u(nc + static_cast<Eigen::Index>(t), static_cast<Eigen::Index>(u));
            g_act_mat(static_cast<Eigen::Index>(t * m + u), static_cast<Eigen::Index>(v * m + w)) =
                val;
            if (w != v) {
              g_act_mat(static_cast<Eigen::Index>(t * m + u),
                        static_cast<Eigen::Index>(w * m + v)) = val;
            }
          }
        }
      }
    }
    g_act_mat = 0.5 * (g_act_mat + g_act_mat.transpose());
  }

 private:
  std::size_t nao_{0};
  double e_nuc_{0.0};
  Eigen::MatrixXd s_;
  Eigen::MatrixXd hcore_;
  generativeqc::scf::ResolvedFockBuild fstrat_;
  generativeqc::scf::ResolvedFockBuild jstrat_;
  std::optional<generativeqc::scf::DensityFittingThreeCenter> df_b_;
  std::optional<generativeqc::integrals::PackedSphericalEri> packed_;
  std::unique_ptr<generativeqc::integrals::CoulombShellStream> stream_;
  std::vector<double> dense_eri_;
};

/** Symmetric orthogonalizer X = S^(-1/2), rejecting rank-deficient overlap. */
inline Eigen::MatrixXd sym_ortho(const Eigen::MatrixXd& s_mat) {
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(s_mat);
  if (eig.info() != Eigen::Success)
    throw std::runtime_error("CASSCF overlap diagonalization failed.");
  Eigen::VectorXd inv(eig.eigenvalues().size());
  for (Eigen::Index i = 0; i < inv.size(); ++i) {
    if (eig.eigenvalues()[i] <= 1e-10)
      throw std::invalid_argument("CASSCF overlap matrix is rank-deficient or linearly dependent.");
    inv[i] = 1.0 / std::sqrt(eig.eigenvalues()[i]);
  }
  return eig.eigenvectors() * inv.asDiagonal() * eig.eigenvectors().transpose();
}

/** Re-orthonormalize warm-start MO matrix C in metric S. */
inline Eigen::MatrixXd reorthonormalize_c(const Eigen::MatrixXd& c_in,
                                          const Eigen::MatrixXd& s_mat) {
  const Eigen::MatrixXd sm =
      0.5 * (c_in.transpose() * s_mat * c_in + (c_in.transpose() * s_mat * c_in).transpose());
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(sm);
  if (eig.info() != Eigen::Success) return Eigen::MatrixXd();
  Eigen::VectorXd inv(sm.rows());
  for (Eigen::Index i = 0; i < sm.rows(); ++i) {
    if (eig.eigenvalues()[i] <= 1e-10) return Eigen::MatrixXd();
    inv[i] = 1.0 / std::sqrt(eig.eigenvalues()[i]);
  }
  return c_in * eig.eigenvectors() * inv.asDiagonal() * eig.eigenvectors().transpose();
}

/** Quick RHF/ROHF initial MO guess for CASSCF cold starts with exact spin-resolved
 * exchange energy (no open-shell self-interaction). */
inline std::pair<Eigen::MatrixXd, double> initial_hf_orbitals(const CasscfIntegralProvider& ints,
                                                              std::size_t n_elec,
                                                              int multiplicity) {
  const auto n = static_cast<Eigen::Index>(ints.nao());
  const Eigen::MatrixXd x = sym_ortho(ints.overlap());
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> heig(x.transpose() * ints.hcore() * x);
  Eigen::MatrixXd c = x * heig.eigenvectors();
  const std::size_t spin_excess = multiplicity > 1 ? static_cast<std::size_t>(multiplicity - 1) : 0;
  const std::size_t n_alpha = std::min(ints.nao(), (n_elec + spin_excess) / 2);
  const std::size_t n_beta = std::min(ints.nao(), n_elec - n_alpha);
  const bool open_shell = (n_alpha != n_beta);

  double e_prev = 0.0;
  double e_tot = 0.0;
  // Simple damped fast HF (typically converges in 12-25 iterations).
  Eigen::MatrixXd f_prev;
  for (int it = 0; it < 60; ++it) {
    Eigen::MatrixXd pa = Eigen::MatrixXd::Zero(n, n);
    Eigen::MatrixXd pb = Eigen::MatrixXd::Zero(n, n);
    if (n_alpha > 0) {
      const auto ca = c.leftCols(static_cast<Eigen::Index>(n_alpha));
      pa.noalias() = ca * ca.transpose();
    }
    if (n_beta > 0) {
      const auto cb = c.leftCols(static_cast<Eigen::Index>(n_beta));
      pb.noalias() = cb * cb.transpose();
    }
    const Eigen::MatrixXd d = pa + pb;
    Eigen::MatrixXd f;
    if (!open_shell) {
      const auto [j, k] = ints.build_jk(d);
      f = ints.hcore() + j - 0.5 * k;
      e_tot = ints.nuclear_repulsion() + 0.5 * d.cwiseProduct(ints.hcore() + f).sum();
    } else {
      const auto [ja, ka] = ints.build_jk(pa);
      const auto [jb, kb] = ints.build_jk(pb);
      const Eigen::MatrixXd j_tot = ja + jb;
      f = ints.hcore() + j_tot - 0.5 * (ka + kb);
      e_tot = ints.nuclear_repulsion() + d.cwiseProduct(ints.hcore()).sum() +
              0.5 * d.cwiseProduct(j_tot).sum() -
              0.5 * (pa.cwiseProduct(ka).sum() + pb.cwiseProduct(kb).sum());
    }
    if (it > 0 && std::abs(e_tot - e_prev) < 1e-10) break;
    e_prev = e_tot;
    const Eigen::MatrixXd f_mix = (it > 0) ? (0.7 * f + 0.3 * f_prev).eval() : f;
    f_prev = f;
    const Eigen::MatrixXd fo =
        0.5 * (x.transpose() * f_mix * x + (x.transpose() * f_mix * x).transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> feig(fo);
    c = x * feig.eigenvectors();
  }
  return {c, e_tot};
}

/** Evaluate CAS energy, CI vector, 1-RDM, 2-RDM, generalized Fock, orbital gradient, and
 * diagonal orbital Hessian at orbital matrix `c_mat`. */
struct CasEvalState {
  double energy{0.0};
  FciSolution fci;
  Eigen::MatrixXd f_inactive;
  Eigen::MatrixXd f_active;
  Eigen::MatrixXd f_gen;
  Eigen::VectorXd grad;
  Eigen::VectorXd h_diag;
};

struct RotationPair {
  Eigen::Index p;
  Eigen::Index q;
};

inline std::vector<RotationPair> build_rotation_pairs(std::size_t n_core, std::size_t m,
                                                      std::size_t nao) {
  std::vector<RotationPair> pairs;
  const std::size_t n_ca = n_core + m;
  // core - active
  for (std::size_t i = 0; i < n_core; ++i)
    for (std::size_t t = n_core; t < n_ca; ++t)
      pairs.push_back({static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(t)});
  // core - virtual
  for (std::size_t i = 0; i < n_core; ++i)
    for (std::size_t a = n_ca; a < nao; ++a)
      pairs.push_back({static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(a)});
  // active - virtual
  for (std::size_t t = n_core; t < n_ca; ++t)
    for (std::size_t a = n_ca; a < nao; ++a)
      pairs.push_back({static_cast<Eigen::Index>(t), static_cast<Eigen::Index>(a)});
  return pairs;
}

inline CasEvalState evaluate_cas_state(const CasscfIntegralProvider& ints,
                                       const KnowlesHandyFci& fci_solver,
                                       const Eigen::MatrixXd& c_mat, std::size_t n_core,
                                       std::size_t m, const std::vector<RotationPair>& pairs,
                                       const Eigen::VectorXd* warm_ci, double ci_tol) {
  const auto n = static_cast<Eigen::Index>(ints.nao());
  const auto nc = static_cast<Eigen::Index>(n_core);
  const auto mi = static_cast<Eigen::Index>(m);

  // 1. Inactive (core) density and Fock matrix F_I = h + J[D_c] - 0.5 K[D_c] (D_c = 2 C_c C_c^T).
  Eigen::MatrixXd d_core = Eigen::MatrixXd::Zero(n, n);
  if (nc > 0) {
    const auto c_core = c_mat.leftCols(nc);
    d_core.noalias() = 2.0 * c_core * c_core.transpose();
  }
  const auto [jc, kc] = ints.build_jk(d_core);
  const Eigen::MatrixXd f_i_ao = ints.hcore() + jc - 0.5 * kc;
  const double e_core = 0.5 * d_core.cwiseProduct(ints.hcore() + f_i_ao).sum();
  const Eigen::MatrixXd f_i_mo = c_mat.transpose() * f_i_ao * c_mat;

  // 2. Active-space 1e and 2e MO integrals (p u | v w) and active-block (t u | v w).
  const Eigen::MatrixXd h_eff = f_i_mo.block(nc, nc, mi, mi);
  Eigen::MatrixXd g_act_mat;
  std::vector<Eigen::MatrixXd> pu_vw;
  ints.build_active_integrals(c_mat, n_core, m, g_act_mat, pu_vw);

  // 3. Solve exact FCI in active space.
  auto fci = fci_solver.solve(h_eff, g_act_mat, warm_ci, ci_tol);
  const double e_tot = ints.nuclear_repulsion() + e_core + fci.energy;

  // 4. Active density D_A = C_act * rdm1 * C_act^T and active Fock F_A = J[D_A] - 0.5 K[D_A].
  const auto c_act = c_mat.middleCols(nc, mi);
  const Eigen::MatrixXd d_act = c_act * fci.rdm1 * c_act.transpose();
  const auto [ja, ka] = ints.build_jk(d_act);
  const Eigen::MatrixXd f_a_ao = ja - 0.5 * ka;
  const Eigen::MatrixXd f_a_mo = c_mat.transpose() * f_a_ao * c_mat;

  // 5. Auxiliary Q_{p, t} = sum_{u,v,w} rdm2(tu, vw) * (p u | v w).
  Eigen::MatrixXd q_mat = Eigen::MatrixXd::Zero(n, mi);
  for (std::size_t v = 0; v < m; ++v) {
    for (std::size_t w = 0; w < m; ++w) {
      const Eigen::MatrixXd& pu = pu_vw[v * m + w];  // nao x m
      // Build rdm2 slice W_{u, t} = rdm2(t*m + u, v*m + w) (size m x m)
      Eigen::MatrixXd w_ut(mi, mi);
      const auto vw_col = static_cast<Eigen::Index>(v * m + w);
      for (std::size_t t = 0; t < m; ++t)
        for (std::size_t u = 0; u < m; ++u)
          w_ut(static_cast<Eigen::Index>(u), static_cast<Eigen::Index>(t)) =
              fci.rdm2(static_cast<Eigen::Index>(t * m + u), vw_col);
      q_mat.noalias() += pu * w_ut;
    }
  }

  // 6. Generalized Fock matrix F_gen[p, q]:
  //   q in core:   F_gen[p, i] = 2 * (F_I[p, i] + F_A[p, i])
  //   q in active: F_gen[p, t] = (F_I[p, :]_act * rdm1)[p, t] + Q[p, t]
  //   q in virt:   F_gen[p, a] = 0
  Eigen::MatrixXd f_gen = Eigen::MatrixXd::Zero(n, n);
  if (nc > 0) {
    f_gen.leftCols(nc) = 2.0 * (f_i_mo.leftCols(nc) + f_a_mo.leftCols(nc));
  }
  f_gen.middleCols(nc, mi) = f_i_mo.middleCols(nc, mi) * fci.rdm1 + q_mat;

  // 7. Exact CASSCF orbital gradient g_{pq} = 2 * (F_gen[p, q] - F_gen[q, p]) for p < q,
  //    plus positive-definite diagonal orbital Hessian preconditioner.
  const auto np = static_cast<Eigen::Index>(pairs.size());
  Eigen::VectorXd grad(np);
  Eigen::VectorXd h_diag(np);
  const Eigen::MatrixXd f_tot = f_i_mo + f_a_mo;
  for (Eigen::Index k = 0; k < np; ++k) {
    const Eigen::Index p = pairs[static_cast<std::size_t>(k)].p;
    const Eigen::Index q = pairs[static_cast<std::size_t>(k)].q;
    grad[k] = 2.0 * (f_gen(p, q) - f_gen(q, p));
    // Standard Helgaker-Jorgensen-Olsen diagonal orbital Hessian approximation:
    const bool p_core = (p < nc);
    const bool q_act = (q >= nc && q < nc + mi);
    double hd = 1.0;
    if (p_core && !q_act) {
      // core - virtual
      hd = 4.0 * (f_tot(q, q) - f_tot(p, p));
    } else if (p_core && q_act) {
      // core - active
      const double occ_q = fci.rdm1(q - nc, q - nc);
      hd = 2.0 *
           ((2.0 - occ_q) * (f_tot(q, q) - f_tot(p, p)) + std::max(0.0, f_gen(p, p) - f_gen(q, q)));
    } else {
      // active - virtual
      const double occ_p = fci.rdm1(p - nc, p - nc);
      hd = 2.0 * (occ_p * f_i_mo(q, q) - f_gen(p, p));
    }
    h_diag[k] = std::max(0.25, hd);
  }

  return {e_tot,           std::move(fci),   f_i_mo, f_a_mo, std::move(f_gen),
          std::move(grad), std::move(h_diag)};
}

inline Eigen::MatrixXd unpack_kappa(const Eigen::VectorXd& x,
                                    const std::vector<RotationPair>& pairs, Eigen::Index n) {
  Eigen::MatrixXd k = Eigen::MatrixXd::Zero(n, n);
  for (std::size_t i = 0; i < pairs.size(); ++i) {
    const double v = x[static_cast<Eigen::Index>(i)];
    k(pairs[i].p, pairs[i].q) = v;
    k(pairs[i].q, pairs[i].p) = -v;
  }
  return k;
}

/** Single-point CASSCF(n_act_elec, n_act_orb) solver using L-BFGS orbital optimization
 * with diagonal orbital Hessian preconditioning and exact Armijo backtracking line search. */
inline CasscfResult solve_casscf_single(
    const generativeqc::core::System& system, std::size_t n_act_elec, std::size_t n_act_orb,
    const generativeqc::core::System* auxiliary, unsigned max_macro_iter, double energy_tol,
    double grad_tol, const Eigen::MatrixXd* warm_c = nullptr,
    const Eigen::VectorXd* warm_ci_in = nullptr, bool report_progress = false,
    Eigen::VectorXd* out_ci = nullptr, Eigen::MatrixXd* out_c_raw = nullptr) {
  const int n_elec_i = system.electron_count;
  const int spin_excess = static_cast<int>(system.multiplicity) - 1;
  if (n_elec_i <= 0 || spin_excess < 0 || spin_excess > n_elec_i ||
      ((n_elec_i + spin_excess) & 1) != 0)
    throw std::invalid_argument("Invalid electron count and spin multiplicity for CASSCF.");
  const std::size_t n_elec = static_cast<std::size_t>(n_elec_i);
  if (n_act_orb == 0 || n_act_orb > 12)
    throw std::invalid_argument("Browser CASSCF supports 1 to 12 active orbitals.");
  if (n_act_elec > n_elec || n_act_elec > 2 * n_act_orb || ((n_elec - n_act_elec) & 1u) != 0u)
    throw std::invalid_argument(
        "CASSCF active electrons must be <= total electrons, <= 2*active_orbitals, and have the "
        "same parity as total electrons.");
  if (static_cast<std::size_t>(spin_excess) > n_act_elec ||
      ((n_act_elec + static_cast<std::size_t>(spin_excess)) & 1u) != 0u)
    throw std::invalid_argument("CASSCF active electrons cannot form the requested spin state.");

  const std::size_t n_core = (n_elec - n_act_elec) / 2;
  const std::size_t n_act_a = (n_act_elec + static_cast<std::size_t>(spin_excess)) / 2;
  const std::size_t n_act_b = n_act_elec - n_act_a;
  const std::size_t ndet = n_choose_k(n_act_orb, n_act_a) * n_choose_k(n_act_orb, n_act_b);
  if (ndet == 0 || ndet > 40000)
    throw std::invalid_argument(
        "CASSCF active space exceeds browser determinant cap (40,000 determinants; e.g. up to "
        "CAS(8,8) or CAS(10,10) high-spin).");

  CasscfIntegralProvider ints(system, auxiliary);
  const std::size_t nao = ints.nao();
  const auto n = static_cast<Eigen::Index>(nao);
  if (n_core + n_act_orb > nao)
    throw std::invalid_argument("CASSCF core + active orbitals exceed basis size.");

  KnowlesHandyFci fci_solver(n_act_orb, n_act_a, n_act_b, system.multiplicity);
  const auto pairs = build_rotation_pairs(n_core, n_act_orb, nao);

  double rhf_energy = 0.0;
  Eigen::MatrixXd c_mat;
  if (warm_c && warm_c->rows() == n && warm_c->cols() == n) {
    c_mat = reorthonormalize_c(*warm_c, ints.overlap());
  }
  if (c_mat.rows() != n) {
    auto [c0, e0] = initial_hf_orbitals(ints, n_elec, system.multiplicity);
    c_mat = std::move(c0);
    rhf_energy = e0;
  }

  const unsigned max_iter = max_macro_iter > 0 ? max_macro_iter : 80u;
  const double e_tol = energy_tol > 0.0 ? energy_tol : 1e-8;
  const double g_tol = grad_tol > 0.0 ? grad_tol : 5e-5;
  const double ci_tol = std::min(1e-10, 0.01 * e_tol);

  auto state =
      evaluate_cas_state(ints, fci_solver, c_mat, n_core, n_act_orb, pairs, warm_ci_in, ci_tol);
  bool converged = pairs.empty();
  unsigned iter = 0;

  // L-BFGS history in tangent space of orbital rotations.
  constexpr std::size_t kLbfgsMem = 8;
  std::vector<Eigen::VectorXd> s_hist, y_hist;
  std::vector<double> rho_hist;

  for (iter = 0; iter < max_iter && !converged; ++iter) {
    if (report_progress) {
      generativeqc::runtime::web_job_progress::report(
          generativeqc::runtime::web_job_progress::Phase::ScfIteration, iter + 1);
    }
    const double g_rms = std::sqrt(state.grad.squaredNorm() /
                                   static_cast<double>(std::max<std::size_t>(1, pairs.size())));
    if (g_rms < g_tol) {
      converged = true;
      break;
    }

    // Two-loop L-BFGS search direction with exact diagonal orbital Hessian scaling.
    Eigen::VectorXd q = state.grad;
    const std::size_t m_hist = s_hist.size();
    std::vector<double> alpha(m_hist, 0.0);
    for (std::size_t i = m_hist; i-- > 0;) {
      alpha[i] = rho_hist[i] * s_hist[i].dot(q);
      q.noalias() -= alpha[i] * y_hist[i];
    }
    Eigen::VectorXd r = q.cwiseQuotient(state.h_diag);
    for (std::size_t i = 0; i < m_hist; ++i) {
      const double beta = rho_hist[i] * y_hist[i].dot(r);
      r.noalias() += s_hist[i] * (alpha[i] - beta);
    }
    Eigen::VectorXd step = -r;
    if (step.dot(state.grad) >= 0.0) {
      // Fallback to preconditioned steepest descent if curvature was non-positive.
      step = -state.grad.cwiseQuotient(state.h_diag);
      s_hist.clear();
      y_hist.clear();
      rho_hist.clear();
    }

    // Trust-radius cap on maximum single rotation angle (radians).
    const double max_rot = step.cwiseAbs().maxCoeff();
    constexpr double kMaxStep = 0.35;
    if (max_rot > kMaxStep) step *= (kMaxStep / max_rot);

    // Backtracking Armijo line search along exact exponential rotation C * exp(step).
    const double g_dot_d = state.grad.dot(step);
    double scale = 1.0;
    bool accepted = false;
    Eigen::MatrixXd c_next;
    CasEvalState next_state;
    for (int bt = 0; bt < 8; ++bt) {
      const Eigen::VectorXd trial_x = scale * step;
      const Eigen::MatrixXd u = skew_matrix_exp(unpack_kappa(trial_x, pairs, n));
      c_next = c_mat * u;
      next_state = evaluate_cas_state(ints, fci_solver, c_next, n_core, n_act_orb, pairs,
                                      &state.fci.ci, ci_tol);
      if (next_state.energy <= state.energy + 1e-4 * scale * g_dot_d + 1e-12) {
        accepted = true;
        step = trial_x;
        break;
      }
      scale *= 0.5;
    }

    if (!accepted) {
      // Reset L-BFGS and try a tiny steepest-descent step.
      s_hist.clear();
      y_hist.clear();
      rho_hist.clear();
      const Eigen::VectorXd sd = -0.1 * state.grad.cwiseQuotient(state.h_diag);
      const Eigen::MatrixXd u = skew_matrix_exp(unpack_kappa(sd, pairs, n));
      c_next = c_mat * u;
      next_state = evaluate_cas_state(ints, fci_solver, c_next, n_core, n_act_orb, pairs,
                                      &state.fci.ci, ci_tol);
      if (next_state.energy <= state.energy + 1e-11) {
        step = sd;
        accepted = true;
      } else {
        // Line search stalled without reaching the requested gradient tolerance.
        converged = (g_rms < g_tol);
        break;
      }
    }

    const double de = std::abs(next_state.energy - state.energy);
    const double next_g_rms =
        std::sqrt(next_state.grad.squaredNorm() /
                  static_cast<double>(std::max<std::size_t>(1, pairs.size())));

    const Eigen::VectorXd y_vec = next_state.grad - state.grad;
    const double sy = step.dot(y_vec);
    if (sy > 1e-12 * step.norm() * y_vec.norm()) {
      if (s_hist.size() == kLbfgsMem) {
        s_hist.erase(s_hist.begin());
        y_hist.erase(y_hist.begin());
        rho_hist.erase(rho_hist.begin());
      }
      s_hist.push_back(step);
      y_hist.push_back(y_vec);
      rho_hist.push_back(1.0 / sy);
    }

    c_mat = std::move(c_next);
    state = std::move(next_state);
    if (de < e_tol && next_g_rms < g_tol) {
      converged = true;
      ++iter;
      break;
    }
  }

  // Canonicalize core & virtual subspaces by F_I + F_A, and transform active orbitals
  // to Natural Orbitals (eigenvectors of active 1-RDM sorted by descending occupation).
  const auto nc = static_cast<Eigen::Index>(n_core);
  const auto mi = static_cast<Eigen::Index>(n_act_orb);
  const auto n_ca = nc + mi;
  const auto nv = n - n_ca;
  const Eigen::MatrixXd f_tot =
      0.5 * ((state.f_inactive + state.f_active) + (state.f_inactive + state.f_active).transpose());
  Eigen::MatrixXd c_nat = c_mat;
  Eigen::VectorXd orbital_energies = Eigen::VectorXd::Zero(n);

  if (nc > 0) {
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> se(f_tot.topLeftCorner(nc, nc));
    if (se.info() == Eigen::Success) {
      c_nat.leftCols(nc) = c_mat.leftCols(nc) * se.eigenvectors();
      orbital_energies.head(nc) = se.eigenvalues();
    }
  }
  std::vector<double> nat_occ(n_act_orb, 0.0);
  {
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> rdm_eig(state.fci.rdm1);
    if (rdm_eig.info() != Eigen::Success)
      throw std::runtime_error("CASSCF natural orbital diagonalization failed.");
    // Sort natural occupations descending (largest occupation first).
    Eigen::MatrixXd u_desc(mi, mi);
    for (Eigen::Index i = 0; i < mi; ++i) {
      const Eigen::Index src = mi - 1 - i;
      nat_occ[static_cast<std::size_t>(i)] = std::clamp(rdm_eig.eigenvalues()[src], 0.0, 2.0);
      u_desc.col(i) = rdm_eig.eigenvectors().col(src);
    }
    c_nat.middleCols(nc, mi) = c_mat.middleCols(nc, mi) * u_desc;
    const Eigen::MatrixXd f_act_no = u_desc.transpose() * f_tot.block(nc, nc, mi, mi) * u_desc;
    orbital_energies.segment(nc, mi) = f_act_no.diagonal();
  }
  if (nv > 0) {
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> se(f_tot.bottomRightCorner(nv, nv));
    if (se.info() == Eigen::Success) {
      c_nat.rightCols(nv) = c_mat.rightCols(nv) * se.eigenvectors();
      orbital_energies.tail(nv) = se.eigenvalues();
    }
  }

  if (out_ci) *out_ci = state.fci.ci;
  if (out_c_raw) *out_c_raw = c_mat;

  CasscfResult out;
  out.energy = state.energy;
  out.rhf_energy = rhf_energy;
  out.macro_iterations = iter;
  out.orbital_gradient_rms = std::sqrt(state.grad.squaredNorm() /
                                       static_cast<double>(std::max<std::size_t>(1, pairs.size())));
  out.converged = converged;
  out.active_electrons = n_act_elec;
  out.active_orbitals = n_act_orb;
  out.core_orbitals = n_core;
  out.determinants = ndet;
  out.spin_squared = state.fci.spin_squared;
  out.natural_occupations = std::move(nat_occ);
  out.full_occupations.assign(nao, 0.0);
  for (std::size_t i = 0; i < n_core; ++i) out.full_occupations[i] = 2.0;
  for (std::size_t i = 0; i < n_act_orb; ++i)
    out.full_occupations[n_core + i] = out.natural_occupations[i];
  out.orbitals.values.assign(orbital_energies.data(),
                             orbital_energies.data() + orbital_energies.size());
  out.orbitals.vectors = to_std_rm(c_nat);
  return out;
}

}  // namespace detail

/** Evaluate CASSCF(n_act_elec, n_act_orb) energy, active natural orbital occupations,
 * natural orbitals (for 3D WebGL2 isosurface visualization), and optional warm-started
 * central finite-difference forces for equilibrium geometry optimization. */
inline CasscfResult evaluate_casscf(const generativeqc::core::System& system,
                                    std::size_t n_act_elec, std::size_t n_act_orb,
                                    const generativeqc::core::System* auxiliary,
                                    bool compute_forces, unsigned max_iter = 0,
                                    double energy_tol = 0.0, double grad_tol = 0.0,
                                    bool report_progress = true) {
  const double e_tol = compute_forces ? std::min(energy_tol > 0.0 ? energy_tol : 1e-10, 1e-10)
                                      : (energy_tol > 0.0 ? energy_tol : 1e-8);
  const double g_tol = compute_forces ? std::min(grad_tol > 0.0 ? grad_tol : 1e-5, 1e-5)
                                      : (grad_tol > 0.0 ? grad_tol : 5e-5);
  Eigen::VectorXd ci_ref;
  Eigen::MatrixXd c_raw_ref;
  auto res =
      detail::solve_casscf_single(system, n_act_elec, n_act_orb, auxiliary, max_iter, e_tol, g_tol,
                                  nullptr, nullptr, report_progress, &ci_ref, &c_raw_ref);
  if (!compute_forces || !res.converged) return res;

  const std::size_t natom = system.atoms.size();
  res.forces.assign(3 * natom, 0.0);
  if (natom <= 1) return res;

  constexpr double step = 1e-3;  // Bohr: clean FD step for CASSCF macro-convergence.

  // Exact diatomic reduction: by translational and rotational invariance, a 2-atom
  // system has forces strictly along the internuclear axis (F_1 = -F_0 = -dE/dR * u),
  // requiring only 2 warm-started displaced evaluations instead of 12 (6x faster).
  if (natom == 2) {
    const double dx = system.atoms[1].position[0] - system.atoms[0].position[0];
    const double dy = system.atoms[1].position[1] - system.atoms[0].position[1];
    const double dz = system.atoms[1].position[2] - system.atoms[0].position[2];
    const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (r > 1e-10) {
      const double ux = dx / r, uy = dy / r, uz = dz / r;
      double e_pm[2]{0.0, 0.0};
      std::atomic<bool> disp_failed{false};
      auto eval_bond = [&](std::size_t idx) {
        const double delta = (idx == 0) ? step : -step;
        auto moved = system;
        moved.atoms[1].position[0] += delta * ux;
        moved.atoms[1].position[1] += delta * uy;
        moved.atoms[1].position[2] += delta * uz;
        std::optional<generativeqc::core::System> moved_aux;
        if (auxiliary) {
          moved_aux = *auxiliary;
          moved_aux->atoms[1].position[0] += delta * ux;
          moved_aux->atoms[1].position[1] += delta * uy;
          moved_aux->atoms[1].position[2] += delta * uz;
        }
        const auto d_res = detail::solve_casscf_single(
            moved, n_act_elec, n_act_orb, moved_aux ? &(*moved_aux) : nullptr, max_iter, e_tol,
            g_tol, &c_raw_ref, &ci_ref, false, nullptr, nullptr);
        if (!d_res.converged) {
          disp_failed.store(true, std::memory_order_relaxed);
          return;
        }
        e_pm[idx] = d_res.energy;
      };
      const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(2);
      if (nthreads <= 1U) {
        eval_bond(0);
        eval_bond(1);
      } else {
        generativeqc::runtime::web_threads::run_parallel(
            nthreads, [&](unsigned tid, unsigned workers) {
              for (std::size_t idx = tid; idx < 2; idx += workers) eval_bond(idx);
            });
      }
      if (disp_failed.load(std::memory_order_relaxed)) {
        throw std::runtime_error(
            "CASSCF finite-difference force evaluation failed: displaced solve did not converge.");
      }
      const double f_bond = -(e_pm[0] - e_pm[1]) / (2.0 * step);
      res.forces[3] = f_bond * ux;
      res.forces[4] = f_bond * uy;
      res.forces[5] = f_bond * uz;
      res.forces[0] = -res.forces[3];
      res.forces[1] = -res.forces[4];
      res.forces[2] = -res.forces[5];
      return res;
    }
  }

  // General polyatomic molecules: evaluate forces on atoms 1..(natom-1) and recover
  // atom 0 via exact translational invariance (F_0 = -sum_{a>=1} F_a), saving 6 evals.
  const std::size_t active_coords = 3 * (natom - 1);
  const std::size_t total_disp = 2 * active_coords;
  std::vector<double> energies(total_disp, 0.0);
  std::atomic<bool> disp_failed{false};

  auto eval_disp = [&](std::size_t task) {
    const std::size_t coord = 3 + (task / 2);  // skip atom 0
    const double delta = (task % 2 == 0) ? step : -step;
    auto moved = system;
    moved.atoms[coord / 3].position[coord % 3] += delta;
    std::optional<generativeqc::core::System> moved_aux;
    if (auxiliary) {
      moved_aux = *auxiliary;
      moved_aux->atoms[coord / 3].position[coord % 3] += delta;
    }
    const auto d_res = detail::solve_casscf_single(
        moved, n_act_elec, n_act_orb, moved_aux ? &(*moved_aux) : nullptr, max_iter, e_tol, g_tol,
        &c_raw_ref, &ci_ref, false, nullptr, nullptr);
    if (!d_res.converged) {
      disp_failed.store(true, std::memory_order_relaxed);
      return;
    }
    energies[task] = d_res.energy;
  };

  const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(total_disp);
  if (nthreads <= 1U) {
    for (std::size_t task = 0; task < total_disp; ++task) eval_disp(task);
  } else {
    generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned workers) {
      for (std::size_t task = tid; task < total_disp; task += workers) eval_disp(task);
    });
  }
  if (disp_failed.load(std::memory_order_relaxed)) {
    throw std::runtime_error(
        "CASSCF finite-difference force evaluation failed: displaced solve did not converge.");
  }

  double sum_f[3]{0.0, 0.0, 0.0};
  for (std::size_t c = 0; c < active_coords; ++c) {
    const double fc = -(energies[2 * c] - energies[2 * c + 1]) / (2.0 * step);
    res.forces[3 + c] = fc;
    sum_f[c % 3] += fc;
  }
  for (int k = 0; k < 3; ++k) res.forces[k] = -sum_f[k];
  return res;
}

}  // namespace web_casscf
