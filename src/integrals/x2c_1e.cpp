#include "integrals/x2c_1e.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"

namespace generativeqc::integrals {
namespace {

std::vector<double> matmul(const std::vector<double>& a, std::size_t m, std::size_t k,
                           const std::vector<double>& b, std::size_t n,
                           const tensor::CpuLinalgPlan& plan, bool trans_a = false,
                           bool trans_b = false) {
  std::vector<double> out(m * n, 0.0);
  if (m == 0 || n == 0 || k == 0) {
    return out;
  }
  tensor::cpu_gemm(trans_a ? 'T' : 'N', trans_b ? 'T' : 'N', m, n, k, a.data(), b.data(),
                   out.data(), 1.0, 0.0, plan);
  return out;
}

std::vector<double> symmetrize(std::vector<double> mat, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i + 1; j < n; ++j) {
      const double sym = 0.5 * (mat[i * n + j] + mat[j * n + i]);
      mat[i * n + j] = sym;
      mat[j * n + i] = sym;
    }
  }
  return mat;
}

// Invert a square matrix `a` [n, n] using partial-pivoted Gauss-Jordan elimination.
std::vector<double> invert_square(std::vector<double> a, std::size_t n) {
  std::vector<double> inv(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    inv[i * n + i] = 1.0;
  }
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t pivot = col;
    double best = std::abs(a[col * n + col]);
    for (std::size_t row = col + 1; row < n; ++row) {
      const double cand = std::abs(a[row * n + col]);
      if (cand > best) {
        best = cand;
        pivot = row;
      }
    }
    if (!std::isfinite(best) || best < 1.0e-14) {
      throw std::runtime_error("singular matrix encountered in X2C-1e decoupling");
    }
    if (pivot != col) {
      for (std::size_t j = 0; j < n; ++j) {
        std::swap(a[col * n + j], a[pivot * n + j]);
        std::swap(inv[col * n + j], inv[pivot * n + j]);
      }
    }
    const double inv_diag = 1.0 / a[col * n + col];
    for (std::size_t j = 0; j < n; ++j) {
      a[col * n + j] *= inv_diag;
      inv[col * n + j] *= inv_diag;
    }
    for (std::size_t row = 0; row < n; ++row) {
      if (row == col) continue;
      const double factor = a[row * n + col];
      if (factor == 0.0) continue;
      for (std::size_t j = 0; j < n; ++j) {
        a[row * n + j] -= factor * a[col * n + j];
        inv[row * n + j] -= factor * inv[col * n + j];
      }
    }
  }
  return inv;
}

struct SymEigPower {
  std::size_t n{0};
  std::vector<double> values;
  std::vector<double> vectors;  // columns are eigenvectors: U[row, col]
};

SymEigPower eigendecompose_spd(const std::vector<double>& mat, std::size_t n, double threshold,
                               const tensor::CpuLinalgPlan& plan, const char* label) {
  auto eig = tensor::cpu_symmetric_eigen(symmetrize(mat, n), n, plan);
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(eig.values[i]) || eig.values[i] <= threshold) {
      throw std::runtime_error(std::string("X2C-1e SPD eigendecomposition failed for ") + label +
                               ": min eigenvalue=" + std::to_string(eig.values[i]));
    }
  }
  return SymEigPower{n, std::move(eig.values), std::move(eig.vectors)};
}

std::vector<double> sym_power(const SymEigPower& e, double power,
                              const tensor::CpuLinalgPlan& plan) {
  const std::size_t n = e.n;
  std::vector<double> scaled(n * n, 0.0);
  for (std::size_t row = 0; row < n; ++row) {
    for (std::size_t col = 0; col < n; ++col) {
      scaled[row * n + col] = e.vectors[row * n + col] * std::pow(e.values[col], power);
    }
  }
  return matmul(scaled, n, n, e.vectors, n, plan, false, true);
}

// Exact cancellation-free Daleckii-Krein directional derivative d(M^p) for p = +1/2 or -1/2:
//   p = +1/2: (sqrt(l_i) - sqrt(l_j)) / (l_i - l_j) = 1 / (sqrt(l_i) + sqrt(l_j))
//   p = -1/2: (l_i^{-1/2} - l_j^{-1/2}) / (l_i - l_j) = -1 /
//   (sqrt(l_i)*sqrt(l_j)*(sqrt(l_i)+sqrt(l_j)))
// Eliminates catastrophic cancellation when eigenvalues cluster near 1 (as in X2C A = I +
// O(1/c^2)).
std::vector<double> sym_power_derivative(const SymEigPower& e, double power,
                                         const std::vector<double>& dmat,
                                         const tensor::CpuLinalgPlan& plan) {
  const std::size_t n = e.n;
  const auto tmp = matmul(e.vectors, n, n, dmat, n, plan, true, false);
  auto in_eig = matmul(tmp, n, n, e.vectors, n, plan, false, false);
  std::vector<double> sqrts(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    sqrts[i] = std::sqrt(e.values[i]);
  }
  for (std::size_t i = 0; i < n; ++i) {
    const double si = sqrts[i];
    for (std::size_t j = 0; j < n; ++j) {
      const double sj = sqrts[j];
      double factor = 0.0;
      if (power == 0.5) {
        factor = 1.0 / (si + sj);
      } else if (power == -0.5) {
        factor = -1.0 / (si * sj * (si + sj));
      } else {
        const double li = e.values[i], lj = e.values[j], diff = li - lj;
        factor = (std::abs(diff) > 1.0e-12 * std::max(li, lj))
                     ? ((std::pow(li, power) - std::pow(lj, power)) / diff)
                     : (power * std::pow(0.5 * (li + lj), power - 1.0));
      }
      in_eig[i * n + j] *= factor;
    }
  }
  const auto left = matmul(e.vectors, n, n, in_eig, n, plan, false, false);
  return matmul(left, n, n, e.vectors, n, plan, false, true);
}

struct DiracDecoupling {
  std::size_t n{0};
  std::vector<double> x_mat;       // [n, n]
  std::vector<double> r_mat;       // [n, n]
  std::vector<double> h_x2c;       // [n, n]
  std::vector<double> l_mat;       // [n, n]
  std::vector<double> cl_pos;      // [n, n]
  std::vector<double> cl_pos_inv;  // [n, n]
  std::vector<double> cl_neg;      // [n, n]
  std::vector<double> cs_neg;      // [n, n]
  std::vector<double> cs_pos;      // [n, n]
  std::vector<double> eval_neg;    // [n]
  std::vector<double> eval_pos;    // [n]
  std::vector<double> s_tilde;     // [n, n]
  std::vector<double> s_inv_sqrt;  // [n, n]
  std::vector<double> s_sqrt;      // [n, n]
  std::vector<double> a_inv_sqrt;  // [n, n]
  SymEigPower s_eig;
  SymEigPower a_eig;
};

DiracDecoupling solve_spinfree_x2c_block(std::size_t n, const std::vector<double>& s_mat,
                                         const std::vector<double>& t_mat,
                                         const std::vector<double>& v_mat,
                                         const std::vector<double>& w_mat, double c_light,
                                         double threshold, const tensor::CpuLinalgPlan& plan) {
  const double inv_2c2 = 0.5 / (c_light * c_light);
  const double inv_4c2 = 0.25 / (c_light * c_light);

  DiracDecoupling d;
  d.n = n;
  d.s_eig = eigendecompose_spd(s_mat, n, threshold, plan, "overlap S");
  d.s_inv_sqrt = sym_power(d.s_eig, -0.5, plan);
  d.s_sqrt = sym_power(d.s_eig, 0.5, plan);

  std::vector<double> small_metric(n * n, 0.0);
  for (std::size_t i = 0; i < n * n; ++i) {
    small_metric[i] = inv_2c2 * t_mat[i];
  }
  const auto ms_eig = eigendecompose_spd(small_metric, n, threshold * inv_2c2, plan,
                                         "small-component metric T/2c^2");
  const auto ms_inv_sqrt = sym_power(ms_eig, -0.5, plan);

  // Build orthonormalized 2n x 2n modified Dirac matrix:
  // H_LL = S^{-1/2} V S^{-1/2}
  // H_LS = S^{-1/2} T M_S^{-1/2}
  // H_SS = M_S^{-1/2} (W/(4c^2) - T) M_S^{-1/2}
  const auto h_ll = matmul(d.s_inv_sqrt, n, n, matmul(v_mat, n, n, d.s_inv_sqrt, n, plan), n, plan);
  const auto h_ls = matmul(d.s_inv_sqrt, n, n, matmul(t_mat, n, n, ms_inv_sqrt, n, plan), n, plan);
  std::vector<double> ss_raw(n * n, 0.0);
  for (std::size_t i = 0; i < n * n; ++i) {
    ss_raw[i] = inv_4c2 * w_mat[i] - t_mat[i];
  }
  const auto h_ss = matmul(ms_inv_sqrt, n, n, matmul(ss_raw, n, n, ms_inv_sqrt, n, plan), n, plan);

  const std::size_t dim2 = 2 * n;
  std::vector<double> h_dirac(dim2 * dim2, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      h_dirac[i * dim2 + j] = h_ll[i * n + j];
      h_dirac[i * dim2 + (n + j)] = h_ls[i * n + j];
      h_dirac[(n + i) * dim2 + j] = h_ls[j * n + i];
      h_dirac[(n + i) * dim2 + (n + j)] = h_ss[i * n + j];
    }
  }
  h_dirac = symmetrize(std::move(h_dirac), dim2);

  const auto eig = tensor::cpu_symmetric_eigen(std::move(h_dirac), dim2, plan);
  d.eval_neg.assign(eig.values.begin(), eig.values.begin() + static_cast<std::ptrdiff_t>(n));
  d.eval_pos.assign(eig.values.begin() + static_cast<std::ptrdiff_t>(n), eig.values.end());

  std::vector<double> ul_neg(n * n, 0.0), us_neg(n * n, 0.0);
  std::vector<double> ul_pos(n * n, 0.0), us_pos(n * n, 0.0);
  for (std::size_t row = 0; row < n; ++row) {
    for (std::size_t col = 0; col < n; ++col) {
      ul_neg[row * n + col] = eig.vectors[row * dim2 + col];
      us_neg[row * n + col] = eig.vectors[(n + row) * dim2 + col];
      ul_pos[row * n + col] = eig.vectors[row * dim2 + (n + col)];
      us_pos[row * n + col] = eig.vectors[(n + row) * dim2 + (n + col)];
    }
  }
  d.cl_neg = matmul(d.s_inv_sqrt, n, n, ul_neg, n, plan);
  d.cs_neg = matmul(ms_inv_sqrt, n, n, us_neg, n, plan);
  d.cl_pos = matmul(d.s_inv_sqrt, n, n, ul_pos, n, plan);
  d.cs_pos = matmul(ms_inv_sqrt, n, n, us_pos, n, plan);
  d.cl_pos_inv = invert_square(d.cl_pos, n);
  d.x_mat = matmul(d.cs_pos, n, n, d.cl_pos_inv, n, plan);

  // S_tilde = S + (1 / 2c^2) X^T T X.
  const auto tx = matmul(t_mat, n, n, d.x_mat, n, plan);
  const auto xtx = matmul(d.x_mat, n, n, tx, n, plan, true, false);
  d.s_tilde.resize(n * n);
  for (std::size_t i = 0; i < n * n; ++i) {
    d.s_tilde[i] = s_mat[i] + inv_2c2 * xtx[i];
  }
  d.s_tilde = symmetrize(std::move(d.s_tilde), n);

  const auto a_mat =
      matmul(d.s_inv_sqrt, n, n, matmul(d.s_tilde, n, n, d.s_inv_sqrt, n, plan), n, plan);
  d.a_eig = eigendecompose_spd(a_mat, n, threshold, plan, "X2C renormalization matrix A");
  d.a_inv_sqrt = sym_power(d.a_eig, -0.5, plan);
  d.r_mat = matmul(d.s_inv_sqrt, n, n, matmul(d.a_inv_sqrt, n, n, d.s_sqrt, n, plan), n, plan);

  // L = V + T X + X^T T - X^T T X + (1 / 4c^2) X^T W X.
  const auto xwx =
      matmul(d.x_mat, n, n, matmul(w_mat, n, n, d.x_mat, n, plan), n, plan, true, false);
  d.l_mat.resize(n * n);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      d.l_mat[i * n + j] = v_mat[i * n + j] + tx[i * n + j] + tx[j * n + i] - xtx[i * n + j] +
                           inv_4c2 * xwx[i * n + j];
    }
  }
  d.l_mat = symmetrize(std::move(d.l_mat), n);
  d.h_x2c = symmetrize(
      matmul(d.r_mat, n, n, matmul(d.l_mat, n, n, d.r_mat, n, plan), n, plan, true, false), n);
  return d;
}

struct DecontractedBasis {
  core::System system;
  std::size_t n_contracted{0};
  std::size_t n_uncontracted{0};
  /** Contraction matrix C [n_uncontracted, n_contracted]: phi_contr = sum_p C[p, mu] chi_p. */
  std::vector<double> contr_matrix;
  /** Uncontracted AO range [begin, end) owned by each atom index. */
  std::vector<std::pair<std::size_t, std::size_t>> atom_ao_ranges;
};

std::size_t shell_ao_count_for(unsigned l, core::BasisRepresentation rep) {
  if (rep == GENERATIVEQC_BASIS_SPHERICAL && l >= 2) {
    return 2 * static_cast<std::size_t>(l) + 1;
  }
  return (static_cast<std::size_t>(l) + 1) * (static_cast<std::size_t>(l) + 2) / 2;
}

DecontractedBasis build_decontracted_basis(const core::System& system, bool uncontract,
                                           bool keep_ecp_contracted) {
  DecontractedBasis out;
  out.n_contracted = molecule::ao_count(system);
  out.system = system;
  out.system.ecp_terms.clear();

  if (!uncontract) {
    out.n_uncontracted = out.n_contracted;
    out.contr_matrix.assign(out.n_uncontracted * out.n_contracted, 0.0);
    for (std::size_t i = 0; i < out.n_contracted; ++i) {
      out.contr_matrix[i * out.n_contracted + i] = 1.0;
    }
    out.atom_ao_ranges.assign(system.atoms.size(), {0, 0});
    // Record per-atom AO blocks (requires contiguous atom ordering for DLU; if non-contiguous,
    // DLU maps directly by shell atom_index below).
    return out;
  }

  // Precompute public AO offsets for each input shell so contracted ECP shells and decontracted
  // all-electron shells both map cleanly into `contr_matrix` regardless of input shell ordering.
  std::vector<std::size_t> public_shell_offsets(system.shells.size(), 0);
  {
    std::size_t contr_cursor = 0;
    for (std::size_t s_idx = 0; s_idx < system.shells.size(); ++s_idx) {
      public_shell_offsets[s_idx] = contr_cursor;
      contr_cursor +=
          shell_ao_count_for(system.shells[s_idx].angular_momentum, system.basis_representation);
    }
  }

  // Group and deduplicate primitive exponents per (atom_index, angular_momentum) on all-electron
  // atoms; in DLU modes (`keep_ecp_contracted == true`), scalar-ECP atoms stay contracted
  // identically (1-to-1 identity block in contraction) because ECP centers are nonrelativistic
  // (`X_A = I, X_W,A = 0`) and must not inject decontracted pseudopotential primitives into the
  // molecular overlap inverse S^{-1/2} inside `DluMolecularR` renormalization (#3602 §3b).
  struct UniquePrimShell {
    unsigned atom_index{0};
    unsigned l{0};
    double exponent{0.0};
    double radial_norm{1.0};
    std::size_t ao_offset{0};
    std::size_t n_ao{0};
  };
  struct IdentityContractedEntry {
    std::size_t work_ao_offset{0};
    std::size_t public_ao_offset{0};
    std::size_t n_ao{0};
  };

  std::vector<UniquePrimShell> unique_shells;
  std::vector<std::vector<std::pair<std::size_t, double>>> shell_to_unique(system.shells.size());
  std::vector<IdentityContractedEntry> identity_entries;

  out.system.shells.clear();
  out.atom_ao_ranges.assign(system.atoms.size(), {0, 0});
  std::size_t ao_cursor = 0;

  // Assemble atom-by-atom so every atom owns a contiguous AO block in the working basis.
  for (std::size_t atom_idx = 0; atom_idx < system.atoms.size(); ++atom_idx) {
    const std::size_t begin = ao_cursor;
    const bool keep_contracted = keep_ecp_contracted && system.atoms[atom_idx].ecp_core > 0;
    if (keep_contracted) {
      for (std::size_t s_idx = 0; s_idx < system.shells.size(); ++s_idx) {
        const auto& shell = system.shells[s_idx];
        if (shell.atom_index != atom_idx) continue;
        const std::size_t n_ao =
            shell_ao_count_for(shell.angular_momentum, system.basis_representation);
        out.system.shells.push_back(shell);
        identity_entries.push_back(
            IdentityContractedEntry{ao_cursor, public_shell_offsets[s_idx], n_ao});
        ao_cursor += n_ao;
      }
      out.atom_ao_ranges[atom_idx] = {begin, ao_cursor};
      continue;
    }

    const std::size_t atom_unique_start = unique_shells.size();
    for (std::size_t s_idx = 0; s_idx < system.shells.size(); ++s_idx) {
      const auto& shell = system.shells[s_idx];
      if (shell.atom_index != atom_idx) continue;
      for (const auto& prim : shell.primitives) {
        std::size_t found = unique_shells.size();
        for (std::size_t u = atom_unique_start; u < unique_shells.size(); ++u) {
          if (unique_shells[u].atom_index == shell.atom_index &&
              unique_shells[u].l == shell.angular_momentum &&
              unique_shells[u].exponent == prim.exponent) {
            found = u;
            break;
          }
        }
        if (found == unique_shells.size()) {
          const double radial_norm =
              molecule::radial_primitive_normalization(prim.exponent, shell.angular_momentum);
          unique_shells.push_back(UniquePrimShell{
              shell.atom_index, shell.angular_momentum, prim.exponent, radial_norm, 0,
              shell_ao_count_for(shell.angular_momentum, system.basis_representation)});
        }
        shell_to_unique[s_idx].push_back({found, prim.coefficient});
      }
    }
    for (std::size_t u = atom_unique_start; u < unique_shells.size(); ++u) {
      auto& us = unique_shells[u];
      us.ao_offset = ao_cursor;
      ao_cursor += us.n_ao;
      // Preserve public primitive radial normalization on the working primitive so high-l
      // steep primitives maintain O(1) self-overlap rather than failing the SPD overlap cutoff.
      out.system.shells.push_back(
          core::Shell{us.atom_index, us.l, {{us.exponent, us.radial_norm}}});
    }
    out.atom_ao_ranges[atom_idx] = {begin, ao_cursor};
  }

  out.n_uncontracted = ao_cursor;
  out.contr_matrix.assign(out.n_uncontracted * out.n_contracted, 0.0);

  for (const auto& id : identity_entries) {
    for (std::size_t comp = 0; comp < id.n_ao; ++comp) {
      out.contr_matrix[(id.work_ao_offset + comp) * out.n_contracted +
                       (id.public_ao_offset + comp)] = 1.0;
    }
  }
  for (std::size_t s_idx = 0; s_idx < system.shells.size(); ++s_idx) {
    if (shell_to_unique[s_idx].empty()) continue;
    const std::size_t n_ao =
        shell_ao_count_for(system.shells[s_idx].angular_momentum, system.basis_representation);
    const std::size_t contr_offset = public_shell_offsets[s_idx];
    for (const auto& [u_idx, coeff] : shell_to_unique[s_idx]) {
      const std::size_t u_off = unique_shells[u_idx].ao_offset;
      const double scaled_coeff = coeff / unique_shells[u_idx].radial_norm;
      for (std::size_t comp = 0; comp < n_ao; ++comp) {
        out.contr_matrix[(u_off + comp) * out.n_contracted + (contr_offset + comp)] += scaled_coeff;
      }
    }
  }
  return out;
}

// Compute atom AO index list for each atom in a system (handles arbitrary shell ordering).
std::vector<std::vector<std::size_t>> collect_atom_ao_indices(const core::System& system) {
  std::vector<std::vector<std::size_t>> per_atom(system.atoms.size());
  std::size_t cursor = 0;
  for (const auto& shell : system.shells) {
    const std::size_t n_ao =
        shell_ao_count_for(shell.angular_momentum, system.basis_representation);
    for (std::size_t comp = 0; comp < n_ao; ++comp) {
      per_atom[shell.atom_index].push_back(cursor + comp);
    }
    cursor += n_ao;
  }
  return per_atom;
}

}  // namespace

X2c1eState build_x2c_1e_state(const core::System& system, bool include_derivatives,
                              const X2c1eOptions& options) {
  if (system.atoms.empty() || system.shells.empty()) {
    throw std::invalid_argument("X2C-1e requires non-empty atoms and basis shells");
  }
  if (!std::isfinite(options.speed_of_light) || options.speed_of_light <= 0.0) {
    throw std::invalid_argument("X2C-1e requires finite positive speed_of_light");
  }
  if (!std::isfinite(options.eigenvalue_threshold) || options.eigenvalue_threshold < 0.0) {
    throw std::invalid_argument("X2C-1e requires finite non-negative eigenvalue_threshold");
  }

  const bool has_any_ecp = !system.ecp_terms.empty() ||
                           std::any_of(system.atoms.begin(), system.atoms.end(),
                                       [](const core::Atom& atom) { return atom.ecp_core > 0; });
  const bool is_dlu = (options.variant == X2c1eVariant::DluLocalR ||
                       options.variant == X2c1eVariant::DluMolecularR);
  if (options.variant == X2c1eVariant::FullX2c1e && has_any_ecp) {
    throw std::invalid_argument(
        "X2c1eVariant::FullX2c1e cannot be used on mixed all-electron/ECP systems because "
        "full molecular Dirac decoupling double-counts scalar relativity on ECP centers; "
        "select X2c1eVariant::DluLocalR or X2c1eVariant::DluMolecularR instead");
  }

  // In either DLU mode, if every basis shell belongs to a scalar-ECP atom, all atomic decoupling
  // blocks are exact nonrelativistic identities (X_A = I, X_W,A = 0, S_nesc = S, R = I), so no
  // p·V·p or working-basis decoupling build is needed.
  const bool dlu_all_scalar_ecp =
      is_dlu &&
      std::all_of(system.shells.begin(), system.shells.end(), [&](const core::Shell& shell) {
        return shell.atom_index < system.atoms.size() &&
               system.atoms[shell.atom_index].ecp_core > 0;
      });

  // Omit W and dW from the public basis when decoupling runs in the uncontracted working basis
  // or when DLU reduces directly to the scalar-ECP nonrelativistic Hamiltonian.
  const auto rel_public = build_relativistic_one_electron_integrals(
      system, include_derivatives, /*include_pvp=*/(!options.uncontract && !dlu_all_scalar_ecp));
  const std::size_t n_pub = rel_public.nbf;
  const std::size_t n_pub_sq = n_pub * n_pub;
  const std::size_t ncoord = rel_public.ncoord;

  X2c1eState state;
  state.nbf = n_pub;
  state.ncoord = ncoord;
  state.variant = options.variant;
  state.uncontracted = options.uncontract;
  state.speed_of_light = options.speed_of_light;
  state.nuclear_repulsion = rel_public.nuclear_repulsion;
  state.nuclear_repulsion_derivative = rel_public.nuclear_repulsion_derivative;
  state.overlap = rel_public.overlap;
  state.overlap_derivative = rel_public.overlap_derivative;

  state.hcore_nonrel.resize(n_pub_sq);
  for (std::size_t i = 0; i < n_pub_sq; ++i) {
    state.hcore_nonrel[i] = rel_public.kinetic[i] + rel_public.nuclear[i] +
                            (rel_public.ecp.empty() ? 0.0 : rel_public.ecp[i]);
  }
  if (include_derivatives) {
    state.hcore_nonrel_derivative.resize(ncoord * n_pub_sq);
    for (std::size_t i = 0; i < ncoord * n_pub_sq; ++i) {
      state.hcore_nonrel_derivative[i] =
          rel_public.kinetic_derivative[i] + rel_public.nuclear_derivative[i] +
          (rel_public.ecp_derivative.empty() ? 0.0 : rel_public.ecp_derivative[i]);
    }
  }

  if (dlu_all_scalar_ecp) {
    state.nbf_decoupled = n_pub;
    state.hcore_x2c = state.hcore_nonrel;
    if (include_derivatives) {
      state.hcore_x2c_derivative = state.hcore_nonrel_derivative;
    }
    return state;
  }

  // Build the working (uncontracted or contracted) basis for decoupling; DLU modes retain
  // scalar-ECP atoms in their contracted basis (#3602 §3b).
  const auto work =
      build_decontracted_basis(system, options.uncontract, /*keep_ecp_contracted=*/is_dlu);
  const std::size_t n_u = work.n_uncontracted;
  const std::size_t n_u_sq = n_u * n_u;
  state.nbf_decoupled = n_u;

  const auto rel_u = options.uncontract
                         ? build_relativistic_one_electron_integrals(
                               work.system, include_derivatives, /*include_pvp=*/true)
                         : rel_public;

  const double c = options.speed_of_light;
  const double inv_2c2 = 0.5 / (c * c);
  const double inv_4c2 = 0.25 / (c * c);

  std::vector<double> h_u(n_u_sq, 0.0);
  std::vector<double> dh_u(include_derivatives ? ncoord * n_u_sq : 0, 0.0);

  if (is_dlu) {
    // Atomic-block DLU-X2C-1e: assemble block-diagonal X = (+) X_A (and local R = (+) R_A for
    // DluLocalR) from isolated all-electron atoms. Scalar-ECP atoms stay in the exact
    // nonrelativistic X2C limit (X_A = I_A, R_A = I_A, X_W,A = 0, dX_A = 0).
    std::vector<double> x_mol(n_u_sq, 0.0);
    std::vector<double> x_w_mol(n_u_sq, 0.0);
    std::vector<double> r_local_mol(n_u_sq, 0.0);
    for (std::size_t i = 0; i < n_u; ++i) {
      x_mol[i * n_u + i] = 1.0;
      r_local_mol[i * n_u + i] = 1.0;
    }

    const auto atom_aos = collect_atom_ao_indices(work.system);
    for (std::size_t atom_idx = 0; atom_idx < work.system.atoms.size(); ++atom_idx) {
      const auto& ao_list = atom_aos[atom_idx];
      if (ao_list.empty()) continue;
      if (work.system.atoms[atom_idx].ecp_core > 0) {
        continue;
      }
      core::System atom_sys;
      atom_sys.atoms.push_back(
          core::Atom{work.system.atoms[atom_idx].atomic_number, {0.0, 0.0, 0.0}, 0});
      atom_sys.basis_representation = work.system.basis_representation;
      for (const auto& shell : work.system.shells) {
        if (shell.atom_index == atom_idx) {
          atom_sys.shells.push_back(core::Shell{0, shell.angular_momentum, shell.primitives});
        }
      }
      const auto atom_rel = build_relativistic_one_electron_integrals(atom_sys, false);
      const std::size_t na = atom_rel.nbf;
      const auto dec = solve_spinfree_x2c_block(na, atom_rel.overlap, atom_rel.kinetic,
                                                atom_rel.nuclear, atom_rel.pvp, c,
                                                options.eigenvalue_threshold, options.linalg_plan);
      for (std::size_t i = 0; i < na; ++i) {
        for (std::size_t j = 0; j < na; ++j) {
          x_mol[ao_list[i] * n_u + ao_list[j]] = dec.x_mat[i * na + j];
          x_w_mol[ao_list[i] * n_u + ao_list[j]] = dec.x_mat[i * na + j];
          r_local_mol[ao_list[i] * n_u + ao_list[j]] = dec.r_mat[i * na + j];
        }
      }
    }

    auto eval_h_nesc = [&](const std::vector<double>& t_m, const std::vector<double>& v_m,
                           const std::vector<double>& w_m) {
      // H_nesc = V + T X + X^T T - X^T T X + (1/4c^2) X_W^T W X_W
      //        = V + T - dX^T T dX + (1/4c^2) X_W^T W X_W (where dX = X - I).
      const auto tx = matmul(t_m, n_u, n_u, x_mol, n_u, options.linalg_plan);
      const auto xtx = matmul(x_mol, n_u, n_u, tx, n_u, options.linalg_plan, true, false);
      const auto xwx =
          matmul(x_w_mol, n_u, n_u, matmul(w_m, n_u, n_u, x_w_mol, n_u, options.linalg_plan), n_u,
                 options.linalg_plan, true, false);
      std::vector<double> l_m(n_u_sq, 0.0);
      for (std::size_t i = 0; i < n_u; ++i) {
        for (std::size_t j = 0; j < n_u; ++j) {
          l_m[i * n_u + j] = v_m[i * n_u + j] + tx[i * n_u + j] + tx[j * n_u + i] -
                             xtx[i * n_u + j] + inv_4c2 * xwx[i * n_u + j];
        }
      }
      return symmetrize(std::move(l_m), n_u);
    };

    if (options.variant == X2c1eVariant::DluLocalR) {
      auto eval_dlu_local = [&](const std::vector<double>& t_m, const std::vector<double>& v_m,
                                const std::vector<double>& w_m) {
        const auto l_m = eval_h_nesc(t_m, v_m, w_m);
        return symmetrize(matmul(r_local_mol, n_u, n_u,
                                 matmul(l_m, n_u, n_u, r_local_mol, n_u, options.linalg_plan), n_u,
                                 options.linalg_plan, true, false),
                          n_u);
      };
      h_u = eval_dlu_local(rel_u.kinetic, rel_u.nuclear, rel_u.pvp);
      if (include_derivatives) {
        // Because atomic DLU blocks (X_A, R_A) satisfy dX/dR = 0 and dR/dR = 0,
        // the exact analytic derivative is simply R_local^T (dH_nesc/dR) R_local.
        for (std::size_t coord = 0; coord < ncoord; ++coord) {
          const std::size_t off = coord * n_u_sq;
          std::vector<double> dt(
              rel_u.kinetic_derivative.begin() + static_cast<std::ptrdiff_t>(off),
              rel_u.kinetic_derivative.begin() + static_cast<std::ptrdiff_t>(off + n_u_sq));
          std::vector<double> dv(
              rel_u.nuclear_derivative.begin() + static_cast<std::ptrdiff_t>(off),
              rel_u.nuclear_derivative.begin() + static_cast<std::ptrdiff_t>(off + n_u_sq));
          std::vector<double> dw(
              rel_u.pvp_derivative.begin() + static_cast<std::ptrdiff_t>(off),
              rel_u.pvp_derivative.begin() + static_cast<std::ptrdiff_t>(off + n_u_sq));
          const auto dh_coord = eval_dlu_local(dt, dv, dw);
          std::copy(dh_coord.begin(), dh_coord.end(),
                    dh_u.begin() + static_cast<std::ptrdiff_t>(off));
        }
      }
    } else {
      // DluMolecularR (#3588 Track D):
      //   S_nesc = S + (1/2c^2) X_W^T T X_W
      //   A      = S^{-1/2} S_nesc S^{-1/2}
      //   R      = S^{-1/2} A^{-1/2} S^{1/2}
      //   h_u    = R^T H_nesc R
      // with exact analytic nuclear derivative (dX/dR = 0, dR/dR via Daleckii-Krein).
      const auto& p = options.linalg_plan;
      const auto s_eig =
          eigendecompose_spd(rel_u.overlap, n_u, options.eigenvalue_threshold, p, "overlap S");
      const auto s_inv_sqrt = sym_power(s_eig, -0.5, p);
      const auto s_sqrt = sym_power(s_eig, 0.5, p);

      const auto xw_t_xw = matmul(
          x_w_mol, n_u, n_u, matmul(rel_u.kinetic, n_u, n_u, x_w_mol, n_u, p), n_u, p, true, false);
      std::vector<double> s_nesc(n_u_sq, 0.0);
      for (std::size_t i = 0; i < n_u_sq; ++i) {
        s_nesc[i] = rel_u.overlap[i] + inv_2c2 * xw_t_xw[i];
      }
      s_nesc = symmetrize(std::move(s_nesc), n_u);

      const auto a_mat = symmetrize(
          matmul(s_inv_sqrt, n_u, n_u, matmul(s_nesc, n_u, n_u, s_inv_sqrt, n_u, p), n_u, p), n_u);
      const auto a_eig = eigendecompose_spd(a_mat, n_u, options.eigenvalue_threshold, p,
                                            "DLU molecular renormalization matrix A");
      const auto a_inv_sqrt = sym_power(a_eig, -0.5, p);
      const auto r_mol =
          matmul(s_inv_sqrt, n_u, n_u, matmul(a_inv_sqrt, n_u, n_u, s_sqrt, n_u, p), n_u, p);
      const auto h_nesc = eval_h_nesc(rel_u.kinetic, rel_u.nuclear, rel_u.pvp);
      h_u = symmetrize(
          matmul(r_mol, n_u, n_u, matmul(h_nesc, n_u, n_u, r_mol, n_u, p), n_u, p, true, false),
          n_u);

      if (include_derivatives) {
        const auto h_nesc_r = matmul(h_nesc, n_u, n_u, r_mol, n_u, p);
        const auto ainv_ssqrt = matmul(a_inv_sqrt, n_u, n_u, s_sqrt, n_u, p);
        const auto sinv_ainv = matmul(s_inv_sqrt, n_u, n_u, a_inv_sqrt, n_u, p);
        const auto snesc_sinv = matmul(s_nesc, n_u, n_u, s_inv_sqrt, n_u, p);

        for (std::size_t coord = 0; coord < ncoord; ++coord) {
          const std::size_t off = coord * n_u_sq;
          std::vector<double> ds(
              rel_u.overlap_derivative.begin() + static_cast<std::ptrdiff_t>(off),
              rel_u.overlap_derivative.begin() + static_cast<std::ptrdiff_t>(off + n_u_sq));
          std::vector<double> dt(
              rel_u.kinetic_derivative.begin() + static_cast<std::ptrdiff_t>(off),
              rel_u.kinetic_derivative.begin() + static_cast<std::ptrdiff_t>(off + n_u_sq));
          std::vector<double> dv(
              rel_u.nuclear_derivative.begin() + static_cast<std::ptrdiff_t>(off),
              rel_u.nuclear_derivative.begin() + static_cast<std::ptrdiff_t>(off + n_u_sq));
          std::vector<double> dw(
              rel_u.pvp_derivative.begin() + static_cast<std::ptrdiff_t>(off),
              rel_u.pvp_derivative.begin() + static_cast<std::ptrdiff_t>(off + n_u_sq));

          // dS_nesc = dS + (1/2c^2) X_W^T (dT) X_W (since dX_W/dR = 0).
          const auto xw_dt_xw =
              matmul(x_w_mol, n_u, n_u, matmul(dt, n_u, n_u, x_w_mol, n_u, p), n_u, p, true, false);
          std::vector<double> ds_nesc(n_u_sq, 0.0);
          for (std::size_t i = 0; i < n_u_sq; ++i) {
            ds_nesc[i] = ds[i] + inv_2c2 * xw_dt_xw[i];
          }
          ds_nesc = symmetrize(std::move(ds_nesc), n_u);

          // Exact Daleckii-Krein derivative dR from (dS, dS_nesc).
          const auto d_sinv = sym_power_derivative(s_eig, -0.5, ds, p);
          const auto d_ssqrt = sym_power_derivative(s_eig, 0.5, ds, p);
          const auto da_1 = matmul(d_sinv, n_u, n_u, snesc_sinv, n_u, p);
          const auto da_2 =
              matmul(s_inv_sqrt, n_u, n_u, matmul(ds_nesc, n_u, n_u, s_inv_sqrt, n_u, p), n_u, p);
          std::vector<double> da(n_u_sq, 0.0);
          for (std::size_t i = 0; i < n_u; ++i) {
            for (std::size_t j = 0; j < n_u; ++j) {
              da[i * n_u + j] = da_1[i * n_u + j] + da_1[j * n_u + i] + da_2[i * n_u + j];
            }
          }
          const auto d_ainv = sym_power_derivative(a_eig, -0.5, da, p);
          const auto dr1 = matmul(d_sinv, n_u, n_u, ainv_ssqrt, n_u, p);
          const auto dr2 =
              matmul(s_inv_sqrt, n_u, n_u, matmul(d_ainv, n_u, n_u, s_sqrt, n_u, p), n_u, p);
          const auto dr3 = matmul(sinv_ainv, n_u, n_u, d_ssqrt, n_u, p);
          std::vector<double> dr(n_u_sq, 0.0);
          for (std::size_t i = 0; i < n_u_sq; ++i) {
            dr[i] = dr1[i] + dr2[i] + dr3[i];
          }

          // dH_nesc (with dX/dR = 0) and dh_u = dR^T H_nesc R + R^T dH_nesc R + R^T H_nesc dR.
          const auto dh_nesc = eval_h_nesc(dt, dv, dw);
          const auto dr_hr = matmul(dr, n_u, n_u, h_nesc_r, n_u, p, true, false);
          const auto r_dh_r = matmul(r_mol, n_u, n_u, matmul(dh_nesc, n_u, n_u, r_mol, n_u, p), n_u,
                                     p, true, false);
          for (std::size_t i = 0; i < n_u; ++i) {
            for (std::size_t j = 0; j < n_u; ++j) {
              dh_u[off + i * n_u + j] =
                  dr_hr[i * n_u + j] + dr_hr[j * n_u + i] + r_dh_r[i * n_u + j];
            }
          }
        }
      }
    }
  } else {
    // Full molecular spin-free X2C-1e with exact Cheng-Gauss analytic derivatives of X and R.
    const auto dec =
        solve_spinfree_x2c_block(n_u, rel_u.overlap, rel_u.kinetic, rel_u.nuclear, rel_u.pvp, c,
                                 options.eigenvalue_threshold, options.linalg_plan);
    h_u = dec.h_x2c;

    if (include_derivatives) {
      const auto& p = options.linalg_plan;
      const auto t_x = matmul(rel_u.kinetic, n_u, n_u, dec.x_mat, n_u, p);
      const auto w_x = matmul(rel_u.pvp, n_u, n_u, dec.x_mat, n_u, p);
      const auto l_r = matmul(dec.l_mat, n_u, n_u, dec.r_mat, n_u, p);
      const auto ainv_ssqrt = matmul(dec.a_inv_sqrt, n_u, n_u, dec.s_sqrt, n_u, p);
      const auto sinv_ainv = matmul(dec.s_inv_sqrt, n_u, n_u, dec.a_inv_sqrt, n_u, p);

      for (std::size_t coord = 0; coord < ncoord; ++coord) {
        const std::size_t off = coord * n_u_sq;
        std::vector<double> ds(
            rel_u.overlap_derivative.begin() + static_cast<std::ptrdiff_t>(off),
            rel_u.overlap_derivative.begin() + static_cast<std::ptrdiff_t>(off + n_u_sq));
        std::vector<double> dt(
            rel_u.kinetic_derivative.begin() + static_cast<std::ptrdiff_t>(off),
            rel_u.kinetic_derivative.begin() + static_cast<std::ptrdiff_t>(off + n_u_sq));
        std::vector<double> dv(
            rel_u.nuclear_derivative.begin() + static_cast<std::ptrdiff_t>(off),
            rel_u.nuclear_derivative.begin() + static_cast<std::ptrdiff_t>(off + n_u_sq));
        std::vector<double> dw(
            rel_u.pvp_derivative.begin() + static_cast<std::ptrdiff_t>(off),
            rel_u.pvp_derivative.begin() + static_cast<std::ptrdiff_t>(off + n_u_sq));

        // 1. Off-diagonal -/+ Dirac eigenvector response Theta[p, q]:
        //    Theta_{pq} = (C_-^T dH_D C_+ - (C_-^T dM_D C_+) diag(E_+))_{pq} / (E_{+,q} - E_{-,p}).
        std::vector<double> dh_ss(n_u_sq, 0.0);
        for (std::size_t i = 0; i < n_u_sq; ++i) {
          dh_ss[i] = inv_4c2 * dw[i] - dt[i];
        }
        const auto dh_ll_cp = matmul(dv, n_u, n_u, dec.cl_pos, n_u, p);
        const auto dh_ls_cp = matmul(dt, n_u, n_u, dec.cs_pos, n_u, p);
        const auto dh_sl_cp = matmul(dt, n_u, n_u, dec.cl_pos, n_u, p);
        const auto dh_ss_cp = matmul(dh_ss, n_u, n_u, dec.cs_pos, n_u, p);

        std::vector<double> rhs_l(n_u_sq), rhs_s(n_u_sq);
        for (std::size_t i = 0; i < n_u_sq; ++i) {
          rhs_l[i] = dh_ll_cp[i] + dh_ls_cp[i];
          rhs_s[i] = dh_sl_cp[i] + dh_ss_cp[i];
        }
        const auto dm_l_cp = matmul(ds, n_u, n_u, dec.cl_pos, n_u, p);
        const auto dm_s_cp = matmul(dt, n_u, n_u, dec.cs_pos, n_u, p);

        const auto c_dh_c_l = matmul(dec.cl_neg, n_u, n_u, rhs_l, n_u, p, true, false);
        const auto c_dh_c_s = matmul(dec.cs_neg, n_u, n_u, rhs_s, n_u, p, true, false);
        const auto c_dm_c_l = matmul(dec.cl_neg, n_u, n_u, dm_l_cp, n_u, p, true, false);
        const auto c_dm_c_s = matmul(dec.cs_neg, n_u, n_u, dm_s_cp, n_u, p, true, false);

        std::vector<double> theta(n_u_sq, 0.0);
        for (std::size_t i = 0; i < n_u; ++i) {
          for (std::size_t j = 0; j < n_u; ++j) {
            const double num =
                (c_dh_c_l[i * n_u + j] + c_dh_c_s[i * n_u + j]) -
                (c_dm_c_l[i * n_u + j] + inv_2c2 * c_dm_c_s[i * n_u + j]) * dec.eval_pos[j];
            theta[i * n_u + j] = num / (dec.eval_pos[j] - dec.eval_neg[i]);
          }
        }

        // 2. dX = (dC^S_+ - X dC^L_+) (C^L_+)^{-1}.
        const auto dcl_pos = matmul(dec.cl_neg, n_u, n_u, theta, n_u, p);
        const auto dcs_pos = matmul(dec.cs_neg, n_u, n_u, theta, n_u, p);
        const auto x_dcl = matmul(dec.x_mat, n_u, n_u, dcl_pos, n_u, p);
        std::vector<double> dx_num(n_u_sq, 0.0);
        for (std::size_t i = 0; i < n_u_sq; ++i) {
          dx_num[i] = dcs_pos[i] - x_dcl[i];
        }
        const auto dx = matmul(dx_num, n_u, n_u, dec.cl_pos_inv, n_u, p);

        // 3. d(S_tilde) = dS + (1/2c^2) (dX^T T X + X^T dT X + X^T T dX).
        const auto dx_tx = matmul(dx, n_u, n_u, t_x, n_u, p, true, false);
        const auto x_dt_x = matmul(dec.x_mat, n_u, n_u, matmul(dt, n_u, n_u, dec.x_mat, n_u, p),
                                   n_u, p, true, false);
        std::vector<double> ds_tilde(n_u_sq, 0.0);
        for (std::size_t i = 0; i < n_u; ++i) {
          for (std::size_t j = 0; j < n_u; ++j) {
            ds_tilde[i * n_u + j] =
                ds[i * n_u + j] +
                inv_2c2 * (dx_tx[i * n_u + j] + dx_tx[j * n_u + i] + x_dt_x[i * n_u + j]);
          }
        }
        ds_tilde = symmetrize(std::move(ds_tilde), n_u);

        // 4. dR from Daleckii-Krein derivatives of S^{-1/2}, S^{1/2}, and A^{-1/2}.
        const auto d_sinv = sym_power_derivative(dec.s_eig, -0.5, ds, p);
        const auto d_ssqrt = sym_power_derivative(dec.s_eig, 0.5, ds, p);
        const auto stilde_sinv = matmul(dec.s_tilde, n_u, n_u, dec.s_inv_sqrt, n_u, p);
        const auto da_1 = matmul(d_sinv, n_u, n_u, stilde_sinv, n_u, p);
        const auto da_2 = matmul(dec.s_inv_sqrt, n_u, n_u,
                                 matmul(ds_tilde, n_u, n_u, dec.s_inv_sqrt, n_u, p), n_u, p);
        std::vector<double> da(n_u_sq, 0.0);
        for (std::size_t i = 0; i < n_u; ++i) {
          for (std::size_t j = 0; j < n_u; ++j) {
            da[i * n_u + j] = da_1[i * n_u + j] + da_1[j * n_u + i] + da_2[i * n_u + j];
          }
        }
        const auto d_ainv = sym_power_derivative(dec.a_eig, -0.5, da, p);
        const auto dr1 = matmul(d_sinv, n_u, n_u, ainv_ssqrt, n_u, p);
        const auto dr2 =
            matmul(dec.s_inv_sqrt, n_u, n_u, matmul(d_ainv, n_u, n_u, dec.s_sqrt, n_u, p), n_u, p);
        const auto dr3 = matmul(sinv_ainv, n_u, n_u, d_ssqrt, n_u, p);
        std::vector<double> dr(n_u_sq, 0.0);
        for (std::size_t i = 0; i < n_u_sq; ++i) {
          dr[i] = dr1[i] + dr2[i] + dr3[i];
        }

        // 5. dL = dV + dT X + T dX + (dT X + T dX)^T - (dX^T T X + X^T dT X + X^T T dX)
        //       + (1/4c^2)(dX^T W X + X^T dW X + X^T W dX).
        const auto dt_x = matmul(dt, n_u, n_u, dec.x_mat, n_u, p);
        const auto t_dx = matmul(rel_u.kinetic, n_u, n_u, dx, n_u, p);
        const auto dx_wx = matmul(dx, n_u, n_u, w_x, n_u, p, true, false);
        const auto x_dw_x = matmul(dec.x_mat, n_u, n_u, matmul(dw, n_u, n_u, dec.x_mat, n_u, p),
                                   n_u, p, true, false);
        std::vector<double> dl(n_u_sq, 0.0);
        for (std::size_t i = 0; i < n_u; ++i) {
          for (std::size_t j = 0; j < n_u; ++j) {
            const double dtx_ij = dt_x[i * n_u + j] + t_dx[i * n_u + j];
            const double dtx_ji = dt_x[j * n_u + i] + t_dx[j * n_u + i];
            const double d_xtx = dx_tx[i * n_u + j] + dx_tx[j * n_u + i] + x_dt_x[i * n_u + j];
            const double d_xwx = dx_wx[i * n_u + j] + dx_wx[j * n_u + i] + x_dw_x[i * n_u + j];
            dl[i * n_u + j] = dv[i * n_u + j] + dtx_ij + dtx_ji - d_xtx + inv_4c2 * d_xwx;
          }
        }
        dl = symmetrize(std::move(dl), n_u);

        // 6. dh_+ = dR^T L R + R^T dL R + R^T L dR.
        const auto dr_lr = matmul(dr, n_u, n_u, l_r, n_u, p, true, false);
        const auto r_dl_r = matmul(dec.r_mat, n_u, n_u, matmul(dl, n_u, n_u, dec.r_mat, n_u, p),
                                   n_u, p, true, false);
        for (std::size_t i = 0; i < n_u; ++i) {
          for (std::size_t j = 0; j < n_u; ++j) {
            dh_u[off + i * n_u + j] = dr_lr[i * n_u + j] + dr_lr[j * n_u + i] + r_dl_r[i * n_u + j];
          }
        }
      }
    }
  }

  // Contract back to the public AO basis (if uncontracted) and add scalar ECP unchanged.
  if (options.uncontract) {
    state.hcore_x2c =
        symmetrize(matmul(work.contr_matrix, n_pub, n_u,
                          matmul(h_u, n_u, n_u, work.contr_matrix, n_pub, options.linalg_plan),
                          n_pub, options.linalg_plan, true, false),
                   n_pub);
    if (include_derivatives) {
      state.hcore_x2c_derivative.assign(ncoord * n_pub_sq, 0.0);
      for (std::size_t coord = 0; coord < ncoord; ++coord) {
        std::vector<double> dh_slice(
            dh_u.begin() + static_cast<std::ptrdiff_t>(coord * n_u_sq),
            dh_u.begin() + static_cast<std::ptrdiff_t>((coord + 1) * n_u_sq));
        const auto dh_pub = symmetrize(
            matmul(work.contr_matrix, n_pub, n_u,
                   matmul(dh_slice, n_u, n_u, work.contr_matrix, n_pub, options.linalg_plan), n_pub,
                   options.linalg_plan, true, false),
            n_pub);
        std::copy(
            dh_pub.begin(), dh_pub.end(),
            state.hcore_x2c_derivative.begin() + static_cast<std::ptrdiff_t>(coord * n_pub_sq));
      }
    }
  } else {
    state.hcore_x2c = std::move(h_u);
    if (include_derivatives) {
      state.hcore_x2c_derivative = std::move(dh_u);
    }
  }

  // Retain identical scalar ECP terms on heavy atoms without picture-change distortion (#3205).
  if (!rel_public.ecp.empty()) {
    for (std::size_t i = 0; i < n_pub_sq; ++i) {
      state.hcore_x2c[i] += rel_public.ecp[i];
    }
    if (include_derivatives) {
      for (std::size_t i = 0; i < ncoord * n_pub_sq; ++i) {
        state.hcore_x2c_derivative[i] += rel_public.ecp_derivative[i];
      }
    }
  }

  return state;
}

std::vector<double> contract_weighted_x2c1e_delta_hcore_derivative(
    const X2c1eState& state, std::span<const double> weight_ao) {
  const std::size_t nbf_sq = state.nbf * state.nbf;
  if (state.nbf == 0 || weight_ao.size() != nbf_sq) {
    throw std::invalid_argument("X2C-1e weighted derivative contract weight_ao size mismatch");
  }
  if (state.ncoord == 0 || state.hcore_x2c_derivative.size() != state.ncoord * nbf_sq ||
      state.hcore_nonrel_derivative.size() != state.ncoord * nbf_sq) {
    throw std::invalid_argument(
        "X2C-1e retained state does not contain analytic nuclear derivatives");
  }
  std::vector<double> grad(state.ncoord, 0.0);
  for (std::size_t c = 0; c < state.ncoord; ++c) {
    const double* dh_x2c = state.hcore_x2c_derivative.data() + c * nbf_sq;
    const double* dh_nr = state.hcore_nonrel_derivative.data() + c * nbf_sq;
    double acc = 0.0;
    for (std::size_t k = 0; k < nbf_sq; ++k) {
      acc += weight_ao[k] * (dh_x2c[k] - dh_nr[k]);
    }
    grad[c] = acc;
  }
  return grad;
}

}  // namespace generativeqc::integrals
