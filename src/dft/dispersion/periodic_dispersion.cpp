#include "dft/dispersion/periodic_dispersion.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "dft/dispersion/d3_atm.hpp"
#include "dft/dispersion/d3_bj.hpp"
#include "dft/dispersion/d3_zero.hpp"
#include "dft/dispersion/d4_eeq.hpp"
#include "dft/dispersion/d4_reference.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::dft::dispersion {
namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kTwoOverSqrtPi = 1.1283791670955125738961589031215;

// Standard periodic cutoffs (Bohr) matching Grimme dftd3/dftd4 PBC defaults
// when a catalog recipe leaves molecular cutoffs at zero.
constexpr double kDefaultPeriodicCnCutoff = 40.0;
constexpr double kDefaultPeriodicPairCutoff = 60.0;
constexpr double kDefaultPeriodicAtmCutoff = 40.0;

struct PeriodicNeighbor {
  std::size_t atom{};
  std::array<double, 3> vec{};  // r_i - (r_j + T)
  double r2{};
  double r{};
};

// Tracks simultaneously retained heap workspace in periodic dispersion and
// fails closed before exceeding a caller-configured maximum_bytes cap.
class DispersionMemoryTracker {
 public:
  explicit DispersionMemoryTracker(std::uint64_t limit_bytes, bool* budget_exceeded,
                                   std::string& error) noexcept
      : limit_(limit_bytes), budget_exceeded_(budget_exceeded), error_(error) {}

  bool reserve_bytes(std::uint64_t bytes) {
    if (limit_ == 0u) {
      used_ += bytes;
      return true;
    }
    if (bytes > limit_ || used_ > limit_ - bytes) {
      if (budget_exceeded_ != nullptr) *budget_exceeded_ = true;
      error_ = "periodic dispersion workspace exceeds configured maximum_bytes";
      return false;
    }
    used_ += bytes;
    return true;
  }

  bool reserve_array(std::size_t count, std::size_t elem_bytes, std::uint64_t* charged = nullptr) {
    if (count == 0u || elem_bytes == 0u) {
      if (charged != nullptr) *charged = 0u;
      return true;
    }
    if (count > std::numeric_limits<std::uint64_t>::max() / elem_bytes) {
      if (budget_exceeded_ != nullptr) *budget_exceeded_ = true;
      error_ = "periodic dispersion workspace byte count overflowed";
      return false;
    }
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(count) * static_cast<std::uint64_t>(elem_bytes);
    if (!reserve_bytes(bytes)) return false;
    if (charged != nullptr) *charged = bytes;
    return true;
  }

  void release(std::uint64_t bytes) noexcept { used_ = (bytes >= used_) ? 0u : (used_ - bytes); }
  std::uint64_t remaining_bytes() const noexcept {
    if (limit_ == 0u) return std::numeric_limits<std::uint64_t>::max();
    return (used_ >= limit_) ? 0u : (limit_ - used_);
  }

 private:
  std::uint64_t limit_{0u};
  std::uint64_t used_{0u};
  bool* budget_exceeded_{nullptr};
  std::string& error_;
};

std::array<int, 3> lattice_bounds_for_cutoff(const core::PeriodicCell& cell, double cutoff) {
  std::array<int, 3> n_max{0, 0, 0};
  const auto& b_norms = cell.reciprocal_norms();
  for (int axis = 0; axis < 3; ++axis) {
    n_max[axis] = static_cast<int>(std::ceil(cutoff * b_norms[axis] / kTwoPi)) + 2;
  }
  return n_max;
}

// Enumerate all periodic neighbors (j, T) != (i, 0) within `cutoff` of atom `i`.
bool build_periodic_neighbors(const core::PeriodicCell& cell, const std::vector<double>& xyz,
                              std::size_t nat, double cutoff, DispersionMemoryTracker& tracker,
                              std::vector<std::vector<PeriodicNeighbor>>& neighbors,
                              std::uint64_t& tracked_bytes, std::string& error) {
  tracked_bytes = 0u;
  std::uint64_t outer_bytes = 0u;
  if (!tracker.reserve_array(nat, sizeof(std::vector<PeriodicNeighbor>), &outer_bytes)) {
    return false;
  }
  tracked_bytes += outer_bytes;
  neighbors.assign(nat, {});
  if (!(cutoff > 0.0)) return true;
  const double cutoff_sq = cutoff * cutoff;
  const auto n_max = lattice_bounds_for_cutoff(cell, cutoff);
  const auto& lat = cell.lattice();

  for (std::size_t i = 0; i < nat; ++i) {
    const double xi = xyz[3u * i];
    const double yi = xyz[3u * i + 1u];
    const double zi = xyz[3u * i + 2u];
    auto& list = neighbors[i];
    for (std::size_t j = 0; j < nat; ++j) {
      const double xj = xyz[3u * j];
      const double yj = xyz[3u * j + 1u];
      const double zj = xyz[3u * j + 2u];
      const auto frac_d = cell.cartesian_to_fractional({xi - xj, yi - yj, zi - zj});
      const int c0 = static_cast<int>(std::llround(frac_d[0]));
      const int c1 = static_cast<int>(std::llround(frac_d[1]));
      const int c2 = static_cast<int>(std::llround(frac_d[2]));

      for (int n0 = c0 - n_max[0]; n0 <= c0 + n_max[0]; ++n0) {
        for (int n1 = c1 - n_max[1]; n1 <= c1 + n_max[1]; ++n1) {
          for (int n2 = c2 - n_max[2]; n2 <= c2 + n_max[2]; ++n2) {
            if (i == j && n0 == 0 && n1 == 0 && n2 == 0) continue;
            const double tx = n0 * lat[0] + n1 * lat[3] + n2 * lat[6];
            const double ty = n0 * lat[1] + n1 * lat[4] + n2 * lat[7];
            const double tz = n0 * lat[2] + n1 * lat[5] + n2 * lat[8];
            const double dx = xi - (xj + tx);
            const double dy = yi - (yj + ty);
            const double dz = zi - (zj + tz);
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (!std::isfinite(r2) || r2 < 1.0e-12) {
              error = "periodic dispersion encountered coincident atomic images";
              return false;
            }
            if (r2 > cutoff_sq) continue;
            if (list.size() == list.capacity()) {
              const std::size_t old_cap = list.capacity();
              const std::size_t new_cap = (old_cap == 0u) ? 8u : (old_cap * 2u);
              const std::uint64_t old_bytes = static_cast<std::uint64_t>(old_cap) *
                                              static_cast<std::uint64_t>(sizeof(PeriodicNeighbor));
              std::uint64_t new_bytes = 0u;
              // Account for the transient coexistence of old + new buffers during
              // std::vector::reserve() reallocation so peak heap usage never exceeds limit_.
              if (!tracker.reserve_array(new_cap, sizeof(PeriodicNeighbor), &new_bytes)) {
                return false;
              }
              list.reserve(new_cap);
              tracker.release(old_bytes);
              tracked_bytes += (new_bytes - old_bytes);
            }
            list.push_back(PeriodicNeighbor{j, {dx, dy, dz}, r2, std::sqrt(r2)});
          }
        }
      }
    }
  }
  return true;
}

inline void accumulate_pair_deriv(std::size_t i, std::size_t j, const std::array<double, 3>& d,
                                  double scale, std::vector<double>* grad,
                                  std::array<double, 9>* virial) noexcept {
  if (grad) {
    for (int a = 0; a < 3; ++a) {
      (*grad)[3u * i + static_cast<std::size_t>(a)] += scale * d[a];
      (*grad)[3u * j + static_cast<std::size_t>(a)] -= scale * d[a];
    }
  }
  if (virial) {
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        (*virial)[static_cast<std::size_t>(3 * a + b)] += scale * d[a] * d[b];
      }
    }
  }
}

void finalize_result(double energy, double volume, std::size_t nat, bool compute_forces,
                     bool compute_stress, const std::vector<double>& grad,
                     const std::array<double, 9>& virial, PeriodicDispersionResult& out) {
  out.energy = energy;
  out.has_forces = compute_forces;
  out.has_stress = compute_stress;
  if (compute_forces) {
    out.forces.resize(3u * nat);
    for (std::size_t i = 0; i < 3u * nat; ++i) out.forces[i] = -grad[i];
  } else {
    out.forces.clear();
  }
  if (compute_stress) {
    const double inv_vol = 1.0 / volume;
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        const double sym = 0.5 * (virial[static_cast<std::size_t>(3 * a + b)] +
                                  virial[static_cast<std::size_t>(3 * b + a)]);
        out.stress[static_cast<std::size_t>(3 * a + b)] = sym * inv_vol;
      }
    }
  } else {
    out.stress.fill(0.0);
  }
}

bool evaluate_periodic_d3(const core::PeriodicCell& cell, const std::vector<std::int32_t>& z,
                          const std::vector<double>& xyz, const methods::named_ks::Dispersion& disp,
                          bool compute_forces, bool compute_stress,
                          DispersionMemoryTracker& tracker, PeriodicDispersionResult& out,
                          std::string& error) {
  const std::size_t nat = z.size();
  const bool is_bj = (disp.kind == 1u);
  const auto tables = d3_host_tables();
  for (std::size_t i = 0; i < nat; ++i) {
    if (z[i] < 1 || z[i] > 86) {
      error = "periodic D3 supports elements Z = 1..86";
      return false;
    }
  }

  const double cn_cutoff = (disp.cn_cutoff > 0.0) ? disp.cn_cutoff : kDefaultPeriodicCnCutoff;
  const double pair_cutoff =
      (disp.pair_cutoff > 0.0) ? disp.pair_cutoff : kDefaultPeriodicPairCutoff;
  const double atm_cutoff = (disp.atm_cutoff > 0.0) ? disp.atm_cutoff : kDefaultPeriodicAtmCutoff;
  const double pair_switch = (disp.pair_cutoff > 0.0) ? disp.pair_switch_width : 0.0;
  const double atm_switch = (disp.atm_cutoff > 0.0) ? disp.atm_switch_width : 0.0;
  const double alpha6 = (disp.alp > 0.0) ? disp.alp : 14.0;
  const double alpha8 = alpha6 + 2.0;

  const bool need_deriv = compute_forces || compute_stress;
  // Reserve atom-scale workspace (grad, cn, weights, dweights, adjoints, output forces).
  if (!tracker.reserve_array(
          (need_deriv ? 3u * nat : 0u) + (compute_forces ? 3u * nat : 0u) + 16u * nat,
          sizeof(double))) {
    return false;
  }
  std::vector<double> grad(need_deriv ? 3u * nat : 0u, 0.0);
  std::array<double, 9> virial{};
  std::vector<double>* grad_ptr = compute_forces ? &grad : nullptr;
  std::array<double, 9>* virial_ptr = compute_stress ? &virial : nullptr;

  std::vector<std::vector<PeriodicNeighbor>> cn_nbrs;
  std::uint64_t cn_nbrs_bytes = 0u;
  if (!build_periodic_neighbors(cell, xyz, nat, cn_cutoff, tracker, cn_nbrs, cn_nbrs_bytes,
                                error)) {
    return false;
  }

  std::vector<double> cn(nat, 0.0);
  for (std::size_t i = 0; i < nat; ++i) {
    for (const auto& nbr : cn_nbrs[i]) {
      const double radius = tables.elements[z[i] - 1].covalent_radius +
                            tables.elements[z[nbr.atom] - 1].covalent_radius;
      const double arg = 16.0 * (radius / nbr.r - 1.0);
      cn[i] += d3_detail::logistic(arg);
    }
  }

  std::vector<double> weights(7u * nat, 0.0);
  std::vector<double> dweights(7u * nat, 0.0);
  if (!d3_detail::prepare_weights(nat, z.data(), cn.data(), tables, weights.data(),
                                  dweights.data())) {
    error = "periodic D3 weight preparation failed";
    return false;
  }

  std::vector<double> adjoints(nat, 0.0);
  double total_energy = 0.0;

  // Two-body lattice sum: ordered pairs (i, (j, T)) weighted by 1/2.
  {
    std::vector<std::vector<PeriodicNeighbor>> pair_nbrs;
    std::uint64_t pair_nbrs_bytes = 0u;
    if (!build_periodic_neighbors(cell, xyz, nat, pair_cutoff, tracker, pair_nbrs, pair_nbrs_bytes,
                                  error)) {
      return false;
    }

    for (std::size_t i = 0; i < nat; ++i) {
      for (const auto& nbr : pair_nbrs[i]) {
        const std::size_t j = nbr.atom;
        const auto c =
            d3_detail::coefficient(i, j, z.data(), tables, weights.data(), dweights.data());
        if (!std::isfinite(c.c6) || !std::isfinite(c.first_cn) || !std::isfinite(c.second_cn)) {
          error = "periodic D3 encountered non-finite C6 coefficient";
          return false;
        }
        const double rr = 3.0 * tables.elements[z[i] - 1].r4r2 * tables.elements[z[j] - 1].r4r2;
        double phi = 0.0;
        double dphi_over_r = 0.0;
        if (is_bj) {
          const double rd = disp.a1 * std::sqrt(rr) + disp.a2;
          if (!(rr > 0.0) || !(rd > 0.0)) {
            error = "periodic D3(BJ) invalid damping parameters";
            return false;
          }
          double pair_val[2];
          ::generativeqc::generated::dispersion::bj_damping(nbr.r2, rr, rd, disp.s6, disp.s8,
                                                            pair_val);
          phi = pair_val[0];
          dphi_over_r = pair_val[1];
        } else {
          const double r0 = tables.pairs[d3_detail::pair_index(z[i], z[j])].vdw_radius;
          if (!(rr > 0.0) || !(r0 > 0.0) || !(disp.rs6 > 0.0) || !(disp.rs8 > 0.0)) {
            error = "periodic D3(0) invalid damping parameters";
            return false;
          }
          const auto t6 = d3_zero_detail::damped_inverse_power<6>(nbr.r, disp.rs6 * r0, alpha6);
          const auto t8 = d3_zero_detail::damped_inverse_power<8>(nbr.r, disp.rs8 * r0, alpha8);
          phi = disp.s6 * t6.value + disp.s8 * rr * t8.value;
          dphi_over_r =
              disp.s6 * t6.derivative_over_distance + disp.s8 * rr * t8.derivative_over_distance;
        }

        double dcut = 0.0;
        const double cut = d3_detail::smooth_cutoff(nbr.r, pair_cutoff, pair_switch, dcut);
        double projected[1];
        ::generativeqc::generated::dispersion::radial_scatter(nbr.r, dcut, projected);
        double damped[2];
        ::generativeqc::generated::dispersion::product_response(phi, cut, dphi_over_r, projected[0],
                                                                damped);
        const double de = -0.5 * c.c6 * damped[0];
        total_energy += de;
        adjoints[i] += -0.5 * c.first_cn * damped[0];
        adjoints[j] += -0.5 * c.second_cn * damped[0];
        if (need_deriv) {
          accumulate_pair_deriv(i, j, nbr.vec, -0.5 * c.c6 * damped[1], grad_ptr, virial_ptr);
        }
      }
    }
    pair_nbrs.clear();
    pair_nbrs.shrink_to_fit();
    tracker.release(pair_nbrs_bytes);
  }

  // Optional three-body ATM term (s9 > 0).
  if (disp.s9 != 0.0) {
    std::vector<std::vector<PeriodicNeighbor>> atm_nbrs;
    std::uint64_t atm_nbrs_bytes = 0u;
    if (!build_periodic_neighbors(cell, xyz, nat, atm_cutoff, tracker, atm_nbrs, atm_nbrs_bytes,
                                  error)) {
      return false;
    }
    const double atm_cut2 = atm_cutoff * atm_cutoff;
    constexpr double kOneThird = 1.0 / 3.0;

    for (std::size_t i = 0; i < nat; ++i) {
      const auto& list = atm_nbrs[i];
      for (std::size_t p = 0; p < list.size(); ++p) {
        const auto& nj = list[p];
        const std::size_t j = nj.atom;
        double dsij = 0.0;
        const double sij = d3_detail::smooth_cutoff(nj.r, atm_cutoff, atm_switch, dsij);
        const auto cij =
            d3_detail::coefficient(i, j, z.data(), tables, weights.data(), dweights.data());
        const double r0ij =
            kD3BjAtmRs9 * tables.pairs[d3_detail::pair_index(z[i], z[j])].vdw_radius;

        for (std::size_t q = p + 1u; q < list.size(); ++q) {
          const auto& nk = list[q];
          const std::size_t k = nk.atom;
          // d_jk = (r_j + T_j) - (r_k + T_k) = d_ik - d_ij.
          const std::array<double, 3> djk{nk.vec[0] - nj.vec[0], nk.vec[1] - nj.vec[1],
                                          nk.vec[2] - nj.vec[2]};
          const double c2 = djk[0] * djk[0] + djk[1] * djk[1] + djk[2] * djk[2];
          if (c2 < 1.0e-12 || c2 > atm_cut2) continue;

          const auto cik =
              d3_detail::coefficient(i, k, z.data(), tables, weights.data(), dweights.data());
          const auto cjk =
              d3_detail::coefficient(j, k, z.data(), tables, weights.data(), dweights.data());
          if (!(cij.c6 > 0.0 && cik.c6 > 0.0 && cjk.c6 > 0.0)) continue;

          const double rjk = std::sqrt(c2);
          double dsik = 0.0, dsjk = 0.0;
          const double sik = d3_detail::smooth_cutoff(nk.r, atm_cutoff, atm_switch, dsik);
          const double sjk = d3_detail::smooth_cutoff(rjk, atm_cutoff, atm_switch, dsjk);
          const double sw = sij * sik * sjk;

          const double r0ik =
              kD3BjAtmRs9 * tables.pairs[d3_detail::pair_index(z[i], z[k])].vdw_radius;
          const double r0jk =
              kD3BjAtmRs9 * tables.pairs[d3_detail::pair_index(z[j], z[k])].vdw_radius;
          const double r0 = r0ij * r0ik * r0jk;

          double atm_val[7]{};
          if (need_deriv) {
            ::generativeqc::generated::dispersion::atm(nj.r2, nk.r2, c2, r0, cij.c6, cik.c6, cjk.c6,
                                                       disp.s9, kD3BjAtmAlpha, atm_val);
          } else {
            ::generativeqc::generated::dispersion::atm<false>(
                nj.r2, nk.r2, c2, r0, cij.c6, cik.c6, cjk.c6, disp.s9, kD3BjAtmAlpha, atm_val);
          }
          total_energy += kOneThird * atm_val[0] * sw;

          if (need_deriv) {
            adjoints[i] += kOneThird * sw * (atm_val[4] * cij.first_cn + atm_val[5] * cik.first_cn);
            adjoints[j] +=
                kOneThird * sw * (atm_val[4] * cij.second_cn + atm_val[6] * cjk.first_cn);
            adjoints[k] +=
                kOneThird * sw * (atm_val[5] * cik.second_cn + atm_val[6] * cjk.second_cn);
            double switched[4];
            ::generativeqc::generated::dispersion::atm_switch(atm_val[0], atm_val[1], atm_val[2],
                                                              atm_val[3], sij, sik, sjk, dsij, dsik,
                                                              dsjk, nj.r, nk.r, rjk, switched);
            accumulate_pair_deriv(i, j, nj.vec, kOneThird * switched[1], grad_ptr, virial_ptr);
            accumulate_pair_deriv(i, k, nk.vec, kOneThird * switched[2], grad_ptr, virial_ptr);
            accumulate_pair_deriv(j, k, djk, kOneThird * switched[3], grad_ptr, virial_ptr);
          }
        }
      }
    }
    atm_nbrs.clear();
    atm_nbrs.shrink_to_fit();
    tracker.release(atm_nbrs_bytes);
  }

  // Backpropagate CN adjoints into forces and virial stress.
  if (need_deriv) {
    for (std::size_t i = 0; i < nat; ++i) {
      if (adjoints[i] == 0.0) continue;
      for (const auto& nbr : cn_nbrs[i]) {
        const double radius = tables.elements[z[i] - 1].covalent_radius +
                              tables.elements[z[nbr.atom] - 1].covalent_radius;
        double coord[2];
        ::generativeqc::generated::dispersion::d3_coordination(nbr.r, radius, coord);
        accumulate_pair_deriv(i, nbr.atom, nbr.vec, adjoints[i] * coord[1], grad_ptr, virial_ptr);
      }
    }
  }

  if (!std::isfinite(total_energy)) {
    error = "periodic D3 produced non-finite energy";
    return false;
  }
  finalize_result(total_energy, cell.volume(), nat, compute_forces, compute_stress, grad, virial,
                  out);
  return true;
}

// Enumerate all non-zero reciprocal lattice vectors G within |G| <= g_cut
// (half-space or full-space; here full-space for simplicity and symmetry).
struct RecipVec {
  std::array<double, 3> g{};
  double g2{};
};

bool build_recip_vectors(const core::PeriodicCell& cell, double g_cut,
                         DispersionMemoryTracker& tracker, std::vector<RecipVec>& gvecs,
                         std::uint64_t& tracked_bytes) {
  gvecs.clear();
  tracked_bytes = 0u;
  const auto& a_norms = cell.direct_norms();
  const auto& recip = cell.reciprocal_lattice();
  std::array<int, 3> m_max{0, 0, 0};
  for (int axis = 0; axis < 3; ++axis) {
    m_max[axis] = static_cast<int>(std::ceil(g_cut * a_norms[axis] / kTwoPi)) + 1;
  }
  const double g_cut2 = g_cut * g_cut;
  // Exploit inversion symmetry (G and -G yield identical even contributions to both the
  // reciprocal EEQ matrix and its coordinate/strain derivatives) by enumerating only the
  // canonical positive half-space and doubling the reciprocal prefactor.
  for (int m0 = 0; m0 <= m_max[0]; ++m0) {
    const int m1_min = (m0 == 0) ? 0 : -m_max[1];
    for (int m1 = m1_min; m1 <= m_max[1]; ++m1) {
      const int m2_min = (m0 == 0 && m1 == 0) ? 1 : -m_max[2];
      for (int m2 = m2_min; m2 <= m_max[2]; ++m2) {
        const double gx = m0 * recip[0] + m1 * recip[3] + m2 * recip[6];
        const double gy = m0 * recip[1] + m1 * recip[4] + m2 * recip[7];
        const double gz = m0 * recip[2] + m1 * recip[5] + m2 * recip[8];
        const double g2 = gx * gx + gy * gy + gz * gz;
        if (g2 <= g_cut2) {
          if (gvecs.size() == gvecs.capacity()) {
            const std::size_t old_cap = gvecs.capacity();
            const std::size_t new_cap = (old_cap == 0u) ? 16u : (old_cap * 2u);
            std::uint64_t growth_bytes = 0u;
            if (!tracker.reserve_array(new_cap - old_cap, sizeof(RecipVec), &growth_bytes)) {
              return false;
            }
            tracked_bytes += growth_bytes;
            gvecs.reserve(new_cap);
          }
          gvecs.push_back(RecipVec{{gx, gy, gz}, g2});
        }
      }
    }
  }
  return true;
}

bool evaluate_periodic_d4_eeq(const core::PeriodicCell& cell, const std::vector<std::int32_t>& z,
                              const std::vector<double>& xyz, double total_charge,
                              const methods::named_ks::Dispersion& disp, bool compute_forces,
                              bool compute_stress, DispersionMemoryTracker& tracker,
                              PeriodicDispersionResult& out, std::string& error) {
  if (disp.composite_profile != 0u) {
    error = "periodic composite D4+gCP profiles are not yet admitted";
    return false;
  }
  const std::size_t nat = z.size();
  const auto eeq_tables = eeq2019_host_tables();
  const auto d4_tables = eeq_d4_host_tables(D4EEQProfile::standard);

  for (std::size_t i = 0; i < nat; ++i) {
    if (z[i] < 1 || z[i] > static_cast<int>(kD4TableElementCount)) {
      error = "periodic D4-EEQ supports elements Z = 1..86";
      return false;
    }
  }

  D4Parameters p{};
  p.reference_model = D4ReferenceModel::eeq;
  p.s6 = disp.s6;
  p.s8 = disp.s8;
  p.s9 = disp.s9;
  p.a1 = disp.a1;
  p.a2 = disp.a2;
  p.cn_cutoff = (disp.cn_cutoff > 0.0) ? disp.cn_cutoff : kDefaultPeriodicCnCutoff;
  p.pair_cutoff = (disp.pair_cutoff > 0.0) ? disp.pair_cutoff : kDefaultPeriodicPairCutoff;
  p.atm_cutoff = (disp.atm_cutoff > 0.0) ? disp.atm_cutoff : kDefaultPeriodicAtmCutoff;
  p.ga = (disp.ga > 0.0) ? disp.ga : 3.0;
  p.gc = (disp.gc > 0.0) ? disp.gc : 2.0;
  const double charge_cn_cutoff =
      (disp.charge_cn_cutoff > 0.0) ? disp.charge_cn_cutoff : kEEQCutoff;

  const bool need_deriv = compute_forces || compute_stress;
  const std::size_t m_sz = nat + 1u;
  if (m_sz > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      m_sz > std::numeric_limits<std::size_t>::max() / m_sz) {
    error = "periodic D4-EEQ matrix dimensions overflowed";
    return false;
  }
  // Reserve atom-scale arrays, dense EEQ matrix (m*m), LU pivots, and output forces.
  if (!tracker.reserve_array((need_deriv ? 3u * nat : 0u) + (compute_forces ? 3u * nat : 0u) +
                                 m_sz * m_sz + (need_deriv ? 3u : 2u) * m_sz + 29u * nat,
                             sizeof(double)) ||
      !tracker.reserve_array(m_sz, sizeof(int))) {
    return false;
  }
  std::vector<double> grad(need_deriv ? 3u * nat : 0u, 0.0);
  std::array<double, 9> virial{};
  std::vector<double>* grad_ptr = compute_forces ? &grad : nullptr;
  std::array<double, 9>* virial_ptr = compute_stress ? &virial : nullptr;

  // 1. Periodic EEQ2019 charges via 3-D Ewald summation.
  std::vector<std::vector<PeriodicNeighbor>> eeq_cn_nbrs;
  std::uint64_t eeq_cn_nbrs_bytes = 0u;
  if (!build_periodic_neighbors(cell, xyz, nat, charge_cn_cutoff, tracker, eeq_cn_nbrs,
                                eeq_cn_nbrs_bytes, error)) {
    return false;
  }

  std::vector<double> eeq_raw_cn(nat, 0.0);
  for (std::size_t i = 0; i < nat; ++i) {
    for (const auto& nbr : eeq_cn_nbrs[i]) {
      double count = 0.0, dcount = 0.0;
      eeq_detail::eeq_cn_pair(eeq_tables.elements[z[i] - 1], eeq_tables.elements[z[nbr.atom] - 1],
                              nbr.r, count, dcount);
      eeq_raw_cn[i] += count;
    }
  }

  const double vol = cell.volume();
  // Choose balanced Ewald splitting eta_ew ~ sqrt(pi) / V^(1/3), bounded away
  // from degenerate values.
  const double eta_ew = std::clamp(std::sqrt(kPi) / std::cbrt(vol), 0.1, 1.5);
  const double inv_4eta2 = 1.0 / (4.0 * eta_ew * eta_ew);
  double min_gamma = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < nat; ++i) {
    const double rad = eeq_tables.charge_elements[z[i] - 1].radius;
    const double gii = 1.0 / std::sqrt(2.0 * rad * rad);
    min_gamma = std::min(min_gamma, gii);
  }
  // Real-space cutoff ensures erfc(min(eta_ew, min_gamma) * r) < 1e-13 (~5.4 / kappa).
  const double real_kappa = std::min(eta_ew, min_gamma);
  const double ewald_r_cut = 6.0 / real_kappa;
  const double ewald_g_cut = 2.0 * eta_ew * 6.0;

  std::vector<std::vector<PeriodicNeighbor>> ewald_nbrs;
  std::uint64_t ewald_nbrs_bytes = 0u;
  if (!build_periodic_neighbors(cell, xyz, nat, ewald_r_cut, tracker, ewald_nbrs, ewald_nbrs_bytes,
                                error)) {
    return false;
  }
  std::vector<RecipVec> gvecs;
  std::uint64_t gvecs_bytes = 0u;
  if (!build_recip_vectors(cell, ewald_g_cut, tracker, gvecs, gvecs_bytes)) {
    return false;
  }

  const int m = static_cast<int>(m_sz);
  std::vector<double> a_mat(m_sz * m_sz, 0.0);
  std::vector<double> rhs_vec(m_sz, 0.0);
  std::vector<double> rhs_cn_slope(nat, 0.0);
  const double bg_const = -kPi / (vol * eta_ew * eta_ew);

  for (std::size_t i = 0; i < nat; ++i) {
    const auto qpar = eeq_tables.charge_elements[z[i] - 1];
    double rhs_pair[2];
    ::generativeqc::generated::dispersion::eeq_rhs(eeq_raw_cn[i], qpar.chi, qpar.kcnchi, rhs_pair);
    rhs_vec[i] = rhs_pair[0];
    rhs_cn_slope[i] = rhs_pair[1];
    a_mat[i * m + i] = qpar.eta + kSqrtTwoOverPi / qpar.radius - kTwoOverSqrtPi * eta_ew + bg_const;
    a_mat[i * m + nat] = 1.0;
    a_mat[nat * m + i] = 1.0;
    for (std::size_t j = 0; j < nat; ++j) {
      if (i != j) a_mat[i * m + j] = bg_const;
    }
  }
  rhs_vec[nat] = total_charge;

  // Real-space Ewald + Gaussian charge screening contribution to A_{ij}.
  for (std::size_t i = 0; i < nat; ++i) {
    const double ri = eeq_tables.charge_elements[z[i] - 1].radius;
    for (const auto& nbr : ewald_nbrs[i]) {
      const std::size_t j = nbr.atom;
      const double rj = eeq_tables.charge_elements[z[j] - 1].radius;
      const double gamma = 1.0 / std::sqrt(ri * ri + rj * rj);
      // (erf(gamma*r) - erf(eta*r)) / r == (erfc(eta*r) - erfc(gamma*r)) / r.
      const double val = (std::erfc(eta_ew * nbr.r) - std::erfc(gamma * nbr.r)) / nbr.r;
      a_mat[i * m + j] += val;
    }
  }

  // Reciprocal-space Ewald contribution to A_{ij} over canonical half-space (+/-G factor 2).
  const double eight_pi_over_v = 8.0 * kPi / vol;
  std::vector<double> cos_gr(nat), sin_gr(nat);
  if (!gvecs.empty()) {
    constexpr std::uint64_t kTargetRecipTileBytes = 4u * 1024u * 1024u;
    const std::uint64_t per_g_bytes =
        2u * static_cast<std::uint64_t>(m_sz) * static_cast<std::uint64_t>(sizeof(double));
    const std::uint64_t avail_bytes = std::min(tracker.remaining_bytes(), kTargetRecipTileBytes);
    const std::size_t g_tile =
        (per_g_bytes > 0u) ? std::min<std::size_t>(
                                 gvecs.size(), static_cast<std::size_t>(avail_bytes / per_g_bytes))
                           : 0u;
    if (g_tile >= 4u && nat >= 8u) {
      std::uint64_t tile_bytes = 0u;
      if (!tracker.reserve_array(2u * g_tile * m_sz, sizeof(double), &tile_bytes)) return false;
      std::vector<double> c_tile(g_tile * m_sz, 0.0);
      std::vector<double> s_tile(g_tile * m_sz, 0.0);
      for (std::size_t g_off = 0; g_off < gvecs.size(); g_off += g_tile) {
        const std::size_t tile_len = std::min(g_tile, gvecs.size() - g_off);
        for (std::size_t lt = 0; lt < tile_len; ++lt) {
          const auto& gv = gvecs[g_off + lt];
          const double coeff = eight_pi_over_v * std::exp(-gv.g2 * inv_4eta2) / gv.g2;
          const double w = std::sqrt(coeff);
          double* c_row = c_tile.data() + lt * m_sz;
          double* s_row = s_tile.data() + lt * m_sz;
          for (std::size_t i = 0; i < nat; ++i) {
            const double gr =
                gv.g[0] * xyz[3u * i] + gv.g[1] * xyz[3u * i + 1u] + gv.g[2] * xyz[3u * i + 2u];
            c_row[i] = w * std::cos(gr);
            s_row[i] = w * std::sin(gr);
          }
          c_row[nat] = 0.0;
          s_row[nat] = 0.0;
        }
        tensor::cpu_gemm('T', 'N', m_sz, m_sz, tile_len, c_tile.data(), c_tile.data(), a_mat.data(),
                         1.0, 1.0);
        tensor::cpu_gemm('T', 'N', m_sz, m_sz, tile_len, s_tile.data(), s_tile.data(), a_mat.data(),
                         1.0, 1.0);
      }
      c_tile.clear();
      c_tile.shrink_to_fit();
      s_tile.clear();
      s_tile.shrink_to_fit();
      tracker.release(tile_bytes);
    } else {
      for (const auto& gv : gvecs) {
        const double coeff = eight_pi_over_v * std::exp(-gv.g2 * inv_4eta2) / gv.g2;
        for (std::size_t i = 0; i < nat; ++i) {
          const double gr =
              gv.g[0] * xyz[3u * i] + gv.g[1] * xyz[3u * i + 1u] + gv.g[2] * xyz[3u * i + 2u];
          cos_gr[i] = std::cos(gr);
          sin_gr[i] = std::sin(gr);
        }
        for (std::size_t i = 0; i < nat; ++i) {
          const double ci = coeff * cos_gr[i];
          const double si = coeff * sin_gr[i];
          a_mat[i * m + i] += ci * cos_gr[i] + si * sin_gr[i];
          for (std::size_t j = i + 1u; j < nat; ++j) {
            const double v = ci * cos_gr[j] + si * sin_gr[j];
            a_mat[i * m + j] += v;
            a_mat[j * m + i] += v;
          }
        }
      }
    }
  }

  std::vector<int> pivots(m_sz, 0);
  std::vector<double> q_sol = rhs_vec;
  if (!eeq_detail::lu_factor(a_mat.data(), m, pivots.data()) ||
      !eeq_detail::lu_solve(a_mat.data(), m, pivots.data(), q_sol.data())) {
    error = "periodic D4-EEQ linear system failed to solve";
    return false;
  }

  if (!need_deriv) {
    eeq_cn_nbrs.clear();
    eeq_cn_nbrs.shrink_to_fit();
    tracker.release(eeq_cn_nbrs_bytes);
    ewald_nbrs.clear();
    ewald_nbrs.shrink_to_fit();
    tracker.release(ewald_nbrs_bytes);
    gvecs.clear();
    gvecs.shrink_to_fit();
    tracker.release(gvecs_bytes);
  }

  // 2. Periodic D4 coordination numbers & weights.
  std::vector<std::vector<PeriodicNeighbor>> d4_cn_nbrs;
  std::uint64_t d4_cn_nbrs_bytes = 0u;
  if (!build_periodic_neighbors(cell, xyz, nat, p.cn_cutoff, tracker, d4_cn_nbrs, d4_cn_nbrs_bytes,
                                error)) {
    return false;
  }

  std::vector<double> d4_cn(nat, 0.0);
  for (std::size_t i = 0; i < nat; ++i) {
    for (const auto& nbr : d4_cn_nbrs[i]) {
      double cv = 0.0, dc = 0.0;
      d4_detail::cn_pair(static_cast<int>(i), static_cast<int>(nbr.atom), z.data(), d4_tables,
                         nbr.r, cv, dc);
      d4_cn[i] += cv;
    }
  }

  std::vector<double> w(7u * nat, 0.0);
  std::vector<double> wc(7u * nat, 0.0);
  std::vector<double> wq(7u * nat, 0.0);
  d4_detail::weights(static_cast<int>(nat), z.data(), d4_cn.data(), q_sol.data(), p, d4_tables,
                     w.data(), wc.data(), wq.data());

  std::vector<double> cn_adj(nat, 0.0);
  std::vector<double> q_adj(nat, 0.0);
  double total_energy = 0.0;

  // 3. Periodic D4 two-body lattice sum.
  {
    std::vector<std::vector<PeriodicNeighbor>> pair_nbrs;
    std::uint64_t pair_nbrs_bytes = 0u;
    if (!build_periodic_neighbors(cell, xyz, nat, p.pair_cutoff, tracker, pair_nbrs,
                                  pair_nbrs_bytes, error)) {
      return false;
    }

    for (std::size_t i = 0; i < nat; ++i) {
      for (const auto& nbr : pair_nbrs[i]) {
        const std::size_t j = nbr.atom;
        const auto c = d4_detail::coefficient(static_cast<int>(i), static_cast<int>(j), z.data(),
                                              d4_tables, w.data(), wc.data(), wq.data());
        const auto damping =
            math::pair_damping(d4_tables.elements[z[i] - 1], d4_tables.elements[z[j] - 1], nbr.r2,
                               p.s6, p.s8, p.a1, p.a2);
        total_energy += -0.5 * c.c6 * damping.value;
        q_adj[i] += -0.5 * c.qi * damping.value;
        q_adj[j] += -0.5 * c.qj * damping.value;
        cn_adj[i] += -0.5 * c.ci * damping.value;
        cn_adj[j] += -0.5 * c.cj * damping.value;
        if (need_deriv) {
          accumulate_pair_deriv(i, j, nbr.vec, -0.5 * c.c6 * damping.derivative, grad_ptr,
                                virial_ptr);
        }
      }
    }
    pair_nbrs.clear();
    pair_nbrs.shrink_to_fit();
    tracker.release(pair_nbrs_bytes);
  }

  // 4. Periodic D4 zero-charge ATM three-body sum (s9 != 0).
  if (p.s9 != 0.0) {
    std::uint64_t atm_weights_bytes = 0u;
    if (!tracker.reserve_array(21u * nat, sizeof(double), &atm_weights_bytes)) return false;
    std::vector<double> w0(7u * nat, 0.0);
    std::vector<double> wc0(7u * nat, 0.0);
    std::vector<double> wq0(7u * nat, 0.0);
    d4_detail::weights(static_cast<int>(nat), z.data(), d4_cn.data(), nullptr, p, d4_tables,
                       w0.data(), wc0.data(), wq0.data());

    std::vector<std::vector<PeriodicNeighbor>> atm_nbrs;
    std::uint64_t atm_nbrs_bytes = 0u;
    if (!build_periodic_neighbors(cell, xyz, nat, p.atm_cutoff, tracker, atm_nbrs, atm_nbrs_bytes,
                                  error)) {
      return false;
    }
    const double atm_cut2 = p.atm_cutoff * p.atm_cutoff;
    constexpr double kOneThird = 1.0 / 3.0;

    for (std::size_t i = 0; i < nat; ++i) {
      const auto& list = atm_nbrs[i];
      for (std::size_t ip = 0; ip < list.size(); ++ip) {
        const auto& nj = list[ip];
        const std::size_t j = nj.atom;
        const auto cij = d4_detail::coefficient(static_cast<int>(i), static_cast<int>(j), z.data(),
                                                d4_tables, w0.data(), wc0.data(), wq0.data());
        const double rij_rad =
            d4_detail::radius(static_cast<int>(i), static_cast<int>(j), z.data(), d4_tables, p);
        for (std::size_t iq = ip + 1u; iq < list.size(); ++iq) {
          const auto& nk = list[iq];
          const std::size_t k = nk.atom;
          const std::array<double, 3> djk{nk.vec[0] - nj.vec[0], nk.vec[1] - nj.vec[1],
                                          nk.vec[2] - nj.vec[2]};
          const double c2 = djk[0] * djk[0] + djk[1] * djk[1] + djk[2] * djk[2];
          if (c2 < 1.0e-12 || c2 > atm_cut2) continue;

          const auto cik =
              d4_detail::coefficient(static_cast<int>(i), static_cast<int>(k), z.data(), d4_tables,
                                     w0.data(), wc0.data(), wq0.data());
          const auto cjk =
              d4_detail::coefficient(static_cast<int>(j), static_cast<int>(k), z.data(), d4_tables,
                                     w0.data(), wc0.data(), wq0.data());
          if (!(cij.c6 > 0.0 && cik.c6 > 0.0 && cjk.c6 > 0.0)) continue;
          const double rik_rad =
              d4_detail::radius(static_cast<int>(i), static_cast<int>(k), z.data(), d4_tables, p);
          const double rjk_rad =
              d4_detail::radius(static_cast<int>(j), static_cast<int>(k), z.data(), d4_tables, p);
          const auto atm = math::atm_response(nj.r2, nk.r2, c2, rij_rad, rik_rad, rjk_rad, cij.c6,
                                              cik.c6, cjk.c6, p.s9);
          total_energy += kOneThird * atm.energy;
          if (need_deriv) {
            accumulate_pair_deriv(i, j, nj.vec, kOneThird * atm.radial[0], grad_ptr, virial_ptr);
            accumulate_pair_deriv(i, k, nk.vec, kOneThird * atm.radial[1], grad_ptr, virial_ptr);
            accumulate_pair_deriv(j, k, djk, kOneThird * atm.radial[2], grad_ptr, virial_ptr);
            cn_adj[i] += kOneThird * (atm.coefficient[0] * cij.ci + atm.coefficient[1] * cik.ci);
            cn_adj[j] += kOneThird * (atm.coefficient[0] * cij.cj + atm.coefficient[2] * cjk.ci);
            cn_adj[k] += kOneThird * (atm.coefficient[1] * cik.cj + atm.coefficient[2] * cjk.cj);
          }
        }
      }
    }
    atm_nbrs.clear();
    atm_nbrs.shrink_to_fit();
    tracker.release(atm_nbrs_bytes);
    tracker.release(atm_weights_bytes);
  }

  // 5. Backpropagate D4 CN adjoints and periodic EEQ charge-response adjoint.
  if (need_deriv) {
    // 5a. D4 CN adjoints.
    for (std::size_t i = 0; i < nat; ++i) {
      if (cn_adj[i] == 0.0) continue;
      for (const auto& nbr : d4_cn_nbrs[i]) {
        double cv = 0.0, dc = 0.0;
        d4_detail::cn_pair(static_cast<int>(i), static_cast<int>(nbr.atom), z.data(), d4_tables,
                           nbr.r, cv, dc);
        double projected[1];
        ::generativeqc::generated::dispersion::radial_scatter(nbr.r, dc * cn_adj[i], projected);
        accumulate_pair_deriv(i, nbr.atom, nbr.vec, projected[0], grad_ptr, virial_ptr);
      }
    }

    // 5b. Adjoint EEQ solve: A^T u = [dE/dq; 0] (A is symmetric, reuse LU).
    std::vector<double> u_sol(static_cast<std::size_t>(m), 0.0);
    for (std::size_t i = 0; i < nat; ++i) u_sol[i] = q_adj[i];
    if (!eeq_detail::lu_solve(a_mat.data(), m, pivots.data(), u_sol.data())) {
      error = "periodic D4-EEQ adjoint solve failed";
      return false;
    }

    // +u^T (db/dlambda) via EEQ CN response.
    for (std::size_t i = 0; i < nat; ++i) {
      const double u_slope = u_sol[i] * rhs_cn_slope[i];
      if (u_slope == 0.0) continue;
      for (const auto& nbr : eeq_cn_nbrs[i]) {
        double count = 0.0, dcount = 0.0;
        eeq_detail::eeq_cn_pair(eeq_tables.elements[z[i] - 1], eeq_tables.elements[z[nbr.atom] - 1],
                                nbr.r, count, dcount);
        double projected[1];
        ::generativeqc::generated::dispersion::radial_scatter(nbr.r, u_slope * dcount, projected);
        accumulate_pair_deriv(i, nbr.atom, nbr.vec, projected[0], grad_ptr, virial_ptr);
      }
    }

    // -u^T (dA_real/dlambda) q.
    for (std::size_t i = 0; i < nat; ++i) {
      const double ri = eeq_tables.charge_elements[z[i] - 1].radius;
      for (const auto& nbr : ewald_nbrs[i]) {
        const std::size_t j = nbr.atom;
        const double rj = eeq_tables.charge_elements[z[j] - 1].radius;
        const double gamma = 1.0 / std::sqrt(ri * ri + rj * rj);
        const double er = eta_ew * nbr.r;
        const double gr = gamma * nbr.r;
        const double d_eta = -(std::erfc(er) + kTwoOverSqrtPi * er * std::exp(-er * er));
        const double d_gam = -(std::erfc(gr) + kTwoOverSqrtPi * gr * std::exp(-gr * gr));
        const double dA_over_r = (d_eta - d_gam) / (nbr.r2 * nbr.r);
        accumulate_pair_deriv(i, j, nbr.vec, -u_sol[i] * q_sol[j] * dA_over_r, grad_ptr,
                              virial_ptr);
      }
    }

    // -u^T (dA_recip/dlambda) q over canonical half-space (+/-G factor 2).
    for (const auto& gv : gvecs) {
      const double coeff = eight_pi_over_v * std::exp(-gv.g2 * inv_4eta2) / gv.g2;
      double sq_re = 0.0, sq_im = 0.0, su_re = 0.0, su_im = 0.0;
      for (std::size_t i = 0; i < nat; ++i) {
        const double gr =
            gv.g[0] * xyz[3u * i] + gv.g[1] * xyz[3u * i + 1u] + gv.g[2] * xyz[3u * i + 2u];
        const double c = std::cos(gr);
        const double s = std::sin(gr);
        cos_gr[i] = c;
        sin_gr[i] = s;
        sq_re += q_sol[i] * c;
        sq_im += q_sol[i] * s;
        su_re += u_sol[i] * c;
        su_im += u_sol[i] * s;
      }
      if (grad_ptr) {
        for (std::size_t k = 0; k < nat; ++k) {
          const double c = cos_gr[k];
          const double s = sin_gr[k];
          const double dphi =
              q_sol[k] * (-su_re * s + su_im * c) + u_sol[k] * (-sq_re * s + sq_im * c);
          const double fac = -coeff * dphi;
          for (int a = 0; a < 3; ++a) {
            (*grad_ptr)[3u * k + static_cast<std::size_t>(a)] += fac * gv.g[a];
          }
        }
      }
      if (virial_ptr) {
        const double e_g = -coeff * (su_re * sq_re + su_im * sq_im);
        const double k_g = 2.0 * (1.0 / gv.g2 + inv_4eta2);
        for (int a = 0; a < 3; ++a) {
          (*virial_ptr)[static_cast<std::size_t>(3 * a + a)] -= e_g;
          for (int b = 0; b < 3; ++b) {
            (*virial_ptr)[static_cast<std::size_t>(3 * a + b)] += e_g * k_g * gv.g[a] * gv.g[b];
          }
        }
      }
    }

    // -u^T (dA_bg/d(eps)) q (vanishes for neutral cells since sum q == 0).
    if (virial_ptr && total_charge != 0.0) {
      double sum_u = 0.0;
      for (std::size_t i = 0; i < nat; ++i) sum_u += u_sol[i];
      const double diag_bg = -(-bg_const) * sum_u * total_charge;
      (*virial_ptr)[0] += diag_bg;
      (*virial_ptr)[4] += diag_bg;
      (*virial_ptr)[8] += diag_bg;
    }
  }

  if (!std::isfinite(total_energy)) {
    error = "periodic D4-EEQ produced non-finite energy";
    return false;
  }
  finalize_result(total_energy, vol, nat, compute_forces, compute_stress, grad, virial, out);
  return true;
}

}  // namespace

bool evaluate_periodic_dispersion(const core::PeriodicCell& cell, const core::System& system,
                                  const methods::named_ks::Dispersion& dispersion,
                                  bool compute_forces, bool compute_stress,
                                  PeriodicDispersionResult& out, std::string& error,
                                  std::uint64_t maximum_bytes, bool* budget_exceeded) {
  if (budget_exceeded != nullptr) *budget_exceeded = false;
  if (dispersion.kind == 0u) {
    out = PeriodicDispersionResult{};
    out.has_forces = compute_forces;
    out.has_stress = compute_stress;
    if (compute_forces) out.forces.assign(3u * system.atoms.size(), 0.0);
    return true;
  }
  const std::size_t nat = system.atoms.size();
  DispersionMemoryTracker tracker(maximum_bytes, budget_exceeded, error);
  if (!tracker.reserve_array(nat, sizeof(std::int32_t)) ||
      !tracker.reserve_array(3u * nat, sizeof(double))) {
    return false;
  }
  std::vector<std::int32_t> z(nat);
  std::vector<double> xyz(3u * nat);
  for (std::size_t i = 0; i < nat; ++i) {
    z[i] = system.atoms[i].atomic_number;
    xyz[3u * i] = system.atoms[i].position[0];
    xyz[3u * i + 1u] = system.atoms[i].position[1];
    xyz[3u * i + 2u] = system.atoms[i].position[2];
  }
  if (dispersion.kind == 1u || dispersion.kind == 2u) {
    return evaluate_periodic_d3(cell, z, xyz, dispersion, compute_forces, compute_stress, tracker,
                                out, error);
  }
  if (dispersion.kind == 3u) {
    return evaluate_periodic_d4_eeq(cell, z, xyz, static_cast<double>(system.charge), dispersion,
                                    compute_forces, compute_stress, tracker, out, error);
  }
  error = "periodic dispersion currently admits only D3(BJ), D3(0), and D4-EEQ";
  return false;
}

}  // namespace generativeqc::dft::dispersion
