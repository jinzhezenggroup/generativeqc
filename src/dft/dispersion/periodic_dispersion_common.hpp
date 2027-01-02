#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "core/periodic_cell.hpp"
#include "core/types.hpp"
#include "dft/dispersion/periodic_dispersion.hpp"

namespace generativeqc::dft::dispersion::periodic_detail {

inline constexpr double kPi = 3.1415926535897932384626433832795;
inline constexpr double kTwoPi = 2.0 * kPi;
inline constexpr double kTwoOverSqrtPi = 1.1283791670955125738961589031215;

// Standard periodic cutoffs (Bohr) matching Grimme dftd3/dftd4 PBC defaults
// when a catalog recipe leaves molecular cutoffs at zero.
inline constexpr double kDefaultPeriodicCnCutoff = 40.0;
inline constexpr double kDefaultPeriodicPairCutoff = 60.0;
inline constexpr double kDefaultPeriodicAtmCutoff = 40.0;

// Tracks simultaneously retained workspace (host and/or device) in periodic
// dispersion and fails closed before exceeding a caller-configured
// maximum_bytes cap.
class DispersionMemoryTracker {
 public:
  explicit DispersionMemoryTracker(std::uint64_t limit_bytes, bool* budget_exceeded,
                                   std::string& error,
                                   const char* context_label = "periodic dispersion") noexcept
      : limit_(limit_bytes),
        budget_exceeded_(budget_exceeded),
        error_(error),
        context_label_(context_label) {}

  bool reserve_bytes(std::uint64_t bytes) {
    if (limit_ == 0u) {
      used_ += bytes;
      return true;
    }
    if (bytes > limit_ || used_ > limit_ - bytes) {
      if (budget_exceeded_ != nullptr) *budget_exceeded_ = true;
      error_ = std::string(context_label_) + " workspace exceeds configured maximum_bytes";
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
      error_ = std::string(context_label_) + " workspace byte count overflowed";
      return false;
    }
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(count) * static_cast<std::uint64_t>(elem_bytes);
    if (!reserve_bytes(bytes)) return false;
    if (charged != nullptr) *charged = bytes;
    return true;
  }

  void release(std::uint64_t bytes) noexcept { used_ = (bytes >= used_) ? 0u : (used_ - bytes); }
  [[nodiscard]] std::uint64_t remaining_bytes() const noexcept {
    if (limit_ == 0u) return std::numeric_limits<std::uint64_t>::max();
    return (used_ >= limit_) ? 0u : (limit_ - used_);
  }
  void mark_budget_exceeded() noexcept {
    if (budget_exceeded_ != nullptr) *budget_exceeded_ = true;
  }

 private:
  std::uint64_t limit_{0u};
  std::uint64_t used_{0u};
  bool* budget_exceeded_{nullptr};
  std::string& error_;
  const char* context_label_{"periodic dispersion"};
};

// Grow `vec` geometrically when full while reserving the new allocation before
// releasing the old buffer so transient coexistence during reallocation never
// exceeds the tracker limit.
template <typename T>
inline bool tracked_vector_ensure_capacity(std::vector<T>& vec, std::size_t initial_cap,
                                           DispersionMemoryTracker& tracker,
                                           std::uint64_t& tracked_bytes) {
  if (vec.size() < vec.capacity()) return true;
  const std::size_t old_cap = vec.capacity();
  const std::size_t new_cap = (old_cap == 0u) ? initial_cap : (old_cap * 2u);
  const std::uint64_t old_bytes =
      static_cast<std::uint64_t>(old_cap) * static_cast<std::uint64_t>(sizeof(T));
  std::uint64_t new_bytes = 0u;
  if (!tracker.reserve_array(new_cap, sizeof(T), &new_bytes)) return false;
  vec.reserve(new_cap);
  tracker.release(old_bytes);
  tracked_bytes += (new_bytes - old_bytes);
  return true;
}

template <typename T>
inline void release_tracked_vector(std::vector<T>& vec) {
  vec.clear();
  vec.shrink_to_fit();
}

// Compute conservative integer lattice translation bounds along each cell axis
// covering a Euclidean sphere of radius `cutoff`.
inline std::array<int, 3> lattice_bounds_for_cutoff(const core::PeriodicCell& cell, double cutoff) {
  std::array<int, 3> n_max{0, 0, 0};
  const auto& b_norms = cell.reciprocal_norms();
  for (int axis = 0; axis < 3; ++axis) {
    n_max[axis] = static_cast<int>(std::ceil(cutoff * b_norms[axis] / kTwoPi)) + 2;
  }
  return n_max;
}

// Enumerate all periodic neighbor pairs (i, (j, T)) != (i, (i, 0)) within
// `cutoff` in canonical (i, j, n0, n1, n2) order.
//
// Uses analytic sphere-chord pruning along the third lattice vector a2 to skip
// empty lattice lines without altering the enumerated set or ordering.
// Precomputes fractional coordinates in O(nat) when the memory budget allows
// it, falling back to on-the-fly cartesian_to_fractional() under tight caps.
template <typename OnAtomStart, typename OnNeighbor>
inline bool enumerate_periodic_neighbors(const core::PeriodicCell& cell,
                                         const std::vector<double>& xyz, std::size_t nat,
                                         double cutoff, DispersionMemoryTracker& tracker,
                                         OnAtomStart&& on_atom_start, OnNeighbor&& on_neighbor,
                                         std::string& error) {
  if (!(cutoff > 0.0)) return true;
  const double cutoff_sq = cutoff * cutoff;
  const auto n_max = lattice_bounds_for_cutoff(cell, cutoff);
  const auto& lat = cell.lattice();

  std::vector<std::array<double, 3>> frac_pos;
  std::uint64_t frac_bytes = 0u;
  if (nat <= std::numeric_limits<std::uint64_t>::max() / sizeof(std::array<double, 3>)) {
    const std::uint64_t need_frac_bytes =
        static_cast<std::uint64_t>(nat) * static_cast<std::uint64_t>(sizeof(std::array<double, 3>));
    if (need_frac_bytes <= tracker.remaining_bytes() &&
        tracker.reserve_array(nat, sizeof(std::array<double, 3>), &frac_bytes)) {
      frac_pos.resize(nat);
      for (std::size_t i = 0; i < nat; ++i) {
        frac_pos[i] =
            cell.cartesian_to_fractional({xyz[3u * i], xyz[3u * i + 1u], xyz[3u * i + 2u]});
      }
    }
  }
  struct ScopedFracRelease {
    DispersionMemoryTracker& tracker;
    std::uint64_t bytes;
    ~ScopedFracRelease() noexcept {
      if (bytes > 0u) tracker.release(bytes);
    }
  } frac_guard{tracker, frac_bytes};

  const double a2x = lat[6];
  const double a2y = lat[7];
  const double a2z = lat[8];
  const double a2_norm2 = a2x * a2x + a2y * a2y + a2z * a2z;
  const double inv_a2_norm2 = (a2_norm2 > 0.0) ? (1.0 / a2_norm2) : 0.0;

  for (std::size_t i = 0; i < nat; ++i) {
    on_atom_start(i);
    const double xi = xyz[3u * i];
    const double yi = xyz[3u * i + 1u];
    const double zi = xyz[3u * i + 2u];
    for (std::size_t j = 0; j < nat; ++j) {
      const double xij = xi - xyz[3u * j];
      const double yij = yi - xyz[3u * j + 1u];
      const double zij = zi - xyz[3u * j + 2u];
      int c0 = 0;
      int c1 = 0;
      int c2 = 0;
      if (!frac_pos.empty()) {
        c0 = static_cast<int>(std::llround(frac_pos[i][0] - frac_pos[j][0]));
        c1 = static_cast<int>(std::llround(frac_pos[i][1] - frac_pos[j][1]));
        c2 = static_cast<int>(std::llround(frac_pos[i][2] - frac_pos[j][2]));
      } else {
        const auto frac_d = cell.cartesian_to_fractional({xij, yij, zij});
        c0 = static_cast<int>(std::llround(frac_d[0]));
        c1 = static_cast<int>(std::llround(frac_d[1]));
        c2 = static_cast<int>(std::llround(frac_d[2]));
      }
      const int n2_min_box = c2 - n_max[2];
      const int n2_max_box = c2 + n_max[2];

      for (int n0 = c0 - n_max[0]; n0 <= c0 + n_max[0]; ++n0) {
        const double b0x = xij - n0 * lat[0];
        const double b0y = yij - n0 * lat[1];
        const double b0z = zij - n0 * lat[2];
        for (int n1 = c1 - n_max[1]; n1 <= c1 + n_max[1]; ++n1) {
          const double bx = b0x - n1 * lat[3];
          const double by = b0y - n1 * lat[4];
          const double bz = b0z - n1 * lat[5];
          // Solve |b - n2 * a2|^2 <= cutoff_sq analytically to prune empty n2
          // lines and bound the innermost loop to the exact sphere chord.
          int n2_lo = n2_min_box;
          int n2_hi = n2_max_box;
          if (inv_a2_norm2 > 0.0) {
            const double b_dot_a2 = bx * a2x + by * a2y + bz * a2z;
            const double b2 = bx * bx + by * by + bz * bz;
            const double d_perp2 = b2 - (b_dot_a2 * b_dot_a2) * inv_a2_norm2;
            if (d_perp2 > cutoff_sq + 1.0e-9) continue;
            const double center_n2 = b_dot_a2 * inv_a2_norm2;
            const double half_span =
                std::sqrt(std::max(0.0, (cutoff_sq - d_perp2) * inv_a2_norm2)) + 1.0e-6;
            n2_lo = std::max(n2_min_box, static_cast<int>(std::floor(center_n2 - half_span)));
            n2_hi = std::min(n2_max_box, static_cast<int>(std::ceil(center_n2 + half_span)));
            if (n2_lo > n2_hi) continue;
          }
          for (int n2 = n2_lo; n2 <= n2_hi; ++n2) {
            if (i == j && n0 == 0 && n1 == 0 && n2 == 0) continue;
            const double dx = bx - n2 * a2x;
            const double dy = by - n2 * a2y;
            const double dz = bz - n2 * a2z;
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (!std::isfinite(r2) || r2 < 1.0e-12) {
              error = "periodic dispersion encountered coincident atomic images";
              return false;
            }
            if (r2 > cutoff_sq) continue;
            if (!on_neighbor(i, j, dx, dy, dz, r2, std::sqrt(r2))) return false;
          }
        }
      }
    }
  }
  return true;
}

// Standard-layout reciprocal lattice vector usable directly on host and device.
struct PeriodicRecipVec {
  double gx{};
  double gy{};
  double gz{};
  double g2{};
};

// Enumerate non-zero reciprocal lattice vectors G with |G| <= g_cut in the
// canonical positive half-space. Inversion symmetry (G and -G yield identical
// even contributions to both the reciprocal EEQ matrix and its coordinate and
// strain derivatives) allows callers to double the reciprocal prefactor.
inline bool build_recip_vectors(const core::PeriodicCell& cell, double g_cut,
                                DispersionMemoryTracker& tracker,
                                std::vector<PeriodicRecipVec>& gvecs,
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
          if (!tracked_vector_ensure_capacity(gvecs, 32u, tracker, tracked_bytes)) {
            return false;
          }
          gvecs.push_back(PeriodicRecipVec{gx, gy, gz, g2});
        }
      }
    }
  }
  return true;
}

struct PeriodicEwaldParameters {
  double eta_ew{};
  double inv_4eta2{};
  double r_cut{};
  double g_cut{};
  double bg_const{};
};

// Choose balanced 3-D Ewald splitting eta_ew ~ sqrt(pi) / V^(1/3), bounded away
// from degenerate values, with real- and reciprocal-space cutoffs ensuring
// erfc(min(eta_ew, min_gamma) * r_cut) < 1e-13.
template <typename RadiusLookup>
inline PeriodicEwaldParameters compute_periodic_ewald_parameters(double volume, std::size_t nat,
                                                                 RadiusLookup&& atom_radius) {
  PeriodicEwaldParameters out{};
  out.eta_ew = std::clamp(std::sqrt(kPi) / std::cbrt(volume), 0.1, 1.5);
  out.inv_4eta2 = 1.0 / (4.0 * out.eta_ew * out.eta_ew);
  double min_gamma = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < nat; ++i) {
    const double rad = atom_radius(i);
    const double gii = 1.0 / std::sqrt(2.0 * rad * rad);
    min_gamma = std::min(min_gamma, gii);
  }
  const double real_kappa = std::min(out.eta_ew, min_gamma);
  out.r_cut = 6.0 / real_kappa;
  out.g_cut = 2.0 * out.eta_ew * 6.0;
  out.bg_const = -kPi / (volume * out.eta_ew * out.eta_ew);
  return out;
}

// Reserve and extract flat atomic-number and Cartesian-coordinate arrays from
// `system` under the shared workspace memory budget.
inline bool extract_system_arrays(const core::System& system, DispersionMemoryTracker& tracker,
                                  std::vector<std::int32_t>& z, std::vector<double>& xyz) {
  const std::size_t nat = system.atoms.size();
  if (!tracker.reserve_array(nat, sizeof(std::int32_t)) ||
      !tracker.reserve_array(3u * nat, sizeof(double))) {
    return false;
  }
  z.resize(nat);
  xyz.resize(3u * nat);
  for (std::size_t i = 0; i < nat; ++i) {
    z[i] = system.atoms[i].atomic_number;
    xyz[3u * i + 0u] = system.atoms[i].position[0];
    xyz[3u * i + 1u] = system.atoms[i].position[1];
    xyz[3u * i + 2u] = system.atoms[i].position[2];
  }
  return true;
}

// Publish energy, forces (-dE/dR), and symmetrized Cauchy stress ((1/V) dE/deps).
inline void finalize_result(double energy, double volume, std::size_t nat, bool compute_forces,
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

}  // namespace generativeqc::dft::dispersion::periodic_detail
