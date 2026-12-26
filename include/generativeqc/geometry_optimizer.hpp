#ifndef GENERATIVEQC_GEOMETRY_OPTIMIZER_HPP
#define GENERATIVEQC_GEOMETRY_OPTIMIZER_HPP

// Native geometry minimum search driven by fully converged analytic forces.
// The callback is the only owner of the electronic method and its provenance.
// Positions, steps: Bohr; energies: Hartree; forces: Hartree/Bohr.
//
// Two entry points are provided:
// - minimize(initial, options, evaluate): self-contained Cartesian L-BFGS with
//   quadratic-interpolated Armijo backtracking (backward-compatible API).
// - minimize(atomic_numbers, initial, options, evaluate): Redundant / Delocalized
//   Internal Coordinates (RIC/DLC) + Lindh (1995) model Hessian + Trust-Radius
//   Rational Function Optimization (RFO) with guarded BFGS/PSB updates, falling
//   back cleanly to Cartesian L-BFGS outside its bounded atom-count or rank regime.
//
// Invariant for downstream consumers (CLI, Web workbench orbital/force caches):
// On normal return, the final callback evaluation ALWAYS corresponds to the
// returned accepted coordinates and energy.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace generativeqc::geometry {

enum class ConstraintKind {
  Distance,  // 2 distinct atom indices (i, j); target in Bohr (> 0)
  Angle,     // 3 distinct atom indices (i, j, k), vertex j; target in radians in (0, pi)
  Dihedral,  // 4 distinct atom indices (i, j, k, l); target in radians (wrapped to (-pi, pi])
};

struct Constraint {
  ConstraintKind kind{ConstraintKind::Distance};
  std::array<int, 4> atoms{};
  std::optional<double> target;  // Bohr (Distance) or radians (Angle/Dihedral); nullopt = initial

  static Constraint distance(int i, int j, std::optional<double> target_bohr = std::nullopt) {
    return {ConstraintKind::Distance, {i, j, 0, 0}, target_bohr};
  }
  static Constraint angle(int i, int j, int k, std::optional<double> target_rad = std::nullopt) {
    return {ConstraintKind::Angle, {i, j, k, 0}, target_rad};
  }
  static Constraint dihedral(int i, int j, int k, int l,
                             std::optional<double> target_rad = std::nullopt) {
    return {ConstraintKind::Dihedral, {i, j, k, l}, target_rad};
  }
};

struct EnergyForces {
  double energy{};
  std::vector<double> forces;
};
struct Options {
  std::size_t max_steps{80};
  double force_tolerance{3e-4};
  double max_atom_step{0.35};
  std::size_t history{8};
  std::size_t max_backtracks{20};
  // Internal-coordinate constraint controls (active when constraints is non-empty).
  double constraint_tolerance{1e-6};                     // max |c_m(q)| in Bohr / rad
  double constraint_min_angle_sin{0.03489949670250097};  // sin(2 deg) near-linear cutoff
  double constraint_rank_tolerance{1e-5};                // min singular value of row-normalized J
  std::size_t max_projection_iterations{60};
  std::vector<Constraint> constraints;
};
struct Result {
  std::vector<double> coordinates;
  double energy{}, max_force{};
  std::size_t steps{}, evaluations{};
  // Tangent-space projected force/gradient metrics and separate constraint residuals.
  // When unconstrained, projected_max_force == max_force and constraint residuals are 0.
  double projected_max_force{};
  double projected_gradient_norm{};
  double constraint_residual_norm{};
  double max_constraint_residual{};
  std::vector<double> constraint_targets;
  std::vector<double> constraint_values;
  std::vector<double> constraint_residuals;
  double constraint_min_singular_value{1.0};
};
struct PreparedConstraints {
  std::vector<double> coordinates;
  std::vector<Constraint> resolved_constraints;
  double constraint_residual_norm{};
  double max_constraint_residual{};
  double min_singular_value{1.0};
};
using Evaluator = std::function<EnergyForces(std::span<const double>)>;

inline double dot(std::span<const double> a, std::span<const double> b) {
  if (a.size() != b.size()) throw std::invalid_argument("geometry vector sizes differ");
  double value = 0;
  for (std::size_t i = 0; i < a.size(); ++i) value += a[i] * b[i];
  return value;
}

inline double maximum_atomic_norm(std::span<const double> v) {
  if (v.empty() || v.size() % 3 != 0)
    throw std::invalid_argument("geometry vectors require three components per atom");
  double maximum = 0;
  for (std::size_t i = 0; i < v.size(); i += 3) {
    const double norm = std::hypot(v[i], v[i + 1], v[i + 2]);
    if (!std::isfinite(norm)) throw std::runtime_error("nonfinite geometry or force norm");
    maximum = std::max(maximum, norm);
  }
  return maximum;
}

namespace detail {

inline constexpr double kBohrPerAngstrom = 1.8897261254578281;
inline constexpr double kPi = std::numbers::pi;
inline constexpr std::size_t kMaxInternalAtoms = 120;

// Pyykko (2009) single-bond covalent radii in Angstrom for Z = 1..118.
inline double covalent_radius_bohr(int z) {
  static constexpr std::array<double, 119> kRadiiAngstrom = {
      1.50,                                                              // 0 (unused)
      0.32, 0.46,                                                        // H, He
      1.33, 1.02, 0.85, 0.75, 0.71, 0.63, 0.64, 0.67,                    // Li..Ne
      1.55, 1.39, 1.26, 1.16, 1.11, 1.03, 0.99, 0.96,                    // Na..Ar
      1.96, 1.71, 1.48, 1.36, 1.34, 1.22, 1.19, 1.16, 1.11, 1.10, 1.12,  // K..Cu
      1.18, 1.24, 1.21, 1.21, 1.16, 1.14, 1.17,                          // Zn..Kr
      2.10, 1.85, 1.63, 1.54, 1.47, 1.38, 1.28, 1.25, 1.25, 1.20, 1.28,  // Rb..Ag
      1.36, 1.42, 1.40, 1.40, 1.36, 1.33, 1.31,                          // Cd..Xe
      2.32, 1.96, 1.80, 1.63, 1.76, 1.74, 1.73, 1.72, 1.68, 1.69, 1.68,  // Cs..Tb
      1.67, 1.66, 1.65, 1.64, 1.70, 1.62, 1.52, 1.46, 1.37, 1.31, 1.29,  // Dy..Os
      1.22, 1.23, 1.24, 1.33, 1.44, 1.44, 1.51, 1.45, 1.47, 1.42,        // Ir..Rn
      2.23, 2.01, 1.86, 1.75, 1.69, 1.70, 1.71, 1.72, 1.66, 1.66, 1.68,  // Fr..Bk
      1.68, 1.65, 1.67, 1.73, 1.76, 1.61, 1.57, 1.49, 1.43, 1.41, 1.34,  // Cf..Hs
      1.29, 1.28, 1.21, 1.22, 1.36, 1.43, 1.62, 1.75, 1.65, 1.57         // Mt..Og
  };
  const double ang = (z >= 1 && z <= 118) ? kRadiiAngstrom[static_cast<std::size_t>(z)] : 1.50;
  return ang * kBohrPerAngstrom;
}

inline int lindh_period(int z) {
  if (z <= 2) return 0;
  if (z <= 10) return 1;
  return 2;
}

// Lindh (1995) Chem. Phys. Lett. 241, 423 exponential pair coupling factor.
inline double lindh_rho(int zi, int zj, double r_bohr) {
  static constexpr double kRef[3][3] = {
      {1.35, 2.10, 2.53},
      {2.10, 2.87, 3.40},
      {2.53, 3.40, 3.40},
  };
  static constexpr double kAlpha[3][3] = {
      {1.0000, 0.3949, 0.3949},
      {0.3949, 0.2800, 0.2800},
      {0.3949, 0.2800, 0.2800},
  };
  const int pi = lindh_period(zi);
  const int pj = lindh_period(zj);
  const double r0 = kRef[pi][pj];
  const double alpha = kAlpha[pi][pj];
  const double exponent = std::clamp(-alpha * (r_bohr * r_bohr - r0 * r0), -7.0, 2.3);
  return std::exp(exponent);
}

using Vec3 = std::array<double, 3>;

inline Vec3 atom_pos(std::span<const double> x, int idx) {
  const std::size_t o = static_cast<std::size_t>(idx) * 3;
  return {x[o], x[o + 1], x[o + 2]};
}
inline Vec3 vsub(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline Vec3 vadd(const Vec3& a, const Vec3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline Vec3 vscale(const Vec3& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
inline double vdot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline Vec3 vcross(const Vec3& a, const Vec3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline double vnorm(const Vec3& a) { return std::hypot(a[0], a[1], a[2]); }

inline double norm2(std::span<const double> v) {
  double s = 0;
  for (double x : v) s += x * x;
  return std::sqrt(s);
}

// Symmetric eigendecomposition via Householder tridiagonalization + implicit QL
// (Bowdler-Martin-Reinsch-Wilkinson / EISPACK tred2 + tql2).
// Input: row-major symmetric n x n matrix `a`.
// Output: eigenvalues in ascending order in `d`; corresponding orthonormal
// eigenvectors stored in columns of `a` (entry (row, col) = a[row * n + col]).
inline bool symmetric_eigen(std::size_t n, std::vector<double>& a, std::vector<double>& d) {
  d.assign(n, 0.0);
  if (n == 0) return true;
  if (n == 1) {
    d[0] = a[0];
    a[0] = 1.0;
    return std::isfinite(d[0]);
  }
  std::vector<double> e(n, 0.0);
  const auto at = [&](std::size_t r, std::size_t c) -> double& { return a[r * n + c]; };

  // Householder reduction to tridiagonal form (tred2).
  for (std::size_t i = n - 1; i > 0; --i) {
    const std::size_t l = i - 1;
    double h = 0.0;
    double scale = 0.0;
    if (l > 0) {
      for (std::size_t k = 0; k <= l; ++k) scale += std::abs(at(i, k));
      if (scale == 0.0) {
        e[i] = at(i, l);
      } else {
        for (std::size_t k = 0; k <= l; ++k) {
          at(i, k) /= scale;
          h += at(i, k) * at(i, k);
        }
        double f = at(i, l);
        double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
        e[i] = scale * g;
        h -= f * g;
        at(i, l) = f - g;
        f = 0.0;
        for (std::size_t j = 0; j <= l; ++j) {
          at(j, i) = at(i, j) / h;
          g = 0.0;
          for (std::size_t k = 0; k <= j; ++k) g += at(j, k) * at(i, k);
          for (std::size_t k = j + 1; k <= l; ++k) g += at(k, j) * at(i, k);
          e[j] = g / h;
          f += e[j] * at(i, j);
        }
        const double hh = f / (h + h);
        for (std::size_t j = 0; j <= l; ++j) {
          f = at(i, j);
          g = e[j] - hh * f;
          e[j] = g;
          for (std::size_t k = 0; k <= j; ++k) at(j, k) -= f * e[k] + g * at(i, k);
        }
      }
    } else {
      e[i] = at(i, l);
    }
    d[i] = h;
  }
  d[0] = 0.0;
  e[0] = 0.0;

  // Accumulate orthogonal transformation matrix Q in `a`.
  for (std::size_t i = 0; i < n; ++i) {
    if (d[i] != 0.0) {
      for (std::size_t j = 0; j < i; ++j) {
        double g = 0.0;
        for (std::size_t k = 0; k < i; ++k) g += at(i, k) * at(k, j);
        for (std::size_t k = 0; k < i; ++k) at(k, j) -= g * at(k, i);
      }
    }
    d[i] = at(i, i);
    at(i, i) = 1.0;
    for (std::size_t j = 0; j < i; ++j) {
      at(j, i) = 0.0;
      at(i, j) = 0.0;
    }
  }

  // Implicit QL iterations with Wilkinson shift (tql2).
  for (std::size_t i = 1; i < n; ++i) e[i - 1] = e[i];
  e[n - 1] = 0.0;
  const double eps = std::numeric_limits<double>::epsilon();

  for (std::size_t l = 0; l < n; ++l) {
    std::size_t iter = 0;
    while (true) {
      std::size_t m = l;
      for (; m + 1 < n; ++m) {
        const double dd = std::abs(d[m]) + std::abs(d[m + 1]);
        if (std::abs(e[m]) <= eps * dd) break;
      }
      if (m == l) break;
      if (++iter > 60) return false;

      double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
      double r = std::hypot(g, 1.0);
      g = d[m] - d[l] + e[l] / (g + std::copysign(r, g));
      double s = 1.0;
      double c = 1.0;
      double p = 0.0;
      for (std::size_t i = m; i-- > l;) {
        double f = s * e[i];
        const double b = c * e[i];
        r = std::hypot(f, g);
        e[i + 1] = r;
        if (r == 0.0) {
          d[i + 1] -= p;
          e[m] = 0.0;
          break;
        }
        s = f / r;
        c = g / r;
        g = d[i + 1] - p;
        r = (d[i] - g) * s + 2.0 * c * b;
        p = s * r;
        d[i + 1] = g + p;
        g = c * r - b;
        for (std::size_t k = 0; k < n; ++k) {
          f = at(k, i + 1);
          at(k, i + 1) = s * at(k, i) + c * f;
          at(k, i) = c * at(k, i) - s * f;
        }
      }
      if (r != 0.0 || iter == 0) {
        d[l] -= p;
        e[l] = g;
        e[m] = 0.0;
      }
    }
  }

  // Sort eigenvalues ascending and permute eigenvector columns to match.
  for (std::size_t i = 0; i + 1 < n; ++i) {
    std::size_t k = i;
    double p = d[i];
    for (std::size_t j = i + 1; j < n; ++j) {
      if (d[j] < p) {
        k = j;
        p = d[j];
      }
    }
    if (k != i) {
      d[k] = d[i];
      d[i] = p;
      for (std::size_t j = 0; j < n; ++j) std::swap(at(j, i), at(j, k));
    }
  }
  return std::all_of(d.begin(), d.end(), [](double v) { return std::isfinite(v); });
}

// Lower-triangular Cholesky factorization A = L L^T in-place (row-major).
// Returns false if any diagonal pivot falls below min_pivot (ill-conditioned metric).
inline bool cholesky_factor(std::size_t n, std::vector<double>& a, double min_pivot) {
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      double sum = a[i * n + j];
      for (std::size_t k = 0; k < j; ++k) sum -= a[i * n + k] * a[j * n + k];
      if (i == j) {
        if (!(sum > min_pivot) || !std::isfinite(sum)) return false;
        a[i * n + i] = std::sqrt(sum);
      } else {
        a[i * n + j] = sum / a[j * n + j];
      }
    }
    for (std::size_t j = i + 1; j < n; ++j) a[i * n + j] = 0.0;
  }
  return true;
}

inline std::vector<double> cholesky_solve(std::size_t n, const std::vector<double>& l,
                                          std::span<const double> b) {
  std::vector<double> x(b.begin(), b.end());
  for (std::size_t i = 0; i < n; ++i) {
    double sum = x[i];
    for (std::size_t k = 0; k < i; ++k) sum -= l[i * n + k] * x[k];
    x[i] = sum / l[i * n + i];
  }
  for (std::size_t i = n; i-- > 0;) {
    double sum = x[i];
    for (std::size_t k = i + 1; k < n; ++k) sum -= l[k * n + i] * x[k];
    x[i] = sum / l[i * n + i];
  }
  return x;
}

// Primitive internal coordinate descriptor and sparse Wilson B-matrix row.
struct Primitive {
  enum class Kind { Bond, Angle, LinearBend, Torsion };
  Kind kind{Kind::Bond};
  std::array<int, 4> atoms{};
  Vec3 axis{};          // Fixed orthonormal bend axis for LinearBend.
  bool is_auxiliary{};  // MST inter-fragment bridge or rank-completion pair.
  bool is_improper{};   // Out-of-plane improper torsion on a tricoordinate center.
};

struct SparseRow {
  int count{};
  std::array<int, 4> atoms{};
  std::array<Vec3, 4> deriv{};
};

// Evaluate primitive coordinate value q(x) and optional analytical Cartesian
// gradient row (Wilson B-matrix row). Returns false if geometry is singular for
// this primitive (e.g., zero bond length or collinear angle in a regular bend/torsion).
inline bool eval_primitive(const Primitive& p, std::span<const double> x, double& value,
                           SparseRow* row) {
  constexpr double kMinDist = 1e-8;
  constexpr double kMinSin = 1e-4;

  switch (p.kind) {
    case Primitive::Kind::Bond: {
      const Vec3 d = vsub(atom_pos(x, p.atoms[0]), atom_pos(x, p.atoms[1]));
      const double r = vnorm(d);
      if (!(r > kMinDist)) return false;
      value = r;
      if (row) {
        const Vec3 u = vscale(d, 1.0 / r);
        row->count = 2;
        row->atoms[0] = p.atoms[0];
        row->atoms[1] = p.atoms[1];
        row->deriv[0] = u;
        row->deriv[1] = vscale(u, -1.0);
      }
      return true;
    }
    case Primitive::Kind::Angle: {
      const Vec3 du = vsub(atom_pos(x, p.atoms[0]), atom_pos(x, p.atoms[1]));
      const Vec3 dv = vsub(atom_pos(x, p.atoms[2]), atom_pos(x, p.atoms[1]));
      const double ru = vnorm(du);
      const double rv = vnorm(dv);
      if (!(ru > kMinDist && rv > kMinDist)) return false;
      const Vec3 u = vscale(du, 1.0 / ru);
      const Vec3 v = vscale(dv, 1.0 / rv);
      const double cos_t = std::clamp(vdot(u, v), -1.0, 1.0);
      const double sin_t = vnorm(vcross(u, v));
      if (!(sin_t > kMinSin)) return false;
      value = std::atan2(sin_t, cos_t);
      if (row) {
        const Vec3 gi = vscale(vsub(vscale(u, cos_t), v), 1.0 / (ru * sin_t));
        const Vec3 gk = vscale(vsub(vscale(v, cos_t), u), 1.0 / (rv * sin_t));
        row->count = 3;
        row->atoms[0] = p.atoms[0];
        row->atoms[1] = p.atoms[1];
        row->atoms[2] = p.atoms[2];
        row->deriv[0] = gi;
        row->deriv[1] = vscale(vadd(gi, gk), -1.0);
        row->deriv[2] = gk;
      }
      return true;
    }
    case Primitive::Kind::LinearBend: {
      // Nonsingular linear bend coordinate q = p . (u x v), which equals
      // +/- sin(pi - theta) ~ (pi - theta) radians near linearity with exact
      // analytical derivatives and zero 1/sin(theta) division.
      const Vec3 du = vsub(atom_pos(x, p.atoms[0]), atom_pos(x, p.atoms[1]));
      const Vec3 dv = vsub(atom_pos(x, p.atoms[2]), atom_pos(x, p.atoms[1]));
      const double ru = vnorm(du);
      const double rv = vnorm(dv);
      if (!(ru > kMinDist && rv > kMinDist)) return false;
      const Vec3 u = vscale(du, 1.0 / ru);
      const Vec3 v = vscale(dv, 1.0 / rv);
      const double q = vdot(p.axis, vcross(u, v));
      value = q;
      if (row) {
        const Vec3 vxp = vcross(v, p.axis);
        const Vec3 pxu = vcross(p.axis, u);
        const Vec3 gi = vscale(vsub(vxp, vscale(u, q)), 1.0 / ru);
        const Vec3 gk = vscale(vsub(pxu, vscale(v, q)), 1.0 / rv);
        row->count = 3;
        row->atoms[0] = p.atoms[0];
        row->atoms[1] = p.atoms[1];
        row->atoms[2] = p.atoms[2];
        row->deriv[0] = gi;
        row->deriv[1] = vscale(vadd(gi, gk), -1.0);
        row->deriv[2] = gk;
      }
      return true;
    }
    case Primitive::Kind::Torsion: {
      // Blondel & Karplus (1996) singularity-free dihedral angle and exact
      // analytical derivatives (no 1/sin(phi) or 1/cos(phi) division).
      const Vec3 u = vsub(atom_pos(x, p.atoms[0]), atom_pos(x, p.atoms[1]));
      const Vec3 w = vsub(atom_pos(x, p.atoms[2]), atom_pos(x, p.atoms[1]));
      const Vec3 v = vsub(atom_pos(x, p.atoms[3]), atom_pos(x, p.atoms[2]));
      const double ru = vnorm(u);
      const double rw = vnorm(w);
      const double rv = vnorm(v);
      if (!(ru > kMinDist && rw > kMinDist && rv > kMinDist)) return false;
      const Vec3 m = vcross(u, w);
      const Vec3 n = vcross(v, w);
      const double m2 = vdot(m, m);
      const double n2 = vdot(n, n);
      const double sin1 = std::sqrt(m2) / (ru * rw);
      const double sin2 = std::sqrt(n2) / (rv * rw);
      if (!(sin1 > kMinSin && sin2 > kMinSin)) return false;
      value = std::atan2(rw * vdot(u, n), vdot(m, n));
      if (row) {
        const double inv_w2 = 1.0 / (rw * rw);
        const Vec3 gi = vscale(m, rw / m2);
        const Vec3 gl = vscale(n, -rw / n2);
        const double uw = vdot(u, w) * inv_w2;
        const double vw = vdot(v, w) * inv_w2;
        const Vec3 gj = vadd(vscale(gi, uw - 1.0), vscale(gl, vw));
        const Vec3 gk = vadd(vscale(gi, -uw), vscale(gl, -(vw + 1.0)));
        row->count = 4;
        row->atoms[0] = p.atoms[0];
        row->atoms[1] = p.atoms[1];
        row->atoms[2] = p.atoms[2];
        row->atoms[3] = p.atoms[3];
        row->deriv[0] = gi;
        row->deriv[1] = gj;
        row->deriv[2] = gk;
        row->deriv[3] = gl;
      }
      return true;
    }
  }
  return false;
}

inline double primitive_diff(const Primitive& p, double q_new, double q_old) {
  const double d = q_new - q_old;
  if (p.kind == Primitive::Kind::Torsion) return std::remainder(d, 2.0 * kPi);
  return d;
}

inline double lindh_stiffness(const Primitive& p, std::span<const int> z,
                              std::span<const double> x) {
  const auto dist = [&](int a, int b) { return vnorm(vsub(atom_pos(x, a), atom_pos(x, b))); };
  switch (p.kind) {
    case Primitive::Kind::Bond: {
      const double rho =
          lindh_rho(z[static_cast<std::size_t>(p.atoms[0])],
                    z[static_cast<std::size_t>(p.atoms[1])], dist(p.atoms[0], p.atoms[1]));
      return std::max(p.is_auxiliary ? 0.02 : 0.05, 0.45 * rho);
    }
    case Primitive::Kind::Angle:
    case Primitive::Kind::LinearBend: {
      const double r1 =
          lindh_rho(z[static_cast<std::size_t>(p.atoms[0])],
                    z[static_cast<std::size_t>(p.atoms[1])], dist(p.atoms[0], p.atoms[1]));
      const double r2 =
          lindh_rho(z[static_cast<std::size_t>(p.atoms[1])],
                    z[static_cast<std::size_t>(p.atoms[2])], dist(p.atoms[1], p.atoms[2]));
      return std::max(0.02, 0.15 * r1 * r2);
    }
    case Primitive::Kind::Torsion: {
      if (p.is_improper) {
        // Atoms are (a, b, center=j, c) where center j is bonded to a, b, c.
        const int j = p.atoms[2];
        const double ra = lindh_rho(z[static_cast<std::size_t>(j)],
                                    z[static_cast<std::size_t>(p.atoms[0])], dist(j, p.atoms[0]));
        const double rb = lindh_rho(z[static_cast<std::size_t>(j)],
                                    z[static_cast<std::size_t>(p.atoms[1])], dist(j, p.atoms[1]));
        const double rc = lindh_rho(z[static_cast<std::size_t>(j)],
                                    z[static_cast<std::size_t>(p.atoms[3])], dist(j, p.atoms[3]));
        return std::max(0.02, 0.045 * ra * rb * rc);
      }
      const double r1 =
          lindh_rho(z[static_cast<std::size_t>(p.atoms[0])],
                    z[static_cast<std::size_t>(p.atoms[1])], dist(p.atoms[0], p.atoms[1]));
      const double r2 =
          lindh_rho(z[static_cast<std::size_t>(p.atoms[1])],
                    z[static_cast<std::size_t>(p.atoms[2])], dist(p.atoms[1], p.atoms[2]));
      const double r3 =
          lindh_rho(z[static_cast<std::size_t>(p.atoms[2])],
                    z[static_cast<std::size_t>(p.atoms[3])], dist(p.atoms[2], p.atoms[3]));
      return std::max(0.005, 0.005 * r1 * r2 * r3);
    }
  }
  return 0.05;
}

// Compute expected number of vibrational degrees of freedom (3N - 5 for linear,
// 3N - 6 for nonlinear) from the 3x3 coordinate covariance tensor.
inline std::size_t expected_vibrational_rank(std::size_t natoms, std::span<const double> x) {
  if (natoms <= 1) return 0;
  if (natoms == 2) return 1;
  Vec3 mean{0.0, 0.0, 0.0};
  for (std::size_t a = 0; a < natoms; ++a) {
    mean[0] += x[3 * a];
    mean[1] += x[3 * a + 1];
    mean[2] += x[3 * a + 2];
  }
  const double inv_n = 1.0 / static_cast<double>(natoms);
  mean = vscale(mean, inv_n);
  std::vector<double> cov(9, 0.0);
  for (std::size_t a = 0; a < natoms; ++a) {
    const double dx[3] = {x[3 * a] - mean[0], x[3 * a + 1] - mean[1], x[3 * a + 2] - mean[2]};
    for (std::size_t r = 0; r < 3; ++r)
      for (std::size_t c = 0; c < 3; ++c) cov[r * 3 + c] += dx[r] * dx[c];
  }
  std::vector<double> eig;
  if (!symmetric_eigen(3, cov, eig)) return 3 * natoms - 6;
  const double trace = eig[0] + eig[1] + eig[2];
  std::size_t spatial_rank = 0;
  for (double v : eig)
    if (v > 1e-8 * std::max(trace, 1.0)) ++spatial_rank;
  return (spatial_rank <= 1) ? (3 * natoms - 5) : (3 * natoms - 6);
}

struct InternalSystem {
  std::vector<Primitive> primitives;
  std::size_t n_cart{};
  std::size_t m{};            // Active delocalized subspace dimension.
  std::vector<double> u_mat;  // N_prim x m (row-major), orthonormal columns.
};

// Build C = B^T B in O(N_prim) exploiting sparsity (each primitive row touches <= 4 atoms).
// Diagonalizing the smaller 3N x 3N matrix B^T B instead of N_prim x N_prim G = B B^T
// yields the exact same nonzero eigenvalues sigma_k^2 and delocalized basis vectors
// u_k = (1 / sigma_k) B v_k at a fraction of the cost and memory.
inline void accumulate_btb(std::size_t n_cart, const std::vector<SparseRow>& rows,
                           std::vector<double>& c_mat) {
  c_mat.assign(n_cart * n_cart, 0.0);
  for (const auto& row : rows) {
    for (int a = 0; a < row.count; ++a) {
      const std::size_t ra = static_cast<std::size_t>(row.atoms[a]) * 3;
      const Vec3& ga = row.deriv[a];
      for (int b = a; b < row.count; ++b) {
        const std::size_t rb = static_cast<std::size_t>(row.atoms[b]) * 3;
        const Vec3& gb = row.deriv[b];
        for (std::size_t i = 0; i < 3; ++i) {
          for (std::size_t j = 0; j < 3; ++j) {
            const double val = ga[i] * gb[j];
            c_mat[(ra + i) * n_cart + (rb + j)] += val;
            if (a != b) c_mat[(rb + j) * n_cart + (ra + i)] += val;
          }
        }
      }
    }
  }
}

inline std::optional<InternalSystem> build_internal_system(std::span<const int> z,
                                                           std::span<const double> x) {
  const std::size_t natoms = z.size();
  const std::size_t n_cart = 3 * natoms;
  const std::size_t target_rank = expected_vibrational_rank(natoms, x);
  if (target_rank == 0) return std::nullopt;

  std::vector<double> radii(natoms);
  for (std::size_t i = 0; i < natoms; ++i) radii[i] = covalent_radius_bohr(z[i]);

  // 1. Detect covalent bonds (scale 1.30x sum of covalent radii) + Union-Find connectivity.
  std::vector<int> parent(natoms);
  std::iota(parent.begin(), parent.end(), 0);
  const auto find_root = [&](int v) {
    while (parent[static_cast<std::size_t>(v)] != v) {
      parent[static_cast<std::size_t>(v)] =
          parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(v)])];
      v = parent[static_cast<std::size_t>(v)];
    }
    return v;
  };
  const auto unite = [&](int a, int b) {
    a = find_root(a);
    b = find_root(b);
    if (a == b) return false;
    parent[static_cast<std::size_t>(b)] = a;
    return true;
  };

  struct PairCandidate {
    int i{}, j{};
    double dist{};
    double scaled{};
  };
  std::vector<PairCandidate> non_bonded;
  std::vector<std::vector<int>> adj(natoms);
  std::vector<std::vector<char>> bonded(natoms, std::vector<char>(natoms, 0));
  std::vector<Primitive> prims;
  std::size_t components = natoms;

  for (std::size_t i = 0; i < natoms; ++i) {
    for (std::size_t j = i + 1; j < natoms; ++j) {
      const double r =
          vnorm(vsub(atom_pos(x, static_cast<int>(i)), atom_pos(x, static_cast<int>(j))));
      if (!(r > 1e-6)) return std::nullopt;
      const double rsum = radii[i] + radii[j];
      if (r <= 1.30 * rsum) {
        bonded[i][j] = bonded[j][i] = 1;
        adj[i].push_back(static_cast<int>(j));
        adj[j].push_back(static_cast<int>(i));
        Primitive p;
        p.kind = Primitive::Kind::Bond;
        p.atoms = {static_cast<int>(i), static_cast<int>(j), 0, 0};
        prims.push_back(p);
        if (unite(static_cast<int>(i), static_cast<int>(j))) --components;
      } else {
        non_bonded.push_back({static_cast<int>(i), static_cast<int>(j), r, r / rsum});
      }
    }
  }

  // 2. Connect disconnected fragments via minimum spanning tree (Kruskal on scaled distance).
  std::sort(non_bonded.begin(), non_bonded.end(),
            [](const PairCandidate& a, const PairCandidate& b) { return a.scaled < b.scaled; });
  if (components > 1) {
    for (const auto& cand : non_bonded) {
      if (unite(cand.i, cand.j)) {
        bonded[static_cast<std::size_t>(cand.i)][static_cast<std::size_t>(cand.j)] = 1;
        bonded[static_cast<std::size_t>(cand.j)][static_cast<std::size_t>(cand.i)] = 1;
        adj[static_cast<std::size_t>(cand.i)].push_back(cand.j);
        adj[static_cast<std::size_t>(cand.j)].push_back(cand.i);
        Primitive p;
        p.kind = Primitive::Kind::Bond;
        p.atoms = {cand.i, cand.j, 0, 0};
        p.is_auxiliary = true;
        prims.push_back(p);
        if (--components == 1) break;
      }
    }
  }

  // Helper to compute angle i-j-k in radians.
  const auto bond_angle = [&](int i, int j, int k) {
    const Vec3 u = vsub(atom_pos(x, i), atom_pos(x, j));
    const Vec3 v = vsub(atom_pos(x, k), atom_pos(x, j));
    const double ru = vnorm(u);
    const double rv = vnorm(v);
    if (!(ru > 1e-8 && rv > 1e-8)) return 0.0;
    const Vec3 uh = vscale(u, 1.0 / ru);
    const Vec3 vh = vscale(v, 1.0 / rv);
    return std::atan2(vnorm(vcross(uh, vh)), std::clamp(vdot(uh, vh), -1.0, 1.0));
  };

  constexpr double kLinearThreshold = 175.0 * kPi / 180.0;
  constexpr double kMinAngleThreshold = 5.0 * kPi / 180.0;

  // 3. Bond angles and orthogonal linear-bend pairs for near-linear triplets.
  for (std::size_t j = 0; j < natoms; ++j) {
    const auto& nbrs = adj[j];
    for (std::size_t a = 0; a < nbrs.size(); ++a) {
      for (std::size_t b = a + 1; b < nbrs.size(); ++b) {
        const int i = nbrs[a];
        const int k = nbrs[b];
        const double theta = bond_angle(i, static_cast<int>(j), k);
        if (theta >= kLinearThreshold) {
          Vec3 axis_u = vsub(atom_pos(x, i), atom_pos(x, static_cast<int>(j)));
          axis_u = vscale(axis_u, 1.0 / vnorm(axis_u));
          Vec3 ref{1.0, 0.0, 0.0};
          if (std::abs(axis_u[0]) > 0.8) ref = {0.0, 1.0, 0.0};
          Vec3 p1 = vcross(axis_u, ref);
          p1 = vscale(p1, 1.0 / vnorm(p1));
          Vec3 p2 = vcross(axis_u, p1);
          p2 = vscale(p2, 1.0 / vnorm(p2));
          Primitive lb1, lb2;
          lb1.kind = lb2.kind = Primitive::Kind::LinearBend;
          lb1.atoms = lb2.atoms = {i, static_cast<int>(j), k, 0};
          lb1.axis = p1;
          lb2.axis = p2;
          prims.push_back(lb1);
          prims.push_back(lb2);
        } else if (theta > kMinAngleThreshold) {
          Primitive ang;
          ang.kind = Primitive::Kind::Angle;
          ang.atoms = {i, static_cast<int>(j), k, 0};
          prims.push_back(ang);
        }
      }
    }
  }

  // 4. Proper torsions along every undirected bond j < k.
  const std::size_t num_bonds = prims.size();  // Upper bound; we iterate adj for j < k.
  (void)num_bonds;
  for (std::size_t j = 0; j < natoms; ++j) {
    for (int k : adj[j]) {
      if (static_cast<std::size_t>(k) <= j) continue;
      for (int i : adj[j]) {
        if (i == k) continue;
        const double t1 = bond_angle(i, static_cast<int>(j), k);
        if (t1 <= kMinAngleThreshold || t1 >= kLinearThreshold) continue;
        for (int l : adj[static_cast<std::size_t>(k)]) {
          if (l == static_cast<int>(j) || l == i) continue;
          const double t2 = bond_angle(static_cast<int>(j), k, l);
          if (t2 <= kMinAngleThreshold || t2 >= kLinearThreshold) continue;
          Primitive tor;
          tor.kind = Primitive::Kind::Torsion;
          tor.atoms = {i, static_cast<int>(j), k, l};
          prims.push_back(tor);
        }
      }
    }
  }

  // 5. Improper out-of-plane torsions for degree-3 centers (ensures full rank on
  // planar tricoordinate centers such as H2CO, BF3, carbonyls, and aromatic carbons).
  for (std::size_t j = 0; j < natoms; ++j) {
    if (adj[j].size() != 3) continue;
    const int n0 = adj[j][0];
    const int n1 = adj[j][1];
    const int n2 = adj[j][2];
    const std::array<std::array<int, 4>, 3> perms = {{
        {n0, n1, static_cast<int>(j), n2},
        {n1, n2, static_cast<int>(j), n0},
        {n2, n0, static_cast<int>(j), n1},
    }};
    for (const auto& q : perms) {
      const double t1 = bond_angle(q[0], q[1], q[2]);
      const double t2 = bond_angle(q[1], q[2], q[3]);
      if (t1 > kMinAngleThreshold && t1 < kLinearThreshold && t2 > kMinAngleThreshold &&
          t2 < kLinearThreshold) {
        Primitive imp;
        imp.kind = Primitive::Kind::Torsion;
        imp.atoms = q;
        imp.is_improper = true;
        prims.push_back(imp);
        break;
      }
    }
  }

  // Assemble sparse B, diagonalize B^T B, and verify full vibrational rank.
  std::vector<SparseRow> rows;
  std::vector<double> c_mat;
  std::vector<double> eigvals;
  std::size_t active_rank = 0;

  const auto evaluate_rank = [&]() -> bool {
    rows.resize(prims.size());
    for (std::size_t r = 0; r < prims.size(); ++r) {
      double dummy = 0.0;
      if (!eval_primitive(prims[r], x, dummy, &rows[r])) return false;
    }
    accumulate_btb(n_cart, rows, c_mat);
    if (!symmetric_eigen(n_cart, c_mat, eigvals)) return false;
    const double lmax = eigvals.empty() ? 0.0 : eigvals.back();
    const double tol = std::max(1e-8, 1e-10 * lmax);
    active_rank = 0;
    for (double v : eigvals)
      if (v > tol) ++active_rank;
    return true;
  };

  if (!evaluate_rank()) return std::nullopt;

  // 6. Rank-completion safeguard for planar non-covalent complexes / unusual topologies:
  // add shortest non-bonded pair distances (and improper torsion if still planar-deficient).
  if (active_rank < target_rank) {
    std::size_t added = 0;
    const std::size_t max_extra = std::min<std::size_t>(non_bonded.size(), 3 * natoms);
    for (const auto& cand : non_bonded) {
      if (bonded[static_cast<std::size_t>(cand.i)][static_cast<std::size_t>(cand.j)]) continue;
      Primitive p;
      p.kind = Primitive::Kind::Bond;
      p.atoms = {cand.i, cand.j, 0, 0};
      p.is_auxiliary = true;
      prims.push_back(p);
      ++added;
      if (added % 4 == 0 || added == max_extra) {
        if (!evaluate_rank()) return std::nullopt;
        if (active_rank >= target_rank) break;
      }
      if (added >= max_extra) break;
    }
    if (active_rank < target_rank && natoms >= 4) {
      // Try adding non-collinear improper torsions across shortest quadruples.
      for (std::size_t a = 0; a < natoms && active_rank < target_rank; ++a) {
        for (std::size_t b = a + 1; b < natoms && active_rank < target_rank; ++b) {
          for (std::size_t c = b + 1; c < natoms && active_rank < target_rank; ++c) {
            for (std::size_t d = c + 1; d < natoms && active_rank < target_rank; ++d) {
              const int ia = static_cast<int>(a);
              const int ib = static_cast<int>(b);
              const int ic = static_cast<int>(c);
              const int id = static_cast<int>(d);
              const double t1 = bond_angle(ia, ib, ic);
              const double t2 = bond_angle(ib, ic, id);
              if (t1 > kMinAngleThreshold && t1 < kLinearThreshold && t2 > kMinAngleThreshold &&
                  t2 < kLinearThreshold) {
                Primitive imp;
                imp.kind = Primitive::Kind::Torsion;
                imp.atoms = {ia, ib, ic, id};
                imp.is_improper = true;
                prims.push_back(imp);
                if (!evaluate_rank()) return std::nullopt;
              }
            }
          }
        }
      }
    }
  }

  if (active_rank < target_rank || active_rank == 0) return std::nullopt;

  // 7. Construct delocalized basis U (N_prim x m): u_k = (1 / sigma_k) B v_k
  // for the top `m = active_rank` eigenmodes of C = B^T B.
  const std::size_t n_prim = prims.size();
  const std::size_t m = active_rank;
  const std::size_t col_offset = n_cart - m;
  InternalSystem sys;
  sys.primitives = std::move(prims);
  sys.n_cart = n_cart;
  sys.m = m;
  sys.u_mat.assign(n_prim * m, 0.0);

  for (std::size_t col = 0; col < m; ++col) {
    const std::size_t eig_idx = col_offset + col;
    const double inv_sigma = 1.0 / std::sqrt(eigvals[eig_idx]);
    double col_norm2 = 0.0;
    for (std::size_t r = 0; r < n_prim; ++r) {
      double acc = 0.0;
      const auto& row = rows[r];
      for (int a = 0; a < row.count; ++a) {
        const std::size_t base = static_cast<std::size_t>(row.atoms[a]) * 3;
        acc += row.deriv[a][0] * c_mat[(base + 0) * n_cart + eig_idx] +
               row.deriv[a][1] * c_mat[(base + 1) * n_cart + eig_idx] +
               row.deriv[a][2] * c_mat[(base + 2) * n_cart + eig_idx];
      }
      const double val = acc * inv_sigma;
      sys.u_mat[r * m + col] = val;
      col_norm2 += val * val;
    }
    if (!(col_norm2 > 1e-12)) return std::nullopt;
    const double inv_n = 1.0 / std::sqrt(col_norm2);
    for (std::size_t r = 0; r < n_prim; ++r) sys.u_mat[r * m + col] *= inv_n;
  }
  return sys;
}

// Compute H_s = U^T diag(k_Lindh) U in delocalized coordinates.
inline std::vector<double> build_lindh_hessian(const InternalSystem& sys, std::span<const int> z,
                                               std::span<const double> x) {
  const std::size_t n_prim = sys.primitives.size();
  const std::size_t m = sys.m;
  std::vector<double> h(m * m, 0.0);
  for (std::size_t r = 0; r < n_prim; ++r) {
    const double kr = lindh_stiffness(sys.primitives[r], z, x);
    const double* ur = &sys.u_mat[r * m];
    for (std::size_t i = 0; i < m; ++i) {
      const double kuri = kr * ur[i];
      for (std::size_t j = i; j < m; ++j) h[i * m + j] += kuri * ur[j];
    }
  }
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < i; ++j) h[i * m + j] = h[j * m + i];
  return h;
}

// Check whether any active regular Angle or Torsion has approached collinearity
// (with 1-degree hysteresis relative to the 175-degree build cutoff to avoid
// oscillation) so the optimizer can cleanly swap in nonsingular LinearBend modes.
inline bool needs_coordinate_refresh(const InternalSystem& sys, std::span<const double> x) {
  constexpr double kRefreshSin = 0.0697564737441253;  // sin(4 deg)
  const auto sin_angle = [&](int i, int j, int k) {
    const Vec3 du = vsub(atom_pos(x, i), atom_pos(x, j));
    const Vec3 dv = vsub(atom_pos(x, k), atom_pos(x, j));
    const double ru = vnorm(du);
    const double rv = vnorm(dv);
    if (!(ru > 1e-8 && rv > 1e-8)) return 0.0;
    return vnorm(vcross(du, dv)) / (ru * rv);
  };
  for (const auto& p : sys.primitives) {
    if (p.kind == Primitive::Kind::Angle) {
      if (sin_angle(p.atoms[0], p.atoms[1], p.atoms[2]) < kRefreshSin) return true;
    } else if (p.kind == Primitive::Kind::Torsion) {
      if (sin_angle(p.atoms[0], p.atoms[1], p.atoms[2]) < kRefreshSin ||
          sin_angle(p.atoms[1], p.atoms[2], p.atoms[3]) < kRefreshSin)
        return true;
    }
  }
  return false;
}

// Evaluate primitive values q(x), delocalized Jacobian B_s = U^T B(x) (m x 3N),
// and Cholesky factor of metric G_s = B_s B_s^T (m x m).
inline bool evaluate_delocalized_state(const InternalSystem& sys, std::span<const double> x,
                                       std::vector<double>& q_cur, std::vector<double>& b_s,
                                       std::vector<double>& g_chol) {
  const std::size_t n_prim = sys.primitives.size();
  const std::size_t m = sys.m;
  const std::size_t n_cart = sys.n_cart;
  q_cur.resize(n_prim);
  b_s.assign(m * n_cart, 0.0);

  for (std::size_t r = 0; r < n_prim; ++r) {
    SparseRow row;
    if (!eval_primitive(sys.primitives[r], x, q_cur[r], &row)) return false;
    const double* ur = &sys.u_mat[r * m];
    for (int a = 0; a < row.count; ++a) {
      const std::size_t base = static_cast<std::size_t>(row.atoms[a]) * 3;
      const Vec3& g = row.deriv[a];
      for (std::size_t i = 0; i < m; ++i) {
        const double u = ur[i];
        double* dst = &b_s[i * n_cart + base];
        dst[0] += u * g[0];
        dst[1] += u * g[1];
        dst[2] += u * g[2];
      }
    }
  }

  g_chol.assign(m * m, 0.0);
  for (std::size_t i = 0; i < m; ++i) {
    const double* bi = &b_s[i * n_cart];
    for (std::size_t j = 0; j <= i; ++j) {
      const double* bj = &b_s[j * n_cart];
      double sum = 0.0;
      for (std::size_t k = 0; k < n_cart; ++k) sum += bi[k] * bj[k];
      g_chol[i * m + j] = sum;
      g_chol[j * m + i] = sum;
    }
  }
  return cholesky_factor(m, g_chol, 1e-8);
}

// Compute delocalized gradient g_s = G_s^{-1} (B_s g_x).
inline std::vector<double> project_gradient(std::size_t m, std::size_t n_cart,
                                            const std::vector<double>& b_s,
                                            const std::vector<double>& g_chol,
                                            std::span<const double> g_x) {
  std::vector<double> bg(m, 0.0);
  for (std::size_t i = 0; i < m; ++i) {
    double sum = 0.0;
    const double* bi = &b_s[i * n_cart];
    for (std::size_t k = 0; k < n_cart; ++k) sum += bi[k] * g_x[k];
    bg[i] = sum;
  }
  return cholesky_solve(m, g_chol, bg);
}

// Compute delocalized displacement U^T wrap(q_new - q_old).
inline std::vector<double> project_primitive_diff(const InternalSystem& sys,
                                                  const std::vector<double>& q_new,
                                                  const std::vector<double>& q_old) {
  const std::size_t n_prim = sys.primitives.size();
  const std::size_t m = sys.m;
  std::vector<double> ds(m, 0.0);
  for (std::size_t r = 0; r < n_prim; ++r) {
    const double dq = primitive_diff(sys.primitives[r], q_new[r], q_old[r]);
    const double* ur = &sys.u_mat[r * m];
    for (std::size_t i = 0; i < m; ++i) ds[i] += ur[i] * dq;
  }
  return ds;
}

// Iterative back-transformation solving U^T wrap(q(x) - q0) = delta_s via
// minimum-norm Newton / modified-Newton updates dx = B_s^T G_s^{-1} r_s.
inline bool back_transform(const InternalSystem& sys, std::span<const double> x0,
                           const std::vector<double>& q0, const std::vector<double>& b_s0,
                           const std::vector<double>& g_chol0, std::span<const double> delta_s,
                           std::vector<double>& x_out) {
  const std::size_t m = sys.m;
  const std::size_t n_cart = sys.n_cart;
  const std::size_t n_prim = sys.primitives.size();
  x_out.assign(x0.begin(), x0.end());

  std::vector<double> r_s(delta_s.begin(), delta_s.end());
  const double target_norm = norm2(delta_s);
  if (target_norm == 0.0) return true;

  const std::vector<double>* cur_b = &b_s0;
  const std::vector<double>* cur_g = &g_chol0;
  std::vector<double> dyn_b, dyn_g, q_trial(n_prim);
  std::vector<double> dx(n_cart, 0.0);
  double prev_res = target_norm;
  bool use_exact_jacobian = false;

  for (int iter = 0; iter < 25; ++iter) {
    const auto w = cholesky_solve(m, *cur_g, r_s);
    std::fill(dx.begin(), dx.end(), 0.0);
    for (std::size_t i = 0; i < m; ++i) {
      const double wi = w[i];
      const double* bi = &(*cur_b)[i * n_cart];
      for (std::size_t k = 0; k < n_cart; ++k) dx[k] += wi * bi[k];
    }
    double max_dx = 0.0;
    for (std::size_t k = 0; k < n_cart; ++k) {
      if (!std::isfinite(dx[k])) return false;
      x_out[k] += dx[k];
      max_dx = std::max(max_dx, std::abs(dx[k]));
    }
    for (std::size_t r = 0; r < n_prim; ++r) {
      if (!eval_primitive(sys.primitives[r], x_out, q_trial[r], nullptr)) return false;
    }
    const auto actual_ds = project_primitive_diff(sys, q_trial, q0);
    double res2 = 0.0;
    for (std::size_t i = 0; i < m; ++i) {
      r_s[i] = delta_s[i] - actual_ds[i];
      res2 += r_s[i] * r_s[i];
    }
    const double res = std::sqrt(res2);
    if (!std::isfinite(res)) return false;
    if (res < 1e-10 && max_dx < 1e-10) return true;
    if (res > 10.0 * target_norm + 1.0) return false;

    // Switch from frozen B_s(x0) to exact B_s(x) if nonlinear curvature slows convergence.
    if (use_exact_jacobian || (iter >= 1 && res > 0.35 * prev_res)) {
      use_exact_jacobian = true;
      if (!evaluate_delocalized_state(sys, x_out, q_trial, dyn_b, dyn_g)) return false;
      cur_b = &dyn_b;
      cur_g = &dyn_g;
    }
    prev_res = res;
  }
  return prev_res < 1e-6;
}

struct RfoStep {
  std::vector<double> delta_s;
  double predicted_dE{};
  double step_norm{};
};

// Trust-region RFO step: solves (H_s - mu I) delta_s = -g_s with mu <= 0 < lambda_1 - mu
// and ||delta_s||_2 <= trust_radius using exact Moré-Sorensen safeguarded Newton on
// phi(mu) = 1/||delta_s(mu)|| - 1/tau.
inline bool solve_rfo_step(std::size_t m, const std::vector<double>& h_s,
                           std::span<const double> g_s, double trust_radius, RfoStep& out) {
  std::vector<double> q = h_s;
  std::vector<double> eig;
  if (!symmetric_eigen(m, q, eig)) return false;

  std::vector<double> g_tilde(m, 0.0);
  double g_norm2 = 0.0;
  for (std::size_t i = 0; i < m; ++i) {
    double sum = 0.0;
    for (std::size_t r = 0; r < m; ++r) sum += q[r * m + i] * g_s[r];
    g_tilde[i] = sum;
    g_norm2 += sum * sum;
  }
  const double g_norm = std::sqrt(g_norm2);
  if (!(g_norm > 0.0) || !std::isfinite(g_norm)) return false;

  std::vector<double> s_tilde(m, 0.0);
  const double lmin = eig[0];

  // Unconstrained Newton step when H_s is positive definite and inside trust ball.
  bool solved = false;
  if (lmin > 0.0) {
    double s2 = 0.0;
    bool finite_step = true;
    for (std::size_t i = 0; i < m; ++i) {
      s_tilde[i] = -g_tilde[i] / eig[i];
      if (!std::isfinite(s_tilde[i])) {
        finite_step = false;
        break;
      }
      s2 += s_tilde[i] * s_tilde[i];
    }
    if (finite_step && std::isfinite(s2) && std::sqrt(s2) <= trust_radius) solved = true;
  }

  if (!solved) {
    const double upper_bound = std::min(0.0, lmin);
    // Check Moré-Sorensen hard case (lmin <= 0 and gradient orthogonal to lowest eigenspace).
    // For lmin < 0, the constrained minimizer lies on the trust-region boundary along the
    // lowest eigenvector; for lmin == 0 (positive semidefinite), s_tilde = 0 on the nullspace
    // is the minimum-norm interior minimizer without a spurious boundary jump.
    bool hard_case = false;
    if (lmin <= 0.0) {
      double perp2 = 0.0;
      bool lowest_zero = true;
      for (std::size_t i = 0; i < m; ++i) {
        if (eig[i] - lmin <= 1e-10) {
          if (std::abs(g_tilde[i]) > 1e-12 * g_norm) lowest_zero = false;
        } else {
          const double d = eig[i] - lmin;
          const double v = -g_tilde[i] / d;
          perp2 += v * v;
        }
      }
      if (lowest_zero && std::isfinite(perp2) && std::sqrt(perp2) <= trust_radius) {
        hard_case = true;
        for (std::size_t i = 0; i < m; ++i) {
          if (eig[i] - lmin <= 1e-10) {
            s_tilde[i] = 0.0;
          } else {
            s_tilde[i] = -g_tilde[i] / (eig[i] - lmin);
          }
        }
        if (lmin < 0.0) {
          const double rem = std::sqrt(std::max(0.0, trust_radius * trust_radius - perp2));
          s_tilde[0] = (g_tilde[0] <= 0.0) ? rem : -rem;
        }
      }
    }

    if (!hard_case) {
      // Bracket mu in [lo, hi] where ||s(lo)|| < tau < ||s(hi)||.
      double lo = upper_bound - g_norm / trust_radius - 1.0;
      double hi = upper_bound - 1e-14 * std::max(1.0, std::abs(upper_bound));

      const auto eval_norm_and_deriv = [&](double mu, double& snorm, double& dphi_dmu) {
        double s2 = 0.0;
        double s3 = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
          const double denom = eig[i] - mu;
          const double t = g_tilde[i] / denom;
          s2 += t * t;
          s3 += (t * t) / denom;
        }
        snorm = std::sqrt(s2);
        // phi(mu) = 1/snorm - 1/tau; d(1/snorm)/dmu = -s3 / snorm^3 < 0.
        dphi_dmu = (snorm > 0.0) ? (-s3 / (s2 * snorm)) : -1.0;
      };

      // Ensure hi actually exceeds trust_radius (shift hi closer to upper_bound if needed).
      double sn = 0.0;
      double dphi = 0.0;
      for (int k = 0; k < 20; ++k) {
        eval_norm_and_deriv(hi, sn, dphi);
        if (sn >= trust_radius) break;
        hi = 0.5 * (hi + upper_bound);
      }
      // Ensure lo is strictly below trust_radius.
      for (int k = 0; k < 20; ++k) {
        eval_norm_and_deriv(lo, sn, dphi);
        if (sn <= trust_radius) break;
        lo = upper_bound - 2.0 * (upper_bound - lo);
      }

      double mu = 0.5 * (lo + hi);
      for (int iter = 0; iter < 60; ++iter) {
        eval_norm_and_deriv(mu, sn, dphi);
        const double phi = (1.0 / sn) - (1.0 / trust_radius);
        if (std::abs(sn - trust_radius) <= 1e-12 * trust_radius ||
            (hi - lo) <= 1e-14 * (1.0 + std::abs(mu)))
          break;
        if (sn > trust_radius) {
          hi = mu;
        } else {
          lo = mu;
        }
        const double mu_newton = mu - phi / dphi;
        if (std::isfinite(mu_newton) && mu_newton > lo && mu_newton < hi) {
          mu = mu_newton;
        } else {
          mu = 0.5 * (lo + hi);
        }
      }
      for (std::size_t i = 0; i < m; ++i) s_tilde[i] = -g_tilde[i] / (eig[i] - mu);
    }
  }

  out.delta_s.assign(m, 0.0);
  double quad_energy = 0.0;
  double s2 = 0.0;
  for (std::size_t i = 0; i < m; ++i) {
    quad_energy += g_tilde[i] * s_tilde[i] + 0.5 * eig[i] * s_tilde[i] * s_tilde[i];
    s2 += s_tilde[i] * s_tilde[i];
    for (std::size_t r = 0; r < m; ++r) out.delta_s[r] += q[r * m + i] * s_tilde[i];
  }
  out.predicted_dE = quad_energy;
  out.step_norm = std::sqrt(s2);
  return std::isfinite(out.predicted_dE) && std::isfinite(out.step_norm);
}

// Guarded BFGS / Powell-damped BFGS / PSB update for symmetric Hessian H_s.
// Returns false if H_s becomes ill-conditioned or nonfinite (triggering Lindh reset).
inline bool update_hessian(std::size_t m, std::vector<double>& h, std::span<const double> ds,
                           std::span<const double> dg) {
  const double ds_norm = norm2(ds);
  const double dg_norm = norm2(dg);
  if (!(ds_norm > 1e-12) || !(dg_norm > 0.0)) return true;

  std::vector<double> w(m, 0.0);
  for (std::size_t i = 0; i < m; ++i) {
    double sum = 0.0;
    for (std::size_t j = 0; j < m; ++j) sum += h[i * m + j] * ds[j];
    w[i] = sum;
  }
  const double sy = dot(ds, dg);
  const double shs = dot(ds, w);

  if (sy > 1e-6 * ds_norm * dg_norm && shs > 1e-12) {
    // Standard BFGS update (positive curvature).
    const double inv_sy = 1.0 / sy;
    const double inv_shs = 1.0 / shs;
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        const double val = h[i * m + j] + inv_sy * dg[i] * dg[j] - inv_shs * w[i] * w[j];
        h[i * m + j] = val;
        h[j * m + i] = val;
      }
    }
  } else if (shs > 1e-12 && sy > -0.1 * shs) {
    // Powell-damped BFGS keeps H_s positive definite when curvature is noisy or tiny.
    const double theta = (0.8 * shs) / (shs - sy);
    std::vector<double> r(m);
    for (std::size_t i = 0; i < m; ++i) r[i] = theta * dg[i] + (1.0 - theta) * w[i];
    const double sr = dot(ds, r);
    if (sr > 1e-12) {
      const double inv_sr = 1.0 / sr;
      const double inv_shs = 1.0 / shs;
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
          const double val = h[i * m + j] + inv_sr * r[i] * r[j] - inv_shs * w[i] * w[j];
          h[i * m + j] = val;
          h[j * m + i] = val;
        }
      }
    }
  } else {
    // Clearly negative curvature: gentle PSB update (RFO safely handles indefinite H_s).
    const double ss = ds_norm * ds_norm;
    std::vector<double> v(m);
    for (std::size_t i = 0; i < m; ++i) v[i] = dg[i] - w[i];
    const double vs = dot(v, ds);
    const double inv_ss = 1.0 / ss;
    const double coeff = vs * inv_ss * inv_ss;
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        const double val =
            h[i * m + j] + inv_ss * (v[i] * ds[j] + ds[i] * v[j]) - coeff * ds[i] * ds[j];
        h[i * m + j] = val;
        h[j * m + i] = val;
      }
    }
  }

  double frob2 = 0.0;
  for (double v : h) {
    if (!std::isfinite(v)) return false;
    frob2 += v * v;
  }
  return frob2 < 1e10;
}

inline void validate_common(std::span<const double> initial, const Options& options,
                            const Evaluator& evaluate) {
  if (initial.empty() || initial.size() % 3 != 0 ||
      !std::all_of(initial.begin(), initial.end(), [](double x) { return std::isfinite(x); }))
    throw std::invalid_argument("initial geometry must be finite atom-major Bohr coordinates");
  if (options.max_steps == 0 || options.history == 0 || options.max_backtracks == 0 ||
      !std::isfinite(options.force_tolerance) || options.force_tolerance <= 0 ||
      !std::isfinite(options.max_atom_step) || options.max_atom_step <= 0)
    throw std::invalid_argument("invalid geometry optimization limits");
  if (!evaluate) throw std::invalid_argument("missing geometry energy/force evaluator");
}

// Cartesian L-BFGS core starting from an already-evaluated state (shared by the
// pure Cartesian API and bounded fallbacks from the internal-coordinate driver).
inline Result minimize_cartesian_loop(
    std::vector<double> x, EnergyForces current, std::size_t start_step, std::size_t evaluations,
    const Options& options, const std::function<EnergyForces(std::span<const double>)>& checked) {
  const std::size_t n = x.size();
  struct Pair {
    std::vector<double> s, y;
    double inv_sy{};
  };
  std::vector<Pair> history;
  history.reserve(options.history);

  for (std::size_t step = start_step; step <= options.max_steps; ++step) {
    const double fmax = maximum_atomic_norm(current.forces);
    if (fmax <= options.force_tolerance) {
      Result out;
      out.coordinates = std::move(x);
      out.energy = current.energy;
      out.max_force = fmax;
      out.steps = step;
      out.evaluations = evaluations;
      out.projected_max_force = fmax;
      out.projected_gradient_norm = norm2(current.forces);
      return out;
    }
    if (step == options.max_steps)
      throw std::runtime_error(
          "geometry optimization exhausted its step budget without convergence");

    std::vector<double> g(n), direction(n);
    for (std::size_t i = 0; i < n; ++i) g[i] = -current.forces[i];
    direction = g;
    std::vector<double> alpha(history.size(), 0);
    for (std::size_t j = history.size(); j-- > 0;) {
      alpha[j] = history[j].inv_sy * dot(history[j].s, direction);
      for (std::size_t i = 0; i < n; ++i) direction[i] -= alpha[j] * history[j].y[i];
    }
    if (!history.empty()) {
      const auto& last = history.back();
      const double yy = dot(last.y, last.y);
      if (yy > 0) {
        const double gamma = (1.0 / last.inv_sy) / yy;
        for (double& v : direction) v *= std::clamp(gamma, 1e-5, 1e4);
      }
    }
    for (std::size_t j = 0; j < history.size(); ++j) {
      const double beta = history[j].inv_sy * dot(history[j].y, direction);
      for (std::size_t i = 0; i < n; ++i) direction[i] += history[j].s[i] * (alpha[j] - beta);
    }
    for (double& v : direction) v = -v;
    double slope = dot(g, direction);
    if (!std::isfinite(slope) || slope >= -1e-14 * dot(g, g)) {
      history.clear();
      for (std::size_t i = 0; i < n; ++i) direction[i] = -g[i];
      slope = -dot(g, g);
    }
    const double norm = maximum_atomic_norm(direction);
    if (!(norm > 0)) throw std::runtime_error("zero geometry descent direction");
    if (norm > options.max_atom_step) {
      const double scale = options.max_atom_step / norm;
      for (double& v : direction) v *= scale;
      slope *= scale;
    }

    EnergyForces accepted;
    std::vector<double> trial(n);
    double scale = 1.0;
    bool found = false;
    for (std::size_t attempt = 0; attempt < options.max_backtracks; ++attempt) {
      for (std::size_t i = 0; i < n; ++i) trial[i] = x[i] + scale * direction[i];
      // Do not suppress electronic convergence or resource failures by retry.
      EnergyForces candidate = checked(trial);
      ++evaluations;
      if (candidate.energy <= current.energy + 1e-4 * scale * slope) {
        accepted = std::move(candidate);
        found = true;
        break;
      }
      // Quadratic interpolation using E(0), slope < 0, and E(scale) avoids excess
      // halvings on stiff walls while staying safely within [0.1, 0.5] * scale.
      const double denom = 2.0 * (candidate.energy - current.energy - scale * slope);
      if (denom > 0.0 && std::isfinite(denom)) {
        const double quad = (-slope * scale * scale) / denom;
        scale = std::clamp(quad, 0.1 * scale, 0.5 * scale);
      } else {
        scale *= 0.5;
      }
    }
    if (!found) throw std::runtime_error("geometry Armijo line search failed");

    Pair update;
    update.s.resize(n);
    update.y.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      update.s[i] = trial[i] - x[i];
      update.y[i] = current.forces[i] - accepted.forces[i];
    }
    const double sy = dot(update.s, update.y);
    const double ss = dot(update.s, update.s);
    const double yy = dot(update.y, update.y);
    if (std::isfinite(sy) && sy > 1e-10 * std::sqrt(ss * yy) && yy > 0) {
      update.inv_sy = 1.0 / sy;
      if (history.size() == options.history) history.erase(history.begin());
      history.push_back(std::move(update));
    } else {
      history.clear();
    }
    x = std::move(trial);
    current = std::move(accepted);
  }
  throw std::logic_error("unreachable geometry convergence branch");
}

// ============================================================================
// Internal-coordinate constrained optimization (Riemannian Projected L-BFGS
// with damped Newton-Raphson / SHAKE-RATTLE manifold projection and fail-closed
// singularity, rank-deficiency, and infeasibility checks).
// ============================================================================

inline double wrap_angle_rad(double angle) { return std::atan2(std::sin(angle), std::cos(angle)); }

inline int constraint_atom_count(ConstraintKind kind) noexcept {
  switch (kind) {
    case ConstraintKind::Distance:
      return 2;
    case ConstraintKind::Angle:
      return 3;
    case ConstraintKind::Dihedral:
      return 4;
  }
  return 0;
}

inline std::string constraint_label(const Constraint& c) {
  switch (c.kind) {
    case ConstraintKind::Distance:
      return "distance(" + std::to_string(c.atoms[0]) + "," + std::to_string(c.atoms[1]) + ")";
    case ConstraintKind::Angle:
      return "angle(" + std::to_string(c.atoms[0]) + "," + std::to_string(c.atoms[1]) + "," +
             std::to_string(c.atoms[2]) + ")";
    case ConstraintKind::Dihedral:
      return "dihedral(" + std::to_string(c.atoms[0]) + "," + std::to_string(c.atoms[1]) + "," +
             std::to_string(c.atoms[2]) + "," + std::to_string(c.atoms[3]) + ")";
  }
  return "constraint";
}

// Evaluate one constrained internal coordinate and optional analytical Cartesian
// gradient row with explicit near-linear / zero-distance singularity checks.
inline bool eval_constraint(const Constraint& c, std::span<const double> x, double min_angle_sin,
                            double& value, SparseRow* row, std::string* error) {
  constexpr double kMinDist = 1e-6;
  switch (c.kind) {
    case ConstraintKind::Distance: {
      const Vec3 d = vsub(atom_pos(x, c.atoms[0]), atom_pos(x, c.atoms[1]));
      const double r = vnorm(d);
      if (!(r > kMinDist) || !std::isfinite(r)) {
        if (error) {
          *error = "singular constraint geometry: coincident atoms in " + constraint_label(c);
        }
        return false;
      }
      value = r;
      if (row) {
        const Vec3 u = vscale(d, 1.0 / r);
        row->count = 2;
        row->atoms[0] = c.atoms[0];
        row->atoms[1] = c.atoms[1];
        row->deriv[0] = u;
        row->deriv[1] = vscale(u, -1.0);
      }
      return true;
    }
    case ConstraintKind::Angle: {
      const Vec3 du = vsub(atom_pos(x, c.atoms[0]), atom_pos(x, c.atoms[1]));
      const Vec3 dv = vsub(atom_pos(x, c.atoms[2]), atom_pos(x, c.atoms[1]));
      const double ru = vnorm(du);
      const double rv = vnorm(dv);
      if (!(ru > kMinDist && rv > kMinDist)) {
        if (error) {
          *error = "singular constraint geometry: coincident atoms in " + constraint_label(c);
        }
        return false;
      }
      const Vec3 u = vscale(du, 1.0 / ru);
      const Vec3 v = vscale(dv, 1.0 / rv);
      const double cos_t = std::clamp(vdot(u, v), -1.0, 1.0);
      const double sin_t = vnorm(vcross(u, v));
      if (!(sin_t > min_angle_sin) || !std::isfinite(sin_t)) {
        if (error) {
          *error = "near-linear angle singularity in " + constraint_label(c);
        }
        return false;
      }
      value = std::atan2(sin_t, cos_t);
      if (row) {
        const Vec3 gi = vscale(vsub(vscale(u, cos_t), v), 1.0 / (ru * sin_t));
        const Vec3 gk = vscale(vsub(vscale(v, cos_t), u), 1.0 / (rv * sin_t));
        row->count = 3;
        row->atoms[0] = c.atoms[0];
        row->atoms[1] = c.atoms[1];
        row->atoms[2] = c.atoms[2];
        row->deriv[0] = gi;
        row->deriv[1] = vscale(vadd(gi, gk), -1.0);
        row->deriv[2] = gk;
      }
      return true;
    }
    case ConstraintKind::Dihedral: {
      const Vec3 u = vsub(atom_pos(x, c.atoms[0]), atom_pos(x, c.atoms[1]));
      const Vec3 w = vsub(atom_pos(x, c.atoms[2]), atom_pos(x, c.atoms[1]));
      const Vec3 v = vsub(atom_pos(x, c.atoms[3]), atom_pos(x, c.atoms[2]));
      const double ru = vnorm(u);
      const double rw = vnorm(w);
      const double rv = vnorm(v);
      if (!(ru > kMinDist && rw > kMinDist && rv > kMinDist)) {
        if (error) {
          *error = "singular constraint geometry: coincident atoms in " + constraint_label(c);
        }
        return false;
      }
      const Vec3 m = vcross(u, w);
      const Vec3 n = vcross(v, w);
      const double m2 = vdot(m, m);
      const double n2 = vdot(n, n);
      const double sin1 = std::sqrt(m2) / (ru * rw);
      const double sin2 = std::sqrt(n2) / (rv * rw);
      if (!(sin1 > min_angle_sin && sin2 > min_angle_sin) || !std::isfinite(sin1) ||
          !std::isfinite(sin2)) {
        if (error) {
          *error = "near-linear angle singularity inside " + constraint_label(c);
        }
        return false;
      }
      value = std::atan2(rw * vdot(u, n), vdot(m, n));
      if (row) {
        const double inv_w2 = 1.0 / (rw * rw);
        const Vec3 gi = vscale(m, rw / m2);
        const Vec3 gl = vscale(n, -rw / n2);
        const double uw = vdot(u, w) * inv_w2;
        const double vw = vdot(v, w) * inv_w2;
        const Vec3 gj = vadd(vscale(gi, uw - 1.0), vscale(gl, vw));
        const Vec3 gk = vadd(vscale(gi, -uw), vscale(gl, -(vw + 1.0)));
        row->count = 4;
        row->atoms[0] = c.atoms[0];
        row->atoms[1] = c.atoms[1];
        row->atoms[2] = c.atoms[2];
        row->atoms[3] = c.atoms[3];
        row->deriv[0] = gi;
        row->deriv[1] = gj;
        row->deriv[2] = gk;
        row->deriv[3] = gl;
      }
      return true;
    }
  }
  if (error) *error = "unknown constraint kind";
  return false;
}

inline double constraint_residual(const Constraint& c, double value, double target) {
  if (c.kind == ConstraintKind::Dihedral) return wrap_angle_rad(value - target);
  return value - target;
}

inline std::array<int, 5> canonical_constraint_key(const Constraint& c) {
  const int kind_tag = static_cast<int>(c.kind);
  switch (c.kind) {
    case ConstraintKind::Distance: {
      const int a = std::min(c.atoms[0], c.atoms[1]);
      const int b = std::max(c.atoms[0], c.atoms[1]);
      return {kind_tag, a, b, -1, -1};
    }
    case ConstraintKind::Angle: {
      const int a = std::min(c.atoms[0], c.atoms[2]);
      const int b = std::max(c.atoms[0], c.atoms[2]);
      return {kind_tag, a, c.atoms[1], b, -1};
    }
    case ConstraintKind::Dihedral: {
      const std::array<int, 4> fwd = {c.atoms[0], c.atoms[1], c.atoms[2], c.atoms[3]};
      const std::array<int, 4> rev = {c.atoms[3], c.atoms[2], c.atoms[1], c.atoms[0]};
      const auto& best = (rev < fwd) ? rev : fwd;
      return {kind_tag, best[0], best[1], best[2], best[3]};
    }
  }
  return {kind_tag, -1, -1, -1, -1};
}

inline void validate_constraint_options(const Options& options) {
  if (!std::isfinite(options.constraint_tolerance) || options.constraint_tolerance <= 0.0 ||
      !std::isfinite(options.constraint_min_angle_sin) || options.constraint_min_angle_sin <= 0.0 ||
      options.constraint_min_angle_sin >= 1.0 ||
      !std::isfinite(options.constraint_rank_tolerance) ||
      options.constraint_rank_tolerance <= 0.0 || options.constraint_rank_tolerance >= 1.0 ||
      options.max_projection_iterations == 0) {
    throw std::invalid_argument("invalid internal-coordinate constraint options");
  }
}

inline std::vector<Constraint> validate_and_resolve_constraints(std::span<const double> x,
                                                                const Options& options) {
  validate_constraint_options(options);
  const int natoms = static_cast<int>(x.size() / 3);
  std::vector<Constraint> resolved;
  resolved.reserve(options.constraints.size());

  for (const auto& raw : options.constraints) {
    const int count = constraint_atom_count(raw.kind);
    if (count < 2 || count > 4) throw std::invalid_argument("unknown constraint kind");
    for (int a = 0; a < count; ++a) {
      if (raw.atoms[static_cast<std::size_t>(a)] < 0 ||
          raw.atoms[static_cast<std::size_t>(a)] >= natoms) {
        throw std::invalid_argument("constraint atom index out of range in " +
                                    constraint_label(raw));
      }
      for (int b = a + 1; b < count; ++b) {
        if (raw.atoms[static_cast<std::size_t>(a)] == raw.atoms[static_cast<std::size_t>(b)]) {
          throw std::invalid_argument("constraint requires distinct atom indices in " +
                                      constraint_label(raw));
        }
      }
    }

    // Validate explicit target domain and near-linear angle target before evaluation.
    std::optional<double> target = raw.target;
    if (target.has_value()) {
      if (!std::isfinite(*target)) {
        throw std::invalid_argument("constraint target must be finite in " + constraint_label(raw));
      }
      if (raw.kind == ConstraintKind::Distance) {
        if (!(*target > 1e-6)) {
          throw std::invalid_argument("distance constraint target must be positive (> 1e-6 Bohr)");
        }
      } else if (raw.kind == ConstraintKind::Angle) {
        if (!(*target > 0.0 && *target < kPi)) {
          throw std::invalid_argument(
              "angle constraint target must lie strictly between 0 and pi radians");
        }
        if (!(std::sin(*target) > options.constraint_min_angle_sin)) {
          throw std::runtime_error("near-linear angle singularity: target in " +
                                   constraint_label(raw) + " is too close to 0 or 180 degrees");
        }
      } else if (raw.kind == ConstraintKind::Dihedral) {
        target = wrap_angle_rad(*target);
      }
    }

    // Evaluate initial coordinate to detect initial singularities and resolve nullopt targets.
    double q0 = 0.0;
    std::string err;
    if (!eval_constraint(raw, x, options.constraint_min_angle_sin, q0, nullptr, &err)) {
      throw std::runtime_error(err);
    }
    Constraint item = raw;
    if (!target.has_value()) {
      item.target = (raw.kind == ConstraintKind::Dihedral) ? wrap_angle_rad(q0) : q0;
    } else {
      item.target = *target;
    }
    resolved.push_back(item);
  }

  // Detect canonical duplicate (redundant) or contradictory (incompatible) constraints.
  for (std::size_t i = 0; i < resolved.size(); ++i) {
    const auto key_i = canonical_constraint_key(resolved[i]);
    for (std::size_t j = i + 1; j < resolved.size(); ++j) {
      if (key_i == canonical_constraint_key(resolved[j])) {
        const double diff =
            std::abs(constraint_residual(resolved[i], *resolved[i].target, *resolved[j].target));
        if (diff > 1e-10) {
          throw std::runtime_error("incompatible constraints: contradictory targets for " +
                                   constraint_label(resolved[i]));
        }
        throw std::runtime_error("redundant constraints: duplicate constraint " +
                                 constraint_label(resolved[i]));
      }
    }
  }

  // Explicit triangle inequality check for any fully constrained distance triple.
  struct DistEntry {
    int a{}, b{};
    double target{};
  };
  std::vector<DistEntry> dists;
  for (const auto& c : resolved) {
    if (c.kind == ConstraintKind::Distance) {
      dists.push_back(
          {std::min(c.atoms[0], c.atoms[1]), std::max(c.atoms[0], c.atoms[1]), *c.target});
    }
  }
  const auto find_dist = [&](int u, int v) -> std::optional<double> {
    const int lo = std::min(u, v);
    const int hi = std::max(u, v);
    for (const auto& d : dists) {
      if (d.a == lo && d.b == hi) return d.target;
    }
    return std::nullopt;
  };
  for (std::size_t i = 0; i < dists.size(); ++i) {
    for (std::size_t j = i + 1; j < dists.size(); ++j) {
      int shared = -1, other1 = -1, other2 = -1;
      if (dists[i].a == dists[j].a) {
        shared = dists[i].a;
        other1 = dists[i].b;
        other2 = dists[j].b;
      } else if (dists[i].a == dists[j].b) {
        shared = dists[i].a;
        other1 = dists[i].b;
        other2 = dists[j].a;
      } else if (dists[i].b == dists[j].a) {
        shared = dists[i].b;
        other1 = dists[i].a;
        other2 = dists[j].b;
      } else if (dists[i].b == dists[j].b) {
        shared = dists[i].b;
        other1 = dists[i].a;
        other2 = dists[j].a;
      }
      if (shared < 0) continue;
      const auto third = find_dist(other1, other2);
      if (!third.has_value()) continue;
      std::array<double, 3> lens = {dists[i].target, dists[j].target, *third};
      std::sort(lens.begin(), lens.end());
      if (lens[0] + lens[1] < lens[2] - 1e-12) {
        throw std::runtime_error(
            "infeasible constraints: distance targets violate the triangle inequality");
      }
      if (lens[0] + lens[1] <= lens[2] + 1e-9) {
        throw std::runtime_error(
            "infeasible constraints: distance targets form a degenerate collinear triangle");
      }
    }
  }

  return resolved;
}

struct ConstraintState {
  std::size_t k{};
  std::size_t n_cart{};
  std::vector<double> values;
  std::vector<double> residuals;
  double residual_norm{};
  double max_residual{};
  double min_singular_value{1.0};
  std::vector<double> row_norms;
  std::vector<double> j_hat;     // k x n_cart (row-normalized Jacobian)
  std::vector<double> v_basis;   // k x n_cart (orthonormal basis for row(J))
  std::vector<double> q_gram;    // k x k eigenvectors of J_hat J_hat^T
  std::vector<double> eig_gram;  // k eigenvalues of J_hat J_hat^T (ascending)
};

// Evaluate all constraints, build row-normalized Jacobian J_hat, check rank
// via eigendecomposition of J_hat J_hat^T, and construct orthonormal normal
// basis V for exact tangent-space projection P_T = I - V V^T.
inline bool evaluate_constraint_state(const std::vector<Constraint>& resolved,
                                      std::span<const double> x, const Options& options,
                                      ConstraintState& state, std::string& error) {
  const std::size_t k = resolved.size();
  const std::size_t n_cart = x.size();
  state.k = k;
  state.n_cart = n_cart;
  state.values.assign(k, 0.0);
  state.residuals.assign(k, 0.0);
  state.row_norms.assign(k, 0.0);
  state.j_hat.assign(k * n_cart, 0.0);
  state.residual_norm = 0.0;
  state.max_residual = 0.0;

  double res2 = 0.0;
  for (std::size_t m = 0; m < k; ++m) {
    SparseRow row;
    double val = 0.0;
    if (!eval_constraint(resolved[m], x, options.constraint_min_angle_sin, val, &row, &error)) {
      return false;
    }
    const double res = constraint_residual(resolved[m], val, *resolved[m].target);
    state.values[m] = val;
    state.residuals[m] = res;
    res2 += res * res;
    state.max_residual = std::max(state.max_residual, std::abs(res));

    double row_norm2 = 0.0;
    for (int a = 0; a < row.count; ++a) {
      const std::size_t base = static_cast<std::size_t>(row.atoms[a]) * 3;
      const Vec3& g = row.deriv[a];
      for (std::size_t c = 0; c < 3; ++c) {
        if (!std::isfinite(g[c])) {
          error = "nonfinite constraint Jacobian in " + constraint_label(resolved[m]);
          return false;
        }
        state.j_hat[m * n_cart + base + c] += g[c];
      }
    }
    for (std::size_t c = 0; c < n_cart; ++c) {
      const double v = state.j_hat[m * n_cart + c];
      row_norm2 += v * v;
    }
    const double rn = std::sqrt(row_norm2);
    if (!(rn > 1e-8) || !std::isfinite(rn)) {
      error = "singular constraint Jacobian: zero gradient row in " + constraint_label(resolved[m]);
      return false;
    }
    state.row_norms[m] = rn;
    const double inv_rn = 1.0 / rn;
    for (std::size_t c = 0; c < n_cart; ++c) state.j_hat[m * n_cart + c] *= inv_rn;
  }
  state.residual_norm = std::sqrt(res2);

  // Assemble symmetric k x k row-normalized Gram matrix G_hat = J_hat J_hat^T.
  state.q_gram.assign(k * k, 0.0);
  for (std::size_t i = 0; i < k; ++i) {
    const double* ji = &state.j_hat[i * n_cart];
    for (std::size_t j = 0; j <= i; ++j) {
      const double* jj = &state.j_hat[j * n_cart];
      double sum = 0.0;
      for (std::size_t c = 0; c < n_cart; ++c) sum += ji[c] * jj[c];
      state.q_gram[i * k + j] = sum;
      state.q_gram[j * k + i] = sum;
    }
  }
  if (!symmetric_eigen(k, state.q_gram, state.eig_gram)) {
    error = "constraint Jacobian Gram eigendecomposition failed";
    return false;
  }
  const double min_eig = state.eig_gram.empty() ? 1.0 : state.eig_gram[0];
  const double min_sv = std::sqrt(std::max(0.0, min_eig));
  state.min_singular_value = min_sv;
  if (!(min_eig >= options.constraint_rank_tolerance * options.constraint_rank_tolerance)) {
    error = "redundant constraints: rank-deficient constraint Jacobian (min singular value " +
            std::to_string(min_sv) + " < " + std::to_string(options.constraint_rank_tolerance) +
            ")";
    return false;
  }

  // Construct orthonormal basis V (k x n_cart) for row(J): v_a = eig_a^{-1/2} J_hat^T q_a,
  // followed by Modified Gram-Schmidt re-orthonormalization for machine-precision P_T.
  state.v_basis.assign(k * n_cart, 0.0);
  for (std::size_t a = 0; a < k; ++a) {
    const double inv_sigma = 1.0 / std::sqrt(state.eig_gram[a]);
    double* va = &state.v_basis[a * n_cart];
    for (std::size_t m = 0; m < k; ++m) {
      const double coeff = state.q_gram[m * k + a] * inv_sigma;
      const double* jm = &state.j_hat[m * n_cart];
      for (std::size_t c = 0; c < n_cart; ++c) va[c] += coeff * jm[c];
    }
    for (std::size_t prev = 0; prev < a; ++prev) {
      const double* vp = &state.v_basis[prev * n_cart];
      double overlap = 0.0;
      for (std::size_t c = 0; c < n_cart; ++c) overlap += va[c] * vp[c];
      for (std::size_t c = 0; c < n_cart; ++c) va[c] -= overlap * vp[c];
    }
    double nrm2 = 0.0;
    for (std::size_t c = 0; c < n_cart; ++c) nrm2 += va[c] * va[c];
    if (!(nrm2 > 1e-12)) {
      error = "redundant constraints: failed to orthonormalize constraint normal basis";
      return false;
    }
    const double inv_n = 1.0 / std::sqrt(nrm2);
    for (std::size_t c = 0; c < n_cart; ++c) va[c] *= inv_n;
  }
  return true;
}

// Apply exact orthogonal tangent-space projector P_T = I - V V^T (two MGS passes).
inline std::vector<double> project_tangent(const ConstraintState& state,
                                           std::span<const double> vec) {
  std::vector<double> out(vec.begin(), vec.end());
  const std::size_t k = state.k;
  const std::size_t n_cart = state.n_cart;
  for (int pass = 0; pass < 2; ++pass) {
    for (std::size_t a = 0; a < k; ++a) {
      const double* va = &state.v_basis[a * n_cart];
      double overlap = 0.0;
      for (std::size_t c = 0; c < n_cart; ++c) overlap += va[c] * out[c];
      for (std::size_t c = 0; c < n_cart; ++c) out[c] -= overlap * va[c];
    }
  }
  return out;
}

// Compute minimum-norm Gauss-Newton projection step solving J dx = -c.
inline std::vector<double> constraint_newton_step(const ConstraintState& state) {
  const std::size_t k = state.k;
  const std::size_t n_cart = state.n_cart;
  std::vector<double> rhs(k);
  for (std::size_t m = 0; m < k; ++m) rhs[m] = -state.residuals[m] / state.row_norms[m];

  // Solve G_hat w = rhs via eigendecomposition Q Lambda Q^T.
  std::vector<double> qtr(k, 0.0);
  for (std::size_t a = 0; a < k; ++a) {
    double sum = 0.0;
    for (std::size_t m = 0; m < k; ++m) sum += state.q_gram[m * k + a] * rhs[m];
    qtr[a] = sum / state.eig_gram[a];
  }
  std::vector<double> w(k, 0.0);
  for (std::size_t m = 0; m < k; ++m) {
    double sum = 0.0;
    for (std::size_t a = 0; a < k; ++a) sum += state.q_gram[m * k + a] * qtr[a];
    w[m] = sum;
  }
  std::vector<double> dx(n_cart, 0.0);
  for (std::size_t m = 0; m < k; ++m) {
    const double wm = w[m];
    const double* jm = &state.j_hat[m * n_cart];
    for (std::size_t c = 0; c < n_cart; ++c) dx[c] += wm * jm[c];
  }
  return dx;
}

// Evaluate only constraint residual norms at candidate coordinates (no Jacobian build).
inline bool eval_constraint_residuals_only(const std::vector<Constraint>& resolved,
                                           std::span<const double> x, const Options& options,
                                           double& residual_norm, double& max_residual,
                                           std::string& error) {
  double res2 = 0.0;
  max_residual = 0.0;
  for (const auto& c : resolved) {
    double val = 0.0;
    if (!eval_constraint(c, x, options.constraint_min_angle_sin, val, nullptr, &error)) {
      return false;
    }
    const double res = constraint_residual(c, val, *c.target);
    res2 += res * res;
    max_residual = std::max(max_residual, std::abs(res));
  }
  residual_norm = std::sqrt(res2);
  return std::isfinite(residual_norm);
}

// Damped Newton-Raphson / SHAKE-RATTLE projection onto c(x) = 0 with backtracking
// on ||c(x)||_2 and fail-closed singularity/rank/infeasibility checks.
inline bool project_onto_constraints(const std::vector<Constraint>& resolved,
                                     std::vector<double>& x, const Options& options,
                                     ConstraintState& state_out, std::string& error) {
  const double tight_tol = std::min(1e-10, 0.01 * options.constraint_tolerance);
  constexpr double kMaxProjAtomStep = 0.5;
  std::vector<double> trial(x.size());

  for (std::size_t iter = 0; iter < options.max_projection_iterations; ++iter) {
    if (!evaluate_constraint_state(resolved, x, options, state_out, error)) return false;
    if (state_out.max_residual <= tight_tol) return true;

    std::vector<double> dx = constraint_newton_step(state_out);
    const double max_disp = maximum_atomic_norm(dx);
    if (!(max_disp > 0.0) || !std::isfinite(max_disp)) {
      if (state_out.max_residual <= options.constraint_tolerance) return true;
      error = "infeasible constraints: zero projection step with nonzero residual (" +
              std::to_string(state_out.max_residual) + ")";
      return false;
    }
    if (max_disp > kMaxProjAtomStep) {
      const double scale = kMaxProjAtomStep / max_disp;
      for (double& v : dx) v *= scale;
    }

    double alpha = 1.0;
    bool accepted = false;
    std::string ls_err;
    for (int bt = 0; bt < 16; ++bt) {
      for (std::size_t i = 0; i < x.size(); ++i) trial[i] = x[i] + alpha * dx[i];
      double cand_norm = 0.0;
      double cand_max = 0.0;
      if (eval_constraint_residuals_only(resolved, trial, options, cand_norm, cand_max, ls_err)) {
        if (cand_max <= tight_tol || cand_norm < (1.0 - 1e-4 * alpha) * state_out.residual_norm) {
          x = trial;
          accepted = true;
          break;
        }
      }
      alpha *= 0.5;
    }
    if (!accepted) {
      if (state_out.max_residual <= options.constraint_tolerance) return true;
      if (!ls_err.empty()) {
        error = "infeasible constraints: manifold projection blocked (" + ls_err + ")";
      } else {
        error = "infeasible constraints: manifold projection stalled at max residual " +
                std::to_string(state_out.max_residual);
      }
      return false;
    }
  }

  if (!evaluate_constraint_state(resolved, x, options, state_out, error)) return false;
  if (state_out.max_residual <= options.constraint_tolerance) return true;
  error = "infeasible constraints: manifold projection failed to converge (max residual " +
          std::to_string(state_out.max_residual) + " > " +
          std::to_string(options.constraint_tolerance) + ")";
  return false;
}

inline Result minimize_constrained(std::span<const double> initial, const Options& options,
                                   const Evaluator& evaluate) {
  validate_common(initial, options, evaluate);
  const std::size_t n = initial.size();
  const auto resolved = validate_and_resolve_constraints(initial, options);

  std::vector<double> x(initial.begin(), initial.end());
  ConstraintState state;
  std::string proj_err;
  if (!project_onto_constraints(resolved, x, options, state, proj_err)) {
    throw std::runtime_error(proj_err);
  }

  std::size_t evaluations = 0;
  const auto checked = [&](std::span<const double> position) {
    EnergyForces result = evaluate(position);
    ++evaluations;
    if (!std::isfinite(result.energy) || result.forces.size() != n ||
        !std::all_of(result.forces.begin(), result.forces.end(),
                     [](double f) { return std::isfinite(f); })) {
      throw std::runtime_error("geometry evaluator returned nonfinite energy or invalid forces");
    }
    return result;
  };

  EnergyForces current = checked(x);

  struct TangentPair {
    std::vector<double> s, y;
    double inv_sy{};
  };
  std::vector<TangentPair> history;
  history.reserve(options.history);

  std::vector<double> g_raw(n);
  for (std::size_t step = 0; step <= options.max_steps; ++step) {
    for (std::size_t i = 0; i < n; ++i) g_raw[i] = -current.forces[i];
    std::vector<double> g_t = project_tangent(state, g_raw);
    std::vector<double> f_t(n);
    for (std::size_t i = 0; i < n; ++i) f_t[i] = -g_t[i];

    const double raw_fmax = maximum_atomic_norm(current.forces);
    const double proj_fmax = maximum_atomic_norm(f_t);
    const double proj_gnorm = norm2(g_t);

    if (proj_fmax <= options.force_tolerance &&
        state.max_residual <= options.constraint_tolerance) {
      Result out;
      out.coordinates = std::move(x);
      out.energy = current.energy;
      out.max_force = raw_fmax;
      out.steps = step;
      out.evaluations = evaluations;
      out.projected_max_force = proj_fmax;
      out.projected_gradient_norm = proj_gnorm;
      out.constraint_residual_norm = state.residual_norm;
      out.max_constraint_residual = state.max_residual;
      out.constraint_targets.reserve(resolved.size());
      for (const auto& c : resolved) out.constraint_targets.push_back(*c.target);
      out.constraint_values = state.values;
      out.constraint_residuals = state.residuals;
      out.constraint_min_singular_value = state.min_singular_value;
      return out;
    }

    if (step == options.max_steps) {
      throw std::runtime_error(
          "constrained geometry optimization exhausted its step budget without convergence");
    }

    // Two-loop Riemannian L-BFGS recursion in the current tangent space T_x M.
    std::vector<double> direction = g_t;
    std::vector<double> alpha(history.size(), 0.0);
    for (std::size_t j = history.size(); j-- > 0;) {
      alpha[j] = history[j].inv_sy * dot(history[j].s, direction);
      for (std::size_t i = 0; i < n; ++i) direction[i] -= alpha[j] * history[j].y[i];
    }
    if (!history.empty()) {
      const auto& last = history.back();
      const double yy = dot(last.y, last.y);
      if (yy > 0.0) {
        const double gamma = (1.0 / last.inv_sy) / yy;
        for (double& v : direction) v *= std::clamp(gamma, 1e-5, 1e4);
      }
    }
    for (std::size_t j = 0; j < history.size(); ++j) {
      const double beta = history[j].inv_sy * dot(history[j].y, direction);
      for (std::size_t i = 0; i < n; ++i) direction[i] += history[j].s[i] * (alpha[j] - beta);
    }
    for (double& v : direction) v = -v;
    direction = project_tangent(state, direction);

    double slope = dot(g_t, direction);
    const double gt2 = dot(g_t, g_t);
    if (!std::isfinite(slope) || slope >= -1e-14 * gt2) {
      history.clear();
      for (std::size_t i = 0; i < n; ++i) direction[i] = -g_t[i];
      slope = -gt2;
    }
    const double dir_norm = maximum_atomic_norm(direction);
    if (!(dir_norm > 0.0)) throw std::runtime_error("zero constrained tangent descent direction");
    if (dir_norm > options.max_atom_step) {
      const double scale_cap = options.max_atom_step / dir_norm;
      for (double& v : direction) v *= scale_cap;
      slope *= scale_cap;
    }

    // Backtracking Armijo line search with SHAKE/RATTLE retraction onto c(x) = 0.
    EnergyForces accepted;
    std::vector<double> trial(n);
    ConstraintState trial_state;
    double scale = 1.0;
    bool found = false;
    bool had_eval = false;
    std::string last_retract_err;
    for (std::size_t attempt = 0; attempt < options.max_backtracks; ++attempt) {
      for (std::size_t i = 0; i < n; ++i) trial[i] = x[i] + scale * direction[i];
      std::string retract_err;
      if (!project_onto_constraints(resolved, trial, options, trial_state, retract_err)) {
        last_retract_err = std::move(retract_err);
        scale *= 0.5;
        continue;
      }
      std::vector<double> disp(n);
      for (std::size_t i = 0; i < n; ++i) disp[i] = trial[i] - x[i];
      if (maximum_atomic_norm(disp) > options.max_atom_step + 1e-12) {
        scale *= 0.5;
        continue;
      }

      // Do not suppress electronic convergence or resource failures by retry.
      EnergyForces candidate = checked(trial);
      had_eval = true;

      std::vector<double> cand_g(n);
      for (std::size_t i = 0; i < n; ++i) cand_g[i] = -candidate.forces[i];
      const auto cand_gt = project_tangent(trial_state, cand_g);
      const double cand_proj_fmax = maximum_atomic_norm(cand_gt);

      const bool armijo_ok = candidate.energy <= current.energy + 1e-4 * scale * slope;
      const bool grid_noise_converged = cand_proj_fmax <= options.force_tolerance &&
                                        trial_state.max_residual <= options.constraint_tolerance &&
                                        candidate.energy <= current.energy + 1e-7;
      if (armijo_ok || grid_noise_converged) {
        accepted = std::move(candidate);
        found = true;
        break;
      }

      const double denom = 2.0 * (candidate.energy - current.energy - scale * slope);
      if (denom > 0.0 && std::isfinite(denom)) {
        const double quad = (-slope * scale * scale) / denom;
        scale = std::clamp(quad, 0.1 * scale, 0.5 * scale);
      } else {
        scale *= 0.5;
      }
    }
    if (!found) {
      if (!had_eval && !last_retract_err.empty()) throw std::runtime_error(last_retract_err);
      throw std::runtime_error("constrained geometry Armijo line search failed");
    }

    // Vector-transport stored L-BFGS pairs into T_{x_new} M and append the new pair.
    std::vector<TangentPair> transported;
    transported.reserve(options.history);
    for (auto& pair : history) {
      auto ts = project_tangent(trial_state, pair.s);
      auto ty = project_tangent(trial_state, pair.y);
      const double sy = dot(ts, ty);
      const double ss = dot(ts, ts);
      const double yy = dot(ty, ty);
      if (std::isfinite(sy) && sy > 1e-10 * std::sqrt(ss * yy) && yy > 0.0) {
        transported.push_back({std::move(ts), std::move(ty), 1.0 / sy});
      }
    }
    history = std::move(transported);

    std::vector<double> raw_s(n);
    for (std::size_t i = 0; i < n; ++i) raw_s[i] = trial[i] - x[i];
    std::vector<double> new_g(n);
    for (std::size_t i = 0; i < n; ++i) new_g[i] = -accepted.forces[i];
    const auto new_gt = project_tangent(trial_state, new_g);
    const auto old_gt_transported = project_tangent(trial_state, g_t);

    TangentPair update;
    update.s = project_tangent(trial_state, raw_s);
    update.y.resize(n);
    for (std::size_t i = 0; i < n; ++i) update.y[i] = new_gt[i] - old_gt_transported[i];
    const double sy = dot(update.s, update.y);
    const double ss = dot(update.s, update.s);
    const double yy = dot(update.y, update.y);
    if (std::isfinite(sy) && sy > 1e-10 * std::sqrt(ss * yy) && yy > 0.0) {
      update.inv_sy = 1.0 / sy;
      if (history.size() == options.history) history.erase(history.begin());
      history.push_back(std::move(update));
    } else {
      history.clear();
    }

    x = std::move(trial);
    current = std::move(accepted);
    state = std::move(trial_state);
  }
  throw std::logic_error("unreachable constrained geometry convergence branch");
}

}  // namespace detail

// Validate, resolve nullopt targets, and project initial coordinates onto the
// internal-coordinate constraint manifold before running multi-stage solvers.
inline PreparedConstraints prepare_constrained_coordinates(std::span<const double> initial,
                                                           const Options& options) {
  if (initial.empty() || initial.size() % 3 != 0 ||
      !std::all_of(initial.begin(), initial.end(), [](double v) { return std::isfinite(v); })) {
    throw std::invalid_argument("initial geometry must be finite atom-major Bohr coordinates");
  }
  PreparedConstraints out;
  out.coordinates.assign(initial.begin(), initial.end());
  if (options.constraints.empty()) return out;

  out.resolved_constraints = detail::validate_and_resolve_constraints(initial, options);
  detail::ConstraintState state;
  std::string err;
  if (!detail::project_onto_constraints(out.resolved_constraints, out.coordinates, options, state,
                                        err)) {
    throw std::runtime_error(err);
  }
  out.constraint_residual_norm = state.residual_norm;
  out.max_constraint_residual = state.max_residual;
  out.min_singular_value = state.min_singular_value;
  return out;
}

// Validate constraints and check initial Jacobian rank without projecting or
// evaluating electronic energies (used for --plan-only dry runs).
inline std::vector<Constraint> validate_constraints_plan(std::span<const double> initial,
                                                         const Options& options) {
  if (initial.empty() || initial.size() % 3 != 0 ||
      !std::all_of(initial.begin(), initial.end(), [](double v) { return std::isfinite(v); })) {
    throw std::invalid_argument("initial geometry must be finite atom-major Bohr coordinates");
  }
  if (options.constraints.empty()) return {};
  auto resolved = detail::validate_and_resolve_constraints(initial, options);
  detail::ConstraintState state;
  std::string err;
  if (!detail::evaluate_constraint_state(resolved, initial, options, state, err)) {
    throw std::runtime_error(err);
  }
  return resolved;
}

// Standalone Cartesian L-BFGS (or constrained Riemannian L-BFGS when
// options.constraints is non-empty); accepts only energy-decreasing moves under
// Armijo and atom-wise step bounds. A fresh call resets all Hessian history at
// stage changes. Exhaustion and native electronic failures never masquerade as
// convergence.
inline Result minimize(std::span<const double> initial, const Options& options,
                       const Evaluator& evaluate) {
  if (!options.constraints.empty()) return detail::minimize_constrained(initial, options, evaluate);
  detail::validate_common(initial, options, evaluate);
  const std::size_t n = initial.size();
  const auto checked = [&](std::span<const double> position) {
    EnergyForces result = evaluate(position);
    if (!std::isfinite(result.energy) || result.forces.size() != n ||
        !std::all_of(result.forces.begin(), result.forces.end(),
                     [](double f) { return std::isfinite(f); }))
      throw std::runtime_error("geometry evaluator returned nonfinite energy or invalid forces");
    return result;
  };
  std::vector<double> x(initial.begin(), initial.end());
  EnergyForces current = checked(x);
  return detail::minimize_cartesian_loop(std::move(x), std::move(current), 0, 1, options, checked);
}

// Molecular geometry optimization in Redundant / Delocalized Internal Coordinates
// with Lindh (1995) model initial Hessian and Trust-Radius RFO-BFGS, or constrained
// Riemannian Projected L-BFGS when options.constraints is non-empty.
// Falls back cleanly to Cartesian L-BFGS for 1-atom systems, large (>120-atom)
// systems, or rank-deficient coordinate topologies (unconstrained).
inline Result minimize(std::span<const int> atomic_numbers, std::span<const double> initial,
                       const Options& options, const Evaluator& evaluate) {
  detail::validate_common(initial, options, evaluate);
  const std::size_t n = initial.size();
  const std::size_t natoms = n / 3;
  if (atomic_numbers.size() != natoms ||
      !std::all_of(atomic_numbers.begin(), atomic_numbers.end(), [](int z) { return z >= 1; }))
    throw std::invalid_argument("atomic_numbers must provide one positive Z per atom");
  if (!options.constraints.empty()) return detail::minimize_constrained(initial, options, evaluate);

  std::size_t evaluations = 0;
  const auto checked = [&](std::span<const double> position) {
    EnergyForces result = evaluate(position);
    ++evaluations;
    if (!std::isfinite(result.energy) || result.forces.size() != n ||
        !std::all_of(result.forces.begin(), result.forces.end(),
                     [](double f) { return std::isfinite(f); }))
      throw std::runtime_error("geometry evaluator returned nonfinite energy or invalid forces");
    return result;
  };

  std::vector<double> x(initial.begin(), initial.end());
  EnergyForces current = checked(x);
  const double initial_energy = current.energy;

  const double initial_fmax = maximum_atomic_norm(current.forces);
  if (initial_fmax <= options.force_tolerance) {
    Result out;
    out.coordinates = std::move(x);
    out.energy = current.energy;
    out.max_force = initial_fmax;
    out.steps = 0;
    out.evaluations = evaluations;
    out.projected_max_force = initial_fmax;
    out.projected_gradient_norm = detail::norm2(current.forces);
    return out;
  }

  // Bounded fallback to Cartesian L-BFGS for single-atom or >120-atom systems.
  if (natoms <= 1 || natoms > detail::kMaxInternalAtoms) {
    const auto raw_checked = [&](std::span<const double> position) {
      EnergyForces result = evaluate(position);
      if (!std::isfinite(result.energy) || result.forces.size() != n ||
          !std::all_of(result.forces.begin(), result.forces.end(),
                       [](double f) { return std::isfinite(f); }))
        throw std::runtime_error("geometry evaluator returned nonfinite energy or invalid forces");
      return result;
    };
    return detail::minimize_cartesian_loop(std::move(x), std::move(current), 0, evaluations,
                                           options, raw_checked);
  }

  const auto fallback_cartesian = [&](std::size_t step_now) {
    const auto raw_checked = [&](std::span<const double> position) {
      EnergyForces result = evaluate(position);
      if (!std::isfinite(result.energy) || result.forces.size() != n ||
          !std::all_of(result.forces.begin(), result.forces.end(),
                       [](double f) { return std::isfinite(f); }))
        throw std::runtime_error("geometry evaluator returned nonfinite energy or invalid forces");
      return result;
    };
    return detail::minimize_cartesian_loop(std::move(x), std::move(current), step_now, evaluations,
                                           options, raw_checked);
  };

  auto sys_opt = detail::build_internal_system(atomic_numbers, x);
  if (!sys_opt) return fallback_cartesian(0);
  detail::InternalSystem sys = std::move(*sys_opt);
  std::vector<double> h_s = detail::build_lindh_hessian(sys, atomic_numbers, x);
  bool hessian_is_fresh = true;

  std::vector<double> q_cur, b_s, g_chol;
  if (!detail::evaluate_delocalized_state(sys, x, q_cur, b_s, g_chol)) return fallback_cartesian(0);

  const double tau_max = std::min(0.65, std::max(0.30, options.max_atom_step * 2.5));
  const double tau_min = 1e-6;
  double tau = std::min(tau_max, std::max(0.05, std::min(0.30, options.max_atom_step * 1.5)));
  int refreshes = 0;

  for (std::size_t step = 0; step <= options.max_steps; ++step) {
    const double fmax = maximum_atomic_norm(current.forces);
    if (fmax <= options.force_tolerance) {
      Result out;
      out.coordinates = std::move(x);
      out.energy = current.energy;
      out.max_force = fmax;
      out.steps = step;
      out.evaluations = evaluations;
      out.projected_max_force = fmax;
      out.projected_gradient_norm = detail::norm2(current.forces);
      return out;
    }
    if (step == options.max_steps)
      throw std::runtime_error(
          "geometry optimization exhausted its step budget without convergence");

    std::vector<double> g_x(n);
    for (std::size_t i = 0; i < n; ++i) g_x[i] = -current.forces[i];
    std::vector<double> g_s = detail::project_gradient(sys.m, n, b_s, g_chol, g_x);

    EnergyForces accepted;
    std::vector<double> trial(n);
    bool found = false;
    bool used_cartesian_step = false;
    double accepted_rho = 1.0;
    double accepted_step_norm = 0.0;

    for (std::size_t attempt = 0; attempt < options.max_backtracks; ++attempt) {
      // If multiple rejections occurred with an accumulated BFGS Hessian, reset to Lindh once.
      if (attempt == 3 && !hessian_is_fresh) {
        h_s = detail::build_lindh_hessian(sys, atomic_numbers, x);
        hessian_is_fresh = true;
      }

      detail::RfoStep rfo;
      bool rfo_ok = detail::solve_rfo_step(sys.m, h_s, g_s, tau, rfo);
      used_cartesian_step = false;
      bool bt_ok = false;

      if (rfo_ok) {
        std::vector<double> ds = rfo.delta_s;
        for (int halve = 0; halve < 5; ++halve) {
          if (detail::back_transform(sys, x, q_cur, b_s, g_chol, ds, trial)) {
            std::vector<double> dx(n);
            for (std::size_t i = 0; i < n; ++i) dx[i] = trial[i] - x[i];
            const double max_disp = maximum_atomic_norm(dx);
            if (max_disp <= options.max_atom_step * (1.0 + 1e-6)) {
              bt_ok = true;
              break;
            }
            // Scale internal step down to honor options.max_atom_step strictly.
            const double shrink = 0.95 * options.max_atom_step / max_disp;
            for (double& v : ds) v *= shrink;
            rfo.step_norm *= shrink;
            // Recompute predicted quadratic energy change for scaled ds.
            double gds = dot(g_s, ds);
            double dshds = 0.0;
            for (std::size_t i = 0; i < sys.m; ++i) {
              double row_sum = 0.0;
              for (std::size_t j = 0; j < sys.m; ++j) row_sum += h_s[i * sys.m + j] * ds[j];
              dshds += ds[i] * row_sum;
            }
            rfo.predicted_dE = gds + 0.5 * dshds;
          } else {
            for (double& v : ds) v *= 0.5;
            rfo.step_norm *= 0.5;
            rfo.predicted_dE *= 0.5;
          }
        }
      }

      if (!bt_ok) {
        // Safe bounded Cartesian steepest-descent step if back-transformation failed.
        used_cartesian_step = true;
        const double step_cap = std::min(tau, options.max_atom_step);
        const double scale = (fmax > 0.0) ? std::min(0.5, step_cap / fmax) : 0.0;
        for (std::size_t i = 0; i < n; ++i) trial[i] = x[i] + scale * current.forces[i];
        rfo.step_norm = scale * fmax;
        rfo.predicted_dE = -scale * dot(current.forces, current.forces);
      }

      // Do not suppress electronic convergence or resource failures by retry.
      EnergyForces candidate = checked(trial);
      const double actual_dE = candidate.energy - current.energy;
      const double cand_fmax = maximum_atomic_norm(candidate.forces);
      const double rho = (rfo.predicted_dE < -1e-15) ? (actual_dE / rfo.predicted_dE) : 0.0;

      // Accept downhill moves (and allow tiny numerical-grid noise <= 1e-7 Ha
      // near convergence only when max force strictly decreases and energy stays
      // below initial energy).
      const bool energy_down =
          actual_dE < 0.0 && (rho >= 0.05 || rfo.step_norm <= 1e-4 ||
                              cand_fmax <= options.force_tolerance || used_cartesian_step);
      const bool grid_noise_converging =
          actual_dE <= 1e-7 && candidate.energy <= initial_energy + 1e-12 &&
          ((cand_fmax < 0.9 * fmax && actual_dE < 0.0 + 1e-7 &&
            candidate.energy < initial_energy) ||
           (cand_fmax <= options.force_tolerance && candidate.energy <= initial_energy));

      if (energy_down || grid_noise_converging) {
        accepted = std::move(candidate);
        accepted_rho = rho;
        accepted_step_norm = rfo.step_norm;
        found = true;
        break;
      }

      // Reject trial step: shrink trust radius and retry.
      tau = std::max(tau_min, 0.5 * std::min(tau, std::max(rfo.step_norm, tau_min)));
    }
    if (!found) throw std::runtime_error("geometry trust-region line search failed");

    // Update trust radius from actual/predicted quadratic model agreement.
    if (accepted_rho >= 0.75 && accepted_rho <= 1.25 && accepted_step_norm >= 0.85 * tau) {
      tau = std::min(tau_max, tau * 1.5);
    } else if (accepted_rho < 0.25 && !used_cartesian_step) {
      tau = std::max(tau_min, 0.5 * std::min(tau, std::max(accepted_step_norm, tau_min)));
    }

    // Evaluate delocalized state at accepted geometry and update Hessian.
    std::vector<double> q_new, b_new, g_chol_new;
    const bool geometry_clean =
        !used_cartesian_step && !detail::needs_coordinate_refresh(sys, trial) &&
        detail::evaluate_delocalized_state(sys, trial, q_new, b_new, g_chol_new);
    if (geometry_clean) {
      std::vector<double> g_x_new(n);
      for (std::size_t i = 0; i < n; ++i) g_x_new[i] = -accepted.forces[i];
      const auto g_s_new = detail::project_gradient(sys.m, n, b_new, g_chol_new, g_x_new);
      const auto actual_ds = detail::project_primitive_diff(sys, q_new, q_cur);
      std::vector<double> dg_s(sys.m);
      for (std::size_t i = 0; i < sys.m; ++i) dg_s[i] = g_s_new[i] - g_s[i];
      if (!detail::update_hessian(sys.m, h_s, actual_ds, dg_s)) {
        h_s = detail::build_lindh_hessian(sys, atomic_numbers, trial);
        hessian_is_fresh = true;
      } else {
        hessian_is_fresh = false;
      }
      q_cur = std::move(q_new);
      b_s = std::move(b_new);
      g_chol = std::move(g_chol_new);
      x = std::move(trial);
      current = std::move(accepted);
    } else {
      // Geometry crossed a coordinate singularity (e.g., bend approached 180 deg)
      // or required a Cartesian fallback step: rebuild delocalized coordinates at
      // the new accepted geometry (or fall back cleanly to Cartesian L-BFGS).
      x = std::move(trial);
      current = std::move(accepted);
      if (++refreshes <= 8) {
        auto rebuilt = detail::build_internal_system(atomic_numbers, x);
        if (rebuilt && detail::evaluate_delocalized_state(*rebuilt, x, q_cur, b_s, g_chol)) {
          sys = std::move(*rebuilt);
          h_s = detail::build_lindh_hessian(sys, atomic_numbers, x);
          hessian_is_fresh = true;
          continue;
        }
      }
      return fallback_cartesian(step + 1);
    }
  }
  throw std::logic_error("unreachable geometry convergence branch");
}

}  // namespace generativeqc::geometry
#endif
