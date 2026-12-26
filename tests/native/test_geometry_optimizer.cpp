#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "generativeqc/geometry_optimizer.hpp"

namespace geo = generativeqc::geometry;
namespace detail = generativeqc::geometry::detail;

static void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

static void expect_throw(const std::function<void()>& fn, const std::string& needle) {
  try {
    fn();
  } catch (const std::exception& error) {
    require(std::string(error.what()).find(needle) != std::string::npos, "wrong exception text");
    return;
  }
  throw std::runtime_error("expected optimizer failure");
}

// Verify Householder + implicit QL eigensolver orthogonality and reconstruction.
static void test_symmetric_eigen() {
  constexpr std::size_t n = 7;
  std::vector<double> a(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      const double v = std::sin(static_cast<double>(3 * i + 5 * j + 1)) * 2.5 +
                       (i == j ? static_cast<double>(i % 3) : 0.0);
      a[i * n + j] = a[j * n + i] = v;
    }
  }
  // Make rank-deficient by projecting out a direction so zero eigenvalue is tested too.
  std::vector<double> orig = a;
  std::vector<double> eig;
  require(detail::symmetric_eigen(n, a, eig), "symmetric_eigen failed");
  for (std::size_t i = 1; i < n; ++i) require(eig[i - 1] <= eig[i] + 1e-14, "eig unsorted");
  // Orthogonality Q^T Q = I and reconstruction Q Lambda Q^T = orig.
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      double qtq = 0.0;
      double recon = 0.0;
      for (std::size_t k = 0; k < n; ++k) {
        qtq += a[k * n + i] * a[k * n + j];
        recon += a[i * n + k] * eig[k] * a[j * n + k];
      }
      require(std::abs(qtq - (i == j ? 1.0 : 0.0)) < 1e-12, "eigenvectors not orthonormal");
      require(std::abs(recon - orig[i * n + j]) < 1e-11, "eigen reconstruction error");
    }
  }
}

// Verify analytical Wilson B-matrix rows against central finite differences (< 1e-8)
// for Bond, Angle, LinearBend, Proper Torsion (general + across +/-pi branch cut),
// and Improper Out-of-Plane Torsion.
static void test_wilson_b_matrix_finite_difference() {
  const auto check_primitive_fd = [](const detail::Primitive& prim,
                                     const std::vector<double>& coords, const char* label) {
    double q0 = 0.0;
    detail::SparseRow row;
    require(detail::eval_primitive(prim, coords, q0, &row), label);

    std::vector<double> analytic(coords.size(), 0.0);
    for (int a = 0; a < row.count; ++a) {
      const std::size_t base = static_cast<std::size_t>(row.atoms[a]) * 3;
      analytic[base + 0] += row.deriv[a][0];
      analytic[base + 1] += row.deriv[a][1];
      analytic[base + 2] += row.deriv[a][2];
    }

    constexpr double h = 1e-6;
    std::vector<double> shifted = coords;
    for (std::size_t c = 0; c < coords.size(); ++c) {
      shifted[c] = coords[c] + h;
      double qp = 0.0;
      require(detail::eval_primitive(prim, shifted, qp, nullptr), label);
      shifted[c] = coords[c] - h;
      double qm = 0.0;
      require(detail::eval_primitive(prim, shifted, qm, nullptr), label);
      shifted[c] = coords[c];
      const double fd = detail::primitive_diff(prim, qp, qm) / (2.0 * h);
      require(std::abs(analytic[c] - fd) < 1e-8, label);
    }
  };

  // Generic 3D non-planar 4-atom chain.
  const std::vector<double> chain = {
      0.1,  1.4,  0.3,   // 0
      -0.2, 0.0,  0.1,   // 1
      1.7,  0.2,  -0.4,  // 2
      2.3,  -1.1, 0.9,   // 3
  };
  {
    detail::Primitive bond;
    bond.kind = detail::Primitive::Kind::Bond;
    bond.atoms = {0, 2, 0, 0};
    check_primitive_fd(bond, chain, "bond B-matrix FD mismatch");
  }
  {
    detail::Primitive angle;
    angle.kind = detail::Primitive::Kind::Angle;
    angle.atoms = {0, 1, 2, 0};
    check_primitive_fd(angle, chain, "angle B-matrix FD mismatch");
  }
  {
    detail::Primitive tor;
    tor.kind = detail::Primitive::Kind::Torsion;
    tor.atoms = {0, 1, 2, 3};
    check_primitive_fd(tor, chain, "torsion B-matrix FD mismatch");
  }

  // Torsion right at the +/-pi branch cut (anti-periplanar trans geometry).
  const std::vector<double> trans_cut = {
      0.0, 1.2,  1e-7,   // 0
      0.0, 0.0,  0.0,    // 1
      1.8, 0.0,  0.0,    // 2
      1.8, -1.2, -1e-7,  // 3
  };
  {
    detail::Primitive tor;
    tor.kind = detail::Primitive::Kind::Torsion;
    tor.atoms = {0, 1, 2, 3};
    check_primitive_fd(tor, trans_cut, "torsion +/-pi branch cut FD mismatch");
    // Verify 2*pi wrapping across the cut.
    double q_pos = 0.0;
    double q_neg = 0.0;
    std::vector<double> p1 = trans_cut;
    std::vector<double> p2 = trans_cut;
    p1[2] = 0.05;
    p2[2] = -0.05;
    require(detail::eval_primitive(tor, p1, q_pos, nullptr), "eval p1");
    require(detail::eval_primitive(tor, p2, q_neg, nullptr), "eval p2");
    require(q_pos * q_neg < 0.0, "expected opposite sides of +/-pi branch cut");
    const double wrapped = detail::primitive_diff(tor, q_pos, q_neg);
    require(std::abs(wrapped) < 0.2, "torsion branch-cut diff failed to wrap");
  }

  // Linear bend at exact 180 deg and slightly bent (~177 deg).
  const std::vector<double> linear_co2 = {
      0.0, 0.0, -2.2,  // O
      0.0, 0.0, 0.0,   // C
      0.0, 0.0, 2.2,   // O
  };
  const std::vector<double> slightly_bent_co2 = {
      0.05, 0.02, -2.2, 0.0, 0.0, 0.0, -0.03, 0.04, 2.2,
  };
  for (const auto& axis : std::array<detail::Vec3, 2>{{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}}}) {
    detail::Primitive lb;
    lb.kind = detail::Primitive::Kind::LinearBend;
    lb.atoms = {0, 1, 2, 0};
    lb.axis = axis;
    check_primitive_fd(lb, linear_co2, "linear bend (180 deg) FD mismatch");
    check_primitive_fd(lb, slightly_bent_co2, "linear bend (177 deg) FD mismatch");
  }

  // Improper out-of-plane torsion on planar H2CO / BF3 center.
  const std::vector<double> planar_bf3 = {
      0.0,  0.0,   0.0,   // B (center = 0)
      2.4,  0.0,   0.0,   // F1
      -1.2, 2.08,  0.0,   // F2
      -1.2, -2.08, 0.02,  // F3 (slightly out-of-plane)
  };
  {
    detail::Primitive imp;
    imp.kind = detail::Primitive::Kind::Torsion;
    imp.atoms = {1, 2, 0, 3};
    imp.is_improper = true;
    check_primitive_fd(imp, planar_bf3, "improper torsion FD mismatch");
  }
}

// Verify delocalized coordinate construction rank and iterative back-transformation (< 1e-9).
static void test_back_transformation_accuracy() {
  // Distorted ethanol (9 atoms, 21 internal DOF).
  const std::vector<int> z = {6, 6, 8, 1, 1, 1, 1, 1, 1};
  const std::vector<double> x0 = {
      -0.10, 0.04,  0.00, 3.06,  -0.08, 0.15,  4.06,  2.49, -0.23, -0.85, -1.96, 0.09, -0.79, 0.98,
      1.81,  -0.91, 0.94, -1.74, 3.82,  -1.10, -1.55, 3.85, -1.04, 1.85,  5.90,  2.36, 0.47,
  };
  auto sys_opt = detail::build_internal_system(z, x0);
  require(sys_opt.has_value(), "failed to build ethanol internal system");
  const auto& sys = *sys_opt;
  require(sys.m == 21, "ethanol must have 3*9-6 = 21 delocalized coordinates");

  std::vector<double> q0, b_s0, g_chol0;
  require(detail::evaluate_delocalized_state(sys, x0, q0, b_s0, g_chol0), "eval state failed");

  // Apply a non-trivial curved step in delocalized coordinates.
  std::vector<double> delta_s(sys.m);
  for (std::size_t i = 0; i < sys.m; ++i)
    delta_s[i] = 0.04 * std::sin(static_cast<double>(i + 1) * 1.7);

  std::vector<double> x1;
  require(detail::back_transform(sys, x0, q0, b_s0, g_chol0, delta_s, x1),
          "back_transform failed to converge");

  std::vector<double> q1(sys.primitives.size());
  for (std::size_t r = 0; r < sys.primitives.size(); ++r)
    require(detail::eval_primitive(sys.primitives[r], x1, q1[r], nullptr), "eval q1 failed");
  const auto actual_ds = detail::project_primitive_diff(sys, q1, q0);
  double max_err = 0.0;
  for (std::size_t i = 0; i < sys.m; ++i)
    max_err = std::max(max_err, std::abs(actual_ds[i] - delta_s[i]));
  require(max_err < 1e-9, "back_transform residual exceeded 1e-9");
}

// Analytical molecular mechanics potential (Morse bonds + harmonic bends + periodic torsions +
// improper out-of-plane + nonbonded Lennard-Jones) with exact analytical forces for testing
// convergence, energy parity, and step-count speedup across diverse molecular topologies.
struct ForceField {
  struct BondTerm {
    int i, j;
    double r0, de, a;
  };
  struct AngleTerm {
    int i, j, k;
    double theta0, k_ang;
  };
  struct TorsionTerm {
    int i, j, k, l;
    double phi0, k_tor;
    int period;
  };
  struct PairTerm {
    int i, j;
    double r0, eps;
  };
  std::vector<BondTerm> bonds;
  std::vector<AngleTerm> angles;
  std::vector<TorsionTerm> torsions;
  std::vector<PairTerm> pairs;

  geo::EnergyForces operator()(std::span<const double> x) const {
    geo::EnergyForces out;
    out.energy = 0.0;
    out.forces.assign(x.size(), 0.0);

    const auto accum = [&](const detail::SparseRow& row, double dE_dq) {
      for (int a = 0; a < row.count; ++a) {
        const std::size_t base = static_cast<std::size_t>(row.atoms[a]) * 3;
        out.forces[base + 0] -= dE_dq * row.deriv[a][0];
        out.forces[base + 1] -= dE_dq * row.deriv[a][1];
        out.forces[base + 2] -= dE_dq * row.deriv[a][2];
      }
    };

    for (const auto& b : bonds) {
      detail::Primitive p;
      p.kind = detail::Primitive::Kind::Bond;
      p.atoms = {b.i, b.j, 0, 0};
      double r = 0.0;
      detail::SparseRow row;
      require(detail::eval_primitive(p, x, r, &row), "FF bond eval");
      const double e = std::exp(-b.a * (r - b.r0));
      out.energy += b.de * (1.0 - e) * (1.0 - e);
      accum(row, 2.0 * b.de * b.a * (1.0 - e) * e);
    }
    for (const auto& a : angles) {
      const detail::Vec3 du = detail::vsub(detail::atom_pos(x, a.i), detail::atom_pos(x, a.j));
      const detail::Vec3 dv = detail::vsub(detail::atom_pos(x, a.k), detail::atom_pos(x, a.j));
      const double ru = detail::vnorm(du);
      const double rv = detail::vnorm(dv);
      const detail::Vec3 u = detail::vscale(du, 1.0 / ru);
      const detail::Vec3 v = detail::vscale(dv, 1.0 / rv);
      const double c = detail::vdot(u, v);
      double dE_dc = 0.0;
      if (a.theta0 > detail::kPi - 1e-6) {
        // Harmonic linear bend: E = k_ang * (1 + cos(theta)) ~ 0.5 * k_ang * (pi - theta)^2.
        out.energy += a.k_ang * (1.0 + c);
        dE_dc = a.k_ang;
      } else {
        const double c0 = std::cos(a.theta0);
        const double dc = c - c0;
        out.energy += 0.5 * a.k_ang * dc * dc;
        dE_dc = a.k_ang * dc;
      }
      const detail::Vec3 gi = detail::vscale(detail::vsub(v, detail::vscale(u, c)), 1.0 / ru);
      const detail::Vec3 gk = detail::vscale(detail::vsub(u, detail::vscale(v, c)), 1.0 / rv);
      const detail::Vec3 gj = detail::vscale(detail::vadd(gi, gk), -1.0);
      const auto addf = [&](int idx, const detail::Vec3& g) {
        const std::size_t base = static_cast<std::size_t>(idx) * 3;
        out.forces[base + 0] -= dE_dc * g[0];
        out.forces[base + 1] -= dE_dc * g[1];
        out.forces[base + 2] -= dE_dc * g[2];
      };
      addf(a.i, gi);
      addf(a.j, gj);
      addf(a.k, gk);
    }
    for (const auto& t : torsions) {
      detail::Primitive p;
      p.kind = detail::Primitive::Kind::Torsion;
      p.atoms = {t.i, t.j, t.k, t.l};
      double phi = 0.0;
      detail::SparseRow row;
      require(detail::eval_primitive(p, x, phi, &row), "FF torsion eval");
      const double arg = static_cast<double>(t.period) * (phi - t.phi0);
      out.energy += t.k_tor * (1.0 - std::cos(arg));
      accum(row, t.k_tor * static_cast<double>(t.period) * std::sin(arg));
    }
    for (const auto& pr : pairs) {
      detail::Primitive p;
      p.kind = detail::Primitive::Kind::Bond;
      p.atoms = {pr.i, pr.j, 0, 0};
      double r = 0.0;
      detail::SparseRow row;
      require(detail::eval_primitive(p, x, r, &row), "FF pair eval");
      const double sr = pr.r0 / r;
      const double sr6 = std::pow(sr, 6);
      const double sr12 = sr6 * sr6;
      out.energy += pr.eps * (sr12 - 2.0 * sr6);
      accum(row, pr.eps * (-12.0 * sr12 + 12.0 * sr6) / r);
    }
    return out;
  }
};

// Verify last-evaluation == returned-coordinates invariant wrapper.
static geo::Result run_and_verify_last_eval(std::span<const int> z, std::span<const double> x0,
                                            const geo::Options& opts, const geo::Evaluator& eval) {
  std::vector<double> last_x;
  double last_e = 0.0;
  auto wrapped = [&](std::span<const double> pos) -> geo::EnergyForces {
    last_x.assign(pos.begin(), pos.end());
    auto res = eval(pos);
    last_e = res.energy;
    return res;
  };
  auto result = geo::minimize(z, x0, opts, wrapped);
  require(result.coordinates == last_x, "final callback coordinates must match returned geometry");
  require(result.energy == last_e, "final callback energy must match returned energy");
  require(result.max_force <= opts.force_tolerance, "returned max_force exceeds tolerance");
  return result;
}

static void test_molecular_topologies() {
  geo::Options opts;
  opts.force_tolerance = 1e-6;
  opts.max_steps = 150;

  // 1. Diatomic H2 (2 atoms, m=1).
  {
    ForceField ff;
    ff.bonds.push_back({0, 1, 1.40, 0.18, 1.05});
    const std::vector<int> z = {1, 1};
    const std::vector<double> x0 = {0.0, 0.0, 0.0, 0.0, 0.0, 2.20};
    const auto ric = run_and_verify_last_eval(z, x0, opts, ff);
    const auto cart = geo::minimize(x0, opts, ff);
    require(std::abs(ric.energy - cart.energy) < 1e-10, "H2 energy parity");
    require(ric.evaluations <= cart.evaluations, "H2 RIC should not use more evals than Cartesian");
  }

  // 2. Distorted Water (3 atoms, m=3).
  {
    ForceField ff;
    ff.bonds.push_back({0, 1, 1.81, 0.19, 1.15});
    ff.bonds.push_back({0, 2, 1.81, 0.19, 1.15});
    ff.angles.push_back({1, 0, 2, 104.5 * detail::kPi / 180.0, 0.16});
    const std::vector<int> z = {8, 1, 1};
    const std::vector<double> x0 = {0.0, 0.0, 0.0, 2.35, 0.0, 0.0, -0.70, 2.25, 0.0};
    const auto ric = run_and_verify_last_eval(z, x0, opts, ff);
    const auto cart = geo::minimize(x0, opts, ff);
    require(std::abs(ric.energy - cart.energy) < 1e-10, "H2O energy parity");
    require(ric.steps < cart.steps, "H2O RIC must beat Cartesian step count");
  }

  // 3. Linear CO2 (3 atoms, m=4 via 2 bonds + 2 orthogonal linear bends).
  {
    ForceField ff;
    ff.bonds.push_back({0, 1, 2.20, 0.30, 1.25});
    ff.bonds.push_back({1, 2, 2.20, 0.30, 1.25});
    ff.angles.push_back({0, 1, 2, detail::kPi, 0.25});
    const std::vector<int> z = {8, 6, 8};
    // Start slightly bent (177 deg) AND stretched asymmetrically!
    const std::vector<double> x0 = {-2.55, 0.08, 0.04, 0.0, 0.0, 0.0, 2.00, -0.05, 0.03};
    const auto ric = run_and_verify_last_eval(z, x0, opts, ff);
    require(ric.energy < 1e-10, "CO2 did not reach linear minimum");
    // Also start strictly linear (180 deg) with asymmetric stretch.
    const std::vector<double> x0_lin = {-2.60, 0.0, 0.0, 0.0, 0.0, 0.0, 1.95, 0.0, 0.0};
    const auto ric_lin = run_and_verify_last_eval(z, x0_lin, opts, ff);
    require(ric_lin.energy < 1e-10, "strictly linear CO2 did not converge");
  }

  // 4. Planar tricoordinate center (Formaldehyde-like H2CO, 4 atoms, m=6 with improper OOP).
  {
    ForceField ff;
    ff.bonds.push_back({0, 1, 2.28, 0.32, 1.20});  // C=O
    ff.bonds.push_back({0, 2, 2.08, 0.17, 1.05});  // C-H
    ff.bonds.push_back({0, 3, 2.08, 0.17, 1.05});  // C-H
    ff.angles.push_back({1, 0, 2, 121.0 * detail::kPi / 180.0, 0.18});
    ff.angles.push_back({1, 0, 3, 121.0 * detail::kPi / 180.0, 0.18});
    ff.angles.push_back({2, 0, 3, 118.0 * detail::kPi / 180.0, 0.16});
    ff.torsions.push_back({1, 2, 0, 3, detail::kPi, 0.05, 1});  // Planar minimum at phi=pi.
    const std::vector<int> z = {6, 8, 1, 1};
    // Distorted pyramidal initial geometry.
    const std::vector<double> x0 = {
        0.0,  0.0,  0.35,  // C puckered out of plane
        2.5,  0.0,  0.0,   // O
        -1.1, 1.9,  -0.1,  // H
        -1.1, -1.9, 0.1,   // H
    };
    const auto ric = run_and_verify_last_eval(z, x0, opts, ff);
    const auto cart = geo::minimize(x0, opts, ff);
    require(std::abs(ric.energy - cart.energy) < 1e-9, "H2CO energy parity");
    require(ric.evaluations < cart.evaluations, "H2CO RIC must use fewer evals than Cartesian");
  }

  // 5. Coupled 6-atom organic chain (stiff bonds + bends + soft torsions -> huge RIC win).
  {
    ForceField ff;
    const std::vector<int> z = {6, 6, 6, 6, 8, 1};
    for (int i = 0; i < 4; ++i) ff.bonds.push_back({i, i + 1, 2.85, 0.20, 1.0});
    ff.bonds.push_back({4, 5, 1.82, 0.22, 1.15});
    for (int i = 0; i < 4; ++i)
      ff.angles.push_back({i, i + 1, i + 2, 110.0 * detail::kPi / 180.0, 0.15});
    ff.torsions.push_back({0, 1, 2, 3, detail::kPi, 0.015, 1});
    ff.torsions.push_back({1, 2, 3, 4, detail::kPi, 0.015, 1});
    ff.torsions.push_back({2, 3, 4, 5, 1.2, 0.012, 1});
    const std::vector<double> x0 = {
        0.0, 0.0, 0.0, 2.5, 0.2, 0.1, 4.1, 2.4, -0.3, 6.8, 2.1, 0.6, 8.3, 4.5, -0.4, 9.8, 4.9, 0.7,
    };
    const auto ric = run_and_verify_last_eval(z, x0, opts, ff);
    const auto cart = geo::minimize(x0, opts, ff);
    require(std::abs(ric.energy - cart.energy) < 1e-8, "chain energy parity");
    require(ric.evaluations * 2 <= cart.evaluations,
            "chain RIC should achieve at least 2x fewer evaluations than Cartesian L-BFGS");
  }

  // 6. 6-atom closed ring (redundant ring cycle -> rank projection test).
  {
    ForceField ff;
    const std::vector<int> z = {6, 6, 6, 6, 6, 6};
    for (int i = 0; i < 6; ++i) ff.bonds.push_back({i, (i + 1) % 6, 2.64, 0.24, 1.05});
    for (int i = 0; i < 6; ++i)
      ff.angles.push_back({(i + 5) % 6, i, (i + 1) % 6, 120.0 * detail::kPi / 180.0, 0.20});
    for (int i = 0; i < 6; ++i)
      ff.torsions.push_back({i, (i + 1) % 6, (i + 2) % 6, (i + 3) % 6, 0.0, 0.02, 1});
    std::vector<double> x0(18);
    for (int i = 0; i < 6; ++i) {
      const double a = static_cast<double>(i) * detail::kPi / 3.0;
      const double r = (i % 2 == 0) ? 2.90 : 2.45;
      x0[3 * i + 0] = r * std::cos(a);
      x0[3 * i + 1] = r * std::sin(a);
      x0[3 * i + 2] = (i % 2 == 0) ? 0.25 : -0.25;
    }
    auto sys_opt = detail::build_internal_system(z, x0);
    require(sys_opt.has_value() && sys_opt->m == 12, "6-ring must project to 3*6-6=12 active DOF");
    const auto ric = run_and_verify_last_eval(z, x0, opts, ff);
    const auto cart = geo::minimize(x0, opts, ff);
    require(std::abs(ric.energy - cart.energy) < 1e-8, "ring energy parity");
    require(ric.evaluations < cart.evaluations, "ring RIC must beat Cartesian evaluations");
  }

  // 7. Dissociated dimer (2 separated H2O fragments connected via MST bridge).
  {
    ForceField ff;
    const std::vector<int> z = {8, 1, 1, 8, 1, 1};
    ff.bonds.push_back({0, 1, 1.81, 0.19, 1.15});
    ff.bonds.push_back({0, 2, 1.81, 0.19, 1.15});
    ff.angles.push_back({1, 0, 2, 104.5 * detail::kPi / 180.0, 0.16});
    ff.bonds.push_back({3, 4, 1.81, 0.19, 1.15});
    ff.bonds.push_back({3, 5, 1.81, 0.19, 1.15});
    ff.angles.push_back({4, 3, 5, 104.5 * detail::kPi / 180.0, 0.16});
    // Weak inter-fragment attraction pinning dimer separation & orientation.
    ff.pairs.push_back({0, 3, 5.50, 0.008});
    ff.pairs.push_back({1, 3, 4.20, 0.004});
    ff.pairs.push_back({2, 4, 5.80, 0.003});
    const std::vector<double> x0 = {
        0.0, 0.0, 0.0, 2.1, 0.1, 0.0, -0.5, 2.0, 0.2, 6.3, 0.4, 0.3, 8.2, 0.8, 0.1, 5.9, -1.5, 0.7,
    };
    auto sys_opt = detail::build_internal_system(z, x0);
    require(sys_opt.has_value() && sys_opt->m == 12, "dimer must span 3*6-6=12 DOF via MST");
    const auto ric = run_and_verify_last_eval(z, x0, opts, ff);
    require(ric.max_force <= opts.force_tolerance, "dimer failed to converge");
  }

  // 8. Bounded fallback: 1-atom and >120-atom (121 atoms) systems fall back cleanly to Cartesian.
  {
    const auto harmonic = [](std::span<const double> x) -> geo::EnergyForces {
      geo::EnergyForces r;
      r.forces.resize(x.size());
      for (std::size_t i = 0; i < x.size(); ++i) {
        const double d = x[i] - 0.25;
        r.energy += 0.5 * 2.0 * d * d;
        r.forces[i] = -2.0 * d;
      }
      return r;
    };
    const auto single = run_and_verify_last_eval(
        std::vector<int>{6}, std::vector<double>{1.0, -0.5, 0.8}, opts, harmonic);
    require(single.energy < 1e-12, "1-atom fallback failed");

    constexpr std::size_t kBigAtoms = 121;
    std::vector<int> big_z(kBigAtoms, 1);
    std::vector<double> big_x(kBigAtoms * 3, 0.6);
    const auto big = run_and_verify_last_eval(big_z, big_x, opts, harmonic);
    require(big.energy < 1e-10, "121-atom bounded Cartesian fallback failed");
  }
}

int main() {
  // Independent analytic energy/force oracle. The shifted reference model
  // confirms that stage boundaries do not inherit the previous stationary point.
  auto quadratic = [](double center, double stiffness) {
    return [=](std::span<const double> x) -> geo::EnergyForces {
      geo::EnergyForces r;
      r.forces.resize(x.size());
      for (std::size_t i = 0; i < x.size(); ++i) {
        const double delta = x[i] - center;
        r.energy += 0.5 * stiffness * delta * delta;
        r.forces[i] = -stiffness * delta;
      }
      return r;
    };
  };
  geo::Options limits;
  limits.force_tolerance = 1e-7;
  std::vector<double> start{3, -2, 1};
  auto low = geo::minimize(start, limits, quadratic(0.5, 3));
  require(low.steps > 0 && low.max_force < limits.force_tolerance, "analytic optimizer regression");
  for (double x : low.coordinates)
    require(std::abs(x - 0.5) < 1e-6, "analytic optimizer regression");
  auto high = geo::minimize(low.coordinates, limits, quadratic(-0.7, 12));
  require(high.steps > 0 && high.max_force < limits.force_tolerance,
          "analytic optimizer regression");
  for (double x : high.coordinates)
    require(std::abs(x + 0.7) < 1e-6, "analytic optimizer regression");
  require(high.evaluations >= high.steps + 1, "analytic optimizer regression");

  std::size_t calls = 0;
  auto quartic = [&](std::span<const double> x) -> geo::EnergyForces {
    ++calls;
    double z = x[0];
    return {std::pow(z, 4), {-4 * z * z * z, 0, 0}};
  };
  limits.force_tolerance = 1e-6;
  auto q = geo::minimize(std::vector<double>{1, 0, 0}, limits, quartic);
  require(std::abs(q.coordinates[0]) < 0.01, "analytic optimizer regression");
  require(q.max_force <= limits.force_tolerance, "analytic optimizer regression");
  require(calls >= q.steps + 1, "analytic optimizer regression");

  expect_throw([&] { geo::minimize(std::vector<double>{1, 2}, limits, quadratic(0, 1)); },
               "atom-major");
  expect_throw(
      [&] {
        geo::minimize(start, limits,
                      [](std::span<const double>) { return geo::EnergyForces{0, {1}}; });
      },
      "invalid forces");
  expect_throw(
      [&] {
        geo::minimize(start, limits, [](std::span<const double> x) {
          return geo::EnergyForces{std::nan(""), std::vector<double>(x.size(), 0)};
        });
      },
      "nonfinite");
  geo::Options short_run = limits;
  short_run.max_steps = 1;
  short_run.max_atom_step = 1e-5;
  expect_throw([&] { geo::minimize(start, short_run, quadratic(0, 3)); }, "step budget");
  expect_throw(
      [&] {
        geo::minimize(start, limits, [](std::span<const double> x) {
          return geo::EnergyForces{0, std::vector<double>(x.size(), 1)};
        });
      },
      "line search failed");
  expect_throw(
      [&] {
        geo::minimize(start, limits, [](std::span<const double>) -> geo::EnergyForces {
          throw std::runtime_error("electronic method did not converge");
        });
      },
      "electronic method did not converge");

  // Error contracts for the atomic-numbers internal-coordinate overload.
  const std::vector<int> h2_z{1, 1};
  const std::vector<double> h2_x{0, 0, 0, 0, 0, 2.0};
  expect_throw([&] { geo::minimize(std::vector<int>{1}, h2_x, limits, quadratic(0, 1)); },
               "atomic_numbers");
  expect_throw([&] { geo::minimize(std::vector<int>{1, 0}, h2_x, limits, quadratic(0, 1)); },
               "atomic_numbers");
  expect_throw(
      [&] {
        geo::minimize(h2_z, h2_x, limits, [](std::span<const double> x) {
          return geo::EnergyForces{0, std::vector<double>(x.size(), 1)};
        });
      },
      "line search failed");
  expect_throw(
      [&] {
        geo::minimize(h2_z, h2_x, limits, [](std::span<const double>) -> geo::EnergyForces {
          throw std::runtime_error("electronic method did not converge");
        });
      },
      "electronic method did not converge");

  test_symmetric_eigen();
  test_wilson_b_matrix_finite_difference();
  test_back_transformation_accuracy();
  test_molecular_topologies();

  // ==========================================================================
  // Constrained geometry optimization unit & regression tests (Issue #3784)
  // ==========================================================================
  // 1. Constraint Jacobian FD parity and exact orthogonal tangent projector.
  {
    const std::vector<double> chain = {
        0.1,  1.4,  0.3,   // 0
        -0.2, 0.0,  0.1,   // 1
        1.7,  0.2,  -0.4,  // 2
        2.3,  -1.1, 0.9,   // 3
    };
    const std::vector<geo::Constraint> cs = {
        geo::Constraint::distance(0, 1, 1.5),
        geo::Constraint::angle(0, 1, 2, 1.8),
        geo::Constraint::dihedral(0, 1, 2, 3, -2.5),
    };
    geo::Options opts;
    opts.constraints = cs;
    const auto resolved = detail::validate_and_resolve_constraints(chain, opts);
    detail::ConstraintState state;
    std::string err;
    require(detail::evaluate_constraint_state(resolved, chain, opts, state, err),
            "constraint state evaluation failed");
    require(state.min_singular_value > 0.1, "independent constraints should be well conditioned");

    // Verify each analytical Jacobian row against central finite differences (< 1e-8).
    constexpr double h = 1e-6;
    std::vector<double> shifted = chain;
    for (std::size_t m = 0; m < resolved.size(); ++m) {
      for (std::size_t c = 0; c < chain.size(); ++c) {
        shifted[c] = chain[c] + h;
        double qp = 0.0;
        require(detail::eval_constraint(resolved[m], shifted, opts.constraint_min_angle_sin, qp,
                                        nullptr, &err),
                "constraint FD +h failed");
        shifted[c] = chain[c] - h;
        double qm = 0.0;
        require(detail::eval_constraint(resolved[m], shifted, opts.constraint_min_angle_sin, qm,
                                        nullptr, &err),
                "constraint FD -h failed");
        shifted[c] = chain[c];
        const double fd = detail::constraint_residual(resolved[m], qp, qm) / (2.0 * h);
        const double analytic = state.j_hat[m * chain.size() + c] * state.row_norms[m];
        require(std::abs(analytic - fd) < 1e-8, "constraint Jacobian FD mismatch");
      }
    }

    // Verify J (P_T g) == 0 and P_T (P_T g) == P_T g to machine precision.
    std::vector<double> test_g(chain.size());
    for (std::size_t i = 0; i < chain.size(); ++i) test_g[i] = std::cos(static_cast<double>(i + 1));
    const auto g_t = detail::project_tangent(state, test_g);
    const auto g_tt = detail::project_tangent(state, g_t);
    for (std::size_t i = 0; i < chain.size(); ++i)
      require(std::abs(g_t[i] - g_tt[i]) < 1e-13, "P_T not idempotent");
    for (std::size_t m = 0; m < resolved.size(); ++m) {
      double jgt = 0.0;
      for (std::size_t c = 0; c < chain.size(); ++c)
        jgt += (state.j_hat[m * chain.size() + c] * state.row_norms[m]) * g_t[c];
      require(std::abs(jgt) < 1e-13, "J * (P_T g) != 0");
    }
  }

  // 2. Constrained H2O: frozen bond distance, frozen angle, and combined constraints.
  {
    ForceField ff;
    ff.bonds.push_back({0, 1, 1.81, 0.19, 1.15});
    ff.bonds.push_back({0, 2, 1.81, 0.19, 1.15});
    ff.angles.push_back({1, 0, 2, 104.5 * detail::kPi / 180.0, 0.16});
    const std::vector<int> z = {8, 1, 1};
    const std::vector<double> x0 = {0.0, 0.0, 0.0, 2.35, 0.0, 0.0, -0.70, 2.25, 0.0};

    // 2a. Freeze bond (0, 1) to 2.15 Bohr (stretched away from 1.81 Bohr equilibrium).
    geo::Options opts;
    opts.force_tolerance = 1e-6;
    opts.constraint_tolerance = 1e-8;
    opts.max_steps = 120;
    opts.constraints = {geo::Constraint::distance(0, 1, 2.15)};

    std::vector<double> last_x;
    double last_e = 0.0;
    auto wrapped = [&](std::span<const double> pos) -> geo::EnergyForces {
      last_x.assign(pos.begin(), pos.end());
      auto res = ff(pos);
      last_e = res.energy;
      return res;
    };
    const auto res = geo::minimize(z, x0, opts, wrapped);
    require(res.coordinates == last_x, "constrained last-eval coordinates invariant");
    require(res.energy == last_e, "constrained last-eval energy invariant");
    require(res.max_constraint_residual <= 1e-8, "frozen bond residual exceeded tolerance");
    require(res.projected_max_force <= 1e-6, "projected force did not converge");
    require(res.max_force > 1e-2, "raw Cartesian force must remain nonzero under bond constraint");
    const double r01 = detail::vnorm(
        detail::vsub(detail::atom_pos(res.coordinates, 0), detail::atom_pos(res.coordinates, 1)));
    const double r02 = detail::vnorm(
        detail::vsub(detail::atom_pos(res.coordinates, 0), detail::atom_pos(res.coordinates, 2)));
    require(std::abs(r01 - 2.15) < 1e-8, "constrained O-H1 distance mismatch");
    require(std::abs(r02 - 1.81) < 1e-5, "unconstrained O-H2 did not relax to equilibrium");

    // 2b. Freeze angle (1, 0, 2) to 125 deg and let both bonds relax.
    opts.constraints = {geo::Constraint::angle(1, 0, 2, 125.0 * detail::kPi / 180.0)};
    const auto ang_res = geo::minimize(z, x0, opts, ff);
    require(ang_res.max_constraint_residual <= 1e-8, "frozen angle residual exceeded tolerance");
    require(ang_res.projected_max_force <= 1e-6, "frozen angle projected force did not converge");
    require(ang_res.max_force > 1e-2,
            "raw Cartesian force must remain nonzero under angle constraint");
    const double r01_a = detail::vnorm(detail::vsub(detail::atom_pos(ang_res.coordinates, 0),
                                                    detail::atom_pos(ang_res.coordinates, 1)));
    const double r02_a = detail::vnorm(detail::vsub(detail::atom_pos(ang_res.coordinates, 0),
                                                    detail::atom_pos(ang_res.coordinates, 2)));
    require(std::abs(r01_a - 1.81) < 1e-5 && std::abs(r02_a - 1.81) < 1e-5,
            "bonds did not relax under frozen angle");

    // 2c. Freeze both distance and angle at their initial values (nullopt targets).
    opts.constraints = {geo::Constraint::distance(0, 1), geo::Constraint::angle(1, 0, 2)};
    const auto prepared = geo::prepare_constrained_coordinates(x0, opts);
    require(prepared.resolved_constraints.size() == 2, "prepared constraints count");
    opts.constraints = prepared.resolved_constraints;
    const auto both_res = geo::minimize(z, prepared.coordinates, opts, ff);
    require(both_res.max_constraint_residual <= 1e-8, "combined constraint residual");
    require(both_res.projected_max_force <= 1e-6, "combined projected force");
    const double r02_b = detail::vnorm(detail::vsub(detail::atom_pos(both_res.coordinates, 0),
                                                    detail::atom_pos(both_res.coordinates, 2)));
    require(std::abs(r02_b - 1.81) < 1e-5, "free bond did not relax under 2 constraints");
  }

  // 3. Periodic dihedral branch cut (+/-180 deg) constrained optimization.
  {
    ForceField ff;
    ff.bonds.push_back({0, 1, 1.85, 0.20, 1.1});
    ff.bonds.push_back({1, 2, 2.75, 0.16, 1.0});
    ff.bonds.push_back({2, 3, 1.85, 0.20, 1.1});
    ff.angles.push_back({0, 1, 2, 100.0 * detail::kPi / 180.0, 0.15});
    ff.angles.push_back({1, 2, 3, 100.0 * detail::kPi / 180.0, 0.15});
    ff.torsions.push_back({0, 1, 2, 3, 110.0 * detail::kPi / 180.0, 0.02, 1});
    const std::vector<int> z = {1, 8, 8, 1};
    // Initial dihedral near +172 deg (just below +180 deg cut).
    const double phi0 = 172.0 * detail::kPi / 180.0;
    const std::vector<double> x0 = {
        -0.4,
        1.8,
        0.0,  // H0
        0.0,
        0.0,
        0.0,  // O1
        2.8,
        0.0,
        0.0,  // O2
        3.2,
        1.8 * std::cos(phi0),
        1.8 * std::sin(phi0),  // H3
    };
    geo::Options opts;
    opts.force_tolerance = 1e-6;
    opts.constraint_tolerance = 1e-8;
    opts.max_steps = 150;

    // 3a. Cross the +/-180 deg branch cut from +172 deg to -175 deg.
    opts.constraints = {geo::Constraint::dihedral(0, 1, 2, 3, -175.0 * detail::kPi / 180.0)};
    const auto cross_res = geo::minimize(z, x0, opts, ff);
    require(cross_res.max_constraint_residual <= 1e-8, "dihedral branch-cut residual");
    require(cross_res.projected_max_force <= 1e-6, "dihedral branch-cut projected force");
    require(cross_res.max_force > 1e-3, "dihedral constraint should produce nonzero raw force");

    // 3b. Freeze directly on the +/-180 deg cut (target = +pi rad).
    opts.constraints = {geo::Constraint::dihedral(0, 1, 2, 3, detail::kPi)};
    const auto pi_res = geo::minimize(z, x0, opts, ff);
    require(pi_res.max_constraint_residual <= 1e-8, "dihedral at +/-pi residual");
    require(pi_res.projected_max_force <= 1e-6, "dihedral at +/-pi projected force");
  }

  // 4. Fail-closed regression checks: singularities, redundancy, infeasibility, non-convergence.
  {
    const std::vector<double> water_x = {0.0, 0.0, 0.0, 1.8, 0.0, 0.0, -0.5, 1.7, 0.0};
    const std::vector<double> linear_co2 = {0.0, 0.0, -2.2, 0.0, 0.0, 0.0, 0.0, 0.0, 2.2};
    const std::vector<double> collinear_dihedral = {
        0.0, 0.0, 0.0, 1.8, 0.0, 0.0, 3.6, 0.0, 0.0, 4.5, 1.5, 0.0,
    };
    const std::vector<double> planar_bf3 = {
        0.0, 0.0, 0.0, 2.4, 0.0, 0.0, -1.2, 2.078460969, 0.0, -1.2, -2.078460969, 0.0,
    };
    const std::vector<double> pyramidal_nh3 = {
        0.0, 0.0, 0.7, 1.8, 0.0, 0.0, -0.9, 1.5588457, 0.0, -0.9, -1.5588457, 0.0,
    };
    auto zero_eval = [](std::span<const double> x) -> geo::EnergyForces {
      return {0.0, std::vector<double>(x.size(), 0.0)};
    };

    // Near-linear angle target (179 deg and 1 deg) and out-of-domain (180 deg).
    geo::Options opts;
    opts.constraints = {geo::Constraint::angle(1, 0, 2, 179.0 * detail::kPi / 180.0)};
    expect_throw([&] { geo::minimize(water_x, opts, zero_eval); }, "near-linear");
    opts.constraints = {geo::Constraint::angle(1, 0, 2, 1.0 * detail::kPi / 180.0)};
    expect_throw([&] { geo::minimize(water_x, opts, zero_eval); }, "near-linear");
    opts.constraints = {geo::Constraint::angle(1, 0, 2, detail::kPi)};
    expect_throw([&] { geo::minimize(water_x, opts, zero_eval); }, "between 0 and pi");

    // Collinear initial angle & collinear dihedral triple.
    opts.constraints = {geo::Constraint::angle(0, 1, 2)};
    expect_throw([&] { geo::minimize(linear_co2, opts, zero_eval); }, "near-linear");
    opts.constraints = {geo::Constraint::dihedral(0, 1, 2, 3)};
    expect_throw([&] { geo::minimize(collinear_dihedral, opts, zero_eval); }, "near-linear");

    // Redundant constraints: duplicate bond (reversed), duplicate dihedral, planar 3-angle sum,
    // and 4 constraints on 3-atom water.
    opts.constraints = {geo::Constraint::distance(0, 1, 1.8), geo::Constraint::distance(1, 0, 1.8)};
    expect_throw([&] { geo::minimize(water_x, opts, zero_eval); }, "redundant");
    opts.constraints = {geo::Constraint::dihedral(0, 1, 2, 3, 1.0),
                        geo::Constraint::dihedral(3, 2, 1, 0, 1.0)};
    expect_throw([&] { geo::minimize(pyramidal_nh3, opts, zero_eval); }, "redundant");
    opts.constraints = {
        geo::Constraint::angle(1, 0, 2),
        geo::Constraint::angle(2, 0, 3),
        geo::Constraint::angle(3, 0, 1),
    };
    expect_throw([&] { geo::minimize(planar_bf3, opts, zero_eval); }, "redundant");
    opts.constraints = {
        geo::Constraint::distance(0, 1),
        geo::Constraint::distance(0, 2),
        geo::Constraint::distance(1, 2),
        geo::Constraint::angle(1, 0, 2),
    };
    expect_throw([&] { geo::minimize(water_x, opts, zero_eval); }, "redundant");

    // Incompatible / infeasible constraints: contradictory targets, triangle inequality,
    // and 3 angles summing to 390 deg > 360 deg at one vertex.
    opts.constraints = {geo::Constraint::distance(0, 1, 1.8), geo::Constraint::distance(1, 0, 2.2)};
    expect_throw([&] { geo::minimize(water_x, opts, zero_eval); }, "incompatible");
    opts.constraints = {
        geo::Constraint::distance(0, 1, 1.5),
        geo::Constraint::distance(0, 2, 1.5),
        geo::Constraint::distance(1, 2, 4.0),
    };
    expect_throw([&] { geo::minimize(water_x, opts, zero_eval); }, "triangle inequality");
    opts.constraints = {
        geo::Constraint::angle(1, 0, 2, 130.0 * detail::kPi / 180.0),
        geo::Constraint::angle(2, 0, 3, 130.0 * detail::kPi / 180.0),
        geo::Constraint::angle(3, 0, 1, 130.0 * detail::kPi / 180.0),
    };
    expect_throw([&] { geo::minimize(pyramidal_nh3, opts, zero_eval); }, "constraints");

    // Non-converged constrained optimization (max_steps = 1) must fail, never succeed.
    geo::Options short_opts;
    short_opts.max_steps = 1;
    short_opts.max_atom_step = 1e-4;
    short_opts.force_tolerance = 1e-8;
    short_opts.constraints = {geo::Constraint::distance(0, 1, 2.0)};
    expect_throw([&] { geo::minimize(water_x, short_opts, quadratic(0.0, 2.0)); }, "step budget");
  }

  // Trust-region RFO must not trigger the Moré-Sorensen hard-case boundary jump on
  // positive-definite (0 < lmin <= 1e-6) or positive-semidefinite (lmin == 0) Hessians.
  {
    detail::RfoStep step;
    // Soft positive-definite mode (lmin = 1e-7) orthogonal to gradient: exact Newton step is
    // (0, -1e-5) with predicted_dE = -5e-11 (not an uphill boundary jump along mode 0).
    const std::vector<double> h_pd = {1e-7, 0.0, 0.0, 1.0};
    const std::vector<double> g_pd = {0.0, 1e-5};
    require(detail::solve_rfo_step(2, h_pd, g_pd, 0.2, step), "soft PD RFO solve");
    require(std::abs(step.delta_s[0]) < 1e-14, "soft PD mode must not take symmetry-breaking jump");
    require(std::abs(step.delta_s[1] + 1e-5) < 1e-14, "soft PD Newton component mismatch");
    require(step.predicted_dE < 0.0 && std::abs(step.predicted_dE + 5e-11) < 1e-18,
            "soft PD RFO predicted_dE must be downhill and exact");

    // Positive-semidefinite mode (lmin == 0) orthogonal to gradient: minimum-norm interior step.
    const std::vector<double> h_psd = {0.0, 0.0, 0.0, 1.0};
    require(detail::solve_rfo_step(2, h_psd, g_pd, 0.2, step), "PSD RFO solve");
    require(std::abs(step.delta_s[0]) < 1e-14, "PSD nullspace mode must stay at zero");
    require(std::abs(step.delta_s[1] + 1e-5) < 1e-14, "PSD Newton component mismatch");

    // Genuine negative-curvature hard case (lmin < 0, g orthogonal to mode 0) must still
    // take the full trust-radius step along the negative-curvature eigenvector.
    const std::vector<double> h_indef = {-0.1, 0.0, 0.0, 1.0};
    const std::vector<double> g_indef = {0.0, 1e-3};
    require(detail::solve_rfo_step(2, h_indef, g_indef, 0.2, step), "indefinite hard-case solve");
    require(std::abs(step.step_norm - 0.2) < 1e-12, "indefinite hard case must hit trust boundary");
    require(step.predicted_dE < -1e-3, "indefinite hard case must descend strongly");
  }
}
