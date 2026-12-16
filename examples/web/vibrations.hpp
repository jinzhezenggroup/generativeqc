#pragma once

#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <generativeqc/geometry_optimizer.hpp>
#include <numbers>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "runtime/web_threads.hpp"

namespace web_vibrations {

inline constexpr double step_bohr = 0.005;

// CODATA 2022 harmonic IR absorption intensity factor (km/mol per e^2 / amu).
inline constexpr double ir_intensity_km_mol_per_au2_amu = 974.8801118403106;

/** Force evaluation payload with optional electric dipole moment (e*Bohr) for IR intensities. */
struct ForceDipole {
  std::vector<double> forces;
  std::optional<std::array<double, 3>> dipole_au;
};

/** Use abridged CIAAW standard atomic weights. Elements without a standard
 * weight have no browser default; do not silently substitute a mass number. */
inline double mass(unsigned atomic_number) {
  constexpr std::array weights{
      0.,     1.0080, 4.0026, 6.94,   9.0122, 10.81,  12.011, 14.007, 15.999, 18.998, 20.180,
      22.990, 24.305, 26.982, 28.085, 30.974, 32.06,  35.45,  39.95,  39.098, 40.078, 44.956,
      47.867, 50.942, 51.996, 54.938, 55.845, 58.933, 58.693, 63.546, 65.38,  69.723, 72.630,
      74.922, 78.971, 79.904, 83.798, 85.468, 87.62,  88.906, 91.224, 92.906, 95.95,  0.,
      101.07, 102.91, 106.42, 107.87, 112.41, 114.82, 118.71, 121.76, 127.60, 126.90, 131.29,
      132.91, 137.33, 138.91, 140.12, 140.91, 144.24, 0.,     150.36, 151.96, 157.25, 158.93,
      162.50, 164.93, 167.26, 168.93, 173.05, 174.97, 178.49, 180.95, 183.84, 186.21, 190.23,
      192.22, 195.08, 196.97, 200.59, 204.38, 207.2,  208.98, 0.,     0.,     0.,     0.,
      0.,     0.,     232.04, 231.04, 238.03};
  if (atomic_number >= weights.size() || !weights[atomic_number])
    throw std::invalid_argument(
        "No standard atomic weight is available for an element in this geometry.");
  return weights[atomic_number];
}

/** Emit finite JSON numbers explicitly rather than invalid NaN/Infinity tokens. */
inline void write_number(std::ostream& out, double value) {
  if (std::isfinite(value))
    out << value;
  else
    out << "null";
}

/** Compute kJ/mol energy and J/(mol K) entropy/Cv for vibrations plus standard
 * 1 atm ideal-gas translational, rotational (sigma=1), and spin contributions.
 * A soft or imaginary mode makes the full harmonic partition function invalid. */
inline void write_thermo(std::ostream& out, std::span<const double> frequencies, double temperature,
                         double total_mass_amu,
                         const std::array<double, 3>& principal_moments_amu_bohr2,
                         Eigen::Index rotation_count, unsigned multiplicity) {
  constexpr double gas_constant = 8.31446261815324;
  constexpr double hc_over_k = 1.4387768775039338;
  constexpr double boltzmann = 1.380649e-23;
  constexpr double planck = 6.62607015e-34;
  constexpr double amu_kg = 1.66053906892e-27;
  constexpr double bohr_m = 5.29177210544e-11;
  constexpr double pressure_pa = 101325.0;
  if (std::ranges::any_of(frequencies, [](double frequency) { return frequency <= 1.; })) {
    out << "null";
    return;
  }
  double zpe = 0, thermal = 0, entropy = 0, heat_capacity = 0;
  for (const double frequency : frequencies) {
    const double kelvin = hc_over_k * frequency;
    zpe += gas_constant * kelvin / 2;
    const double scaled = kelvin / temperature;
    if (scaled > 700.) continue;
    const double exponential = std::exp(-scaled);
    const double vacancy = -std::expm1(-scaled);
    const double occupation = exponential / vacancy;
    thermal += gas_constant * kelvin * occupation;
    entropy += gas_constant * (scaled * occupation - std::log(vacancy));
    heat_capacity += gas_constant * std::pow(scaled / vacancy, 2) * exponential;
  }
  const double internal_energy = zpe + thermal;
  const double free_energy = (internal_energy - temperature * entropy) / 1000;

  // Ideal-gas translational (3 DOF, P = 1 atm) and rigid-rotor (sigma = 1) terms.
  const double mass_kg = total_mass_amu * amu_kg;
  const double q_trans =
      std::pow(2 * std::numbers::pi * mass_kg * boltzmann * temperature / (planck * planck), 1.5) *
      (boltzmann * temperature / pressure_pa);
  const double u_trans = 1.5 * gas_constant * temperature;
  const double s_trans = gas_constant * (std::log(q_trans) + 2.5);
  double u_rot = 0, s_rot = 0;
  const double moment_scale = amu_kg * bohr_m * bohr_m;
  const double rot_prefactor =
      planck * planck / (8 * std::numbers::pi * std::numbers::pi * boltzmann);
  if (rotation_count == 2) {
    const double moment =
        0.5 * (principal_moments_amu_bohr2[1] + principal_moments_amu_bohr2[2]) * moment_scale;
    const double theta_rot = rot_prefactor / moment;
    const double q_rot = temperature / theta_rot;
    u_rot = gas_constant * temperature;
    s_rot = gas_constant * (std::log(q_rot) + 1.0);
  } else if (rotation_count == 3) {
    const double t0 = rot_prefactor / (principal_moments_amu_bohr2[0] * moment_scale);
    const double t1 = rot_prefactor / (principal_moments_amu_bohr2[1] * moment_scale);
    const double t2 = rot_prefactor / (principal_moments_amu_bohr2[2] * moment_scale);
    const double q_rot =
        std::sqrt(std::numbers::pi * temperature * temperature * temperature / (t0 * t1 * t2));
    u_rot = 1.5 * gas_constant * temperature;
    s_rot = gas_constant * (std::log(q_rot) + 1.5);
  }
  const double s_elec = gas_constant * std::log(static_cast<double>(std::max(1u, multiplicity)));
  const double total_entropy = s_trans + s_rot + entropy + s_elec;
  const double enthalpy_corr =
      (u_trans + u_rot + internal_energy + gas_constant * temperature) / 1000;
  const double gibbs_corr = enthalpy_corr - temperature * total_entropy / 1000;

  if (!std::isfinite(internal_energy) || !std::isfinite(free_energy) || !std::isfinite(entropy) ||
      !std::isfinite(heat_capacity) || !std::isfinite(enthalpy_corr) ||
      !std::isfinite(gibbs_corr) || !std::isfinite(total_entropy)) {
    out << "null";
    return;
  }
  out << "{\"zpeKJMol\":";
  write_number(out, zpe / 1000);
  out << ",\"internalKJMol\":";
  write_number(out, internal_energy / 1000);
  out << ",\"helmholtzKJMol\":";
  write_number(out, free_energy);
  out << ",\"entropyJMolK\":";
  write_number(out, entropy);
  out << ",\"cvJMolK\":";
  write_number(out, heat_capacity);
  out << ",\"pressurePa\":" << pressure_pa << ",\"symmetryNumber\":1"
      << ",\"transInternalKJMol\":";
  write_number(out, u_trans / 1000);
  out << ",\"transEntropyJMolK\":";
  write_number(out, s_trans);
  out << ",\"rotInternalKJMol\":";
  write_number(out, u_rot / 1000);
  out << ",\"rotEntropyJMolK\":";
  write_number(out, s_rot);
  out << ",\"elecEntropyJMolK\":";
  write_number(out, s_elec);
  out << ",\"totalEntropyJMolK\":";
  write_number(out, total_entropy);
  out << ",\"enthalpyCorrectionKJMol\":";
  write_number(out, enthalpy_corr);
  out << ",\"gibbsCorrectionKJMol\":";
  write_number(out, gibbs_corr);
  out << '}';
}

/** A complete energy Hessian from paired force evaluations at +/-step_bohr.
 * Work in the mass-weighted complement of all rigid modes, rather than
 * deleting the five or six smallest eigenvalues (which could be imaginary).
 * Only a stationary central geometry qualifies for harmonic thermochemistry.
 */
template <typename Force, typename Progress>
void write_modes(std::ostream& out, std::span<const int> numbers, std::span<const double> xyz,
                 double temperature, Force&& force, Progress&& progress,
                 std::span<const double> precomputed_central_force = {},
                 unsigned multiplicity = 1) {
  using Eigen::Index;
  using Eigen::Matrix3d;
  using Eigen::MatrixXd;
  using Eigen::Vector3d;
  using Eigen::VectorXd;
  if (!std::isfinite(temperature) || temperature <= 0.)
    throw std::invalid_argument("Temperature must be finite and greater than 0 K.");
  constexpr std::size_t numeric_budget = 16u << 20;
  const auto size = xyz.size();
  if (!size || size > numeric_budget / sizeof(double) / (16 * size + 32))
    throw std::length_error("Dense vibrational workspace exceeds the browser's 16 MiB budget.");
  const auto dimension = static_cast<Index>(size);
  VectorXd root_mass(dimension);
  Vector3d center = Vector3d::Zero();
  double total_mass = 0;
  for (Index offset = 0; offset < dimension; offset += 3) {
    const double weight = mass(numbers[offset / 3]);
    root_mass.segment<3>(offset).setConstant(std::sqrt(weight));
    center += weight * Eigen::Map<const Vector3d>(xyz.data() + offset);
    total_mass += weight;
  }
  center /= total_mass;
  Matrix3d inertia = Matrix3d::Zero();
  MatrixXd rotations(dimension, 3);
  MatrixXd translations = MatrixXd::Zero(dimension, 3);
  for (Index offset = 0; offset < dimension; offset += 3) {
    const double weight = root_mass[offset] * root_mass[offset];
    const Vector3d centered = Eigen::Map<const Vector3d>(xyz.data() + offset) - center;
    inertia +=
        weight * (centered.squaredNorm() * Matrix3d::Identity() - centered * centered.transpose());
    translations.block<3, 3>(offset, 0).diagonal().setConstant(root_mass[offset] /
                                                               std::sqrt(total_mass));
    for (Index axis = 0; axis < 3; ++axis)
      rotations.block<3, 1>(offset, axis) =
          root_mass[offset] * Vector3d::Unit(axis).cross(centered);
  }
  const Eigen::SelfAdjointEigenSolver<Matrix3d> inertia_eigen(inertia);
  std::array<double, 3> principal_moments{0., 0., 0.};
  if (inertia_eigen.info() == Eigen::Success) {
    for (int axis = 0; axis < 3; ++axis)
      principal_moments[axis] = std::max(0., inertia_eigen.eigenvalues()[axis]);
  }
  rotations -= (translations * (translations.transpose() * rotations)).eval();
  Eigen::JacobiSVD<MatrixXd> rotation_svd(rotations, Eigen::ComputeThinU);
  const auto singular = rotation_svd.singularValues();
  const Index rotation_count =
      numbers.size() == 1 ? 0 : (singular.array() > 1e-8 * singular[0]).count();
  if (numbers.size() > 1 && rotation_count < 2)
    throw std::invalid_argument("The geometry has undefined rotational rank.");
  const Index rigid_count = 3 + rotation_count;
  constexpr double force_tolerance = generativeqc::geometry::Options{}.force_tolerance;
  double max_force = 0.;  // Translation invariance makes the isolated atom's force zero.
  auto eval_displacement = [&](std::span<const double> point) -> ForceDipole {
    auto raw = force(point);
    if constexpr (std::is_same_v<std::decay_t<decltype(raw)>, ForceDipole>) {
      return raw;
    } else {
      return ForceDipole{std::move(raw), std::nullopt};
    }
  };
  if (dimension != rigid_count) {
    if (precomputed_central_force.size() == size) {
      max_force = generativeqc::geometry::maximum_atomic_norm(precomputed_central_force);
    } else {
      progress(0);
      const auto central = eval_displacement(xyz);
      if (central.forces.size() != size)
        throw std::runtime_error("Incomplete force vector for the central geometry.");
      max_force = generativeqc::geometry::maximum_atomic_norm(central.forces);
    }
  }
  const bool stationary = max_force <= force_tolerance;
  out << "{\"temperatureK\":";
  write_number(out, temperature);
  out << ",\"stepBohr\":" << step_bohr << ",\"rigidCount\":" << rigid_count
      << ",\"stationary\":" << (stationary ? "true" : "false") << ",\"maxForceEhBohr\":";
  write_number(out, max_force);
  out << ",\"forceToleranceEhBohr\":" << force_tolerance;
  std::vector<double> frequencies;
  if (dimension == rigid_count) {
    out << ",\"asymmetry\":0,\"modes\":[],\"thermo\":";
    write_thermo(out, frequencies, temperature, total_mass, principal_moments, rotation_count,
                 multiplicity);
    out << '}';
    return;
  }
  MatrixXd rigid(dimension, rigid_count);
  rigid.leftCols(3) = translations;
  rigid.rightCols(rotation_count) = rotation_svd.matrixU().leftCols(rotation_count);
  const MatrixXd complement =
      Eigen::HouseholderQR<MatrixXd>(rigid).householderQ() *
      MatrixXd::Identity(dimension, dimension).rightCols(dimension - rigid_count);
  MatrixXd hessian(dimension, dimension);
  Eigen::Matrix<double, 3, Eigen::Dynamic> dipole_grad =
      Eigen::Matrix<double, 3, Eigen::Dynamic>::Zero(3, dimension);
  bool has_ir_intensities = true;
  const std::size_t total_displacements = static_cast<std::size_t>(2 * dimension);
  const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(total_displacements);
  if (nthreads <= 1U) {
    std::vector<double> displaced(xyz.begin(), xyz.end());
    for (Index column = 0; column < dimension; ++column) {
      displaced[column] = xyz[column] + step_bohr;
      const auto plus = eval_displacement(displaced);
      progress(2 * column + 1);
      displaced[column] = xyz[column] - step_bohr;
      const auto minus = eval_displacement(displaced);
      progress(2 * column + 2);
      displaced[column] = xyz[column];
      if (plus.forces.size() != size || minus.forces.size() != size)
        throw std::runtime_error("Incomplete force vector for a displaced geometry.");
      hessian.col(column) = (Eigen::Map<const VectorXd>(minus.forces.data(), dimension) -
                             Eigen::Map<const VectorXd>(plus.forces.data(), dimension)) /
                            (2 * step_bohr);
      if (plus.dipole_au && minus.dipole_au) {
        for (int axis = 0; axis < 3; ++axis) {
          dipole_grad(axis, column) =
              ((*plus.dipole_au)[axis] - (*minus.dipole_au)[axis]) / (2 * step_bohr);
        }
      } else {
        has_ir_intensities = false;
      }
    }
  } else {
    // Evaluate independent +/-step_bohr displaced force vectors in parallel,
    // then assemble the Hessian deterministically in canonical column order.
    std::vector<ForceDipole> displaced_results(total_displacements);
    std::atomic<std::size_t> completed{0};
    generativeqc::runtime::web_threads::run_parallel(
        nthreads, [&](unsigned tid, unsigned total_workers) {
          std::vector<double> displaced(xyz.begin(), xyz.end());
          for (std::size_t task = tid; task < total_displacements; task += total_workers) {
            const Index column = static_cast<Index>(task / 2);
            const double delta = (task % 2 == 0) ? step_bohr : -step_bohr;
            displaced[column] = xyz[column] + delta;
            auto result = eval_displacement(displaced);
            displaced[column] = xyz[column];
            if (result.forces.size() != size)
              throw std::runtime_error("Incomplete force vector for a displaced geometry.");
            displaced_results[task] = std::move(result);
            const auto done = completed.fetch_add(1, std::memory_order_relaxed) + 1;
            // Only tid == 0 touches Emscripten's main-worker JS progress hook.
            if (tid == 0U) progress(done);
          }
        });
    progress(total_displacements);
    for (Index column = 0; column < dimension; ++column) {
      const auto& plus = displaced_results[2 * column];
      const auto& minus = displaced_results[2 * column + 1];
      hessian.col(column) = (Eigen::Map<const VectorXd>(minus.forces.data(), dimension) -
                             Eigen::Map<const VectorXd>(plus.forces.data(), dimension)) /
                            (2 * step_bohr);
      if (plus.dipole_au && minus.dipole_au) {
        for (int axis = 0; axis < 3; ++axis) {
          dipole_grad(axis, column) =
              ((*plus.dipole_au)[axis] - (*minus.dipole_au)[axis]) / (2 * step_bohr);
        }
      } else {
        has_ir_intensities = false;
      }
    }
  }
  if (!hessian.allFinite()) throw std::runtime_error("Nonfinite finite-difference Hessian.");
  if (!dipole_grad.allFinite()) has_ir_intensities = false;
  const double asymmetry = (hessian - hessian.transpose()).cwiseAbs().maxCoeff();
  hessian = (0.5 * hessian + 0.5 * hessian.transpose()).eval();
  const VectorXd inverse_masses = root_mass.cwiseInverse();
  const auto inverse = inverse_masses.asDiagonal();
  const MatrixXd reduced = complement.transpose() * inverse * hessian * inverse * complement;
  const Eigen::SelfAdjointEigenSolver<MatrixXd> eigen(reduced);
  if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite())
    throw std::runtime_error("Vibrational eigensolver did not converge.");
  const MatrixXd modes = inverse * complement * eigen.eigenvectors();
  const double to_cm1 =
      std::sqrt(4.3597447222060e-18 / (1.66053906892e-27 * std::pow(5.29177210544e-11, 2))) /
      (2 * std::numbers::pi * 299792458.0 * 100);
  out << ",\"asymmetry\":";
  write_number(out, asymmetry);
  out << ",\"hasIrIntensities\":" << (has_ir_intensities ? "true" : "false") << ",\"modes\":[";
  for (Index mode = 0; mode < modes.cols(); ++mode) {
    const double eigenvalue = eigen.eigenvalues()[mode];
    const double frequency = std::copysign(std::sqrt(std::abs(eigenvalue)) * to_cm1, eigenvalue);
    frequencies.push_back(frequency);
    if (mode) out << ',';
    out << "{\"frequencyCm1\":";
    write_number(out, frequency);
    if (has_ir_intensities) {
      const Vector3d dmu_dq = dipole_grad * modes.col(mode);
      const double intensity = ir_intensity_km_mol_per_au2_amu * dmu_dq.squaredNorm();
      out << ",\"irIntensityKmMol\":";
      write_number(out, intensity);
    }
    out << ",\"displacements\":[";
    for (Index row = 0; row < dimension; ++row) {
      if (row) out << ',';
      write_number(out, modes(row, mode));
    }
    out << "]}";
  }
  out << "],\"thermo\":";
  if (stationary)
    write_thermo(out, frequencies, temperature, total_mass, principal_moments, rotation_count,
                 multiplicity);
  else
    out << "null";
  out << '}';
}

}  // namespace web_vibrations
