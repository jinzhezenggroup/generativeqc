#pragma once

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "d3_data.hpp"
#include "dft/dispersion/d3_parameters.hpp"
#include "generated_dispersion_scalar.hpp"

#if defined(__CUDACC__)
#define GENERATIVEQC_D3_HD __host__ __device__
#else
#define GENERATIVEQC_D3_HD
#endif

namespace generativeqc::dft::dispersion {

enum class D3Status : std::int32_t {
  success = 0,
  invalid_argument = 1,
  unsupported = 2,
  numerical_failure = 3,
};

struct D3Tables {
  const d3_data::ElementData* elements{};
  const d3_data::PairData* pairs{};
  const double* reference_cn{};
  const double* reference_c6{};
};

inline D3Tables d3_host_tables() {
  return {d3_data::kElements.data(), d3_data::kPairs.data(), d3_data::kReferenceCn.data(),
          d3_data::kReferenceC6.data()};
}

/** Check the allocation in bytes as well as the subsequent element offsets. */
GENERATIVEQC_D3_HD inline std::size_t d3_workspace_extent(std::size_t atoms,
                                                          std::size_t doubles_per_atom) {
  return doubles_per_atom &&
                 atoms <= static_cast<std::size_t>(-1) / sizeof(double) / doubles_per_atom
             ? doubles_per_atom * atoms
             : 0;
}

GENERATIVEQC_D3_HD inline std::size_t d3_workspace_elements(std::size_t atoms) {
  return d3_workspace_extent(atoms, 16);
}

namespace d3_detail {

GENERATIVEQC_D3_HD inline bool finite(double x) { return x == x && x <= DBL_MAX && x >= -DBL_MAX; }

GENERATIVEQC_D3_HD inline bool valid_parameters(const D3Parameters& p) {
  const bool cn = p.cn_cutoff == 0.0 || (finite(p.cn_cutoff) && p.cn_cutoff > 0.0);
  const bool pair = p.pair_cutoff == 0.0 || (finite(p.pair_cutoff) && p.pair_cutoff > 0.0);
  return finite(p.s6) && finite(p.s8) && finite(p.a1) && finite(p.a2) && finite(p.s9) &&
         finite(p.pair_switch_width) && p.s6 >= 0.0 && p.s8 >= 0.0 && p.a1 >= 0.0 && p.a2 >= 0.0 &&
         (p.a1 > 0.0 || p.a2 > 0.0) && p.s9 == 0.0 && cn && pair && p.pair_switch_width >= 0.0 &&
         (p.pair_switch_width == 0.0 ||
          (p.pair_cutoff > 0.0 && p.pair_switch_width < p.pair_cutoff));
}

GENERATIVEQC_D3_HD inline double logistic(double argument) {
  const double e = exp(-fabs(argument));
  return argument >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e);
}

GENERATIVEQC_D3_HD inline double smooth_cutoff(double r, double cutoff, double width, double& dr) {
  dr = 0.0;
  if (cutoff == 0.0 || width == 0.0 || r <= cutoff - width) return 1.0;
  if (r >= cutoff) return 0.0;
  double result[2];
  ::generativeqc::generated::dispersion::smooth_switch(r, cutoff, width, result);
  dr = result[1];
  return result[0];
}

GENERATIVEQC_D3_HD inline std::size_t pair_index(int z_first, int z_second) {
  const int lo = z_first < z_second ? z_first : z_second;
  const int hi = z_first < z_second ? z_second : z_first;
  return static_cast<std::size_t>(lo - 1 + hi * (hi - 1) / 2);
}

GENERATIVEQC_D3_HD inline double reference_c6(D3Tables tables, int zi, int zj, int ri, int rj) {
  const auto pair = tables.pairs[pair_index(zi, zj)];
  if (zi <= zj) {
    return tables.reference_c6[pair.c6_offset +
                               static_cast<std::size_t>(rj) * pair.first_reference_count + ri];
  }
  return tables.reference_c6[pair.c6_offset +
                             static_cast<std::size_t>(ri) * pair.first_reference_count + rj];
}

struct Coefficient {
  double c6{}, first_cn{}, second_cn{};
};

GENERATIVEQC_D3_HD inline bool prepare_atom_weights(std::size_t atom, const std::int32_t* z,
                                                    const double* cn, D3Tables tables,
                                                    double* weights, double* derivatives) {
  const auto element = tables.elements[z[atom] - 1];
  if (element.reference_count == 0 || element.reference_count > 7 || !finite(cn[atom]))
    return false;
  double norm = 0.0;
  double derivative_norm = 0.0;
  double maximum_cn = -DBL_MAX;
  for (int ref = 0; ref < 7; ++ref) {
    const std::size_t index = 7 * atom + ref;
    weights[index] = derivatives[index] = 0.0;
    if (ref >= element.reference_count) continue;
    const double ref_cn = tables.reference_cn[element.reference_offset + ref];
    maximum_cn = fmax(maximum_cn, ref_cn);
    double gaussian[2];
    ::generativeqc::generated::dispersion::gaussian(cn[atom], ref_cn, 4.0, gaussian);
    weights[index] = gaussian[0];
    derivatives[index] = gaussian[1];
    norm += gaussian[0];
    derivative_norm += gaussian[1];
  }
  for (int ref = 0; ref < element.reference_count; ++ref) {
    const std::size_t index = 7 * atom + ref;
    const double ref_cn = tables.reference_cn[element.reference_offset + ref];
    const double u = weights[index];
    double normalized[2];
    ::generativeqc::generated::dispersion::normalize(u, norm, derivatives[index], derivative_norm,
                                                     normalized);
    double weight = normalized[0];
    if (!finite(weight)) weight = ref_cn == maximum_cn ? 1.0 : 0.0;
    double derivative = normalized[1];
    if (!finite(derivative)) derivative = 0.0;
    weights[index] = weight;
    derivatives[index] = derivative;
  }
  return true;
}

GENERATIVEQC_D3_HD inline bool prepare_weights(std::size_t n, const std::int32_t* z,
                                               const double* cn, D3Tables tables, double* weights,
                                               double* derivatives) {
  for (std::size_t atom = 0; atom < n; ++atom) {
    if (!prepare_atom_weights(atom, z, cn, tables, weights, derivatives)) return false;
  }
  return true;
}

GENERATIVEQC_D3_HD inline Coefficient coefficient(std::size_t first, std::size_t second,
                                                  const std::int32_t* z, D3Tables tables,
                                                  const double* weights,
                                                  const double* derivatives) {
  const auto first_element = tables.elements[z[first] - 1];
  const auto second_element = tables.elements[z[second] - 1];
  Coefficient out{};
  for (int i = 0; i < first_element.reference_count; ++i) {
    for (int j = 0; j < second_element.reference_count; ++j) {
      const double ref = reference_c6(tables, z[first], z[second], i, j);
      const double wi = weights[7 * first + i], wj = weights[7 * second + j];
      out.c6 += wi * wj * ref;
      out.first_cn += derivatives[7 * first + i] * wj * ref;
      out.second_cn += wi * derivatives[7 * second + j] * ref;
    }
  }
  return out;
}

GENERATIVEQC_D3_HD inline void add_pair_gradient(std::size_t first, std::size_t second, double dx,
                                                 double dy, double dz, double scale,
                                                 double* gradient) {
  gradient[3 * first] += scale * dx;
  gradient[3 * first + 1] += scale * dy;
  gradient[3 * first + 2] += scale * dz;
  gradient[3 * second] -= scale * dx;
  gradient[3 * second + 1] -= scale * dy;
  gradient[3 * second + 2] -= scale * dz;
}

}  // namespace d3_detail

// Complete two-body D3(BJ) dE/dR including coordination-number response.
// Workspace is exactly 16*n doubles: weights[7n], dweight/dCN[7n], adjoints[n], CN[n].
GENERATIVEQC_D3_HD inline D3Status evaluate_d3_bj(std::size_t n, const std::int32_t* z,
                                                  const double* xyz, const D3Parameters& parameters,
                                                  D3Tables tables, double* workspace,
                                                  std::size_t workspace_elements, double* energy,
                                                  double* gradient) {
  using namespace d3_detail;
  const auto required = d3_workspace_elements(n);
  if (!z || !xyz || !workspace || !energy || !required || workspace_elements < required ||
      !valid_parameters(parameters))
    return D3Status::invalid_argument;
  if (!tables.elements || !tables.pairs || !tables.reference_cn || !tables.reference_c6)
    return D3Status::invalid_argument;

  for (std::size_t atom = 0; atom < n; ++atom) {
    if (z[atom] < 1 || z[atom] > 86) return D3Status::unsupported;
    for (int axis = 0; axis < 3; ++axis)
      if (!finite(xyz[3 * atom + axis])) return D3Status::invalid_argument;
  }

  double* weights = workspace;
  double* derivatives = weights + 7 * n;
  double* adjoints = derivatives + 7 * n;
  double* cn = adjoints + n;
  for (std::size_t atom = 0; atom < n; ++atom) cn[atom] = adjoints[atom] = 0.0;
  *energy = 0.0;
  if (gradient)
    for (std::size_t i = 0; i < 3 * n; ++i) gradient[i] = 0.0;

  for (std::size_t second = 1; second < n; ++second) {
    for (std::size_t first = 0; first < second; ++first) {
      const double dx = xyz[3 * first] - xyz[3 * second];
      const double dy = xyz[3 * first + 1] - xyz[3 * second + 1];
      const double dz = xyz[3 * first + 2] - xyz[3 * second + 2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (!finite(r2) || r2 < 1.0e-12) return D3Status::numerical_failure;
      if (parameters.cn_cutoff > 0.0 && r2 > parameters.cn_cutoff * parameters.cn_cutoff) continue;
      const double radius = tables.elements[z[first] - 1].covalent_radius +
                            tables.elements[z[second] - 1].covalent_radius;
      const double argument = 16.0 * (radius / sqrt(r2) - 1.0);
      const double value = logistic(argument);
      cn[first] += value;
      cn[second] += value;
    }
  }

  if (!prepare_weights(n, z, cn, tables, weights, derivatives)) return D3Status::numerical_failure;

  for (std::size_t second = 1; second < n; ++second) {
    for (std::size_t first = 0; first < second; ++first) {
      const double dx = xyz[3 * first] - xyz[3 * second];
      const double dy = xyz[3 * first + 1] - xyz[3 * second + 1];
      const double dz = xyz[3 * first + 2] - xyz[3 * second + 2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (parameters.pair_cutoff > 0.0 && r2 > parameters.pair_cutoff * parameters.pair_cutoff)
        continue;
      const double r = sqrt(r2);
      const auto c = coefficient(first, second, z, tables, weights, derivatives);
      if (!finite(c.c6) || !finite(c.first_cn) || !finite(c.second_cn))
        return D3Status::numerical_failure;
      const double rr =
          3.0 * tables.elements[z[first] - 1].r4r2 * tables.elements[z[second] - 1].r4r2;
      const double rd = parameters.a1 * sqrt(rr) + parameters.a2;
      if (!(rr > 0.0) || !(rd > 0.0) || !finite(rr) || !finite(rd))
        return D3Status::numerical_failure;
      double pair[2];
      ::generativeqc::generated::dispersion::bj_damping(r2, rr, rd, parameters.s6, parameters.s8,
                                                        pair);
      const double phi = pair[0];
      const double derivative_over_distance = pair[1];
      double cutoff_derivative = 0.0;
      const double cutoff =
          smooth_cutoff(r, parameters.pair_cutoff, parameters.pair_switch_width, cutoff_derivative);
      double damped[2];
      double projected[1];
      ::generativeqc::generated::dispersion::radial_scatter(r, cutoff_derivative, projected);
      ::generativeqc::generated::dispersion::product_response(phi, cutoff, derivative_over_distance,
                                                              projected[0], damped);
      const double damping = damped[0];
      const double pair_energy = -c.c6 * damping;
      if (!finite(pair_energy)) return D3Status::numerical_failure;
      *energy += pair_energy;
      adjoints[first] += -c.first_cn * damping;
      adjoints[second] += -c.second_cn * damping;
      if (gradient) {
        const double scale = -c.c6 * damped[1];
        add_pair_gradient(first, second, dx, dy, dz, scale, gradient);
      }
    }
  }

  if (gradient) {
    for (std::size_t second = 1; second < n; ++second) {
      for (std::size_t first = 0; first < second; ++first) {
        const double dx = xyz[3 * first] - xyz[3 * second];
        const double dy = xyz[3 * first + 1] - xyz[3 * second + 1];
        const double dz = xyz[3 * first + 2] - xyz[3 * second + 2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (parameters.cn_cutoff > 0.0 && r2 > parameters.cn_cutoff * parameters.cn_cutoff)
          continue;
        const double r = sqrt(r2);
        const double radius = tables.elements[z[first] - 1].covalent_radius +
                              tables.elements[z[second] - 1].covalent_radius;
        double coordination[2];
        ::generativeqc::generated::dispersion::d3_coordination(r, radius, coordination);
        const double scale = (adjoints[first] + adjoints[second]) * coordination[1];
        add_pair_gradient(first, second, dx, dy, dz, scale, gradient);
      }
    }
  }
  if (!finite(*energy)) return D3Status::numerical_failure;
  return D3Status::success;
}

}  // namespace generativeqc::dft::dispersion

#undef GENERATIVEQC_D3_HD
