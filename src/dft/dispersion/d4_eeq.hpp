#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "dft/dispersion/d4_reference.hpp"

#if defined(__CUDACC__)
#define GENERATIVEQC_D4_EEQ_HD __host__ __device__
#else
#define GENERATIVEQC_D4_EEQ_HD
#endif

namespace generativeqc::dft::dispersion {

enum class D4EEQProfile : int { standard = 1, r2scan3c = 2 };

struct D4EEQChargeElementData {
  double chi;
  double eta;
  double kcnchi;
  double radius;
};

struct EEQTables {
  const data::D4ElementData* elements;
  const D4EEQChargeElementData* charge_elements;
  std::size_t element_count;
};

// Host views are implemented in d4_table_data.cpp. Keeping the generated
// 700+ KiB EEQ/C6 arrays out of this CUDA-visible header prevents every D4
// device translation unit from reparsing immutable host setup data.
EEQTables eeq2019_host_tables();
D4Tables eeq_d4_host_tables(D4EEQProfile profile);

inline D4Parameters r2scan3c_d4_parameters() {
  const auto p = ::generativeqc::generated::method_parameters::r2scan3cD4();
  return {D4ReferenceModel::eeq, p.s6,          p.s8,         p.s9, p.a1, p.a2,
          p.cn_cutoff,           p.pair_cutoff, p.atm_cutoff, p.ga, p.gc};
}

inline constexpr double kEEQCutoff =
    ::generativeqc::generated::method_parameters::r2scan3cD4ChargeCnCutoff();
inline constexpr double kSqrtTwoOverPi = 0.7978845608028653558798921198687637;

GENERATIVEQC_D4_EEQ_HD inline std::size_t eeq2019_workspace_elements(int atoms) {
  if (atoms < 0 || atoms > kD4IndexableAtoms) return 0;
  const std::size_t n = static_cast<std::size_t>(atoms);
  const std::size_t m = n + 1;
  // Two CN vectors, a solution, pivots, the LU matrix and the response RHS columns.
  constexpr auto limit = static_cast<std::size_t>(-1) / sizeof(double);
  const auto vectors = 2 * n + 2 * m;
  const auto rows = m + 3 * n;
  return vectors <= limit && rows <= (limit - vectors) / m ? vectors + rows * m : 0;
}

namespace eeq_detail {

GENERATIVEQC_D4_EEQ_HD inline bool finite(double value) {
  return (value == value && value <= DBL_MAX && value >= -DBL_MAX);
}

template <class Pivot>
GENERATIVEQC_D4_EEQ_HD inline bool lu_factor(double* a, int n, Pivot* pivots) {
  for (int k = 0; k < n; ++k) {
    int pivot = k;
    double maximum = fabs(a[static_cast<std::size_t>(k) * n + k]);
    for (int i = k + 1; i < n; ++i) {
      const double value = fabs(a[static_cast<std::size_t>(i) * n + k]);
      if (value > maximum) {
        maximum = value;
        pivot = i;
      }
    }
    if (!(maximum > 1.0e-15) || !finite(maximum)) return false;
    pivots[k] = pivot;
    if (pivot != k)
      for (int j = 0; j < n; ++j) {
        const auto p = static_cast<std::size_t>(pivot) * n + j;
        const auto q = static_cast<std::size_t>(k) * n + j;
        const double tmp = a[p];
        a[p] = a[q];
        a[q] = tmp;
      }
    const double diagonal = a[static_cast<std::size_t>(k) * n + k];
    for (int i = k + 1; i < n; ++i) {
      auto ik = static_cast<std::size_t>(i) * n + k;
      a[ik] /= diagonal;
      const double factor = a[ik];
      for (int j = k + 1; j < n; ++j)
        a[static_cast<std::size_t>(i) * n + j] -= factor * a[static_cast<std::size_t>(k) * n + j];
    }
  }
  return true;
}

template <class Pivot>
GENERATIVEQC_D4_EEQ_HD inline bool lu_solve(const double* lu, int n, const Pivot* pivots,
                                            double* rhs) {
  for (int k = 0; k < n; ++k) {
    const auto pivot = static_cast<int>(pivots[k]);
    if (pivot != k) {
      const double tmp = rhs[k];
      rhs[k] = rhs[pivot];
      rhs[pivot] = tmp;
    }
  }
  for (int i = 1; i < n; ++i)
    for (int j = 0; j < i; ++j) rhs[i] -= lu[static_cast<std::size_t>(i) * n + j] * rhs[j];
  for (int i = n - 1; i >= 0; --i) {
    for (int j = i + 1; j < n; ++j) rhs[i] -= lu[static_cast<std::size_t>(i) * n + j] * rhs[j];
    const double diagonal = lu[static_cast<std::size_t>(i) * n + i];
    if (!(fabs(diagonal) > 1.0e-15) || !finite(diagonal)) return false;
    rhs[i] /= diagonal;
    if (!finite(rhs[i])) return false;
  }
  return true;
}

GENERATIVEQC_D4_EEQ_HD inline void eeq_cn_pair(const data::D4ElementData& a,
                                               const data::D4ElementData& b, double r,
                                               double& count, double& dcountdr) {
  double output[2];
  ::generativeqc::generated::dispersion::d4_coordination(r, a.covalent_radius + b.covalent_radius,
                                                         1.0, output);
  count = output[0];
  dcountdr = output[1];
}

}  // namespace eeq_detail

// Shared EEQ2019 stages. The serial host provider and the cooperative CUDA
// provider call these same functions, so every stored value is formed by the
// same expression in the same order; only independent LU rows and response
// columns may be distributed across threads.
namespace eeq_stage {

// Returns success with *complete=false when the evaluation must continue.
// Any other status, or *complete=true, is the provider's final status.
GENERATIVEQC_D4_EEQ_HD inline D4Status validate(int n, const std::int32_t* z, const double* xyz,
                                                double total_charge, EEQTables t,
                                                const double* workspace, std::size_t workspace_size,
                                                const double* charges, const double* dqdr,
                                                bool* complete) {
  *complete = true;
  const auto required = eeq2019_workspace_elements(n);
  if (!required) return D4Status::unsupported;
  if (!eeq_detail::finite(total_charge) || workspace_size < required)
    return D4Status::invalid_argument;
  if (n == 0) return total_charge == 0.0 ? D4Status::success : D4Status::invalid_argument;
  if (!z || !xyz || !workspace || !charges || !dqdr) return D4Status::invalid_argument;
  if (!t.elements || !t.charge_elements || t.element_count != kD4TableElementCount)
    return D4Status::unsupported;
  const std::size_t count = static_cast<std::size_t>(n);
  const std::size_t used_workspace = eeq2019_workspace_elements(n);
  const void* ptrs[] = {z, xyz, workspace, charges, dqdr, t.elements, t.charge_elements};
  const std::size_t bytes[] = {
      count * sizeof(*z),
      3 * count * sizeof(double),
      used_workspace * sizeof(double),
      count * sizeof(double),
      3 * count * count * sizeof(double),
      t.element_count * sizeof(data::D4ElementData),
      t.element_count * sizeof(D4EEQChargeElementData),
  };
  d4_detail::Range ranges[7];
  for (int a = 0; a < 7; ++a) {
    if (!d4_detail::range(ptrs[a], bytes[a], ranges[a]) ||
        (bytes[a] && reinterpret_cast<std::uintptr_t>(ptrs[a]) %
                         (a == 0 ? alignof(std::int32_t) : alignof(double))))
      return D4Status::invalid_argument;
    for (int b = 0; b < a; ++b)
      if (d4_detail::overlaps(ranges[a], ranges[b])) return D4Status::invalid_argument;
  }
  for (int i = 0; i < n; ++i) {
    if (z[i] < 1 || z[i] > static_cast<int>(t.element_count)) return D4Status::unsupported;
    for (int a = 0; a < 3; ++a)
      if (!eeq_detail::finite(xyz[3 * i + a])) return D4Status::invalid_argument;
  }
  *complete = false;
  return D4Status::success;
}

struct Layout {
  int m;
  double* raw_cn;
  double* rhs_cn_response;
  double* lu;
  double* solution;
  double* pivots;     // Signed int pivot indices are exact in the double workspace.
  double* responses;  // 3*n columns, each length m.
};

GENERATIVEQC_D4_EEQ_HD inline Layout layout(int n, double* workspace) {
  const int m = n + 1;
  double* raw_cn = workspace;
  double* rhs_cn_response = raw_cn + n;
  double* lu = rhs_cn_response + n;
  double* solution = lu + static_cast<std::size_t>(m) * m;
  return {m, raw_cn, rhs_cn_response, lu, solution, solution + m, solution + 2 * m};
}

// Expects a zeroed workspace. Builds raw CN, the bordered EEQ matrix and RHS.
GENERATIVEQC_D4_EEQ_HD inline D4Status assemble(int n, const std::int32_t* z, const double* xyz,
                                                double total_charge, EEQTables t, Layout w) {
  using namespace eeq_detail;
  const int m = w.m;
  // First pass: raw EEQ coordination numbers.
  for (int i = 1; i < n; ++i)
    for (int j = 0; j < i; ++j) {
      double v[3];
      const double r2 = d4_detail::distance2(xyz, i, j, v);
      if (!finite(r2) || r2 < 1.0e-12) return D4Status::invalid_argument;
      const double r = sqrt(r2);
      if (r > kEEQCutoff) continue;
      double count, dcountdr;
      eeq_cn_pair(t.elements[z[i] - 1], t.elements[z[j] - 1], r, count, dcountdr);
      w.raw_cn[i] += count;
      w.raw_cn[j] += count;
    }

  // Build A and x after the same CN saturation used by multicharge.
  for (int i = 0; i < n; ++i) {
    const auto qpar = t.charge_elements[z[i] - 1];
    double rhs[2];
    ::generativeqc::generated::dispersion::eeq_rhs(w.raw_cn[i], qpar.chi, qpar.kcnchi, rhs);
    w.solution[i] = rhs[0];
    w.rhs_cn_response[i] = rhs[1];
    w.lu[static_cast<std::size_t>(i) * m + i] = qpar.eta + kSqrtTwoOverPi / qpar.radius;
    w.lu[static_cast<std::size_t>(i) * m + n] = 1.0;
    w.lu[static_cast<std::size_t>(n) * m + i] = 1.0;
  }
  w.solution[n] = total_charge;

  for (int i = 1; i < n; ++i)
    for (int j = 0; j < i; ++j) {
      double v[3];
      const double r2 = d4_detail::distance2(xyz, i, j, v);
      const double r = sqrt(r2);
      const auto qi = t.charge_elements[z[i] - 1];
      const auto qj = t.charge_elements[z[j] - 1];
      const double gamma = 1.0 / sqrt(qi.radius * qi.radius + qj.radius * qj.radius);
      double coulomb[1];
      ::generativeqc::generated::dispersion::eeq_coulomb<false>(r, gamma, coulomb);
      w.lu[static_cast<std::size_t>(i) * m + j] = coulomb[0];
      w.lu[static_cast<std::size_t>(j) * m + i] = coulomb[0];
    }
  return D4Status::success;
}

// Build all right-hand sides dx/dR - (dA/dR)y before solving them.
GENERATIVEQC_D4_EEQ_HD inline void response_rhs(int n, const std::int32_t* z, const double* xyz,
                                                EEQTables t, Layout w) {
  using namespace eeq_detail;
  const int m = w.m;
  for (int i = 1; i < n; ++i)
    for (int j = 0; j < i; ++j) {
      double v[3];
      const double r2 = d4_detail::distance2(xyz, i, j, v);
      const double r = sqrt(r2);
      const auto ei = t.elements[z[i] - 1];
      const auto ej = t.elements[z[j] - 1];
      const auto qi = t.charge_elements[z[i] - 1];
      const auto qj = t.charge_elements[z[j] - 1];

      // CN contribution to dx/dR.
      if (r <= kEEQCutoff) {
        double count, dcountdr;
        eeq_cn_pair(ei, ej, r, count, dcountdr);
        for (int axis = 0; axis < 3; ++axis) {
          double projected[1];
          ::generativeqc::generated::dispersion::radial_projection(r, dcountdr, v[axis], projected);
          const double g = projected[0];
          const int ci = 3 * i + axis, cj = 3 * j + axis;
          w.responses[static_cast<std::size_t>(ci) * m + i] += w.rhs_cn_response[i] * g;
          w.responses[static_cast<std::size_t>(ci) * m + j] += w.rhs_cn_response[j] * g;
          w.responses[static_cast<std::size_t>(cj) * m + i] -= w.rhs_cn_response[i] * g;
          w.responses[static_cast<std::size_t>(cj) * m + j] -= w.rhs_cn_response[j] * g;
        }
      }

      // Coulomb-matrix contribution -(dA/dR)y.
      const double gamma = 1.0 / sqrt(qi.radius * qi.radius + qj.radius * qj.radius);
      double coulomb[2];
      ::generativeqc::generated::dispersion::eeq_coulomb(r, gamma, coulomb);
      for (int axis = 0; axis < 3; ++axis) {
        const double g = coulomb[1] * v[axis];
        const int ci = 3 * i + axis, cj = 3 * j + axis;
        w.responses[static_cast<std::size_t>(ci) * m + i] -= g * w.solution[j];
        w.responses[static_cast<std::size_t>(ci) * m + j] -= g * w.solution[i];
        w.responses[static_cast<std::size_t>(cj) * m + i] += g * w.solution[j];
        w.responses[static_cast<std::size_t>(cj) * m + j] += g * w.solution[i];
      }
    }
}

// Solve one response column in place; false is a numerical failure.
GENERATIVEQC_D4_EEQ_HD inline bool solve_response(int n, Layout w, int coordinate) {
  double* rhs = w.responses + static_cast<std::size_t>(coordinate) * w.m;
  if (!eeq_detail::lu_solve(w.lu, w.m, w.pivots, rhs)) return false;
  for (int i = 0; i < n; ++i)
    if (!eeq_detail::finite(rhs[i])) return false;
  return true;
}

}  // namespace eeq_stage

namespace eeq_detail {
/** Factor the same augmented EEQ system used by the cooperative force provider.
 * Inputs have already passed shape, table and coordinate validation. */
template <class Pivot>
GENERATIVEQC_D4_EEQ_HD inline D4Status factor_charge_system(int atoms, const std::int32_t* numbers,
                                                            const double* xyz, double total_charge,
                                                            EEQTables tables, double* raw_cn,
                                                            double* rhs_slope, double* lu,
                                                            double* charges, Pivot* pivots) {
  const int extent = atoms + 1;
  for (int atom = 0; atom < atoms; ++atom) raw_cn[atom] = 0;
  for (std::size_t index = 0; index < static_cast<std::size_t>(extent) * extent; ++index)
    lu[index] = 0;
  const auto status = eeq_stage::assemble(atoms, numbers, xyz, total_charge, tables,
                                          {extent, raw_cn, rhs_slope, lu, charges, nullptr});
  if (status != D4Status::success) return status;
  return lu_factor(lu, extent, pivots) && lu_solve(lu, extent, pivots, charges)
             ? D4Status::success
             : D4Status::numerical_failure;
}
}  // namespace eeq_detail

// Molecular, nonperiodic EEQ2019 charge provider from pinned multicharge.
// dqdr layout is [coordinate=(3*atom+axis)][charge_atom], i.e.
// dqdr[(3*k+axis)*n+i] = dq_i / dR_{k,axis}.
GENERATIVEQC_D4_EEQ_HD inline D4Status evaluate_eeq2019_with_tables(
    int n, const std::int32_t* z, const double* xyz, double total_charge, EEQTables t,
    double* workspace, std::size_t workspace_size, double* charges, double* dqdr) {
  using namespace eeq_detail;
  bool complete = false;
  auto status = eeq_stage::validate(n, z, xyz, total_charge, t, workspace, workspace_size, charges,
                                    dqdr, &complete);
  if (complete) return status;
  const auto w = eeq_stage::layout(n, workspace);
  const int m = w.m;
  for (std::size_t i = 0; i < eeq2019_workspace_elements(n); ++i) workspace[i] = 0.0;
  status = eeq_stage::assemble(n, z, xyz, total_charge, t, w);
  if (status != D4Status::success) return status;

  if (!lu_factor(w.lu, m, w.pivots) || !lu_solve(w.lu, m, w.pivots, w.solution))
    return D4Status::numerical_failure;

  eeq_stage::response_rhs(n, z, xyz, t, w);
  for (int coordinate = 0; coordinate < 3 * n; ++coordinate)
    if (!eeq_stage::solve_response(n, w, coordinate)) return D4Status::numerical_failure;
  // Transactional publication: outputs are untouched until every response solve succeeds.
  for (int i = 0; i < n; ++i) charges[i] = w.solution[i];
  for (int coordinate = 0; coordinate < 3 * n; ++coordinate)
    for (int i = 0; i < n; ++i)
      dqdr[static_cast<std::size_t>(coordinate) * n + i] =
          w.responses[static_cast<std::size_t>(coordinate) * m + i];
  return D4Status::success;
}

inline D4Status evaluate_eeq2019(int n, const std::int32_t* z, const double* xyz,
                                 double total_charge, double* workspace, std::size_t workspace_size,
                                 double* charges, double* dqdr) {
  return evaluate_eeq2019_with_tables(n, z, xyz, total_charge, eeq2019_host_tables(), workspace,
                                      workspace_size, charges, dqdr);
}

GENERATIVEQC_D4_EEQ_HD inline std::size_t complete_d4_eeq_workspace_elements(int atoms) {
  constexpr auto limit = static_cast<std::size_t>(-1) / sizeof(double);
  const auto eeq = eeq2019_workspace_elements(atoms);
  const auto fixed = d4_unbounded_workspace_elements(atoms);
  if (!eeq || (atoms && !fixed) || fixed > limit - eeq) return 0;
  const std::size_t n = static_cast<std::size_t>(atoms);
  // The remaining arrays are charges, Cartesian charge Jacobian, dE/dq and dE/dR.
  const auto width = 3 * n + 5;
  return n <= (limit - eeq - fixed) / width ? eeq + fixed + width * n : 0;
}

inline bool d4_eeq_count_indexable(std::uint64_t atoms) {
  return atoms <= kD4IndexableAtoms && complete_d4_eeq_workspace_elements(static_cast<int>(atoms));
}

// Qualification/oracle-only complete molecular D4 EEQ composition retained from
// #551. Production must use generated_d4_derivative.hpp so this duplicate
// handwritten chain rule cannot silently regain runtime ownership. The primitive
// EEQ response and fixed-charge D4 evaluators above remain the independently
// qualified custom scientific providers.
// The caller selects a table profile matching p.ga/p.gc; profile mismatches are
// rejected rather than silently mixed.
GENERATIVEQC_D4_EEQ_HD inline D4Status evaluate_complete_d4_eeq_with_tables(
    int n, const std::int32_t* z, const double* xyz, double total_charge, const D4Parameters& p,
    D4EEQProfile profile, D4Tables d4_tables, EEQTables eeq_tables, double* workspace,
    std::size_t workspace_size, double* energy, double* gradient, double* charges) {
  if (n < 0 || n > kD4MaximumAtoms) return D4Status::unsupported;
  if (workspace_size < complete_d4_eeq_workspace_elements(n) || !workspace || !energy ||
      !gradient || (n && (!charges || !z || !xyz)))
    return D4Status::invalid_argument;
  if (profile != D4EEQProfile::standard && profile != D4EEQProfile::r2scan3c)
    return D4Status::unsupported;
  const bool r2scan = profile == D4EEQProfile::r2scan3c;
  if (p.reference_model != D4ReferenceModel::eeq || fabs(p.ga - (r2scan ? 2.0 : 3.0)) > 1.0e-15 ||
      fabs(p.gc - (r2scan ? 1.0 : 2.0)) > 1.0e-15)
    return D4Status::unsupported;

  const std::size_t count = static_cast<std::size_t>(n);
  const std::size_t used_workspace = complete_d4_eeq_workspace_elements(n);
  const void* mutable_ptrs[] = {z, xyz, workspace, energy, gradient, charges};
  const std::size_t mutable_bytes[] = {
      count * sizeof(*z), 3 * count * sizeof(double), used_workspace * sizeof(double),
      2 * sizeof(double), 3 * count * sizeof(double), count * sizeof(double)};
  d4_detail::Range mutable_ranges[6];
  for (int a = 0; a < 6; ++a) {
    if (!d4_detail::range(mutable_ptrs[a], mutable_bytes[a], mutable_ranges[a]) ||
        (mutable_bytes[a] && reinterpret_cast<std::uintptr_t>(mutable_ptrs[a]) %
                                 (a == 0 ? alignof(std::int32_t) : alignof(double))))
      return D4Status::invalid_argument;
    for (int b = 0; b < a; ++b)
      if (d4_detail::overlaps(mutable_ranges[a], mutable_ranges[b]))
        return D4Status::invalid_argument;
  }
  const void* table_ptrs[] = {d4_tables.elements, d4_tables.references, d4_tables.reference_c6,
                              eeq_tables.elements, eeq_tables.charge_elements};
  const std::size_t table_bytes[] = {d4_tables.element_count * sizeof(data::D4ElementData),
                                     d4_tables.reference_count * sizeof(data::D4ReferenceData),
                                     d4_tables.reference_c6_count * sizeof(double),
                                     eeq_tables.element_count * sizeof(data::D4ElementData),
                                     eeq_tables.element_count * sizeof(D4EEQChargeElementData)};
  for (int a = 0; a < 5; ++a) {
    d4_detail::Range table_range{};
    if (!d4_detail::range(table_ptrs[a], table_bytes[a], table_range) ||
        (table_bytes[a] && reinterpret_cast<std::uintptr_t>(table_ptrs[a]) % alignof(double)))
      return D4Status::invalid_argument;
    for (const auto& mutable_range : mutable_ranges)
      if (d4_detail::overlaps(table_range, mutable_range)) return D4Status::invalid_argument;
  }
  d4_detail::Range parameter_range{};
  if (!d4_detail::range(&p, sizeof(p), parameter_range)) return D4Status::invalid_argument;
  for (const auto& mutable_range : mutable_ranges)
    if (d4_detail::overlaps(parameter_range, mutable_range)) return D4Status::invalid_argument;

  double* eeq_workspace = workspace;
  double* d4_workspace = eeq_workspace + eeq2019_workspace_elements(n);
  double* q = d4_workspace + d4_workspace_elements(n);
  double* dqdr = q + n;
  double* dedq = dqdr + static_cast<std::size_t>(3) * n * n;
  double* g = dedq + n;

  auto status = evaluate_eeq2019_with_tables(n, z, xyz, total_charge, eeq_tables, eeq_workspace,
                                             eeq2019_workspace_elements(n), q, dqdr);
  if (status != D4Status::success) return status;
  double e[2] = {0.0, 0.0};
  status = evaluate_d4_fixed_charge(n, z, xyz, q, p, d4_tables, d4_workspace,
                                    d4_workspace_elements(n), e, g, dedq);
  if (status != D4Status::success) return status;
  for (int coordinate = 0; coordinate < 3 * n; ++coordinate)
    for (int i = 0; i < n; ++i)
      g[coordinate] += dqdr[static_cast<std::size_t>(coordinate) * n + i] * dedq[i];
  for (int coordinate = 0; coordinate < 3 * n; ++coordinate)
    if (!eeq_detail::finite(g[coordinate])) return D4Status::numerical_failure;
  energy[0] = e[0];
  energy[1] = e[1];
  for (int coordinate = 0; coordinate < 3 * n; ++coordinate) gradient[coordinate] = g[coordinate];
  for (int i = 0; i < n; ++i) charges[i] = q[i];
  return D4Status::success;
}

inline D4Status evaluate_complete_d4_eeq(int n, const std::int32_t* z, const double* xyz,
                                         double total_charge, const D4Parameters& p,
                                         D4EEQProfile profile, double* workspace,
                                         std::size_t workspace_size, double* energy,
                                         double* gradient, double* charges) {
  return evaluate_complete_d4_eeq_with_tables(n, z, xyz, total_charge, p, profile,
                                              eeq_d4_host_tables(profile), eeq2019_host_tables(),
                                              workspace, workspace_size, energy, gradient, charges);
}

}  // namespace generativeqc::dft::dispersion
#undef GENERATIVEQC_D4_EEQ_HD
