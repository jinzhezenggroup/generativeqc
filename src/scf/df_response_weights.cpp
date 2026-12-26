#include "scf/df_response_weights.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "scf/density_fitting.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::scf {
DensityFittingResponseWeightResources contract_density_fitting_response_weights(
    std::size_t n, std::size_t a, const std::vector<double>& metric,
    const std::vector<double>& inverse, std::span<const DensityFittingDensityResponse> terms,
    double relative_threshold, std::size_t maximum_bytes, std::size_t maximum_auxiliary_tile,
    const std::function<void(std::size_t, std::span<double>)>& read_values,
    const std::function<void(unsigned, runtime::StridedRange, std::span<const double>)>& consume) {
  const auto maximum = std::numeric_limits<std::size_t>::max() / sizeof(double);
  if (!std::isfinite(relative_threshold) || relative_threshold <= 0 || relative_threshold >= 1 ||
      !n || !a || !maximum_bytes || terms.empty() || n > maximum / n || a > maximum / a ||
      n * n > maximum / a || terms.size() > maximum / a || metric.size() != a * a ||
      inverse.size() != a * a || !read_values || !consume)
    throw std::invalid_argument("invalid DF response weight dimensions or budget");
  const auto matrix = n * n, metric_elements = a * a;
  for (const auto& term : terms) {
    if (term.density.size() != matrix || !std::isfinite(term.coulomb_coefficient) ||
        !std::isfinite(term.exchange_coefficient))
      throw std::invalid_argument("invalid HF density response term");
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j)
        if (!std::isfinite(term.density[i * n + j]) ||
            std::abs(term.density[i * n + j] - term.density[j * n + i]) > 1e-10)
          throw std::invalid_argument("HF response requires finite symmetric densities");
  }
  // The spectral map owns several dense metric matrices. Reserve a conservative
  // bound for its eigensolver, temporaries, result and retained-subspace mask.
  // Auxiliary weight blocks are released before that distinct peak occurs.
  const long double spectral_bytes = sizeof(double) * (10.0L * metric_elements + 4.0L * a);
  const long double fixed_bytes = sizeof(double) * (static_cast<long double>(metric_elements) +
                                                    3.0L * matrix + 2.0L * terms.size() * a);
  if (spectral_bytes > maximum_bytes ||
      fixed_bytes + 2.0L * matrix * sizeof(double) > maximum_bytes)
    throw std::bad_alloc();
  const auto available =
      static_cast<std::size_t>((maximum_bytes - fixed_bytes) / (2.0L * matrix * sizeof(double)));
  const auto tile = std::min({a, available, maximum_auxiliary_tile ? maximum_auxiliary_tile : a});
  DensityFittingResponseWeightResources resources;
  resources.auxiliary_tile = tile;
  resources.host_peak_bytes = static_cast<std::size_t>(
      std::max(spectral_bytes, fixed_bytes + 2.0L * tile * matrix * sizeof(double)));
  std::vector<double> bar_inverse(metric_elements, 0.0);
  {
    std::vector<double> values(matrix), temporary(matrix), response(matrix);
    std::vector<double> raw_block(tile * matrix), weight_block(tile * matrix);
    std::vector<double> charges(terms.size() * a, 0.0), potentials(terms.size() * a, 0.0);
    const auto read = [&](std::size_t auxiliary, std::span<double> output) {
      read_values(auxiliary, output);
      ++resources.value_slices;
      if (!std::all_of(output.begin(), output.end(), [](double x) { return std::isfinite(x); }))
        throw std::runtime_error("nonfinite DF values in HF response");
    };
    const bool has_coulomb = std::any_of(
        terms.begin(), terms.end(), [](const auto& t) { return t.coulomb_coefficient != 0.0; });
    const bool has_exchange = std::any_of(
        terms.begin(), terms.end(), [](const auto& t) { return t.exchange_coefficient != 0.0; });
    if (has_coulomb) {
      for (std::size_t q = 0; q < a; ++q) {
        read(q, values);
        for (std::size_t t = 0; t < terms.size(); ++t)
          if (terms[t].coulomb_coefficient != 0)
            for (std::size_t ij = 0; ij < matrix; ++ij)
              charges[t * a + q] += terms[t].density[ij] * values[ij];
      }
      for (std::size_t t = 0; t < terms.size(); ++t)
        if (terms[t].coulomb_coefficient != 0)
          tensor::cpu_gemv('N', a, a, inverse.data(), charges.data() + t * a,
                           potentials.data() + t * a);
    }

    for (std::size_t begin = 0; begin < a; begin += tile) {
      const auto count = std::min(tile, a - begin);
      std::fill(weight_block.begin(), weight_block.end(), 0.0);
      for (std::size_t p = 0; p < count; ++p) {
        if (has_exchange) read(begin + p, std::span<double>(raw_block).subspan(p * matrix, matrix));
        for (std::size_t t = 0; t < terms.size(); ++t) {
          const double coefficient = terms[t].coulomb_coefficient;
          if (coefficient == 0) continue;
          const double scale = coefficient * potentials[t * a + begin + p];
          for (std::size_t ij = 0; ij < matrix; ++ij)
            weight_block[p * matrix + ij] += scale * terms[t].density[ij];
          for (std::size_t q = 0; q < a; ++q)
            bar_inverse[(begin + p) * a + q] +=
                0.5 * coefficient * charges[t * a + begin + p] * charges[t * a + q];
        }
      }
      if (has_exchange) {
        for (std::size_t q = 0; q < a; ++q) {
          // Reuse the already-resident slice when q falls inside [begin, begin + count).
          const double* q_slice = nullptr;
          if (q >= begin && q < begin + count) {
            q_slice = raw_block.data() + (q - begin) * matrix;
          } else {
            read(q, values);
            q_slice = values.data();
          }
          for (const auto& term : terms) {
            if (term.exchange_coefficient == 0) continue;
            // R_Q = D^T A_Q D via BLAS GEMM instead of nested scalar O(N^3) loops.
            tensor::cpu_gemm('N', 'N', n, n, n, q_slice, term.density.data(), temporary.data());
            tensor::cpu_gemm('T', 'N', n, n, n, term.density.data(), temporary.data(),
                             response.data());
            // Accumulate quadratic = raw_block * response and weight_block += scale * response
            // in fixed stack chunks so host_peak_bytes stays strictly within budget.
            for (std::size_t p0 = 0; p0 < count; p0 += 64) {
              const std::size_t np = std::min<std::size_t>(64, count - p0);
              double quad[64];
              double scales[64];
              tensor::cpu_gemv('N', np, matrix, raw_block.data() + p0 * matrix, response.data(),
                               quad);
              for (std::size_t k = 0; k < np; ++k) {
                bar_inverse[(begin + p0 + k) * a + q] -= term.exchange_coefficient * quad[k];
                scales[k] = -2.0 * term.exchange_coefficient * inverse[(begin + p0 + k) * a + q];
              }
              tensor::cpu_gemm('N', 'N', np, matrix, 1, scales, response.data(),
                               weight_block.data() + p0 * matrix, 1.0, 1.0);
            }
          }
        }
      }
      consume(0, {begin, matrix, 1, a},
              std::span<const double>(weight_block).first(count * matrix));
      ++resources.weight_tiles;
    }
  }
  const auto bar_metric =
      density_fitting_metric_inverse_response(metric, inverse, bar_inverse, a, relative_threshold);
  consume(1, {}, bar_metric);
  ++resources.weight_tiles;
  return resources;
}
}  // namespace generativeqc::scf
