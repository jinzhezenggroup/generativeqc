#include "posthf/ump2_force.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>

#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "molecule/nuclear_gradient.hpp"
#include "posthf/capacity.hpp"
#include "posthf/cuda_derivative.hpp"
#include "posthf/df_interaction_source.hpp"
#include "posthf/native_provider.hpp"
#include "posthf/ump2_cpu_generated.hpp"
#include "posthf/ump2_energy.hpp"
#include "response/solve.hpp"
#include "runtime/df_progress_trace.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::mp2 {
namespace {
using Matrix = std::vector<double>;
using SpinMatrices = std::array<Matrix, 2>;
constexpr std::array<std::array<unsigned, 2>, 3> channels{{{0, 0}, {1, 1}, {0, 1}}};
std::size_t mul(std::size_t a, std::size_t b) { return posthf::checked_mul(a, b); }
std::size_t add(std::size_t a, std::size_t b) { return posthf::checked_add(a, b); }
bool finite(std::span<const double> x) {
  return std::all_of(x.begin(), x.end(), [](double v) { return std::isfinite(v); });
}
struct Weights {
  SpinMatrices one, fock, h;
  std::array<Matrix, 3> correlation;
};

struct FactorResponse {
  SpinMatrices coefficients;
  Matrix raw, root;
};

/** Reverse only the structural MO support, never an AO rank-four adjoint. */
FactorResponse factor_response(const hf::UnrestrictedPhysicalReference& ref,
                               const posthf::DensityFittedInteractionSource& fitted,
                               const Weights& weights, bool include_fock);
std::size_t ci(std::size_t i, std::size_t j, std::size_t a, std::size_t b, std::size_t no_right,
               std::size_t nv_left, std::size_t nv_right) {
  return ((i * no_right + j) * nv_left + a) * nv_right + b;
}

// Enumerate structural support only. Opposite-spin pair reversal is mapped
// into the one alpha-alpha|beta-beta frame before any orbital/AO pullback.
template <class Consume>
void terms(const hf::UnrestrictedPhysicalReference& ref, const Weights& w, unsigned channel,
           Consume consume, bool include_fock = true, bool include_correlation = true) {
  const auto n = ref.nbf;
  const auto [left, right] = channels[channel];
  if (include_fock)
    for (unsigned spin = 0; spin < 2; ++spin)
      for (std::size_t p = 0; p < n; ++p)
        for (std::size_t q = 0; q < n; ++q) {
          const auto weight = w.fock[spin][p * n + q];
          if (weight == 0) continue;
          for (unsigned other = 0; other < 2; ++other)
            for (std::size_t i = 0; i < ref.nocc[other]; ++i) {
              if (spin == left && other == right)
                consume(p, q, i, i, weight);
              else if (left != right && spin == right && other == left)
                consume(i, i, p, q, weight);
            }
          if (left == right && spin == left)
            for (std::size_t i = 0; i < ref.nocc[spin]; ++i) consume(p, i, i, q, -weight);
        }
  const auto nl = ref.nocc[left], nr = ref.nocc[right], vl = n - nl, vr = n - nr;
  if (!include_correlation) return;
  for (std::size_t i = 0; i < nl; ++i)
    for (std::size_t j = 0; j < nr; ++j)
      for (std::size_t a = 0; a < vl; ++a)
        for (std::size_t b = 0; b < vr; ++b) {
          const auto weight = w.correlation[channel][ci(i, j, a, b, nr, vl, vr)];
          if (weight != 0) consume(i, nl + a, j, nr + b, weight);
        }
}
FactorResponse factor_response(const hf::UnrestrictedPhysicalReference& ref,
                               const posthf::DensityFittedInteractionSource& fitted,
                               const Weights& weights, bool include_fock) {
  fitted.validate_frame(ref.electronic_reference());
  const auto n = ref.nbf, n2 = mul(n, n), na = fitted.naux();
  if (include_fock && (!finite(weights.fock[0]) || !finite(weights.fock[1])))
    throw std::invalid_argument("invalid DF Gram pair cotangent");
  for (unsigned channel = 0; channel < channels.size(); ++channel)
    if (!finite(weights.correlation[channel]))
      throw std::invalid_argument("invalid DF Gram pair cotangent");

  const auto count = fitted.spin_factors(0).size();
  SpinMatrices seeds{Matrix(count), Matrix(count)};
  if (n > 0 && na > 0) {
    if (include_fock) {
      // Coulomb sector across channels (0,0), (1,1), (0,1) covers every
      // (spin, other) pair once:
      //   seeds[spin][p, q, :] += fock[spin][p, q] * sum_{other,i} B[other][i, i, :]
      //   seeds[other][i, i, :] += sum_{spin,p,q} fock[spin][p, q] * B[spin][p, q, :].
      Matrix v_occ_total(na, 0.0);
      Matrix fock_dot_b_total(na, 0.0);
      for (unsigned spin = 0; spin < 2; ++spin) {
        const double* b_spin = fitted.spin_factors(spin).data();
        for (std::size_t i = 0; i < ref.nocc[spin]; ++i) {
          const double* bii = b_spin + (i * n + i) * na;
          for (std::size_t aux = 0; aux < na; ++aux) v_occ_total[aux] += bii[aux];
        }
        tensor::cpu_gemv('T', n2, na, b_spin, weights.fock[spin].data(), fock_dot_b_total.data(),
                         1.0, 1.0);
      }
      for (unsigned spin = 0; spin < 2; ++spin) {
        double* seed_spin = seeds[spin].data();
        const double* fock_spin = weights.fock[spin].data();
        for (std::size_t pq = 0; pq < n2; ++pq) {
          const double w_pq = fock_spin[pq];
          if (w_pq == 0.0) continue;
          double* dst = seed_spin + pq * na;
          for (std::size_t aux = 0; aux < na; ++aux) dst[aux] += w_pq * v_occ_total[aux];
        }
        for (std::size_t i = 0; i < ref.nocc[spin]; ++i) {
          double* dst = seed_spin + (i * n + i) * na;
          for (std::size_t aux = 0; aux < na; ++aux) dst[aux] += fock_dot_b_total[aux];
        }
      }

      // Same-spin exchange sector: add_pair_cotangent(p, i, i, q, -fock[spin][p, q]).
      Matrix tmp(mul(n, na));
      for (unsigned spin = 0; spin < 2; ++spin) {
        const double* b_spin = fitted.spin_factors(spin).data();
        double* seed_spin = seeds[spin].data();
        const double* fock_spin = weights.fock[spin].data();
        for (std::size_t i = 0; i < ref.nocc[spin]; ++i) {
          const double* b_row = b_spin + i * n * na;
          tensor::cpu_gemm('N', 'N', n, na, n, fock_spin, b_row, tmp.data(), -1.0, 0.0);
          for (std::size_t p = 0; p < n; ++p) {
            double* dst = seed_spin + (p * n + i) * na;
            const double* src = tmp.data() + p * na;
            for (std::size_t aux = 0; aux < na; ++aux) dst[aux] += src[aux];
          }
          for (std::size_t p = 0; p < n; ++p) {
            const double* src = b_spin + (p * n + i) * na;
            std::copy(src, src + na, tmp.data() + p * na);
          }
          tensor::cpu_gemm('T', 'N', n, na, n, fock_spin, tmp.data(), seed_spin + i * n * na, -1.0,
                           1.0);
        }
      }
    }

    // Correlation sector: contract contiguous G_ij[vl x vr] blocks against
    // contiguous B_ov slices [vr x na] and [vl x na] via BLAS3 cpu_gemm.
    for (unsigned channel = 0; channel < channels.size(); ++channel) {
      const auto [left, right] = channels[channel];
      const auto nl = ref.nocc[left], nr = ref.nocc[right], vl = n - nl, vr = n - nr;
      if (!nl || !nr || !vl || !vr) continue;
      const auto vlr = mul(vl, vr);
      const double* b_left = fitted.spin_factors(left).data();
      const double* b_right = fitted.spin_factors(right).data();
      double* seed_left = seeds[left].data();
      double* seed_right = seeds[right].data();
      const double* corr = weights.correlation[channel].data();
      for (std::size_t i = 0; i < nl; ++i) {
        const double* b_l_i = b_left + (i * n + nl) * na;
        double* s_l_i = seed_left + (i * n + nl) * na;
        for (std::size_t j = 0; j < nr; ++j) {
          const double* g_ij = corr + (i * nr + j) * vlr;
          const double* b_r_j = b_right + (j * n + nr) * na;
          double* s_r_j = seed_right + (j * n + nr) * na;
          tensor::cpu_gemm('N', 'N', vl, na, vr, g_ij, b_r_j, s_l_i, 1.0, 1.0);
          tensor::cpu_gemm('T', 'N', vr, na, vl, g_ij, b_l_i, s_r_j, 1.0, 1.0);
        }
      }
    }
  }
  FactorResponse result;
  result.raw.resize(count);
  result.root.resize(mul(na, na));
  for (unsigned spin = 0; spin < 2; ++spin) {
    auto bars = fitted.pullback_factors(spin, seeds[spin]);
    result.coefficients[spin] = std::move(bars.coefficients);
    for (std::size_t index = 0; index < count; ++index)
      result.raw[index] += bars.three_center[index];
    for (std::size_t index = 0; index < result.root.size(); ++index)
      result.root[index] += bars.inverse_root[index];
  }
  return result;
}

SpinMatrices rotation_gradient(const hf::UnrestrictedPhysicalReference& ref,
                               const posthf::NativeBlockProvider& provider, const Weights& w,
                               bool cuda, int device, bool resident_rotation,
                               const posthf::NativeBlockProvider* reference_provider,
                               const posthf::DensityFittedInteractionSource* fitted,
                               FactorResponse* retained_factor_response = nullptr) {
  runtime::df_progress::Scope trace("ump2_force_orbital_gradient", cuda ? "cuda" : "host");
  runtime::df_progress::number("resident_spin_channel", resident_rotation);
  const auto n = ref.nbf, n2 = mul(n, n);
  SpinMatrices gradient{Matrix(n2), Matrix(n2)};
  if (n > 0) {
    // One-electron contribution: gradient[spin] = H * one^T + H^T * one.
    for (unsigned spin = 0; spin < 2; ++spin) {
      tensor::cpu_gemm('N', 'T', n, n, n, w.h[spin].data(), w.one[spin].data(),
                       gradient[spin].data(), 1.0, 0.0);
      tensor::cpu_gemm('T', 'N', n, n, n, w.h[spin].data(), w.one[spin].data(),
                       gradient[spin].data(), 1.0, 1.0);
    }
  }
  std::vector<std::size_t> all(n);
  std::iota(all.begin(), all.end(), 0);
  if (fitted) {
    auto response = factor_response(ref, *fitted, w, !reference_provider);
    for (unsigned spin = 0; spin < 2; ++spin)
      tensor::cpu_gemm('T', 'N', n, n, n, ref.coefficients[spin].data(),
                       response.coefficients[spin].data(), gradient[spin].data(), 1.0, 1.0);
    if (retained_factor_response) *retained_factor_response = std::move(response);
  }
  for (unsigned group = 0; group < (reference_provider ? 2U : 1U); ++group) {
    if (fitted && group == 0) continue;
    const auto& selected_provider = group ? *reference_provider : provider;
    for (unsigned channel = 0; channel < 3; ++channel) {
      const auto [left, right] = channels[channel];
      bool active = false;
      terms(
          ref, w, channel, [&](auto, auto, auto, auto, double) { active = true; },
          !reference_provider || group == 1, group == 0);
      if (!active) continue;
      // A complete channel replaces 4*N independent AO scans when admitted.
      // The original four-slice schedule remains the bounded-memory fallback.
      Matrix resident;
      if (resident_rotation)
        resident = selected_provider.get_spin({{all, all, all, all}, {left, left, right, right}},
                                              nullptr, cuda, device);
      for (std::size_t t = 0; t < n; ++t) {
        std::array<Matrix, 4> block;
        if (!resident_rotation)
          for (unsigned slot = 0; slot < 4; ++slot) {
            posthf::SpinMOSlots request{{all, all, all, all}, {left, left, right, right}};
            request.slots[slot] = {t};
            block[slot] = selected_provider.get_spin(request, nullptr, cuda, device);
          }
        terms(
            ref, w, channel,
            [&](auto p, auto q, auto r, auto s, double weight) {
              if (resident_rotation) {
                gradient[left][t * n + p] += weight * resident[((t * n + q) * n + r) * n + s];
                gradient[left][t * n + q] += weight * resident[((p * n + t) * n + r) * n + s];
                gradient[right][t * n + r] += weight * resident[((p * n + q) * n + t) * n + s];
                gradient[right][t * n + s] += weight * resident[((p * n + q) * n + r) * n + t];
                return;
              }
              gradient[left][t * n + p] += weight * block[0][(q * n + r) * n + s];
              gradient[left][t * n + q] += weight * block[1][(p * n + r) * n + s];
              gradient[right][t * n + r] += weight * block[2][(p * n + q) * n + s];
              gradient[right][t * n + s] += weight * block[3][(p * n + q) * n + r];
            },
            !reference_provider || group == 1, group == 0);
      }
    }
  }
  for (const auto& g : gradient)
    if (!finite(g)) throw std::runtime_error("nonfinite UMP2 orbital gradient");
  return gradient;
}
void subtract_fock(Weights& w, unsigned spin, std::size_t n, std::size_t p, std::size_t q,
                   double v) {
  w.one[spin][p * n + q] -= v;
  w.fock[spin][p * n + q] -= v;
}

// All three correlation energies and their epsilon/integral cotangents use
// the existing spin-labelled TensorIR and the common generated native VJP.
Weights initial_weights(const hf::UnrestrictedPhysicalReference& ref,
                        const posthf::NativeBlockProvider& provider, double threshold, bool cuda,
                        int device, std::size_t frozen_core) {
  runtime::df_progress::Scope trace("ump2_force_initial_weights", cuda ? "cuda" : "host");
  const auto n = ref.nbf, n2 = mul(n, n);
  Weights w;
  SpinMatrices eps{Matrix(n), Matrix(n)};
  Matrix scratch(n2);
  for (unsigned s = 0; s < 2; ++s) {
    w.one[s].resize(n2);
    w.fock[s].resize(n2);
    w.h[s].resize(n2);
    tensor::cpu_congruence('T', n, ref.coefficients[s].data(), ref.hcore.data(), w.h[s].data(),
                           scratch.data());
  }
  for (unsigned channel = 0; channel < 3; ++channel) {
    const auto [left, right] = channels[channel];
    const auto nl = ref.nocc[left], nr = ref.nocc[right], vl = n - nl, vr = n - nr;
    w.correlation[channel].resize(mul(mul(nl, nr), mul(vl, vr)));
    const auto program = generated::ump2_adjoint_cpu_plan(channel);
    if (nl <= frozen_core || nr <= frozen_core || !vl || !vr) continue;
    std::vector<std::size_t> left_virtual(vl), right_virtual(vr);
    std::iota(left_virtual.begin(), left_virtual.end(), nl);
    std::iota(right_virtual.begin(), right_virtual.end(), nr);
    for (std::size_t i = frozen_core; i < nl; ++i)
      for (std::size_t j = frozen_core; j < nr; ++j) {
        // Transform each occupied pair once for all virtuals. Same-spin
        // exchange is a permutation of this very block, not another AO scan.
        const auto integrals =
            provider.get_spin({posthf::MOSlots{std::vector<std::size_t>{i}, left_virtual,
                                               std::vector<std::size_t>{j}, right_virtual},
                               {left, left, right, right}},
                              nullptr, cuda, device);
        for (std::size_t a = 0; a < vl; ++a)
          for (std::size_t b = 0; b < vr; ++b) {
            const auto ei = ref.orbital_energies[left][i], ej = ref.orbital_energies[right][j];
            const auto ea = ref.orbital_energies[left][nl + a],
                       eb = ref.orbital_energies[right][nr + b];
            const double denominator = ei + ej - ea - eb;
            if (!std::isfinite(denominator) || denominator >= -threshold)
              throw std::invalid_argument("invalid UMP2 force denominator");
            const auto g = integrals[a * vr + b];
            const auto x = left == right ? integrals[b * vr + a] : 0.0;
            std::array<double, 6> bars{};
            program.run(g, x, ei, ej, ea, eb, bars.data());
            if (!finite(bars)) throw std::runtime_error("nonfinite UMP2 correlation adjoint");
            w.correlation[channel][ci(i, j, a, b, nr, vl, vr)] += bars[0];
            if (left == right) w.correlation[channel][ci(i, j, b, a, nr, vl, vr)] += bars[1];
            eps[left][i] += bars[2];
            eps[right][j] += bars[3];
            eps[left][nl + a] += bars[4];
            eps[right][nr + b] += bars[5];
          }
      }
  }
  for (unsigned s = 0; s < 2; ++s)
    for (std::size_t p = 0; p < n; ++p) w.one[s][p * n + p] = w.fock[s][p * n + p] = eps[s][p];
  return w;
}

// Complete finite same-space blocks from the already assembled physical
// integral cotangents. Each occupied/virtual occurrence contributes separately,
// including both legs of a same-spin channel. The generated bilinear helper is
// the polarized epsilon VJP, so no spin/energy normalization is duplicated here.
void complete_same_space_weights(const hf::UnrestrictedPhysicalReference& ref, Weights& w) {
  const auto n = ref.nbf;
  for (unsigned channel = 0; channel < channels.size(); ++channel) {
    const auto [left, right] = channels[channel];
    const auto nl = ref.nocc[left], nr = ref.nocc[right];
    const std::array<std::size_t, 4> extent{nl, nr, n - nl, n - nr};
    const std::array<unsigned, 4> spin{left, right, left, right};
    const std::array<std::size_t, 4> offset{0, 0, nl, nr};
    const auto& gamma = w.correlation[channel];
    if (gamma.empty()) continue;
    const auto program = generated::ump2_density_cpu_plan(channel);
    std::size_t stride = gamma.size();
    for (unsigned leg = 0; leg < extent.size(); ++leg) {
      stride /= extent[leg];
      const auto outer = gamma.size() / (extent[leg] * stride);
      for (std::size_t p = 0; p < extent[leg]; ++p)
        for (std::size_t q = p + 1; q < extent[leg]; ++q) {
          double value = 0;
          for (std::size_t block = 0; block < outer; ++block)
            for (std::size_t inner = 0; inner < stride; ++inner) {
              const auto base = block * extent[leg] * stride + inner;
              std::array<double, 4> bars{};
              program.run(gamma[base + p * stride], gamma[base + q * stride], bars.data());
              value += bars[leg];
            }
          if (!std::isfinite(value)) throw std::runtime_error("nonfinite UMP2 same-space density");
          const auto row = offset[leg] + p, col = offset[leg] + q;
          // Diagonals retain their original generated epsilon-bar summation.
          for (auto* matrix : {&w.one[spin[leg]], &w.fock[spin[leg]]}) {
            (*matrix)[row * n + col] += value;
            (*matrix)[col * n + row] += value;
          }
        }
    }
  }
}

// Rectangular per-shell pullback. Each spin frame acts on its own slots;
// Conventional derivatives avoid a molecular AO-rank-four cotangent. The fitted
// route retains a budgeted AO-rank-four seed for the DF nuclear pullback.
Matrix derivative(const hf::UnrestrictedPhysicalReference& ref, const core::System& system,
                  const Weights& w, const SpinMatrices& overlap, bool cuda, int device,
                  std::size_t budget, const posthf::DensityFittedInteractionSource* fitted,
                  const FactorResponse* factor_bars, bool separate_reference,
                  const integrals::CorrelationIntegralBackend& backend) {
  const auto n = ref.nbf, n2 = mul(n, n);
  Matrix one(n2), ov(n2), tmp(n2), scratch(n2);
  for (unsigned spin = 0; spin < 2; ++spin) {
    tensor::cpu_congruence('N', n, ref.coefficients[spin].data(), w.one[spin].data(), tmp.data(),
                           scratch.data());
    for (std::size_t k = 0; k < n2; ++k) one[k] += tmp[k];
    tensor::cpu_congruence('N', n, ref.coefficients[spin].data(), overlap[spin].data(), tmp.data(),
                           scratch.data());
    for (std::size_t k = 0; k < n2; ++k) ov[k] += tmp[k];
  }
  Matrix result;
  if (cuda) {
#if GENERATIVEQC_HAS_CUDA
    if (!backend.one_electron_gradient)
      throw std::invalid_argument("CUDA UMP2 forces require an explicit integral backend");
    result = backend.one_electron_gradient(device, system, ov, one, budget);
    molecule::add_nuclear_repulsion_gradient(system, result);
#else
    throw std::invalid_argument("CUDA UMP2 forces require a CUDA build");
#endif
  } else
    result = integrals::contract_weighted_one_electron_derivative(system, ov, one, true);
  if (fitted) {
    if (!factor_bars) throw std::logic_error("missing admitted DF factor response");
    const auto gradient = fitted->nuclear_derivative(factor_bars->raw, factor_bars->root);
    for (std::size_t coordinate = 0; coordinate < result.size(); ++coordinate)
      result[coordinate] += gradient.at(coordinate);
  }
#if GENERATIVEQC_HAS_CUDA
  std::unique_ptr<posthf::CudaEriDerivativeBatch> cuda_derivative;
  if (cuda && (!fitted || separate_reference))
    cuda_derivative = std::make_unique<posthf::CudaEriDerivativeBatch>(device, system, budget);
#endif
  std::vector<std::size_t> offsets{0};
  for (const auto& shell : system.shells) {
    const auto count = system.basis_representation == GENERATIVEQC_BASIS_SPHERICAL
                           ? 2 * shell.angular_momentum + 1
                           : molecule::cartesian_count(shell.angular_momentum);
    offsets.push_back(add(offsets.back(), count));
  }
  if (offsets.back() != n) throw std::invalid_argument("UMP2 derivative shell/reference mismatch");
  const auto ns = system.shells.size();
  for (unsigned group = 0; group < (separate_reference ? 2U : 1U); ++group) {
    if (fitted && group == 0) continue;
    for (unsigned channel = 0; channel < 3; ++channel) {
      const auto [left, right] = channels[channel];
      const auto& ca = ref.coefficients[left];
      const auto& cb = ref.coefficients[right];
      for (std::size_t si = 0; si < ns; ++si) {
        const auto di = offsets[si + 1] - offsets[si];
        Matrix first(mul(di, mul(n, n2)));
        terms(
            ref, w, channel,
            [&](auto p, auto q, auto r, auto s, double weight) {
              for (std::size_t u = 0; u < di; ++u)
                first[((u * n + q) * n + r) * n + s] += ca[(offsets[si] + u) * n + p] * weight;
            },
            !separate_reference || group == 1, group == 0);
        for (std::size_t sj = 0; sj < ns; ++sj) {
          const auto dj = offsets[sj + 1] - offsets[sj];
          Matrix second(mul(mul(di, dj), n2));
          for (std::size_t u = 0; u < di; ++u) {
            tensor::cpu_gemm('N', 'N', dj, n2, n, ca.data() + offsets[sj] * n,
                             first.data() + u * n * n2, second.data() + u * dj * n2, 1.0, 0.0);
          }
          for (std::size_t sk = 0; sk < ns; ++sk) {
            const auto dk = offsets[sk + 1] - offsets[sk];
            Matrix third(mul(mul(mul(di, dj), dk), n));
            const auto didj = mul(di, dj);
            for (std::size_t uv = 0; uv < didj; ++uv) {
              tensor::cpu_gemm('N', 'N', dk, n, n, cb.data() + offsets[sk] * n,
                               second.data() + uv * n2, third.data() + uv * dk * n, 1.0, 0.0);
            }
            for (std::size_t sl = 0; sl < ns; ++sl) {
              const auto dl = offsets[sl + 1] - offsets[sl];
              Matrix local(mul(mul(mul(di, dj), dk), dl));
              tensor::cpu_gemm('N', 'T', mul(didj, dk), dl, n, third.data(),
                               cb.data() + offsets[sl] * n, local.data(), 1.0, 0.0);
              const std::array<std::size_t, 4> shells{si, sj, sk, sl};
              if (cuda) {
#if GENERATIVEQC_HAS_CUDA
                cuda_derivative->append(shells, local, result);
                continue;
#endif
              }
              const auto values =
                  integrals::contract_weighted_eri_shell_derivative(system, shells, local);
              for (unsigned slot = 0; slot < 4; ++slot)
                for (unsigned xyz = 0; xyz < 3; ++xyz)
                  result[3 * system.shells[shells[slot]].atom_index + xyz] +=
                      values[3 * slot + xyz];
            }
          }
        }
      }
    }
  }
#if GENERATIVEQC_HAS_CUDA
  if (cuda_derivative) cuda_derivative->finish(result);
#endif
  if (!finite(result)) throw std::runtime_error("nonfinite UMP2 force contraction");
  for (auto& x : result) x = -x;
  return result;
}
}  // namespace

ConventionalForceResult unrestricted_force_cpu(
    const hf::UnrestrictedPhysicalReference& ref, const response::SpinResponseProblem* problem,
    const integrals::ElectronInteractionSource& source, std::size_t budget, double threshold,
    bool cuda, int device, const posthf::DensityFittedInteractionSource* fitted,
    const integrals::ElectronInteractionSource* independent_reference,
    const integrals::CorrelationIntegralBackend& backend, std::size_t frozen_core) {
  const auto n = ref.nbf, n2 = mul(n, n);
  if (!n || source.nbf() != n || !ref.source_identity ||
      !ref.source_identity->matches(source.orbital()) || !std::isfinite(threshold) ||
      threshold <= 0 || !budget)
    throw std::invalid_argument("invalid UMP2 force owner/request");
  (void)validate_unrestricted_energy_input(ref, source, threshold, frozen_core);
  // The coordinate workspace below bounds the generated s/p/d/f consumer,
  // not the atom-sized Jet recurrence fallback used for higher shells.
  if (std::any_of(source.orbital().shells.begin(), source.orbital().shells.end(),
                  [](const auto& shell) { return shell.angular_momentum > 3; }))
    throw std::invalid_argument("UMP2 force source supports shells through f");
  const auto dimension = add(mul(ref.nocc[0], n - ref.nocc[0]), mul(ref.nocc[1], n - ref.nocc[1]));
  if ((dimension && (!problem || problem->dimension() != dimension ||
                     !problem->matches(ref.electronic_reference()))) ||
      (!dimension && problem) || !std::isfinite(ref.commutator_residual) ||
      ref.commutator_residual > 1e-8)
    throw std::invalid_argument("UMP2 response owner/dimension mismatch");
  response::GmresOptions options;
  options.absolute_tolerance = 1e-12;
  options.relative_tolerance = 1e-11;
  options.max_workspace_bytes = budget;
  response::ResponsePlan plan;
  if (problem) plan = response::prepare_response(*problem, options);
  posthf::NativeBlockProvider provider(
      source, ref, budget, cuda ? 8 : 2,
      cuda ? posthf::AOTileDomain::Basis : posthf::AOTileDomain::Shell);
  std::optional<posthf::NativeBlockProvider> reference_provider;
  if (independent_reference)
    reference_provider.emplace(*independent_reference, ref, budget, cuda ? 8 : 2,
                               cuda ? posthf::AOTileDomain::Basis : posthf::AOTileDomain::Shell);
  std::size_t correlation = 0, max_shell = 1;
  for (const auto [left, right] : channels)
    correlation = add(correlation, mul(mul(ref.nocc[left], ref.nocc[right]),
                                       mul(n - ref.nocc[left], n - ref.nocc[right])));
  for (const auto& shell : source.orbital().shells)
    max_shell =
        std::max(max_shell, source.orbital().basis_representation == GENERATIVEQC_BASIS_SPHERICAL
                                ? std::size_t(2 * shell.angular_momentum + 1)
                                : molecule::cartesian_count(shell.angular_momentum));
  // Conservative composed numeric capacity. Sum coexisting response, all MO
  // weights/frames, four O(N^3) provider blocks, and the four shell-transform
  // stages even though these phases do not all overlap. Object/allocator and
  // compiler stack overhead are outside this numeric-payload contract.
  const auto provider_peak = provider.batch_bytes({1, n, n, n}, 1, cuda);
  const auto rank3 = mul(n, n2), shell3 = mul(max_shell, max_shell);
  std::size_t elements = add(correlation, add(mul(48, n2), mul(8, rank3)));
  const auto staging_elements =
      add(mul(max_shell, rank3),
          add(mul(shell3, n2), add(mul(mul(shell3, max_shell), n), mul(shell3, shell3))));
  elements = add(elements, staging_elements);
  const auto ncoord = mul(source.orbital().atoms.size(), 3);
  // One-electron contraction retains ncoord center Jets, each with ncoord
  // derivative elements. Sixteen further planes conservatively cover center
  // scalar values, contraction/result and all simultaneous generated-kernel
  // wrapper temporaries. The later ERI consumer uses only twelve coordinates.
  const auto coordinate_elements = add(mul(ncoord, ncoord), mul(16, ncoord));
  elements = add(elements, coordinate_elements);
  auto peak = add(provider_peak, add(mul(elements, sizeof(double)), plan.workspace_bytes));
  for (unsigned c = 0; c < 3; ++c) {
    peak = add(peak, generated::ump2_adjoint_cpu_plan(c).numeric_bytes);
    peak = add(peak, generated::ump2_density_cpu_plan(c).numeric_bytes);
  }
  // Caller-owned four-leg output; generated capacities include adapter scratch.
  peak = add(peak, mul(4, sizeof(double)));
  // These stages execute sequentially. CUDA ERI batching is capped at
  // source_scratch_bytes, already included in the one-electron reservation;
  // neither consumer borrows unadmitted endpoint headroom.
  const auto derivative_capacity = cuda ? posthf::one_electron_response_capacity(source.orbital())
                                        : posthf::source_scratch_bytes;
  peak = add(peak, derivative_capacity);
  if (fitted)
    peak = add(peak, mul(add(mul(12, fitted->spin_factors(0).size()),
                             mul(6, mul(fitted->naux(), fitted->naux()))),
                         sizeof(double)));
  if (peak > budget)
    throw std::length_error("complete UMP2 force endpoint exceeds numeric memory budget");
  bool resident_rotation = false;
  if (!fitted) {
    try {
      auto resident_provider = provider.batch_bytes({n, n, n, n}, 1, cuda);
      if (reference_provider)
        resident_provider =
            std::max(resident_provider, reference_provider->batch_bytes({n, n, n, n}, 1, cuda));
      const auto resident_peak =
          add(peak, add(resident_provider, mul(mul(n2, n2), sizeof(double))));
      if (resident_peak <= budget) {
        resident_rotation = true;
        peak = resident_peak;
      }
    } catch (const std::length_error&) {
      // Optional resident storage never removes the admitted slice fallback.
    }
  }
  auto w = initial_weights(ref, provider, threshold, cuda, device, frozen_core);
  complete_same_space_weights(ref, w);
  auto gradient = rotation_gradient(ref, provider, w, cuda, device, resident_rotation,
                                    reference_provider ? &*reference_provider : nullptr, fitted);
  if (frozen_core > 0) {
    // Solve frozen-active occupied-occupied canonical orbital multipliers
    // before CPHF so their induced Fock terms enter the vo CPHF RHS.
    bool updated_frozen_active = false;
    for (unsigned spin = 0; spin < 2; ++spin) {
      const auto no = ref.nocc[spin];
      for (std::size_t p = 0; p < frozen_core; ++p)
        for (std::size_t q = frozen_core; q < no; ++q) {
          const auto gap = ref.orbital_energies[spin][p] - ref.orbital_energies[spin][q];
          const auto asym = gradient[spin][p * n + q] - gradient[spin][q * n + p];
          if (!std::isfinite(gap) || !std::isfinite(asym))
            throw std::runtime_error("nonfinite frozen-active UMP2 orbital gradient");
          if (std::abs(gap) <= 1e-9) {
            if (std::abs(asym) > 1e-9)
              throw std::runtime_error("nonstationary degenerate frozen-active UMP2 subspace");
            continue;
          }
          const auto z = 0.5 * (asym / gap);
          for (auto* matrix : {&w.one[spin], &w.fock[spin]}) {
            (*matrix)[p * n + q] -= z;
            (*matrix)[q * n + p] -= z;
          }
          updated_frozen_active = true;
        }
    }
    if (updated_frozen_active)
      gradient = rotation_gradient(ref, provider, w, cuda, device, resident_rotation,
                                   reference_provider ? &*reference_provider : nullptr, fitted);
  }
  // Retain the strict degenerate-subspace compatibility gate independently of
  // the later full relaxed residual. A small gap never discards finite density.
  for (unsigned spin = 0; spin < 2; ++spin) {
    const auto no = ref.nocc[spin];
    for (auto block : std::array<std::array<std::size_t, 2>, 2>{{{0, no}, {no, n}}})
      for (std::size_t p = block[0]; p < block[1]; ++p)
        for (std::size_t q = p + 1; q < block[1]; ++q) {
          const auto gap = ref.orbital_energies[spin][p] - ref.orbital_energies[spin][q];
          const auto g = gradient[spin][p * n + q] - gradient[spin][q * n + p];
          if (!std::isfinite(gap) || !std::isfinite(g))
            throw std::runtime_error("nonfinite UMP2 orbital rotation gradient");
          if (std::abs(gap) <= 1e-9 && std::abs(g) > 1e-9)
            throw std::runtime_error("nonstationary degenerate UMP2 orbital subspace");
        }
  }
  Matrix rhs(dimension), diagonal(dimension);
  std::size_t offset = 0;
  for (unsigned spin = 0; spin < 2; ++spin) {
    const auto no = ref.nocc[spin], nv = n - no;
    for (std::size_t i = 0; i < no; ++i)
      for (std::size_t a = 0; a < nv; ++a) {
        rhs[offset + i * nv + a] =
            gradient[spin][(no + a) * n + i] - gradient[spin][i * n + no + a];
        diagonal[offset + i * nv + a] =
            ref.orbital_energies[spin][no + a] - ref.orbital_energies[spin][i];
      }
    offset += no * nv;
  }
  response::GmresResult solved;
  solved.status = response::GmresStatus::initial_residual;
  if (problem) solved = response::solve_response(plan, *problem, rhs, {}, diagonal);
  if (!solved.converged()) throw std::runtime_error("UMP2 orbital response did not converge");
  offset = 0;
  for (unsigned spin = 0; spin < 2; ++spin) {
    const auto no = ref.nocc[spin], nv = n - no;
    for (std::size_t i = 0; i < no; ++i) {
      w.one[spin][i * n + i] += 1.0;
      w.fock[spin][i * n + i] += 0.5;
      for (std::size_t a = 0; a < nv; ++a)
        subtract_fock(w, spin, n, no + a, i, solved.solution[offset + i * nv + a]);
    }
    offset += no * nv;
  }
  FactorResponse factor_bars;
  gradient = rotation_gradient(ref, provider, w, cuda, device, resident_rotation,
                               reference_provider ? &*reference_provider : nullptr, fitted,
                               fitted ? &factor_bars : nullptr);
  SpinMatrices overlap{Matrix(n2), Matrix(n2)};
  double residual = 0;
  for (unsigned spin = 0; spin < 2; ++spin)
    for (std::size_t p = 0; p < n; ++p)
      for (std::size_t q = 0; q < n; ++q) {
        const double g_pq = gradient[spin][p * n + q];
        const double g_qp = gradient[spin][q * n + p];
        if (!std::isfinite(g_pq) || !std::isfinite(g_qp))
          throw std::runtime_error("nonfinite UMP2 relaxed Lagrangian gradient");
        overlap[spin][p * n + q] = -0.25 * (g_pq + g_qp);
        residual = std::max(residual, std::abs(g_pq - g_qp));
      }
  if (!std::isfinite(residual) || residual > 1e-7)
    throw std::runtime_error("UMP2 relaxed Lagrangian is not stationary");
  ConventionalForceResult result;
  result.forces =
      derivative(ref, source.orbital(), w, overlap, cuda, device, derivative_capacity, fitted,
                 fitted ? &factor_bars : nullptr, independent_reference != nullptr, backend);
  result.response = std::move(solved);
  result.stationarity_residual = residual;
  result.planned_endpoint_peak_bytes = peak;
  result.derivative_workspace_bytes =
      add(derivative_capacity,
          mul(add(coordinate_elements, add(staging_elements, mul(4, n2))), sizeof(double)));
  result.weighted_eri_shell_tiles =
      fitted && !independent_reference
          ? 0
          : mul(3, mul(mul(source.orbital().shells.size(), source.orbital().shells.size()),
                       mul(source.orbital().shells.size(), source.orbital().shells.size())));
  return result;
}
}  // namespace generativeqc::mp2
