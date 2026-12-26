#include "posthf/mp2_force.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string_view>

#include "hf/reference.hpp"
#include "molecule/basis.hpp"
#include "posthf/capacity.hpp"
#include "posthf/mp2_derivative.hpp"
#include "posthf/mp2_force_workspace.hpp"
#include "posthf/mp2_gradient.hpp"
#include "posthf/native_provider.hpp"
#include "posthf/raw_source.hpp"
#include "posthf/source_reuse_schedule_generated.hpp"
#include "response/solve.hpp"
#include "runtime/df_progress_trace.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::mp2 {
namespace {
std::size_t square(std::size_t value) { return posthf::checked_mul(value, value); }

std::vector<std::size_t> range(std::size_t begin, std::size_t end) {
  std::vector<std::size_t> result(end - begin);
  std::iota(result.begin(), result.end(), begin);
  return result;
}

std::vector<double> hcore_mo(const hf::PhysicalReference& reference) {
  const auto n = reference.nbf;
  const auto n2 = square(n);
  if (reference.hcore.size() != n2 || reference.coefficients.size() != n2)
    throw std::invalid_argument("MP2 force reference has inconsistent one-electron data");
  std::vector<double> result(n2), workspace(n2);
  tensor::cpu_congruence('T', n, reference.coefficients.data(), reference.hcore.data(),
                         result.data(), workspace.data());
  return result;
}

EnergyAdjoint energy_adjoint(const hf::PhysicalReference& reference,
                             const posthf::MOBlockProvider& provider, double denominator_threshold,
                             bool cuda, int device_id, std::span<const double> cached_ovov = {},
                             std::size_t frozen_core = 0) {
  const auto no = reference.nocc, n = reference.nbf, nv = n - no;
  if (frozen_core >= no)
    throw std::invalid_argument("MP2 frozen_core must be strictly less than occupied count");
  const auto no_active = no - frozen_core;
  const auto active_occupied = range(frozen_core, no);
  const auto virtuals = range(no, n);
  const auto active_size = posthf::checked_mul(square(no_active), square(nv));
  const auto full_size = posthf::checked_mul(square(no), square(nv));
  const auto owned =
      cached_ovov.empty()
          ? provider.get({active_occupied, virtuals, active_occupied, virtuals}, cuda, device_id)
          : std::vector<double>{};
  const auto raw = cached_ovov.empty() ? std::span<const double>(owned) : cached_ovov;
  bool active_layout = false;
  if (raw.size() == active_size) {
    active_layout = true;
  } else if (raw.size() != full_size) {
    throw std::invalid_argument("borrowed MP2 OVOV block has the wrong shape");
  }
  std::vector<double> ordered(full_size, 0.0);
  const auto raw_no = active_layout ? no_active : no;
  for (std::size_t i = frozen_core; i < no; ++i)
    for (std::size_t a = 0; a < nv; ++a)
      for (std::size_t j = frozen_core; j < no; ++j)
        for (std::size_t b = 0; b < nv; ++b) {
          const auto ri = active_layout ? (i - frozen_core) : i;
          const auto rj = active_layout ? (j - frozen_core) : j;
          ordered[((i * no + j) * nv + a) * nv + b] = raw[((ri * nv + a) * raw_no + rj) * nv + b];
        }
  return canonical_energy_adjoint(ordered, reference.orbital_energies, no, denominator_threshold,
                                  frozen_core);
}

response::LinearResponseProblem response_problem(const hf::PhysicalReference& reference,
                                                 const posthf::MOBlockProvider& provider, bool cuda,
                                                 int device_id) {
  const auto no = reference.nocc, n = reference.nbf, nv = n - no;
  if (!cuda) {
    if (const auto* df = dynamic_cast<const posthf::DensityFittedBlockProvider*>(&provider)) {
      const auto na = df->auxiliary_count();
      return {
          posthf::checked_mul(no, nv),
          [&reference, df, no, n, nv, na](std::span<const double> input, std::span<double> output) {
            if (input.size() != no * nv || output.size() != input.size())
              throw std::invalid_argument("RHF response vector has the wrong shape");
            const auto& whitened = df->whitened_three_center();
            const auto n_na = posthf::checked_mul(n, na);
            for (std::size_t i = 0; i < no; ++i)
              for (std::size_t a = 0; a < nv; ++a)
                output[i * nv + a] =
                    (reference.orbital_energies[no + a] - reference.orbital_energies[i]) *
                    input[i * nv + a];

            if (no == 0 || nv == 0 || na == 0) return;

            // Coulomb: +4 * sum_{j,b,P} B[i, occ+a, P] * B[j, occ+b, P] * X[j, b].
            std::vector<double> c_aux(na, 0.0);
            for (std::size_t j = 0; j < no; ++j) {
              const double* b_jv = whitened.data() + (j * n + no) * na;
              tensor::cpu_gemv('T', nv, na, b_jv, input.data() + j * nv, c_aux.data(), 1.0, 1.0);
            }
            for (std::size_t i = 0; i < no; ++i) {
              const double* b_iv = whitened.data() + (i * n + no) * na;
              tensor::cpu_gemv('N', nv, na, b_iv, c_aux.data(), output.data() + i * nv, 4.0, 1.0);
            }

            // Exchange 1: -sum_{j,b,P} B[occ+a, occ+b, P] * B[i, j, P] * X[j, b].
            // Pack M1[i, b, P] = sum_j X[j, b] * B[i, j, P] across all i, then contract
            // tiled rows of B[occ+a, occ.., :] against M1 via BLAS3 cpu_gemm instead of
            // O(O * V^2 * N_aux) scalar dot products.
            const auto v_na = posthf::checked_mul(nv, na);
            std::vector<double> m1(posthf::checked_mul(no, v_na));
            for (std::size_t i = 0; i < no; ++i) {
              const double* b_io = whitened.data() + i * n_na;
              tensor::cpu_gemm('T', 'N', nv, na, no, input.data(), b_io, m1.data() + i * v_na, 1.0,
                               0.0);
            }
            // Cap the packed B_vv tile around ~4 MiB so scratch stays bounded and cache-friendly.
            constexpr std::size_t kTargetTileDoubles = 512U * 1024U;
            const std::size_t tile_v = std::max<std::size_t>(
                1U,
                std::min<std::size_t>(nv, std::max<std::size_t>(1U, kTargetTileDoubles / v_na)));
            std::vector<double> b_vv_tile(posthf::checked_mul(tile_v, v_na));
            std::vector<double> ex1_tile(posthf::checked_mul(no, tile_v));
            for (std::size_t a0 = 0; a0 < nv; a0 += tile_v) {
              const std::size_t count = std::min(tile_v, nv - a0);
              for (std::size_t a_local = 0; a_local < count; ++a_local) {
                const double* b_vv = whitened.data() + ((no + a0 + a_local) * n + no) * na;
                std::copy(b_vv, b_vv + v_na, b_vv_tile.data() + a_local * v_na);
              }
              tensor::cpu_gemm('N', 'T', no, count, v_na, m1.data(), b_vv_tile.data(),
                               ex1_tile.data(), 1.0, 0.0);
              for (std::size_t i = 0; i < no; ++i) {
                double* out_i = output.data() + i * nv + a0;
                const double* src = ex1_tile.data() + i * count;
                for (std::size_t a_local = 0; a_local < count; ++a_local)
                  out_i[a_local] -= src[a_local];
              }
            }

            // Exchange 2: -sum_{j,b,P} B[j, occ+a, P] * B[i, occ+b, P] * X[j, b].
            // Transpose W_ex[i, j, P] to W_ex_by_j[j, i, P] so each j contracts
            // against contiguous B[j, occ.., :] via one BLAS3 cpu_gemm instead of
            // no^2 separate GEMV calls.
            const auto o_na = posthf::checked_mul(no, na);
            std::vector<double> w_ex_row(o_na);
            std::vector<double> w_ex_by_j(posthf::checked_mul(no, o_na));
            for (std::size_t i = 0; i < no; ++i) {
              const double* b_iv = whitened.data() + (i * n + no) * na;
              tensor::cpu_gemm('N', 'N', no, na, nv, input.data(), b_iv, w_ex_row.data(), 1.0, 0.0);
              for (std::size_t j = 0; j < no; ++j) {
                const double* src = w_ex_row.data() + j * na;
                double* dst = w_ex_by_j.data() + (j * no + i) * na;
                std::copy(src, src + na, dst);
              }
            }
            for (std::size_t j = 0; j < no; ++j) {
              const double* b_jv = whitened.data() + (j * n + no) * na;
              const double* w_j = w_ex_by_j.data() + j * o_na;
              tensor::cpu_gemm('N', 'T', no, nv, na, w_j, b_jv, output.data(), -1.0, 1.0);
            }
          },
          response::LinearResponseSymmetry::Symmetric};
    }
    if (const auto* native = dynamic_cast<const posthf::NativeBlockProvider*>(&provider)) {
      const auto& source = native->source();
      if (source.supports_host_read(integrals::ElectronInteractionOperator::eri)) {
        // Pack C_occ [n x no] and C_vir [n x nv] once so each GMRES iteration
        // contracts one O(N^4) symmetric AO trial density P = C_v X^T C_o^T + h.c.
        // instead of 3 * no * nv O(N^4) MO block transforms (O(N^6)).
        std::vector<double> c_occ(posthf::checked_mul(n, no));
        std::vector<double> c_vir(posthf::checked_mul(n, nv));
        for (std::size_t mu = 0; mu < n; ++mu) {
          std::copy(reference.coefficients.data() + mu * n,
                    reference.coefficients.data() + mu * n + no, c_occ.data() + mu * no);
          std::copy(reference.coefficients.data() + mu * n + no,
                    reference.coefficients.data() + (mu + 1) * n, c_vir.data() + mu * nv);
        }
        return {posthf::checked_mul(no, nv),
                [&reference, &source, c_occ = std::move(c_occ), c_vir = std::move(c_vir), no, n,
                 nv](std::span<const double> input, std::span<double> output) {
                  if (input.size() != no * nv || output.size() != input.size())
                    throw std::invalid_argument("RHF response vector has the wrong shape");
                  const auto n2 = square(n);
                  // P = C_v * X^T * C_o^T + (C_v * X^T * C_o^T)^T
                  std::vector<double> cx(posthf::checked_mul(n, no));
                  tensor::cpu_gemm('N', 'T', n, no, nv, c_vir.data(), input.data(), cx.data(), 1.0,
                                   0.0);
                  std::vector<double> p_ao(n2);
                  tensor::cpu_gemm('N', 'T', n, n, no, cx.data(), c_occ.data(), p_ao.data(), 1.0,
                                   0.0);
                  for (std::size_t mu = 0; mu < n; ++mu) {
                    p_ao[mu * n + mu] *= 2.0;
                    for (std::size_t nu = mu + 1; nu < n; ++nu) {
                      const double s = p_ao[mu * n + nu] + p_ao[nu * n + mu];
                      p_ao[mu * n + nu] = s;
                      p_ao[nu * n + mu] = s;
                    }
                  }
                  std::vector<double> j_ao(n2, 0.0);
                  std::vector<double> k_ao(n2, 0.0);
                  std::vector<double> slice(n2);
                  for (std::size_t mu = 0; mu < n; ++mu) {
                    for (std::size_t nu = 0; nu <= mu; ++nu) {
                      source.read(integrals::ElectronInteractionOperator::eri, {mu, nu, 0, 0},
                                  {1, 1, n, n}, slice.data(), n2);
                      double j_val = 0.0;
                      for (std::size_t idx = 0; idx < n2; ++idx) j_val += slice[idx] * p_ao[idx];
                      j_ao[mu * n + nu] = j_val;
                      j_ao[nu * n + mu] = j_val;
                      tensor::cpu_gemv('N', n, n, slice.data(), p_ao.data() + nu * n,
                                       k_ao.data() + mu * n, 1.0, 1.0);
                      if (nu < mu) {
                        tensor::cpu_gemv('N', n, n, slice.data(), p_ao.data() + mu * n,
                                         k_ao.data() + nu * n, 1.0, 1.0);
                      }
                    }
                  }
                  for (std::size_t idx = 0; idx < n2; ++idx)
                    j_ao[idx] = 2.0 * j_ao[idx] - k_ao[idx];
                  // Project G_mo[i, a] = (C_o^T * G * C_v)[i, a].
                  std::vector<double> g_cv(posthf::checked_mul(n, nv));
                  tensor::cpu_gemm('N', 'N', n, nv, n, j_ao.data(), c_vir.data(), g_cv.data(), 1.0,
                                   0.0);
                  tensor::cpu_gemm('T', 'N', no, nv, n, c_occ.data(), g_cv.data(), output.data(),
                                   1.0, 0.0);
                  for (std::size_t i = 0; i < no; ++i)
                    for (std::size_t a = 0; a < nv; ++a)
                      output[i * nv + a] +=
                          (reference.orbital_energies[no + a] - reference.orbital_energies[i]) *
                          input[i * nv + a];
                },
                response::LinearResponseSymmetry::Symmetric};
      }
    }
  }
  const auto occupied = range(0, no);
  const auto virtuals = range(no, n);
  return {posthf::checked_mul(no, nv),
          [&reference, &provider, no, nv, occupied, virtuals, cuda, device_id](
              std::span<const double> input, std::span<double> output) {
            if (input.size() != no * nv || output.size() != input.size())
              throw std::invalid_argument("RHF response vector has the wrong shape");
            for (std::size_t i = 0; i < no; ++i)
              for (std::size_t a = 0; a < nv; ++a) {
                const std::vector<std::size_t> ai{no + a};
                const std::vector<std::size_t> oi{i};
                const auto ovov = provider.get({ai, oi, virtuals, occupied}, cuda, device_id);
                const auto vvoo = provider.get({ai, virtuals, oi, occupied}, cuda, device_id);
                const auto voov = provider.get({ai, occupied, oi, virtuals}, cuda, device_id);
                double value =
                    (reference.orbital_energies[no + a] - reference.orbital_energies[i]) *
                    input[i * nv + a];
                for (std::size_t j = 0; j < no; ++j)
                  for (std::size_t b = 0; b < nv; ++b)
                    value += (4.0 * ovov[b * no + j] - vvoo[b * no + j] - voov[j * nv + b]) *
                             input[j * nv + b];
                output[i * nv + a] = value;
              }
          },
          response::LinearResponseSymmetry::Symmetric};
}

ConventionalForceResult conventional_force_impl(
    const hf::PhysicalReference& reference, const integrals::ElectronInteractionSource& source,
    std::size_t budget_bytes, double denominator_threshold, double same_space_threshold,
    const response::GmresOptions& response_options, bool cuda, int device_id,
    std::span<const double> ovov, std::span<const posthf::BorrowedMOBlock> blocks,
    std::size_t frozen_core) {
#if !GENERATIVEQC_HAS_CUDA
  if (cuda) throw std::runtime_error("CUDA conventional force is unavailable in this build");
#endif
  if (!reference.nocc || frozen_core >= reference.nocc || reference.nocc >= reference.nbf ||
      source.nbf() != reference.nbf || !budget_bytes || !std::isfinite(denominator_threshold) ||
      denominator_threshold <= 0.0 || !std::isfinite(same_space_threshold) ||
      same_space_threshold <= 0.0 || device_id < 0)
    throw std::invalid_argument("invalid conventional MP2 force request");
  auto provider = std::make_unique<posthf::NativeBlockProvider>(source, reference, budget_bytes);
  auto problem = response_problem(reference, *provider, cuda, device_id);
  const auto dimension = problem.dimension();
  auto plan = response::prepare_response(problem, response_options);
  std::size_t maximum_shell = 0;
  for (const auto& shell : source.orbital().shells) {
    const auto count = source.orbital().basis_representation == GENERATIVEQC_BASIS_SPHERICAL
                           ? 2 * shell.angular_momentum + 1
                           : (shell.angular_momentum + 1) * (shell.angular_momentum + 2) / 2;
    maximum_shell = std::max(maximum_shell, static_cast<std::size_t>(count));
  }
  const auto coordinate_count = posthf::checked_mul(source.orbital().atoms.size(), 3);
  const auto workspace_for = [&](const posthf::NativeBlockProvider& candidate) {
    return detail::streamed_force_workspace_bytes(
        reference.nbf, reference.nocc, [&](const std::array<std::size_t, 4>& shape) {
          const auto block = candidate.plan(shape, cuda);
          const auto peak = posthf::checked_add(block.host_bytes, block.device_bytes);
          if (peak < candidate.provider_bytes())
            throw std::logic_error("MP2 provider workspace accounting underflow");
          return peak - candidate.provider_bytes();
        });
  };
  // ECP host/device quadrature coexists with the generic derivative staging.
  // Keep it reserved in every source-tile candidate and the final force plan.
  const auto ecp_staging_bytes = cuda ? integrals::ecp_workspace_capacity(source.orbital()) : 0;
  const auto retained_for = [&](const posthf::NativeBlockProvider& candidate) {
    return posthf::checked_add(candidate.provider_bytes(), ecp_staging_bytes);
  };
  auto streamed_workspace = workspace_for(*provider);
  const auto legacy_budget = detail::remaining_force_budget(budget_bytes, streamed_workspace);
  const auto legacy_resources = conventional_gradient_plan(
      reference.nbf, reference.nocc, retained_for(*provider), plan, maximum_shell, coordinate_count,
      posthf::checked_mul(coordinate_count, sizeof(double)), legacy_budget);
  const auto* tile_override = std::getenv("GENERATIVEQC_MP2_FORCE_SOURCE_TILING");
  const bool readable_source =
      cuda ? source.supports_device_read(integrals::ElectronInteractionOperator::eri, device_id)
           : source.supports_host_read(integrals::ElectronInteractionOperator::eri);
  if (readable_source && (!tile_override || std::string_view(tile_override) != "0")) {
    // Reuse the compiler's cross-shell source planner from CC/MP2 energy.
    // Every candidate covers all force consumers, not just OVOV. Preserve the
    // legacy derivative allowance up to its actual bounded scratch ceiling.
    const auto derivative_reserve =
        std::min(legacy_budget - legacy_resources.peak_bytes, posthf::source_scratch_bytes);
    std::vector<posthf::generated::SourceTileCandidate> candidates;
    for (std::size_t axis = 1; axis <= reference.nbf; ++axis) {
      try {
        posthf::NativeBlockProvider candidate(source, reference, budget_bytes,
                                              static_cast<unsigned>(axis),
                                              posthf::AOTileDomain::Basis);
        const auto workspace = workspace_for(candidate);
        const auto remaining = detail::remaining_force_budget(budget_bytes, workspace);
        const auto resources = conventional_gradient_plan(
            reference.nbf, reference.nocc, retained_for(candidate), plan, maximum_shell,
            coordinate_count, posthf::checked_mul(coordinate_count, sizeof(double)), remaining,
            derivative_reserve);
        candidates.push_back({axis, 1, posthf::checked_add(resources.peak_bytes, workspace)});
      } catch (const std::length_error&) {
        continue;
      }
    }
    if (!candidates.empty()) {
      const auto selected = posthf::generated::select_source_tile(reference.nbf, candidates);
      provider = std::make_unique<posthf::NativeBlockProvider>(
          source, reference, budget_bytes, static_cast<unsigned>(selected.axis_tile),
          posthf::AOTileDomain::Basis);
      streamed_workspace = workspace_for(*provider);
      problem = response_problem(reference, *provider, cuda, device_id);
      plan = response::prepare_response(problem, response_options);
    }
  }
  runtime::df_progress::Scope::number("mp2_force_source_axis_tile", provider->tile_shape()[0]);
  if (!blocks.empty()) provider->bind_borrowed_blocks(blocks);
  const auto provider_bytes = retained_for(*provider);
  const auto endpoint_budget = detail::remaining_force_budget(budget_bytes, streamed_workspace);
  const auto base_resources = conventional_gradient_plan(
      reference.nbf, reference.nocc, provider_bytes, plan, maximum_shell, coordinate_count,
      posthf::checked_mul(coordinate_count, sizeof(double)), endpoint_budget);
  const auto backend_stage_bytes = cuda ? endpoint_budget - base_resources.peak_bytes : 0;
  if (cuda && !backend_stage_bytes)
    throw std::length_error("conventional MP2 CUDA derivative has no staging budget");
  const auto resources = conventional_gradient_plan(
      reference.nbf, reference.nocc, provider_bytes, plan, maximum_shell, coordinate_count,
      posthf::checked_mul(coordinate_count, sizeof(double)), endpoint_budget, backend_stage_bytes);
  const auto h = hcore_mo(reference);
  auto adjoint = energy_adjoint(reference, *provider, denominator_threshold, cuda, device_id, ovov,
                                frozen_core);
  auto orbital = canonical_orbital_rhs_streamed(reference, h, *provider, adjoint,
                                                same_space_threshold, cuda, device_id);
  std::vector<double> diagonal(dimension);
  for (std::size_t i = 0; i < reference.nocc; ++i)
    for (std::size_t a = 0; a < reference.nbf - reference.nocc; ++a)
      diagonal[i * (reference.nbf - reference.nocc) + a] =
          reference.orbital_energies[reference.nocc + a] - reference.orbital_energies[i];
  auto response_result =
      response::solve_response(plan, problem, orbital.response_rhs, {}, diagonal);
  if (!response_result.converged())
    throw std::runtime_error("canonical MP2 orbital response did not converge");
  auto weights = canonical_lagrangian_weights_streamed(reference, h, *provider, std::move(adjoint),
                                                       std::move(orbital), response_result.solution,
                                                       same_space_threshold, cuda, device_id);
  if (!std::isfinite(weights.stationarity_residual) || weights.stationarity_residual > 1e-7)
    throw std::runtime_error("canonical MP2 relaxed Lagrangian is not stationary");
  auto derivative = cuda ? conventional_derivative_cuda(source.orbital(), reference, weights,
                                                        device_id, backend_stage_bytes)
                         : conventional_derivative_cpu(source.orbital(), reference, weights);
  for (double& value : derivative) value = -value;
  ConventionalForceResult result;
  result.forces = std::move(derivative);
  result.response = std::move(response_result);
  result.stationarity_residual = weights.stationarity_residual;
  const auto shells = source.orbital().shells.size();
  result.weighted_eri_shell_tiles = square(square(shells));
  result.derivative_workspace_bytes = posthf::checked_add(
      resources.derivative_staging_bytes, resources.derivative_backend_staging_bytes);
  result.planned_endpoint_peak_bytes =
      posthf::checked_add(resources.peak_bytes, streamed_workspace);
  // No allocator-level endpoint telemetry is available in this slice. Zero
  // means unmeasured, not zero allocation; never copy the plan into a measurement.
  result.measured_endpoint_peak_bytes = 0;
  return result;
}
}  // namespace

ConventionalForceResult conventional_force_cpu(
    const hf::PhysicalReference& reference, const integrals::ElectronInteractionSource& source,
    std::size_t budget_bytes, double denominator_threshold, double same_space_threshold,
    const response::GmresOptions& response_options, std::span<const double> ovov,
    std::span<const posthf::BorrowedMOBlock> blocks, std::size_t frozen_core) {
  return conventional_force_impl(reference, source, budget_bytes, denominator_threshold,
                                 same_space_threshold, response_options, false, 0, ovov, blocks,
                                 frozen_core);
}

ConventionalForceResult conventional_force_cuda(
    const hf::PhysicalReference& reference, const integrals::ElectronInteractionSource& source,
    std::size_t budget_bytes, double denominator_threshold, double same_space_threshold,
    const response::GmresOptions& response_options, int device_id, std::span<const double> ovov,
    std::span<const posthf::BorrowedMOBlock> blocks, std::size_t frozen_core) {
  return conventional_force_impl(reference, source, budget_bytes, denominator_threshold,
                                 same_space_threshold, response_options, true, device_id, ovov,
                                 blocks, frozen_core);
}

ConventionalForceResult reference_force(const hf::PhysicalReference& reference,
                                        const integrals::ElectronInteractionSource& source,
                                        std::size_t budget_bytes, bool cuda, int device_id) {
  const auto orbitals = reference.nbf, occupied = reference.nocc;
  if (!occupied || occupied >= orbitals || source.nbf() != orbitals ||
      reference.orbital_energies.size() != orbitals)
    throw std::invalid_argument("invalid stationary RHF force reference");
  std::size_t maximum_shell = 1;
  for (const auto& shell : source.orbital().shells) {
    const auto count = source.orbital().basis_representation == GENERATIVEQC_BASIS_SPHERICAL
                           ? 2 * shell.angular_momentum + 1
                           : molecule::cartesian_count(shell.angular_momentum);
    maximum_shell = std::max(maximum_shell, static_cast<std::size_t>(count));
  }
  const auto coordinates = posthf::checked_mul(source.orbital().atoms.size(), 3);
  response::GmresPlan conservative_response;
  conservative_response.dimension = posthf::checked_mul(occupied, orbitals - occupied);
  // numeric_capacity_bytes is the completed SCF/export phase peak, not the
  // detached reference's live payload. The source or outer phase already
  // reserves any retained executable; charging that peak again can retire an
  // otherwise admitted device source before the primary MP2 consumers run.
  std::size_t reference_bytes = 0;
  for (const auto* values :
       {&reference.overlap, &reference.hcore, &reference.fock, &reference.coefficients,
        &reference.orbital_energies, &reference.density, &reference.weighted_density})
    reference_bytes = posthf::checked_add(reference_bytes,
                                          posthf::checked_mul(values->capacity(), sizeof(double)));
  const auto ecp_staging_bytes = cuda ? integrals::ecp_workspace_capacity(source.orbital()) : 0;
  const auto retained = posthf::checked_add(
      posthf::checked_add(reference_bytes, source.retained_numeric_bytes()), ecp_staging_bytes);
  const auto resources = conventional_gradient_plan(
      orbitals, occupied, retained, conservative_response, maximum_shell, coordinates,
      posthf::checked_mul(coordinates, sizeof(double)), budget_bytes);
  const auto stage_bytes = budget_bytes - resources.peak_bytes;
  if (cuda && !stage_bytes)
    throw std::length_error("stationary RHF force has no CUDA derivative staging budget");
  LagrangianWeights weights;
  weights.orbitals = orbitals;
  weights.occupied = occupied;
  weights.one_electron.resize(square(orbitals));
  weights.overlap.resize(square(orbitals));
  auto& factors = weights.two_electron_factors;
  factors.orbitals = orbitals;
  factors.occupied = occupied;
  factors.fock.resize(square(orbitals));
  factors.correlation_iajb.resize(
      posthf::checked_mul(square(occupied), square(orbitals - occupied)));
  for (std::size_t orbital = 0; orbital < occupied; ++orbital) {
    weights.one_electron[orbital * orbitals + orbital] = 2.0;
    weights.overlap[orbital * orbitals + orbital] = -2.0 * reference.orbital_energies[orbital];
    factors.fock[orbital * orbitals + orbital] = 1.0;
  }
  ConventionalForceResult result;
  result.forces = cuda ? conventional_derivative_cuda(source.orbital(), reference, weights,
                                                      device_id, stage_bytes)
                       : conventional_derivative_cpu(source.orbital(), reference, weights);
  for (double& value : result.forces) value = -value;
  result.planned_endpoint_peak_bytes = cuda ? budget_bytes : resources.peak_bytes;
  return result;
}

ConventionalForceResult density_fitted_force_cpu(
    const hf::PhysicalReference& reference, const posthf::RawSource& source,
    std::size_t budget_bytes, double denominator_threshold, double metric_relative_threshold,
    double same_space_threshold, const response::GmresOptions& response_options,
    const posthf::RawSource* correlation_source, std::size_t frozen_core) {
  if (!reference.nocc || frozen_core >= reference.nocc || reference.nocc >= reference.nbf ||
      source.nbf() != reference.nbf || !source.naux() || !budget_bytes ||
      !std::isfinite(denominator_threshold) || denominator_threshold <= 0.0 ||
      !std::isfinite(metric_relative_threshold) || metric_relative_threshold <= 0.0 ||
      metric_relative_threshold >= 1.0 || !std::isfinite(same_space_threshold) ||
      same_space_threshold <= 0.0)
    throw std::invalid_argument("invalid RI-MP2 force request");
  const bool dual_aux = correlation_source != nullptr && correlation_source != &source;
  if (dual_aux && (correlation_source->nbf() != reference.nbf || !correlation_source->naux()))
    throw std::invalid_argument("invalid dual-aux RI-MP2 correlation source");

  posthf::DensityFittedBlockProvider provider(source, reference, budget_bytes,
                                              metric_relative_threshold);
  std::optional<posthf::DensityFittedBlockProvider> corr_provider_storage;
  if (dual_aux) {
    if (provider.provider_bytes() >= budget_bytes)
      throw std::length_error("dual-aux RI-MP2 JKFIT provider exhausts memory budget");
    corr_provider_storage.emplace(*correlation_source, reference,
                                  budget_bytes - provider.provider_bytes(),
                                  metric_relative_threshold);
  }
  const auto& corr_provider = corr_provider_storage ? *corr_provider_storage : provider;
  const auto combined_provider_bytes =
      corr_provider_storage
          ? posthf::checked_add(provider.provider_bytes(), corr_provider.provider_bytes())
          : provider.provider_bytes();
  // CPHF / Z-vector orbital Hessian uses the reference JKFIT provider.
  const auto problem = response_problem(reference, provider, false, 0);
  const auto response_plan = response::prepare_response(problem, response_options);
  const auto coordinate_count = posthf::checked_mul(source.orbital().atoms.size(), std::size_t{3});
  const auto candidate_output_bytes = posthf::checked_mul(coordinate_count, sizeof(double));
  // The RI provider reconstructs each block directly into its output vector;
  // it owns no per-call transform scratch beyond that returned allocation.
  const auto streamed_workspace = detail::streamed_force_workspace_bytes(
      reference.nbf, reference.nocc, [](const std::array<std::size_t, 4>& shape) {
        std::size_t bytes = sizeof(double);
        for (const auto extent : shape) bytes = posthf::checked_mul(bytes, extent);
        return bytes;
      });
  const auto endpoint_budget = detail::remaining_force_budget(budget_bytes, streamed_workspace);
  const auto resources = density_fitted_gradient_plan(
      reference.nbf, reference.nocc, provider.auxiliary_count(), combined_provider_bytes,
      response_plan, molecule::cartesian_ao_count(source.orbital()),
      molecule::cartesian_ao_count(source.auxiliary()), coordinate_count, candidate_output_bytes,
      endpoint_budget);
  std::optional<DensityFittedGradientResourcePlan> corr_resources;
  if (dual_aux) {
    corr_resources = density_fitted_gradient_plan(
        reference.nbf, reference.nocc, corr_provider.auxiliary_count(), combined_provider_bytes,
        response_plan, molecule::cartesian_ao_count(correlation_source->orbital()),
        molecule::cartesian_ao_count(correlation_source->auxiliary()), coordinate_count,
        candidate_output_bytes, endpoint_budget);
  }

  const auto h = hcore_mo(reference);
  // MP2 energy adjoint uses RIFIT (corr_provider) (ia|jb) integrals.
  auto adjoint =
      energy_adjoint(reference, corr_provider, denominator_threshold, false, 0, {}, frozen_core);
  // Orbital RHS mixes JKFIT Fock terms (provider) with RIFIT correlation terms (corr_provider).
  auto orbital =
      canonical_orbital_rhs_streamed(reference, h, provider, adjoint, same_space_threshold, false,
                                     0, dual_aux ? &corr_provider : nullptr);
  const auto virtuals = reference.nbf - reference.nocc;
  std::vector<double> diagonal(posthf::checked_mul(reference.nocc, virtuals));
  for (std::size_t i = 0; i < reference.nocc; ++i)
    for (std::size_t a = 0; a < virtuals; ++a)
      diagonal[i * virtuals + a] =
          reference.orbital_energies[reference.nocc + a] - reference.orbital_energies[i];
  auto response_result =
      response::solve_response(response_plan, problem, orbital.response_rhs, {}, diagonal);
  if (!response_result.converged())
    throw std::runtime_error("RI-MP2 orbital response did not converge");

  auto weights = canonical_lagrangian_weights_streamed(
      reference, h, provider, std::move(adjoint), std::move(orbital), response_result.solution,
      same_space_threshold, false, 0, dual_aux ? &corr_provider : nullptr);
  if (!std::isfinite(weights.stationarity_residual) || weights.stationarity_residual > 1e-7)
    throw std::runtime_error("RI-MP2 relaxed Lagrangian is not stationary");

  std::vector<double> derivative;
  std::size_t derivative_workspace_bytes = 0;
  std::size_t planned_peak_bytes = resources.peak_bytes;
  if (!dual_aux) {
    auto fitted = density_fitted_lagrangian_weights(reference, provider, weights, endpoint_budget);
    if (fitted.planned_peak_bytes > resources.peak_bytes)
      throw std::runtime_error("RI-MP2 reverse exceeded its composed resource plan");
    derivative = density_fitted_derivative_cpu(source.orbital(), source.auxiliary(), fitted,
                                               resources.derivative_staging_bytes);
    derivative_workspace_bytes =
        posthf::checked_add(fitted.workspace_bytes, resources.derivative_staging_bytes);
  } else {
    // Dual-aux nuclear gradient decomposition:
    // 1. One-electron (hcore, Pulay overlap), nuclear repulsion, and Fock-like
    //    (reference + orbital-energy + Z-vector) 3-center/metric derivatives
    //    contract through the JKFIT auxiliary basis (source).
    // 2. Unrelaxed correlated 2-RDM (ia|jb) 3-center/metric derivatives
    //    contract through the RIFIT auxiliary basis (correlation_source).
    const auto jk_budget = endpoint_budget - corr_provider.provider_bytes();
    const auto ri_budget = endpoint_budget - provider.provider_bytes();
    {
      LagrangianWeights jk_weights;
      jk_weights.orbitals = weights.orbitals;
      jk_weights.occupied = weights.occupied;
      jk_weights.one_electron = weights.one_electron;
      jk_weights.overlap = weights.overlap;
      jk_weights.two_electron_factors.orbitals = weights.two_electron_factors.orbitals;
      jk_weights.two_electron_factors.occupied = weights.two_electron_factors.occupied;
      jk_weights.two_electron_factors.fock = weights.two_electron_factors.fock;
      jk_weights.two_electron_factors.correlation_iajb.assign(
          weights.two_electron_factors.correlation_iajb.size(), 0.0);
      auto jk_fitted =
          density_fitted_lagrangian_weights(reference, provider, jk_weights, jk_budget);
      if (posthf::checked_add(jk_fitted.planned_peak_bytes, corr_provider.provider_bytes()) >
          resources.peak_bytes)
        throw std::runtime_error("dual-aux RI-MP2 JKFIT reverse exceeded its resource plan");
      derivative = density_fitted_derivative_cpu(source.orbital(), source.auxiliary(), jk_fitted,
                                                 resources.derivative_staging_bytes);
      derivative_workspace_bytes =
          posthf::checked_add(jk_fitted.workspace_bytes, resources.derivative_staging_bytes);
    }
    {
      LagrangianWeights ri_weights;
      ri_weights.orbitals = weights.orbitals;
      ri_weights.occupied = weights.occupied;
      ri_weights.one_electron.assign(weights.one_electron.size(), 0.0);
      ri_weights.overlap.assign(weights.overlap.size(), 0.0);
      ri_weights.two_electron_factors.orbitals = weights.two_electron_factors.orbitals;
      ri_weights.two_electron_factors.occupied = weights.two_electron_factors.occupied;
      ri_weights.two_electron_factors.fock.assign(weights.two_electron_factors.fock.size(), 0.0);
      ri_weights.two_electron_factors.correlation_iajb =
          std::move(weights.two_electron_factors.correlation_iajb);
      auto ri_fitted =
          density_fitted_lagrangian_weights(reference, corr_provider, ri_weights, ri_budget);
      if (posthf::checked_add(ri_fitted.planned_peak_bytes, provider.provider_bytes()) >
          corr_resources->peak_bytes)
        throw std::runtime_error("dual-aux RI-MP2 RIFIT reverse exceeded its resource plan");
      auto corr_grad = density_fitted_two_electron_derivative_cpu(
          correlation_source->orbital(), correlation_source->auxiliary(), ri_fitted,
          corr_resources->derivative_staging_bytes);
      if (corr_grad.size() != derivative.size())
        throw std::runtime_error("dual-aux RI-MP2 gradient dimensions differ");
      for (std::size_t c = 0; c < derivative.size(); ++c) derivative[c] += corr_grad[c];
      derivative_workspace_bytes = std::max(
          derivative_workspace_bytes,
          posthf::checked_add(ri_fitted.workspace_bytes, corr_resources->derivative_staging_bytes));
      planned_peak_bytes = std::max(planned_peak_bytes, corr_resources->peak_bytes);
    }
  }
  for (double& value : derivative) value = -value;

  ConventionalForceResult result;
  result.forces = std::move(derivative);
  result.response = std::move(response_result);
  result.stationarity_residual = weights.stationarity_residual;
  result.derivative_workspace_bytes = derivative_workspace_bytes;
  result.planned_endpoint_peak_bytes = posthf::checked_add(planned_peak_bytes, streamed_workspace);
  result.measured_endpoint_peak_bytes = 0;
  return result;
}

}  // namespace generativeqc::mp2
