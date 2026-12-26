#include "posthf/mp2_energy.hpp"

#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>

#include "posthf/mp2_cpu_generated.hpp"
#include "posthf/mp2_cuda_plan.hpp"
#include "posthf/mp2_schedule_generated.hpp"
#if GENERATIVEQC_HAS_CUDA
#include "posthf/ri_mp2_cuda.hpp"
#endif
#include "scf/cuda_density_fitting_integrals.hpp"
#include "scf/density_fitting.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::mp2 {
namespace {
void validate_reference(const hf::PhysicalReference& ref, double threshold, unsigned requested_tile,
                        std::size_t frozen_core) {
  if (!ref.nocc || frozen_core >= ref.nocc || ref.nocc >= ref.nbf ||
      ref.orbital_energies.size() != ref.nbf || !std::isfinite(threshold) || threshold <= 0 ||
      !requested_tile)
    throw std::invalid_argument("invalid canonical MP2 reference/denominator settings");
  if (!std::all_of(ref.orbital_energies.begin(), ref.orbital_energies.end(),
                   [](double x) { return std::isfinite(x); }))
    throw std::invalid_argument("nonfinite MP2 orbital energies");
}

std::pair<double, double> denominator_bounds(const hf::PhysicalReference& ref, double threshold,
                                             std::size_t frozen_core) {
  const auto& eps = ref.orbital_energies;
  const double hi = *std::max_element(eps.begin() + frozen_core, eps.begin() + ref.nocc);
  const double lo = *std::min_element(eps.begin() + ref.nocc, eps.end());
  const double largest = hi + hi - lo - lo;
  const double lowest_occupied =
      *std::min_element(eps.begin() + frozen_core, eps.begin() + ref.nocc);
  const double highest_virtual = *std::max_element(eps.begin() + ref.nocc, eps.end());
  const double smallest = lowest_occupied + lowest_occupied - highest_virtual - highest_virtual;
  if (!std::isfinite(largest) || !std::isfinite(smallest))
    throw std::invalid_argument("nonfinite MP2 denominator extrema");
  if (largest >= 0)
    throw std::invalid_argument("occupied MP2 energies must be below virtual energies");
  if (-largest <= threshold)
    throw std::invalid_argument("near-zero MP2 denominator; no regularization applied");
  return {-largest, -smallest};
}

unsigned resolved_tile(std::size_t virtuals, unsigned requested) {
  unsigned tile = 1;
  while (tile < 8 && tile * 2 <= requested && tile * 2 <= virtuals) tile *= 2;
  return tile;
}
}  // namespace

Energy conventional_energy(const hf::PhysicalReference& ref,
                           const integrals::ElectronInteractionSource& source, std::size_t budget,
                           double threshold, unsigned requested_tile, bool cuda, int device,
                           std::span<const double> ovov, std::size_t frozen_core) {
  validate_reference(ref, threshold, requested_tile, frozen_core);
  if (source.nbf() != ref.nbf || !source.supports(integrals::ElectronInteractionOperator::eri) ||
      ref.coefficients.size() != posthf::checked_mul(ref.nbf, ref.nbf))
    throw std::invalid_argument("native MP2 source/reference dimensions or capability mismatch");
  const auto& eps = ref.orbital_energies;
  const auto [minimum_denominator, maximum_denominator] =
      denominator_bounds(ref, threshold, frozen_core);
  (void)maximum_denominator;
  const auto no_active = ref.nocc - frozen_core;
  const auto nv = ref.nbf - ref.nocc;
  const auto active_ovov_size =
      posthf::checked_mul(posthf::checked_mul(no_active, no_active), posthf::checked_mul(nv, nv));
  const auto full_ovov_size =
      posthf::checked_mul(posthf::checked_mul(ref.nocc, ref.nocc), posthf::checked_mul(nv, nv));
  bool ovov_active_layout = false;
  if (!ovov.empty()) {
    if (ovov.size() == active_ovov_size) {
      ovov_active_layout = true;
    } else if (ovov.size() != full_ovov_size) {
      throw std::invalid_argument("borrowed MP2 OVOV block has the wrong shape");
    }
  }
  const unsigned tile = resolved_tile(nv, requested_tile);
  const auto cpu = generated::cpu_plan(tile);
  generated::CudaPlan gpu{};
  if (cuda) {
#if GENERATIVEQC_HAS_CUDA
    gpu = generated::cuda_plan(tile, device);
#else
    throw std::runtime_error("CUDA MP2 kernels are not compiled");
#endif
  }

  const auto kernel_reserve = posthf::checked_add(cuda ? gpu.numeric_bytes : cpu.numeric_bytes,
                                                  32ULL * tile * tile + 16ULL * tile + 64);
  if (kernel_reserve >= budget)
    throw std::length_error("MP2 energy phase exceeds numeric memory budget");
  std::optional<posthf::NativeBlockProvider> provider;
  posthf::generated::SourceTilePlan source_tile_plan{};
  bool shared_scan = false;
  std::size_t jobs_per_batch = 1;
  std::size_t reference_bytes = 0;
  for (const auto* values : {&ref.overlap, &ref.hcore, &ref.fock, &ref.coefficients,
                             &ref.orbital_energies, &ref.density, &ref.weighted_density})
    reference_bytes = posthf::checked_add(reference_bytes,
                                          posthf::checked_mul(values->capacity(), sizeof(double)));
  auto peak = posthf::checked_add(
      kernel_reserve, posthf::checked_add(source.retained_numeric_bytes(), reference_bytes));
  // Borrowed OVOV storage is charged by the endpoint owner. No AO staging,
  // provider batch or giant job reservation is needed to consume that storage.
  if (ovov.empty()) {
    const std::array<std::size_t, 4> block_shape{1, tile, 1, tile};
    const auto virtual_tiles = (nv + tile - 1) / tile;
    const auto total_jobs = posthf::checked_mul(posthf::checked_mul(no_active, no_active),
                                                posthf::checked_mul(virtual_tiles, virtual_tiles));
    const auto provider_budget = budget - kernel_reserve;
    const auto* tile_override = std::getenv("GENERATIVEQC_MP2_ENERGY_SOURCE_TILING");
    const auto tile_domain =
        cuda && source.supports_device_read(integrals::ElectronInteractionOperator::eri, device) &&
                (!tile_override || std::string_view(tile_override) != "0")
            ? posthf::AOTileDomain::Basis
            : posthf::AOTileDomain::Shell;
    // Qualified device sources already accept arbitrary public-AO ranges.
    // Broader tiles avoid repeating every MO-output transform for each tiny
    // shell-sized AO tile; the existing complete batch planner bounds storage.
    posthf::NativeBlockProvider widest_provider(source, ref, provider_budget,
                                                std::numeric_limits<unsigned>::max(), tile_domain);
    const auto maximum_axis_tile = widest_provider.tile_shape()[0];

    std::vector<posthf::generated::SourceTileCandidate> tile_candidates;
    tile_candidates.reserve(maximum_axis_tile);
    for (std::size_t axis_tile = 1; axis_tile <= maximum_axis_tile; ++axis_tile) {
      try {
        posthf::NativeBlockProvider candidate(source, ref, provider_budget,
                                              static_cast<unsigned>(axis_tile), tile_domain);
        const auto request_capacity = candidate.batch_capacity(block_shape, cuda);
        const auto candidate_reuse =
            generated::conventional_reuse_plan(request_capacity, total_jobs);
        const auto provider_requests = candidate_reuse.provider_requests;
        const auto peak = posthf::checked_add(
            candidate.batch_bytes(block_shape, provider_requests, cuda), kernel_reserve);
        if (peak > budget) continue;
        const auto source_scans =
            candidate_reuse.shared_scan
                ? (total_jobs + candidate_reuse.jobs_per_batch - 1) / candidate_reuse.jobs_per_batch
                : posthf::checked_mul(2, total_jobs);
        tile_candidates.push_back({candidate.tile_shape()[0], source_scans, peak});
      } catch (const std::length_error&) {
        continue;
      }
    }
    if (tile_candidates.empty())
      throw std::length_error("MP2 energy phase exceeds numeric memory budget");
    source_tile_plan = posthf::generated::select_source_tile(ref.nbf, tile_candidates);
    provider.emplace(source, ref, provider_budget,
                     static_cast<unsigned>(source_tile_plan.axis_tile), tile_domain);
    const auto request_capacity = provider->batch_capacity(block_shape, cuda);
    const auto reuse = generated::conventional_reuse_plan(request_capacity, total_jobs);
    shared_scan = reuse.shared_scan;
    jobs_per_batch = reuse.jobs_per_batch;
    const auto provider_requests = reuse.provider_requests;
    peak = posthf::checked_add(provider->batch_bytes(block_shape, provider_requests, cuda),
                               kernel_reserve);
  }
  if (peak > budget) throw std::length_error("MP2 energy phase exceeds numeric memory budget");

  Energy result;
  result.minimum_denominator = minimum_denominator;
  result.numeric_capacity_bytes = peak;
  result.equation_hash = cpu.equation_hash;
  struct KernelState {
    void* pointer{};
    generated::CudaDestroy destroy{};
    ~KernelState() {
      if (pointer) destroy(pointer);
    }
  } kernel;
  if (cuda) {
    char error[2048]{};
    kernel.destroy = gpu.destroy;
    const auto status = gpu.create(device, &kernel.pointer, error, sizeof(error));
    if (status == 2 || status == 3) throw std::bad_alloc();
    if (status) throw std::runtime_error(error);
  }

  struct Job {
    std::size_t i{}, j{};
    std::vector<std::size_t> va, vb;
    std::vector<double> ea, eb;
  };
  std::vector<Job> jobs;
  jobs.reserve(jobs_per_batch);
  double sum[2]{}, correction[2]{};

  auto consume = [&](const Job& job, const std::vector<double>& g,
                     const std::vector<double>& exchanged) {
    const auto tile_elements = static_cast<std::size_t>(tile) * tile;
    std::vector<double> x(tile_elements);
    for (unsigned u = 0; u < tile; ++u)
      for (unsigned v = 0; v < tile; ++v) x[u * tile + v] = exchanged[v * tile + u];
    double out[2]{};
    if (cuda) {
      char error[2048]{};
      generativeqc_tensor::Metrics measured;
      const auto status =
          gpu.run(kernel.pointer, g.data(), x.data(), eps[job.i], eps[job.j], job.ea.data(),
                  job.eb.data(), out, &measured, error, sizeof(error));
      if (status == 2 || status == 3) throw std::bad_alloc();
      if (status) throw std::runtime_error(error);
      if (measured.owned_device_bytes != gpu.device_bytes)
        throw std::runtime_error("MP2 tensor allocation disagrees with plan");
      result.metrics.input_ms += measured.input_ms;
      result.metrics.output_ms += measured.output_ms;
      result.metrics.kernel_ms += measured.kernel_ms;
      result.metrics.library_ms += measured.library_ms;
      result.mo_transfer_bytes = posthf::checked_add(result.mo_transfer_bytes, 32ULL * tile * tile);
    } else {
      cpu.run(g.data(), x.data(), eps[job.i], eps[job.j], job.ea.data(), job.eb.data(), out);
    }
    for (unsigned k = 0; k < 2; ++k) {
      const double adjusted = out[k] - correction[k], next = sum[k] + adjusted;
      correction[k] = (next - sum[k]) - adjusted;
      sum[k] = next;
      if (!std::isfinite(sum[k])) throw std::runtime_error("nonfinite MP2 energy accumulation");
    }
    ++result.tiles;
  };

  auto flush = [&]() {
    if (jobs.empty()) return;
    if (!ovov.empty()) {
      for (const auto& job : jobs) {
        std::vector<double> direct(static_cast<std::size_t>(tile) * tile), exchange(direct.size());
        for (unsigned first = 0; first < tile; ++first)
          for (unsigned second = 0; second < tile; ++second) {
            if (job.va[first] == posthf::padded_mo || job.vb[second] == posthf::padded_mo) continue;
            const auto virtual_a = job.va[first] - ref.nocc;
            const auto virtual_b = job.vb[second] - ref.nocc;
            const auto ovov_nocc = ovov_active_layout ? no_active : ref.nocc;
            const auto ovov_i = ovov_active_layout ? (job.i - frozen_core) : job.i;
            const auto ovov_j = ovov_active_layout ? (job.j - frozen_core) : job.j;
            direct[first * tile + second] =
                ovov[((ovov_i * nv + virtual_a) * ovov_nocc + ovov_j) * nv + virtual_b];
            exchange[second * tile + first] =
                ovov[((ovov_i * nv + virtual_b) * ovov_nocc + ovov_j) * nv + virtual_a];
          }
        consume(job, direct, exchange);
      }
    } else if (shared_scan) {
      std::vector<posthf::MOSlots> requests;
      requests.reserve(2 * jobs.size());
      for (const auto& job : jobs) {
        requests.push_back(
            {std::vector<std::size_t>{job.i}, job.va, std::vector<std::size_t>{job.j}, job.vb});
        requests.push_back(
            {std::vector<std::size_t>{job.i}, job.vb, std::vector<std::size_t>{job.j}, job.va});
      }
      auto blocks =
          provider->get_many(requests, cuda, device, &result.metrics, &result.provider_work);
      for (std::size_t q = 0; q < jobs.size(); ++q)
        consume(jobs[q], blocks[2 * q], blocks[2 * q + 1]);
    } else {
      for (const auto& job : jobs) {
        const auto g = provider->get(
            {std::vector<std::size_t>{job.i}, job.va, std::vector<std::size_t>{job.j}, job.vb},
            cuda, device, &result.metrics, &result.provider_work);
        const auto exchanged = provider->get(
            {std::vector<std::size_t>{job.i}, job.vb, std::vector<std::size_t>{job.j}, job.va},
            cuda, device, &result.metrics, &result.provider_work);
        consume(job, g, exchanged);
      }
    }
    jobs.clear();
  };

  // Frozen core orbitals [0, frozen_core) are excluded from the correlation sum.
  for (std::size_t i = frozen_core; i < ref.nocc; ++i)
    for (std::size_t j = frozen_core; j < ref.nocc; ++j)
      for (std::size_t a = ref.nocc; a < ref.nbf; a += tile)
        for (std::size_t b = ref.nocc; b < ref.nbf; b += tile) {
          Job job;
          job.i = i;
          job.j = j;
          job.va.assign(tile, posthf::padded_mo);
          job.vb.assign(tile, posthf::padded_mo);
          job.ea.assign(tile, eps[ref.nocc]);
          job.eb.assign(tile, eps[ref.nocc]);
          for (unsigned k = 0; k < tile; ++k) {
            if (a + k < ref.nbf) {
              job.va[k] = a + k;
              job.ea[k] = eps[a + k];
            }
            if (b + k < ref.nbf) {
              job.vb[k] = b + k;
              job.eb[k] = eps[b + k];
            }
          }
          jobs.push_back(std::move(job));
          if (jobs.size() == jobs_per_batch) flush();
        }
  flush();

  const auto expected_scans = ovov.empty() ? source_tile_plan.source_scans : 0;
  const auto expected_reads = ovov.empty() ? source_tile_plan.source_reads : 0;
  if (result.provider_work.source_scans != expected_scans ||
      result.provider_work.source_reads != expected_reads)
    throw std::logic_error("MP2 source execution disagrees with compiler tile schedule");
  const auto ao2 = posthf::checked_mul(ref.nbf, ref.nbf);
  const auto ao4 = posthf::checked_mul(ao2, ao2);
  if (result.provider_work.source_values !=
      posthf::checked_mul(ao4, result.provider_work.source_scans))
    throw std::logic_error("MP2 AO source value count disagrees with compiler tile schedule");

  result.opposite_spin = sum[0];
  result.same_spin = sum[1];
  if (cuda)
    result.metrics.owned_device_bytes =
        posthf::checked_add(result.metrics.owned_device_bytes, gpu.device_bytes);
  return result;
}

Energy density_fitted_energy(const hf::PhysicalReference& ref, const posthf::RawSource& source,
                             std::size_t budget, double threshold, double metric_relative_threshold,
                             unsigned requested_tile, bool cuda, int device,
                             std::size_t frozen_core) {
  (void)device;  // Referenced only by the compiled CUDA branch below.
  validate_reference(ref, threshold, requested_tile, frozen_core);
  if (!(metric_relative_threshold > 0.0) || !(metric_relative_threshold < 1.0) ||
      !std::isfinite(metric_relative_threshold) || source.naux() == 0)
    throw std::invalid_argument("invalid RI-MP2 metric or auxiliary basis");
  const auto [minimum_denominator, maximum_denominator] =
      denominator_bounds(ref, threshold, frozen_core);
  (void)maximum_denominator;
  const std::size_t n = ref.nbf, no_full = ref.nocc, no = no_full - frozen_core, nv = n - no_full,
                    na = source.naux();
  const unsigned tile = resolved_tile(nv, requested_tile);
  const auto cpu = generated::cpu_plan(tile);

  if (cuda) {
#if GENERATIVEQC_HAS_CUDA
    const auto gpu = density_fitted_energy_cuda(ref, source, budget, metric_relative_threshold,
                                                device, frozen_core);
    Energy result;
    result.minimum_denominator = minimum_denominator;
    result.numeric_capacity_bytes = gpu.numeric_capacity_bytes;
    result.equation_hash = cpu.equation_hash;
    result.opposite_spin = gpu.opposite_spin;
    result.same_spin = gpu.same_spin;
    result.tiles = gpu.logical_tiles;
    result.metrics = gpu.metrics;
    result.mo_transfer_bytes = gpu.transfer_bytes;
    return result;
#else
    throw std::runtime_error("CUDA RI-MP2 kernels are not compiled");
#endif
  }

  const auto transformed_elements = posthf::checked_mul(posthf::checked_mul(no, nv), na);
  const auto kernel_bytes =
      posthf::checked_add(cpu.numeric_bytes, 32ULL * tile * tile + 16ULL * tile + 64);
  const std::size_t peak =
      posthf::ri_mp2_capacity(source.orbital(), source.auxiliary(), no, kernel_bytes);
  if (peak > budget) throw std::length_error("RI-MP2 energy phase exceeds numeric memory budget");

  auto raw =
      integrals::build_density_fitting_integrals(source.orbital(), source.auxiliary(), false);
  const auto factor = scf::factor_density_fitting_metric(raw.metric, na, metric_relative_threshold);
  auto whitened = scf::orthonormalize_density_fitting_three_center(raw.three_center, n, factor);
  // Store transformed three-center integrals in (i, a, q) layout (identical
  // no * nv * na footprint) so every occupied/virtual tile slice B_i[a0:a0+al, :]
  // is a contiguous (al x na) row-major block for BLAS3 cpu_gemm.
  std::vector<double> bia(transformed_elements, 0.0);
  // O(N_aux * N_bf^2 * N_occ + N_aux * N_bf * N_occ * N_vir) two-step DGEMM
  // AO->MO transform instead of a 5-nested scalar O(N^5) loop.
  std::vector<double> c_occ(n * no);
  std::vector<double> c_vir(n * nv);
  for (std::size_t mu = 0; mu < n; ++mu) {
    for (std::size_t i = 0; i < no; ++i)
      c_occ[mu * no + i] = ref.coefficients[mu * n + frozen_core + i];
    for (std::size_t a = 0; a < nv; ++a)
      c_vir[mu * nv + a] = ref.coefficients[mu * n + no_full + a];
  }
  std::vector<double> w_q(n * n);
  std::vector<double> half(no * n);
  std::vector<double> ov_q(no * nv);
  for (std::size_t q = 0; q < na; ++q) {
    for (std::size_t mu_nu = 0; mu_nu < n * n; ++mu_nu) {
      w_q[mu_nu] = whitened.values[mu_nu * na + q];
    }
    tensor::cpu_gemm('T', 'N', no, n, n, c_occ.data(), w_q.data(), half.data());
    tensor::cpu_gemm('N', 'N', no, nv, n, half.data(), c_vir.data(), ov_q.data());
    for (std::size_t i = 0; i < no; ++i) {
      const double* src_row = ov_q.data() + i * nv;
      double* dst_occ = bia.data() + i * nv * na + q;
      for (std::size_t a = 0; a < nv; ++a) dst_occ[a * na] = src_row[a];
    }
  }

  Energy result;
  result.minimum_denominator = minimum_denominator;
  result.numeric_capacity_bytes = peak;
  result.equation_hash = cpu.equation_hash;
  double sum[2]{}, correction[2]{};
  const auto tile_elements = static_cast<std::size_t>(tile) * tile;
  std::vector<double> g(tile_elements);
  std::vector<double> x(tile_elements);
  std::vector<double> raw_ab(tile_elements);
  std::vector<double> raw_ba(tile_elements);
  std::vector<double> ea(tile);
  std::vector<double> eb(tile);
  const double pad_vir_energy = nv > 0 ? ref.orbital_energies[no_full] : 0.0;
  auto accumulate = [&](const double (&out)[2], double weight) {
    for (unsigned k = 0; k < 2; ++k) {
      const double adjusted = weight * out[k] - correction[k];
      const double next = sum[k] + adjusted;
      correction[k] = (next - sum[k]) - adjusted;
      sum[k] = next;
    }
  };
  auto fill_tile_energies = [&](std::size_t v0, std::size_t len, std::vector<double>& dst) {
    std::copy_n(ref.orbital_energies.data() + no_full + v0, len, dst.data());
    std::fill(dst.begin() + static_cast<std::ptrdiff_t>(len), dst.end(), pad_vir_energy);
  };
  auto pad_block = [&](const double* src, std::size_t rows, std::size_t cols, double* dst) {
    if (rows == tile && cols == tile) {
      std::copy_n(src, tile_elements, dst);
      return;
    }
    std::fill_n(dst, tile_elements, 0.0);
    for (std::size_t r = 0; r < rows; ++r) std::copy_n(src + r * cols, cols, dst + r * tile);
  };
  auto pad_transpose = [&](const double* src, std::size_t src_rows, std::size_t src_cols,
                           double* dst) {
    if (src_rows != tile || src_cols != tile) std::fill_n(dst, tile_elements, 0.0);
    for (std::size_t r = 0; r < src_rows; ++r) {
      const double* row = src + r * src_cols;
      for (std::size_t c = 0; c < src_cols; ++c) dst[c * tile + r] = row[c];
    }
  };

  // Exploit (i, j) pair symmetry (E(j, i) == E(i, j)) and exchange symmetry
  // X(a, b) = (i b | j a) = G(b, a) so every (ia|jb) element is formed once
  // via BLAS3 cpu_gemm instead of 4x redundant scalar O(N^5) loops.
  for (std::size_t i = 0; i < no; ++i) {
    const double ei = ref.orbital_energies[frozen_core + i];
    const double* bi = bia.data() + i * nv * na;
    for (std::size_t j = i; j < no; ++j) {
      const double ej = ref.orbital_energies[frozen_core + j];
      const double* bj = bia.data() + j * nv * na;
      const double pair_weight = (i == j) ? 1.0 : 2.0;
      const std::size_t pair_tiles = (i == j) ? 1 : 2;
      for (std::size_t a0 = 0; a0 < nv; a0 += tile) {
        const std::size_t a_len = std::min<std::size_t>(tile, nv - a0);
        fill_tile_energies(a0, a_len, ea);
        const double* bi_a = bi + a0 * na;
        const double* bj_a = bj + a0 * na;

        // Diagonal virtual tile (a0 == b0): X(a, b) = G(b, a).
        double* g_diag_dst = (a_len == tile) ? g.data() : raw_ab.data();
        tensor::cpu_gemm('N', 'T', a_len, a_len, na, bi_a, bj_a, g_diag_dst);
        if (a_len != tile) pad_block(raw_ab.data(), a_len, a_len, g.data());
        pad_transpose(g_diag_dst, a_len, a_len, x.data());
        double out[2]{};
        cpu.run(g.data(), x.data(), ei, ej, ea.data(), ea.data(), out);
        accumulate(out, pair_weight);
        result.tiles += pair_tiles;

        // Off-diagonal virtual tile pairs (a0 < b0).
        for (std::size_t b0 = a0 + tile; b0 < nv; b0 += tile) {
          const std::size_t b_len = std::min<std::size_t>(tile, nv - b0);
          fill_tile_energies(b0, b_len, eb);
          const double* bi_b = bi + b0 * na;
          const double* bj_b = bj + b0 * na;
          const bool full = (a_len == tile && b_len == tile);

          tensor::cpu_gemm('N', 'T', a_len, b_len, na, bi_a, bj_b, full ? g.data() : raw_ab.data());
          if (i == j) {
            // For i == j, (i b | i a) == (i a | i b), so X == G and tile
            // (b0, a0) contributes identically to tile (a0, b0).
            if (!full) pad_block(raw_ab.data(), a_len, b_len, g.data());
            double out_diag[2]{};
            cpu.run(g.data(), g.data(), ei, ej, ea.data(), eb.data(), out_diag);
            accumulate(out_diag, 2.0);
            result.tiles += 2;
          } else {
            tensor::cpu_gemm('N', 'T', b_len, a_len, na, bi_b, bj_a, raw_ba.data());
            const double* ab_src = full ? g.data() : raw_ab.data();
            if (!full) pad_block(raw_ab.data(), a_len, b_len, g.data());
            pad_transpose(raw_ba.data(), b_len, a_len, x.data());
            double out_ab[2]{};
            cpu.run(g.data(), x.data(), ei, ej, ea.data(), eb.data(), out_ab);
            accumulate(out_ab, pair_weight);

            if (full) {
              // Copy raw_ab out before overwriting g with raw_ba.
              std::copy_n(g.data(), tile_elements, raw_ab.data());
              ab_src = raw_ab.data();
            }
            pad_block(raw_ba.data(), b_len, a_len, g.data());
            pad_transpose(ab_src, a_len, b_len, x.data());
            double out_ba[2]{};
            cpu.run(g.data(), x.data(), ei, ej, eb.data(), ea.data(), out_ba);
            accumulate(out_ba, pair_weight);
            result.tiles += 2 * pair_tiles;
          }
        }
      }
    }
  }
  result.opposite_spin = sum[0];
  result.same_spin = sum[1];
  if (!std::isfinite(result.opposite_spin) || !std::isfinite(result.same_spin))
    throw std::runtime_error("nonfinite RI-MP2 energy accumulation");
  result.metrics.provider_retained_bytes = posthf::checked_mul(bia.size(), sizeof(double));
  return result;
}

}  // namespace generativeqc::mp2
