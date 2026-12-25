#include "methods/rccsd_method.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "cc/df_source.hpp"
#include "cc/rccsdt_force.hpp"
#include "cc/reference_input.hpp"
#include "cc/solver.hpp"
#include "core/work_budget.hpp"
#include "generated_rccsd_cpu.hpp"
#include "hf/df_reference.hpp"
#include "methods/batch_capabilities.hpp"
#include "methods/correlated_batch.hpp"
#include "methods/correlated_cuda_reference.hpp"
#include "methods/correlated_warm_reference.hpp"
#include "methods/correlation_convergence.hpp"
#include "methods/provider_initialization_intent.hpp"
#include "methods/provider_initialization_lifetime.hpp"
#include "molecule/basis.hpp"
#include "posthf/capacity.hpp"
#include "posthf/native_provider.hpp"
#include "posthf/raw_source.hpp"
#include "posthf/source_reuse_schedule_generated.hpp"
#include "runtime/execution_context.hpp"
#include "scf/fock_prepared.hpp"
#include "scf/interaction_source_view.hpp"
#include "scf/mean_field.hpp"
#include "scf/rhf_source_handoff.hpp"
#if GENERATIVEQC_HAS_CUDA
#include "scf/cuda/df_source_domain.hpp"
#endif

namespace generativeqc::methods::detail {
namespace {

std::vector<std::size_t> range(std::size_t begin, std::size_t end) {
  std::vector<std::size_t> result(end - begin);
  std::iota(result.begin(), result.end(), begin);
  return result;
}

cc::SolverOptions cc_options(const generativeqc_method_descriptor& d, std::size_t budget,
                             core::CorrelationConvergence convergence = {}) {
  cc::SolverOptions options;
  options.convergence = convergence;
  options.max_bytes = budget;
  if (d.ccsd_max_iterations) options.max_iterations = d.ccsd_max_iterations;
  options.diis_size = d.ccsd_diis_history;
  if (d.ccsd_energy_tolerance) options.energy_tolerance = d.ccsd_energy_tolerance;
  if (d.ccsd_residual_tolerance) options.residual_tolerance = d.ccsd_residual_tolerance;
  if (d.ccsd_denominator_threshold) options.denominator_threshold = d.ccsd_denominator_threshold;
  options.damping = d.ccsd_damping;
  options.level_shift = d.ccsd_level_shift;
  if (d.method == GENERATIVEQC_METHOD_MP2) {
    options.denominator_threshold =
        d.mp2_denominator_threshold ? d.mp2_denominator_threshold : 1e-10;
    options.level_shift = 0;
  }
  cc::validate_options(options);
  return options;
}

scf::ScfOptions reference_options(const generativeqc_method_descriptor& d, std::size_t budget,
                                  core::CorrelationConvergence convergence = {}) {
  convergence.validate();
  if (!std::isfinite(d.energy_tolerance) || d.energy_tolerance < 0 ||
      !std::isfinite(d.density_tolerance) || d.density_tolerance < 0)
    throw std::invalid_argument("invalid RCCSD reference convergence threshold");
  scf::ScfOptions options;
  options.max_iterations = d.max_iterations ? d.max_iterations : 100;
  options.diis_history = d.diis_history ? d.diis_history : 8;
  options.energy_tolerance = d.energy_tolerance > 0
                                 ? std::min(d.energy_tolerance, convergence.scf_energy())
                                 : convergence.scf_energy();
  options.density_tolerance = d.density_tolerance > 0
                                  ? std::min(d.density_tolerance, convergence.scf_density())
                                  : convergence.scf_density();
  options.screening_tolerance = 0;
  options.compute_forces = false;
  options.export_physical_reference = true;
  options.reference_memory_budget_bytes = budget;
  options.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
  options.precision_mode = GENERATIVEQC_PRECISION_FP64;
  return options;
}

std::size_t correlation_budget(const generativeqc_method_descriptor& d) {
  const auto requested = d.correlation_memory_budget_bytes;
  if (requested > static_cast<std::uint64_t>(INT64_MAX) ||
      requested > std::numeric_limits<std::size_t>::max())
    throw std::invalid_argument("RCCSD budget exceeds numeric capacity");
  return requested ? static_cast<std::size_t>(requested) : 256ULL << 20;
}

void validate_descriptor(const generativeqc_method_descriptor& d,
                         const runtime::ExecutionContext& execution) {
  if (d.screening_tolerance != 0)
    throw std::invalid_argument(
        "canonical RCCSD requires unscreened integrals (screening_tolerance=0)");
  if (d.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "RCCSD density-fitted reference/integrals are not implemented");
  if (d.density_fitting_auxiliary_basis)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "conventional RCCSD does not accept an auxiliary basis");
  if (d.precision_mode != GENERATIVEQC_PRECISION_FP64 &&
      d.precision_mode != GENERATIVEQC_PRECISION_AUTO)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "unknown floating-point precision mode");
  if (d.precision_mode != GENERATIVEQC_PRECISION_FP64)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "RCCSD requires FP64 precision");
  if (execution.backend() != GENERATIVEQC_BACKEND_CPU_REFERENCE &&
      execution.backend() != GENERATIVEQC_BACKEND_CUDA)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "RCCSD requires an explicit CPU or CUDA backend");
}

#if GENERATIVEQC_HAS_CUDA
void attach_df_source(cc::Problem& problem, cc::DFSourceResult&& fitted, posthf::ProviderWork& work,
                      generativeqc_tensor::Metrics& metrics) {
  problem.naux = fitted.naux;
  problem.df_source_identity = fitted.source_identity;
  problem.df_boo = std::move(fitted.boo);
  problem.df_bov = std::move(fitted.bov);
  problem.df_bvv = std::move(fitted.bvv);
  problem.ovov = std::move(fitted.ovov);
  problem.ovvo = std::move(fitted.ovvo);
  problem.oovv = std::move(fitted.oovv);
  problem.ovoo = std::move(fitted.ovoo);
  problem.oooo = std::move(fitted.oooo);
  problem.provider_peak_bytes = fitted.numeric_capacity_bytes;
  problem.provider_host_bytes = fitted.host_output_bytes;
  metrics.owned_device_bytes =
      std::max<std::uint64_t>(metrics.owned_device_bytes, fitted.device_capacity_bytes);
  ++work.source_scans;
  work.source_reads += fitted.source_rows;
  work.source_values += fitted.source_values;
  work.transform_fmas += fitted.transform_summands + fitted.block_summands;
  work.transform_stages += fitted.transform_gemms + fitted.block_gemms;
  work.mo_blocks += fitted.block_gemms;
  ++work.cuda_transform_calls;
  work.h2d_bytes += fitted.coefficient_h2d_bytes;
  work.d2h_bytes += fitted.factor_block_d2h_bytes;
  work.provider_seconds += fitted.total_seconds;
  work.source_seconds += fitted.source_seconds;
}
#endif

std::size_t retained_reference_bytes(const hf::PhysicalReference& ref) {
  std::size_t result = 0;
  const std::vector<double>* arrays[] = {
      &ref.overlap, &ref.hcore,           &ref.fock, &ref.coefficients, &ref.orbital_energies,
      &ref.density, &ref.weighted_density};
  for (const auto* values : arrays)
    result = posthf::checked_add(result, posthf::checked_mul(values->capacity(), sizeof(double)));
  return result;
}

cc::Problem build_problem(
    const core::System& system, const integrals::ElectronInteractionSource* source,
    const hf::PhysicalReference& ref, const cc::SolverOptions& options, bool cuda, int device,
    posthf::ProviderWork& provider_work, generativeqc_tensor::Metrics& provider_metrics,
    const core::System* correlation_auxiliary = nullptr,
    cc::DFSourceResult* retained_df_response = nullptr,
    const scf::cuda_execution::CudaDfSourcePolicy* correlation_policy = nullptr,
    bool df_mp2_mode = false, std::shared_ptr<hf::DFReference> shared_reference = {},
    std::size_t frozen_core = 0) {
  // A failed optional source may already have performed real work. Preserve
  // cumulative diagnostics, but validate the compiler schedule for this attempt.
  const auto initial_work = provider_work;
  // All canonical orbital/Fock algebra consumes the method-neutral borrowed
  // reference. The HF owner remains alive in RccsdNativeState; conventional
  // AO and optional CUDA DF source adapters still use that physical owner.
  const auto canonical = cc::prepare_canonical_reference_input(ref.electronic_reference());
  if (frozen_core >= canonical.occupied)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "RCCSD frozen_core must be strictly less than occupied orbital count");
  const auto o_full = canonical.occupied;
  const auto o = o_full - frozen_core;
  const auto v = canonical.virtuals;
  const auto n = canonical.basis_functions;
  cc::Problem p;
  p.nocc = o;
  p.reference_retained_bytes = retained_reference_bytes(ref);
  p.nvir = v;
  p.reference_energy = canonical.reference_energy;
  const auto& fmo = canonical.fock_mo;
  p.foo.resize(o * o);
  p.fov.resize(o * v);
  p.fvv.resize(v * v);
  for (std::size_t i = 0; i < o; ++i) {
    for (std::size_t j = 0; j < o; ++j)
      p.foo[i * o + j] = fmo[(frozen_core + i) * n + (frozen_core + j)];
    for (std::size_t a = 0; a < v; ++a) p.fov[i * v + a] = fmo[(frozen_core + i) * n + o_full + a];
  }
  for (std::size_t a = 0; a < v; ++a)
    for (std::size_t b = 0; b < v; ++b) p.fvv[a * v + b] = fmo[(o_full + a) * n + o_full + b];

  std::vector<double> active_orbital_energies;
  active_orbital_energies.reserve(o + v);
  active_orbital_energies.insert(active_orbital_energies.end(),
                                 canonical.orbital_energies.begin() + frozen_core,
                                 canonical.orbital_energies.begin() + o_full);
  active_orbital_energies.insert(active_orbital_energies.end(),
                                 canonical.orbital_energies.begin() + o_full,
                                 canonical.orbital_energies.end());

  const auto n2 = o * o * v * v;
  if (df_mp2_mode) {
    // MP2 differentiates the physical spectrum, not CC preconditioners or
    // initial amplitudes. No doubles-sized denominator is retained here.
    p.canonical_eps = active_orbital_energies;
    p.minimum_absolute_denominator =
        2 * (*std::min_element(p.canonical_eps.begin() + o, p.canonical_eps.end()) -
             *std::max_element(p.canonical_eps.begin(), p.canonical_eps.begin() + o));
    if (p.minimum_absolute_denominator < options.denominator_threshold)
      throw std::runtime_error("DF-MP2 occupied/virtual denominator gap is too small");
  } else {
    cc::initialize_canonical_denominators(p, active_orbital_energies, options,
                                          cuda && options.derived_denominators);
  }
  if (correlation_auxiliary) {
#if GENERATIVEQC_HAS_CUDA
    if (!cuda) throw std::invalid_argument("native molecular DF-CC source requires CUDA");
    // Account for the live Fock transform, split energy spectrum and problem
    // prefix while the DF source owns its device/host phase allocations.
    auto caller_elements = posthf::checked_add(fmo.capacity(), n);
    for (const auto* values : {&p.foo, &p.fov, &p.fvv, &p.d1, &p.d2, &p.canonical_eps})
      caller_elements = posthf::checked_add(caller_elements, values->capacity());
    // The DF builder already charges the caller's original orbital/auxiliary
    // systems. No compatibility RawSource or duplicate AO expansion is needed.
    const auto caller_bytes = posthf::checked_mul(caller_elements, sizeof(double));
    auto fitted =
        cc::build_df_source_cuda(system, *correlation_auxiliary, ref, options.max_bytes, 1e-10,
                                 device, caller_bytes, retained_df_response != nullptr,
                                 correlation_policy, df_mp2_mode, shared_reference, frozen_core);
    attach_df_source(p, std::move(fitted), provider_work, provider_metrics);
    if (retained_df_response) {
      p.reference_retained_bytes = posthf::checked_add(
          p.reference_retained_bytes, fitted.retained_source_bytes - fitted.shared_reference_bytes);
      *retained_df_response = std::move(fitted);
    }
    // Both caller systems and the split orbital spectrum remain live beside
    // the detached RHF reference after DF source preparation.
    p.reference_retained_bytes = posthf::checked_add(
        p.reference_retained_bytes,
        posthf::checked_add(posthf::checked_mul(n, sizeof(double)),
                            posthf::checked_add(posthf::source_capacity(system),
                                                posthf::source_capacity(*correlation_auxiliary))));
#else
    (void)system;
    (void)retained_df_response;
    (void)correlation_policy;
    throw std::runtime_error("native molecular DF-CC source requires a CUDA build");
#endif
  } else {
    if (!source) throw std::invalid_argument("conventional RCCSD requires an interaction source");
    const auto occ = range(frozen_core, o_full), vir = range(o_full, n);
    const std::array<posthf::MOSlots, 7> requests{{
        {occ, vir, occ, vir},
        {occ, vir, vir, occ},
        {occ, occ, vir, vir},
        {occ, vir, vir, vir},
        {occ, vir, occ, occ},
        {occ, occ, occ, occ},
        {vir, vir, vir, vir},
    }};
    const std::array<std::array<std::size_t, 4>, 7> shapes{{
        {o, v, o, v},
        {o, v, v, o},
        {o, o, v, v},
        {o, v, v, v},
        {o, v, o, o},
        {o, o, o, o},
        {v, v, v, v},
    }};
    const std::array<std::vector<double>*, 7> targets{&p.ovov, &p.ovvo, &p.oovv, &p.ovvv,
                                                      &p.ovoo, &p.oooo, &p.vvvv};

    auto schedule_for = [&](const posthf::NativeBlockProvider& candidate) {
      const auto common_bytes = candidate.batch_bytes(shapes.front(), 0, cuda);
      std::vector<posthf::generated::SourceReuseRequest> schedule_requests;
      schedule_requests.reserve(requests.size());
      for (const auto& shape : shapes) {
        const auto single_bytes = candidate.batch_bytes(shape, 1, cuda);
        if (single_bytes < common_bytes)
          throw std::logic_error("RCCSD provider request accounting underflow");
        std::size_t output_elements = 1;
        for (const auto extent : shape)
          output_elements = posthf::checked_mul(output_elements, extent);
        schedule_requests.push_back(
            {single_bytes - common_bytes, posthf::checked_mul(output_elements, sizeof(double))});
      }
      return posthf::generated::ordered_source_reuse_plan(common_bytes, p.reference_retained_bytes,
                                                          options.max_bytes, schedule_requests);
    };

    posthf::NativeBlockProvider widest_provider(*source, ref, options.max_bytes,
                                                std::numeric_limits<unsigned>::max(),
                                                posthf::AOTileDomain::Basis);
    const auto maximum_axis_tile = widest_provider.tile_shape()[0];
    std::vector<posthf::generated::SourceTileCandidate> tile_candidates;
    tile_candidates.reserve(maximum_axis_tile);
    for (std::size_t axis_tile = 1; axis_tile <= maximum_axis_tile; ++axis_tile) {
      try {
        posthf::NativeBlockProvider candidate(*source, ref, options.max_bytes,
                                              static_cast<unsigned>(axis_tile),
                                              posthf::AOTileDomain::Basis);
        const auto candidate_reuse = schedule_for(candidate);
        tile_candidates.push_back({candidate.tile_shape()[0], candidate_reuse.batches.size(),
                                   candidate_reuse.peak_bytes});
      } catch (const std::length_error&) {
        continue;
      }
    }
    if (tile_candidates.empty())
      throw std::length_error("RCCSD MO provider exceeds numeric memory budget");
    const auto source_tile_plan = posthf::generated::select_source_tile(n, tile_candidates);
    posthf::NativeBlockProvider provider(*source, ref, options.max_bytes,
                                         static_cast<unsigned>(source_tile_plan.axis_tile),
                                         posthf::AOTileDomain::Basis);
    const auto reuse = schedule_for(provider);

    std::size_t retained = 0;
    for (const auto& batch : reuse.batches) {
      std::vector<posthf::MOSlots> batch_requests;
      batch_requests.reserve(batch.end - batch.begin);
      for (std::size_t request = batch.begin; request < batch.end; ++request)
        batch_requests.push_back(requests[request]);
      auto outputs =
          provider.get_many(batch_requests, cuda, device, &provider_metrics, &provider_work);
      if (outputs.size() != batch_requests.size())
        throw std::runtime_error("RCCSD MO provider returned an invalid batch");
      for (std::size_t local = 0; local < outputs.size(); ++local) {
        const auto request = batch.begin + local;
        retained = posthf::checked_add(retained,
                                       posthf::checked_mul(outputs[local].size(), sizeof(double)));
        *targets[request] = std::move(outputs[local]);
      }
    }
    const auto source_scans = provider_work.source_scans - initial_work.source_scans;
    const auto source_reads = provider_work.source_reads - initial_work.source_reads;
    const auto source_values = provider_work.source_values - initial_work.source_values;
    if (source_scans != reuse.batches.size() || source_reads != source_tile_plan.source_reads)
      throw std::logic_error("RCCSD source-reuse execution disagrees with compiler schedule");
    const auto ao2 = core::checked_work_mul(n, n);
    const auto ao4 = core::checked_work_mul(ao2, ao2);
    const auto expected_source_values = core::checked_work_mul(ao4, source_scans);
    if (source_values != expected_source_values)
      throw std::logic_error("RCCSD AO source value count disagrees with compiler schedule");
    p.provider_peak_bytes = reuse.peak_bytes;
    p.provider_host_bytes = retained;
  }

  if (df_mp2_mode) return p;
  p.initial_t1.assign(o * v, 0.0);
  p.initial_t2.resize(n2);
  for (std::size_t i = 0; i < o; ++i)
    for (std::size_t j = 0; j < o; ++j)
      for (std::size_t a = 0; a < v; ++a)
        for (std::size_t b = 0; b < v; ++b) {
          const auto t = ((i * o + j) * v + a) * v + b;
          const auto g = ((i * v + a) * o + j) * v + b;
          p.initial_t2[t] = p.ovov[g] / cc::doubles_denominator_at(p, t);
          if (!std::isfinite(p.initial_t2[t]))
            throw std::runtime_error("nonfinite RCCSD MP2-like initial amplitude");
        }
  return p;
}

RccsdNativeState execute_rccsd_prepared(
    runtime::ExecutionContext& execution, const core::System& system,
    const scf::ScfOptions& reference_options, const cc::SolverOptions& solver_options,
    std::size_t reference_capacity, scf::PreparedFockPlan* prepared_exact,
    const std::vector<double>* initial_density, bool* warm_start_fallback,
    std::unique_ptr<scf::PreparedFockPlan>* cuda_source_cache,
    const core::System* correlation_auxiliary = nullptr, bool retain_df_response = false,
    const scf::cuda_execution::CudaDfSourcePolicy* correlation_policy = nullptr,
    scf::CudaRhfBucketPlan** cuda_reference_plan = nullptr, bool df_mp2_mode = false,
    bool df_reference = false, const core::System* reference_auxiliary = nullptr,
    std::size_t frozen_core = 0) {
  const char* allocation_stage = "HF reference";
  try {
    const bool cuda = execution.cuda_requested();
    const core::System* ref_auxiliary =
        df_reference ? (reference_auxiliary ? reference_auxiliary : correlation_auxiliary)
                     : nullptr;
    if (warm_start_fallback) *warm_start_fallback = false;
    // CPU retains its shared Fock owner. CUDA receives the resident RHF source
    // when eligible, otherwise compact immutable metadata from this execution.
    // Neither route builds a second prepared Fock plan.
    if (cuda) {
      if (cuda_source_cache) cuda_source_cache->reset();
      prepared_exact = nullptr;
    }
    scf::CudaRhfSourceHandoff reference_source;
    const auto reference_started = std::chrono::steady_clock::now();
    bool reference_plan_reused = false;
    std::shared_ptr<const integrals::ElectronInteractionSource> borrowed_reference_source;
    std::shared_ptr<hf::DFReference> fitted_reference;
    const auto run_reference = [&](const std::vector<double>* seed) {
      borrowed_reference_source.reset();
      reference_source = {};
      if (df_reference) {
        if (!cuda || !ref_auxiliary || cuda_reference_plan || prepared_exact)
          throw std::invalid_argument("full DF reference requires its native CUDA source");
        // A retry retires the entire old source before creating a new metric/frame.
        // In dual-aux mode, ref_auxiliary is JKFIT while correlation_auxiliary is RIFIT.
        fitted_reference.reset();
        fitted_reference = std::make_shared<hf::DFReference>();
        return fitted_reference->solve(system, *ref_auxiliary, reference_options,
                                       execution.device_id(), seed);
      }
      if (prepared_exact) {
        auto prepared_options = reference_options;
        prepared_options.resolved_fock_build = prepared_exact->strategy();
        auto result = scf::run_prepared_fock_strategy(*prepared_exact, prepared_options, seed);
        reference_plan_reused = false;
        return result;
      }
      if (cuda && cuda_reference_plan) {
        bool attempt_reused = false;
        try {
          auto result = scf::run_rhf_cuda_cached(
              cuda_reference_plan, system, reference_options, execution.device_id(), seed,
              &attempt_reused, correlation_auxiliary ? nullptr : &borrowed_reference_source,
              correlation_auxiliary ? nullptr : &reference_source);
          reference_plan_reused = attempt_reused;
          return result;
        } catch (...) {
          reference_plan_reused = false;
          throw;
        }
      }
      auto result =
          cuda ? scf::run_rhf_cuda(system, reference_options, execution.device_id(), seed,
                                   correlation_auxiliary ? nullptr : &borrowed_reference_source,
                                   correlation_auxiliary ? nullptr : &reference_source)
               : scf::run_rhf(system, reference_options, seed);
      reference_plan_reused = false;
      return result;
    };
    auto hf = warm_reference::solve_reference(initial_density, scf::FockSpin::Restricted,
                                              warm_start_fallback, run_reference,
                                              "HF did not converge; no RCCSD energy evaluated");
    const double reference_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - reference_started).count();
    const auto reference = hf.reference;
    if (!cuda) cuda_reference_plan = nullptr;
    const auto retained_plan_bytes = [&] {
      return cuda_reference_plan ? scf::hf_cuda_retained_numeric_bytes(*cuda_reference_plan) : 0;
    };
    auto correlation_options = solver_options;
    run_with_cuda_reference_budget(
        cuda_reference_plan, solver_options.max_bytes,
        reference_options.reference_provider_initialization_owner,
        [&](std::size_t budget) { correlation_options.max_bytes = budget; });
    hf.density.clear();
    hf.density.shrink_to_fit();
    const auto problem_started = std::chrono::steady_clock::now();
    const auto source_preparation_peak = reference_source.numeric_peak_bytes;
    // The handoff describes this execution, but only the state slot may keep
    // its owner alive: retirement and resident-plan reclaim require uniqueness.
    if (!borrowed_reference_source) borrowed_reference_source = std::move(reference_source.source);
    reference_source.source.reset();
    allocation_stage = "MO provider/problem";
    RccsdNativeState state;
    state.convergence = correlation_options.convergence;
    state.reference = reference;
    state.df_reference = fitted_reference;
    state.reference_interaction_source = std::move(borrowed_reference_source);
    state.reference_energy_change = hf.energy_change;
    state.reference_density_rms = hf.density_rms;
    state.reference_iterations = static_cast<int>(hf.iterations);
    state.reference_work = hf.precision;
    const auto o = reference->nocc;
    if (frozen_core >= o)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "RCCSD frozen_core must be strictly less than occupied orbital count");
    state.frozen_core = frozen_core;
    state.eps_o.assign(
        reference->orbital_energies.begin() + static_cast<std::ptrdiff_t>(frozen_core),
        reference->orbital_energies.begin() + static_cast<std::ptrdiff_t>(o));
    state.eps_v.assign(reference->orbital_energies.begin() + static_cast<std::ptrdiff_t>(o),
                       reference->orbital_energies.end());
    posthf::ProviderWork provider_work;
    generativeqc_tensor::Metrics provider_metrics{};
    std::unique_ptr<posthf::RawSource> raw_source;
    std::optional<scf::PreparedFockInteractionSourceView> prepared_source;
    const integrals::ElectronInteractionSource* source = nullptr;
    if (state.reference_interaction_source) {
      source = state.reference_interaction_source.get();
    } else if (prepared_exact) {
      prepared_source.emplace(*prepared_exact);
      source = &*prepared_source;
    }
    const auto build = [&] {
      state.df_source = {};
      if (!correlation_auxiliary && !prepared_exact && !state.reference_interaction_source) {
        // A failed raw-source allocation may follow retirement of a prepared
        // source. Reconstruct inside the retry, before using its borrowed view.
        if (!raw_source) raw_source = std::make_unique<posthf::RawSource>(system);
        source = raw_source.get();
      }
      try {
        auto source_options = correlation_options;
        const auto retained_df = fitted_reference ? fitted_reference->storage_bytes() : 0;
        if (retained_df >= source_options.max_bytes)
          throw std::length_error("RI-JK reference exhausts correlation source budget");
        source_options.max_bytes -= retained_df;
        auto problem =
            build_problem(system, source, *reference, source_options, cuda, execution.device_id(),
                          provider_work, provider_metrics, correlation_auxiliary,
                          retain_df_response ? &state.df_source : nullptr, correlation_policy,
                          df_mp2_mode, fitted_reference, frozen_core);
        problem.reference_retained_bytes =
            posthf::checked_add(problem.reference_retained_bytes, retained_df);
        problem.provider_peak_bytes = posthf::checked_add(problem.provider_peak_bytes, retained_df);
        return problem;
      } catch (...) {
        // A failed provider may have published its response owner before a
        // later capacity check. Drop only that unsuccessful output before the
        // optional executable is retired; cumulative provider work stays live.
        state.df_source = {};
        throw;
      }
    };
    const auto retire_optional_source = [&] {
      if (!state.reference_interaction_source) return false;
      state.reference_interaction_source.reset();
      source = nullptr;
      return true;
    };
    run_with_cuda_reference_budget(
        cuda_reference_plan, solver_options.max_bytes,
        reference_options.reference_provider_initialization_owner, [&](std::size_t) {
          const auto build_current = [&] {
            return run_with_cuda_reference_capacity(cuda_reference_plan, solver_options.max_bytes,
                                                    [&](std::size_t available) {
                                                      correlation_options.max_bytes = available;
                                                      return build();
                                                    });
          };
          try {
            state.problem = build_current();
          } catch (const std::length_error&) {
            if (!retire_optional_source()) throw;
            state.problem = build_current();
          } catch (const std::bad_alloc&) {
            if (!retire_optional_source()) throw;
            state.problem = build_current();
          }
        });
    const auto provider_phase_peak =
        posthf::checked_add(retained_plan_bytes(), state.problem.provider_peak_bytes);
    const double problem_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - problem_started).count();
    // Provider planning already charged this source. Subsequent CC/(T)/force
    // stages additionally retain whichever exact owner survived the build.
    // Resident/compact CUDA storage and CPU PreparedFock storage are mutually
    // exclusive, so overlapping reference/correlation bytes are charged once.
    const auto exact_source_retained =
        state.reference_interaction_source
            ? state.reference_interaction_source->retained_numeric_bytes()
        : prepared_exact ? prepared_source->retained_numeric_bytes()
                         : 0;
    if (exact_source_retained)
      state.problem.reference_retained_bytes =
          posthf::checked_add(state.problem.reference_retained_bytes, exact_source_retained);
    prepared_source.reset();
    raw_source.reset();
    allocation_stage = df_mp2_mode ? "DF-MP2 energy/adjoint" : "CC resident solve";
    const auto solver_started = std::chrono::steady_clock::now();
    if (df_mp2_mode) {
#if GENERATIVEQC_HAS_CUDA
      if (!cuda || !correlation_auxiliary)
        throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                          "correlation-only DF-MP2 requires CUDA");
      state.df_mp2_mode = true;
      state.df_mp2 = cc::evaluate_df_mp2_cuda(
          state.problem.nocc, state.problem.nvir, state.problem.naux, state.problem.df_bov,
          state.eps_o, state.eps_v, state.problem.df_source_identity, retain_df_response,
          correlation_options.max_bytes, execution.device_id(),
          posthf::checked_add(state.problem.reference_retained_bytes,
                              posthf::checked_add(cc::problem_host_bytes(state.problem),
                                                  posthf::checked_mul(state.eps_o.capacity() +
                                                                          state.eps_v.capacity(),
                                                                      sizeof(double)))),
          correlation_options.denominator_threshold);
      state.solved.status = cc::SolveStatus::Converged;
      state.solved.correlation_energy = state.df_mp2.opposite_spin + state.df_mp2.same_spin;
      state.solved.total_energy = reference->energy + state.solved.correlation_energy;
      state.solved.diagnostic.numeric_capacity_bytes = state.df_mp2.numeric_capacity_bytes;
#else
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "DF-MP2 requires a CUDA-enabled build");
#endif
    } else {
      run_with_cuda_reference_budget(
          cuda_reference_plan, solver_options.max_bytes,
          reference_options.reference_provider_initialization_owner, [&](std::size_t) {
            const auto solve_current = [&] {
              return run_with_cuda_reference_capacity(
                  cuda_reference_plan, solver_options.max_bytes, [&](std::size_t available) {
                    correlation_options.max_bytes = available;
                    return cuda ? cc::solve_cuda(state.problem, correlation_options,
                                                 execution.device_id())
                                : cc::solve_cpu(state.problem, correlation_options);
                  });
            };
            try {
              state.solved = solve_current();
            } catch (const std::length_error&) {
              if (!retire_optional_source()) throw;
              state.problem.reference_retained_bytes -= exact_source_retained;
              state.solved = solve_current();
            } catch (const std::bad_alloc&) {
              if (!retire_optional_source()) throw;
              state.problem.reference_retained_bytes -= exact_source_retained;
              state.solved = solve_current();
            }
          });
    }
    const double solver_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - solver_started).count();
    state.budget = correlation_options.max_bytes;
    state.reference_execution_plan_bytes = retained_plan_bytes();
    state.reference_execution_plan_device_bytes =
        cuda_reference_plan ? scf::hf_cuda_owned_device_bytes(*cuda_reference_plan) : 0;

    auto& diagnostic = state.diagnostic;
    diagnostic.struct_size = sizeof(diagnostic);
    diagnostic.abi_version = GENERATIVEQC_ABI_VERSION;
    diagnostic.reference_energy = reference->energy;
    if (df_mp2_mode) {
      diagnostic.opposite_spin_energy = state.df_mp2.opposite_spin;
      diagnostic.same_spin_energy = state.df_mp2.same_spin;
    }
    diagnostic.reference_residual = reference->commutator_residual;
    diagnostic.minimum_absolute_denominator = state.problem.minimum_absolute_denominator;
    const auto aux_source_capacity = posthf::checked_add(
        correlation_auxiliary ? posthf::source_capacity(*correlation_auxiliary) : 0,
        ref_auxiliary && ref_auxiliary != correlation_auxiliary
            ? posthf::source_capacity(*ref_auxiliary)
            : 0);
    diagnostic.numeric_capacity_bytes = std::max(
        {fitted_reference ? reference_options.reference_memory_budget_bytes : reference_capacity,
         posthf::checked_add(reference->numeric_capacity_bytes, aux_source_capacity),
         source_preparation_peak, provider_phase_peak,
         posthf::checked_add(state.reference_execution_plan_bytes,
                             state.solved.diagnostic.numeric_capacity_bytes)});
    diagnostic.mo_host_staging = cuda ? 1 : 0;
    diagnostic.reference_execution_plan_reused = reference_plan_reused ? 1 : 0;
    diagnostic.reference_execution_plan_owned_device_bytes =
        state.reference_execution_plan_device_bytes;
    diagnostic.correlation_owned_device_bytes = std::max<std::size_t>(
        provider_metrics.owned_device_bytes, state.solved.diagnostic.owned_device_bytes);
    diagnostic.correlation_provider_retained_bytes = state.problem.provider_host_bytes;
    diagnostic.mo_transfer_bytes =
        posthf::checked_add(provider_work.h2d_bytes, provider_work.d2h_bytes);
    diagnostic.host_to_device_ms = provider_metrics.input_ms;
    diagnostic.device_to_host_ms = provider_metrics.output_ms;
    diagnostic.transform_library_ms = provider_metrics.library_ms;
    diagnostic.tensor_kernel_ms = provider_metrics.kernel_ms;
    const auto* equation_hash =
        df_mp2_mode ? state.df_mp2.equation_hash : cc::generated::iteration_equation_hash;
    std::copy_n(equation_hash, std::min<std::size_t>(64, std::strlen(equation_hash)),
                diagnostic.equation_hash);
    diagnostic.ccsd_iterations = state.solved.diagnostic.iterations;
    diagnostic.ccsd_diis_restarts = state.solved.diagnostic.diis_restarts;
    diagnostic.ccsd_correlation_energy = df_mp2_mode ? 0 : state.solved.correlation_energy;
    diagnostic.ccsd_energy_change = state.solved.diagnostic.energy_change;
    diagnostic.ccsd_singles_residual_max = state.solved.diagnostic.r1_max;
    diagnostic.ccsd_doubles_residual_max = state.solved.diagnostic.r2_max;
    diagnostic.ccsd_replay_singles_residual_max = state.solved.diagnostic.replay_r1_max;
    diagnostic.ccsd_replay_doubles_residual_max = state.solved.diagnostic.replay_r2_max;
    diagnostic.ccsd_setup_h2d_bytes = state.solved.diagnostic.setup_h2d_bytes;
    diagnostic.ccsd_scalar_d2h_bytes = state.solved.diagnostic.scalar_d2h_bytes;
    diagnostic.ccsd_amplitude_d2h_bytes = state.solved.diagnostic.amplitude_d2h_bytes;
    diagnostic.ccsd_synchronizations = state.solved.diagnostic.synchronizations;
    auto& performance = state.performance;
    performance.reference_seconds = reference_seconds;
    performance.problem_seconds = problem_seconds;
    performance.provider_seconds = provider_work.provider_seconds;
    performance.source_seconds = provider_work.source_seconds;
    performance.solver_seconds = solver_seconds;
    performance.iteration_seconds = state.solved.diagnostic.iteration_seconds;
    performance.replay_seconds = state.solved.diagnostic.replay_seconds;
    performance.update_seconds = state.solved.diagnostic.update_seconds;
    performance.diis_seconds = state.solved.diagnostic.diis_seconds;
    performance.source_scans = provider_work.source_scans;
    performance.source_reads = provider_work.source_reads;
    performance.source_values = provider_work.source_values;
    performance.transform_fmas = provider_work.transform_fmas;
    performance.transform_stages = provider_work.transform_stages;
    performance.mo_blocks = provider_work.mo_blocks;
    performance.cuda_transform_calls = provider_work.cuda_transform_calls;
    performance.cuda_batch_calls = provider_work.cuda_batch_calls;
    performance.iteration_graph_calls = state.solved.diagnostic.iteration_graph_calls;
    performance.replay_graph_calls = state.solved.diagnostic.replay_graph_calls;
    performance.update_calls = state.solved.diagnostic.update_calls;
    performance.generated_error_checks = state.solved.diagnostic.generated_error_checks;
    performance.diis_gram_calls = state.solved.diagnostic.diis_gram_calls;
    performance.diis_coefficient_calls = state.solved.diagnostic.diis_coefficient_calls;
    performance.diis_combine_calls = state.solved.diagnostic.diis_combine_calls;
    performance.ccsd_fp32_requested = correlation_options.df_mixed_precision;
    performance.ccsd_fp32_executed = state.solved.diagnostic.df_mixed_precision;
    performance.ccsd_fp32_refused = state.solved.diagnostic.df_mixed_precision_refused;
    performance.ccsd_fp32_evaluations = state.solved.diagnostic.df_mixed_evaluations;
    performance.ccsd_fp32_gemm_calls = state.solved.diagnostic.df_fp32_gemm_calls;
    performance.ccsd_fp32_cast_elements = state.solved.diagnostic.df_precision_cast_elements;
    if (cuda) {
      execution.observe_numeric_peak(
          runtime::ExecutionMemorySpace::Device,
          posthf::checked_add(state.reference_execution_plan_device_bytes,
                              state.solved.diagnostic.owned_device_bytes));
    } else {
      execution.observe_numeric_peak(runtime::ExecutionMemorySpace::Host,
                                     static_cast<std::size_t>(diagnostic.numeric_capacity_bytes));
    }
    if (!df_mp2_mode)
      std::copy_n(cc::generated::replay_equation_hash,
                  std::min<std::size_t>(64, std::strlen(cc::generated::replay_equation_hash)),
                  diagnostic.ccsd_replay_equation_hash);
    if (!df_mp2_mode && state.solved.converged()) {
      state.t1_diagnostic =
          cc::compute_restricted_t1_diagnostic(state.problem.nocc, state.solved.t1);
    }

    state.result.energy = state.solved.total_energy;
    state.result.convergence = {
        state.solved.diagnostic.iterations, state.solved.diagnostic.energy_change,
        std::max(state.solved.diagnostic.r1_max, state.solved.diagnostic.r2_max),
        state.solved.converged()};
    if (df_mp2_mode)
      state.result.convergence = {static_cast<unsigned>(state.reference_iterations),
                                  state.reference_energy_change, state.reference_density_rms, true};
    state.result.executed_backend =
        cuda ? GENERATIVEQC_BACKEND_CUDA : GENERATIVEQC_BACKEND_CPU_REFERENCE;
    return state;
  } catch (const std::length_error& error) {
    throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY, error.what());
  } catch (const std::bad_alloc&) {
    throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                      std::string("RCCSD ") + allocation_stage + " allocation failed");
  }
}

class RccsdPrepared final : public PreparedCalculation,
                            public ReferenceSeededCalculation,
                            public ProviderInitializationCloseable {
 public:
  RccsdPrepared(Capabilities capabilities, runtime::ExecutionContext execution, core::System system,
                scf::ScfOptions reference_options, cc::SolverOptions solver_options,
                std::size_t reference_capacity, std::size_t frozen_core)
      : PreparedCalculation(execution.backend(), execution.device_id()),
        capabilities_(capabilities),
        execution_(std::move(execution)),
        system_(std::move(system)),
        reference_options_(reference_options),
        solver_options_(solver_options),
        reference_capacity_(reference_capacity),
        frozen_core_(frozen_core),
        cuda_reference_plan_(reference_options.reference_provider_initialization_owner) {}

  generativeqc_status close_provider_initialization_current(std::string& detail) override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!reference_options_.reference_provider_initialization_owner)
      return GENERATIVEQC_STATUS_SUCCESS;
    const auto report = reference_options_.reference_provider_initialization_owner->close_current();
    if (report.confirmed()) return GENERATIVEQC_STATUS_SUCCESS;
    detail = report.detail.empty() ? "physical reference close unavailable" : report.detail;
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  std::size_t atom_count() const noexcept override { return system_.atoms.size(); }
  const Capabilities& capabilities() const noexcept override { return capabilities_; }
  runtime::ExecutionResourceSnapshot execution_resources() const noexcept override {
    // Execution updates the same tracker under this owner's mutex.
    std::lock_guard<std::mutex> lock(mutex_);
    return execution_.resources();
  }
  std::optional<generativeqc_correlation_diagnostic> correlation_diagnostic() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_;
  }
  std::optional<CcPerformanceDiagnostic> cc_performance_diagnostic() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_performance_;
  }
  std::optional<cc::T1Diagnostic> cc_t1_diagnostic() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_t1_;
  }
  void invalidate_result() override {
    std::lock_guard<std::mutex> lock(mutex_);
    last_.reset();
    last_performance_.reset();
    last_t1_.reset();
  }

  Result execute_seeded_reference(bool compute_forces, const scf::HfWarmState* seed, bool* fallback,
                                  std::optional<scf::HfWarmState>* candidate) override {
    return execute_with_reference_seed(compute_forces, seed, fallback, candidate);
  }

  Result execute_impl(bool compute_forces) override {
    return execute_with_reference_seed(compute_forces, nullptr, nullptr, nullptr);
  }

  void transfer_reference_execution_to(ReferenceSeededCalculation& target) override {
    auto* compatible = dynamic_cast<RccsdPrepared*>(&target);
    if (!compatible) throw std::logic_error("incompatible correlated reference owner");
    if (reference_options_.reference_provider_initialization_owner ||
        compatible->reference_options_.reference_provider_initialization_owner)
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "pending reference cannot transfer to another calculation");
    compatible->cuda_reference_plan_ = std::move(cuda_reference_plan_);
  }

  Result execute_with_reference_seed(bool compute_forces, const scf::HfWarmState* initial_state,
                                     bool* warm_start_fallback,
                                     std::optional<scf::HfWarmState>* retained_warm_state) {
    std::lock_guard<std::mutex> lock(mutex_);
    last_.reset();
    last_performance_.reset();
    last_t1_.reset();
    if (reference_options_.reference_provider_initialization_owner)
      reference_options_.reference_provider_initialization_owner->begin_reference_replay();
    const auto warm_capacity =
        warm_reference::reservation_bytes(system_, initial_state, retained_warm_state != nullptr);
    if (warm_capacity >= solver_options_.max_bytes ||
        reference_capacity_ > solver_options_.max_bytes - warm_capacity)
      throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                        "RCCSD warm state and reference exceed numeric memory budget");
    auto reference_options = reference_options_;
    auto solver_options = solver_options_;
    reference_options.reference_memory_budget_bytes -= warm_capacity;
    solver_options.max_bytes -= warm_capacity;

    if (!execution_.cuda_requested() && !cpu_exact_plan_) {
      const auto backend =
          execution_.cuda_requested() ? scf::FockBackend::Cuda : scf::FockBackend::Cpu;
      auto spec = scf::make_hf_fock_spec(scf::FockSpin::Restricted);
      // RHF and the borrowed MO source consume values. The relaxed CC force
      // contracts derivatives later with its own admitted, final weights.
      spec.derivative_order = 0;
      const auto strategy =
          scf::resolve_fock_build(spec, backend, reference_options.screening_tolerance);
      cpu_exact_plan_ = std::make_unique<scf::PreparedFockPlan>(
          system_, nullptr, strategy, execution_.cuda_requested() ? execution_.device_id() : -1);
    }
    auto state = execute_rccsd_prepared(
        execution_, system_, reference_options, solver_options, reference_capacity_,
        cpu_exact_plan_.get(), initial_state ? &initial_state->density : nullptr,
        warm_start_fallback, &cpu_exact_plan_, nullptr, false, nullptr,
        execution_.cuda_requested() ? cuda_reference_plan_.slot() : nullptr, false, false, nullptr,
        frozen_core_);
    state.external_reservation_bytes = warm_capacity;
    state.diagnostic.numeric_capacity_bytes =
        posthf::checked_add(state.diagnostic.numeric_capacity_bytes, warm_capacity);
    last_ = state.diagnostic;
    last_performance_ = state.performance;
    if (state.solved.status == cc::SolveStatus::NumericalFailure)
      throw MethodError(GENERATIVEQC_STATUS_NUMERICAL_FAILURE, state.solved.reason);

    static_assert(std::is_nothrow_move_constructible_v<Result>);
    const auto retain_reference = [&] {
      if (retained_warm_state && state.reference)
        *retained_warm_state =
            warm_reference::capture(system_, *state.reference, state.reference_energy_change,
                                    state.reference_density_rms, state.reference_iterations);
      if (scf::reclaim_rhf_cuda_reference_plan(cuda_reference_plan_.slot(),
                                               state.reference_interaction_source))
        last_->reference_execution_plan_owned_device_bytes =
            cuda_reference_plan_.owned_device_bytes();
    };

    if (!state.solved.converged() || !compute_forces) {
      if (state.solved.converged()) {
        retain_reference();
        last_t1_ = state.t1_diagnostic;
      }
      return std::move(state.result);
    }
    if (!state.reference)
      throw MethodError(GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                        "RCCSD force owner lost the converged RHF reference");

    // Reuse the same prepared exact interaction owner for the force Hamiltonian.
    // CUDA sources publish raw ERI tiles directly into the existing bounded MO transform.
    std::unique_ptr<posthf::RawSource> force_raw_source;
    std::optional<scf::PreparedFockInteractionSourceView> force_prepared_source;
    const integrals::ElectronInteractionSource* force_source = nullptr;
    if (state.reference_interaction_source) {
      force_source = state.reference_interaction_source.get();
    } else if (cpu_exact_plan_) {
      force_prepared_source.emplace(*cpu_exact_plan_);
      force_source = &*force_prepared_source;
    }

    constexpr std::size_t kCudaDerivativeStageBudget = 64ULL << 20;
    const auto phase_budget =
        posthf::checked_add(state.budget, state.reference_execution_plan_bytes);
    auto force = run_with_rccsd_reference_source(state, [&] {
      return run_with_cuda_reference_budget(
          cuda_reference_plan_.slot(), phase_budget,
          reference_options_.reference_provider_initialization_owner, [&](std::size_t budget) {
            if (!state.reference_interaction_source && !cpu_exact_plan_)
              force_source = force_raw_source.get();
            if (!force_source) {
              force_raw_source = std::make_unique<posthf::RawSource>(system_);
              force_source = force_raw_source.get();
            }
            state.budget = budget;
            state.reference_execution_plan_bytes = cuda_reference_plan_.retained_numeric_bytes();
            state.reference_execution_plan_device_bytes = cuda_reference_plan_.owned_device_bytes();
            state.diagnostic.reference_execution_plan_owned_device_bytes =
                state.reference_execution_plan_device_bytes;
            return execution_.cuda_requested()
                       ? cc::rccsd_force_cuda(system_, *force_source, *state.reference,
                                              state.problem, state.solved, state.eps_o, state.eps_v,
                                              budget, execution_.device_id(),
                                              std::min(budget, kCudaDerivativeStageBudget))
                       : cc::rccsd_force_cpu(system_, *force_source, *state.reference,
                                             state.problem, state.solved, state.eps_o, state.eps_v,
                                             budget);
          });
    });
    auto diagnostic = state.diagnostic;
    if (execution_.cuda_requested()) {
      if (!force.lambda.cuda_actions || !force.lambda.owned_device_bytes)
        throw MethodError(GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                          "RCCSD CUDA force did not execute generated Lambda actions on device");
      if (!force.cuda_response_actions || !force.response_owned_device_bytes)
        throw MethodError(GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                          "RCCSD CUDA force replayed Hamiltonian/orbital response on host");
      execution_.observe_numeric_peak(
          runtime::ExecutionMemorySpace::Device,
          posthf::checked_add(state.reference_execution_plan_device_bytes,
                              force.lambda.owned_device_bytes));
      execution_.observe_numeric_peak(
          runtime::ExecutionMemorySpace::Device,
          posthf::checked_add(state.reference_execution_plan_device_bytes,
                              force.response_owned_device_bytes));
      diagnostic.correlation_owned_device_bytes =
          std::max<std::uint64_t>(diagnostic.correlation_owned_device_bytes,
                                  std::max<std::uint64_t>(force.lambda.owned_device_bytes,
                                                          force.response_owned_device_bytes));
    }
    state.result.forces = std::move(force.forces);
    diagnostic.response_iterations = force.orbital_response.iterations;
    diagnostic.response_restarts = force.orbital_response.restarts;
    diagnostic.response_absolute_residual =
        std::max(force.orbital_response.residual_norm, force.independent_orbital_residual);
    diagnostic.response_relative_residual = force.orbital_response.relative_residual;
    diagnostic.response_workspace_bytes = force.orbital_response.workspace_bytes;
    diagnostic.measured_response_workspace_peak_bytes =
        force.orbital_response.measured_workspace_peak_bytes;
    diagnostic.response_workspace_allocation_count =
        force.orbital_response.workspace_allocation_count;
    const auto force_capacity = posthf::checked_add(
        force.numeric_capacity_bytes, posthf::checked_add(state.external_reservation_bytes,
                                                          state.reference_execution_plan_bytes));
    diagnostic.planned_endpoint_peak_bytes =
        std::max<std::uint64_t>(diagnostic.numeric_capacity_bytes, force_capacity);
    diagnostic.force_provenance_flags = execution_.cuda_requested() ? 0xf : 0x7;
    diagnostic.numeric_capacity_bytes =
        std::max<std::uint64_t>(diagnostic.numeric_capacity_bytes, force_capacity);
    execution_.observe_numeric_peak(runtime::ExecutionMemorySpace::Host, force_capacity);
    execution_.observe_workspace_peak(runtime::ExecutionMemorySpace::Host,
                                      force.orbital_response.workspace_bytes);
    std::copy_n(force.response_operator_hash.c_str(),
                std::min<std::size_t>(64, force.response_operator_hash.size()),
                diagnostic.response_operator_hash);
    last_ = diagnostic;
    force_source = nullptr;
    force_prepared_source.reset();
    force_raw_source.reset();
    retain_reference();
    last_t1_ = state.t1_diagnostic;
    return std::move(state.result);
  }

 private:
  Capabilities capabilities_;
  runtime::ExecutionContext execution_;
  core::System system_;
  scf::ScfOptions reference_options_;
  cc::SolverOptions solver_options_;
  std::size_t reference_capacity_{};
  std::size_t frozen_core_{};
  std::unique_ptr<scf::PreparedFockPlan> cpu_exact_plan_;
  CorrelatedCudaReferencePlan cuda_reference_plan_;
  std::optional<generativeqc_correlation_diagnostic> last_;
  std::optional<CcPerformanceDiagnostic> last_performance_;
  std::optional<cc::T1Diagnostic> last_t1_;
  mutable std::mutex mutex_;
};

}  // namespace

RccsdNativeState run_rccsd_native_state(
    runtime::ExecutionContext& execution, const core::System& system,
    const generativeqc_method_descriptor& descriptor,
    std::unique_ptr<scf::PreparedFockPlan>* prepared_exact_cache,
    const std::vector<double>* initial_density, bool* warm_start_fallback,
    std::size_t external_reservation_bytes, const core::System* correlation_auxiliary,
    bool retain_df_response, const cc::DFContractionQualification& qualification,
    scf::CudaRhfBucketPlan** cuda_reference_plan, std::size_t df_auxiliary_batch_limit,
    bool derived_denominators, bool packed_diis, std::optional<bool> df_mixed_precision,
    double df_mixed_precision_switch_residual, bool df_mp2_mode, bool df_reference,
    core::CorrelationConvergence convergence, const core::System* reference_auxiliary) {
  validate_descriptor(descriptor, execution);
  if (retain_df_response && !correlation_auxiliary)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "DF response retention requires an auxiliary source");
  if ((correlation_auxiliary || reference_auxiliary) && !execution.cuda_requested())
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "native molecular DF-CC source requires CUDA");
  if (reference_auxiliary && !df_reference)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "separate reference auxiliary basis requires full-DF reference");
  const core::System* ref_auxiliary =
      df_reference ? (reference_auxiliary ? reference_auxiliary : correlation_auxiliary) : nullptr;
  scf::cuda_execution::CudaDfSourcePolicy correlation_policy;
#if GENERATIVEQC_HAS_CUDA
  if (execution.cuda_requested() && !df_reference &&
      std::any_of(system.shells.begin(), system.shells.end(),
                  [](const auto& shell) { return shell.angular_momentum > 3; }))
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "CUDA orbital g correlation requires a full-DF reference");
  const auto validate_df_auxiliary = [&](const core::System& aux) {
    // Only the complete closed-shell RI-JK/correlation owner admits h. Other
    // reference models retain their independently qualified auxiliary-g bound.
    if (std::any_of(aux.shells.begin(), aux.shells.end(), [df_reference](const auto& shell) {
          return shell.angular_momentum > (df_reference ? 5U : 4U);
        }))
      throw MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          df_reference ? "CUDA full-DF auxiliary shells beyond h are unsupported"
                       : "CUDA DF correlation auxiliary shells beyond g (l > 4) are unsupported");
    std::string detail;
    if (!scf::cuda_execution::resolve_cuda_df_source_policy(correlation_policy, detail) ||
        !scf::cuda_execution::cuda_df_value_domain(system, aux, correlation_policy, detail))
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, detail);
  };
  if (correlation_auxiliary) validate_df_auxiliary(*correlation_auxiliary);
  if (ref_auxiliary && ref_auxiliary != correlation_auxiliary)
    validate_df_auxiliary(*ref_auxiliary);
#endif
  const auto budget = correlation_budget(descriptor);
  if (external_reservation_bytes >= budget)
    throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                      "RCCSD warm state exhausts correlation memory budget");
  const auto phase_budget = budget - external_reservation_bytes;
  auto solver_options = cc_options(descriptor, phase_budget, convergence);
  solver_options.qualification = qualification;
  solver_options.df_auxiliary_batch_limit = df_auxiliary_batch_limit;
  solver_options.derived_denominators = derived_denominators;
  solver_options.packed_diis = packed_diis;
  const auto nbf = molecule::ao_count(system);
  const auto nocc = static_cast<std::size_t>(system.electron_count / 2);
  const auto frozen_core = static_cast<std::size_t>(descriptor.ccsd_frozen_core);
  if (frozen_core >= nocc)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "RCCSD frozen_core must be strictly less than occupied orbital count");
  const auto nocc_active = nocc - frozen_core;
  solver_options.df_mixed_precision =
      execution.cuda_requested() && correlation_auxiliary &&
      df_mixed_precision.value_or(nbf > nocc &&
                                  cc::default_df_ccsd_mixed_precision(nocc_active, nbf - nocc));
  solver_options.df_mixed_precision_switch_residual = df_mixed_precision_switch_residual;
  // Retaining DF response inputs changes source lifetime, not the CC equations.
  // Every observed state and the independent final physical replay stay fresh.
  solver_options.diis_input_residual = execution.cuda_requested() && correlation_auxiliary;
  // The fresh expanded replay consumes final amplitudes, not retained adjoint
  // intermediates. Optional batching preserves ordered Q checks and admission.
  solver_options.df_replay_auxiliary_batch = execution.cuda_requested() && correlation_auxiliary;
  auto reference = reference_options(descriptor, phase_budget, convergence);
  const auto auxiliary_reference_bytes = posthf::checked_add(
      correlation_auxiliary ? posthf::source_capacity(*correlation_auxiliary) : 0,
      ref_auxiliary && ref_auxiliary != correlation_auxiliary
          ? posthf::source_capacity(*ref_auxiliary)
          : 0);
  if (auxiliary_reference_bytes >= phase_budget)
    throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                      "DF auxiliary basis exhausts the reference budget");
  reference.reference_memory_budget_bytes -= auxiliary_reference_bytes;
  const auto reference_capacity = posthf::checked_add(
      auxiliary_reference_bytes,
      posthf::rhf_reference_capacity(system, reference.diis_history,
                                     execution.backend() == GENERATIVEQC_BACKEND_CPU_REFERENCE));
  if (reference_capacity > phase_budget)
    throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                      "RCCSD bounded RHF reference exceeds correlation memory budget");
  scf::PreparedFockPlan* prepared_exact = nullptr;
  if (prepared_exact_cache) {
    if (!execution.cuda_requested() && !*prepared_exact_cache) {
      const auto backend =
          execution.cuda_requested() ? scf::FockBackend::Cuda : scf::FockBackend::Cpu;
      auto spec = scf::make_hf_fock_spec(scf::FockSpin::Restricted);
      // Match the value-only reference/source consumer; no coordinate-major
      // derivative tensor is needed or read during energy preparation.
      spec.derivative_order = 0;
      const auto strategy = scf::resolve_fock_build(spec, backend, reference.screening_tolerance);
      *prepared_exact_cache = std::make_unique<scf::PreparedFockPlan>(
          system, nullptr, strategy, execution.cuda_requested() ? execution.device_id() : -1);
    }
    prepared_exact = prepared_exact_cache->get();
  }
  auto state = execute_rccsd_prepared(
      execution, system, reference, solver_options, reference_capacity, prepared_exact,
      initial_density, warm_start_fallback, prepared_exact_cache, correlation_auxiliary,
      retain_df_response, correlation_auxiliary ? &correlation_policy : nullptr,
      cuda_reference_plan, df_mp2_mode, df_reference, ref_auxiliary, frozen_core);
  state.external_reservation_bytes = external_reservation_bytes;
  state.diagnostic.numeric_capacity_bytes =
      posthf::checked_add(state.diagnostic.numeric_capacity_bytes, external_reservation_bytes);
  return state;
}

generativeqc_status validate_rccsd_system(generativeqc_method, const core::System& system,
                                          std::string& detail) {
  constexpr unsigned maximum_angular = 4U;
  if (std::any_of(system.shells.begin(), system.shells.end(), [maximum_angular](const auto& shell) {
        return shell.angular_momentum > maximum_angular;
      })) {
    detail = "RCCSD orbital metadata exceeds the method's reference-specific angular domain";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  if (system.multiplicity != 1 || system.electron_count <= 0 || system.electron_count % 2) {
    detail = "RCCSD supports real closed-shell RHF references only";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  if (static_cast<std::size_t>(system.electron_count / 2) >= molecule::ao_count(system)) {
    detail = "RCCSD requires a nonempty virtual orbital space";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}

namespace {
std::unique_ptr<PreparedCalculation> prepare_rccsd_calculation_impl(
    const Capabilities& capabilities, core::ContextState& context, const core::System& system,
    const generativeqc_method_descriptor& descriptor,
    std::optional<scf::ProviderInitializationIntent> pending) {
  if (pending) require_provider_initialization_intent_scope(context, system, descriptor);
  runtime::ExecutionContext execution(context);
  validate_descriptor(descriptor, execution);
  const auto budget = correlation_budget(descriptor);
  const auto convergence = correlation_convergence(descriptor);
  auto solver_options = cc_options(descriptor, budget, convergence);
  auto reference = reference_options(descriptor, budget, convergence);
  reference.reference_provider_initialization_intent = pending;
#if GENERATIVEQC_HAS_CUDA
  if (pending)
    reference.reference_provider_initialization_owner =
        scf::make_pending_reference_provider_owner(*pending, context.device_id, budget, budget);
#else
  if (pending) throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "CUDA RCCSD is not compiled");
#endif
  const auto reference_capacity = posthf::rhf_reference_capacity(
      system, reference.diis_history, execution.backend() == GENERATIVEQC_BACKEND_CPU_REFERENCE);
  if (reference_capacity > budget)
    throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                      "RCCSD bounded RHF reference exceeds correlation memory budget");
  const auto nocc = static_cast<std::size_t>(system.electron_count / 2);
  const auto frozen_core = static_cast<std::size_t>(descriptor.ccsd_frozen_core);
  if (frozen_core >= nocc)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "RCCSD frozen_core must be strictly less than occupied orbital count");
  return std::make_unique<RccsdPrepared>(capabilities, std::move(execution), system, reference,
                                         solver_options, reference_capacity, frozen_core);
}

}  // namespace

std::unique_ptr<PreparedCalculation> prepare_rccsd_calculation(
    const Capabilities& caps, core::ContextState& context, const core::System& system,
    const generativeqc_method_descriptor& descriptor, const core::System*) {
  return prepare_rccsd_calculation_impl(caps, context, system, descriptor, {});
}

void prepare_rccsd_calculation_with_provider_initialization_intent_into(
    const Capabilities& caps, core::ContextState& context, const core::System& system,
    const generativeqc_method_descriptor& descriptor, const core::System*,
    scf::ProviderInitializationIntent pending, std::unique_ptr<PreparedCalculation>& destination) {
  if (destination) throw std::invalid_argument("pending RCCSD destination is already occupied");
  destination = prepare_rccsd_calculation_impl(caps, context, system, descriptor, pending);
}

std::unique_ptr<PreparedBatch> prepare_rccsd_batch(const Capabilities& capabilities,
                                                   core::ContextState& context,
                                                   std::vector<core::System> systems,
                                                   const generativeqc_method_descriptor& descriptor,
                                                   generativeqc_batch_flags flags,
                                                   const core::System*) {
  constexpr auto supported_flags =
      static_cast<generativeqc_batch_flags>(GENERATIVEQC_BATCH_ENABLE_WARM_STARTS);
  if ((flags & ~supported_flags) != 0)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "RCCSD prepared batches support the warm-start compatibility flag only; "
                      "shell/eigensolver profiling is unavailable");
  // The generic Python/C++ batch API enables its warm-start compatibility bit
  // by default.  RCCSD accepts that ABI contract but deliberately starts every
  // solve from the deterministic MP2-like amplitudes: dimensions alone do not
  // establish orbital compatibility, so geometry changes never reuse T1/T2.
  if (systems.empty())
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "RCCSD batch is empty");
  const auto nbf = molecule::ao_count(systems.front());
  const auto nocc = static_cast<std::size_t>(systems.front().electron_count / 2);
  for (const auto& system : systems) {
    if (molecule::ao_count(system) != nbf ||
        static_cast<std::size_t>(system.electron_count / 2) != nocc)
      throw MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "RCCSD prepared batch requires one homogeneous (nocc,nvir) shape; split ragged groups");
  }
  return prepare_correlated_batch(capabilities, context, std::move(systems), descriptor,
                                  (flags & GENERATIVEQC_BATCH_ENABLE_WARM_STARTS) != 0,
                                  prepare_rccsd_calculation, "RCCSD", GENERATIVEQC_METHOD_RHF,
                                  false, true);
}

}  // namespace generativeqc::methods::detail
