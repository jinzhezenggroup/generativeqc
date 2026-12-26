#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "cc/phase_observation.hpp"
#include "integrals/electron_interaction_source.hpp"
#include "methods/df_ccsdt_force.hpp"
#include "methods/df_ccsdt_retry_policy.hpp"
#include "molecule/basis.hpp"
#include "molecule/nuclear_gradient.hpp"
#include "posthf/capacity.hpp"
#include "runtime/cuda_resources.cuh"
#include "runtime/df_progress_trace.hpp"
#include "runtime/execution_context.hpp"
#include "scf/cuda_df_nuclear_sink.hpp"

namespace generativeqc::methods::detail {
namespace {
using posthf::checked_add;
using posthf::checked_mul;
using Clock = std::chrono::steady_clock;
std::size_t bytes(std::size_t n) { return checked_mul(n, sizeof(double)); }
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}
std::size_t capacity(std::initializer_list<const std::vector<double>*> arrays) {
  std::size_t count = 0;
  for (const auto* a : arrays) count = checked_add(count, a->capacity());
  return bytes(count);
}
void add(std::vector<double>& target, const std::vector<double>& source) {
  if (target.size() != source.size()) throw std::invalid_argument("DF force source shape mismatch");
  for (std::size_t i = 0; i < target.size(); ++i) target[i] += source[i];
}
std::size_t difference(std::size_t total, std::size_t included) {
  if (included > total)
    throw std::logic_error("DF force phase accounting overlap exceeds live state");
  return total - included;
}
std::size_t primal_host_bytes(const RccsdNativeState& state) {
  return checked_add(cc::problem_host_bytes(state.problem),
                     capacity({&state.solved.t1, &state.solved.t2, &state.eps_o, &state.eps_v}));
}
void append_numeric_identity(std::uint64_t& identity, std::span<const double> values) {
  identity = (identity ^ values.size()) * 1099511628211ULL;
  for (const double value : values)
    identity = (identity ^ std::bit_cast<std::uint64_t>(value)) * 1099511628211ULL;
}
std::uint64_t numeric_identity(std::initializer_list<std::span<const double>> blocks) {
  // A diagnostic bit-pattern census, not a cache key or a second scientific map.
  auto identity = std::uint64_t{14695981039346656037ULL};
  for (const auto values : blocks) append_numeric_identity(identity, values);
  return identity;
}
std::uint64_t primal_identity(const RccsdNativeState& state) {
  return numeric_identity({state.problem.df_bov, state.problem.df_bvv, state.problem.ovoo,
                           state.problem.ovov, state.problem.fov, state.solved.t1, state.solved.t2,
                           state.eps_o, state.eps_v});
}
void record_fingerprints(DFGapResponseFingerprints& diagnostic, std::size_t first,
                         std::initializer_list<std::span<const double>> blocks) {
  // Read only completed host boundaries; never add a transfer or retain arrays.
  const auto started = Clock::now();
  auto index = first;
  for (const auto values : blocks) {
    diagnostic.identities.at(index) = numeric_identity({values});
    diagnostic.elements.at(index++) = values.size();
    diagnostic.value_reads = checked_add(diagnostic.value_reads, values.size());
  }
  diagnostic.seconds += elapsed(started);
}

void publish_force_diagnostic(DFCCSDTResult& result) {
  auto& diagnostic = result.correlation;
  const auto& response = result.orbital.orbital_response;
  diagnostic.response_iterations = response.iterations;
  diagnostic.response_restarts = response.restarts;
  diagnostic.response_absolute_residual =
      std::max(response.residual_norm, result.orbital.orbital_residual);
  diagnostic.response_relative_residual = response.relative_residual;
  diagnostic.response_workspace_bytes = response.workspace_bytes;
  diagnostic.measured_response_workspace_peak_bytes = response.measured_workspace_peak_bytes;
  diagnostic.response_workspace_allocation_count = response.workspace_allocation_count;
  diagnostic.numeric_capacity_bytes = result.numeric_capacity_bytes;
  diagnostic.planned_endpoint_peak_bytes = result.numeric_capacity_bytes;
  // Complete admission includes every force phase. It is not an observed
  // endpoint allocation peak or a derivative-only workspace measurement.
  // The internal fixed-frame audit mode is not a converged orbital response;
  // conversely, a qualified initial-residual solve may take zero iterations.
  diagnostic.force_provenance_flags = response.converged() ? 0xf : 0xe;
  std::fill_n(diagnostic.response_operator_hash, sizeof(diagnostic.response_operator_hash), '\0');
  std::copy_n(
      result.orbital.operator_hash.c_str(),
      std::min(sizeof(diagnostic.response_operator_hash) - 1, result.orbital.operator_hash.size()),
      diagnostic.response_operator_hash);
}

generativeqc_correlation_diagnostic mp2_diagnostic(
    const generativeqc_correlation_diagnostic& reference, const cc::DFMP2Result& mp2) {
  // CC convergence and triples fields must never leak into a successful MP2
  // companion merely because it borrows a converged CC source owner.
  generativeqc_correlation_diagnostic diagnostic{};
  diagnostic.struct_size = sizeof(diagnostic);
  diagnostic.abi_version = GENERATIVEQC_ABI_VERSION;
  diagnostic.reference_energy = reference.reference_energy;
  diagnostic.reference_residual = reference.reference_residual;
  diagnostic.opposite_spin_energy = mp2.opposite_spin;
  diagnostic.same_spin_energy = mp2.same_spin;
  diagnostic.minimum_absolute_denominator = mp2.minimum_absolute_denominator;
  diagnostic.numeric_capacity_bytes =
      std::max<std::uint64_t>(reference.numeric_capacity_bytes, mp2.numeric_capacity_bytes);
  diagnostic.mo_host_staging = 1;
  const std::string_view hash(mp2.equation_hash);
  std::copy_n(hash.begin(), std::min<std::size_t>(64, hash.size()), diagnostic.equation_hash);
  return diagnostic;
}
}  // namespace

static DFCCSDTResult run_df_ccsdt_native_attempt(
    runtime::ExecutionContext& execution, const core::System& system, const core::System& auxiliary,
    const generativeqc_method_descriptor& descriptor, bool forces, bool with_triples,
    bool df_auxiliary_reduction, const cc::DFContractionQualification& qualification,
    std::size_t lambda_batch_limit, std::size_t ccsd_batch_limit,
    const hf::RHFFrameResponseOptions& frame_options, bool derived_denominators, bool packed_diis,
    bool parallel_gap_reduction, bool request_triples_gap_cotangents,
    RccsdNativeState* replay_state = nullptr, std::size_t retained_host_bytes = 0,
    std::size_t retained_df_source_bytes = 0, DFGapResponseFingerprints* fingerprints = nullptr,
    DFPhysicalResponseComparison* physical_replay = nullptr,
    bool fused_triples_scalar_response = true, runtime::PrecisionDirective admitted_triples_w = {},
    std::size_t lambda_true_residual_interval = 1, bool lambda_core_reuse = true,
    DFCCSDTReferenceExperiment* reference_experiment = nullptr,
    bool lambda_serial_scratch_reuse = true,
    std::optional<bool> ccsd_mixed_precision = std::nullopt, bool lambda_mixed_precision = false,
    bool lambda_resident_krylov = false,
    double ccsd_mixed_switch_residual = cc::SolverOptions{}.df_mixed_precision_switch_residual,
    DFCorrelationDemand demand = {}, core::CorrelationConvergence convergence = {},
    const core::System* correlation_auxiliary = nullptr) {
  const auto started = Clock::now();
  cc::phase_observation::Scope observed_endpoint(cc::phase_observation::Site::endpoint_inclusive);
  if (!lambda_true_residual_interval)
    throw std::invalid_argument("Lambda true residual interval must be positive");
  runtime::df_progress::Scope trace(replay_state ? "df_ccsdt_response_replay" : "df_ccsdt_native");
  using Trace = runtime::df_progress::Scope;
  if (trace.enabled())
    Trace::label("phase", replay_state ? "same_primal_response" : "cold_rhf_df_ccsd");
  if (!execution.cuda_requested()) throw std::invalid_argument("DF force endpoint requires CUDA");
  const core::System& corr_auxiliary = correlation_auxiliary ? *correlation_auxiliary : auxiliary;
  const bool dual_auxiliary =
      correlation_auxiliary != nullptr && correlation_auxiliary != &auxiliary;
  if (dual_auxiliary && !demand.df_reference && !replay_state)
    throw std::invalid_argument("DF force dual auxiliary basis requires full-DF reference");
  // All sources are normalized views of the same immutable nuclear geometry.
  const auto check_geometry = [&](const core::System& candidate) {
    if (system.atoms.size() != candidate.atoms.size())
      throw std::invalid_argument("DF force auxiliary geometry differs from orbital system");
    for (std::size_t a = 0; a < system.atoms.size(); ++a)
      if (system.atoms[a].position != candidate.atoms[a].position ||
          system.atoms[a].atomic_number != candidate.atoms[a].atomic_number)
        throw std::invalid_argument("DF force auxiliary geometry differs from orbital system");
  };
  check_geometry(auxiliary);
  if (dual_auxiliary) check_geometry(corr_auxiliary);
  const auto recycle_bytes = frame_options.recycling ? frame_options.recycling->storage_bytes() : 0;
  const auto* reference_seed =
      reference_experiment ? reference_experiment->initial_density : nullptr;
  const auto seed_bytes =
      reference_seed ? checked_mul(reference_seed->capacity(), sizeof(double)) : 0;
  // A caller-owned recycled subspace is live during RHF/CC as well. Reserve it
  // in every phase, then let the response owner rebind/release it explicitly.
  // In dual-aux full-DF mode, auxiliary (JKFIT) feeds RI-JK SCF and orbital
  // response, while corr_auxiliary (RIFIT) feeds the correlated source and its
  // three-center/metric nuclear pullback.
  auto state = replay_state
                   ? std::move(*replay_state)
                   : run_rccsd_native_state(
                         execution, system, descriptor, nullptr, reference_seed,
                         reference_experiment ? &reference_experiment->seed_fallback : nullptr,
                         df_retry::attempt_reservation(
                             seed_bytes, recycle_bytes,
                             physical_replay ? physical_replay->output_bytes : 0, checked_add),
                         &corr_auxiliary, forces, qualification, nullptr, ccsd_batch_limit,
                         derived_denominators, packed_diis, ccsd_mixed_precision,
                         ccsd_mixed_switch_residual, demand.mp2, demand.df_reference, convergence,
                         demand.df_reference ? &auxiliary : nullptr);
  if (retained_host_bytes >= state.budget)
    throw std::length_error("DF correlation retained caller state exhausts complete budget");
  if (demand.mp2 && !state.df_mp2_mode) {
    // The companion borrows the original whitened factors and spectrum. CC
    // amplitudes and four-index core blocks are dead, not MP2 prerequisites.
    state.solved = {};
    for (auto* values : {&state.problem.ovov, &state.problem.ovvo, &state.problem.oovv,
                         &state.problem.ovoo, &state.problem.oooo, &state.problem.d1,
                         &state.problem.d2, &state.problem.initial_t1, &state.problem.initial_t2})
      std::vector<double>().swap(*values);
    state.df_mp2 = cc::evaluate_df_mp2_cuda(
        state.problem.nocc, state.problem.nvir, state.problem.naux, state.problem.df_bov,
        state.eps_o, state.eps_v, state.problem.df_source_identity, forces,
        state.budget - retained_host_bytes, execution.device_id(),
        checked_add(state.problem.reference_retained_bytes,
                    checked_add(cc::problem_host_bytes(state.problem),
                                capacity({&state.eps_o, &state.eps_v}))),
        descriptor.mp2_denominator_threshold ? descriptor.mp2_denominator_threshold : 1e-10);
    state.df_mp2_mode = true;
    state.solved.status = cc::SolveStatus::Converged;
    state.solved.correlation_energy = state.df_mp2.opposite_spin + state.df_mp2.same_spin;
    state.solved.total_energy = state.reference->energy + state.solved.correlation_energy;
    state.result.energy = state.solved.total_energy;
    state.diagnostic = mp2_diagnostic(state.diagnostic, state.df_mp2);
  }
  if (!state.solved.converged()) throw std::runtime_error("DF force CCSD did not converge");
  if (reference_experiment) {
    reference_experiment->reference = state.reference;
    reference_experiment->work = state.reference_work;
  }
  DFCCSDTResult result;
  result.reference_energy = state.reference->energy;
  result.reference_energy_change = state.reference_energy_change;
  result.reference_density_rms = state.reference_density_rms;
  result.reference_iterations = state.reference_iterations;
  result.correlation_energy = state.solved.correlation_energy;
  result.energy = state.solved.total_energy;
  result.primal = state.performance;
  result.solver = state.solved.diagnostic;
  result.method_result = state.result;
  result.correlation = state.diagnostic;
  if (!demand.mp2) result.t1_diagnostic = state.t1_diagnostic;
  const auto reserved_bytes = state.external_reservation_bytes;
  const auto external_bytes = checked_add(reserved_bytes, retained_host_bytes);
  if (reserved_bytes < recycle_bytes || retained_host_bytes >= state.budget)
    throw std::length_error("DF force retained caller state exhausts complete budget");
  result.numeric_capacity_bytes =
      difference(state.diagnostic.numeric_capacity_bytes, reserved_bytes);
  const auto budget = state.budget - retained_host_bytes;
  const auto device = execution.device_id();
  auto& p = state.problem;
  const auto o = p.nocc, v = p.nvir, q = p.naux;
  const auto o_full = state.reference->nocc, n_full = state.reference->nbf;
  const auto n_frz = o_full - o;
  const auto n = n_full, nn = checked_mul(n_full, n_full);
  const auto coords = checked_mul(system.atoms.size(), 3);
  auto base = checked_add(
      p.reference_retained_bytes,
      checked_add(cc::problem_host_bytes(p), capacity({&state.solved.t1, &state.solved.t2})));
  const auto mp2_response_bytes =
      capacity({&state.df_mp2.factors.boo, &state.df_mp2.factors.bov, &state.df_mp2.factors.bvv,
                &state.df_mp2.eps_o, &state.df_mp2.eps_v, &state.df_mp2.foo, &state.df_mp2.fvv});
  base = checked_add(base, mp2_response_bytes);
  if (trace.enabled()) {
    Trace::label("reference_integral_model", state.df_reference ? "ri-jk" : "four-center");
    Trace::number("df_source_identity", p.df_source_identity);
    Trace::number("df_source_builds", replay_state ? 0 : 1);
  }
  if (trace.enabled() && demand.mp2) {
    Trace::number("df_mp2_reference_reused", replay_state ? 1 : 0);
    Trace::number("df_mp2_source_reused", replay_state ? 1 : 0);
    Trace::number("df_mp2_source_identity", p.df_source_identity);
  }
  if (replay_state)
    result.numeric_capacity_bytes = std::max(base, state.df_mp2.numeric_capacity_bytes);
  const auto borrowed = bytes(p.df_bov.size() + p.df_bvv.size() + p.ovoo.size() + p.ovov.size() +
                              p.fov.size() + state.solved.t1.size() + state.solved.t2.size() +
                              state.eps_o.size() + state.eps_v.size());
  cc::triples::DFCudaResponseResult t;
  std::size_t tbytes = 0, fbytes = 0;
  auto phase = Clock::now();
  if (trace.enabled()) Trace::label("phase", "triples");
  const double triples_threshold =
      descriptor.ccsd_denominator_threshold ? descriptor.ccsd_denominator_threshold : 1e-10;
  if (with_triples) {
    if (forces) {
      auto response = cc::triples::pullback_and_fock_df_cuda(
          o, v, q, p.df_bov.data(), p.df_bvv.data(), p.ovoo.data(), p.ovov.data(), p.fov.data(),
          state.solved.t1.data(), state.solved.t2.data(), state.eps_o.data(), state.eps_v.data(),
          triples_threshold, budget, device, difference(base, borrowed), 0, 3,
          parallel_gap_reduction, request_triples_gap_cotangents, fused_triples_scalar_response,
          admitted_triples_w);
      t = std::move(response.pullback);
      result.triples_fock = std::move(response.fock);
      result.triples = t.diagnostic;
      result.triples_gap = t.gap;
      result.triples_scalar_fusion = t.scalar_fusion;
      result.numeric_capacity_bytes =
          std::max({result.numeric_capacity_bytes, t.numeric_capacity_bytes,
                    result.triples_fock.numeric_capacity_bytes});
      tbytes =
          capacity({&t.bov, &t.bvv, &t.ovoo, &t.ovov, &t.fov, &t.t1, &t.t2, &t.eps_o, &t.eps_v});
      fbytes = capacity({&result.triples_fock.foo, &result.triples_fock.fvv});
      if (fingerprints)
        record_fingerprints(*fingerprints, 0,
                            {t.bov, t.bvv, t.ovoo, t.ovov, t.fov, t.t1, t.t2,
                             result.triples_fock.foo, result.triples_fock.fvv});
    } else {
      result.triples = cc::triples::evaluate_df_cuda(
          o, v, q, p.df_bov.data(), p.df_bvv.data(), p.ovoo.data(), p.ovov.data(), p.fov.data(),
          state.solved.t1.data(), state.solved.t2.data(), state.eps_o.data(), state.eps_v.data(),
          triples_threshold, difference(budget, base), device, 3, admitted_triples_w);
      result.numeric_capacity_bytes = std::max(result.numeric_capacity_bytes,
                                               checked_add(base, result.triples.workspace_bytes));
    }
    result.triples_energy = result.triples.energy;
    result.energy += result.triples_energy;
  }
  result.triples_seconds = elapsed(phase);
  result.method_result.energy = result.energy;
  result.correlation.numeric_capacity_bytes = result.numeric_capacity_bytes;
  result.correlation.ccsd_t_triples_energy = result.triples_energy;
  result.correlation.ccsd_t_virtual_triples = result.triples.virtual_triples;
  result.correlation.ccsd_t_workspace_bytes = result.triples.workspace_bytes;
  if (with_triples)
    result.correlation.minimum_absolute_denominator =
        std::min(result.correlation.minimum_absolute_denominator,
                 result.triples.minimum_absolute_denominator);
  if (!forces) {
    if (demand.companions & kHfComponent) {
      Result::Companion component;
      component.energy = result.reference_energy;
      result.method_result.hf_component = std::move(component);
    }
    if (demand.companions & kMp2Component) {
      const auto companion = cc::evaluate_df_mp2_cuda(
          o, v, q, p.df_bov, state.eps_o, state.eps_v, p.df_source_identity, false, budget, device,
          checked_add(base, capacity({&state.eps_o, &state.eps_v})),
          descriptor.mp2_denominator_threshold ? descriptor.mp2_denominator_threshold : 1e-10);
      Result::Companion component;
      component.energy = result.reference_energy + companion.opposite_spin + companion.same_spin;
      component.correlation = mp2_diagnostic(result.correlation, companion);
      result.method_result.mp2_component = std::move(component);
      result.numeric_capacity_bytes =
          std::max(result.numeric_capacity_bytes, companion.numeric_capacity_bytes);
    }
    result.numeric_capacity_bytes = checked_add(result.numeric_capacity_bytes, external_bytes);
    // The public diagnostic includes the caller-owned reservation restored at
    // this boundary, just like the complete native endpoint allowance.
    result.correlation.numeric_capacity_bytes = result.numeric_capacity_bytes;
    result.total_seconds = elapsed(started);
    return result;
  }
  if (!state.df_source.response_state || state.df_source.source_identity != p.df_source_identity)
    throw std::logic_error("DF force lost its original molecular source/frame");
  phase = Clock::now();
  std::vector<double> bar_f, bar_c;
  cc::DFFactorResponseResult factors;
  if (demand.mp2) {
    const auto frame_peak = checked_add(base, bytes(checked_mul(2, nn)));
    if (frame_peak > budget)
      throw std::length_error("DF-MP2 frame exceeds complete numeric budget");
    bar_f.assign(nn, 0.0);
    bar_c.resize(nn);
    for (std::size_t occupied = 0; occupied < o; ++occupied)
      for (std::size_t partner = 0; partner < o; ++partner)
        bar_f[(n_frz + occupied) * n + (n_frz + partner)] =
            state.df_mp2.foo[occupied * o + partner];
    for (std::size_t virtual_orbital = 0; virtual_orbital < v; ++virtual_orbital)
      for (std::size_t partner = 0; partner < v; ++partner)
        bar_f[(o_full + virtual_orbital) * n + o_full + partner] =
            state.df_mp2.fvv[virtual_orbital * v + partner];
    factors = std::move(state.df_mp2.factors);
    std::vector<double>().swap(state.df_mp2.eps_o);
    std::vector<double>().swap(state.df_mp2.eps_v);
    std::vector<double>().swap(state.df_mp2.foo);
    std::vector<double>().swap(state.df_mp2.fvv);
    base = difference(base, mp2_response_bytes);
    result.numeric_capacity_bytes = std::max(result.numeric_capacity_bytes, frame_peak);
  } else {
    if (trace.enabled()) Trace::label("phase", "corrected_lambda");
    cc::LambdaOptions lambda_options;
    lambda_options.cuda_resident_krylov = lambda_resident_krylov;
    lambda_options.serial_scratch_reuse = lambda_serial_scratch_reuse;
    lambda_options.df_auxiliary_reduction = df_auxiliary_reduction;
    lambda_options.qualification = qualification;
    lambda_options.df_core_reuse = lambda_core_reuse;
    lambda_options.df_mixed_precision = lambda_mixed_precision;
    // Record the actual executing owner's request, including resource refusal.
    result.primal.lambda_fp32_requested = lambda_mixed_precision;
    lambda_options.df_auxiliary_batch_limit = lambda_batch_limit;
    lambda_options.convergence = state.convergence;
    lambda_options.cc_tolerance = state.convergence.cc_residual();
    lambda_options.lambda_tolerance = state.convergence.lambda_residual();
    const auto lambda_external = checked_add(tbytes, fbytes);
    lambda_options.max_bytes = difference(budget, lambda_external);
    lambda_options.gmres.max_workspace_bytes = lambda_options.max_bytes;
    lambda_options.gmres.absolute_tolerance = state.convergence.response_solve();
    // Acceptance still uses a freshly evaluated FP64 residual and the separate
    // independent equation. Only redundant intermediate operator replays change.
    lambda_options.gmres.true_residual_every = lambda_true_residual_interval;
    auto parameters = with_triples ? cc::solve_lambda_parameter_response_cuda_with_energy_source(
                                         p, state.solved, t.t1, t.t2, device, lambda_options)
                                   : cc::solve_lambda_parameter_response_cuda(
                                         p, state.solved, device, lambda_options);
    if (!parameters.lambda.converged())
      throw std::runtime_error("DF force corrected Lambda did not converge");
    result.lambda = parameters.lambda.diagnostic;
    result.numeric_capacity_bytes =
        std::max(result.numeric_capacity_bytes,
                 checked_add(lambda_external, result.lambda.numeric_capacity_bytes));
    if (fingerprints)
      record_fingerprints(*fingerprints, 9, {parameters.lambda.lambda1, parameters.lambda.lambda2});
    if (with_triples) {
      add(parameters.foo, result.triples_fock.foo);
      add(parameters.fvv, result.triples_fock.fvv);
      add(parameters.fov, t.fov);
      add(parameters.ovov, t.ovov);
      add(parameters.ovoo, t.ovoo);
      add(parameters.df_bov, t.bov);
      add(parameters.df_bvv, t.bvv);
      // Full Fock matrices replace epsilon sources; never add t.eps_o/v.
      t = {};
      std::vector<double>().swap(result.triples_fock.foo);
      std::vector<double>().swap(result.triples_fock.fvv);
    }
    if (fingerprints)
      record_fingerprints(*fingerprints, 11,
                          {parameters.foo, parameters.fov, parameters.fvv, parameters.ovov,
                           parameters.ovvo, parameters.oovv, parameters.ovoo, parameters.oooo,
                           parameters.df_bov, parameters.df_bvv});
    // Lambda vectors are no longer needed once their parameter VJPs are detached.
    parameters.lambda = {};
    result.lambda_seconds = elapsed(phase);
    phase = Clock::now();
    if (trace.enabled()) Trace::label("phase", "factor_and_nuclear_source");
    const auto parameter_bytes =
        capacity({&parameters.foo, &parameters.fov, &parameters.fvv, &parameters.ovov,
                  &parameters.ovvo, &parameters.oovv, &parameters.ovoo, &parameters.oooo,
                  &parameters.df_bov, &parameters.df_bvv});
    const auto frame_phase =
        checked_add(base, checked_add(parameter_bytes, bytes(checked_mul(2, nn))));
    if (frame_phase > budget)
      throw std::length_error("DF force frame buffers exceed complete numeric budget");
    bar_f.assign(nn, 0.0);
    bar_c.resize(nn);
    for (std::size_t i = 0; i < o; ++i) {
      for (std::size_t j = 0; j < o; ++j)
        bar_f[(n_frz + i) * n + (n_frz + j)] = parameters.foo[i * o + j];
      for (std::size_t a = 0; a < v; ++a)
        bar_f[(n_frz + i) * n + o_full + a] = parameters.fov[i * v + a];
    }
    for (std::size_t a = 0; a < v; ++a)
      for (std::size_t b = 0; b < v; ++b)
        bar_f[(o_full + a) * n + o_full + b] = parameters.fvv[a * v + b];
    auto live = checked_add(base, checked_add(parameter_bytes, capacity({&bar_f, &bar_c})));
    const cc::DFFactorResponseView view{p.df_boo,
                                        p.df_bov,
                                        p.df_bvv,
                                        parameters.ovov,
                                        parameters.ovvo,
                                        parameters.oovv,
                                        parameters.ovoo,
                                        parameters.oooo,
                                        parameters.df_bov,
                                        parameters.df_bvv,
                                        p.df_source_identity};
    std::size_t factor_inputs = 0;
    for (auto span : {view.boo, view.bov, view.bvv, view.bar_ovov, view.bar_ovvo, view.bar_oovv,
                      view.bar_ovoo, view.bar_oooo, view.bar_bov, view.bar_bvv})
      factor_inputs = checked_add(factor_inputs, span.size_bytes());
    factors = cc::pullback_df_factors_cuda(o, v, q, view, budget, device,
                                           difference(live, factor_inputs));
    result.numeric_capacity_bytes =
        std::max(result.numeric_capacity_bytes, factors.numeric_capacity_bytes);
    if (fingerprints)
      record_fingerprints(*fingerprints, 21, {factors.boo, factors.bov, factors.bvv, bar_f});
    parameters = {};
  }
  if (physical_replay) {
    physical_replay->nocc = o;
    physical_replay->nvir = v;
    physical_replay->naux = q;
    physical_replay->source_identity = p.df_source_identity;
    const auto& reference = *state.reference;
    physical_replay->reference_identity =
        numeric_identity({reference.overlap, reference.hcore, reference.fock,
                          reference.coefficients, reference.orbital_energies, reference.density});
    physical_replay->factor_seed_identity =
        numeric_identity({factors.boo, factors.bov, factors.bvv});
  }
  std::vector<double> correlation_gradient;
  const auto physical_cases = physical_replay ? physical_replay->cases.size() : 1;
  for (std::size_t index = 0; index < physical_cases; ++index) {
    const auto source_started = Clock::now();
    auto* snapshot = physical_replay ? &physical_replay->cases[index] : nullptr;
    // One row/metric buffer, never the complete three-center weight tensor.
    // Reserve both the old gradient and the newly returned sink gradient.
    const auto weight_buffer_values = snapshot ? std::max(checked_mul(n, q), checked_mul(q, q)) : 0;
    const auto census_bytes =
        checked_add(bytes(weight_buffer_values), capacity({&correlation_gradient}));
    const auto outer = checked_add(
        base, checked_add(capacity({&bar_f, &bar_c, &factors.boo, &factors.bov, &factors.bvv}),
                          checked_add(bytes(coords), census_bytes)));
    if (outer >= budget)
      throw std::length_error("DF physical response diagnostic exceeds complete numeric budget");
    std::vector<double> weight_buffer(weight_buffer_values);
    // Contract correlated 3-center and metric cotangents against corr_auxiliary (RIFIT).
    scf::CudaDfNuclearSink sink(device, system, corr_auxiliary, difference(budget, outer));
    const auto caller = checked_add(
        difference(base, state.df_source.retained_source_bytes),
        checked_add(
            capacity({&bar_f, &bar_c}),
            checked_add(checked_add(bytes(coords), census_bytes), sink.numeric_capacity_bytes())));
    if (snapshot) {
      snapshot->weight_identities.fill(14695981039346656037ULL);
      snapshot->weight_buffer_bytes = capacity({&weight_buffer});
    }
    const auto census_weights = [&](unsigned kind, const double* values, std::size_t count,
                                    cudaStream_t stream) {
      if (!snapshot) return;
      const auto census_started = Clock::now();
      if (count > weight_buffer.size())
        throw std::logic_error("DF physical response weight census exceeds admitted buffer");
      runtime::cuda_resource_check(cudaMemcpyAsync(weight_buffer.data(), values, bytes(count),
                                                   cudaMemcpyDeviceToHost, stream));
      runtime::cuda_resource_check(cudaStreamSynchronize(stream));
      append_numeric_identity(snapshot->weight_identities.at(kind),
                              std::span<const double>(weight_buffer.data(), count));
      snapshot->weight_elements.at(kind) = checked_add(snapshot->weight_elements.at(kind), count);
      snapshot->weight_transfer_bytes = checked_add(snapshot->weight_transfer_bytes, bytes(count));
      snapshot->weight_census_seconds += elapsed(census_started);
    };
    result.source_weight_values = result.metric_weight_values = 0;
    const auto reverse = cc::pullback_df_source_cuda(
        state.df_source.response_state, factors,
        [&](std::size_t mu, const double* row, cudaStream_t stream) {
          sink.consume(0, {mu * n * q, 1, 1, 1}, row, n * q, stream);
          result.source_weight_values += n * q;
          census_weights(0, row, n * q, stream);
        },
        [&](const double* dc, const double* dm, cudaStream_t stream) {
          sink.consume(1, {0, 1, 1, 1}, dm, q * q, stream);
          result.metric_weight_values += q * q;
          census_weights(1, dm, q * q, stream);
          runtime::cuda_resource_check(
              cudaMemcpyAsync(bar_c.data(), dc, bytes(nn), cudaMemcpyDeviceToHost, stream));
        },
        budget, caller);
    result.numeric_capacity_bytes =
        std::max(result.numeric_capacity_bytes, reverse.numeric_capacity_bytes);
    correlation_gradient = sink.finish();
    if (snapshot) {
      std::copy(correlation_gradient.begin(), correlation_gradient.end(),
                snapshot->df_gradient.begin());
      record_fingerprints(snapshot->fingerprints, 25, {bar_c, correlation_gradient});
      snapshot->source_seconds = elapsed(source_started);
      snapshot->numeric_capacity_bytes =
          checked_add(reverse.numeric_capacity_bytes, external_bytes);
      if (physical_replay->factor_seed_identity !=
          numeric_identity({factors.boo, factors.bov, factors.bvv}))
        throw std::logic_error("DF physical response replay mutated its fixed factor seed");
    }
  }
  if (result.source_weight_values != checked_mul(nn, q) ||
      result.metric_weight_values != checked_mul(q, q))
    throw std::logic_error("DF force physical source traversal was incomplete");
  if (fingerprints) record_fingerprints(*fingerprints, 25, {bar_c, correlation_gradient});
  factors = {};
  result.source_response_seconds = elapsed(phase);
  phase = Clock::now();
  if (trace.enabled())
    Trace::label("phase", state.df_reference ? "df_orbital_and_nuclear_response"
                                             : "exact_orbital_and_nuclear_response");
  auto orbital_options = frame_options;
  orbital_options.convergence = state.convergence;
  if (state.convergence.relaxed())
    orbital_options.gmres.absolute_tolerance = state.convergence.response_solve();
  orbital_options.df_reference = state.df_reference;
  hf::RHFFrameDFPreconditionerPreparation preconditioner;
  if (orbital_options.df_preconditioning && n_frz == 0) {
    // Preparation precedes source release so it consumes the very same frame
    // and factors, without rebuilding either source. Charge all surviving CC
    // payloads while the generated map, copies and identity snapshot coexist.
    const auto outer = checked_add(base, capacity({&bar_f, &bar_c, &correlation_gradient}));
    if (outer < budget) {
      preconditioner =
          hf::prepare_rhf_frame_df_preconditioner(system, *state.reference, q, p.df_boo, p.df_bov,
                                                  p.df_bvv, p.df_source_identity, budget - outer);
      result.numeric_capacity_bytes = std::max(
          result.numeric_capacity_bytes, checked_add(outer, preconditioner.numeric_capacity_bytes));
    } else {
      preconditioner.reason = "DF preconditioner caller budget";
    }
  }
  // The source stream is drained and its sink has died. Release all completed
  // CC/source numeric owners before allocating the exact-reference response.
  if (demand.companions & kMp2Component) {
    // Complete the second correlation consumer before retiring the single
    // source. Parent cotangents/preconditioner stay charged through its replay.
    const auto reference = state.reference;
    const auto original_budget = state.budget;
    const auto parent_bytes =
        checked_add(capacity({&bar_f, &bar_c, &correlation_gradient}),
                    preconditioner.data ? preconditioner.data->storage_bytes() : 0);
    auto companion = run_df_ccsdt_native_attempt(
        execution, system, auxiliary, descriptor, true, false, df_auxiliary_reduction,
        qualification, lambda_batch_limit, ccsd_batch_limit, frame_options, derived_denominators,
        packed_diis, parallel_gap_reduction, false, &state,
        checked_add(retained_host_bytes, parent_bytes), 0, nullptr, nullptr, false, {},
        lambda_true_residual_interval, lambda_core_reuse, nullptr, lambda_serial_scratch_reuse,
        false, false, false, ccsd_mixed_switch_residual, {true, 0, demand.df_reference},
        convergence, correlation_auxiliary);
    state.reference = reference;
    state.budget = original_budget;
    Result::Companion component;
    component.energy = companion.energy;
    component.forces = std::move(companion.forces);
    component.correlation = companion.correlation;
    result.method_result.mp2_component = std::move(component);
    result.numeric_capacity_bytes =
        std::max(result.numeric_capacity_bytes, companion.numeric_capacity_bytes);
  }
  state.df_source = {};
  state.problem = {};
  state.solved = {};
  state.result = {};
  std::vector<double>().swap(state.eps_o);
  std::vector<double>().swap(state.eps_v);
  result.numeric_capacity_bytes = checked_add(result.numeric_capacity_bytes, external_bytes);
  orbital_options.maximum_bytes = checked_add(state.budget, reserved_bytes);
  // The original replay source survives CC release. The exact-reference source
  // also stays live in this state while the independent orbital provider runs.
  const auto exact_source_bytes = state.reference_interaction_source
                                      ? state.reference_interaction_source->retained_numeric_bytes()
                                      : 0;
  const auto live_auxiliary_bytes =
      dual_auxiliary
          ? checked_add(posthf::source_capacity(auxiliary), posthf::source_capacity(corr_auxiliary))
          : posthf::source_capacity(auxiliary);
  orbital_options.caller_bytes = checked_add(
      difference(external_bytes, recycle_bytes),
      checked_add(
          retained_df_source_bytes,
          checked_add(exact_source_bytes,
                      checked_add(live_auxiliary_bytes,
                                  checked_add(capacity({&correlation_gradient}), bytes(coords))))));
  if (result.method_result.mp2_component)
    orbital_options.caller_bytes = checked_add(
        orbital_options.caller_bytes, capacity({&result.method_result.mp2_component->forces}));
  if (demand.companions & kHfComponent) {
    auto hf_options = orbital_options;
    hf_options.caller_bytes = checked_add(
        hf_options.caller_bytes,
        checked_add(bytes(nn),
                    checked_add(capacity({&bar_f, &bar_c}),
                                preconditioner.data ? preconditioner.data->storage_bytes() : 0)));
    hf_options.recycling = nullptr;
    hf_options.df_preconditioning = false;
    std::vector<double> zero(nn, 0.0);
    auto stationary =
        hf::rhf_frame_response_cuda(system, *state.reference, zero, zero, device, hf_options);
    Result::Companion component;
    component.energy = result.reference_energy;
    component.forces = std::move(stationary.gradient);
    molecule::add_nuclear_repulsion_gradient(system, component.forces);
    for (auto& force : component.forces) force = -force;
    result.method_result.hf_component = std::move(component);
    result.numeric_capacity_bytes =
        std::max(result.numeric_capacity_bytes, stationary.numeric_capacity_bytes);
    orbital_options.caller_bytes = checked_add(
        orbital_options.caller_bytes, capacity({&result.method_result.hf_component->forces}));
  }
  if (physical_replay) physical_replay->orbital_seed_identity = numeric_identity({bar_f, bar_c});
  for (std::size_t index = 0; index < physical_cases; ++index) {
    const auto orbital_started = Clock::now();
    // Release the preceding response matrices before admitting the next owner.
    result.orbital = {};
    result.orbital = hf::rhf_frame_response_cuda(system, *state.reference, bar_f, bar_c, device,
                                                 orbital_options, std::move(preconditioner.data));
    if (physical_replay) {
      auto& snapshot = physical_replay->cases[index];
      const auto& response = result.orbital;
      std::copy(response.gradient.begin(), response.gradient.end(),
                snapshot.orbital_gradient.begin());
      record_fingerprints(snapshot.fingerprints, 27,
                          {response.orbital_rhs, response.orbital_response.solution,
                           response.hcore_weights, response.overlap_weights,
                           response.fock_ao_weights, response.gradient, response.stationarity});
      snapshot.orbital_residual = response.orbital_residual;
      snapshot.maximum_stationarity = response.maximum_stationarity;
      snapshot.orbital_iterations = response.orbital_response.iterations;
      snapshot.orbital_actions = response.orbital_response.operator_actions;
      snapshot.numeric_capacity_bytes =
          std::max(snapshot.numeric_capacity_bytes, response.numeric_capacity_bytes);
      result.numeric_capacity_bytes =
          std::max(result.numeric_capacity_bytes, response.numeric_capacity_bytes);
      snapshot.orbital_seconds = elapsed(orbital_started);
      const auto& reference = *state.reference;
      if (physical_replay->orbital_seed_identity != numeric_identity({bar_f, bar_c}) ||
          physical_replay->reference_identity !=
              numeric_identity({reference.overlap, reference.hcore, reference.fock,
                                reference.coefficients, reference.orbital_energies,
                                reference.density}))
        throw std::logic_error("DF physical response replay mutated its fixed orbital inputs");
    }
  }
  result.orbital.preconditioner_setup_seconds += preconditioner.seconds;
  result.orbital.preconditioner_contraction_terms = preconditioner.contraction_terms;
  if (!preconditioner.reason.empty()) result.orbital.preconditioner_reason = preconditioner.reason;
  result.numeric_capacity_bytes =
      std::max(result.numeric_capacity_bytes, result.orbital.numeric_capacity_bytes);
  result.orbital_seconds = elapsed(phase);
  if (fingerprints)
    record_fingerprints(
        *fingerprints, 27,
        {result.orbital.orbital_rhs, result.orbital.orbital_response.solution,
         result.orbital.hcore_weights, result.orbital.overlap_weights,
         result.orbital.fock_ao_weights, result.orbital.gradient, result.orbital.stationarity});
  result.forces = std::move(correlation_gradient);
  add(result.forces, result.orbital.gradient);
  molecule::add_nuclear_repulsion_gradient(system, result.forces);
  for (double& value : result.forces) {
    value = -value;
    if (!std::isfinite(value)) throw std::runtime_error("nonfinite complete DF CCSD(T) force");
  }
  if (fingerprints) record_fingerprints(*fingerprints, 34, {result.forces});
  if (demand.mp2 || demand.companions) {
    // The detached native result and its public publication copy coexist.
    // Charge the extra force vector before allocating it, never as a measured peak.
    const auto publication_peak = checked_add(result.orbital.numeric_capacity_bytes, bytes(coords));
    if (publication_peak > orbital_options.maximum_bytes)
      throw std::length_error("DF correlation force publication exceeds complete numeric budget");
    result.numeric_capacity_bytes = std::max(result.numeric_capacity_bytes, publication_peak);
  }
  result.method_result.forces = result.forces;
  publish_force_diagnostic(result);
  if (demand.mp2) result.correlation.force_provenance_flags &= 0x7;
  result.total_seconds = elapsed(started);
  return result;
}

DFGapForceComparison diagnose_df_ccsdt_gap_schedules(
    runtime::ExecutionContext& execution, const core::System& system, const core::System& auxiliary,
    const generativeqc_method_descriptor& descriptor,
    const hf::RHFFrameResponseOptions& frame_options, std::size_t lambda_batch_limit,
    std::size_t ccsd_batch_limit, bool derived_denominators, bool packed_diis) {
  const auto started = Clock::now();
  runtime::df_progress::Scope trace("df_gap_same_primal_comparison");
  if (!execution.cuda_requested() || !descriptor.correlation_memory_budget_bytes ||
      frame_options.recycling)
    throw std::invalid_argument(
        "DF gap comparison requires CUDA, explicit budget and no recycling");
  if (system.atoms.size() != auxiliary.atoms.size())
    throw std::invalid_argument("DF gap comparison auxiliary geometry differs from orbital system");
  for (std::size_t atom = 0; atom < system.atoms.size(); ++atom)
    if (system.atoms[atom].position != auxiliary.atoms[atom].position ||
        system.atoms[atom].atomic_number != auxiliary.atoms[atom].atomic_number)
      throw std::invalid_argument(
          "DF gap comparison auxiliary geometry differs from orbital system");
  DFGapForceComparison comparison;
  const auto coords = checked_mul(system.atoms.size(), 3);
  comparison.output_bytes = checked_mul(comparison.cases.size(), bytes(coords));
  if (comparison.output_bytes >= descriptor.correlation_memory_budget_bytes)
    throw std::length_error("DF gap comparison output buffers exceed complete budget");
  for (auto& snapshot : comparison.cases) snapshot.forces.resize(coords);
  comparison.output_bytes = 0;
  for (const auto& snapshot : comparison.cases)
    comparison.output_bytes =
        checked_add(comparison.output_bytes, bytes(snapshot.forces.capacity()));
  if (comparison.output_bytes >= descriptor.correlation_memory_budget_bytes)
    throw std::length_error("DF gap comparison output capacities exceed complete budget");
  {
    const auto primal_started = Clock::now();
    const auto original = run_rccsd_native_state(
        execution, system, descriptor, nullptr, nullptr, nullptr, comparison.output_bytes,
        &auxiliary, true, {}, nullptr, ccsd_batch_limit, derived_denominators, packed_diis);
    comparison.primal_seconds = elapsed(primal_started);
    if (!original.solved.converged() || !original.df_source.response_state ||
        original.df_source.source_identity != original.problem.df_source_identity)
      throw std::logic_error("DF gap comparison lost its converged native source/frame");
    // These blocks must have moved into Problem; a future additional detached
    // owner needs its own copy/phase charge before this diagnostic can accept it.
    if (capacity({&original.df_source.boo, &original.df_source.bov, &original.df_source.bvv,
                  &original.df_source.ovov, &original.df_source.ovvo, &original.df_source.oovv,
                  &original.df_source.ovoo, &original.df_source.oooo, &original.result.forces}))
      throw std::logic_error("DF gap comparison has an unaccounted detached primal owner");
    comparison.nocc = original.problem.nocc;
    comparison.nvir = original.problem.nvir;
    comparison.naux = original.problem.naux;
    comparison.primal = original.performance;
    comparison.solver = original.solved.diagnostic;
    comparison.reference_energy = original.reference->energy;
    comparison.reference_energy_change = original.reference_energy_change;
    comparison.reference_density_rms = original.reference_density_rms;
    comparison.reference_iterations = original.reference_iterations;
    comparison.source_identity = original.problem.df_source_identity;
    comparison.denominator_identity = cc::denominator_identity(original.problem);
    comparison.primal_identity = primal_identity(original);
    comparison.retained_primal_host_bytes = primal_host_bytes(original);
    comparison.retained_df_source_bytes = original.df_source.retained_source_bytes;
    comparison.retained_exact_source_bytes =
        original.reference_interaction_source
            ? original.reference_interaction_source->retained_numeric_bytes()
            : 0;
    // reference_retained_bytes already charges the clone's split epsilon vectors
    // and each shared reference/source once. The original host copy is additional.
    comparison.clone_admission_bytes = checked_add(
        comparison.output_bytes,
        checked_add(
            comparison.retained_primal_host_bytes,
            checked_add(original.problem.reference_retained_bytes,
                        checked_add(cc::problem_host_bytes(original.problem),
                                    capacity({&original.solved.t1, &original.solved.t2})))));
    const auto complete_budget = checked_add(original.budget, original.external_reservation_bytes);
    if (comparison.clone_admission_bytes > complete_budget)
      throw std::length_error("DF gap comparison native copies exceed complete budget");
    for (std::size_t index = 0; index < comparison.cases.size(); ++index) {
      auto& snapshot = comparison.cases[index];
      const auto clone_started = Clock::now();
      auto state = original;
      if (primal_identity(state) != comparison.primal_identity)
        throw std::logic_error("DF gap comparison did not preserve bitwise native inputs");
      snapshot.clone_seconds = elapsed(clone_started);
      const auto result = run_df_ccsdt_native_attempt(
          execution, system, auxiliary, descriptor, true, true, true,
          cc::DFContractionQualification{.ordered_primal = true}, lambda_batch_limit,
          ccsd_batch_limit, frame_options, derived_denominators, packed_diis,
          index == 1 || index == 2, index != 2, &state, comparison.retained_primal_host_bytes,
          comparison.retained_df_source_bytes, &snapshot.fingerprints);
      if (result.forces.size() != coords || primal_identity(original) != comparison.primal_identity)
        throw std::logic_error("DF gap comparison changed its immutable primal or force shape");
      std::copy(result.forces.begin(), result.forces.end(), snapshot.forces.begin());
      snapshot.energy = result.energy;
      snapshot.triples_energy = result.triples_energy;
      snapshot.orbital_residual = result.orbital.orbital_residual;
      snapshot.maximum_stationarity = result.orbital.maximum_stationarity;
      snapshot.response_seconds = result.total_seconds;
      snapshot.triples_seconds = result.triples_seconds;
      snapshot.lambda_seconds = result.lambda_seconds;
      snapshot.source_response_seconds = result.source_response_seconds;
      snapshot.orbital_seconds = result.orbital_seconds;
      snapshot.numeric_capacity_bytes =
          std::max(result.numeric_capacity_bytes, comparison.clone_admission_bytes);
      snapshot.source_weight_values = result.source_weight_values;
      snapshot.metric_weight_values = result.metric_weight_values;
      snapshot.orbital_iterations = result.orbital.orbital_response.iterations;
      snapshot.orbital_actions = result.orbital.orbital_response.operator_actions;
      snapshot.fock_response_work = result.triples_fock.contraction_summands;
      snapshot.lambda = result.lambda;
      snapshot.triples = result.triples;
      snapshot.gap = result.triples_gap;
    }
  }
  comparison.total_seconds = elapsed(started);
  return comparison;
}

DFPhysicalResponseComparison diagnose_df_ccsdt_physical_responses(
    runtime::ExecutionContext& execution, const core::System& system, const core::System& auxiliary,
    const generativeqc_method_descriptor& descriptor,
    const hf::RHFFrameResponseOptions& frame_options) {
  const auto started = Clock::now();
  if (!execution.cuda_requested() || !descriptor.correlation_memory_budget_bytes ||
      frame_options.recycling || frame_options.df_preconditioning)
    throw std::invalid_argument(
        "DF physical response replay requires CUDA, explicit budget and unrecycled diagonal "
        "response");
  DFPhysicalResponseComparison comparison;
  const auto coords = checked_mul(system.atoms.size(), 3);
  comparison.output_bytes = bytes(checked_mul(2 * comparison.cases.size(), coords));
  if (comparison.output_bytes >= descriptor.correlation_memory_budget_bytes)
    throw std::length_error("DF physical response outputs exhaust complete numeric budget");
  for (auto& snapshot : comparison.cases) {
    snapshot.df_gradient.resize(coords);
    snapshot.orbital_gradient.resize(coords);
  }
  auto result = run_df_ccsdt_native_attempt(
      execution, system, auxiliary, descriptor, true, true, true,
      cc::DFContractionQualification{.ordered_primal = true}, 8, 8, frame_options, true, false,
      false, true, nullptr, 0, 0, nullptr, &comparison);
  comparison.forces = std::move(result.forces);
  comparison.energy = result.energy;
  comparison.reference_iterations = result.reference_iterations;
  comparison.numeric_capacity_bytes = result.numeric_capacity_bytes;
  comparison.primal = result.primal;
  comparison.triples_seconds = result.triples_seconds;
  comparison.lambda_seconds = result.lambda_seconds;
  comparison.lambda = result.lambda;
  comparison.total_seconds = elapsed(started);
  return comparison;
}

DFCCSDTResult run_df_ccsdt_native(
    runtime::ExecutionContext& execution, const core::System& system, const core::System& auxiliary,
    const generativeqc_method_descriptor& descriptor, bool forces, bool with_triples,
    bool df_auxiliary_reduction, const cc::DFContractionQualification& qualification,
    std::size_t lambda_batch_limit, std::size_t ccsd_batch_limit,
    const hf::RHFFrameResponseOptions& frame_options, bool derived_denominators, bool packed_diis,
    bool parallel_gap_reduction, bool request_triples_gap_cotangents,
    bool fused_triples_scalar_response, runtime::PrecisionDirective admitted_triples_w,
    std::size_t lambda_true_residual_interval, bool lambda_core_reuse,
    DFCCSDTReferenceExperiment* reference_experiment, bool lambda_serial_scratch_reuse,
    std::optional<bool> ccsd_mixed_precision, bool lambda_mixed_precision,
    bool lambda_resident_krylov, double ccsd_mixed_switch_residual, DFCorrelationDemand demand,
    core::CorrelationConvergence convergence, const core::System* correlation_auxiliary) {
  if (demand.mp2 && with_triples) throw std::invalid_argument("DF-MP2 cannot request CC triples");
  if (reference_experiment && reference_experiment->reference)
    throw std::invalid_argument("clear the previous experiment reference before reuse");
  // Resolve endpoint policy before passing a positive limit to the solver.
  // Explicit caps retain bounded ablations; admission still owns actual tiles.
  ccsd_batch_limit = ccsd_batch_limit ? ccsd_batch_limit : 32;
  const auto started = Clock::now();
  auto* const recycling = frame_options.recycling;
  const bool had_retained_cache = recycling && recycling->storage_bytes();
  DFCCSDTReferenceExperiment local_reference;
  auto* const diagnostic = reference_experiment ? reference_experiment : &local_reference;
  auto guess = prepare_df_hf_guess(
      system, auxiliary, descriptor, recycling ? recycling->storage_bytes() : 0,
      execution.cuda_requested() ? execution.device_id() : -1,
      !demand.df_reference && !diagnostic->disable_preconvergence && !diagnostic->initial_density);
  df_retry::RestoreSeed restore_seed(*diagnostic);
  if (!guess.density.empty()) diagnostic->initial_density = &guess.density;
  const auto finish = [&](DFCCSDTResult result) {
    result.primal.reference_seconds += guess.seconds;
    result.total_seconds = elapsed(started);
    guess.density = std::vector<double>{};
    result.reference_guess = std::move(guess);
    return result;
  };
  const auto attempt = [&] {
    diagnostic->reference.reset();
    diagnostic->work = {};
    diagnostic->seed_fallback = false;
    return run_df_ccsdt_native_attempt(
        execution, system, auxiliary, descriptor, forces, with_triples, df_auxiliary_reduction,
        qualification, lambda_batch_limit, ccsd_batch_limit, frame_options, derived_denominators,
        packed_diis, parallel_gap_reduction, request_triples_gap_cotangents, nullptr, 0, 0, nullptr,
        nullptr, fused_triples_scalar_response, admitted_triples_w, lambda_true_residual_interval,
        lambda_core_reuse, diagnostic, lambda_serial_scratch_reuse, ccsd_mixed_precision,
        lambda_mixed_precision, lambda_resident_krylov, ccsd_mixed_switch_residual, demand,
        convergence, correlation_auxiliary);
  };
  return df_retry::retry_retained_cache_once<MethodError>(
      recycling, had_retained_cache, GENERATIVEQC_STATUS_OUT_OF_MEMORY, attempt, finish);
}
DFCCSDTResult run_df_correlation_group_native(
    runtime::ExecutionContext& execution, const core::System& system, const core::System& auxiliary,
    const generativeqc_method_descriptor& descriptor, bool forces, DFCorrelationDemand demand,
    core::CorrelationConvergence convergence, core::DfPreconvergence preconvergence,
    const core::System* correlation_auxiliary) {
  // The execution request does not alter any CC/Lambda/response stopping gate.
  // Legacy callers retain their relaxed-only bounded FP32 auxiliary warmup.
  // Switch well before the selected physical residual threshold; only the
  // subsequent FP64 epoch and independent replay can publish convergence.
  // Strict mixed warmup costs a fresh FP64 iteration/history. Lambda's shared
  // transpose contractions amortize that work earlier than energy-only CCSD.
  // Small strict endpoints retain FP64; explicit Mixed remains an ablation.
  const int active_electrons =
      system.electron_count - 2 * static_cast<int>(descriptor.ccsd_frozen_core);
  const auto selection = df_retry::select_group_schedule(
      forces, demand.mp2, molecule::ao_count(system), active_electrons, preconvergence, convergence,
      cc::SolverOptions{}.df_mixed_precision_switch_residual,
      [](std::size_t occupied, std::size_t virtuals) {
        return cc::default_df_ccsd_mixed_precision(occupied, virtuals);
      });
  // Preserve strict FP64 replay/audit after a mixed Lambda epoch. The planner
  // may select a smaller Q than the requested upper limit.
  return run_df_ccsdt_native(execution, system, auxiliary, descriptor, forces, !demand.mp2, true,
                             {}, selection.lambda_batch_limit, 0, {}, true, false, true, false,
                             true, {}, 30, true, nullptr, true, selection.mixed_ccsd,
                             selection.mixed_lambda, false, selection.mixed_switch_residual, demand,
                             convergence, correlation_auxiliary);
}
}  // namespace generativeqc::methods::detail
