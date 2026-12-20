#include "methods/df_rccsdt_method.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "cc/rccsdt_force.hpp"
#include "cc/reference_input.hpp"
#include "cc/solver.hpp"
#include "generated_rccsdt_cpu.hpp"
#include "methods/correlation_convergence.hpp"
#include "methods/unrestricted_integrals.hpp"
#include "molecule/basis.hpp"
#include "posthf/capacity.hpp"
#include "posthf/df_interaction_source.hpp"
#include "posthf/native_provider.hpp"
#include "scf/fock_prepared.hpp"
#include "scf/interaction_source_view.hpp"
#include "scf/mean_field.hpp"

#if GENERATIVEQC_HAS_CUDA
#include "methods/df_ccsdt_force.hpp"
#endif
#include "methods/rccsd_method.hpp"
#include "methods/uccsd_method.hpp"

namespace generativeqc::methods::detail {
namespace {

constexpr double kQualifiedMetricThreshold = 1e-10;

void validate_descriptor(const generativeqc_method_descriptor& descriptor,
                         const runtime::ExecutionContext& execution) {
  const bool host = execution.backend() == GENERATIVEQC_BACKEND_CPU_REFERENCE &&
                    descriptor.method == GENERATIVEQC_METHOD_DF_RCCSD_T;
  if (!host && !execution.cuda_requested())
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "DF correlation backend unavailable");
  if (descriptor.density_fitting_auxiliary_basis == nullptr)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "DF-RCCSD(T) requires an explicit auxiliary basis");
  const bool correlation_mp2 =
      descriptor.method == GENERATIVEQC_METHOD_MP2 &&
      descriptor.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CORRELATION_CUDA;
  if (host && descriptor.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE &&
      descriptor.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_AUTO &&
      descriptor.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_CUDA &&
      descriptor.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_FULL_CUDA)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "CPU DF-RCCSD(T) requires CPU, full, or automatic density fitting");
  if (!host && !correlation_mp2 &&
      descriptor.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_CUDA &&
      descriptor.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_AUTO &&
      descriptor.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_FULL_CUDA)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "DF-RCCSD(T) requires density_fitting='cuda' or 'auto'");
  const double threshold = descriptor.density_fitting_relative_threshold == 0.0
                               ? kQualifiedMetricThreshold
                               : descriptor.density_fitting_relative_threshold;
  if (!std::isfinite(threshold) || threshold <= 0.0 || threshold >= 1.0)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "DF-RCCSD(T) metric threshold must lie in (0,1)");
  if (threshold != kQualifiedMetricThreshold)
    throw MethodError(
        GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
        "public DF-RCCSD(T) currently qualifies density_fitting_relative_threshold=1e-10");
  if (descriptor.density_fitting_memory_budget_bytes != 0)
    throw MethodError(
        GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
        "DF-RCCSD(T) uses correlation_memory_budget_bytes for complete endpoint admission; "
        "a separate density-fitting memory budget is not yet qualified");
  if (descriptor.screening_tolerance != 0.0)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "DF-RCCSD(T) requires screening_tolerance=0");
  if (descriptor.precision_mode != GENERATIVEQC_PRECISION_FP64)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "DF-RCCSD(T) requires FP64 precision");
}

/** CPU restricted DF-RCCSD(T) owner for frozen-core calculations.
 * Uses exact CPU RHF for the reference/Fock/orbital response and CPU DF factors
 * for correlation integrals and their three-center/metric nuclear pullback. */
class CpuDfRccsdtPrepared final : public PreparedCalculation {
 public:
  CpuDfRccsdtPrepared(Capabilities capabilities, runtime::ExecutionContext execution,
                      core::System system, core::System auxiliary,
                      const generativeqc_method_descriptor& descriptor)
      : PreparedCalculation(execution.backend(), execution.device_id()),
        capabilities_(capabilities),
        execution_(std::move(execution)),
        system_(std::move(system)),
        auxiliary_(std::move(auxiliary)),
        descriptor_(descriptor) {
    descriptor_.struct_size = sizeof(descriptor_);
    descriptor_.density_fitting_auxiliary_basis = nullptr;
    descriptor_.ks_options = nullptr;
    descriptor_.initial_guess = nullptr;
  }

  std::size_t atom_count() const noexcept override { return system_.atoms.size(); }
  const Capabilities& capabilities() const noexcept override { return capabilities_; }

  runtime::ExecutionResourceSnapshot execution_resources() const noexcept override {
    std::lock_guard<std::mutex> lock(mutex_);
    return execution_.resources();
  }
  std::optional<generativeqc_correlation_diagnostic> correlation_diagnostic() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_correlation_;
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
    last_correlation_.reset();
    last_performance_.reset();
    last_t1_.reset();
  }

  Result execute_impl(bool compute_forces) override {
    std::lock_guard<std::mutex> lock(mutex_);
    last_correlation_.reset();
    last_performance_.reset();
    last_t1_.reset();
    try {
      const std::size_t budget =
          descriptor_.correlation_memory_budget_bytes
              ? static_cast<std::size_t>(descriptor_.correlation_memory_budget_bytes)
              : (256ULL << 20);
      const double threshold = descriptor_.density_fitting_relative_threshold == 0.0
                                   ? kQualifiedMetricThreshold
                                   : descriptor_.density_fitting_relative_threshold;
      scf::ScfOptions scf_options;
      scf_options.max_iterations = descriptor_.max_iterations ? descriptor_.max_iterations : 100;
      scf_options.diis_history = descriptor_.diis_history ? descriptor_.diis_history : 8;
      scf_options.energy_tolerance =
          descriptor_.energy_tolerance > 0 ? std::min(descriptor_.energy_tolerance, 1e-11) : 1e-11;
      scf_options.density_tolerance = descriptor_.density_tolerance > 0
                                          ? std::min(descriptor_.density_tolerance, 1e-11)
                                          : 1e-11;
      scf_options.screening_tolerance = 0.0;
      scf_options.compute_forces = false;
      scf_options.export_physical_reference = true;
      scf_options.reference_memory_budget_bytes = budget;
      scf_options.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
      scf_options.precision_mode = GENERATIVEQC_PRECISION_FP64;

      auto spec = scf::make_hf_fock_spec(scf::FockSpin::Restricted);
      spec.derivative_order = 0;
      const auto strategy = scf::resolve_fock_build(spec, scf::FockBackend::Cpu, 0.0);
      scf::PreparedFockPlan exact_plan(system_, nullptr, strategy);
      scf_options.resolved_fock_build = exact_plan.strategy();
      auto hf = scf::run_prepared_fock_strategy(exact_plan, scf_options, nullptr);
      if (!hf.converged || !hf.reference)
        throw MethodError(GENERATIVEQC_STATUS_NOT_CONVERGED,
                          "CPU DF-RCCSD(T) did not produce a converged RHF reference");
      const auto& ref = *hf.reference;
      const auto o_full = ref.nocc;
      const auto n = ref.nbf;
      const auto frozen_core = static_cast<std::size_t>(descriptor_.ccsd_frozen_core);
      if (frozen_core >= o_full)
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          "DF-RCCSD(T) frozen_core must be strictly less than occupied count");
      const auto o = o_full - frozen_core;
      const auto v = n - o_full;

      // Lift the converged exact RHF frame into the two identical spin channels
      // expected by DensityFittedInteractionSource.
      hf::UnrestrictedPhysicalReference spin_ref;
      spin_ref.nbf = n;
      spin_ref.nocc = {o_full, o_full};
      spin_ref.overlap = ref.overlap;
      spin_ref.hcore = ref.hcore;
      for (unsigned spin = 0; spin < 2; ++spin) {
        spin_ref.fock[spin] = ref.fock;
        spin_ref.coefficients[spin] = ref.coefficients;
        spin_ref.orbital_energies[spin] = ref.orbital_energies;
        spin_ref.density[spin] = ref.density;
        for (auto& value : spin_ref.density[spin]) value *= 0.5;
      }
      spin_ref.energy = ref.energy;
      spin_ref.commutator_residual = ref.commutator_residual;
      spin_ref.canonical_density_drift = ref.canonical_density_drift;
      spin_ref.canonical_error = ref.eigen_residual;
      spin_ref.source_identity.emplace(system_);
      spin_ref.source_charge = system_.charge;
      spin_ref.source_electrons = system_.electron_count;
      spin_ref.source_multiplicity = system_.multiplicity;

      scf::PreparedFockInteractionSourceView exact_source(exact_plan);
      posthf::DensityFittedInteractionSource fitted(exact_source, spin_ref, auxiliary_, threshold,
                                                    budget, false, 0, compute_forces,
                                                    unrestricted_integral_backend());

      cc::SolverOptions cc_opts;
      cc_opts.max_bytes = budget;
      if (descriptor_.ccsd_max_iterations) cc_opts.max_iterations = descriptor_.ccsd_max_iterations;
      cc_opts.diis_size = descriptor_.ccsd_diis_history;
      if (descriptor_.ccsd_energy_tolerance)
        cc_opts.energy_tolerance = descriptor_.ccsd_energy_tolerance;
      if (descriptor_.ccsd_residual_tolerance)
        cc_opts.residual_tolerance = descriptor_.ccsd_residual_tolerance;
      if (descriptor_.ccsd_denominator_threshold)
        cc_opts.denominator_threshold = descriptor_.ccsd_denominator_threshold;
      cc_opts.damping = descriptor_.ccsd_damping;
      cc_opts.level_shift = descriptor_.ccsd_level_shift;
      cc::validate_options(cc_opts);

      const auto canonical = cc::prepare_canonical_reference_input(ref.electronic_reference());
      cc::Problem problem;
      problem.nocc = o;
      problem.nvir = v;
      problem.reference_energy = canonical.reference_energy;
      const auto& fmo = canonical.fock_mo;
      problem.foo.resize(o * o);
      problem.fov.resize(o * v);
      problem.fvv.resize(v * v);
      for (std::size_t i = 0; i < o; ++i) {
        for (std::size_t j = 0; j < o; ++j)
          problem.foo[i * o + j] = fmo[(frozen_core + i) * n + (frozen_core + j)];
        for (std::size_t a = 0; a < v; ++a)
          problem.fov[i * v + a] = fmo[(frozen_core + i) * n + (o_full + a)];
      }
      for (std::size_t a = 0; a < v; ++a)
        for (std::size_t b = 0; b < v; ++b)
          problem.fvv[a * v + b] = fmo[(o_full + a) * n + (o_full + b)];

      std::vector<double> eps_o(ref.orbital_energies.begin() + frozen_core,
                                ref.orbital_energies.begin() + o_full);
      std::vector<double> eps_v(ref.orbital_energies.begin() + o_full, ref.orbital_energies.end());
      std::vector<double> active_eps;
      active_eps.reserve(o + v);
      active_eps.insert(active_eps.end(), eps_o.begin(), eps_o.end());
      active_eps.insert(active_eps.end(), eps_v.begin(), eps_v.end());
      cc::initialize_canonical_denominators(problem, active_eps, cc_opts, false);

      std::vector<std::size_t> occ(o), vir(v);
      std::iota(occ.begin(), occ.end(), frozen_core);
      std::iota(vir.begin(), vir.end(), o_full);
      auto fetch = [&](const std::vector<std::size_t>& s0, const std::vector<std::size_t>& s1,
                       const std::vector<std::size_t>& s2, const std::vector<std::size_t>& s3) {
        return fitted.factor_block({{s0, s1, s2, s3}, {0, 0, 0, 0}}, false, 0, budget, nullptr);
      };
      problem.ovov = fetch(occ, vir, occ, vir);
      problem.ovvo = fetch(occ, vir, vir, occ);
      problem.oovv = fetch(occ, occ, vir, vir);
      problem.ovvv = fetch(occ, vir, vir, vir);
      problem.ovoo = fetch(occ, vir, occ, occ);
      problem.oooo = fetch(occ, occ, occ, occ);
      problem.vvvv = fetch(vir, vir, vir, vir);

      problem.initial_t1.assign(o * v, 0.0);
      problem.initial_t2.resize(o * o * v * v);
      for (std::size_t i = 0; i < o; ++i)
        for (std::size_t j = 0; j < o; ++j)
          for (std::size_t a = 0; a < v; ++a)
            for (std::size_t b = 0; b < v; ++b) {
              const auto t = ((i * o + j) * v + a) * v + b;
              const auto g = ((i * v + a) * o + j) * v + b;
              problem.initial_t2[t] = problem.ovov[g] / cc::doubles_denominator_at(problem, t);
            }

      auto solved = cc::solve_cpu(problem, cc_opts);
      if (solved.status == cc::SolveStatus::NumericalFailure)
        throw MethodError(GENERATIVEQC_STATUS_NUMERICAL_FAILURE, solved.reason);
      if (!solved.converged())
        throw MethodError(GENERATIVEQC_STATUS_NOT_CONVERGED, "CPU DF-RCCSD(T) did not converge");
      const auto triples = cc::triples::generated::evaluate(
          o, v, problem.ovvv.data(), problem.ovoo.data(), problem.ovov.data(), problem.fov.data(),
          solved.t1.data(), solved.t2.data(), eps_o.data(), eps_v.data(),
          cc_opts.denominator_threshold, budget);

      Result result;
      result.energy = solved.total_energy + triples.energy;
      result.convergence = {solved.diagnostic.iterations, solved.diagnostic.energy_change,
                            std::max(solved.diagnostic.r1_max, solved.diagnostic.r2_max), true};
      result.executed_backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;

      generativeqc_correlation_diagnostic diagnostic{};
      diagnostic.struct_size = sizeof(diagnostic);
      diagnostic.abi_version = GENERATIVEQC_ABI_VERSION;
      diagnostic.reference_energy = ref.energy;
      diagnostic.reference_residual = ref.commutator_residual;
      diagnostic.ccsd_iterations = solved.diagnostic.iterations;
      diagnostic.ccsd_correlation_energy = solved.correlation_energy;
      diagnostic.ccsd_t_triples_energy = triples.energy;
      diagnostic.minimum_absolute_denominator =
          std::min(problem.minimum_absolute_denominator, triples.minimum_absolute_denominator);

      if (compute_forces) {
        auto force = cc::rccsdt_force_cpu(system_, exact_source, ref, problem, solved, eps_o, eps_v,
                                          budget, cc_opts.denominator_threshold, &fitted);
        result.forces = std::move(force.forces);
        diagnostic.response_iterations = force.orbital_response.iterations;
        diagnostic.response_restarts = force.orbital_response.restarts;
        diagnostic.response_absolute_residual =
            std::max(force.orbital_response.residual_norm, force.independent_orbital_residual);
        diagnostic.response_relative_residual = force.orbital_response.relative_residual;
        diagnostic.force_provenance_flags = 0x7;
      }
      last_correlation_ = diagnostic;
      last_performance_.emplace();
      last_t1_ = cc::compute_restricted_t1_diagnostic(o, solved.t1);
      return result;
    } catch (const MethodError&) {
      throw;
    } catch (const std::length_error& error) {
      throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY, error.what());
    } catch (const std::bad_alloc&) {
      throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                        "CPU DF-RCCSD(T) memory allocation failed");
    } catch (const std::runtime_error& error) {
      throw MethodError(GENERATIVEQC_STATUS_NUMERICAL_FAILURE, error.what());
    }
  }

 private:
  Capabilities capabilities_;
  runtime::ExecutionContext execution_;
  core::System system_;
  core::System auxiliary_;
  generativeqc_method_descriptor descriptor_{};
  std::optional<generativeqc_correlation_diagnostic> last_correlation_;
  std::optional<CcPerformanceDiagnostic> last_performance_;
  std::optional<cc::T1Diagnostic> last_t1_;
  mutable std::mutex mutex_;
};

class DfRccsdtPrepared final : public PreparedCalculation {
 public:
  DfRccsdtPrepared(Capabilities capabilities, runtime::ExecutionContext execution,
                   core::System system, core::System auxiliary,
                   std::optional<core::System> correlation_auxiliary,
                   const generativeqc_method_descriptor& descriptor)
      : PreparedCalculation(execution.backend(), execution.device_id()),
        capabilities_(capabilities),
        execution_(std::move(execution)),
        system_(std::move(system)),
        auxiliary_(std::move(auxiliary)),
        correlation_auxiliary_(std::move(correlation_auxiliary)),
        descriptor_(descriptor) {
    convergence_ = correlation_convergence(descriptor);
    preconvergence_ = correlation_preconvergence(descriptor);
    descriptor_.struct_size = sizeof(descriptor_);
    full_df_reference_ = descriptor.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_FULL_CUDA;
    // Preserve the legacy descriptor contract of the CC solver. The explicit
    // demand carries the RI-JK model through reference, companions and response.
    descriptor_.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
    descriptor_.density_fitting_auxiliary_basis = nullptr;
    descriptor_.density_fitting_memory_budget_bytes = 0;
    descriptor_.ks_options = nullptr;
    descriptor_.initial_guess = nullptr;
    if (descriptor_.method == GENERATIVEQC_METHOD_MP2) capabilities_.supports_batch = false;
  }

  std::size_t atom_count() const noexcept override { return system_.atoms.size(); }
  const Capabilities& capabilities() const noexcept override { return capabilities_; }

  runtime::ExecutionResourceSnapshot execution_resources() const noexcept override {
    std::lock_guard<std::mutex> lock(mutex_);
    return execution_.resources();
  }
  std::optional<generativeqc_correlation_diagnostic> correlation_diagnostic() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_correlation_;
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
    last_correlation_.reset();
    last_performance_.reset();
    last_t1_.reset();
  }

  Result execute_impl(bool compute_forces) override { return execute_group(compute_forces, 0); }
  Result execute_components_impl(bool compute_forces, unsigned companions) override {
    const auto allowed =
        descriptor_.method == GENERATIVEQC_METHOD_MP2 ? kHfComponent : kHfComponent | kMp2Component;
    if (companions & ~allowed)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "unsupported DF correlation companions");
    return execute_group(compute_forces, companions);
  }
  Result execute_group(bool compute_forces, unsigned companions) {
    std::lock_guard<std::mutex> lock(mutex_);
    last_correlation_.reset();
    last_performance_.reset();
    last_t1_.reset();
#if GENERATIVEQC_HAS_CUDA
    auto native =
        companions || descriptor_.method == GENERATIVEQC_METHOD_MP2 || full_df_reference_ ||
                correlation_auxiliary_.has_value() || convergence_.relaxed() ||
                preconvergence_ != core::DfPreconvergence::Legacy
            ? run_df_correlation_group_native(
                  execution_, system_, auxiliary_, descriptor_, compute_forces,
                  {descriptor_.method == GENERATIVEQC_METHOD_MP2, companions, full_df_reference_},
                  convergence_, preconvergence_,
                  correlation_auxiliary_ ? &*correlation_auxiliary_ : nullptr)
            : run_df_ccsdt_native(execution_, system_, auxiliary_, descriptor_, compute_forces);
    native.primal.triples_seconds = native.triples_seconds;
    // Publish detached response work only after the entire endpoint succeeds.
    // Action counters cover the shared transpose operator, not the separate
    // independent audit. Phase times include their nested preparation/replay.
    if (compute_forces) {
      auto& performance = native.primal;
      const auto& lambda = native.lambda;
      performance.df_response_available = true;
      performance.lambda_seconds = native.lambda_seconds;
      performance.source_response_seconds = native.source_response_seconds;
      performance.orbital_seconds = native.orbital_seconds;
      performance.lambda_fp32_executed = lambda.df_fp32_gemm_calls > 0;
      performance.lambda_fp32_refused = lambda.df_mixed_precision_refused;
      performance.lambda_fp32_iterations = lambda.df_mixed_iterations;
      performance.lambda_fp64_iterations = lambda.df_strict_iterations;
      performance.lambda_fp32_actions = lambda.df_mixed_actions;
      performance.lambda_fp64_actions = lambda.df_strict_actions;
      performance.lambda_fp32_gemm_calls = lambda.df_fp32_gemm_calls;
      performance.lambda_fp32_cast_elements = lambda.df_precision_cast_elements;
      performance.lambda_auxiliary_batch_size = lambda.df_auxiliary_batch_size;
      performance.lambda_numeric_capacity_bytes = lambda.numeric_capacity_bytes;
      performance.lambda_owned_device_bytes = lambda.owned_device_bytes;
    }
    last_correlation_ = native.correlation;
    last_performance_ = native.primal;
    last_t1_ = native.t1_diagnostic;
    return std::move(native.method_result);
#else
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "public DF-RCCSD(T) requires a CUDA-enabled build");
#endif
  }

 private:
  Capabilities capabilities_;
  runtime::ExecutionContext execution_;
  core::System system_;
  core::System auxiliary_;
  std::optional<core::System> correlation_auxiliary_;
  bool full_df_reference_{};
  generativeqc_method_descriptor descriptor_{};
  core::CorrelationConvergence convergence_;
  core::DfPreconvergence preconvergence_{core::DfPreconvergence::Legacy};
  std::optional<generativeqc_correlation_diagnostic> last_correlation_;
  std::optional<CcPerformanceDiagnostic> last_performance_;
  std::optional<cc::T1Diagnostic> last_t1_;
  mutable std::mutex mutex_;
};

}  // namespace

generativeqc_status validate_df_rccsdt_system(generativeqc_method method,
                                              const core::System& system, std::string& detail) {
  return validate_rccsd_system(method, system, detail);
}

std::unique_ptr<PreparedCalculation> prepare_df_rccsdt_calculation_with_correlation_auxiliary(
    const Capabilities& capabilities, core::ContextState& context, const core::System& system,
    const generativeqc_method_descriptor& descriptor, const core::System* auxiliary_basis,
    const core::System* correlation_auxiliary_basis) {
  runtime::ExecutionContext execution(context);
  validate_descriptor(descriptor, execution);
  if (auxiliary_basis == nullptr)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "auxiliary basis must be resolved at the API boundary");
  const auto validate_auxiliary_geometry = [&](const core::System& candidate, const char* label) {
    if (candidate.atoms.size() != system.atoms.size())
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        std::string("DF-RCCSD(T) ") + label +
                            " auxiliary geometry differs from the orbital system");
    for (std::size_t atom = 0; atom < system.atoms.size(); ++atom)
      if (candidate.atoms[atom].atomic_number != system.atoms[atom].atomic_number ||
          candidate.atoms[atom].position != system.atoms[atom].position)
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          std::string("DF-RCCSD(T) ") + label +
                              " auxiliary geometry differs from the orbital system");
  };
  core::System auxiliary = *auxiliary_basis;
  validate_auxiliary_geometry(auxiliary, "primary");
  std::optional<core::System> correlation_auxiliary;
  if (correlation_auxiliary_basis != nullptr) {
    if (descriptor.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_FULL_CUDA)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "separate correlation auxiliary basis requires full_cuda density fitting");
    correlation_auxiliary = *correlation_auxiliary_basis;
    validate_auxiliary_geometry(*correlation_auxiliary, "correlation");
  }
  if (static_cast<std::size_t>(descriptor.ccsd_frozen_core) >=
      static_cast<std::size_t>(system.electron_count / 2))
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "DF-RCCSD(T) frozen_core must be strictly less than occupied orbital count");
  if (!execution.cuda_requested()) {
    if (correlation_convergence(descriptor).relaxed())
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "CPU DF-RCCSD(T) requires the strict convergence profile");
    return prepare_uccsd_calculation_with_correlation_auxiliary(
        capabilities, context, system, descriptor, &auxiliary,
        correlation_auxiliary ? &*correlation_auxiliary : nullptr);
  }
  return std::make_unique<DfRccsdtPrepared>(capabilities, std::move(execution), system,
                                            std::move(auxiliary), std::move(correlation_auxiliary),
                                            descriptor);
}

std::unique_ptr<PreparedCalculation> prepare_df_rccsdt_calculation(
    const Capabilities& capabilities, core::ContextState& context, const core::System& system,
    const generativeqc_method_descriptor& descriptor, const core::System* auxiliary_basis) {
  return prepare_df_rccsdt_calculation_with_correlation_auxiliary(
      capabilities, context, system, descriptor, auxiliary_basis, nullptr);
}

}  // namespace generativeqc::methods::detail
