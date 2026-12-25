#include "methods/mp2_method.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <string_view>

#include "methods/batch_capabilities.hpp"
#include "methods/correlated_batch.hpp"
#include "methods/correlated_cuda_reference.hpp"
#include "methods/correlated_warm_reference.hpp"
#include "methods/correlation_convergence.hpp"
#include "methods/df_rccsdt_method.hpp"
#include "methods/provider_initialization_intent.hpp"
#include "methods/provider_initialization_lifetime.hpp"
#include "methods/ump2_method.hpp"
#include "molecule/basis.hpp"
#include "posthf/mp2_energy.hpp"
#include "posthf/mp2_force.hpp"
#include "runtime/df_progress_trace.hpp"
#include "scf/fock_prepared.hpp"
#include "scf/interaction_source_view.hpp"
#include "scf/mean_field.hpp"
#include "scf/rhf_source_handoff.hpp"
#if GENERATIVEQC_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

namespace generativeqc::methods::detail {
namespace {
#if GENERATIVEQC_HAS_CUDA
struct DeviceScope {
  int previous{};
  explicit DeviceScope(int device) {
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess)
      throw MethodError(GENERATIVEQC_STATUS_CUDA_ERROR, "cannot select MP2 CUDA device");
  }
  ~DeviceScope() { cudaSetDevice(previous); }
};
#endif
class Mp2Prepared final : public PreparedCalculation,
                          public ReferenceSeededCalculation,
                          public ProviderInitializationCloseable {
 public:
  Mp2Prepared(Capabilities caps, core::ContextState& context, core::System system,
              std::optional<core::System> auxiliary,
              std::optional<core::System> correlation_auxiliary, scf::ScfOptions options,
              std::size_t budget, std::size_t reference_capacity, double threshold,
              bool density_fitted, bool fitted_cuda, core::CorrelationConvergence convergence,
              std::size_t frozen_core)
      : PreparedCalculation(context.requested_backend, context.device_id),
        caps_(caps),
        context_(context),
        system_(std::move(system)),
        auxiliary_(std::move(auxiliary)),
        correlation_auxiliary_(std::move(correlation_auxiliary)),
        options_(options),
        budget_(budget),
        reference_capacity_(reference_capacity),
        threshold_(threshold),
        convergence_(convergence),
        density_fitted_(density_fitted),
        fitted_cuda_(fitted_cuda),
        frozen_core_(frozen_core),
        cuda_reference_plan_(options.reference_provider_initialization_owner) {}
  generativeqc_status close_provider_initialization_current(std::string& detail) override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!options_.reference_provider_initialization_owner) return GENERATIVEQC_STATUS_SUCCESS;
    const auto report = options_.reference_provider_initialization_owner->close_current();
    if (report.confirmed()) return GENERATIVEQC_STATUS_SUCCESS;
    detail = report.detail.empty() ? "physical reference close unavailable" : report.detail;
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  std::size_t atom_count() const noexcept override { return system_.atoms.size(); }
  const Capabilities& capabilities() const noexcept override { return caps_; }
  std::optional<generativeqc_correlation_diagnostic> correlation_diagnostic() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_;
  }
  void invalidate_result() override {
    std::lock_guard<std::mutex> lock(mutex_);
    last_.reset();
  }
  Result execute_seeded_reference(bool compute_forces, const scf::HfWarmState* seed, bool* fallback,
                                  std::optional<scf::HfWarmState>* candidate) override {
    return execute_with_reference_seed(compute_forces, seed, fallback, candidate);
  }

  Result execute_impl(bool compute_forces) override {
    return execute_with_reference_seed(compute_forces, nullptr, nullptr, nullptr);
  }
  Result execute_components_impl(bool compute_forces, unsigned components) override {
    if ((components && density_fitted_ && fitted_cuda_) || (components & ~kHfComponent))
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "MP2 companions require conventional or CPU DF RHF-MP2");
    return execute_with_reference_seed(compute_forces, nullptr, nullptr, nullptr, components);
  }

  void transfer_reference_execution_to(ReferenceSeededCalculation& target) override {
    auto* compatible = dynamic_cast<Mp2Prepared*>(&target);
    if (!compatible) throw std::logic_error("incompatible correlated reference owner");
    if (options_.reference_provider_initialization_owner ||
        compatible->options_.reference_provider_initialization_owner)
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "pending reference cannot transfer to another calculation");
    compatible->cuda_reference_plan_ = std::move(cuda_reference_plan_);
  }

  Result execute_with_reference_seed(bool compute_forces, const scf::HfWarmState* initial_state,
                                     bool* warm_start_fallback,
                                     std::optional<scf::HfWarmState>* retained_warm_state,
                                     unsigned components = 0) {
    std::lock_guard<std::mutex> lock(mutex_);
    runtime::df_progress::Scope trace("mp2_endpoint");
    last_.reset();
    if (warm_start_fallback) *warm_start_fallback = false;
    try {
      // The prior last-good seed must survive failure, and a candidate seed
      // stays live until the complete endpoint succeeds. Charge both numeric
      // payloads to every phase; warm-disabled execution retains its old budget.
      const auto warm_capacity =
          warm_reference::reservation_bytes(system_, initial_state, retained_warm_state != nullptr);
      if (warm_capacity >= budget_ || reference_capacity_ > budget_ - warm_capacity)
        throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                          "MP2 warm state and reference exceed numeric memory budget");
      const auto phase_budget = budget_ - warm_capacity;
      auto reference_capacity = posthf::checked_add(reference_capacity_, warm_capacity);
      auto reference_options = options_;
      reference_options.reference_memory_budget_bytes = phase_budget;
      reference_options.compute_forces =
          density_fitted_ && !fitted_cuda_ && compute_forces && (components & kHfComponent);
      const auto* initial_density = initial_state ? &initial_state->density : nullptr;
      const bool cuda = context_.requested_backend == GENERATIVEQC_BACKEND_CUDA;
      const bool execution_cuda = density_fitted_ ? fitted_cuda_ : cuda;
      if (!cuda && context_.requested_backend != GENERATIVEQC_BACKEND_CPU_REFERENCE)
        throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                          "MP2 requires an explicit CPU or CUDA backend");
      if (compute_forces && density_fitted_ && fitted_cuda_)
        throw MethodError(
            GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "CUDA RI-MP2 analytic forces are not implemented; select the explicit CPU RI route");
#if GENERATIVEQC_HAS_CUDA
      std::unique_ptr<DeviceScope> device_scope;
      if (options_.reference_provider_initialization_owner)
        options_.reference_provider_initialization_owner->begin_reference_replay();
      else if (execution_cuda)
        device_scope = std::make_unique<DeviceScope>(context_.device_id);
#else
      if (execution_cuda)
        throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "CUDA MP2 is not compiled");
#endif
      scf::PreparedFockPlan* prepared_exact = nullptr;
      const auto* source_override = std::getenv("GENERATIVEQC_MP2_REFERENCE_SOURCE");
      const bool share_reference_source =
          !source_override || std::string_view(source_override) != "0";
      std::shared_ptr<const integrals::ElectronInteractionSource> reference_source;
      scf::CudaRhfSourceHandoff source_handoff;
      bool reference_plan_reused = false;
      const auto run_reference = [&](const std::vector<double>* seed) {
        reference_source.reset();
        source_handoff = {};
        scf::ScfResult candidate;
        if (!density_fitted_ && !cuda) {
          if (!cpu_exact_plan_) {
            const auto strategy =
                scf::resolve_fock_build(scf::make_hf_fock_spec(scf::FockSpin::Restricted),
                                        scf::FockBackend::Cpu, options_.screening_tolerance);
            cpu_exact_plan_ = std::make_unique<scf::PreparedFockPlan>(system_, nullptr, strategy);
          }
          prepared_exact = cpu_exact_plan_.get();
          auto execution = reference_options;
          execution.resolved_fock_build = prepared_exact->strategy();
          candidate = scf::run_prepared_fock_strategy(*prepared_exact, execution, seed);
          reference_plan_reused = false;
        } else if (density_fitted_) {
          candidate =
              fitted_cuda_
                  ? scf::run_rhf_density_fitting_cuda(system_, *auxiliary_, reference_options,
                                                      context_.device_id, seed)
                  : scf::run_rhf_density_fitting(system_, *auxiliary_, reference_options, seed);
          reference_plan_reused = false;
        } else {
          bool attempt_reused = false;
          try {
            candidate = scf::run_rhf_cuda_cached(
                cuda_reference_plan_.slot(), system_, reference_options, context_.device_id, seed,
                &attempt_reused, share_reference_source ? &reference_source : nullptr,
                share_reference_source ? &source_handoff : nullptr);
          } catch (...) {
            reference_plan_reused = false;
            throw;
          }
          reference_plan_reused = attempt_reused;
        }
        return candidate;
      };

      auto hf = warm_reference::solve_reference(initial_density, scf::FockSpin::Restricted,
                                                warm_start_fallback, run_reference,
                                                "HF did not converge; no MP2 energy evaluated");

      reference_capacity =
          std::max(reference_capacity,
                   posthf::checked_add(hf.reference->numeric_capacity_bytes, warm_capacity));
      reference_capacity =
          std::max(reference_capacity,
                   posthf::checked_add(source_handoff.numeric_peak_bytes, warm_capacity));
      // Keep one source owner, as in CC: only a unique resident source can
      // return its executable to the warm cache after the complete endpoint.
      source_handoff.source.reset();
      auto* reference_plan = !density_fitted_ && cuda ? cuda_reference_plan_.slot() : nullptr;

      if (retained_warm_state) {
        // Preserve #1701: CUDA exports its immutable reference density, while
        // the iterative CPU vector transfers its existing allocation. A ternary
        // with the const reference would introduce an extra temporary/copy.
        if (hf.density.empty())
          *retained_warm_state =
              warm_reference::capture(system_, hf.reference->density, hf.energy, hf.energy_change,
                                      hf.density_rms, static_cast<int>(hf.iterations));
        else
          *retained_warm_state =
              warm_reference::capture(system_, std::move(hf.density), hf.energy, hf.energy_change,
                                      hf.density_rms, static_cast<int>(hf.iterations));
      }
      const auto& ref = *hf.reference;
      // Release the iterative density. The exact CPU prepared owner remains
      // alive when present so correlation can borrow its already-built ERIs.
      hf.density.clear();
      hf.density.shrink_to_fit();
      std::unique_ptr<posthf::RawSource> raw_source;
      std::unique_ptr<posthf::RawSource> corr_raw_source;
      std::optional<scf::PreparedFockInteractionSourceView> prepared_source;
      const integrals::ElectronInteractionSource* conventional_source = nullptr;
      if (prepared_exact) {
        prepared_source.emplace(*prepared_exact);
        conventional_source = &*prepared_source;
      }
      const auto prepare_source = [&] {
        if (reference_source && !density_fitted_) {
          conventional_source = reference_source.get();
          return;
        }
        if ((!prepared_exact || density_fitted_) && !raw_source)
          raw_source =
              std::make_unique<posthf::RawSource>(system_, auxiliary_ ? &*auxiliary_ : nullptr);
        if (density_fitted_ && correlation_auxiliary_ && !corr_raw_source)
          corr_raw_source = std::make_unique<posthf::RawSource>(system_, &*correlation_auxiliary_);
        if (raw_source) conventional_source = raw_source.get();
      };
      Result result;
      std::size_t component_capacity = 0;
      std::size_t component_peak = 0;
      const auto run_phase = [&](auto&& operation) {
        return run_with_cuda_reference_budget(
            reference_plan, phase_budget, options_.reference_provider_initialization_owner,
            [&](std::size_t) {
              const auto run_current = [&]() -> decltype(auto) {
                return run_with_cuda_reference_capacity(
                    reference_plan, phase_budget, [&](std::size_t available) -> decltype(auto) {
                      if (component_capacity >= available)
                        throw std::length_error("MP2 companion outputs exhaust the memory budget");
                      return operation(available - component_capacity);
                    });
              };
              try {
                return run_current();
              } catch (const std::length_error& error) {
                if (!reference_source && !prepared_source) throw;
                runtime::df_progress::Scope::label("mp2_reference_source_memory_error",
                                                   error.what());
              } catch (const std::bad_alloc&) {
                if (!reference_source && !prepared_source) throw;
                runtime::df_progress::Scope::label("mp2_reference_source_memory_error",
                                                   "allocation");
              }
              // Optional source residency must not reject a previously
              // admitted endpoint. Unwind phase-local work, release the source
              // once, then reconstruct the bounded compatibility provider.
              conventional_source = nullptr;
              reference_source.reset();
              if (prepared_source) {
                // Destroy the borrowing view before its prepared integral owner.
                prepared_source.reset();
                cpu_exact_plan_.reset();
                prepared_exact = nullptr;
                runtime::df_progress::Scope::label("mp2_cpu_reference_source_fallback", "memory");
              }
              runtime::df_progress::Scope::label("mp2_reference_source_fallback", "memory");
              // Source destruction may return its still-live bucket (including
              // A) to the cache. Re-read that reservation before the retry.
              return run_current();
            });
      };
      if (components & kHfComponent) {
        result.hf_component.emplace();
        result.hf_component->energy = ref.energy;
        if (compute_forces) {
          if (density_fitted_) {
            result.hf_component->forces = std::move(hf.forces);
            component_capacity =
                posthf::checked_mul(result.hf_component->forces.capacity(), sizeof(double));
          } else {
            auto force = run_phase([&](std::size_t correlation_budget) {
              prepare_source();
              return mp2::reference_force(ref, *conventional_source, correlation_budget, cuda,
                                          context_.device_id);
            });
            component_peak = posthf::checked_add(
                force.planned_endpoint_peak_bytes,
                posthf::checked_add(warm_capacity, cuda_reference_plan_.retained_numeric_bytes()));
            result.hf_component->forces = std::move(force.forces);
            component_capacity =
                posthf::checked_mul(result.hf_component->forces.capacity(), sizeof(double));
          }
        }
      }
      // Build optional primal blocks before energy, not after it: a small
      // occupied/virtual tile must not trigger another complete AO^4 scan.
      // The same immutable frame and symmetry cover serve the force consumer.
      struct PrimalCache {
        std::array<std::vector<double>, 6> blocks;
        std::size_t bytes{}, peak{};
        bool force_cover{};
      };
      PrimalCache cache;
      const auto clear_force_cache_allocation_error = [] {
#if GENERATIVEQC_HAS_CUDA
        // A refused optional CUDA allocation leaves the runtime's last-error
        // slot set. Consume only that expected status before bounded replay;
        // an unrelated asynchronous/backend error must still propagate.
        const auto error = cudaGetLastError();
        if (error != cudaSuccess && error != cudaErrorMemoryAllocation)
          throw MethodError(GENERATIVEQC_STATUS_CUDA_ERROR, cudaGetErrorString(error));
#endif
      };
      const auto* cache_override = std::getenv("GENERATIVEQC_MP2_FORCE_MO_CACHE");
      const auto* energy_cache_override = std::getenv("GENERATIVEQC_MP2_ENERGY_MO_CACHE");
      const auto* energy_tiling_override = std::getenv("GENERATIVEQC_MP2_ENERGY_SOURCE_TILING");
      const bool cache_energy =
          (!energy_cache_override || std::string_view(energy_cache_override) != "0") &&
          (!energy_tiling_override || std::string_view(energy_tiling_override) != "0");
      const auto* force_tiling_override = std::getenv("GENERATIVEQC_MP2_FORCE_SOURCE_TILING");
      const bool cache_forces =
          compute_forces && (!cache_override || std::string_view(cache_override) != "0") &&
          (!force_tiling_override || std::string_view(force_tiling_override) != "0");
      if (cuda && !density_fitted_ && (cache_forces || cache_energy)) {
        const auto build_cache = [&](bool force_cover) {
          return run_phase([&](std::size_t correlation_budget) {
            prepare_source();
            if (!conventional_source->supports_device_read(
                    integrals::ElectronInteractionOperator::eri, context_.device_id))
              return PrimalCache{};
            const auto occupied_count = ref.nocc;
            const auto virtual_count = ref.nbf - occupied_count;
            const std::array<std::array<std::size_t, 4>, 6> all_shapes{{
                {occupied_count, virtual_count, occupied_count, virtual_count},
                {occupied_count, occupied_count, virtual_count, virtual_count},
                {occupied_count, virtual_count, occupied_count, occupied_count},
                {occupied_count, virtual_count, virtual_count, virtual_count},
                {occupied_count, occupied_count, occupied_count, occupied_count},
                {virtual_count, virtual_count, virtual_count, virtual_count},
            }};
            const auto shapes = std::span(all_shapes).first(force_cover ? 6 : 1);
            std::size_t cache_bytes = 0;
            for (const auto& shape : shapes) {
              std::size_t elements = 1;
              for (const auto extent : shape) elements = posthf::checked_mul(elements, extent);
              cache_bytes =
                  posthf::checked_add(cache_bytes, posthf::checked_mul(elements, sizeof(double)));
            }
            // Reserve at most a quarter for optional primal storage. Complete
            // force admission still checks its real remaining phase budget.
            if (cache_bytes > correlation_budget / 4) return PrimalCache{};
            try {
              std::size_t selected_axis = 0, peak = 0;
              for (std::size_t axis = ref.nbf; axis > 0; --axis) {
                try {
                  posthf::NativeBlockProvider candidate(
                      *conventional_source, ref, correlation_budget, static_cast<unsigned>(axis),
                      posthf::AOTileDomain::Basis);
                  const auto candidate_peak = candidate.batch_bytes(shapes, true);
                  if (candidate_peak > correlation_budget) continue;
                  selected_axis = axis;
                  peak = candidate_peak;
                  break;
                } catch (const std::length_error&) {
                  continue;
                }
              }
              if (!selected_axis) return PrimalCache{};
              std::vector<std::size_t> occupied(occupied_count), virtuals(virtual_count);
              std::iota(occupied.begin(), occupied.end(), 0);
              std::iota(virtuals.begin(), virtuals.end(), occupied_count);
              std::vector<posthf::MOSlots> requests{
                  {occupied, virtuals, occupied, virtuals},
                  {occupied, occupied, virtuals, virtuals},
                  {occupied, virtuals, occupied, occupied},
                  {occupied, virtuals, virtuals, virtuals},
                  {occupied, occupied, occupied, occupied},
                  {virtuals, virtuals, virtuals, virtuals},
              };
              requests.resize(shapes.size());
              PrimalCache candidate;
              candidate.peak = peak;
              candidate.force_cover = force_cover;
              posthf::NativeBlockProvider producer(*conventional_source, ref, correlation_budget,
                                                   static_cast<unsigned>(selected_axis),
                                                   posthf::AOTileDomain::Basis);
              posthf::ProviderWork work;
              auto blocks = producer.get_many(requests, true, context_.device_id, nullptr, &work);
              for (std::size_t index = 0; index < requests.size(); ++index) {
                candidate.blocks[index] = std::move(blocks[index]);
                candidate.bytes = posthf::checked_add(
                    candidate.bytes,
                    posthf::checked_mul(candidate.blocks[index].capacity(), sizeof(double)));
                if (candidate.bytes > cache_bytes)
                  throw std::length_error("MP2 primal cache exceeds its admitted capacity");
              }
              runtime::df_progress::Scope::number("mp2_primal_source_scans", work.source_scans);
              runtime::df_progress::Scope::number("mp2_primal_source_values", work.source_values);
              return candidate;
            } catch (const std::length_error&) {
              clear_force_cache_allocation_error();
              return PrimalCache{};
            } catch (const std::bad_alloc&) {
              clear_force_cache_allocation_error();
              return PrimalCache{};
            }
          });
        };
        cache = build_cache(cache_forces);
        if (!cache.bytes && cache_forces && cache_energy) cache = build_cache(false);
      }
      auto completed_phase_capacity = std::max(
          component_peak,
          posthf::checked_add(
              cache.peak, posthf::checked_add(
                              component_capacity,
                              posthf::checked_add(warm_capacity,
                                                  cuda_reference_plan_.retained_numeric_bytes()))));
      const auto corr = run_phase([&](std::size_t correlation_budget) {
        prepare_source();
        runtime::df_progress::Scope::number(
            "mp2_energy_device_source",
            conventional_source &&
                conventional_source->supports_device_read(
                    integrals::ElectronInteractionOperator::eri, context_.device_id));
        if (cache.bytes >= correlation_budget) cache = {};
        runtime::df_progress::Scope::number("mp2_energy_mo_cache_bytes", cache.bytes);
        const auto evaluate = [&] {
          if (density_fitted_) {
            const auto& df_corr_source = corr_raw_source ? *corr_raw_source : *raw_source;
            return mp2::density_fitted_energy(ref, df_corr_source, correlation_budget, threshold_,
                                              options_.density_fitting_relative_threshold, 8,
                                              fitted_cuda_, context_.device_id, frozen_core_);
          }
          return mp2::conventional_energy(ref, *conventional_source,
                                          correlation_budget - cache.bytes, threshold_, 8, cuda,
                                          context_.device_id, cache.blocks[0], frozen_core_);
        };
        auto energy = [&] {
          try {
            return evaluate();
          } catch (const std::length_error&) {
            if (!cache.bytes) throw;
          } catch (const std::bad_alloc&) {
            if (!cache.bytes) throw;
          }
          cache = {};
          clear_force_cache_allocation_error();
          runtime::df_progress::Scope::number("mp2_energy_mo_cache_bytes", 0);
          return evaluate();
        }();
        energy.numeric_capacity_bytes =
            posthf::checked_add(energy.numeric_capacity_bytes, cache.bytes);
        return energy;
      });
      // Preserve completed simultaneous peaks if a later phase retires the
      // optional reference executable or borrowed source.
      completed_phase_capacity = std::max(
          completed_phase_capacity,
          posthf::checked_add(
              posthf::checked_add(corr.numeric_capacity_bytes, component_capacity),
              posthf::checked_add(warm_capacity, cuda_reference_plan_.retained_numeric_bytes())));
      result.energy = ref.energy + corr.opposite_spin + corr.same_spin;
      if (!std::isfinite(result.energy)) throw std::runtime_error("nonfinite MP2 total energy");
      std::optional<mp2::ConventionalForceResult> force_diagnostic;
      const bool force_started_with_reference_plan = cuda_reference_plan_.get() != nullptr ||
                                                     reference_source != nullptr ||
                                                     prepared_source.has_value();
      if (compute_forces) {
        if (!cuda && !share_reference_source) {
          prepared_source.reset();
          cpu_exact_plan_.reset();
          prepared_exact = nullptr;
          conventional_source = nullptr;
        }
        response::GmresOptions response_options;
        response_options.relative_tolerance = 1e-10;
        response_options.absolute_tolerance = convergence_.response_solve();
        response_options.restart = 30;
        response_options.max_iterations = 200;
        if (!cache.force_cover) cache = {};
        force_diagnostic = run_phase([&](std::size_t correlation_budget) {
          prepare_source();
          runtime::df_progress::Scope::number("mp2_force_cpu_prepared_source",
                                              !cuda && prepared_source.has_value());
          runtime::df_progress::Scope::number("mp2_force_source_retained_bytes",
                                              conventional_source->retained_numeric_bytes());
          runtime::df_progress::Scope::number(
              "mp2_force_device_source",
              conventional_source &&
                  conventional_source->supports_device_read(
                      integrals::ElectronInteractionOperator::eri, context_.device_id));
          if (cache.bytes) {
            try {
              if (cache.bytes >= correlation_budget)
                throw std::length_error("MP2 force cache exhausts its phase budget");
              response_options.max_workspace_bytes = correlation_budget - cache.bytes;
              const std::array<posthf::BorrowedMOBlock, 6> blocks{{
                  {{false, true, false, true}, cache.blocks[0]},
                  {{false, false, true, true}, cache.blocks[1]},
                  {{false, true, false, false}, cache.blocks[2]},
                  {{false, true, true, true}, cache.blocks[3]},
                  {{false, false, false, false}, cache.blocks[4]},
                  {{true, true, true, true}, cache.blocks[5]},
              }};
              auto force = mp2::conventional_force_cuda(
                  ref, *conventional_source, correlation_budget - cache.bytes, threshold_, 1e-10,
                  response_options, context_.device_id, cache.blocks[0], blocks, frozen_core_);
              force.planned_endpoint_peak_bytes =
                  posthf::checked_add(force.planned_endpoint_peak_bytes, cache.bytes);
              force.measured_endpoint_peak_bytes = 0;
              runtime::df_progress::Scope::number("mp2_force_mo_cache_bytes", cache.bytes);
              return force;
            } catch (const std::length_error&) {
              cache = {};
              clear_force_cache_allocation_error();
            } catch (const std::bad_alloc&) {
              cache = {};
              clear_force_cache_allocation_error();
            }
          }
          runtime::df_progress::Scope::number("mp2_force_mo_cache_bytes", 0);
          response_options.max_workspace_bytes = correlation_budget;
          return density_fitted_
                     ? mp2::density_fitted_force_cpu(
                           ref, *raw_source, correlation_budget, threshold_,
                           options_.density_fitting_relative_threshold, 1e-10, response_options,
                           corr_raw_source.get(), frozen_core_)
                     : (cuda ? mp2::conventional_force_cuda(
                                   ref, *conventional_source, correlation_budget, threshold_, 1e-10,
                                   response_options, context_.device_id, {}, {}, frozen_core_)
                             : mp2::conventional_force_cpu(ref, *conventional_source,
                                                           correlation_budget, threshold_, 1e-10,
                                                           response_options, {}, {}, frozen_core_));
        });
        result.forces = force_diagnostic->forces;
      }
      result.convergence = {hf.iterations, hf.energy_change, ref.commutator_residual, true};
      const bool executed_cuda = execution_cuda;
      result.executed_backend =
          executed_cuda ? GENERATIVEQC_BACKEND_CUDA : GENERATIVEQC_BACKEND_CPU_REFERENCE;
      generativeqc_correlation_diagnostic diagnostic{};
      diagnostic.struct_size = sizeof(generativeqc_correlation_diagnostic);
      diagnostic.abi_version = GENERATIVEQC_ABI_VERSION;
      diagnostic.reference_energy = ref.energy;
      diagnostic.opposite_spin_energy = corr.opposite_spin;
      diagnostic.same_spin_energy = corr.same_spin;
      diagnostic.minimum_absolute_denominator = corr.minimum_denominator;
      diagnostic.reference_residual = ref.commutator_residual;
      diagnostic.numeric_capacity_bytes = std::max(reference_capacity, completed_phase_capacity);
      diagnostic.energy_tile_count = corr.tiles;
      diagnostic.mo_host_staging = executed_cuda && !density_fitted_ ? 1 : 0;
      diagnostic.reference_execution_plan_reused = reference_plan_reused ? 1 : 0;
      diagnostic.reference_execution_plan_owned_device_bytes =
          cuda_reference_plan_.owned_device_bytes();
      last_ = diagnostic;
      last_->correlation_owned_device_bytes = corr.metrics.owned_device_bytes;
      last_->correlation_provider_retained_bytes = corr.metrics.provider_retained_bytes;
      last_->mo_transfer_bytes = corr.mo_transfer_bytes;
      last_->host_to_device_ms = corr.metrics.input_ms;
      last_->device_to_host_ms = corr.metrics.output_ms;
      last_->transform_library_ms = corr.metrics.library_ms;
      last_->tensor_kernel_ms = corr.metrics.kernel_ms;
      std::copy_n(corr.equation_hash, 64, last_->equation_hash);
      if (force_diagnostic) {
        last_->response_iterations = force_diagnostic->response.iterations;
        last_->response_restarts = force_diagnostic->response.restarts;
        last_->response_absolute_residual = force_diagnostic->response.residual_norm;
        last_->response_relative_residual = force_diagnostic->response.relative_residual;
        last_->response_workspace_bytes = force_diagnostic->response.workspace_bytes;
        last_->measured_response_workspace_peak_bytes =
            force_diagnostic->response.measured_workspace_peak_bytes;
        last_->response_workspace_allocation_count =
            force_diagnostic->response.workspace_allocation_count;
        last_->derivative_workspace_bytes = force_diagnostic->derivative_workspace_bytes;
        last_->planned_endpoint_peak_bytes = std::max<std::uint64_t>(
            last_->numeric_capacity_bytes,
            posthf::checked_add(
                posthf::checked_add(force_diagnostic->planned_endpoint_peak_bytes,
                                    posthf::checked_add(warm_capacity, component_capacity)),
                cuda_reference_plan_.retained_numeric_bytes()));
        // External warm/plan reservations are not part of the force allocator
        // telemetry. Keep the whole-endpoint measurement unknown when either
        // owner was live beside the force phase, including a failed attempt
        // that retired the plan before the successful force retry.
        last_->measured_endpoint_peak_bytes = warm_capacity || force_started_with_reference_plan
                                                  ? 0
                                                  : force_diagnostic->measured_endpoint_peak_bytes;
        last_->numeric_capacity_bytes =
            std::max(last_->numeric_capacity_bytes, last_->planned_endpoint_peak_bytes);
        last_->force_provenance_flags = density_fitted_ ? 0x5 : 0x7;
        constexpr char conventional_response_hash[] = "rhf-canonical-response-v1";
        constexpr char fitted_response_hash[] = "rhf-df-canonical-response-v1";
        if (density_fitted_)
          std::copy_n(fitted_response_hash, sizeof(fitted_response_hash),
                      last_->response_operator_hash);
        else
          std::copy_n(conventional_response_hash, sizeof(conventional_response_hash),
                      last_->response_operator_hash);
      }
      // Do this after peak accounting: the provider already charges a
      // source-owned executable, so charging it again after reclaim would
      // double-count the completed force phase. All source reads are drained.
      if (cuda && reference_source) {
        conventional_source = nullptr;
        (void)scf::reclaim_rhf_cuda_reference_plan(cuda_reference_plan_.slot(), reference_source);
        last_->reference_execution_plan_owned_device_bytes =
            cuda_reference_plan_.owned_device_bytes();
      }
      return result;
    } catch (const std::length_error& e) {
      throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY, e.what());
    }
  }

 private:
  Capabilities caps_;
  core::ContextState& context_;
  core::System system_;
  std::optional<core::System> auxiliary_;
  std::optional<core::System> correlation_auxiliary_;
  scf::ScfOptions options_;
  std::size_t budget_;
  std::size_t reference_capacity_;
  double threshold_;
  core::CorrelationConvergence convergence_;
  bool density_fitted_{};
  bool fitted_cuda_{};
  std::size_t frozen_core_{};
  std::unique_ptr<scf::PreparedFockPlan> cpu_exact_plan_;
  CorrelatedCudaReferencePlan cuda_reference_plan_;
  std::optional<generativeqc_correlation_diagnostic> last_;
  mutable std::mutex mutex_;
};

}  // namespace

generativeqc_status validate_mp2_system(generativeqc_method, const core::System& system,
                                        std::string& detail) {
  if (system.shells.empty()) {
    detail = "canonical MP2 requires an explicit Gaussian orbital basis";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (std::any_of(system.shells.begin(), system.shells.end(),
                  [](const auto& shell) { return shell.angular_momentum > 4; })) {
    detail =
        "canonical MP2 orbital metadata supports through g; execution admission is "
        "reference-specific";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  if (system.multiplicity != 1 || system.electron_count <= 0 || system.electron_count % 2) {
    detail = "MP2 supports real closed-shell RHF only";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  if (static_cast<std::size_t>(system.electron_count / 2) >= molecule::ao_count(system)) {
    detail = "MP2 reference requires a nonempty virtual space";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}

namespace {
std::unique_ptr<PreparedCalculation> prepare_mp2_calculation_impl(
    const Capabilities& caps, core::ContextState& context, const core::System& system,
    const generativeqc_method_descriptor& d, const core::System* auxiliary_basis,
    const core::System* correlation_auxiliary_basis,
    std::optional<scf::ProviderInitializationIntent> pending) {
  if (pending) require_provider_initialization_intent_scope(context, system, d);
  const auto density_fitting_mode = d.density_fitting_mode;
  const bool context_cuda = context.requested_backend == GENERATIVEQC_BACKEND_CUDA;
  if (density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CORRELATION_CUDA) {
    if (!context_cuda) return prepare_ump2_calculation(caps, context, system, d, auxiliary_basis);
    return prepare_df_rccsdt_calculation_with_correlation_auxiliary(
        caps, context, system, d, auxiliary_basis, correlation_auxiliary_basis);
  }
  if (density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_FULL_CUDA && context_cuda)
    return prepare_df_rccsdt_calculation_with_correlation_auxiliary(
        caps, context, system, d, auxiliary_basis, correlation_auxiliary_basis);
  if (std::any_of(system.shells.begin(), system.shells.end(),
                  [](const auto& shell) { return shell.angular_momentum > 3; }))
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "orbital g MP2 requires the qualified CUDA full-DF reference");
  if (density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE &&
      density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE &&
      density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_CUDA &&
      density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_FULL_CUDA &&
      density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_AUTO)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "unknown RI-MP2 execution mode");
  const bool density_fitted = density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE;
  if (density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CUDA && !context_cuda)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "CUDA RI-MP2 requires a CUDA execution context");
  const bool fitted_cuda = density_fitted && context_cuda &&
                           density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
  if (d.screening_tolerance != 0)
    throw std::invalid_argument(
        "canonical MP2 requires unscreened integrals (screening_tolerance=0)");
  if (d.precision_mode != GENERATIVEQC_PRECISION_FP64 &&
      d.precision_mode != GENERATIVEQC_PRECISION_AUTO)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "unknown floating-point precision mode");
  if (d.precision_mode != GENERATIVEQC_PRECISION_FP64)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "canonical MP2 requires FP64 precision");
  const auto nocc_full = static_cast<std::size_t>(system.electron_count / 2);
  const auto frozen_core = static_cast<std::size_t>(d.ccsd_frozen_core);
  if (frozen_core >= nocc_full)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "MP2 frozen_core must be strictly less than the number of occupied orbitals");
  std::optional<core::System> auxiliary;
  std::optional<core::System> correlation_auxiliary;
  const auto validate_and_normalize_aux = [&](core::System& candidate) {
    if (candidate.atoms.size() != system.atoms.size())
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "RI-MP2 auxiliary basis must contain the same atoms");
    for (std::size_t atom = 0; atom < system.atoms.size(); ++atom) {
      if (candidate.atoms[atom].atomic_number != system.atoms[atom].atomic_number ||
          candidate.atoms[atom].position != system.atoms[atom].position)
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          "RI-MP2 auxiliary basis must share the orbital geometry");
    }
    for (const auto& shell : candidate.shells) {
      if (shell.atom_index >= system.atoms.size())
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          "RI-MP2 auxiliary shell atom is out of range");
    }
    candidate.atoms = system.atoms;
    candidate.charge = system.charge;
    candidate.multiplicity = system.multiplicity;
    candidate.electron_count = system.electron_count;
  };
  if (density_fitted) {
    if (d.density_fitting_auxiliary_basis != nullptr && auxiliary_basis == nullptr)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "auxiliary basis must be resolved at the API boundary");
    if (correlation_auxiliary_handle(d) != nullptr && correlation_auxiliary_basis == nullptr)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "correlation auxiliary basis must be resolved at the API boundary");
    if (correlation_auxiliary_basis != nullptr && d.density_fitting_auxiliary_basis == nullptr)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "correlation_auxiliary_basis requires an explicit primary auxiliary basis");
    auxiliary = d.density_fitting_auxiliary_basis ? *auxiliary_basis : system;
    validate_and_normalize_aux(*auxiliary);
    if (correlation_auxiliary_basis != nullptr) {
      correlation_auxiliary = *correlation_auxiliary_basis;
      validate_and_normalize_aux(*correlation_auxiliary);
    }
  } else if (d.density_fitting_auxiliary_basis || correlation_auxiliary_handle(d)) {
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "an auxiliary basis requires an explicit RI-MP2 mode");
  }
  std::size_t budget =
      d.correlation_memory_budget_bytes ? d.correlation_memory_budget_bytes : 256ULL << 20;
  if (budget > static_cast<std::uint64_t>(INT64_MAX))
    throw std::invalid_argument("MP2 budget exceeds signed-64-bit numeric capacity");
  const double threshold = d.mp2_denominator_threshold != 0 ? d.mp2_denominator_threshold : 1e-10;
  if (!std::isfinite(threshold) || threshold <= 0)
    throw std::invalid_argument("invalid MP2 denominator threshold");
  if (!std::isfinite(d.energy_tolerance) || d.energy_tolerance < 0 ||
      !std::isfinite(d.density_tolerance) || d.density_tolerance < 0)
    throw std::invalid_argument("invalid MP2 reference convergence threshold");
  scf::ScfOptions options;
  const auto convergence = correlation_convergence(d);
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
  options.reference_provider_initialization_intent = pending;
#if GENERATIVEQC_HAS_CUDA
  if (pending)
    options.reference_provider_initialization_owner =
        scf::make_pending_reference_provider_owner(*pending, context.device_id, budget, budget);
#else
  if (pending) throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "CUDA MP2 is not compiled");
#endif
  options.density_fitting_mode = density_fitting_mode;
  options.density_fitting_relative_threshold =
      d.density_fitting_relative_threshold != 0 ? d.density_fitting_relative_threshold : 1e-10;
  const std::size_t requested_density_fitting_budget = d.density_fitting_memory_budget_bytes;
  if (!(options.density_fitting_relative_threshold > 0.0) ||
      !(options.density_fitting_relative_threshold < 1.0) ||
      !std::isfinite(options.density_fitting_relative_threshold))
    throw std::invalid_argument("RI-MP2 metric threshold must lie in (0,1)");
  const bool cpu_conventional_reference =
      !density_fitted && context.requested_backend == GENERATIVEQC_BACKEND_CPU_REFERENCE;
  const std::size_t standalone_reference_capacity =
      posthf::rhf_reference_capacity(system, options.diis_history, cpu_conventional_reference);
  if (standalone_reference_capacity > budget)
    throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                      "MP2 bounded reference exceeds numeric memory budget");
  if (fitted_cuda) {
    if (standalone_reference_capacity == budget)
      throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                        "RI-MP2 CUDA reference leaves no density-fitting plan budget");
    const std::size_t remaining = budget - standalone_reference_capacity;
    options.density_fitting_memory_budget_bytes =
        requested_density_fitting_budget == 0
            ? remaining
            : std::min(requested_density_fitting_budget, remaining);
  } else {
    options.density_fitting_memory_budget_bytes =
        requested_density_fitting_budget == 0 ? budget
                                              : std::min(requested_density_fitting_budget, budget);
  }
  // The CPU RI oracle materializes raw/public three-center tensors and
  // therefore retains its established complete-tensor admission bound. CUDA
  // RI-MP2 generates/whitens bounded device rows and plans B blocks separately;
  // applying the CPU bound here would make that bounded production route
  // unreachable before its own exact planner can run.
  if (density_fitted && !fitted_cuda) {
    const auto active_nocc = nocc_full - frozen_core;
    if (posthf::ri_mp2_capacity(system, *auxiliary, active_nocc) > budget ||
        (correlation_auxiliary &&
         posthf::ri_mp2_capacity(system, *correlation_auxiliary, active_nocc) > budget))
      throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                        "RI-MP2 reference and correlation exceed numeric memory budget");
  }
  const std::size_t reference_capacity =
      density_fitted && !fitted_cuda
          ? posthf::ri_mp2_reference_capacity(system, *auxiliary, options.diis_history)
      : fitted_cuda ? posthf::checked_add(standalone_reference_capacity,
                                          options.density_fitting_memory_budget_bytes)
                    : standalone_reference_capacity;
  if (reference_capacity > budget)
    throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                      "RI-MP2 DF reference state exceeds numeric memory budget");
  return std::make_unique<Mp2Prepared>(
      caps, context, system, std::move(auxiliary), std::move(correlation_auxiliary), options,
      budget, reference_capacity, threshold, density_fitted, fitted_cuda, convergence, frozen_core);
}

}  // namespace

std::unique_ptr<PreparedCalculation> prepare_mp2_calculation_with_correlation_auxiliary(
    const Capabilities& caps, core::ContextState& context, const core::System& system,
    const generativeqc_method_descriptor& descriptor, const core::System* auxiliary,
    const core::System* correlation_auxiliary) {
  return prepare_mp2_calculation_impl(caps, context, system, descriptor, auxiliary,
                                      correlation_auxiliary, {});
}

std::unique_ptr<PreparedCalculation> prepare_mp2_calculation(
    const Capabilities& caps, core::ContextState& context, const core::System& system,
    const generativeqc_method_descriptor& descriptor, const core::System* auxiliary) {
  return prepare_mp2_calculation_impl(caps, context, system, descriptor, auxiliary, nullptr, {});
}

void prepare_mp2_calculation_with_provider_initialization_intent_into(
    const Capabilities& caps, core::ContextState& context, const core::System& system,
    const generativeqc_method_descriptor& descriptor, const core::System* auxiliary,
    scf::ProviderInitializationIntent pending, std::unique_ptr<PreparedCalculation>& destination) {
  if (destination) throw std::invalid_argument("pending MP2 destination is already occupied");
  // The common factory constructs metadata/inert ownership only. The retained
  // destination is published before execute can create the first CUDA resource.
  destination =
      prepare_mp2_calculation_impl(caps, context, system, descriptor, auxiliary, nullptr, pending);
}

std::unique_ptr<PreparedBatch> prepare_mp2_batch(const Capabilities& capabilities,
                                                 core::ContextState& context,
                                                 std::vector<core::System> systems,
                                                 const generativeqc_method_descriptor& descriptor,
                                                 generativeqc_batch_flags flags,
                                                 const core::System*) {
  const bool warm_starts_enabled = (flags & GENERATIVEQC_BATCH_ENABLE_WARM_STARTS) != 0;
  constexpr generativeqc_batch_flags profiling_flags =
      GENERATIVEQC_BATCH_ENABLE_SHELL_CLASS_PROFILING |
      GENERATIVEQC_BATCH_ENABLE_INACTIVE_EIGENSOLVER_PROFILING;
  if ((flags & profiling_flags) != 0)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "MP2 batch does not support profiling");
  if ((flags & ~(GENERATIVEQC_BATCH_ENABLE_WARM_STARTS | profiling_flags)) != 0)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "unsupported MP2 batch flag");
  const auto density_fitting_mode = descriptor.density_fitting_mode;
  if (density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "MP2 batch supports conventional correlation only");
  if (descriptor.density_fitting_auxiliary_basis)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "conventional MP2 batch does not accept an auxiliary basis");
  return prepare_correlated_batch(capabilities, context, std::move(systems), descriptor,
                                  warm_starts_enabled, prepare_mp2_calculation, "MP2",
                                  GENERATIVEQC_METHOD_RHF, true, false);
}
}  // namespace generativeqc::methods::detail
