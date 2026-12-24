#include "scf/fock_prepared.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>

#include "generativeqc/generativeqc.hpp"
#include "molecule/basis.hpp"
#include "runtime/df_progress_trace.hpp"
#include "runtime/resource_usage.hpp"
#if GENERATIVEQC_HAS_CUDA
#include <cuda_runtime_api.h>

#include "runtime/cuda_stack_lease.hpp"
#endif
#include "scf/cuda/df_source_domain.hpp"
#include "scf/cuda/df_spin_domain.hpp"
#include "scf/cuda/rhf_policy.hpp"
#include "scf/cuda_density_fitting_eigen.hpp"
#include "scf/cuda_density_fitting_integrals.hpp"
#include "scf/cuda_density_fitting_md.hpp"
#include "scf/df_fock_capacity.hpp"
#include "scf/df_response_weights.hpp"
#include "scf/explicit_integral_backend.hpp"
#include "scf/initial_guess/density.hpp"
#include "scf/initial_guess/overlap.hpp"

namespace generativeqc::scf {
namespace {
constexpr std::size_t kDefaultDeviceBudget = 256U * 1024U * 1024U;
struct CompactKsPackingDeclined {};

generativeqc_status build_cuda_one_electron_integrals_bounded_stack(
    int device, const core::System& system, integrals::IntegralData& output, std::string& detail,
    bool include_derivatives, bool include_nuclear_derivatives) {
#if GENERATIVEQC_HAS_CUDA
  if (include_derivatives && device >= 0) {
    // Explicit 1e derivative export launches high-frame Dual kernels; reclaim launch-time
    // per-thread stack backing above entry/lease floors immediately on scope exit (#3531).
    int previous_device = -1;
    const bool restore_device =
        cudaGetDevice(&previous_device) == cudaSuccess && previous_device != device;
    if (cudaSetDevice(device) == cudaSuccess) {
      generativeqc_status status = GENERATIVEQC_STATUS_SUCCESS;
      {
        runtime::CudaStackGrowthScope stack_growth;
        static_cast<void>(stack_growth.begin());
        status = build_cuda_one_electron_integrals(
            device, system, output, detail, include_derivatives, include_nuclear_derivatives);
      }
      if (restore_device) static_cast<void>(cudaSetDevice(previous_device));
      return status;
    }
  }
#endif
  return build_cuda_one_electron_integrals(device, system, output, detail, include_derivatives,
                                           include_nuclear_derivatives);
}

bool has_full_range_exact_values(const FockBuildSpec& spec) {
  return (spec.coulomb.present && spec.coulomb.approximation == FockApproximation::Exact) ||
         (spec.exchange.present && spec.exchange.approximation == FockApproximation::Exact &&
          spec.exchange.op == FockOperator::FullRange);
}

bool is_full_range_exact_cpu_values(const ResolvedFockBuild& strategy) {
  const auto& spec = strategy.spec;
  const auto packable = [](const FockTermSpec& term) {
    return !term.present ||
           (term.approximation == FockApproximation::Exact && term.op == FockOperator::FullRange);
  };
  return strategy.backend == FockBackend::Cpu && !spec.derivative_order &&
         has_full_range_exact_values(spec) && packable(spec.coulomb) && packable(spec.exchange);
}

void validate_packed_eri_request(const ResolvedFockBuild& strategy,
                                 CpuPackedEriPreparation request) {
  if (!request.maximum_bytes ||
      (request.contraction != PackedEriContraction::Ordered &&
       request.contraction != PackedEriContraction::Streamed) ||
      !is_full_range_exact_cpu_values(strategy))
    throw std::invalid_argument("packed ERI preparation requires full-range exact CPU values");
}

std::size_t packed_eri_extent(const core::System& system) {
  if (system.basis_representation != GENERATIVEQC_BASIS_SPHERICAL ||
      std::any_of(system.shells.begin(), system.shells.end(),
                  [](const core::Shell& shell) { return shell.angular_momentum > 4; }))
    throw std::invalid_argument("packed Coulomb ERIs require a real spherical s/p/d/f/g basis");
  return integrals::PackedSphericalEri::required_bytes(molecule::ao_count(system));
}
void checked(generativeqc_status status, const std::string& detail) {
  if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
  if (status == GENERATIVEQC_STATUS_INVALID_ARGUMENT) throw std::invalid_argument(detail);
  if (status != GENERATIVEQC_STATUS_SUCCESS) throw generativeqc::Error(status, detail);
}
bool needs(const FockBuildSpec& spec, FockApproximation approximation) {
  return (spec.coulomb.present && spec.coulomb.approximation == approximation) ||
         (spec.exchange.present && spec.exchange.approximation == approximation);
}
std::size_t add_size(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max() - a) throw std::bad_alloc();
  return a + b;
}
FockExecutionVariant execution_variant(const ResolvedFockBuild& strategy,
                                       bool retain_df_derivatives = false) {
#if GENERATIVEQC_HAS_CUDA
  if (strategy.backend == FockBackend::Cpu) return {};
  FockExecutionVariant result;
  const auto& cuda_provider = runtime::active_cuda_provider();
  const auto one_electron_policy = cuda_policy::resolve_one_electron_value_policy(cuda_provider);
  result.cuda_provider = cuda_provider.kind;
  result.one_electron_value_mapping = one_electron_policy.mapping;
  result.one_electron_value_override = one_electron_policy.diagnostic_override;
  result.one_electron_value_capability_fallback = one_electron_policy.capability_fallback;
  if (needs(strategy.spec, FockApproximation::DensityFitted)) {
    // Freeze the bounded automatic policy in prepared-source identity; changing
    // it must not silently reuse a previously selected value owner.
    const char* md = std::getenv("GENERATIVEQC_DF_MD_COULOMB");
    if (md && std::string_view(md) != "0" && std::string_view(md) != "1")
      throw std::invalid_argument("GENERATIVEQC_DF_MD_COULOMB must be 0 or 1");
    result.df_md_coulomb_requested = !md || std::string_view(md) == "1";
    const char* raw_j = std::getenv("GENERATIVEQC_DF_RAW_COULOMB");
    if (raw_j && std::string_view(raw_j) != "0" && std::string_view(raw_j) != "1")
      throw std::invalid_argument("GENERATIVEQC_DF_RAW_COULOMB must be 0 or 1");
    // Pure-J consumers need only a metric solve on the contracted charge.
    // Preparation below proves resident layout, rank and scratch admission;
    // explicit 0 retains whitening for ablation or rollback.
    result.df_raw_coulomb_requested = !raw_j || std::string_view(raw_j) == "1";
    result.df_pair_storage_request = requested_df_pair_storage_request();
    result.df_pair_storage = requested_df_pair_storage();
    result.df_value_mapping = cuda_policy::df_value_mapping_requested();
    if (strategy.spec.derivative_order || retain_df_derivatives)
      result.df_derivative_mapping = cuda_policy::df_derivative_mapping_requested();
  }
  return result;
#else
  (void)strategy;
  (void)retain_df_derivatives;
  return {};
#endif
}
/** Compare normalized scientific inputs directly. Hash collisions or pointer
 * reuse must never validate a stale geometry/basis. Unused auxiliary inputs
 * are excluded by the caller, just like absent terms in FockBuildSpec. */
bool same_system(const core::System& a, const core::System& b) noexcept {
  if (a.ecp_terms != b.ecp_terms) return false;
  if (a.external_electrostatics != b.external_electrostatics) return false;
  if (a.charge != b.charge || a.multiplicity != b.multiplicity ||
      a.electron_count != b.electron_count || a.basis_representation != b.basis_representation ||
      a.atoms.size() != b.atoms.size() || a.shells.size() != b.shells.size())
    return false;
  for (std::size_t i = 0; i < a.atoms.size(); ++i)
    if (a.atoms[i].atomic_number != b.atoms[i].atomic_number ||
        a.atoms[i].ecp_core != b.atoms[i].ecp_core || a.atoms[i].position != b.atoms[i].position)
      return false;
  for (std::size_t i = 0; i < a.shells.size(); ++i) {
    const auto& x = a.shells[i];
    const auto& y = b.shells[i];
    if (x.atom_index != y.atom_index || x.angular_momentum != y.angular_momentum ||
        x.primitives.size() != y.primitives.size())
      return false;
    for (std::size_t j = 0; j < x.primitives.size(); ++j)
      if (x.primitives[j].exponent != y.primitives[j].exponent ||
          x.primitives[j].coefficient != y.primitives[j].coefficient)
        return false;
  }
  return true;
}
}  // namespace

void preflight_packed_eri(const ResolvedFockBuild& strategy, std::span<const core::System> systems,
                          CpuPackedEriPreparation request) {
  validate_packed_eri_request(strategy, request);
  auto remaining = request.maximum_bytes;
  for (const auto& system : systems) {
    const auto bytes = packed_eri_extent(system);
    if (bytes > remaining)
      throw std::length_error("packed spherical ERI capacity exceeded for retained KS batch");
    remaining -= bytes;
  }
  runtime::df_progress::number("packed_eri_batch_planned_bytes", request.maximum_bytes - remaining);
}

PreparedFockDeviceCapacity prepared_fock_device_capacity(
    const core::System& orbital, const core::System* auxiliary, const ResolvedFockBuild& strategy,
    std::size_t device_budget_bytes, std::size_t exact_device_bytes,
    unsigned retained_fitted_derivative_order,
    FockOccupiedProjectionReservation projection_reservation) {
  validate_resolved_fock_build(strategy);
  for (const auto* term : {&strategy.spec.coulomb, &strategy.spec.exchange})
    if (term->present && term->approximation != FockApproximation::Exact &&
        term->approximation != FockApproximation::DensityFitted)
      throw std::invalid_argument("CUDA Fock capacity requires Direct or DF providers");
  const bool has_df = needs(strategy.spec, FockApproximation::DensityFitted);
  const bool has_exact = needs(strategy.spec, FockApproximation::Exact);
  if (strategy.backend != FockBackend::Cuda || retained_fitted_derivative_order > 1 ||
      (retained_fitted_derivative_order && !has_df) || (has_exact != (exact_device_bytes != 0)))
    throw std::invalid_argument("invalid prepared CUDA Fock capacity request");
  if (!has_df) {
    const auto cap = device_budget_bytes ? device_budget_bytes : kDefaultDeviceBudget;
    const auto bytes = std::min(exact_device_bytes, cap);
    return {bytes, bytes};
  }
  const auto& aux = auxiliary ? *auxiliary : orbital;
  const bool coulomb_only_packing =
      strategy.spec.spin == FockSpin::Restricted && strategy.spec.coulomb.present &&
      strategy.spec.coulomb.approximation == FockApproximation::DensityFitted &&
      !strategy.spec.exchange.present;
  const auto capacity = prepared_df_fock_device_capacity(
      df_source_capacity::shape(orbital), df_source_capacity::shape(aux), device_budget_bytes,
      exact_device_bytes,
      strategy.spec.spin == FockSpin::Unrestricted ? projection_reservation.unrestricted_rank
                                                   : projection_reservation.restricted_rank,
      strategy.spec.derivative_order != 0 || retained_fitted_derivative_order != 0,
      coulomb_only_packing, requested_df_pair_storage_request() == DfPairStorageRequest::Automatic);
  return {capacity.retained_response_bytes,
          std::max(capacity.retained_response_bytes, capacity.source_setup_bytes)};
}

struct PreparedFockPlan::Impl {
  core::System orbital;
  std::optional<core::System> auxiliary;
  int device_id;
  std::size_t requested_budget;
  FockPreparationDiagnostic diagnostic;
  integrals::IntegralData exact;
  std::optional<integrals::PackedSphericalEri> packed_eri;
  std::optional<integrals::CoulombShellStream> shell_eri;
  std::vector<double> range_eri;
  FockOperator range_operator{FockOperator::FullRange};
  double range_omega{};
  std::optional<DensityFittingScfData> fitted;
  bool metric_response_valid{};
  std::unique_ptr<CudaDirectJkPlan, decltype(&destroy_cuda_direct_jk_plan)> cuda_exact{
      nullptr, &destroy_cuda_direct_jk_plan};
  std::unique_ptr<CudaDensityFittingJkPlan, decltype(&destroy_cuda_density_fitting_jk_plan)>
      cuda_df{nullptr, &destroy_cuda_density_fitting_jk_plan};
  std::optional<CpuFockPlanView> cpu_view;
  std::optional<CudaFockPlanView> cuda_view;
  initial_guess::OverlapOrthogonalizer overlap_cache;
  unsigned retained_fitted_derivative_order{};
  FockOccupiedProjectionReservation projection_reservation;
  bool external_integrals{};
  ExternalBuilder external_builder;
  std::unique_ptr<ExplicitIntegralBackend> explicit_backend;

  const integrals::IntegralData& one_electron() const {
    return fitted ? fitted->one_electron : exact;
  }

  Impl(const core::System& system, integrals::IntegralData values, FockSpin spin,
       FockBackend backend, int device, std::size_t budget, ExternalBuilder builder)
      : orbital(system),
        device_id(-1),
        requested_budget(0),
        exact(std::move(values)),
        external_integrals(true),
        external_builder(std::move(builder)) {
    auto spec = make_hf_fock_spec(spin);
    spec.derivative_order = 0;
    diagnostic.strategy = resolve_fock_build(spec, backend, 0.0);
    const auto n = molecule::ao_count(system);
    const auto max_extent = std::numeric_limits<std::size_t>::max();
    if (!n || n != exact.nbf || n > max_extent / n)
      throw std::invalid_argument("external HF integral layout is invalid");
    const auto matrix_size = n * n;
    // The streamed provider has no dense ERI and need not form its extent.
    const bool valid_eri = external_builder ? exact.eri.empty()
                                            : matrix_size <= max_extent / matrix_size &&
                                                  exact.eri.size() == matrix_size * matrix_size;
    if (exact.overlap.size() != matrix_size || exact.hcore.size() != matrix_size || !valid_eri ||
        exact.ncoord != 0 || !exact.overlap_derivative.empty() || !exact.hcore_derivative.empty() ||
        !exact.eri_derivative.empty())
      throw std::invalid_argument("external HF integral layout is invalid");
    const auto finite = [](const auto& array) {
      return std::all_of(array.begin(), array.end(), [](double x) { return std::isfinite(x); });
    };
    if (!finite(exact.overlap) || !finite(exact.hcore) || !finite(exact.eri) ||
        !std::isfinite(exact.nuclear_repulsion))
      throw std::invalid_argument("external HF integrals must be finite");
    if (external_builder) {
      if (backend != FockBackend::Cpu)
        throw std::invalid_argument("streamed external integral provider requires CPU");
    } else if (backend == FockBackend::Cuda) {
      explicit_backend = make_cuda_explicit_integrals(device, n, exact.eri, budget);
      device_id = device;
    } else {
      const CpuFockProviderView provider(exact);
      cpu_view.emplace(diagnostic.strategy, n, 0, provider, provider);
    }
    diagnostic.nbf = n;
  }

  Impl(const core::System& system, const core::System* aux, ResolvedFockBuild strategy, int device,
       std::size_t budget, unsigned retained_direct_derivative_order,
       unsigned retained_fitted_derivative_order_input,
       FockOccupiedProjectionReservation projection_reservation_input,
       std::optional<CpuPackedEriPreparation> packed_request,
       std::optional<CpuShellEriPreparation> shell_request, bool* stationary_response_refused,
       DfCompactKsPackedRank compact_ks_packed_rank)
      : orbital(system),
        device_id(strategy.backend == FockBackend::Cuda ? device : -1),
        requested_budget((strategy.backend == FockBackend::Cuda ||
                          (strategy.backend == FockBackend::Cpu && aux != nullptr))
                             ? budget
                             : 0),
        retained_fitted_derivative_order(retained_fitted_derivative_order_input),
        projection_reservation(projection_reservation_input) {
    validate_resolved_fock_build(strategy);
    if (shell_request) {
      const auto full_range_exact = [](const FockTermSpec& term) {
        return !term.present || (term.approximation == FockApproximation::Exact &&
                                 term.op == FockOperator::FullRange);
      };
      if (packed_request || strategy.backend != FockBackend::Cpu ||
          strategy.spec.derivative_order || retained_direct_derivative_order ||
          retained_fitted_derivative_order || !has_full_range_exact_values(strategy.spec) ||
          !full_range_exact(strategy.spec.coulomb) || !full_range_exact(strategy.spec.exchange))
        throw std::invalid_argument("shell ERI preparation requires full-range exact CPU values");
    }
    if (packed_request) {
      validate_packed_eri_request(strategy, *packed_request);
      if (retained_direct_derivative_order || retained_fitted_derivative_order)
        throw std::invalid_argument("packed ERIs do not retain differentiated values");
      // Preserve the explicit native request's spherical domain. The WASM
      // automatic policy below also admits the Cartesian producer.
      (void)packed_eri_extent(system);
    }
    if (strategy.backend == FockBackend::Cuda &&
        needs(strategy.spec, FockApproximation::DensityFitted))
      cuda_execution::require_cuda_df_spin_domain(system, strategy.spec.spin);
    const auto reserved_rank = strategy.spec.spin == FockSpin::Unrestricted
                                   ? projection_reservation.unrestricted_rank
                                   : projection_reservation.restricted_rank;
    const bool wrong_spin_field =
        (strategy.spec.spin == FockSpin::Unrestricted && projection_reservation.restricted_rank) ||
        (strategy.spec.spin == FockSpin::Restricted && projection_reservation.unrestricted_rank);
    if (wrong_spin_field)
      throw std::invalid_argument(
          "occupied projection reservation spin field mismatches Fock spin");
    if (reserved_rank) {
      bool valid_rank = strategy.backend == FockBackend::Cuda &&
                        strategy.spec.derivative_order == 0 && strategy.spec.exchange.present &&
                        strategy.spec.exchange.approximation == FockApproximation::DensityFitted &&
                        (strategy.spec.exchange.op == FockOperator::FullRange ||
                         strategy.spec.exchange.op == FockOperator::LongRange) &&
                        reserved_rank <= molecule::ao_count(system);
      if (valid_rank && strategy.spec.spin == FockSpin::Restricted) {
        valid_rank = system.electron_count > 0 && (system.electron_count % 2) == 0 &&
                     system.multiplicity == 1 &&
                     reserved_rank == static_cast<std::size_t>(system.electron_count / 2);
      } else if (valid_rank && strategy.spec.spin == FockSpin::Unrestricted) {
        // UKS uses the same per-spin occupied projection U = B C_occ for alpha
        // and beta sequentially; reserve max(n_alpha, n_beta) columns.
        try {
          const auto [alpha, beta] = initial_guess::spin_occupations(system);
          valid_rank = reserved_rank == std::max(alpha, beta);
        } catch (const std::invalid_argument&) {
          valid_rank = false;
        }
      } else {
        valid_rank = false;
      }
      if (!valid_rank)
        throw std::invalid_argument(
            "occupied projection reservation requires a valid CUDA DF occupation");
    }
    for (const auto* term : {&strategy.spec.coulomb, &strategy.spec.exchange}) {
      if (!term->present) continue;
      if (term->approximation == FockApproximation::SeminumericalCosx)
        throw std::invalid_argument("COSX execution requires the DFT-owned PreparedCosxFockPlan");
      require_fock_provider_executable(term->approximation, strategy.backend);
    }
    diagnostic.strategy = strategy;
    const bool has_df = needs(strategy.spec, FockApproximation::DensityFitted);
    const bool has_exact = needs(strategy.spec, FockApproximation::Exact);
    if (retained_fitted_derivative_order > 1)
      throw std::invalid_argument("prepared DF Fock derivative capability exceeds first order");
    if (retained_fitted_derivative_order && !has_df)
      throw std::invalid_argument(
          "retained DF derivative capability requires a density-fitted provider");
    diagnostic.variant = execution_variant(strategy, retained_fitted_derivative_order != 0);
    if (retained_direct_derivative_order > 1)
      throw std::invalid_argument("prepared Direct Fock derivative capability exceeds first order");
    if (retained_direct_derivative_order && (strategy.backend != FockBackend::Cuda || !has_exact))
      throw std::invalid_argument(
          "retained Direct derivative capability requires an exact CUDA provider");
    const auto direct_derivative_order =
        std::max<unsigned>(strategy.spec.derivative_order, retained_direct_derivative_order);
    const bool range_exact = strategy.spec.exchange.present &&
                             strategy.spec.exchange.approximation == FockApproximation::Exact &&
                             strategy.spec.exchange.op != FockOperator::FullRange;
    const bool full_exact = has_full_range_exact_values(strategy.spec);
    const bool derivatives =
        strategy.spec.derivative_order != 0 || retained_fitted_derivative_order != 0;
    const bool df_derivatives = derivatives;
    if (has_df) {
      auxiliary = aux ? *aux : system;
      fitted.emplace();
      if (strategy.spec.exchange.present &&
          strategy.spec.exchange.approximation == FockApproximation::DensityFitted &&
          strategy.spec.exchange.op == FockOperator::LongRange) {
        if (strategy.spec.coulomb.present)
          throw std::invalid_argument("long-range DF exchange requires a separate metric owner");
        fitted->range_omega = strategy.spec.exchange.omega;
      }
    }
    if (strategy.backend == FockBackend::Cpu) {
#ifdef __EMSCRIPTEN__
      // The web link caps linear memory at 512 MiB. Keep small solves on the
      // dense path and reserve at least 192 MiB for the rest of a packed solve.
      // KS forces computed from stationary shell derivatives do not retain a
      // differentiated ERI tensor and can share this value-only source.
      if (!packed_request && !shell_request && !derivatives && !retained_direct_derivative_order &&
          is_full_range_exact_cpu_values(strategy) &&
          std::all_of(system.shells.begin(), system.shells.end(),
                      [](const core::Shell& shell) { return shell.angular_momentum <= 4; })) {
        constexpr std::size_t dense_elements = (64U << 20) / sizeof(double);
        const auto cartesian = molecule::cartesian_ao_count(system);
        if (cartesian && cartesian > dense_elements / cartesian / cartesian / cartesian) {
          constexpr std::size_t packed_budget = 320U << 20;
          bool fits_packed = false;
          try {
            fits_packed = integrals::PackedSphericalEri::required_bytes(
                              molecule::ao_count(system)) <= packed_budget;
          } catch (const std::overflow_error&) {
            // The direct source never needs a molecular four-index extent.
          }
          if (fits_packed)
            packed_request = CpuPackedEriPreparation{packed_budget, PackedEriContraction::Streamed};
          else {
            constexpr std::size_t direct_cache = 224U << 20;
            constexpr double schwarz_cutoff = 1e-12;
            shell_eri.emplace(system, schwarz_cutoff, direct_cache);
            runtime::df_progress::number("shell_direct_reserved_bytes",
                                         shell_eri->capacity_bytes());
          }
        }
      }
#endif
      const auto contraction =
          packed_request ? packed_request->contraction : PackedEriContraction::Ordered;
      if (packed_request) {
        runtime::df_progress::number(
            "packed_eri_planned_bytes",
            integrals::PackedSphericalEri::required_bytes(molecule::ao_count(system)));
        packed_eri.emplace(
            integrals::build_packed_coulomb_eri(system, packed_request->maximum_bytes));
        runtime::df_progress::number("packed_eri_retained_bytes", packed_eri->capacity_bytes());
        runtime::df_progress::number("packed_eri_streamed_reduction",
                                     contraction == PackedEriContraction::Streamed ? 1 : 0);
      }
      if (shell_request) {
        shell_eri.emplace(system, 1e-12, shell_request->maximum_cache_bytes);
        runtime::df_progress::number("shell_eri_retained_bytes", shell_eri->capacity_bytes());
      }
      // Defer one-electron derivative tensor materialization on CPU DF when only
      // retained force capability is requested (matching CUDA), avoiding O(N_atom * N_bf^2)
      // allocations during energy-only solves and letting CPU forces stream 1e derivatives.
      const bool export_one_electron_derivatives =
          derivatives && !(has_df && !has_exact && strategy.spec.derivative_order == 0 &&
                           retained_fitted_derivative_order != 0);
      auto ints = integrals::build_integrals(system, export_one_electron_derivatives,
                                             full_exact && !packed_eri && !shell_eri);
      if (range_exact) {
        range_operator = strategy.spec.exchange.op;
        range_omega = strategy.spec.exchange.omega;
        const auto radial = range_operator == FockOperator::ShortRange
                                ? integrals::CoulombRange::Short
                                : integrals::CoulombRange::Long;
        range_eri = integrals::build_range_eri(system, radial, range_omega);
      }
      if (has_df) {
        fitted->one_electron = std::move(ints);
        const bool materialize_df_derivatives =
            derivatives && cpu_materialized_df_derivatives_requested();
        const bool pure_coulomb_full_range_df =
            !strategy.spec.exchange.present && strategy.spec.coulomb.present &&
            strategy.spec.coulomb.approximation == FockApproximation::DensityFitted &&
            fitted->range_omega == 0.0 && !materialize_df_derivatives;
#ifdef __EMSCRIPTEN__
        // On WebAssembly (32-bit linear memory, tight iOS Safari ceilings), full-range
        // RI-JK hybrid DFT/HF (e.g. Ibuprofen B3LYP/6-31G(d), ~595 MiB per 3-center copy)
        // would OOM if materialized densely. Streamed RI-JK keeps WASM RAM bounded while
        // feeding both WebGPU RI-J and WebGPU RI-K from one sharded FP32 VRAM tensor.
        const bool full_range_jk_df =
            strategy.spec.exchange.present &&
            strategy.spec.exchange.approximation == FockApproximation::DensityFitted &&
            (!strategy.spec.coulomb.present ||
             strategy.spec.coulomb.approximation == FockApproximation::DensityFitted) &&
            fitted->range_omega == 0.0 && !materialize_df_derivatives &&
            strategy.spec.derivative_order == 0;
#endif
        bool use_streamed_coulomb = false;
        bool streamed_with_exchange = false;
        const auto resident_3c_exceeds = [](std::size_t nbf, std::size_t naux,
                                            std::size_t limit_bytes) noexcept {
          if (nbf == 0 || naux == 0) return false;
          const std::size_t limit_doubles = limit_bytes / sizeof(double);
          if (limit_doubles == 0 || nbf > limit_doubles / nbf) return true;
          const std::size_t pairs = nbf * nbf;
          return naux > limit_doubles / pairs;
        };
        if (pure_coulomb_full_range_df) {
#ifdef __EMSCRIPTEN__
          std::size_t streamed_threshold = 160ULL << 20;
#else
          std::size_t streamed_threshold = 512ULL << 20;
#endif
          if (budget > 0 && budget < streamed_threshold) streamed_threshold = budget;
          use_streamed_coulomb = resident_3c_exceeds(
              molecule::ao_count(system), molecule::ao_count(*auxiliary), streamed_threshold);
          if (const char* env = std::getenv("GENERATIVEQC_CPU_DF_STREAMED_J")) {
            if (env[0] == '1' && env[1] == '\0') use_streamed_coulomb = true;
            if (env[0] == '0' && env[1] == '\0') use_streamed_coulomb = false;
          }
        }
#ifdef __EMSCRIPTEN__
        else if (full_range_jk_df) {
          std::size_t streamed_jk_threshold = 32ULL << 20;
          if (budget > 0 && budget < streamed_jk_threshold) streamed_jk_threshold = budget;
          if (resident_3c_exceeds(molecule::ao_count(system), molecule::ao_count(*auxiliary),
                                  streamed_jk_threshold)) {
            use_streamed_coulomb = true;
            streamed_with_exchange = true;
          }
        }
#endif
        fitted->metric_relative_threshold = strategy.metric_relative_threshold;
        if (use_streamed_coulomb) {
          const double streamed_tol = (strategy.screening_tolerance > 0.0)
                                          ? std::min(1.0e-14, strategy.screening_tolerance * 1.0e-2)
                                          : 0.0;
          fitted->streamed_coulomb = prepare_streamed_coulomb_df_scf(
              system, *auxiliary, strategy.metric_relative_threshold, streamed_tol);
#ifdef __EMSCRIPTEN__
          fitted->streamed_coulomb->supports_exchange = streamed_with_exchange;
#else
          (void)streamed_with_exchange;
#endif
          const auto& streamed = *fitted->streamed_coulomb;
          fitted->raw.nbf = streamed.integrals.nbf;
          fitted->raw.naux = streamed.integrals.naux;
          fitted->raw.ncoord = derivatives ? system.atoms.size() * 3U : 0U;
          fitted->raw.metric = streamed.integrals.metric;
          fitted->three_center.nbf = streamed.integrals.nbf;
          fitted->three_center.naux = streamed.integrals.naux;
          fitted->three_center.effective_rank = streamed.metric_factor.effective_rank;
          metric_response_valid = streamed.metric_factor.response_valid;
          if (derivatives) {
            fitted->df_gradient_orbital = system;
            fitted->df_gradient_auxiliary = *auxiliary;
          }
        } else {
          fitted->raw = integrals::build_density_fitting_integrals(
              system, *auxiliary, materialize_df_derivatives, fitted->range_omega);
          if (derivatives && !materialize_df_derivatives) {
            fitted->raw.ncoord = system.atoms.size() * 3U;
            fitted->df_gradient_orbital = system;
            fitted->df_gradient_auxiliary = *auxiliary;
          }
          const auto metric = factor_density_fitting_metric(fitted->raw.metric, fitted->raw.naux,
                                                            strategy.metric_relative_threshold);
          metric_response_valid = metric.response_valid;
          fitted->three_center = orthonormalize_density_fitting_three_center(
              fitted->raw.three_center, fitted->raw.nbf, metric, strategy.spec.exchange.present);
        }
      } else
        exact = std::move(ints);
      const auto& data = one_electron();
      const std::size_t plan_ncoord =
          (has_df && derivatives) ? system.atoms.size() * 3U : data.ncoord;
      auto provider = [&](const FockTermSpec& term) -> std::optional<CpuFockProviderView> {
        if (!term.present) return {};
        return term.approximation == FockApproximation::Exact
                   ? CpuFockProviderView(data, range_exact ? &range_eri : nullptr, range_operator,
                                         range_omega, packed_eri ? &*packed_eri : nullptr,
                                         contraction, shell_eri ? &*shell_eri : nullptr)
                   : CpuFockProviderView(*fitted);
      };
      cpu_view.emplace(strategy, data.nbf, plan_ncoord, provider(strategy.spec.coulomb),
                       provider(strategy.spec.exchange));
      diagnostic.nbf = data.nbf;
      diagnostic.ncoord = plan_ncoord;
      return;
    }

    if (device < 0) throw std::invalid_argument("CUDA prepared Fock requires a device");
    std::string detail;
    // The Cartesian temporary dies before persistent J/K source allocation.
    {
      integrals::IntegralData cartesian;
      // Retained force capability does not require exporting every H'/S'
      // matrix before an energy-only solve. The stationary CUDA consumer uses
      // geometry and final D/W; only its bounded host fallback needs these.
      const bool export_derivatives =
          derivatives && !(has_df && !has_exact && strategy.spec.derivative_order == 0 &&
                           retained_fitted_derivative_order != 0);
      checked(build_cuda_one_electron_integrals_bounded_stack(
                  device, system, cartesian, detail, export_derivatives, export_derivatives),
              detail);
      auto ints = integrals::transform_integrals(cartesian, system);
      if (has_df)
        fitted->one_electron = std::move(ints);
      else
        exact = std::move(ints);
    }
    diagnostic.nbf = one_electron().nbf;
    diagnostic.ncoord = system.atoms.size() * 3;
    DfResourceEnvelope df_resource{};
    DfBudgetWorkload df_workload{};
    if (has_df) {
#if GENERATIVEQC_HAS_CUDA
      const auto memory = cuda_density_fitting_memory_info(device);
      df_resource = {memory.free_bytes, memory.total_bytes, memory.available};
#endif
      df_workload = {diagnostic.nbf, molecule::ao_count(*auxiliary), system.atoms.size(), 1U, 0U,
                     df_derivatives};
    }
    const auto resolved_df =
        has_df ? resolve_df_budget(df_workload, df_resource, budget) : DfResolvedBudget{};
    const auto available =
        has_df ? resolved_df.total_bytes : (budget ? budget : kDefaultDeviceBudget);
    if (has_df && !resolved_df.feasible) throw std::bad_alloc();
    diagnostic.device_budget_bytes = available;
    if (has_exact) {
      const auto direct_budget = has_df ? available / 2 : available;
      if (!direct_budget) throw std::bad_alloc();
      CudaDirectJkPlan* raw{};
      checked(create_cuda_direct_jk_plan(device, {system}, direct_derivative_order,
                                         strategy.screening_tolerance, direct_budget, &raw,
                                         diagnostic.direct, detail),
              detail);
      cuda_exact.reset(raw);
      diagnostic.device_bytes = diagnostic.direct.device_bytes;
    }
    if (has_df) {
      auto resolved = resolve_df_subbudget(df_workload, resolved_df, diagnostic.device_bytes);
      auto plan_budget = resolved.value_bytes;
      if (!resolved.feasible || !plan_budget || (df_derivatives && !resolved.response_bytes))
        throw std::bad_alloc();
      auto& data = *fitted;
      data.raw.nbf = diagnostic.nbf;
      data.raw.naux = molecule::ao_count(*auxiliary);
      data.raw.ncoord = diagnostic.ncoord;
      data.metric_relative_threshold = strategy.metric_relative_threshold;
      if (df_derivatives) {
        data.df_gradient_orbital = system;
        data.df_gradient_auxiliary = *auxiliary;
        data.df_gradient_mapping = diagnostic.variant.df_derivative_mapping;
      }
      // Only an explicit method reservation may add complete single-B U capacity.
      // This is separate from RHF-owned SCF factors: KS owns its own Cocc. Empty
      // reservations keep arbitrary-density callers on bounded panels. The
      // packed planner may drop optional U under automatic budget pressure.
      // Reuse RHF's resident-value crossover without reserving RHF-owned SCF
      // factors: this method already owns and validates its restricted Cocc.
      // Generated physical J integrals are AO-pair symmetric even without
      // exact exchange or an occupied C owner. Allow a rank-zero packed B
      // before selecting a repeatedly regenerated streamed source. This
      // changes neither the accepted density nor the J/force operator.
      const bool coulomb_only_packing =
          strategy.spec.spin == FockSpin::Restricted && strategy.spec.coulomb.present &&
          strategy.spec.coulomb.approximation == FockApproximation::DensityFitted &&
          !strategy.spec.exchange.present;
      // A multi-GiB raw tensor pays complete three-center generation before
      // the first J. The norm-bounded vector owner amortizes E instead. Restrict
      // this work crossover to automatic pure-J sources whose complete Hermite
      // inventory fits well below the raw tensor; explicit storage stays exact.
      const long double raw_bytes = static_cast<long double>(data.raw.nbf) * (data.raw.nbf + 1) /
                                    2 * data.raw.naux * sizeof(double);
      bool prefer_md_streamed = false;
#if GENERATIVEQC_HAS_CUDA
      if (coulomb_only_packing && diagnostic.variant.df_md_coulomb_requested &&
          diagnostic.variant.df_pair_storage_request == DfPairStorageRequest::Automatic &&
          strategy.screening_tolerance > 0 && raw_bytes >= (4ULL << 30)) {
        const auto md_bytes = cuda_df_md_coulomb_reservation(system, *auxiliary, plan_budget);
        prefer_md_streamed = md_bytes && static_cast<long double>(md_bytes) * 4 < raw_bytes;
      }
#endif
      const auto plan_conservative_values = [&](std::size_t n, std::size_t a, std::size_t fixed) {
        if (prefer_md_streamed)
          return plan_streamed_density_fitting_tiles(n, a, plan_budget, fixed);
        // Packed-raw is not an admitted borrowed-response consumer and does
        // not have the same optional-U budget fallback. Keep its old capacity.
        const auto request = diagnostic.variant.df_pair_storage_request;
        const auto packed_rank =
            request == DfPairStorageRequest::SymmetricLower ? 0 : reserved_rank;
        auto tiles = plan_requested_density_fitting_tiles(
            request, 1, n, a, n, packed_rank, plan_budget, fixed, true, 0,
            reserved_rank != 0 || coulomb_only_packing);
        const bool needs_occupied_capacity =
            tiles.value_storage.pairs == DfPairStorage::SymmetricLowerSingle &&
            tiles.value_storage.rank_capacity < reserved_rank;
        if (request == DfPairStorageRequest::Automatic &&
            (reserved_rank != 0 || coulomb_only_packing) &&
            (!tiles.stores_full_three_center || needs_occupied_capacity)) {
          const auto resident = resolve_method_owned_df_resident_budget(
              resolved, n, a, reserved_rank, fixed, coulomb_only_packing);
          if (resident != resolved) {
            const auto promoted = plan_requested_density_fitting_tiles(
                request, 1, n, a, n, packed_rank, resident.value_bytes, fixed, true, 0, true);
            // Complete U also bounds the force endpoint's work: its live
            // final-state lease avoids rebuilding the fitted projection. Do
            // not trade response capacity for a layout with no admission gain.
            if (promoted.stores_full_three_center &&
                (!tiles.stores_full_three_center ||
                 promoted.value_storage.rank_capacity > tiles.value_storage.rank_capacity)) {
              tiles = promoted;
              resolved = resident;
              plan_budget = resident.value_bytes;
            }
          }
        }
        return tiles;
      };
      bool compact_packed_selected = false;
      const auto choose_compact_packed = [&](const DensityFittingTilePlan& ordinary, std::size_t n,
                                             std::size_t a, std::size_t fixed) {
        compact_packed_selected = false;
        if (compact_ks_packed_rank == DfCompactKsPackedRank::Inactive || !reserved_rank || budget ||
            !resolved.live_resource || !resolved.response_bytes ||
            diagnostic.variant.df_pair_storage_request != DfPairStorageRequest::Automatic ||
            !ordinary.stores_full_three_center ||
            ordinary.value_storage.pairs != DfPairStorage::Dense)
          return ordinary;
        try {
          const auto packed = plan_requested_density_fitting_tiles(
              DfPairStorageRequest::SymmetricLowerSingle, 1, n, a, n, reserved_rank, plan_budget,
              fixed, true, 0, true);
          if (!packed.stores_full_three_center ||
              packed.value_storage.rank_capacity < reserved_rank ||
              packed.peak_workspace_bytes > plan_budget)
            return ordinary;
          compact_packed_selected = true;
          return packed;
        } catch (const DensityFittingBudgetError&) {
          return ordinary;
        }
      };
      // Only a rejected automatic pure-J owner needs a live query. Leave
      // portable inventory, explicit storage contracts and the response
      // allowance unchanged. The selected quote remains bound at setup.
      std::optional<std::size_t> metric_workspace;
      const auto plan_values = [&](std::size_t n, std::size_t a, std::size_t fixed) {
#if GENERATIVEQC_HAS_CUDA
        if (metric_workspace)
          return plan_quoted_streamed_density_fitting_tiles(n, a, plan_budget, fixed,
                                                            *metric_workspace);
        try {
          return plan_conservative_values(n, a, fixed);
        } catch (const DensityFittingBudgetError&) {
          if (!coulomb_only_packing ||
              diagnostic.variant.df_pair_storage_request != DfPairStorageRequest::Automatic)
            throw;
          metric_workspace = quote_cuda_df_metric_workspace(device, a);
          if (!metric_workspace || *metric_workspace >= df_eigen_workspace_allowance(a)) throw;
          return plan_quoted_streamed_density_fitting_tiles(n, a, plan_budget, fixed,
                                                            *metric_workspace);
        }
#else
        return plan_conservative_values(n, a, fixed);
#endif
      };
      // Reuse the existing tile planner before and after source metadata is
      // known. Value/response ownership comes from the shared DF resource policy.
      const auto source_bytes = df_fock_source_metadata_bytes(
          df_source_capacity::shape(system), df_source_capacity::shape(*auxiliary));
      (void)plan_values(data.raw.nbf, data.raw.naux, source_bytes);
      CudaDensityFittingIntegralSource* raw_source{};
      std::vector<double> metrics;
      std::size_t nbf{}, naux{};
      cuda_execution::CudaDfSourcePolicy source_policy;
      if (!cuda_execution::resolve_cuda_df_source_policy(source_policy, detail))
        throw std::invalid_argument(detail);
      source_policy.range_omega = data.range_omega;
      if (data.range_omega > 0.0) source_policy.value_math = 0U;
      checked(
          create_cuda_density_fitting_integral_source(device, {system}, {*auxiliary}, &raw_source,
                                                      metrics, nbf, naux, detail, &source_policy),
          detail);
      std::unique_ptr<CudaDensityFittingIntegralSource,
                      decltype(&destroy_cuda_density_fitting_integral_source)>
          source(raw_source, &destroy_cuda_density_fitting_integral_source);
      diagnostic.fitted_source = cuda_density_fitting_integral_source_diagnostic(source.get());
      const auto metadata_bytes = cuda_density_fitting_integral_source_device_bytes(source.get());
      auto tiles = plan_values(nbf, naux, metadata_bytes);
      tiles = choose_compact_packed(tiles, nbf, naux, metadata_bytes);
#if GENERATIVEQC_HAS_CUDA
      const auto actual_request = compact_packed_selected
                                      ? DfPairStorageRequest::SymmetricLowerSingle
                                      : diagnostic.variant.df_pair_storage_request;
      // Keep B/U and panel geometry unchanged. Minimum-resident promotion may
      // leave only a few bytes unused even when live fractional headroom can
      // hold E. Offer the existing shape-bounded ceiling, preserve the response
      // allowance, and charge only an actually retained source-byte increase.
      const auto optional_ceiling =
          actual_request == DfPairStorageRequest::Automatic
              ? method_owned_df_optional_value_capacity(resolved, nbf, naux, reserved_rank,
                                                        metadata_bytes, coulomb_only_packing)
              : plan_budget;
      auto source_allowance = optional_ceiling > tiles.peak_workspace_bytes
                                  ? optional_ceiling - tiles.peak_workspace_bytes
                                  : 0;
      auto host_allowance = source_allowance;
      bool rebalanced_source = false;
      const auto source_tiles = [&](std::size_t extra_bytes) {
        return plan_requested_density_fitting_tiles(
            actual_request, 1, nbf, naux, nbf, reserved_rank, plan_budget,
            add_size(metadata_bytes, extra_bytes), true, 0, true);
      };
      // LR response regenerates physical A even when forward B is resident.
      // Let optional immutable E displace interchangeable value staging, not
      // B/U, the response allowance, or any explicit resource/mapping choice.
      // Quote both footprints before moving any staging. Only device bytes
      // compete with the value tiles; host preparation has its own bound.
      if (data.range_omega > 0.0 && reserved_rank &&
          actual_request == DfPairStorageRequest::Automatic &&
          source_policy.requested_value_mapping == 3U && !source_policy.value_math &&
          tiles.stores_full_three_center && df_packed_pairs(tiles.value_storage.pairs) &&
          plan_budget > metadata_bytes && source_allowance < plan_budget - metadata_bytes) {
        try {
          const auto spare = plan_budget - metadata_bytes;
          const auto raw = cuda_df_md_raw_capacity(system, *auxiliary, spare, spare);
          if (raw.device_bytes && raw.device_bytes > source_allowance) {
            const auto reserved = source_tiles(raw.device_bytes);
            if (reserved.stores_full_three_center &&
                reserved.value_storage.pairs == tiles.value_storage.pairs &&
                reserved.value_storage.rank_capacity >= tiles.value_storage.rank_capacity) {
              source_allowance = raw.device_bytes;
              host_allowance = raw.host_peak_bytes;
              rebalanced_source = true;
            }
          }
        } catch (const DensityFittingBudgetError&) {
          // Optional source reuse must not invalidate an admitted value plan.
        }
      }
      if (tiles.stores_full_three_center && df_packed_pairs(tiles.value_storage.pairs) &&
          source_allowance) {
        checked(try_prepare_cuda_df_md_raw_source(source.get(), system, *auxiliary,
                                                  source_allowance, host_allowance, detail),
                detail);
        const auto extra_source =
            cuda_density_fitting_integral_source_device_bytes(source.get()) - metadata_bytes;
        if (rebalanced_source && extra_source)
          tiles = source_tiles(extra_source);
        else
          tiles.peak_workspace_bytes += extra_source;
        if (tiles.peak_workspace_bytes > plan_budget) {
          plan_budget = tiles.peak_workspace_bytes;
          resolved.value_bytes = plan_budget;
          resolved.total_bytes = add_size(plan_budget, resolved.response_bytes);
        }
        diagnostic.fitted_source = cuda_density_fitting_integral_source_diagnostic(source.get());
      }
      if (coulomb_only_packing && diagnostic.variant.df_md_coulomb_requested &&
          !tiles.stores_full_three_center) {
        // The incumbent deliberately spends spare capacity on raw panels. An
        // after-the-fact owner cannot fit there even when its whole footprint
        // is small. Reserve the exact native census first, without increasing
        // the value cap or borrowing the independently owned force allowance.
        const auto reserve = cuda_df_md_coulomb_reservation(system, *auxiliary, plan_budget);
        if (reserve && reserve < plan_budget) {
          try {
            if (metric_workspace) {
              tiles = plan_quoted_streamed_density_fitting_tiles(nbf, naux, plan_budget - reserve,
                                                                 metadata_bytes, *metric_workspace);
            } else {
              tiles = prefer_md_streamed
                          ? plan_streamed_density_fitting_tiles(nbf, naux, plan_budget - reserve,
                                                                metadata_bytes)
                          : plan_requested_density_fitting_tiles(
                                diagnostic.variant.df_pair_storage_request, 1, nbf, naux, nbf, 0,
                                plan_budget - reserve, metadata_bytes, true, 0, true);
            }
          } catch (const DensityFittingBudgetError&) {
            // The ordinary plan already fits. Optional owner storage must not
            // turn a supported low-memory calculation into a preparation error.
          }
        }
      }
#endif
      data.resolved_budget = resolved;
      data.df_gradient_budget = resolved.response_bytes;
      // A qualified automatic pure-J owner may reclaim fractional headroom
      // for its minimum resident plan. Publish the final complete allowance,
      // including any already allocated exact provider, rather than the
      // generic pre-promotion target.
      diagnostic.device_budget_bytes = diagnostic.device_bytes + resolved.total_bytes;
      diagnostic.response_device_bytes = resolved.response_bytes;
      runtime::df_progress::Scope budget_trace("prepared_df_resource_policy");
      runtime::df_progress::number("resolved_total_budget_bytes", resolved.total_bytes);
      runtime::df_progress::number("resolved_value_budget_bytes", resolved.value_bytes);
      runtime::df_progress::number("resolved_response_budget_bytes", resolved.response_bytes);
      runtime::df_progress::number("observed_free_device_bytes", resolved.observed_free_bytes);
      runtime::df_progress::number("value_peak_bytes", tiles.peak_workspace_bytes);
      if (metric_workspace)
        runtime::df_progress::number("quoted_metric_workspace_bytes", *metric_workspace);
#if GENERATIVEQC_HAS_CUDA
      runtime::df_progress::number("optional_value_ceiling_bytes", optional_ceiling);
      runtime::df_progress::number("optional_source_rebalanced", rebalanced_source);
#endif
      runtime::df_progress::label("value_source_mapping", diagnostic.fitted_source.value_mapping);
      runtime::df_progress::number("long_range_operator", data.range_omega > 0.0);
      runtime::df_progress::number("requested_occupied_rank", reserved_rank);
      runtime::df_progress::number("retained_occupied_rank", tiles.value_storage.rank_capacity);
      runtime::df_progress::number("value_storage",
                                   static_cast<unsigned>(tiles.value_storage.pairs));
      if (compact_ks_packed_rank != DfCompactKsPackedRank::Inactive)
        runtime::df_progress::number("compact_ks_packed", compact_packed_selected);
      budget_trace.finish();
      // Only the immutable pure-J method may request an unwhitened value
      // representation. Keep the same capacity/panels and exact raw source.
      tiles.value_storage.coulomb_only_raw =
          coulomb_only_packing && diagnostic.variant.df_raw_coulomb_requested &&
          tiles.stores_full_three_center &&
          tiles.value_storage.pairs == DfPairStorage::SymmetricLowerSingle &&
          tiles.value_storage.rank_capacity == 0;
      tiles.value_storage.stationary_response_refused = stationary_response_refused;
      // Permit post-eigensolve compressed resident promotion only for automatic
      // unconstrained plans so explicit positive device budgets and explicit
      // storage/streamed policies are never overridden or enlarged.
      tiles.value_storage.allow_compressed_promotion =
          !budget && resolved.live_resource && !prefer_md_streamed &&
          diagnostic.variant.df_pair_storage_request == DfPairStorageRequest::Automatic &&
          !tiles.stores_full_three_center;
      tiles.value_storage.compressed_promotion_headroom_bytes = resolved.response_bytes;
      bool compact_rank_refused = false;
      if (compact_packed_selected) {
        tiles.value_storage.compact_ks_packed_rank = compact_ks_packed_rank;
        tiles.value_storage.compact_ks_rank_refused = &compact_rank_refused;
      }
      data.value_storage = tiles.value_storage.pairs;
      diagnostic.variant.df_pair_storage = data.value_storage;
      CudaDensityFittingJkPlan* raw_plan{};
      // from_source owns the transferred handle on both success and failure.
      raw_source = source.release();
      const auto preparation = create_cuda_density_fitting_jk_plan_from_source(
          device, &raw_source, 1, nbf, naux, metrics, strategy.metric_relative_threshold,
          tiles.auxiliary_tile, tiles.ao_pair_tile, &raw_plan, diagnostic.fitted, detail,
          tiles.stores_full_three_center, tiles.value_storage, 0, metric_workspace);
      if (compact_packed_selected &&
          (compact_rank_refused || preparation == GENERATIVEQC_STATUS_OUT_OF_MEMORY)) {
#if GENERATIVEQC_HAS_CUDA
        const auto pending = cudaGetLastError();
        if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation)
          throw generativeqc::Error(GENERATIVEQC_STATUS_CUDA_ERROR, cudaGetErrorString(pending));
#endif
        throw CompactKsPackingDeclined{};
      }
      checked(preparation, detail);
      cuda_df.reset(raw_plan);
      diagnostic.compact_ks_packing_selected = compact_packed_selected;
#if GENERATIVEQC_HAS_CUDA
      if (coulomb_only_packing && diagnostic.variant.df_md_coulomb_requested) {
        // No additional allowance: installation receives only the resolved
        // value budget. Its optional host peak is bounded by that same cap.
        checked(
            try_install_cuda_df_md_coulomb(raw_plan, system, *auxiliary, plan_budget, plan_budget,
                                           diagnostic.fitted, detail, strategy.screening_tolerance),
            detail);
      }
#endif
      // Packed pure-J does not consume the dense host reader. Freeze its policy
      // without allocating an unused full A or displacing its generated schedule.
      checked(prepare_cuda_density_fitting_host_panels(
                  raw_plan, coulomb_only_packing ? 0 : plan_budget, diagnostic.fitted, detail),
              detail);
      if (!diagnostic.fitted.empty()) {
        // When an unconstrained streamed rank-deficient source (e.g. long-range
        // erf(omega*r)/r on ~100-atom systems) promotes in df_plan_setup to
        // compressed resident packed storage using verified live VRAM headroom,
        // reflect the promoted resident allowance before checking peak_device_bytes
        // so automatic RSH preparation does not spuriously throw std::bad_alloc
        // and fall back to exact 4-center direct ERIs.
        if (tiles.value_storage.allow_compressed_promotion && !diagnostic.fitted[0].streamed) {
          if (diagnostic.fitted[0].device_resident_bytes > resolved.value_bytes) {
            resolved.value_bytes = diagnostic.fitted[0].device_resident_bytes;
            resolved.total_bytes = add_size(resolved.value_bytes, resolved.response_bytes);
            diagnostic.device_budget_bytes =
                add_size(diagnostic.device_bytes, resolved.total_bytes);
          }
          data.resolved_budget = resolved;
          data.value_storage = diagnostic.fitted[0].pair_storage;
          diagnostic.variant.df_pair_storage = data.value_storage;
        }
        for (auto& item : diagnostic.fitted) {
          item.resolved_value_budget_bytes = resolved.value_bytes;
          item.resolved_response_budget_bytes = resolved.response_bytes;
          item.resolved_headroom_bytes = resolved.reserved_headroom_bytes;
          item.observed_free_device_bytes = resolved.observed_free_bytes;
          item.observed_total_device_bytes = resolved.observed_total_bytes;
          item.resource_policy_version = DfResolvedBudget::policy_version;
          item.resource_probe_live = resolved.live_resource;
        }
        diagnostic.device_bytes += diagnostic.fitted[0].device_resident_bytes;
      }
    }
    diagnostic.peak_device_bytes =
        add_size(diagnostic.device_bytes, diagnostic.response_device_bytes);
    if (diagnostic.peak_device_bytes > diagnostic.device_budget_bytes) throw std::bad_alloc();
    auto provider = [&](const FockTermSpec& term) -> std::optional<CudaFockProviderView> {
      if (!term.present) return {};
      return term.approximation == FockApproximation::Exact
                 ? CudaFockProviderView(cuda_exact.get())
                 : CudaFockProviderView(cuda_df.get(), *fitted);
    };
    cuda_view.emplace(strategy, diagnostic.nbf, diagnostic.ncoord, provider(strategy.spec.coulomb),
                      provider(strategy.spec.exchange));
    if (fitted && !diagnostic.fitted.empty()) {
      runtime::df_progress::Scope selection("prepared_df_value_owner");
      if (selection.enabled()) {
        const auto& stored = diagnostic.fitted.front();
        runtime::df_progress::number("long_range_operator", fitted->range_omega > 0.0);
        runtime::df_progress::number("value_storage", static_cast<unsigned>(stored.pair_storage));
        runtime::df_progress::number("compact_ks_packing_selected",
                                     diagnostic.compact_ks_packing_selected);
        runtime::df_progress::number("stored_factor_bytes", stored.stored_factor_bytes);
        runtime::df_progress::number("streamed", stored.streamed);
      }
    }
  }
};

PreparedFockPlan::PreparedFockPlan(const core::System& system, const core::System* auxiliary,
                                   ResolvedFockBuild strategy, int device, std::size_t budget,
                                   unsigned retained_direct_derivative_order,
                                   unsigned retained_fitted_derivative_order,
                                   FockOccupiedProjectionReservation projection_reservation,
                                   std::optional<CpuPackedEriPreparation> packed_eri,
                                   std::optional<CpuShellEriPreparation> shell_eri,
                                   bool* stationary_response_refused,
                                   DfCompactKsPackedRank compact_ks_packed_rank) {
  const auto prepare = [&](DfCompactKsPackedRank rank) {
    return std::make_unique<Impl>(system, auxiliary, strategy, device, budget,
                                  retained_direct_derivative_order,
                                  retained_fitted_derivative_order, projection_reservation,
                                  packed_eri, shell_eri, stationary_response_refused, rank);
  };
  try {
    impl_ = prepare(compact_ks_packed_rank);
  } catch (const CompactKsPackingDeclined&) {
    // The optional candidate and its source have been drained and destroyed.
    // Retry only a rank or resource decline, never the existing response gate.
    impl_ = prepare(DfCompactKsPackedRank::Inactive);
  }
}
PreparedFockPlan::~PreparedFockPlan() = default;
PreparedFockPlan::PreparedFockPlan(const core::System& system, integrals::IntegralData values,
                                   FockSpin spin, FockBackend backend, int device,
                                   std::size_t budget, ExternalBuilder builder)
    : impl_(std::make_unique<Impl>(system, std::move(values), spin, backend, device, budget,
                                   std::move(builder))) {}
const ResolvedFockBuild& PreparedFockPlan::strategy() const noexcept {
  return impl_->diagnostic.strategy;
}
const core::System& PreparedFockPlan::system() const noexcept { return impl_->orbital; }
const core::System* PreparedFockPlan::auxiliary_system() const noexcept {
  return impl_->auxiliary ? &*impl_->auxiliary : nullptr;
}
const integrals::IntegralData& PreparedFockPlan::one_electron() const noexcept {
  return impl_->one_electron();
}
void PreparedFockPlan::ensure_one_electron_derivatives() const {
  auto& one = impl_->fitted ? impl_->fitted->one_electron : impl_->exact;
  const auto coordinates = impl_->orbital.atoms.size() * 3;
  const auto elements = coordinates * one.nbf * one.nbf;
  if (one.ncoord == coordinates && one.hcore_derivative.size() == elements &&
      one.overlap_derivative.size() == elements)
    return;
  if (!impl_->fitted || !impl_->retained_fitted_derivative_order)
    throw std::logic_error("prepared Fock has no deferred one-electron derivative capability");
  runtime::df_progress::Scope export_trace("deferred_one_electron_derivatives");
  integrals::IntegralData derivatives;
  if (impl_->device_id < 0) {
    derivatives = integrals::build_integrals(impl_->orbital, true, false);
  } else {
    integrals::IntegralData cartesian;
    std::string detail;
    checked(build_cuda_one_electron_integrals_bounded_stack(impl_->device_id, impl_->orbital,
                                                            cartesian, detail, true, true),
            detail);
    derivatives = integrals::transform_integrals(cartesian, impl_->orbital);
  }
  if (derivatives.nbf != one.nbf || derivatives.ncoord != coordinates ||
      derivatives.hcore_derivative.size() != elements ||
      derivatives.overlap_derivative.size() != elements)
    throw std::runtime_error("deferred one-electron derivative shape mismatch");
  one.hcore_derivative = std::move(derivatives.hcore_derivative);
  one.overlap_derivative = std::move(derivatives.overlap_derivative);
  one.nuclear_repulsion_derivative = std::move(derivatives.nuclear_repulsion_derivative);
  one.ncoord = coordinates;
}
initial_guess::EigenOperation PreparedFockPlan::eigen_operation(EigenUse use) const {
  if (auto* explicit_owner = impl_->explicit_backend.get())
    return [explicit_owner](const auto& matrix, const auto* overlap, const auto* x, std::size_t n) {
      return explicit_owner->eigen(matrix, overlap, x, n);
    };
  auto* plan = impl_->cuda_df.get();
  if (!plan) return {};
  const char* control = use == EigenUse::Setup          ? "GENERATIVEQC_DF_REFERENCE_SETUP_EIGEN"
                        : use == EigenUse::Finalization ? "GENERATIVEQC_DF_REFERENCE_FINAL_EIGEN"
                                                        : nullptr;
  const char* value = control ? std::getenv(control) : nullptr;
  if (value && value[0] == '1' && value[1] == '\0') return {};
  const auto n = impl_->diagnostic.nbf;
  return [plan, n](const auto& matrix, const auto* overlap, const auto* x, std::size_t dimension) {
    if (dimension != n)
      throw std::invalid_argument("prepared DF eigen operation belongs to another AO dimension");
    reference::EigenResult frame;
    CudaDfEigenDiagnostic diagnostic;
    std::string detail;
    checked(solve_cuda_density_fitting_eigen(plan, matrix, overlap, x, frame.values, frame.vectors,
                                             diagnostic, detail),
            detail);
    return frame;
  };
}
std::vector<double> PreparedFockPlan::overlap_orthogonalizer(
    initial_guess::OverlapOrthogonalizer* external_cache) const {
  const auto& data = one_electron();
  auto* cache = impl_->cuda_view && impl_->fitted
                    ? (external_cache ? external_cache : &impl_->overlap_cache)
                    : nullptr;
  return initial_guess::prepare_overlap_orthogonalizer(system(), data.overlap, data.nbf, cache,
                                                       eigen_operation(EigenUse::Setup));
}
const DensityFittingScfData* PreparedFockPlan::cpu_fitted_data() const noexcept {
  return impl_->cpu_view && impl_->fitted ? &*impl_->fitted : nullptr;
}
const integrals::PackedSphericalEri* PreparedFockPlan::cpu_packed_eri() const noexcept {
  return impl_->packed_eri ? &*impl_->packed_eri : nullptr;
}
std::size_t PreparedFockPlan::cpu_observation_capacity() const noexcept {
  const auto* fitted = cpu_fitted_data();
  const auto& data = fitted ? fitted->one_electron : one_electron();
  const auto orbital_without_packed = runtime::add_capacity(
      runtime::vector_capacities(data.overlap, data.hcore, data.eri, data.overlap_derivative,
                                 data.hcore_derivative, data.eri_derivative,
                                 data.nuclear_repulsion_derivative, impl_->range_eri),
      impl_->overlap_cache.numeric_capacity_bytes());
  const auto orbital = runtime::add_capacity(orbital_without_packed,
                                             impl_->packed_eri ? impl_->packed_eri->capacity_bytes()
                                             : impl_->shell_eri ? impl_->shell_eri->capacity_bytes()
                                                                : 0);
  if (!fitted) return orbital;
  auto fitted_bytes = runtime::vector_capacities(
      fitted->raw.metric, fitted->raw.three_center, fitted->raw.metric_derivative,
      fitted->raw.three_center_derivative, fitted->three_center.values,
      fitted->three_center.auxiliary_major_values);
  if (fitted->streamed_coulomb) {
    const auto& s = *fitted->streamed_coulomb;
    fitted_bytes = runtime::add_capacity(
        fitted_bytes, runtime::vector_capacities(
                          s.integrals.metric, s.integrals.auxiliary_shell_bounds,
                          s.integrals.orbital_pair_bounds, s.metric_factor.inverse_square_root,
                          s.metric_pseudoinverse, s.anchor_density, s.anchor_coulomb));
  }
  return runtime::add_capacity(orbital, fitted_bytes);
}
const FockPreparationDiagnostic& PreparedFockPlan::diagnostic() const noexcept {
  return impl_->diagnostic;
}

bool PreparedFockPlan::density_fitting_response_valid() const noexcept {
  if (!impl_->fitted) return false;
  if (strategy().backend == FockBackend::Cpu) return impl_->metric_response_valid;
  const auto& metrics = impl_->diagnostic.fitted;
  return !metrics.empty() && std::all_of(metrics.begin(), metrics.end(),
                                         [](const auto& metric) { return metric.response_valid; });
}
CudaDensityFittingJkPlan* PreparedFockPlan::cuda_fitted_source() const noexcept {
  return impl_->cuda_df.get();
}

CudaDirectJkPlan* PreparedFockPlan::cuda_direct_source() const noexcept {
  return impl_->cuda_exact.get();
}
bool PreparedFockPlan::matches_system(const core::System& system) const noexcept {
  return !impl_->external_integrals && same_system(impl_->orbital, system);
}
DirectJkMatrices PreparedFockPlan::build(const std::vector<double>& density,
                                         const std::vector<double>& beta) const {
  if (impl_->external_builder) return impl_->external_builder(strategy().spec, density, beta);
  if (impl_->explicit_backend)
    return impl_->explicit_backend->build(strategy().spec, density, beta);
  return impl_->cpu_view ? impl_->cpu_view->build(density, beta)
                         : impl_->cuda_view->build(density, beta);
}
std::vector<double> PreparedFockPlan::energy_derivative(const std::vector<double>& density,
                                                        const std::vector<double>& beta) const {
  return impl_->cpu_view ? impl_->cpu_view->energy_derivative(density, beta)
                         : impl_->cuda_view->energy_derivative(density, beta);
}
FockEnergyDerivativeComponents PreparedFockPlan::energy_derivative_components(
    const std::vector<double>& density, const std::vector<double>& beta) const {
  return impl_->cpu_view ? impl_->cpu_view->energy_derivative_components(density, beta)
                         : impl_->cuda_view->energy_derivative_components(density, beta);
}
FockEnergyDerivativeComponents
PreparedFockPlan::energy_derivative_components_with_fitted_projection(
    const std::vector<double>& density, const std::vector<double>& beta,
    const CudaDfBorrowedFittedProjection& projection) const {
  return energy_derivative_components_with_cuda_df_state(density, beta, nullptr, &projection);
}

FockEnergyDerivativeComponents PreparedFockPlan::energy_derivative_components_with_cuda_df_state(
    const std::vector<double>& density, const std::vector<double>& beta,
    const CudaDfBorrowedResponseDensity* response_density,
    const CudaDfBorrowedFittedProjection* projection) const {
  if ((!response_density && !projection) || (response_density && !*response_density) ||
      (projection && !*projection) || !impl_->cuda_view || !impl_->cuda_df || !impl_->fitted)
    throw std::invalid_argument(
        "final CUDA DF response requires a prepared provider and valid borrowed state");

  auto derivative_spec = impl_->diagnostic.strategy.spec;
  derivative_spec.derivative_order = 1;
  const auto derivative_strategy = resolve_fock_build(
      derivative_spec, FockBackend::Cuda, impl_->diagnostic.strategy.screening_tolerance,
      impl_->diagnostic.strategy.metric_relative_threshold);
  CudaFockProviderView provider(impl_->cuda_df.get(), *impl_->fitted);
  provider.validate(derivative_strategy);
  provider.validate_density(density, beta, true);

  FockEnergyDerivativeComponents result{std::vector<double>(impl_->diagnostic.ncoord),
                                        std::vector<double>(impl_->diagnostic.ncoord)};
  // U aliases provider projection scratch and is a one-shot lease. Consume K
  // before the ordinary J response is allowed to reuse that scratch. The
  // resident density is intentionally J-only in this first integration.
  if (derivative_spec.exchange.present) {
    auto exchange = derivative_spec;
    exchange.coulomb.present = false;
    result.exchange = provider.derivative(exchange, density, beta, projection);
  }
  if (derivative_spec.coulomb.present) {
    auto coulomb = derivative_spec;
    coulomb.exchange.present = false;
    result.coulomb = provider.derivative(coulomb, density, beta, nullptr, response_density);
  }
  return result;
}
generativeqc_status PreparedFockPlan::consume_fitted_energy_derivatives(
    int device, void* stream, const double* alpha, const double* beta, const double* total,
    const CudaDerivativeSourceConsumer& consume, std::string& detail, bool range_correction,
    const CudaDfBorrowedFittedProjection* projection, bool combine_full_range,
    const CudaDfBorrowedOccupiedFactor* factor) const {
  if (!impl_->cuda_df || !impl_->fitted || !impl_->retained_fitted_derivative_order) {
    detail = "prepared provider has no retained CUDA DF derivative source";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  const auto& data = *impl_->fitted;
  const auto& spec = strategy().spec;
  const bool unrestricted = spec.spin == FockSpin::Unrestricted;
  if (!alpha || !total || (unrestricted && !beta) || !consume || !data.df_gradient_orbital ||
      !data.df_gradient_auxiliary ||
      (projection &&
       (!*projection || unrestricted || !spec.exchange.present || range_correction)) ||
      (factor &&
       (!*factor || unrestricted || !range_correction || spec.coulomb.present ||
        !spec.exchange.present || factor->device_id != device || factor->nbf != data.raw.nbf))) {
    detail = "incomplete native DF stationary density/source lease";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  auto derivative = strategy();
  derivative.spec.derivative_order = 1;
  CudaFockProviderView(impl_->cuda_df.get(), data).validate(derivative);
  std::vector<double> unused;
  const auto submit = [&](std::span<const DensityFittingDensityResponse> terms,
                          std::array<const double*, 2> densities, CudaDerivativeSourceKind kind,
                          const CudaDfBorrowedFittedProjection* occupied = nullptr) {
    const CudaDfResidentForceRequest request{device,    stream, data.raw.nbf * data.raw.nbf,
                                             densities, kind,   consume};
    return execute_cuda_density_fitting_generated_force_response(
        impl_->cuda_df.get(), 0, *data.df_gradient_orbital, *data.df_gradient_auxiliary,
        data.raw.three_center, data.raw.metric, terms, data.df_gradient_mapping,
        data.df_gradient_budget, 0, unused, detail, nullptr, nullptr, occupied, nullptr, nullptr,
        &request, factor);
  };
  // U aliases the provider's mutable response scratch. Exchange must consume
  // its authenticated lease before even a pure-J call revokes or overwrites it.
  if (combine_full_range && !unrestricted && !range_correction && spec.coulomb.present &&
      spec.exchange.present && spec.coulomb.op == FockOperator::FullRange &&
      spec.exchange.op == FockOperator::FullRange) {
    // RKS alpha is the total physical density. The response already supports
    // both cotangents and can use the final occupied projection to obtain J's
    // potential as well. Contract each A/M derivative once, after summing the
    // exact weights; no independent component is manufactured from that sum.
    const DensityFittingDensityResponse term{
        {}, spec.coulomb.coefficient, -0.5 * spec.exchange.coefficient};
    return submit({&term, 1}, {alpha, nullptr}, CudaDerivativeSourceKind::FullRangeJkSum,
                  projection);
  }
  if (spec.exchange.present) {
    // Same energy/Fock coefficient conversion as CudaFockProviderView::derivative.
    const double coefficient = -0.5 * spec.exchange.coefficient;
    const std::array<DensityFittingDensityResponse, 2> terms{
        {{{}, 0, coefficient}, {{}, 0, coefficient}}};
    const auto status = submit({terms.data(), unrestricted ? 2U : 1U}, {alpha, beta},
                               range_correction ? CudaDerivativeSourceKind::RangeCorrection
                                                : CudaDerivativeSourceKind::Exchange,
                               projection);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  }
  if (spec.coulomb.present) {
    const DensityFittingDensityResponse term{{}, spec.coulomb.coefficient, 0};
    const auto status = submit({&term, 1}, {total, nullptr}, CudaDerivativeSourceKind::Coulomb);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}

std::vector<double> PreparedFockPlan::retained_exchange_derivative_with_occupied_factor(
    const std::vector<double>& density, const CudaDfBorrowedOccupiedFactor& factor) const {
  auto spec = strategy().spec;
  if (!impl_->cuda_df || !impl_->fitted || !impl_->retained_fitted_derivative_order || !factor ||
      spec.spin != FockSpin::Restricted || spec.coulomb.present || !spec.exchange.present ||
      spec.exchange.approximation != FockApproximation::DensityFitted)
    throw std::invalid_argument("occupied response requires a retained restricted DF exchange");
  spec.derivative_order = 1;
  const auto resolved = resolve_fock_build(spec, FockBackend::Cuda, strategy().screening_tolerance,
                                           strategy().metric_relative_threshold);
  const auto& data = *impl_->fitted;
  CudaFockProviderView provider(impl_->cuda_df.get(), data);
  provider.validate(resolved);
  provider.validate_density(density, {}, true);
  const DensityFittingDensityResponse term{density, 0.0, -0.5 * spec.exchange.coefficient};
  std::vector<double> result;
  std::string detail;
  checked(execute_cuda_density_fitting_generated_force_response(
              impl_->cuda_df.get(), 0, impl_->orbital, *impl_->auxiliary, data.raw.three_center,
              data.raw.metric, {&term, 1}, data.df_gradient_mapping, data.df_gradient_budget, 0,
              result, detail, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &factor),
          detail);
  return result;
}

std::vector<double> PreparedFockPlan::retained_energy_derivative(
    const std::vector<double>& density, const std::vector<double>& beta) const {
  return impl_->cpu_view ? impl_->cpu_view->retained_energy_derivative(density, beta)
                         : impl_->cuda_view->retained_energy_derivative(density, beta);
}
bool PreparedFockPlan::matches(
    const core::System& orbital, const core::System* auxiliary, const ResolvedFockBuild& strategy,
    int device, std::size_t budget, unsigned minimum_direct_derivative_order,
    unsigned minimum_fitted_derivative_order,
    FockOccupiedProjectionReservation projection_reservation) const noexcept {
  if (impl_->external_integrals || projection_reservation != impl_->projection_reservation ||
      minimum_direct_derivative_order > 1 || minimum_fitted_derivative_order > 1 ||
      (minimum_direct_derivative_order &&
       (!impl_->cuda_exact ||
        impl_->diagnostic.direct.derivative_order < minimum_direct_derivative_order)) ||
      minimum_fitted_derivative_order > impl_->retained_fitted_derivative_order)
    return false;
  if (impl_->cuda_df && !cuda_density_fitting_host_policy_matches(impl_->cuda_df.get()))
    return false;
  if (impl_->diagnostic.strategy != strategy || !same_system(impl_->orbital, orbital)) return false;
  try {
    auto variant = execution_variant(strategy, impl_->retained_fitted_derivative_order != 0);
    // Automatic storage is resolved once against the prepared owner's budget.
    // Keep that actual layout, while still invalidating auto -> explicit changes.
    if (variant.df_pair_storage_request == DfPairStorageRequest::Automatic)
      variant.df_pair_storage = impl_->diagnostic.variant.df_pair_storage;
    if (strategy.backend == FockBackend::Cuda &&
        (device != impl_->device_id || budget != impl_->requested_budget ||
         variant != impl_->diagnostic.variant))
      return false;
    if (strategy.backend == FockBackend::Cpu && impl_->auxiliary &&
        budget != impl_->requested_budget)
      return false;
  } catch (...) {
    // A malformed selector invalidates replay; fresh preparation reports the
    // configuration error through its ordinary status/exception boundary.
    return false;
  }
  return !impl_->auxiliary || same_system(*impl_->auxiliary, auxiliary ? *auxiliary : orbital);
}

}  // namespace generativeqc::scf
