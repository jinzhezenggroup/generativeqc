#include <stdexcept>
#include <vector>

#include "dft/contracted_coulomb.hpp"
#include "dft/cuda_ks_grid_reference.hpp"
#include "dft/cuda_ks_wb97mv_model.hpp"
#include "dft/cuda_ks_wb97mv_nuclear_jk.hpp"
#include "dft/semilocal_family.hpp"
#include "integrals/coulomb_derivative_envelope.hpp"
#include "methods/dft_method.hpp"
#include "runtime/cuda_component_trace.hpp"
#include "runtime/resource_cuda.cuh"
#include "scf/fock_prepared.hpp"

namespace generativeqc::dft {
namespace {
void check(cudaError_t error) {
  if (error == cudaErrorMemoryAllocation) throw std::bad_alloc();
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void require(bool valid, const char* message) {
  if (!valid) throw std::invalid_argument(message);
}
}  // namespace
struct CudaKsWb97mvNuclearJk::Impl {
  methods::PreparedBatch& batch;
  std::size_t item;
  CudaKsFinalStateToken expected;
  CudaKsGridReference grid;
  CudaKsResidentFockBinding fock;
  CudaWb97mvNuclearJk response;
  void* arena{};
  cudaStream_t stream{};
  Impl(methods::PreparedBatch& owner, std::size_t index, CudaKsFinalStateToken token)
      : batch(owner), item(index), expected(std::move(token)), grid(batch, item, expected) {}
  ~Impl() {
    if (stream) (void)cudaStreamSynchronize(stream);
    if (arena) (void)runtime::resource_cuda_free(arena);
  }
  static cudaError_t authenticate(void* context) noexcept {
    auto& self = *static_cast<Impl*>(context);
    try {
      CudaKsResidentFockBinding current;
      std::string detail;
      if (methods::detail::dft_cuda_resident_fock_sources(self.batch, self.item, self.expected,
                                                          current,
                                                          detail) != GENERATIVEQC_STATUS_SUCCESS ||
          current != self.fock)
        return cudaErrorInvalidResourceHandle;
      const auto lease = self.grid.reference();
      return lease.authenticate ? lease.authenticate(lease.owner) : cudaErrorInvalidResourceHandle;
    } catch (...) {
      return cudaErrorUnknown;
    }
  }
};
CudaKsWb97mvNuclearJk::CudaKsWb97mvNuclearJk() = default;
CudaKsWb97mvNuclearJk::~CudaKsWb97mvNuclearJk() = default;
generativeqc_status CudaKsWb97mvNuclearJk::prepare(methods::PreparedBatch& batch, std::size_t item,
                                                   const CudaKsFinalStateToken& expected,
                                                   const CudaWb97mvJkOptions& options,
                                                   std::string& detail, bool screened_frozen,
                                                   CudaWb97mvJkAdmissionFailure* failure) {
  impl_.reset();
  if (failure) *failure = CudaWb97mvJkAdmissionFailure::other;
  try {
    auto candidate = std::make_unique<Impl>(batch, item, expected);
    auto status = candidate->grid.prepare(detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    status = methods::detail::dft_cuda_resident_fock_sources(batch, item, expected, candidate->fock,
                                                             detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    require(cuda_ks_hessian_model_matches(expected, candidate->fock),
            "J/K nuclear response requires a matched native Hessian Fock model");
    auto bound_options = options;
    require(!options.range_exchange, "native nuclear J/K binds exchange from its live KS state");
    if (!candidate->fock.correction) {
      const auto& exchange = candidate->fock.primary->strategy().spec.exchange;
      const auto fraction = -exchange.coefficient * (candidate->fock.spins == 1 ? 2 : 1);
      require(exchange.present ? (options.part == CudaWb97mvJkPart::full_hybrid &&
                                  options.full_exchange_fraction == fraction)
                               : options.part == CudaWb97mvJkPart::coulomb,
              "native nuclear source does not match the full-range Fock identity");
    } else {
      require(!candidate->fock.fitted_range && options.part != CudaWb97mvJkPart::full_hybrid,
              "exact nuclear J/K cannot substitute for an accepted fitted LR correction");
      if (expected.identity.model.functional != semilocal_family_code(SemilocalFamily::Wb97mv)) {
        const auto& primary = candidate->fock.primary->strategy().spec;
        const bool fitted = primary.coulomb.approximation == scf::FockApproximation::DensityFitted;
        require(
            options.part == (fitted ? CudaWb97mvJkPart::correction : CudaWb97mvJkPart::exact),
            "native range-separated response requires the complete exact source for its primary");
        const auto& correction = candidate->fock.correction->spec.exchange;
        const double occupation = candidate->fock.spins == 1 ? 2.0 : 1.0;
        bound_options.range_exchange = CudaWb97mvJkOptions::RangeExchange{
            primary.exchange.present ? -occupation * primary.exchange.coefficient : 0.0,
            -occupation * correction.coefficient, correction.omega};
      }
    }
    require(
        candidate->fock.primary->strategy().spec.coulomb.approximation !=
                scf::FockApproximation::DensityFitted ||
            options.part == CudaWb97mvJkPart::correction,
        "DF nuclear owner admits only exact LR correction; fitted primary response is separate");
    const auto shape = candidate->grid.shape();
    const auto lease = candidate->grid.reference();
    const auto& system = candidate->fock.primary->system();
    int device{-1};
    check(cudaGetDevice(&device));
    require(candidate->fock.device_id == device && lease.device_id == device &&
                lease.stream == reinterpret_cast<cudaStream_t>(candidate->fock.stream) &&
                shape.nao == candidate->fock.nao && shape.spins == candidate->fock.spins &&
                shape.atoms == system.atoms.size(),
            "J/K source differs from its canonical native KS owner");
    candidate->stream = lease.stream;
    cudaStreamCaptureStatus capture{};
    check(cudaStreamIsCapturing(candidate->stream, &capture));
    require(capture == cudaStreamCaptureStatusNone, "J/K source preparation cannot capture");
    std::vector<integrals::CudaOneElectronShell> shells;
    std::size_t primitive_begin{}, ao_begin{};
    for (const auto& shell : system.shells) {
      const auto angular = static_cast<std::size_t>(shell.angular_momentum);
      const auto count = system.basis_representation == core::kSphericalBasis
                             ? 2 * angular + 1
                             : (angular + 1) * (angular + 2) / 2;
      shells.push_back(
          {shell.atom_index, angular, primitive_begin, shell.primitives.size(), ao_begin, count});
      primitive_begin += shell.primitives.size();
      ao_begin += count;
    }
    require(primitive_begin == shape.primitives && ao_begin == shape.nao,
            "J/K topology differs from normalized native basis");
    const CudaWb97mvJkShape integral_shape{shape.atoms, shape.primitives, shape.nao, shape.spins};
    runtime::cuda_trace::TraceOperation trace("hessian_exact_nuclear_prepare", candidate->stream,
                                              {1, shape.nao, 0, true, screened_frozen});
    integrals::CoulombDerivativeOmissions omissions;
    if (screened_frozen) {
      int shared_bytes{};
      check(cudaDeviceGetAttribute(&shared_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
      bound_options.contract_frozen_coulomb =
          system.basis_representation != core::kSphericalBasis &&
          shared_bytes >= hessian_aot::contracted::max_quartet_shared_bytes;
      runtime::cuda_trace::TraceRegion certify("hessian_exact_certificate", candidate->stream);
      require(shape.spins == 1 && !bound_options.range_exchange &&
                  (bound_options.part == CudaWb97mvJkPart::coulomb ||
                   bound_options.part == CudaWb97mvJkPart::full_hybrid),
              "screened frozen derivatives require restricted full-range Direct J/K");
      const auto envelope_candidate_limit = bound_options.max_frozen_replay_candidates
                                                ? bound_options.max_frozen_replay_candidates
                                                : 200'000;
      omissions = integrals::coulomb_derivative_omissions(
          system, integrals::CoulombDerivativeOmissions::max_bound, envelope_candidate_limit,
          bound_options.contract_frozen_coulomb);
      require(omissions.size() != 0, "no certified frozen sources within the census budget");
      runtime::cuda_trace::trace_counter("omitted_source_groups", omissions.size());
      bound_options.max_frozen_replay_candidates = envelope_candidate_limit;
    }
    const auto* certificate = screened_frozen ? &omissions : nullptr;
    CudaWb97mvNuclearJk::Plan plan;
    const auto admit = [&] {
      const auto admission =
          runtime::cuda_trace::trace_call("hessian_exact_window_inventory", candidate->stream, [&] {
            return plan.build(integral_shape, shells, bound_options, &detail, certificate, failure);
          });
      if (admission == cudaErrorInvalidValue)
        throw std::runtime_error("J/K workspace admission: " + detail);
      check(admission);
    };
    admit();
    bool host_oom{};
    auto allocation = runtime::resource_cuda_malloc(&candidate->arena, plan.bytes(), &host_oom);
    if (allocation == cudaErrorMemoryAllocation && !host_oom && plan.frozen_multi_right_bytes()) {
      // No workspace has been bound or written. Readmit the incumbent layout
      // under the same lease before retrying the allocation.
      (void)cudaGetLastError();
      bound_options.max_frozen_multi_right_bytes = 0;
      admit();
      allocation = runtime::resource_cuda_malloc(&candidate->arena, plan.bytes());
    }
    check(allocation);
    const CudaWb97mvJkReference reference{lease.basis, device, candidate->stream,
                                          Impl::authenticate, candidate.get()};
    check(runtime::cuda_trace::trace_call("hessian_exact_bind", candidate->stream, [&] {
      return candidate->response.prepare(plan, reference, candidate->arena, plan.bytes());
    }));
    impl_ = std::move(candidate);
    detail.clear();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const std::bad_alloc&) {
    detail = "native J/K source allocation failed";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (const std::exception& error) {
    detail = error.what();
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
}
cudaError_t CudaKsWb97mvNuclearJk::complete_directional_prepare() noexcept {
  return impl_ ? impl_->response.complete_directional_prepare() : cudaErrorInvalidResourceHandle;
}
cudaError_t CudaKsWb97mvNuclearJk::apply(const double* direction, const double* delta_density,
                                         const CudaWb97mvJkOutput& output,
                                         cudaStream_t stream) noexcept {
  if (!impl_) return cudaErrorInvalidResourceHandle;
  const auto lease = impl_->grid.reference();
  if (!lease.density) return cudaErrorInvalidResourceHandle;
  return impl_->response.apply(direction, lease.density, delta_density, output, stream);
}
cudaError_t CudaKsWb97mvNuclearJk::enqueue_private_frozen_column(
    std::size_t column, const double* direction, const double* delta_density,
    const CudaWb97mvJkOutput& output, int* transaction_status, cudaStream_t stream) noexcept {
  if (!impl_) return cudaErrorInvalidResourceHandle;
  const auto lease = impl_->grid.reference();
  if (!lease.density) return cudaErrorInvalidResourceHandle;
  return impl_->response.enqueue_private_fresh(direction, lease.density, delta_density, output,
                                               transaction_status, stream, column);
}
cudaError_t CudaKsWb97mvNuclearJk::enqueue_private_frozen_dense(double* direction,
                                                                const double* zero_delta_density,
                                                                double* table,
                                                                int* transaction_status,
                                                                cudaStream_t stream) noexcept {
  if (!impl_) return cudaErrorInvalidResourceHandle;
  const auto lease = impl_->grid.reference();
  if (!lease.density) return cudaErrorInvalidResourceHandle;
  const auto before = impl_->response.work();
  const auto error = impl_->response.enqueue_private_frozen_dense(
      direction, lease.density, zero_delta_density, table, transaction_status, stream);
  const auto& after = impl_->response.work();
  namespace trace = runtime::cuda_trace;
  trace::trace_counter("exact_frozen_field_values",
                       after.frozen_field_values - before.frozen_field_values);
  trace::trace_counter("exact_frozen_local_values",
                       after.frozen_local_values - before.frozen_local_values);
  trace::trace_counter("exact_frozen_owner_segments",
                       after.frozen_owner_segments - before.frozen_owner_segments);
  trace::trace_counter("exact_frozen_projection_launches",
                       after.projection_launches - before.projection_launches);
  trace::trace_counter("exact_frozen_reduction_launches",
                       after.reduction_launches - before.reduction_launches);
  trace::trace_counter("exact_frozen_separate_fold_launches",
                       after.frozen_local_fold_launches - before.frozen_local_fold_launches);
  trace::trace_counter(
      "exact_primitive_geometry_evaluations",
      after.primitive_geometry_evaluations - before.primitive_geometry_evaluations);
  trace::trace_counter("exact_frozen_mixed_right_lanes",
                       after.frozen_mixed_right_lanes - before.frozen_mixed_right_lanes);
  trace::trace_counter("exact_frozen_multi_right_windows",
                       after.frozen_multi_right_windows - before.frozen_multi_right_windows);
  trace::trace_counter("exact_frozen_directional_windows",
                       after.frozen_directional_windows - before.frozen_directional_windows);
  trace::trace_counter("exact_frozen_multi_right_sources",
                       after.frozen_multi_right_sources - before.frozen_multi_right_sources);
  trace::trace_maximum("exact_frozen_multi_right_bytes", after.frozen_multi_right_bytes);
  return error;
}
const CudaWb97mvJkWork& CudaKsWb97mvNuclearJk::work() const noexcept {
  static const CudaWb97mvJkWork empty;
  return impl_ ? impl_->response.work() : empty;
}
}  // namespace generativeqc::dft
