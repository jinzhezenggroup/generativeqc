#pragma once

// Included after an isolated compiler-emitted profile wrapper. This adapter
// owns only transport, complete-source admission and borrowed-stream lifetime;
// XC/AO/Becke, nuclear derivatives and the terminal sum remain emitted
// programs.
#include "cuda_stationary_binding.hpp"
#include "dft/native_stationary_shared_kernels.hpp"

namespace generativeqc_stationary_cuda {
struct NativeOwner {
  Owner* scientific{};
  cudaStream_t integral_stream{};
  bool integral_pending{}, nuclear_ready{};
  uint64_t integral_mask{}, grid_points{}, nonlocal_points{};
  // A coalesced J/K source satisfies both inputs of the compiler-verified unit
  // reduction, but deliberately cannot satisfy either component diagnostic.
  uint64_t combined_integral_mask{};
};

/** Optional pair panels share the cached tier, never the mandatory force arena.
 * Partition response is independent of the XC/spin profile. Small systems and
 * reduced-lane owners retain the existing bounded cooperative executor. */
size_t native_phased_becke_bytes(size_t atoms, size_t points, size_t lanes) {
  if (!native_phased_becke_min_atoms || atoms < native_phased_becke_min_atoms ||
      atoms <= stationary_becke_retained_max_atoms || lanes != points)
    return 0;
  return phased_allocation(atoms, points);
}

size_t native_numeric_bytes(size_t atoms, size_t aos, size_t primitives, size_t points,
                            size_t tasks, size_t spins, size_t lanes, bool center_cache) {
  const auto bounded =
      allocation(atoms, aos, primitives, points, tasks, spins, lanes, center_cache);
  return generativeqc::runtime::size_add(
      bounded, center_cache ? native_phased_becke_bytes(atoms, points, lanes) : 0);
}

/** Disjoint source slots may be populated on the existing provider stream.
 * A pending stream remains retained until publication, reset or destruction,
 * even if the provider callback subsequently fails. */
void native_drain_integrals(NativeOwner& owner) {
  if (!owner.integral_pending) return;
  auto stream = owner.integral_stream;
  finished(*owner.scientific, stream);
  owner.integral_pending = false;
  owner.integral_stream = nullptr;
}

/** Re-enter the outer guard without flattening typed inner executor failures.
 * A driver fault must never become a seed-related numerical retry. */
void native_require_status(int status, const char* error, size_t error_size, const char* fallback) {
  const auto* detail = error && error_size ? error : fallback;
  if (status == 2) throw DeviceAllocationError(detail);
  if (status == 3) throw std::bad_alloc();
  if (status == 4) throw DeviceRuntimeError(detail);
  if (status) throw std::runtime_error(detail);
}

int native_create(int device, int major, int minor, size_t atoms, size_t aos, size_t primitives,
                  size_t points, size_t tasks, size_t spin_blocks, size_t primitive_work,
                  size_t budget, size_t lanes, size_t threads, void** output, char* error,
                  size_t error_size) {
  if (output) *output = nullptr;
  return guarded(nullptr, error, error_size, [&] {
    if (!output || spin_blocks != stationary_spin_blocks)
      throw std::invalid_argument("native stationary profile spin mismatch");
    auto owner = std::make_unique<NativeOwner>();
    void* scientific = nullptr;
    const auto status =
        stationary_create(device, major, minor, atoms, aos, primitives, points, tasks, spin_blocks,
                          primitive_work, budget, lanes, threads, &scientific, error, error_size);
    native_require_status(status, error, error_size, "stationary owner creation failed");
    owner->scientific = static_cast<Owner*>(scientific);
    try {
      if (atoms >= 2) {
        // The shared-memory cooperative fallback has a different launch
        // contract from the separately allocated global-memory phase panels.
        // The executor checks the actual footprint against the active device.
        const size_t rows = std::min(atoms - 1, size_t{stationary_becke_pair_tile_rows});
        const size_t states = atoms <= stationary_becke_retained_max_atoms
                                  ? atoms * (atoms - 1) / 2
                                  : rows * (2 * atoms - rows - 1) / 2;
        const size_t shared =
            stationary_becke_control_bytes + sizeof(generativeqc_grid_adjoint::PointPair) * states;
        native_require_status(stationary_configure_becke(scientific, stationary_becke_threads,
                                                         shared, error, error_size),
                              error, error_size, "stationary cooperative schedule failed");
      }
      const auto phased_bytes = native_phased_becke_bytes(atoms, points, lanes);
      if (phased_bytes && phased_bytes <= budget - owner->scientific->bytes)
        native_require_status(
            stationary_configure_phased_becke_v1(scientific, phased_bytes, error, error_size),
            error, error_size, "stationary phased schedule failed");
    } catch (...) {
      stationary_destroy(scientific);
      throw;
    }
    *output = owner.release();
  });
}

#if defined(GENERATIVEQC_NATIVE_STAGED_POINT)
int native_point_metrics(void* pointer, uint64_t* output, size_t count) {
  const auto* owner = static_cast<const NativeOwner*>(pointer);
  if (!owner || !output || count != 3) return 1;
  const auto& scientific = *owner->scientific;
  output[0] = scientific.points * sizeof(StationaryPointValue);
  output[1] = scientific.staged_point_launches;
  output[2] = scientific.staged_point_count;
  return 0;
}

/** Attach one process-lifetime point program before topology or source work.
 * A shared consumer cannot substitute another ingredient layout, and immutable
 * attachment prevents warm/replay calls from switching science under a token. */
int native_bind_point(void* pointer, const generativeqc::dft::CudaXcPointProgram* program,
                      char* error, size_t error_size) {
  auto* owner = static_cast<NativeOwner*>(pointer);
  return guarded(owner ? owner->scientific : nullptr, error, error_size, [&] {
    constexpr unsigned mask = stationary_coefficients == 1   ? 1
                              : stationary_coefficients == 4 ? 7
                                                             : 15;
    if (!owner || !program || !program->launch_stationary || program->ingredient_mask != mask ||
        owner->scientific->point_launcher || owner->scientific->topology_ready ||
        owner->scientific->geometry_pending)
      throw std::invalid_argument("invalid staged stationary point binding");
    owner->scientific->point_launcher = program->launch_stationary;
  });
}
#endif

int native_topology(void* pointer, const double* primitives, const int64_t* ranges,
                    const double* norms, const int64_t* ao_atoms, char* error, size_t error_size) {
  auto* owner = static_cast<NativeOwner*>(pointer);
  if (!owner)
    return guarded(nullptr, error, error_size,
                   [] { throw std::invalid_argument("null native stationary owner"); });
  return stationary_topology(owner->scientific, primitives, ranges, norms, ao_atoms, error,
                             error_size);
}

int native_grid_topology(void* pointer, const size_t* offsets, const double* radii, size_t atoms,
                         char* error, size_t error_size) {
  auto* owner = static_cast<NativeOwner*>(pointer);
  // Initial V4 grid topology is installed before AO topology. Only an active
  // geometry submission needs a fence when switching XC/nonlocal grids.
  if (owner && owner->scientific->geometry_pending) {
    const auto status = stationary_geometry_drain(owner->scientific, error, error_size);
    if (status) return status;
  }
  return stationary_grid_topology_v1(owner ? owner->scientific : nullptr, offsets, radii, atoms,
                                     error, error_size);
}

int native_reset_geometry(void* pointer, const double* centers, double tolerance, char* error,
                          size_t error_size) {
  auto* owner = static_cast<NativeOwner*>(pointer);
  return guarded(owner ? owner->scientific : nullptr, error, error_size, [&] {
    if (!owner) throw std::invalid_argument("null native stationary owner");
    owner->scientific->context.check_device();
    // Reset discards failed sources, but must still fence their storage users.
    // Do not revalidate the discarded sticky numeric status before clearing it.
    if (owner->integral_pending) {
      cuda_check(cudaStreamSynchronize(owner->integral_stream));
      ++owner->scientific->synchronizations;
      owner->integral_pending = false;
      owner->integral_stream = nullptr;
    }
    native_require_status(
        stationary_geometry_reset(owner->scientific, centers, tolerance, error, error_size), error,
        error_size, "stationary geometry reset failed");
    owner->integral_mask = 0;
    owner->combined_integral_mask = 0;
    owner->grid_points = 0;
    owner->nonlocal_points = 0;
    owner->nuclear_ready = false;
  });
}

int native_consume_integrals(void* pointer, const generativeqc::scf::CudaDerivativeSourceView* view,
                             char* error, size_t error_size) {
  using namespace generativeqc::scf;
  auto* owner = static_cast<NativeOwner*>(pointer);
  return guarded(owner ? owner->scientific : nullptr, error, error_size, [&] {
    if (!owner || !view) throw std::invalid_argument("null native stationary source lease");
    auto& scientific = *owner->scientific;
    check(scientific);
    if (!view->values || view->device != scientific.context.device ||
        view->coordinates != 3 * scientific.atoms || !view->producer_stream)
      throw std::invalid_argument("native stationary source device/extent mismatch");
    const auto stream = reinterpret_cast<cudaStream_t>(view->producer_stream);
    cudaStreamCaptureStatus capture{};
    cuda_check(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone)
      throw std::invalid_argument("native stationary sources require a noncapturing stream");
    // Independent fitted/range providers retain their ordinary streams. Finish
    // the preceding borrow before the next provider may read or replace a slot.
    if (owner->integral_pending && owner->integral_stream != stream) native_drain_integrals(*owner);
    size_t slot = 0;
    uint64_t mask = 0;
    double* second = nullptr;
    if (view->kind == CudaDerivativeSourceKind::OneElectron) {
      slot = native_one_electron_slot;
    } else if (view->kind == CudaDerivativeSourceKind::OverlapPulay) {
      slot = native_overlap_slot;
    } else if (view->kind == CudaDerivativeSourceKind::Coulomb) {
      slot = native_coulomb_slot;
    } else if (view->kind == CudaDerivativeSourceKind::Exchange) {
      if constexpr (native_short_exchange_slot >= 0)
        slot = size_t(native_short_exchange_slot);
      else if constexpr (native_exchange_slot >= 0)
        slot = native_exchange_storage_slot;
      else
        throw std::invalid_argument("profile has no exchange source");
    } else if (view->kind == CudaDerivativeSourceKind::RangeCorrection) {
      if constexpr (native_short_exchange_slot >= 0 && native_long_exchange_slot >= 0) {
        constexpr unsigned short_shift = native_short_exchange_slot >= 0
                                             ? static_cast<unsigned>(native_short_exchange_slot)
                                             : 0U;
        constexpr unsigned long_shift =
            native_long_exchange_slot >= 0 ? static_cast<unsigned>(native_long_exchange_slot) : 0U;
        const auto short_mask = uint64_t{1} << short_shift;
        const auto long_mask = uint64_t{1} << long_shift;
        if (view->channels != 1 || !(owner->integral_mask & short_mask) ||
            (owner->integral_mask & long_mask))
          throw std::invalid_argument("mixed range source is incomplete or duplicated");
        const auto fraction =
            native_short_exchange / (native_long_exchange - native_short_exchange);
        owner->integral_stream = stream;
        owner->integral_pending = true;
        cuda_check(generativeqc::dft::launch_native_stationary_range_correction(
            view->values, view->coordinates, fraction,
            view->convention == CudaDerivativeConvention::Force ? -1.0 : 1.0,
            scientific.sources + size_t(native_short_exchange_slot) * view->coordinates,
            scientific.sources + size_t(native_long_exchange_slot) * view->coordinates,
            scientific.context.error, stream));
        ++scientific.launches;
        owner->integral_mask |= long_mask;
        return;
      } else
        throw std::invalid_argument("profile has no range exchange sources");
    } else if (view->kind == CudaDerivativeSourceKind::FullRangeJkSum) {
      if constexpr (((native_exchange_slot >= 0 && native_short_exchange_slot < 0 &&
                      native_long_exchange_slot < 0) ||
                     (native_short_exchange_slot >= 0 && native_long_exchange_slot >= 0)) &&
                    stationary_spin_blocks == 1) {
        // The compiler validates an ordered unit-source sum before emitting
        // this adapter. J+K_full can therefore occupy J's existing reduction
        // slot with a zero exchange slot. For RSH profiles, RangeCorrection
        // subsequently recomposes (0, R) into (sr, lr) with sr + lr = R so the
        // reduced sum is identically J + K_full + R without contracting the
        // full-range three-center derivative integrals twice. The combined mask
        // explicitly records coalescence so diagnostic source_span calls refuse
        // unseparated J/K/SR/LR component queries.
        constexpr size_t exchange_zero_slot = native_short_exchange_slot >= 0
                                                  ? size_t(native_short_exchange_slot)
                                                  : native_exchange_storage_slot;
        constexpr uint64_t exchange_bit =
            native_short_exchange_slot >= 0
                ? (uint64_t{1} << static_cast<unsigned>(native_short_exchange_slot))
                : native_exchange_mask;
        constexpr uint64_t long_bit =
            native_long_exchange_slot >= 0
                ? (uint64_t{1} << static_cast<unsigned>(native_long_exchange_slot))
                : uint64_t{0};
        const auto joint_mask = (uint64_t{1} << native_coulomb_slot) | exchange_bit;
        if (view->channels != 1 ||
            (view->convention != CudaDerivativeConvention::EnergyGradient &&
             view->convention != CudaDerivativeConvention::Force) ||
            (owner->integral_mask & joint_mask))
          throw std::invalid_argument("invalid or duplicate combined native J/K source");
        owner->integral_stream = stream;
        owner->integral_pending = true;
        cuda_check(generativeqc::dft::launch_native_stationary_source_transport(
            view->values, view->coordinates, 1,
            view->convention == CudaDerivativeConvention::Force ? -1.0 : 1.0,
            scientific.sources + native_coulomb_slot * view->coordinates, nullptr,
            scientific.context.error, stream));
        cuda_check(cudaMemsetAsync(scientific.sources + exchange_zero_slot * view->coordinates, 0,
                                   view->coordinates * sizeof(double), stream));
        ++scientific.launches;
        owner->integral_mask |= joint_mask;
        owner->combined_integral_mask |= joint_mask | long_bit;
        return;
      } else {
        throw std::invalid_argument("profile requires independent J/K source channels");
      }
    } else if (view->kind == CudaDerivativeSourceKind::FullRangeJk) {
      slot = native_coulomb_slot;
      if (view->channels != 2 || view->convention != CudaDerivativeConvention::Force)
        throw std::invalid_argument("native stationary J/K source convention mismatch");
      if constexpr (native_exchange_slot >= 0) {
        mask |= native_exchange_mask;
        second = scientific.sources + native_exchange_storage_slot * view->coordinates;
      } else if constexpr (native_short_exchange_slot >= 0) {
        // Direct RSH can retain the specialized full-range J/K source just as
        // the fitted owner does. The following RangeCorrection replaces this
        // provisional full K with the method's separate SR/LR contributions.
        constexpr unsigned short_shift = native_short_exchange_slot >= 0
                                             ? static_cast<unsigned>(native_short_exchange_slot)
                                             : 0U;
        mask |= uint64_t{1} << short_shift;
        second = scientific.sources + size_t(short_shift) * view->coordinates;
      }
    } else if (view->kind == CudaDerivativeSourceKind::RangeSeparatedJk) {
      if constexpr (native_long_exchange_slot >= 0) {
        if (view->channels != 3 || (view->convention != CudaDerivativeConvention::Force &&
                                    view->convention != CudaDerivativeConvention::EnergyGradient))
          throw std::invalid_argument("native stationary RSH source convention mismatch");
        // The Direct producer has a fixed J/SR/LR ABI. For pure LR the
        // authenticated SR coefficient is zero and there is no semantic slot.
        const int slots[]{int(native_coulomb_slot), native_short_exchange_slot,
                          native_long_exchange_slot};
        for (auto source : slots)
          if (source >= 0) mask |= uint64_t{1} << source;
        if (owner->integral_mask & mask)
          throw std::invalid_argument("duplicate native stationary RSH source");
        owner->integral_stream = stream;
        owner->integral_pending = true;
        const auto sign = view->convention == CudaDerivativeConvention::Force ? -1.0 : 1.0;
        for (size_t channel = 0; channel < 3; ++channel) {
          if (slots[channel] < 0) continue;
          cuda_check(generativeqc::dft::launch_native_stationary_source_transport(
              view->values + channel * view->coordinates, view->coordinates, 1, sign,
              scientific.sources + slots[channel] * view->coordinates, nullptr,
              scientific.context.error, stream));
          ++scientific.launches;
        }
        owner->integral_mask |= mask;
        return;
      } else
        throw std::invalid_argument("profile has no range exchange sources");
    } else {
      throw std::invalid_argument("unknown native stationary source kind");
    }
    if (view->kind != CudaDerivativeSourceKind::FullRangeJk &&
        (view->channels != 1 || view->convention != CudaDerivativeConvention::EnergyGradient))
      throw std::invalid_argument("native stationary one-electron source convention mismatch");
    mask |= uint64_t{1} << slot;
    if (owner->integral_mask & mask)
      throw std::invalid_argument("duplicate native stationary source");
    owner->integral_stream = stream;
    owner->integral_pending = true;
    const auto sign = view->convention == CudaDerivativeConvention::Force ? -1.0 : 1.0;
    cuda_check(generativeqc::dft::launch_native_stationary_source_transport(
        view->values, view->coordinates, view->channels, sign,
        scientific.sources + slot * view->coordinates, second, scientific.context.error, stream));
    ++scientific.launches;
    owner->integral_mask |= mask;
  });
}

int native_nuclear(void* pointer, const double* charges, size_t count, char* error,
                   size_t error_size) {
  auto* owner = static_cast<NativeOwner*>(pointer);
  return guarded(owner ? owner->scientific : nullptr, error, error_size, [&] {
    if (!owner || owner->nuclear_ready)
      throw std::invalid_argument("null owner or duplicate native nuclear source");
    owner->scientific->context.check_device();
    native_drain_integrals(*owner);
    native_require_status(stationary_nuclear_all(owner->scientific, native_nuclear_kind, charges,
                                                 count, error, error_size),
                          error, error_size, "stationary nuclear source failed");
    owner->nuclear_ready = true;
  });
}

template <bool Fp32Geometry = false>
int native_geometry(void* pointer, const generativeqc::dft::GridTaskView* view, const double* work,
                    size_t owner_offset, size_t points_per_atom, const double* weights,
                    const double* raw, uint64_t generation, uint64_t binding_flags, char* error,
                    size_t error_size) {
  auto* owner = static_cast<NativeOwner*>(pointer);
  return guarded(owner ? owner->scientific : nullptr, error, error_size, [&] {
    if (!owner || !view || owner_offset != owner->grid_points || !view->npoint ||
        view->npoint > std::numeric_limits<uint64_t>::max() - owner->grid_points)
      throw std::invalid_argument("native stationary grid tiles are not an ordered complete span");
    native_require_status(
        stationary_geometry_molecular_resident_weights_enqueue_impl(
            owner->scientific, view, work, owner_offset, points_per_atom, weights, raw, true,
            generation, binding_flags, error, error_size, Fp32Geometry),
        error, error_size, "stationary geometry source failed");
    owner->grid_points += view->npoint;
  });
}

/** Keep nonlocal geometry in the compiler's separate three source slots. */
int native_nonlocal_geometry(void* pointer, const generativeqc::dft::GridTaskView* view,
                             const double* work, size_t offset, size_t points_per_atom,
                             const double* weights, const double* raw, const double* seeds,
                             size_t total, size_t seed_offset, char* error, size_t error_size) {
  auto* owner = static_cast<NativeOwner*>(pointer);
  return guarded(owner ? owner->scientific : nullptr, error, error_size, [&] {
    if (!owner || !view || native_nonlocal_slot < 0 || offset != owner->nonlocal_points ||
        seed_offset != offset || offset > total || view->npoint > total - offset)
      throw std::invalid_argument("incomplete native nonlocal grid span");
    native_require_status(
        stationary_geometry_external_device_molecular_resident_weights_to_source(
            owner->scientific, view, work, offset, points_per_atom, weights, raw, seeds, total,
            seed_offset, size_t(native_nonlocal_slot), error, error_size),
        error, error_size, "native nonlocal geometry failed");
    owner->nonlocal_points += view->npoint;
    if (owner->nonlocal_points == total) owner->nonlocal_points = SIZE_MAX;
  });
}

int native_finish_gradient(void* pointer, size_t expected_points, double* output, size_t count,
                           char* error, size_t error_size) {
  auto* owner = static_cast<NativeOwner*>(pointer);
  return guarded(owner ? owner->scientific : nullptr, error, error_size, [&] {
    if (!owner || !expected_points || owner->grid_points != expected_points ||
        owner->integral_mask != native_required_integral_mask || !owner->nuclear_ready ||
        (native_nonlocal_slot >= 0 && owner->nonlocal_points != SIZE_MAX))
      throw std::invalid_argument("native stationary force source inventory is incomplete");
    owner->scientific->context.check_device();
    native_drain_integrals(*owner);
    native_require_status(
        stationary_finish_reduced(owner->scientific, output, count, error, error_size), error,
        error_size, "stationary reduction failed");
  });
}

/** Diagnostic spans do not authorize complete-force publication. */
int native_source_span(void* pointer, size_t begin, size_t sources, double* output, size_t count,
                       char* error, size_t error_size) {
  auto* owner = static_cast<NativeOwner*>(pointer);
  return guarded(owner ? owner->scientific : nullptr, error, error_size, [&] {
    if (!owner) throw std::invalid_argument("null native stationary owner");
    for (size_t source = 0; source < 64; ++source)
      if ((owner->combined_integral_mask & (uint64_t{1} << source)) && source >= begin &&
          source - begin < sources)
        throw std::invalid_argument("combined J/K derivative has no independent source span");
    owner->scientific->context.check_device();
    native_drain_integrals(*owner);
    native_require_status(
        stationary_finish_span(owner->scientific, begin, sources, output, count, error, error_size),
        error, error_size, "stationary source span failed");
  });
}

int native_metrics(void* pointer, uint64_t* output, size_t count) {
  auto* owner = static_cast<NativeOwner*>(pointer);
  return owner ? stationary_metrics(owner->scientific, output, count) : 1;
}

const generativeqc_grid_pair_geometry::CenterPair* native_center_pairs(const void* pointer) {
  const auto* owner = static_cast<const NativeOwner*>(pointer);
  return owner ? owner->scientific->center_pairs : nullptr;
}

void native_destroy(void* pointer) {
  auto* owner = static_cast<NativeOwner*>(pointer);
  if (!owner) return;
  int previous = 0;
  const auto have_device = cudaGetDevice(&previous) == cudaSuccess;
  if (cudaSetDevice(owner->scientific->context.device) == cudaSuccess && owner->integral_pending)
    (void)cudaStreamSynchronize(owner->integral_stream);
  stationary_destroy(owner->scientific);
  if (have_device) (void)cudaSetDevice(previous);
  delete owner;
}
}  // namespace generativeqc_stationary_cuda
