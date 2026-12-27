#include "scf/cuda/df_final_validation.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>

#include "generativeqc/generativeqc.hpp"
#include "runtime/cuda_component_trace.hpp"
#include "runtime/cuda_device_scope.hpp"
#include "runtime/host_component_trace.hpp"
#include "runtime/resource_cuda.cuh"
#include "scf/cuda/df_plan_internal.hpp"
#include "scf/cuda/df_runtime.hpp"
#include "scf/cuda/df_scf_state.hpp"
#include "scf/cuda/final_validation_kernels.hpp"
#include "scf/cuda_density_fitting_eigen.hpp"
#include "tensor/cuda_square_linalg.hpp"

namespace generativeqc::scf::cuda_df {
namespace {
using reference::Matrix;
namespace trace = runtime::cuda_trace;
struct Workspace {
  int device{-1};
  double* storage{};
  ValidationPartial* partial{};
  std::size_t bytes{};
  unsigned blocks{};
  // Borrowed J/K are consumed synchronously by one tagged selection request.
  std::optional<solver::FinalStateIdentity> physical_identity;
  const Matrix* physical_hcore{};
  bool physical_occupied{};
  // products() leaves S, H, F and the returned D of its last checked spin in
  // storage[0..3], and the optional overlap root in storage[9]. Only the
  // immediately following fixed-point probe of that same single-spin request
  // may borrow them; every other user clears this.
  struct Resident {
    solver::FinalStateIdentity identity;
    const Matrix *overlap{}, *hcore{}, *density{};
    bool canonical{};
  };
  std::optional<Resident> resident;
  // The same F/D also remain valid for W after the fixed-point probe, which
  // writes only scratch storage[5..8] and the ordinary eigensystem.
  std::optional<Resident> weight_resident;
  ~Workspace() {
    std::optional<runtime::CudaDeviceScope> device_scope;
    if (device >= 0) device_scope.emplace(device, std::nothrow);
    (void)runtime::resource_cuda_free(storage);
    (void)runtime::resource_cuda_free(partial);
  }
};
void check(cudaError_t status, const char* operation) {
  if (status == cudaErrorMemoryAllocation) throw std::bad_alloc();
  if (status != cudaSuccess)
    throw generativeqc::Error(GENERATIVEQC_STATUS_CUDA_ERROR,
                              std::string(operation) + ": " + cudaGetErrorString(status));
}
void check(generativeqc_status status, const std::string& detail) {
  if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
  if (status != GENERATIVEQC_STATUS_SUCCESS) throw generativeqc::Error(status, detail);
}
Workspace& prepare(CudaDensityFittingJkPlan& plan) {
  cudaStreamCaptureStatus capture{};
  check(cudaStreamIsCapturing(plan.stream, &capture), "inspect final-validation stream");
  if (capture != cudaStreamCaptureStatusNone)
    throw std::runtime_error("final validation requires an ordinary noncapturing stream");
  if (!plan.final_validation) {
    auto state = std::make_unique<Workspace>();
    state->device = plan.device_id;
    const auto allowance = df_final_validation_device_reservation(plan.nbf);
    const auto storage_bytes = (10 * plan.nbf * plan.nbf + plan.nbf) * sizeof(double);
    static_assert(sizeof(ValidationPartial) <= 128);
    state->blocks = validation_block_count(plan.nbf);
    const auto partial_bytes = (3 * state->blocks + 1) * sizeof(ValidationPartial);
    state->bytes = storage_bytes + partial_bytes;
    if (state->bytes > allowance)
      throw std::runtime_error("final validation exceeds its admitted workspace");
    std::string detail;
    check(allocate_device(reinterpret_cast<void**>(&state->storage), storage_bytes,
                          "allocate final-validation matrices", detail),
          detail);
    check(allocate_device(reinterpret_cast<void**>(&state->partial), partial_bytes,
                          "allocate final-validation reductions", detail),
          detail);
    plan.final_validation = state.release();
  }
  return *static_cast<Workspace*>(plan.final_validation);
}
/** All pageable input/output buffers outlive this guard. Drain on every
 * exceptional exit too, before publishing diagnostics or freeing staging. */
struct Drain {
  cudaStream_t stream;
  bool pending{true};
  ~Drain() {
    if (pending) {
      (void)cudaStreamSynchronize(stream);
      trace::trace_counter("explicit_synchronizations", 1);
    }
  }
  void finish() {
    check(cudaStreamSynchronize(stream), "finish final validation");
    trace::trace_counter("explicit_synchronizations", 1);
    pending = false;
  }
};
void upload(CudaDensityFittingJkPlan& plan, double* out, const Matrix& host) {
  check(cudaMemcpyAsync(out, host.data(), host.size() * sizeof(double), cudaMemcpyHostToDevice,
                        plan.stream),
        "upload final-validation input");
  trace::trace_counter("host_to_device_bytes", host.size() * sizeof(double));
}
Matrix packed(const Matrix& a, std::size_t n) {
  if (a.size() != n * n) throw std::runtime_error("invalid final-validation matrix dimensions");
  Matrix out(a.size());
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) out[j * n + i] = a[i * n + j];
  return out;
}
void gemm(CudaDensityFittingJkPlan& plan, const double* a, const double* b, double* out,
          bool ta = false, bool tb = false, int rank = -1, double scale = 1) {
  const int n = static_cast<int>(plan.nbf);
  if (rank == 0) {
    check(cudaMemsetAsync(out, 0, plan.nbf * plan.nbf * sizeof(double), plan.stream),
          "zero empty occupied product");
    return;
  }
  const auto status = tensor::cuda::square_panel_product(plan.blas, n, rank < 0 ? n : rank, a, ta,
                                                         b, tb, out, scale);
  if (status == CUBLAS_STATUS_ALLOC_FAILED) throw std::bad_alloc();
  if (status != CUBLAS_STATUS_SUCCESS)
    throw generativeqc::Error(GENERATIVEQC_STATUS_CUDA_ERROR,
                              "cuBLAS final-validation product failed: " + std::to_string(status));
}
ValidationInputs inputs(CudaDensityFittingJkPlan& plan, Workspace& w,
                        const solver::FinalFrameCandidate* frame, std::size_t spin, double weight) {
  const auto n = plan.nbf, count = n * n;
  ValidationInputs in;
  in.n = n;
  in.weight = weight;
  in.s = w.storage;
  in.h = w.storage + count;
  in.f = w.storage + 2 * count;
  in.d = w.storage + 3 * count;
  in.c = w.storage + 4 * count;
  in.values = w.storage + 10 * count;
  if (!frame) return in;
  in.occupied = frame->identity.occupied.at(spin);
  const auto& c = frame->spins.at(spin);
  if (!c.vectors.empty() || !c.values.empty()) return in;
  // Empty matrices are an explicit retained-frame request, never evidence
  // based on dimensions. Recheck every token field against the owner.
  CudaDfFinalStateToken current;
  std::string detail;
  const auto item = frame->identity.factor.reference - 1;
  check(cuda_density_fitting_final_state_token(&plan, item, current, detail), detail);
  if (current.identity != frame->identity || !frame->physical_origin ||
      frame->fock_density_generation != current.identity.factor.density_generation - 1)
    throw std::runtime_error("stale retained final-validation frame");
  const auto& state = *static_cast<const PersistentScfState*>(plan.persistent_scf_state);
  in.c = (spin ? state.d_final_beta_coefficients : state.d_final_alpha_coefficients) + item * count;
  in.values = (spin ? state.d_final_beta_values : state.d_final_alpha_values) + item * n;
  in.expected_density = in.d;
  in.d = (spin                 ? state.d_beta_density
          : state.unrestricted ? state.d_alpha_density
                               : state.d_density) +
         item * count;
  in.generation = (spin ? state.d_final_beta_generation : state.d_final_alpha_generation) + item;
  in.info = (spin ? state.d_final_beta_info : state.d_final_alpha_info) + item;
  in.expected_generation = current.identity.factor.density_generation;
  return in;
}
void physical_fock(CudaDensityFittingJkPlan& plan, Workspace& w,
                   const solver::FinalStateIdentity& id, std::size_t spin) {
  if (!w.physical_identity || *w.physical_identity != id ||
      id.factor.basis != plan.factor_basis_identity ||
      id.solve_epoch != plan.final_state_solve_epoch || !id.factor.reference ||
      id.factor.reference > plan.batch_size)
    throw std::runtime_error("physical Fock belongs to another validation request");
  const auto count = plan.matrix_elements;
  // The checked reference fits size_t; plan admission bounds the full batch
  // allocation, so this item's matrix offset fits too.
  const auto item = static_cast<std::size_t>(id.factor.reference - 1);
  const auto offset = item * count;
  launch_validation_fock(plan.stream, plan.nbf, w.storage + count, plan.coulomb + offset,
                         (spin ? plan.beta_exchange : plan.alpha_exchange) + offset,
                         id.model.spec.spin == FockSpin::Restricted ? .5 : 1,
                         w.storage + 2 * count);
}
std::vector<Matrix> materialize(CudaDensityFittingJkPlan& plan,
                                const solver::PhysicalFockFrame& fock) {
  runtime::CudaDeviceScope device_scope(plan.device_id, std::nothrow);
  check(device_scope.status(), "select final-validation device");
  auto& w = prepare(plan);
  w.resident.reset();
  w.weight_resident.reset();
  if (!w.physical_hcore) throw std::runtime_error("missing physical Fock input");
  const auto n = plan.nbf, count = n * n;
  const auto h = packed(*w.physical_hcore, n);
  std::vector<Matrix> result(fock.spins.size(), Matrix(count));
  Drain drain{plan.stream};
  upload(plan, w.storage + count, h);
  for (std::size_t spin = 0; spin < result.size(); ++spin) {
    physical_fock(plan, w, fock.identity, spin);
    check(cudaMemcpyAsync(result[spin].data(), w.storage + 2 * count, count * sizeof(double),
                          cudaMemcpyDeviceToHost, plan.stream),
          "materialize physical Fock");
    trace::trace_counter("device_to_host_bytes", count * sizeof(double));
  }
  drain.finish();
  for (auto& f : result) f = packed(f, n);
  return result;
}
void eigen_products(CudaDensityFittingJkPlan& plan, Workspace& w, ValidationInputs in,
                    bool canonical) {
  const auto count = plan.nbf * plan.nbf;
  auto* a = w.storage + 5 * count;
  auto* b = a + count;
  auto* t = b + count;
  auto* u = t + count;
  gemm(plan, in.f, in.c, a);
  gemm(plan, in.s, in.c, b);
  gemm(plan, in.c, b, t, true);
  if (canonical) gemm(plan, in.c, a, u, true);
  launch_validation_eigen(plan.stream, in, a, b, t, canonical ? u : nullptr, w.partial);
}
bool eigen_diagnostic(const ValidationPartial& raw, solver::EigenFrameDiagnostic& out,
                      std::string& detail) {
  // Retained-owner corruption is a provider failure, as in detached snapshot
  // reads. It must not masquerade as a numerical candidate needing correction.
  if (raw.invalid & validation_input_failure)
    throw std::runtime_error(
        "CUDA final-state provider returned nonphysical, stale or mismatched data");
  const double scale = raw.norm_f * raw.norm_c + raw.norm_rhs;
  out.maximum_eigen_residual = raw.eigen;
  out.maximum_metric_error = raw.metric;
  out.scaled_eigen_residual = scale == 0 ? raw.norm_residual : raw.norm_residual / scale;
  if (raw.invalid || !std::isfinite(scale) || !std::isfinite(raw.norm_residual)) {
    detail = "nonfinite validation products, invalid eigen order or stale device frame";
    return false;
  }
  return true;
}
ValidationPartial download(CudaDensityFittingJkPlan& plan, Workspace& w, unsigned stages) {
  auto* device = w.partial + 3 * w.blocks;
  launch_validation_finish(plan.stream, w.partial, device, stages, w.blocks);
  check(cudaPeekAtLastError(), "launch final-validation reductions");
  ValidationPartial result{};
  Drain drain{plan.stream};
  check(cudaMemcpyAsync(&result, device, sizeof(result), cudaMemcpyDeviceToHost, plan.stream),
        "read compact final-validation diagnostics");
  trace::trace_counter("device_to_host_bytes", sizeof(result));
  drain.finish();
  return result;
}
bool products(CudaDensityFittingJkPlan& plan, const solver::FinalStateIdentity& current,
              const Matrix& overlap, const Matrix* orthogonalizer, const Matrix& hcore,
              double nuclear, const std::vector<Matrix>& density,
              const solver::PhysicalFockFrame& fock, const solver::FinalFrameCandidate& frame,
              const solver::FinalStateLimits& limits, solver::FinalStateDiagnostic& diagnostic,
              std::string& detail) {
  // Detached candidates are untrusted inputs: bad dimensions reject reuse and
  // permit the shared CPU/CUDA correction policy. Broken retained owners throw
  // from inputs(); malformed frames returned by a new solve fail its provider
  // check before projection in select_final_state().
  for (const auto& c : frame.spins) {
    if ((!c.vectors.empty() || !c.values.empty()) &&
        (c.vectors.size() != plan.nbf * plan.nbf || c.values.size() != plan.nbf)) {
      detail = "invalid final-validation orbital dimensions";
      return false;
    }
  }
  trace::TraceOperation trace(
      "final_state_validation", plan.stream,
      {1, plan.nbf, plan.naux, plan.integral_source != nullptr, plan.streamed});
  runtime::CudaDeviceScope device_scope(plan.device_id, std::nothrow);
  check(device_scope.status(), "select final-validation device");
  auto& w = prepare(plan);
  w.resident.reset();
  w.weight_resident.reset();
  trace::trace_counter("workspace_bytes", w.bytes);
  const auto n = plan.nbf, count = n * n;
  const double weight = current.model.spec.spin == FockSpin::Restricted ? 2 : 1;
  // Pack even approximately symmetric inputs faithfully; no transpose-based
  // commutator shortcut assumes stronger symmetry than the shared contract.
  const auto s = packed(overlap, n), h = packed(hcore, n);
  Matrix metric;
  if (limits.require_canonicality)
    metric = orthogonalizer ? packed(*orthogonalizer, n)
                            : packed(solver::final_density_overlap_root(overlap, n), n);
  Drain outer{plan.stream};
  upload(plan, w.storage, s);
  upload(plan, w.storage + count, h);
  auto* root = w.storage + 9 * count;
  if (limits.require_canonicality) {
    if (orthogonalizer) {
      auto* staged_x = w.storage + 5 * count;
      upload(plan, staged_x, metric);
      gemm(plan, w.storage, staged_x, root);
    } else {
      upload(plan, root, metric);
    }
  }
  diagnostic.energy = nuclear;
  diagnostic.eigenframes.resize(density.size());
  for (std::size_t spin = 0; spin < density.size(); ++spin) {
    auto in = inputs(plan, w, &frame, spin, weight);
    const bool device_fock = fock.spins[spin].empty();
    const auto f = device_fock ? Matrix{} : packed(fock.spins[spin], n);
    const auto d = packed(density[spin], n);
    const auto& orbitals = frame.spins[spin];
    const auto c = orbitals.vectors.empty() ? Matrix{} : packed(orbitals.vectors, n);
    if (!c.empty() && orbitals.values.size() != n) {
      detail = "invalid final-validation eigenvalue dimensions";
      return false;
    }
    Drain spin_drain{plan.stream};
    if (device_fock) {
      physical_fock(plan, w, current, spin);
      in.physical_fock = true;
    } else {
      upload(plan, w.storage + 2 * count, f);
    }
    upload(plan, w.storage + 3 * count, d);
    if (!c.empty()) {
      upload(plan, w.storage + 4 * count, c);
      upload(plan, w.storage + 10 * count, orbitals.values);
    }
    eigen_products(plan, w, in, limits.require_canonicality);
    auto* a = w.storage + 5 * count;
    auto* b = a + count;
    auto* t = b + count;
    auto* u = t + count;
    launch_validation_columns(plan.stream, n, in.occupied, in.c, nullptr, weight, b);
    gemm(plan, b, in.c, a, false, true, static_cast<int>(in.occupied));
    if (limits.require_canonicality) {
      launch_validation_density_difference(plan.stream, in, a, b);
      gemm(plan, root, b, t);
      gemm(plan, t, root, u, false, true);
    }
    gemm(plan, in.d, in.s, b);
    gemm(plan, b, in.d, t);
    launch_validation_density(plan.stream, in, a, b, t, limits.require_canonicality ? u : nullptr,
                              false, w.partial + w.blocks);
    gemm(plan, in.f, b, u);  // F(DS), reusing this request's checked DS.
    gemm(plan, in.s, in.d, a);
    gemm(plan, a, in.f, t);
    launch_validation_commutator(plan.stream, n, u, t, w.partial + 2 * w.blocks);
    const auto raw = download(plan, w, 3);
    spin_drain.pending = false;
    if (!eigen_diagnostic(raw, diagnostic.eigenframes[spin], detail)) return false;
    diagnostic.maximum_density_error = std::max(diagnostic.maximum_density_error, raw.density);
    diagnostic.maximum_canonical_error =
        std::max(diagnostic.maximum_canonical_error, raw.canonical);
    diagnostic.maximum_idempotency_error =
        std::max(diagnostic.maximum_idempotency_error, raw.idempotency);
    diagnostic.maximum_commutator = std::max(diagnostic.maximum_commutator, raw.commutator);
    diagnostic.density_rms = std::max(diagnostic.density_rms, raw.norm_density / n);
    diagnostic.maximum_trace_error =
        std::max(diagnostic.maximum_trace_error, std::abs(raw.electrons - weight * in.occupied));
    diagnostic.energy += raw.energy;
    if (!std::isfinite(raw.norm_density) || !std::isfinite(raw.electrons) ||
        !std::isfinite(raw.energy)) {
      detail = "nonfinite final-state reduction";
      return false;
    }
  }
  outer.pending = false;
  if (density.size() == 1) {
    w.resident =
        Workspace::Resident{current, &overlap, &hcore, &density[0], limits.require_canonicality};
    w.weight_resident = w.resident;
  }
  return true;
}
Matrix project(CudaDensityFittingJkPlan& plan, const reference::EigenResult& orbitals,
               std::size_t occupied, double weight) {
  const auto n = plan.nbf, count = n * n;
  if (occupied > n || (!orbitals.vectors.empty() && orbitals.values.size() != n))
    throw std::runtime_error("invalid final-state projection dimensions");
  runtime::CudaDeviceScope device_scope(plan.device_id, std::nothrow);
  check(device_scope.status(), "select final-validation device");
  auto& w = prepare(plan);
  w.resident.reset();
  auto in = inputs(plan, w, nullptr, 0, weight);
  const auto c = orbitals.vectors.empty() ? Matrix{} : packed(orbitals.vectors, n);
  Matrix result(count);
  Drain drain{plan.stream};
  if (!c.empty()) {
    upload(plan, w.storage + 4 * count, c);
    upload(plan, w.storage + 10 * count, orbitals.values);
  } else {
    throw std::runtime_error("missing projection coefficients");
  }
  auto* columns = w.storage + 5 * count;
  auto* output = columns + count;
  launch_validation_columns(plan.stream, n, occupied, in.c, nullptr, weight, columns);
  gemm(plan, columns, in.c, output, false, true, static_cast<int>(occupied));
  check(cudaPeekAtLastError(), "build final-state density");
  check(cudaMemcpyAsync(result.data(), output, count * sizeof(double), cudaMemcpyDeviceToHost,
                        plan.stream),
        "read final-state density for host consumer");
  trace::trace_counter("device_to_host_bytes", count * sizeof(double));
  drain.finish();
  return packed(result, n);
}

/** Form the Pulay weight from the exact accepted determinant and physical F.
 * The existing validation scratch holds D, F, DF and W; no new reservation or
 * retained-orbital lease is needed. Both host-supplied and tagged device Fock
 * providers obey the same D F[D] D / spin_weight convention. */
std::vector<Matrix> weighted_density(CudaDensityFittingJkPlan& plan,
                                     const solver::FinalStateIdentity& id,
                                     const std::vector<Matrix>& density,
                                     const solver::PhysicalFockFrame& fock) {
  const auto n = plan.nbf, count = n * n;
  if (id != fock.identity || !fock.physical || density.size() != id.occupied.size() ||
      fock.spins.size() != density.size())
    throw std::runtime_error("weighted density has a mismatched physical Fock identity");
  runtime::CudaDeviceScope device_scope(plan.device_id, std::nothrow);
  check(device_scope.status(), "select final-validation device");
  auto& w = prepare(plan);
  w.resident.reset();
  const auto staged = w.weight_resident;
  w.weight_resident.reset();
  // storage[2..3] still hold this exact validated F[D] and D: skip restaging.
  const bool reuse = staged && density.size() == 1 && staged->identity == id &&
                     staged->density == &density[0] && fock.identity == id;
  std::vector<Matrix> result(density.size(), Matrix(count));
  const double spin_weight = id.model.spec.spin == FockSpin::Restricted ? 2 : 1;
  Drain drain{plan.stream};
  for (std::size_t spin = 0; spin < density.size(); ++spin) {
    if (reuse) {
      auto* product = w.storage + 5 * count;
      auto* output = product + count;
      gemm(plan, w.storage + 3 * count, w.storage + 2 * count, product);
      gemm(plan, product, w.storage + 3 * count, output, false, false, -1, 1 / spin_weight);
      trace::trace_counter("physical_weight_gemms", 2);
      trace::trace_counter("physical_weight_flops", 4 * n * n * n);
      trace::trace_counter("physical_weight_staged_inputs", 1);
      check(cudaMemcpyAsync(result[spin].data(), output, count * sizeof(double),
                            cudaMemcpyDeviceToHost, plan.stream),
            "read consistent physical weighted density");
      trace::trace_counter("device_to_host_bytes", count * sizeof(double));
      drain.finish();
      result[spin] = packed(result[spin], n);
      return result;
    }
    const auto d = packed(density[spin], n);
    const auto f = fock.spins[spin].empty() ? Matrix{} : packed(fock.spins[spin], n);
    if (f.empty() && !w.physical_hcore)
      throw std::runtime_error("missing weighted physical Fock input");
    const auto h = f.empty() ? packed(*w.physical_hcore, n) : Matrix{};
    // Pageable staging survives each asynchronous upload through this drain.
    Drain spin_drain{plan.stream};
    upload(plan, w.storage + 3 * count, d);
    if (f.empty()) {
      upload(plan, w.storage + count, h);
      physical_fock(plan, w, id, spin);
    } else {
      upload(plan, w.storage + 2 * count, f);
    }
    auto* product = w.storage + 5 * count;
    auto* output = product + count;
    gemm(plan, w.storage + 3 * count, w.storage + 2 * count, product);
    gemm(plan, product, w.storage + 3 * count, output, false, false, -1, 1 / spin_weight);
    trace::trace_counter("physical_weight_gemms", 2);
    trace::trace_counter("physical_weight_flops", 4 * n * n * n);
    check(cudaMemcpyAsync(result[spin].data(), output, count * sizeof(double),
                          cudaMemcpyDeviceToHost, plan.stream),
          "read consistent physical weighted density");
    trace::trace_counter("device_to_host_bytes", count * sizeof(double));
    spin_drain.finish();
    result[spin] = packed(result[spin], n);
  }
  drain.pending = false;
  return result;
}

/** Resident physical fixed-point probe of the density products() just
 * validated. It solves that exact staged F with the ordinary provider, applies
 * the same eigenframe kernel and acceptance gate as the host route, forms the
 * same occupied projector and compares it with the staged D on the device.
 * Only a small diagnostic packet crosses the host boundary. */
std::optional<solver::FinalFixedPointProbe> fixed_point(
    CudaDensityFittingJkPlan& plan, const solver::FinalStateIdentity& id, const Matrix& overlap,
    const Matrix& hcore, const Matrix& orthogonalizer, const std::vector<Matrix>& density,
    const solver::PhysicalFockFrame& fock, double tolerance, bool canonical) {
  runtime::CudaDeviceScope device_scope(plan.device_id, std::nothrow);
  check(device_scope.status(), "select final-validation device");
  auto& w = prepare(plan);
  const auto resident = w.resident;
  w.resident.reset();
  if (!resident || density.size() != 1 || id.occupied.size() != 1 || fock.identity != id ||
      resident->identity != id || resident->overlap != &overlap || resident->hcore != &hcore ||
      resident->density != &density[0] || resident->canonical != canonical ||
      id.model.spec.spin != FockSpin::Restricted)
    return std::nullopt;
  trace::TraceOperation trace(
      "final_state_resident_fixed_point", plan.stream,
      {1, plan.nbf, plan.naux, plan.integral_source != nullptr, plan.streamed});
  const auto n = plan.nbf, count = n * n;
  const double weight = 2;
  solver::FinalFixedPointProbe probe;
  probe.eigen_solves = 1;
  probe.eigenframes.resize(1);
  CudaDfResidentEigenframe frame;
  std::string detail;
  check(solve_cuda_density_fitting_eigen_resident(&plan, w.storage + 2 * count, orthogonalizer,
                                                  frame, detail),
        detail);
  auto in = inputs(plan, w, nullptr, 0, weight);
  in.occupied = id.occupied[0];
  in.c = frame.vectors;
  in.values = frame.values;
  Drain drain{plan.stream};
  eigen_products(plan, w, in, false);
  auto* columns = w.storage + 5 * count;
  auto* projected = columns + count;
  auto* scratch = projected + count;
  launch_validation_columns(plan.stream, n, in.occupied, in.c, nullptr, weight, columns);
  gemm(plan, columns, in.c, projected, false, true, static_cast<int>(in.occupied));
  if (canonical) {
    const auto* root = w.storage + 9 * count;
    auto* intermediate = scratch + count;
    launch_validation_density_difference(plan.stream, in, projected, columns);
    gemm(plan, root, columns, intermediate);
    gemm(plan, intermediate, root, columns, false, true);
  }
  // Only drift/norm_density are consumed from this stage; its idempotency,
  // trace and energy fields are not part of the fixed-point gate.
  launch_validation_density(plan.stream, in, projected, scratch, scratch,
                            canonical ? columns : nullptr, !canonical, w.partial + w.blocks);
  check(cudaPeekAtLastError(), "launch resident fixed-point products");
  int info = 0;
  check(cudaMemcpyAsync(&info, frame.info, sizeof(info), cudaMemcpyDeviceToHost, plan.stream),
        "read resident fixed-point solver status");
  const auto raw = download(plan, w, 2);
  drain.pending = false;
  probe.eigenframes[0].solver_info = info;
  probe.eigen_accepted = info == 0 && !raw.invalid &&
                         eigen_diagnostic(raw, probe.eigenframes[0], detail) &&
                         solver::accept_eigen_frame(probe.eigenframes[0], detail);
  probe.maximum_projector_error = raw.density;
  probe.density_rms = raw.norm_density / static_cast<double>(n);
  const bool fixed = std::isfinite(probe.maximum_projector_error) &&
                     std::isfinite(probe.density_rms) &&
                     probe.maximum_projector_error <= tolerance && probe.density_rms <= tolerance;
  if (probe.eigen_accepted && !fixed) {
    // Rare rejection: hand the correction the same row-major frame/projector
    // the host route would have downloaded, so it promotes rather than resolves.
    Matrix vectors(count), values(n), density_columns(count);
    Drain download_drain{plan.stream};
    check(cudaMemcpyAsync(vectors.data(), frame.vectors, count * sizeof(double),
                          cudaMemcpyDeviceToHost, plan.stream),
          "read rejected fixed-point frame");
    check(cudaMemcpyAsync(values.data(), frame.values, n * sizeof(double), cudaMemcpyDeviceToHost,
                          plan.stream),
          "read rejected fixed-point eigenvalues");
    check(cudaMemcpyAsync(density_columns.data(), projected, count * sizeof(double),
                          cudaMemcpyDeviceToHost, plan.stream),
          "read rejected fixed-point projector");
    trace::trace_counter("device_to_host_bytes", (2 * count + n) * sizeof(double));
    download_drain.finish();
    probe.frames.push_back({std::move(values), packed(vectors, n)});
    probe.projected.push_back(packed(density_columns, n));
  }
  return probe;
}
}  // namespace
bool final_occupied_fock_matches(const CudaDensityFittingJkPlan& plan,
                                 const CudaDfFinalStateToken& token) noexcept {
  const auto* w = static_cast<const Workspace*>(plan.final_validation);
  return w && w->physical_occupied && w->physical_identity &&
         *w->physical_identity == token.identity &&
         token.identity.factor.basis == plan.factor_basis_identity &&
         token.identity.solve_epoch == plan.final_state_solve_epoch;
}
void destroy_final_validation(void*& opaque) noexcept {
  delete static_cast<Workspace*>(opaque);
  opaque = nullptr;
}
}  // namespace generativeqc::scf::cuda_df

namespace generativeqc::scf {
solver::PhysicalFockFrame evaluate_cuda_density_fitting_final_fock(
    CudaDensityFittingJkPlan* plan, const solver::FinalStateIdentity& current,
    const std::vector<reference::Matrix>& density, const reference::Matrix& hcore) {
  using namespace cuda_df;
  if (!plan || current.factor.basis != plan->factor_basis_identity ||
      current.solve_epoch != plan->final_state_solve_epoch || !current.factor.reference ||
      current.factor.reference > plan->batch_size || density.size() != current.occupied.size() ||
      (density.size() != 1 && density.size() != 2) || hcore.size() != plan->matrix_elements)
    throw std::runtime_error("invalid physical device Fock request identity");
  const auto expected_model = resolve_fock_build(
      make_hf_fock_spec(density.size() == 1 ? FockSpin::Restricted : FockSpin::Unrestricted,
                        FockApproximation::DensityFitted),
      FockBackend::Cuda, 1e-12, plan->metric_relative_threshold);
  if (current.model != expected_model)
    throw std::runtime_error("physical device Fock model differs from the prepared HF provider");
  runtime::CudaDeviceScope device_scope(plan->device_id, std::nothrow);
  check(device_scope.status(), "select final-validation device");
  auto& w = prepare(*plan);
  w.resident.reset();
  w.weight_resident.reset();
  w.physical_identity.reset();
  w.physical_hcore = nullptr;
  w.physical_occupied = false;
  const auto item = static_cast<std::size_t>(current.factor.reference - 1);
  const auto count = plan->matrix_elements;
  for (const auto& d : density)
    if (d.size() != count || !finite_values(d))
      throw std::runtime_error("invalid physical device Fock density");
  trace::TraceOperation trace(
      "final_state_physical_fock", plan->stream,
      {1, plan->nbf, plan->naux, plan->integral_source != nullptr, plan->streamed});
  std::string detail;
  bool retained = false;
  if (density.size() == 1) {
    Matrix j, k;
    check(try_cuda_density_fitting_final_rhf_jk(plan, {1, current}, density[0], j, k, retained,
                                                detail, false),
          detail);
  }
  if (!retained) {
    runtime::host_trace::Region dense("final_state_dense_jk", plan->nbf);
    // Reuse the existing bounded item staging and device J/K operations;
    // zero neighbors just as the host item adapter does. No output matrix
    // crosses the host boundary merely to validate it.
    Drain drain{plan->stream};
    const auto bytes = plan->batch_size * count * sizeof(double);
    check(cudaMemsetAsync(plan->primary_density, 0, bytes, plan->stream), "clear item density");
    upload(*plan, plan->primary_density + item * count, density[0]);
    if (density.size() == 1) {
      check(execute_cuda_density_fitting_rhf_jk_device(plan, plan->primary_density, plan->coulomb,
                                                       plan->alpha_exchange, detail, {},
                                                       FockMatrixLayout::RowMajor),
            detail);
    } else {
      check(cudaMemsetAsync(plan->secondary_density, 0, bytes, plan->stream),
            "clear beta item density");
      upload(*plan, plan->secondary_density + item * count, density[1]);
      check(execute_cuda_density_fitting_uhf_jk_device(
                plan, plan->primary_density, plan->secondary_density, plan->coulomb,
                plan->alpha_exchange, plan->beta_exchange, detail, {}, FockMatrixLayout::RowMajor),
            detail);
    }
    drain.finish();
  }
  w.physical_identity = current;
  w.physical_hcore = &hcore;
  w.physical_occupied = retained;
  return {current, true, std::vector<Matrix>(density.size())};
}

solver::FinalStateOperations cuda_density_fitting_final_state_operations(
    CudaDensityFittingJkPlan* plan, const reference::Matrix* orthogonalizer) {
  if (!plan) throw std::invalid_argument("missing CUDA final-state plan");
  solver::FinalStateOperations operations;
  operations.materialize_fock = [plan](const auto& fock) {
    return cuda_df::materialize(*plan, fock);
  };
  operations.products = [plan, orthogonalizer](const auto& id, const auto& s, const auto& h,
                                               double nuclear, const auto& d, const auto& f,
                                               const auto& c, const auto& limits, auto& diagnostic,
                                               auto& detail) {
    return cuda_df::products(*plan, id, s, orthogonalizer, h, nuclear, d, f, c, limits, diagnostic,
                             detail);
  };
  operations.fixed_point = [plan](const auto& id, const auto& s, const auto& h, const auto& x,
                                  const auto& d, const auto& f, double tolerance, bool canonical) {
    return cuda_df::fixed_point(*plan, id, s, h, x, d, f, tolerance, canonical);
  };
  operations.eigen = [plan](const auto& f, const auto& s, const auto& c, auto& diagnostic,
                            auto& detail) {
    return validate_cuda_density_fitting_eigen_frame(plan, f, &s, c.values, c.vectors, diagnostic,
                                                     detail);
  };
  operations.project = [plan](const auto& c, std::size_t occupied, double weight) {
    return cuda_df::project(*plan, c, occupied, weight);
  };
  operations.weighted = [plan](const auto& id, const auto& density, const auto& fock) {
    runtime::cuda_trace::TraceOperation trace(
        "final_state_weighted_density", plan->stream,
        {1, plan->nbf, plan->naux, plan->integral_source != nullptr, plan->streamed});
    return cuda_df::weighted_density(*plan, id, density, fock);
  };
  return operations;
}

bool validate_cuda_density_fitting_eigen_frame(CudaDensityFittingJkPlan* plan,
                                               const reference::Matrix& matrix,
                                               const reference::Matrix* overlap,
                                               const reference::Matrix& values,
                                               const reference::Matrix& coefficients,
                                               solver::EigenFrameDiagnostic& diagnostic,
                                               std::string& detail) {
  using namespace cuda_df;
  if (!plan || values.size() != plan->nbf || diagnostic.solver_info != 0) {
    detail = "invalid CUDA eigen validation request";
    return false;
  }
  trace::TraceOperation trace(
      "eigenframe_validation", plan->stream,
      {1, plan->nbf, plan->naux, plan->integral_source != nullptr, plan->streamed});
  runtime::CudaDeviceScope device_scope(plan->device_id, std::nothrow);
  check(device_scope.status(), "select final-validation device");
  auto& w = prepare(*plan);
  w.resident.reset();
  w.weight_resident.reset();
  const auto n = plan->nbf, count = n * n;
  Matrix identity;
  if (!overlap) {
    identity.assign(count, 0);
    for (std::size_t i = 0; i < n; ++i) identity[i * n + i] = 1;
  }
  const auto f = packed(matrix, n), s = packed(overlap ? *overlap : identity, n),
             c = packed(coefficients, n);
  Drain drain{plan->stream};
  upload(*plan, w.storage, s);
  upload(*plan, w.storage + 2 * count, f);
  upload(*plan, w.storage + 4 * count, c);
  upload(*plan, w.storage + 10 * count, values);
  eigen_products(*plan, w, inputs(*plan, w, nullptr, 0, 0), false);
  const auto raw = download(*plan, w, 1);
  drain.pending = false;
  return eigen_diagnostic(raw, diagnostic, detail) &&
         solver::accept_eigen_frame(diagnostic, detail);
}
}  // namespace generativeqc::scf
