#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "runtime/cuda_resources.cuh"
#include "scf/cuda/resident_final_validation.hpp"

namespace {
using namespace generativeqc;
using namespace scf::cuda_execution;

void require(bool result, const char* message) {
  if (!result) throw std::runtime_error(message);
}

template <class Operation>
void rejects(Operation operation) {
  bool rejected = false;
  try {
    operation();
  } catch (const std::exception&) {
    rejected = true;
  }
  require(rejected, "invalid resident validation request was not rejected");
}

void analytic_frames(cudaStream_t stream, MatrixLibraryResources library, std::size_t dimension,
                     unsigned spin_count) {
  const auto check = runtime::cuda_resource_check;
  const auto matrix = dimension * dimension;
  const auto partial_count = resident_final_validation_partial_count(dimension);
  runtime::OwnedCudaBuffer<double> input(0, 7 * matrix, stream), values(0, dimension, stream),
      scratch(0, 5 * (matrix + 2), stream);
  runtime::OwnedCudaBuffer<int> info(0, 2, stream);
  runtime::OwnedCudaBuffer<std::uint64_t> generation(0, 1, stream);
  runtime::OwnedCudaBuffer<scf::cuda_df::ValidationPartial> partial(0, partial_count + 2, stream);
  std::vector<double> host(7 * matrix), energies(dimension);
  auto* metric = host.data();
  auto* core = metric + matrix;
  auto* fock = core + matrix;
  auto* coefficients = host.data() + 5 * matrix;
  auto* orthogonalizer = coefficients + matrix;
  for (std::size_t orbital = 0; orbital < dimension; ++orbital) {
    const double overlap = orbital == 1 ? 4 : 2;
    energies[orbital] = orbital == 0 ? -1.0 : static_cast<double>(orbital) + 2;
    metric[orbital * (dimension + 1)] = overlap;
    core[orbital * (dimension + 1)] = 1;
    fock[orbital * (dimension + 1)] = overlap * energies[orbital];
    coefficients[orbital * (dimension + 1)] =
        orthogonalizer[orbital * (dimension + 1)] = 1 / std::sqrt(overlap);
  }
  // Closed-form rotation in a nonidentity metric catches transposed C and
  // column/row-major confusion without either production or oracle eigensolves.
  coefficients[0] = .6 / std::sqrt(2.0);
  coefficients[1] = .4;
  coefficients[dimension] = -.8 / std::sqrt(2.0);
  coefficients[dimension + 1] = .3;
  fock[0] = 2 * (-.36 + 3 * .64);
  fock[1] = fock[dimension] = -1.92 * std::sqrt(8.0);
  fock[dimension + 1] = 4 * (-.64 + 3 * .36);
  double expected_energy = .3;
  for (unsigned spin = 0; spin < spin_count; ++spin) {
    auto* density = host.data() + (3 + spin) * matrix;
    const double weight = spin_count == 1 ? 2 : 1;
    if (spin == 0)
      for (std::size_t column = 0; column < 2; ++column)
        for (std::size_t row = 0; row < 2; ++row)
          density[column * dimension + row] = weight * coefficients[row] * coefficients[column];
    for (std::size_t element = 0; element < matrix; ++element)
      expected_energy += .5 * density[element] * (core[element] + fock[element]);
  }
  check(cudaMemcpy(input.get(), host.data(), host.size() * sizeof(double), cudaMemcpyHostToDevice));
  check(cudaMemcpy(values.get(), energies.data(), energies.size() * sizeof(double),
                   cudaMemcpyHostToDevice));
  check(cudaMemset(info.get(), 0, sizeof(int)));
  const std::uint64_t current_generation = 17;
  check(cudaMemcpy(generation.get(), &current_generation, sizeof(current_generation),
                   cudaMemcpyHostToDevice));
  constexpr double canary = 43.25;
  std::vector<double> scratch_host(5 * (matrix + 2), canary);
  check(cudaMemcpy(scratch.get(), scratch_host.data(), scratch_host.size() * sizeof(double),
                   cudaMemcpyHostToDevice));
  std::vector<scf::cuda_df::ValidationPartial> packet_host(partial_count + 2);
  packet_host.front().invalid = packet_host.back().invalid = 12345;
  check(cudaMemcpy(partial.get(), packet_host.data(), packet_host.size() * sizeof(packet_host[0]),
                   cudaMemcpyHostToDevice));
  ResidentFinalValidationWorkspace workspace;
  for (std::size_t index = 0; index < workspace.matrices.size(); ++index)
    workspace.matrices[index] = scratch.get() + index * (matrix + 2) + 1;
  workspace.partial = partial.get() + 1;
  workspace.partial_count = partial_count;
  std::array<scf::cuda_df::ValidationInputs, 2> channels{};
  for (unsigned spin = 0; spin < spin_count; ++spin) {
    auto& channel = channels[spin];
    channel.n = dimension;
    channel.occupied = spin == 0 ? 1 : 0;
    channel.weight = spin_count == 1 ? 2 : 1;
    channel.s = input.get();
    channel.h = input.get() + matrix;
    channel.f = input.get() + 2 * matrix;
    channel.d = input.get() + (3 + spin) * matrix;
    channel.c = input.get() + 5 * matrix;
    channel.values = values.get();
    channel.info = info.get();
    channel.generation = generation.get();
    channel.expected_generation = current_generation;
    channel.physical_fock = true;
  }
  scf::solver::FinalStateDiagnostic diagnostic;
  ResidentFinalValidationTransfers transfers;
  std::string detail;
  const auto evaluate = [&] {
    return resident_final_state_products(library, std::span(channels.data(), spin_count), workspace,
                                         input.get() + 6 * matrix, true, .3, diagnostic, detail,
                                         &transfers);
  };
  if (!evaluate()) throw std::runtime_error("analytic resident products failed: " + detail);
  require(transfers.device_to_host_bytes == spin_count * sizeof(scf::cuda_df::ValidationPartial) &&
              transfers.synchronizations == 1,
          "resident proof omitted observed transport");
  require(std::abs(diagnostic.energy - expected_energy) < 1e-12,
          "resident energy differs from independent analytic trace");
  for (double error : {diagnostic.maximum_density_error, diagnostic.maximum_canonical_error,
                       diagnostic.maximum_idempotency_error, diagnostic.maximum_commutator,
                       diagnostic.density_rms, diagnostic.maximum_trace_error})
    require(std::isfinite(error) && error < 1e-12, "analytic resident product error");
  require(diagnostic.eigenframes.size() == spin_count, "resident products lost a spin");
  for (const auto& frame : diagnostic.eigenframes)
    require(scf::solver::accept_eigen_frame(frame, detail), "analytic resident eigen gate failed");

  for (const auto offset : {std::size_t{0}, matrix, 3 * matrix}) {
    const double asymmetric = host[offset + 1] + 1e-4;
    check(
        cudaMemcpy(input.get() + offset + 1, &asymmetric, sizeof(double), cudaMemcpyHostToDevice));
    rejects(evaluate);
    check(cudaMemcpy(input.get() + offset + 1, host.data() + offset + 1, sizeof(double),
                     cudaMemcpyHostToDevice));
    require(evaluate(), "restored resident operator failed");
  }

  diagnostic.maximum_commutator = 99;
  require(evaluate() && diagnostic.maximum_commutator < 1e-12,
          "resident evidence retained stale diagnostics");
  // A deliberately nonsymmetric F must still produce faithful evidence; the
  // shared physical gate, not this algebra adapter, rejects that candidate.
  // Its two orientations have independent closed-form FC residual maxima.
  const double perturbed_fock = fock[1] + 1e-4;
  check(cudaMemcpy(input.get() + 2 * matrix + 1, &perturbed_fock, sizeof(double),
                   cudaMemcpyHostToDevice));
  for (unsigned spin = 0; spin < spin_count; ++spin) channels[spin].physical_fock = false;
  require(evaluate() && std::abs(diagnostic.eigenframes[0].maximum_eigen_residual -
                                 1e-4 * .8 / std::sqrt(2.0)) < 1e-12,
          "column-major operator residual lost its asymmetric orientation");
  for (unsigned spin = 0; spin < spin_count; ++spin) channels[spin].transposed_operators = true;
  require(
      evaluate() && std::abs(diagnostic.eigenframes[0].maximum_eigen_residual - 1e-4 * .4) < 1e-12,
      "row-major operator residual lost its asymmetric orientation");
  for (unsigned spin = 0; spin < spin_count; ++spin) {
    channels[spin].transposed_operators = false;
    channels[spin].physical_fock = true;
  }
  check(cudaMemcpy(input.get() + 2 * matrix + 1, fock + 1, sizeof(double), cudaMemcpyHostToDevice));
  const auto saved_workspace = workspace;
  workspace.matrices[1] = workspace.matrices[0] + 1;
  rejects(evaluate);
  workspace = saved_workspace;
  workspace.matrices[0] = const_cast<double*>(channels[0].s);
  rejects(evaluate);
  workspace = saved_workspace;
  workspace.matrices.back() = input.get() + 6 * matrix;
  rejects(evaluate);
  workspace = saved_workspace;
  --workspace.partial_count;
  rejects(evaluate);
  require(transfers.device_to_host_bytes == 0 && transfers.synchronizations == 0,
          "rejected resident resources submitted work");
  workspace = saved_workspace;
  ++channels[0].expected_generation;
  rejects(evaluate);
  --channels[0].expected_generation;
  const int failed_solver = 1;
  check(cudaMemcpy(info.get(), &failed_solver, sizeof(int), cudaMemcpyHostToDevice));
  rejects(evaluate);
  require(transfers.device_to_host_bytes == spin_count * sizeof(scf::cuda_df::ValidationPartial) &&
              transfers.synchronizations == 1,
          "rejected resident solver evidence hid completed transport");
  check(cudaMemset(info.get(), 0, sizeof(int)));
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  rejects(evaluate);
  cudaGraph_t graph{};
  check(cudaStreamEndCapture(stream, &graph));
  check(cudaGraphDestroy(graph));
  std::swap(energies[0], energies[1]);
  check(cudaMemcpy(values.get(), energies.data(), energies.size() * sizeof(double),
                   cudaMemcpyHostToDevice));
  require(!evaluate(), "unsorted resident orbital energies passed");
  std::swap(energies[0], energies[1]);
  check(cudaMemcpy(values.get(), energies.data(), energies.size() * sizeof(double),
                   cudaMemcpyHostToDevice));
  const double overflow = std::numeric_limits<double>::max();
  check(cudaMemcpy(input.get() + 5 * matrix, &overflow, sizeof(double), cudaMemcpyHostToDevice));
  require(!evaluate(), "nonfinite resident products passed");
  check(cudaMemcpy(scratch_host.data(), scratch.get(), scratch_host.size() * sizeof(double),
                   cudaMemcpyDeviceToHost));
  for (std::size_t index = 0; index < workspace.matrices.size(); ++index)
    require(scratch_host[index * (matrix + 2)] == canary &&
                scratch_host[index * (matrix + 2) + matrix + 1] == canary,
            "resident matrix scratch canary changed");
  std::vector<scf::cuda_df::ValidationPartial> observed_packets(partial_count + 2);
  check(cudaMemcpy(observed_packets.data(), partial.get(),
                   observed_packets.size() * sizeof(observed_packets[0]), cudaMemcpyDeviceToHost));
  require(
      std::memcmp(&observed_packets.front(), &packet_host.front(), sizeof(packet_host[0])) == 0 &&
          std::memcmp(&observed_packets.back(), &packet_host.back(), sizeof(packet_host[0])) == 0,
      "resident reduction scratch canary changed");
  auto* weights_status = info.get() + 1;
  check(cudaMemsetAsync(weights_status, 0, sizeof(int), stream));
  scf::cuda_df::launch_validation_weights_status(stream, matrix, input.get() + 3 * matrix,
                                                 input.get() + matrix, weights_status);
  int observed_status = -1;
  check(cudaMemcpyAsync(&observed_status, weights_status, sizeof(int), cudaMemcpyDeviceToHost,
                        stream));
  check(cudaStreamSynchronize(stream));
  require(observed_status == 0, "finite stationary weights failed");
  const double nan = std::numeric_limits<double>::quiet_NaN();
  check(
      cudaMemcpyAsync(input.get() + matrix, &nan, sizeof(double), cudaMemcpyHostToDevice, stream));
  scf::cuda_df::launch_validation_weights_status(stream, matrix, input.get() + 3 * matrix,
                                                 input.get() + matrix, weights_status);
  check(cudaMemcpyAsync(&observed_status, weights_status, sizeof(int), cudaMemcpyDeviceToHost,
                        stream));
  check(cudaStreamSynchronize(stream));
  require(observed_status != 0, "nonfinite stationary weights passed");
}

void canonical_density_lowdin_metric(MatrixLibraryResources library) {
  using namespace scf;
  const auto check = runtime::cuda_resource_check;
  const auto stream = library.stream_;
  using Matrix = std::array<double, 4>;
  runtime::OwnedCudaBuffer<double> input(0, 4 * 4, stream), scratch(0, 5 * 4, stream);
  runtime::OwnedCudaBuffer<double> values(0, 2, stream);
  runtime::OwnedCudaBuffer<int> info(0, 1, stream);
  const auto partial_count = resident_final_validation_partial_count(2);
  runtime::OwnedCudaBuffer<cuda_df::ValidationPartial> partial(0, partial_count, stream);
  const solver::FinalStateIdentity identity{
      {1, 1, 1, 1}, 1,
      resolve_fock_build(make_hf_fock_spec(FockSpin::Restricted), FockBackend::Cpu), {1}};
  solver::FinalStateLimits limits;
  limits.require_canonicality = true;
  solver::FinalStateDiagnostic diagnostic;
  std::string detail;
  const std::array<double, 2> energies{-1, -.99};
  check(cudaMemcpy(values.get(), energies.data(), sizeof(energies), cudaMemcpyHostToDevice));
  check(cudaMemset(info.get(), 0, sizeof(int)));
  ResidentFinalValidationWorkspace workspace;
  for (std::size_t i = 0; i < workspace.matrices.size(); ++i)
    workspace.matrices[i] = scratch.get() + i * 4;
  workspace.partial = partial.get();
  workspace.partial_count = partial_count;
  cuda_df::ValidationInputs channel;
  channel.n = 2;
  channel.occupied = 1;
  channel.weight = 2;
  channel.s = input.get();
  channel.h = channel.f = input.get() + 4;
  channel.d = input.get() + 8;
  channel.c = input.get() + 12;
  channel.values = values.get();
  channel.info = info.get();
  channel.physical_fock = true;
  for (const auto [overlap, ao_error, expected] :
       {std::tuple{1e-8, 1.2e-8, true}, std::tuple{4., .75e-8, false},
        std::tuple{1., .75e-8, true}, std::tuple{1., 1.2e-8, false}}) {
    const double root = std::sqrt(overlap);
    const double sine = ao_error * root / 2;
    const double cosine = std::sqrt(1 - sine * sine);
    const std::array<Matrix, 4> host{{{1, 0, 0, overlap},
                                      {-1, 0, 0, energies[1] * overlap},
                                      {2 * cosine * cosine, ao_error * cosine, ao_error * cosine,
                                       2 * (sine / root) * (sine / root)},
                                      {1, 0, 0, 1 / root}}};
    check(cudaMemcpy(input.get(), host.data(), sizeof(host), cudaMemcpyHostToDevice));
    require(resident_final_state_products(library, {&channel, 1}, workspace, channel.c, true, 0,
                                           diagnostic, detail),
            "resident Löwdin products failed");
    require(std::abs(diagnostic.maximum_density_error - root * host[2][1]) < 1e-15,
            "resident Löwdin maximum differs from the analytic result");
    require(solver::accept_final_state_products(identity, 2, limits, diagnostic, detail) ==
                expected,
            "resident Löwdin gate returned the wrong verdict");
  }
}
}  // namespace

int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
  try {
    runtime::OwnedCudaStream stream(0);
    MatrixLibraryOwner library;
    require(library.prepare(stream.get(), 37) == GENERATIVEQC_STATUS_SUCCESS &&
                library.library_enabled(),
            "resident validation requires the matrix library");
    for (const auto dimension : {2U, 37U})
      for (const auto spins : {1U, 2U})
        analytic_frames(stream.get(), library.view(), dimension, spins);
    for (const auto dimension : {2U, 37U})
      for (const auto spins : {1U, 2U})
        analytic_frames(stream.get(), {stream.get()}, dimension, spins);
    canonical_density_lowdin_metric(library.view());
    canonical_density_lowdin_metric({stream.get()});
    std::cout << "resident final-state validation tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
