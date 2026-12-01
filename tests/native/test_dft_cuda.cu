#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "dft/cuda_xc.hpp"
#include "dft/grid_spatial_order.hpp"
#include "dft/xc.hpp"
#include "dft/xc_point.hpp"
#include "generated_libxc_semilocal_cuda_registry.hpp"
#include "generated_split_hybrid_registry.cuh"
#include "generativeqc/generativeqc.hpp"
#include "molecule/basis.hpp"
#include "runtime/cuda_resources.cuh"
#include "runtime/resource_ledger.hpp"

extern "C" void xc_cuda_fail_next_nonlocal_runtime_for_test_v1();
extern "C" void xc_density_provider_for_test(bool, bool);
extern "C" void xc_density_indexed_provider_for_test(bool);
extern "C" void xc_density_gather_for_test(cudaStream_t, const double*, std::size_t, std::size_t,
                                           std::size_t, const std::size_t*, double*, int*);
extern "C" void xc_density_materialize_for_test(cudaStream_t, const double*, std::size_t,
                                                std::size_t, double*, int*);
extern "C" void xc_cuda_fail_next_nonlocal_allocation_for_test_v1();
extern "C" void xc_potential_qualification_for_test(bool library, bool unavailable);
extern "C" void xc_potential_indexed_qualification_for_test(bool library);
extern "C" void xc_potential_indexed_gemm_for_test(bool library);

namespace {
using namespace generativeqc::dft;
// Test-owned resource admission, independent of scientific method parameters.
std::size_t potential_qualification_budget{};
void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void close(double actual, double expected, const char* message, double tolerance = 2e-11) {
  if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
    std::cerr << std::setprecision(17) << message << ": " << actual << " versus " << expected
              << ", difference " << actual - expected << '\n';
    throw std::runtime_error(message);
  }
}

generativeqc::core::System system(unsigned l = 0, bool spherical = false) {
  generativeqc::core::System out;
  out.atoms = {{1, {0, 0, 0}}, {1, {0.1, 0.2, 1.4}}};
  out.shells = {
      {0,
       0,
       {{3.425250914, 0.1543289673}, {0.6239137298, 0.5353281423}, {0.168855404, 0.4446345422}}},
      {1,
       0,
       {{3.425250914, 0.1543289673}, {0.6239137298, 0.5353281423}, {0.168855404, 0.4446345422}}}};
  if (l) out.shells.push_back({1, l, {{0.7, 1.0}}});
  if (spherical) out.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  std::string detail;
  if (generativeqc::molecule::validate_and_normalize(out, detail) != GENERATIVEQC_STATUS_SUCCESS)
    throw std::runtime_error(detail);
  return out;
}

/** Test owner deliberately allocates exactly the component request plus a
 * canary. Production ResourcePlan will own this arena together with J/SCF. */
std::size_t density_provider_qualification_budget{};
struct Fixture {
  cudaStream_t stream{};
  void* arena{};
  double* density{};
  CudaXcLayout layout;
  std::size_t allocation_bytes{};
  std::unique_ptr<CudaXcPlan> plan;
  std::uint64_t generation{};
  Fixture(const AoBasis& basis, const MolecularGrid& grid, std::uint32_t functional, bool uks,
          std::size_t tile, CudaXcAoPrecision ao_precision = CudaXcAoPrecision::Fp64,
          bool response = false, double exchange_scale = 1.0, double correlation_scale = 1.0,
          const CudaXcAoTiles* maps = nullptr, bool reserve_selection = false,
          bool borrow_grid = false)
      : layout(cuda_xc_layout(basis, grid, functional, uks, tile, ao_precision, exchange_scale,
                              correlation_scale, borrow_grid)) {
    try {
      if (response)
        layout = cuda_xc_layout_shape(layout.natom, layout.nprimitive, layout.nao, layout.npoint,
                                      functional, uks, tile, true, ao_precision, exchange_scale,
                                      correlation_scale);
      if (maps) layout = cuda_xc_local_ao_layout(layout, *maps);
      allocation_bytes = reserve_selection ? cuda_xc_ao_selection_resources(layout).device_bytes
                                           : layout.device_bytes;
      check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      check(cudaMalloc(&arena, allocation_bytes + 64));
      check(cudaMemset(static_cast<char*>(arena) + allocation_bytes, 0x5a, 64));
      check(cudaMalloc(&density, layout.spins * layout.nao * layout.nao * sizeof(double)));
      plan = std::make_unique<CudaXcPlan>(
          layout, basis.packed, grid.points(), grid.weights(), arena, allocation_bytes, stream,
          borrow_grid ? grid.cuda_view() : CudaMolecularGridView{}, maps);
      if (potential_qualification_budget) plan->prepare_potential(potential_qualification_budget);
      if (density_provider_qualification_budget)
        plan->prepare_density(generativeqc::runtime::strict_fp64_precision(), 10,
                              density_provider_qualification_budget);
    } catch (...) {
      cleanup();
      throw;
    }
  }
  void cleanup() {
    plan.reset();
    if (stream) cudaStreamSynchronize(stream);
    if (density) cudaFree(density);
    if (arena) cudaFree(arena);
    if (stream) cudaStreamDestroy(stream);
  }
  ~Fixture() { cleanup(); }
  void submit(const std::vector<double>& d,
              generativeqc::runtime::PrecisionPhase phase =
                  generativeqc::runtime::PrecisionPhase::StrictAudit) {
    check(cudaMemcpyAsync(density, d.data(), d.size() * sizeof(double), cudaMemcpyHostToDevice,
                          stream));
    // Reference input transfer is an explicit test stage. Complete it before
    // a temporary host density can die; the measured native enqueue follows.
    check(cudaStreamSynchronize(stream));
    const auto before = plan->transfers();
    plan->enqueue(density, d.size(), ++generation, phase);
    const auto after = plan->transfers();
    require(after.output_d2h_bytes == before.output_d2h_bytes &&
                after.setup_h2d_bytes == before.setup_h2d_bytes &&
                after.synchronizations == before.synchronizations,
            "XC enqueue staged data or synchronized");
  }
  std::pair<std::vector<double>, std::vector<double>> submit_density_features(
      const std::vector<double>& d, generativeqc::runtime::PrecisionPhase phase =
                                        generativeqc::runtime::PrecisionPhase::StrictAudit) {
    double *device_rho{}, *device_gradient{};
    std::vector<double> rho(layout.npoint), gradient(3 * layout.npoint);
    try {
      check(cudaMalloc(&device_rho, rho.size() * sizeof(double)));
      check(cudaMalloc(&device_gradient, gradient.size() * sizeof(double)));
      check(cudaMemcpyAsync(density, d.data(), d.size() * sizeof(double), cudaMemcpyHostToDevice,
                            stream));
      check(cudaStreamSynchronize(stream));
      const auto before = plan->transfers();
      plan->enqueue_density_features(density, d.size(), ++generation, device_rho, device_gradient,
                                     phase);
      const auto after = plan->transfers();
      require(after.output_d2h_bytes == before.output_d2h_bytes &&
                  after.setup_h2d_bytes == before.setup_h2d_bytes &&
                  after.synchronizations == before.synchronizations,
              "XC density-feature enqueue staged data or synchronized");
      check(cudaMemcpyAsync(rho.data(), device_rho, rho.size() * sizeof(double),
                            cudaMemcpyDeviceToHost, stream));
      check(cudaMemcpyAsync(gradient.data(), device_gradient, gradient.size() * sizeof(double),
                            cudaMemcpyDeviceToHost, stream));
      check(cudaStreamSynchronize(stream));
    } catch (...) {
      if (device_gradient) cudaFree(device_gradient);
      if (device_rho) cudaFree(device_rho);
      throw;
    }
    cudaFree(device_gradient);
    cudaFree(device_rho);
    return {std::move(rho), std::move(gradient)};
  }
  CudaXcScalars scalars() { return plan->read_scalars(generation); }
  std::vector<double> potential() { return plan->download_potential(generation); }
  void canary() {
    unsigned char bytes[64]{};
    check(cudaMemcpy(bytes, static_cast<char*>(arena) + allocation_bytes, 64,
                     cudaMemcpyDeviceToHost));
    require(std::all_of(std::begin(bytes), std::end(bytes), [](auto b) { return b == 0x5a; }),
            "XC arena exceeded its exact resource request");
  }
};

std::vector<double> density(std::size_t n, unsigned spins) {
  std::vector<double> d(spins * n * n);
  for (unsigned s = 0; s < spins; ++s)
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j)
        d[(s * n + i) * n + j] =
            (s == 0 ? 0.7 : 0.3) * ((i == j ? 0.2 : 0.0) + 0.1 / ((i + 1.0) * (j + 1.0)));
  return d;
}

/** The public resource request must suffice exactly, while one byte less must
 * fail before publication for every curated spin/functional layout. */
void workspace_boundary_cases() {
  const auto molecule = system();
  const AoBasis basis(molecule);
  const MolecularGrid grid(molecule, {1, 2, 2, 4, 3, 1e-12});
  for (std::uint32_t functional = 0; functional < 5; ++functional)
    for (bool unrestricted : {false, true}) {
      Fixture exact(basis, grid, functional, unrestricted, 7);
      bool rejected = false;
      try {
        CudaXcPlan undersized(exact.layout, basis.packed, grid.points(), grid.weights(),
                              exact.arena, exact.layout.device_bytes - 1, exact.stream);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      require(rejected, "XC accepted an arena smaller than its resource request");
      exact.submit(density(basis.nao, unrestricted ? 2 : 1));
      const auto result = exact.scalars();
      require(result.error == 0 && std::isfinite(result.energy),
              "exactly sized XC arena did not publish a finite result");
      exact.canary();
    }
}

void json_vector(const std::vector<double>& values) {
  std::cout << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index) std::cout << ',';
    std::cout << values[index];
  }
  std::cout << ']';
}

/** Test-only endpoint export for an independent PySCF/Libxc contraction oracle.
 * Actual AO/density/point/potential work stays on CUDA. Test setup supplies the
 * same explicit host quadrature to both backends; no CPU science is staged by
 * enqueue. Repeated, perturbed and changed-geometry inputs are independent gates. */
void automatic_xc_record(std::uint32_t code, unsigned spins, double displacement) {
  require(spins == 1 || spins == 2, "invalid automatic test spin layout");
  require(std::isfinite(displacement), "invalid automatic test displacement");
  const auto* program = generated::automatic_cuda_point_entry(code);
  require(program && program->launch && program->launch_batch, "missing automatic AOT entry");
  require(generated::automatic_cuda_point_entry(code) == program, "unstable AOT lifetime");
  require(!generated::automatic_cuda_point_entry(code | 0x1000000U), "truncated AOT code");
  const auto binding = cuda_xc_detail::resolve_point_binding(code, false);
  require(binding.launch == program->launch && binding.automatic_program == program,
          "shared point binding lost the automatic executable or science identity");
  require(!binding.launch_batch, "raw AOT batch entry granted production batching");
  auto molecule = system();
  molecule.atoms[1].position[2] += displacement;
  const AoBasis basis(molecule);
  const MolecularGrid grid(molecule, {1, 7, 5, 7, 3, 1e-12});
  Fixture fixture(basis, grid, code, spins == 2, 37);
  require(fixture.plan->point_program() == program, "prepared AOT identity was not retained");
  require(fixture.layout.feature_terms == program->feature_terms, "AOT feature contract mismatch");
  require(!cuda_xc_execution_capabilities(fixture.layout).local_ao_selection &&
              !cuda_xc_execution_capabilities(fixture.layout).mixed_density_contraction,
          "automatic AOT inherited optional contraction qualification");
  fixture.plan->prepare_point_batches(4, 1U << 20);
  require(fixture.plan->point_batch_plan().tiles == 1, "automatic AOT inherited batching");
  for (unsigned mechanism = 0; mechanism < 3; ++mechanism) {
    bool rejected = false;
    try {
      cuda_xc_layout_shape(
          basis.natom, basis.nprimitive, basis.nao, grid.point_count(), code, spins == 2, 37,
          mechanism == 0,
          mechanism == 1 ? CudaXcAoPrecision::Fp32ComputeFp64Storage : CudaXcAoPrecision::Fp64,
          mechanism == 2 ? 0.5 : 1.0);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, "automatic AOT inherited optional arithmetic/response qualification");
  }
  const std::vector<double> input_density =
      spins == 1 ? std::vector<double>{0.9, 0.13, 0.13, 0.8}
                 : std::vector<double>{0.5, 0.07, 0.07, 0.42, 0.32, 0.04, 0.04, 0.37};
  const std::vector<double> direction =
      spins == 1 ? std::vector<double>{0.03, -0.01, -0.01, -0.02}
                 : std::vector<double>{0.03, -0.01, -0.01, -0.02, -0.02, 0.01, 0.01, 0.01};
  fixture.submit(input_density);
  const auto cold = fixture.scalars();
  const auto potential = fixture.potential();
  fixture.submit(input_density);
  const auto replay = fixture.scalars();
  const auto replay_potential = fixture.potential();
  require(!cold.error && !replay.error, "invalid automatic fixed-density XC result");
  constexpr double step = 1.0e-5;
  auto shifted = input_density;
  for (std::size_t index = 0; index < shifted.size(); ++index)
    shifted[index] = input_density[index] + step * direction[index];
  fixture.submit(shifted);
  const auto plus = fixture.scalars();
  for (std::size_t index = 0; index < shifted.size(); ++index)
    shifted[index] = input_density[index] - step * direction[index];
  fixture.submit(shifted);
  const auto minus = fixture.scalars();
  require(!plus.error && !minus.error, "invalid automatic perturbed XC result");
  fixture.canary();
  const auto transfers = fixture.plan->transfers();
  require(transfers.evaluations == 4, "automatic XC semantic evaluation count changed");
  std::cout << std::setprecision(17) << "{\"name\":\"" << program->identifier
            << "\",\"expression_identity\":\"" << program->expression_identity
            << "\",\"source_identity\":\"" << program->source_identity << "\",\"spins\":" << spins
            << ",\"device_bytes\":" << fixture.layout.device_bytes
            << ",\"point_count\":" << grid.point_count() << ",\"tile_points\":37"
            << ",\"evaluations\":" << transfers.evaluations
            << ",\"potential_calls\":" << transfers.potential_calls
            << ",\"potential_summands\":" << transfers.potential_summands
            << ",\"energy\":" << cold.energy << ",\"replay_energy\":" << replay.energy
            << ",\"plus_energy\":" << plus.energy << ",\"minus_energy\":" << minus.energy
            << ",\"step\":" << step << ",\"density\":";
  json_vector(input_density);
  std::cout << ",\"direction\":";
  json_vector(direction);
  std::cout << ",\"potential\":";
  json_vector(potential);
  std::cout << ",\"replay_potential\":";
  json_vector(replay_potential);
  std::cout << ",\"points\":";
  json_vector(grid.points());
  std::cout << ",\"weights\":";
  json_vector(grid.weights());
  std::cout << "}\n";
}

/** Test-only direct physical-layout export. Inputs are already compact tiles;
 * submission uses the same immutable AOT callbacks as the prepared XC plan. */
void automatic_point_record(std::uint32_t code, unsigned spins, std::size_t tile_points) {
  const auto* program = generated::automatic_cuda_point_entry(code);
  require(program && (spins == 1 || spins == 2), "invalid automatic point test binding");
  std::size_t count{};
  require(bool(std::cin >> count) && count > 0 && count <= 128, "invalid point test count");
  std::vector<double> features(count * spins * program->feature_terms), weights(count);
  for (auto& value : features) require(bool(std::cin >> value), "invalid point test feature");
  for (auto& value : weights) require(bool(std::cin >> value), "invalid point test weight");
  std::vector<double> coefficients(features.size()), totals(3 * count);
  double *device_features{}, *device_weights{}, *device_coefficients{}, *device_totals{};
  int *device_error{}, error{};
  cudaStream_t stream{};
  auto cleanup = [&]() {
    if (stream) cudaStreamSynchronize(stream);
    if (device_error) cudaFree(device_error);
    if (device_totals) cudaFree(device_totals);
    if (device_coefficients) cudaFree(device_coefficients);
    if (device_weights) cudaFree(device_weights);
    if (device_features) cudaFree(device_features);
    if (stream) cudaStreamDestroy(stream);
  };
  try {
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaMalloc(&device_features, features.size() * sizeof(double)));
    check(cudaMalloc(&device_weights, weights.size() * sizeof(double)));
    check(cudaMalloc(&device_coefficients, coefficients.size() * sizeof(double)));
    check(cudaMalloc(&device_totals, totals.size() * sizeof(double)));
    check(cudaMalloc(&device_error, sizeof(int)));
    check(cudaMemsetAsync(device_error, 0, sizeof(int), stream));
    check(cudaMemcpyAsync(device_features, features.data(), features.size() * sizeof(double),
                          cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(device_weights, weights.data(), weights.size() * sizeof(double),
                          cudaMemcpyHostToDevice, stream));
    if (tile_points)
      program->launch_batch(stream, device_features, device_weights, count, spins,
                            device_coefficients, device_totals, device_error, code, 1.0, 1.0,
                            tile_points);
    else
      program->launch(stream, device_features, device_weights, count, spins, device_coefficients,
                      device_totals, device_error, code, 1.0, 1.0, nullptr);
    check(cudaMemcpyAsync(coefficients.data(), device_coefficients,
                          coefficients.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(totals.data(), device_totals, totals.size() * sizeof(double),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(&error, device_error, sizeof(int), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
  std::cout << std::setprecision(17) << "{\"error\":" << error << ",\"coefficients\":";
  json_vector(coefficients);
  std::cout << ",\"totals\":";
  json_vector(totals);
  std::cout << "}\n";
}

/** Exercise the production staged point ABI on a borrowed nondefault stream.
 * Unused feature channels stay uninitialized so initcheck can detect accidental
 * reads. A failed upstream producer leaves every channel uninitialized; neither
 * that failure nor a sticky consumer error may overwrite the retained tile. */
void automatic_stationary_point_record(std::uint32_t code, unsigned spins, unsigned failure) {
  const auto* program = generated::automatic_cuda_point_entry(code);
  require(program && program->launch_stationary && (spins == 1 || spins == 2) && failure <= 2,
          "invalid staged point test binding");
  std::size_t count{};
  require(bool(std::cin >> count) && count > 0 && count <= 128, "invalid staged test count");
  std::vector<double> features(10 * count);
  for (auto& value : features) require(bool(std::cin >> value), "invalid staged feature");
  generativeqc::runtime::OwnedCudaStream stream(0);
  generativeqc::runtime::OwnedCudaBuffer<double> input(0, features.size(), stream.get());
  generativeqc::runtime::OwnedCudaBuffer<DevicePointValue> output(0, count + 1, stream.get());
  generativeqc::runtime::OwnedCudaBuffer<int> errors(0, 2, stream.get());
  std::vector<DevicePointValue> points(count + 1);
  for (auto& point : points) {
    point.energy = 937.0;
    point.valid = false;
  }
  int status[2]{failure == 2 ? 7 : 0, failure == 1 ? 11 : 0};
  check(cudaMemcpyAsync(output.get(), points.data(), points.size() * sizeof(DevicePointValue),
                        cudaMemcpyHostToDevice, stream.get()));
  check(
      cudaMemcpyAsync(errors.get(), status, sizeof(status), cudaMemcpyHostToDevice, stream.get()));
  if (!failure)
    for (std::size_t spin = 0; spin < 2; ++spin)
      for (std::size_t term = 0; term < program->feature_terms; ++term) {
        const auto offset = (5 * spin + term) * count;
        check(cudaMemcpyAsync(input.get() + offset, features.data() + offset,
                              count * sizeof(double), cudaMemcpyHostToDevice, stream.get()));
      }
  program->launch_stationary(stream.get(), input.get(), count, spins, output.get(), errors.get(),
                             errors.get() + 1);
  check(cudaPeekAtLastError());
  check(cudaMemcpyAsync(points.data(), output.get(), points.size() * sizeof(DevicePointValue),
                        cudaMemcpyDeviceToHost, stream.get()));
  check(
      cudaMemcpyAsync(status, errors.get(), sizeof(status), cudaMemcpyDeviceToHost, stream.get()));
  stream.synchronize();
  require(points.back().energy == 937.0 && !points.back().valid, "point tile overrun");
  if (failure) {
    require(status[0] != 0, "lost sticky staged producer failure");
    for (const auto& point : points)
      require(point.energy == 937.0 && !point.valid, "failed producer overwrote point tile");
  }
  std::vector<double> values;
  for (std::size_t p = 0; p < count; ++p) {
    const auto& point = points[p];
    values.insert(values.end(), {point.energy, point.rho[0], point.rho[1]});
    for (const auto& gradient : point.gradient)
      values.insert(values.end(), std::begin(gradient), std::end(gradient));
    values.insert(values.end(), {point.kinetic[0], point.kinetic[1]});
  }
  std::cout << std::setprecision(17) << "{\"error\":" << status[0] << ",\"values\":";
  json_vector(values);
  std::cout << "}\n";
}

void resident_grid_borrow_case(const generativeqc::core::System& molecule, const AoBasis& basis) {
  const auto grid = MolecularGrid::from_cuda(molecule, {1, 2, 2, 4, 3, 1e-12}, 0);
  const auto resident = grid.cuda_view();
  require(static_cast<bool>(resident), "CUDA molecular grid lacks a resident lease");

  const auto owned_layout =
      cuda_xc_layout(basis, grid, 1U, false, 7, CudaXcAoPrecision::Fp64, 1.0, 1.0, false);
  const auto borrowed_layout =
      cuda_xc_layout(basis, grid, 1U, false, 7, CudaXcAoPrecision::Fp64, 1.0, 1.0, true);
  // XC owns xyz plus partitioned weights. The shared grid additionally owns
  // atomic weights, which were never part of the XC allocation being retired.
  require(borrowed_layout.borrowed_grid &&
              owned_layout.device_bytes ==
                  borrowed_layout.device_bytes + 4 * grid.point_count() * sizeof(double),
          "resident-grid XC layout did not retire duplicate point/weight storage");

  cudaStream_t stream{};
  void* arena{};
  try {
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaMalloc(&arena, borrowed_layout.device_bytes));
    {
      CudaXcPlan plan(basis, grid, 1U, false, 7, arena, borrowed_layout.device_bytes, stream,
                      CudaXcAoPrecision::Fp64, 1.0, 1.0, true);
      const auto view = plan.grid_view();
      require(view.points == resident.points && view.weights == resident.weights &&
                  view.point_count == resident.point_count,
              "XC plan copied instead of borrowing the resident molecular grid");
      require(plan.transfers().setup_h2d_bytes == borrowed_layout.packed_elements * sizeof(double),
              "resident-grid XC setup re-uploaded points or weights");

      const auto host_density = density(basis.nao, 1);
      generativeqc::runtime::OwnedCudaBuffer<double> device_density(0, host_density.size(), stream);
      check(cudaMemcpyAsync(device_density.get(), host_density.data(),
                            host_density.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
      check(cudaStreamSynchronize(stream));
      plan.enqueue(device_density.get(), host_density.size(), 1);
      const auto actual = plan.read_scalars(1);
      const auto reference = integrate_pbe_rks_with_tail(basis, grid, host_density, 17);
      require(actual.error == 0, "resident-grid XC execution reported a numerical error");
      close(actual.energy, reference.energy, "resident-grid PBE energy");
    }
    check(cudaFree(arena));
    arena = nullptr;
    check(cudaStreamDestroy(stream));
    stream = nullptr;
  } catch (...) {
    if (arena) cudaFree(arena);
    if (stream) cudaStreamDestroy(stream);
    throw;
  }
}

void compare(Fixture& fixture, const AoBasis& basis, const MolecularGrid& grid,
             const std::vector<double>& d, const std::vector<double>& empty_spin_reference = {}) {
  fixture.submit(d);
  const auto result = fixture.scalars();
  require(result.error == 0,
          "valid density failed device XC evaluation: n=" + std::to_string(basis.nao) +
              " functional=" + std::to_string(fixture.layout.functional) +
              " spins=" + std::to_string(fixture.layout.spins) +
              " tile=" + std::to_string(fixture.layout.tile_points) +
              " error=" + std::to_string(result.error));
  const auto v = fixture.potential();
  const auto& l = fixture.layout;
  if (l.spins == 1) {
    const auto ref = l.functional == 4U   ? integrate_wb97mv_rks(basis, grid, d, 17)
                     : l.functional == 3U ? integrate_b3lyp_rks(basis, grid, d, 17)
                     : l.functional == 2U ? integrate_r2scan_rks(basis, grid, d, 17)
                     : l.functional == 1U
                         ? integrate_pbe_rks_with_tail_scaled(basis, grid, d, 17, {},
                                                              l.exchange_scale, l.correlation_scale)
                         : integrate_lda_xc_pw_rks(basis, grid, d, 17);
    close(result.energy, ref.energy, "RKS CPU/CUDA XC energy");
    close(result.electrons[0] + result.electrons[1], ref.electrons, "RKS electrons");
    for (std::size_t i = 0; i < v.size(); ++i)
      close(v[i], ref.potential[i], "RKS CPU/CUDA V", 2e-11 + 2e-12 * std::abs(ref.potential[i]));
  } else {
    const auto elements = l.nao * l.nao;
    const std::vector<double> a(d.begin(), d.begin() + elements), b(d.begin() + elements, d.end());
    const auto ref =
        l.functional == 4U   ? integrate_wb97mv_uks(basis, grid, a, b, 17)
        : l.functional == 3U ? integrate_b3lyp_uks(basis, grid, a, b, 17)
        : l.functional == 2U ? integrate_r2scan_uks(basis, grid, a, b, 17)
        : l.functional == 1U
            ? integrate_pbe_uks_scaled(basis, grid, a, b, 17, l.exchange_scale, l.correlation_scale)
            : integrate_lda_xc_pw_uks(basis, grid, a, b, 17);
    close(result.energy, ref.energy, "UKS CPU/CUDA XC energy");
    for (unsigned s = 0; s < 2; ++s) {
      close(result.electrons[s], ref.electrons[s], "UKS electrons");
      // The explicit PBE empty-spin extension has large finite minority
      // coefficients. Retain an FP64 relative gate as well as the absolute
      // floor; an absolute-only test would reject a few ulps at |V|~1e4.
      const auto begin = d.begin() + s * elements;
      const bool empty = std::all_of(begin, begin + elements, [](double x) { return x == 0.0; });
      for (std::size_t i = 0; i < elements; ++i) {
        // Stable compiler coordinates restore the full endpoint gate even
        // when independently evaluated AO features differ by a few ulps.
        const double expected = ref.potential[s][i];
        if (empty && !empty_spin_reference.empty()) {
          const double same_input = empty_spin_reference[s * elements + i];
          if (std::abs(v[s * elements + i] - same_input) > 2e-11 + 2e-12 * std::abs(same_input))
            std::cerr << "functional=" << l.functional << " spin=" << s << " matrix=" << i
                      << " tile=" << l.tile_points << " points=" << grid.point_count() << '\n';
          close(v[s * elements + i], same_input, "UKS same-input minority V",
                2e-11 + 2e-12 * std::abs(same_input));
        }
        const double tolerance = 2e-11 + 2e-12 * std::abs(expected);
        if (std::abs(v[s * elements + i] - expected) > tolerance)
          std::cerr << "functional=" << l.functional << " spin=" << s << " matrix=" << i
                    << " tile=" << l.tile_points << " points=" << grid.point_count() << '\n';
        close(v[s * elements + i], expected, "UKS CPU/CUDA V", tolerance);
      }
    }
  }
  fixture.canary();
}

void density_feature_capture_case(const AoBasis& basis, const MolecularGrid& grid,
                                  bool unrestricted) {
  Fixture fixture(basis, grid, 4U, unrestricted, 7);
  const auto d = density(basis.nao, unrestricted ? 2U : 1U);
  const auto captured = fixture.submit_density_features(d);
  require(fixture.scalars().error == 0, "CUDA XC density-feature capture reported an error");

  const auto count = grid.point_count(), n = basis.nao, matrix = n * n;
  std::vector<double> ao(4 * count * n);
  basis.evaluate(grid.points().data(), count, 1, 0, n, ao.data(), ao.size());
  const auto phi = [&](unsigned jet, std::size_t point, std::size_t mu) {
    return ao[(jet * count + point) * n + mu];
  };
  for (std::size_t p = 0; p < count; ++p) {
    double rho = 0.0, gradient[3]{};
    for (unsigned spin = 0; spin < (unrestricted ? 2U : 1U); ++spin)
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu < n; ++nu) {
          const double value = d[spin * matrix + mu * n + nu];
          rho += phi(0, p, mu) * value * phi(0, p, nu);
          for (unsigned k = 0; k < 3; ++k)
            gradient[k] +=
                value * (phi(k + 1, p, mu) * phi(0, p, nu) + phi(0, p, mu) * phi(k + 1, p, nu));
        }
    close(captured.first[p], rho, "captured total density", 2e-15 + 2e-13 * std::abs(rho));
    for (unsigned k = 0; k < 3; ++k)
      close(captured.second[3 * p + k], gradient[k], "captured total density gradient",
            2e-15 + 2e-13 * std::abs(gradient[k]));
  }
  fixture.canary();
}

void nonlocal_potential_case(const AoBasis& basis, const MolecularGrid& grid, bool unrestricted,
                             const CudaXcAoTiles* maps = nullptr, std::size_t tile_points = 7) {
  Fixture fixture(basis, grid, 4U, unrestricted, tile_points, CudaXcAoPrecision::Fp64, false, 1.0,
                  1.0, maps);
  const auto d = density(basis.nao, unrestricted ? 2U : 1U);
  fixture.submit(d);
  const auto before_scalars = fixture.scalars();
  const auto before = fixture.potential();

  const auto points = grid.point_count(), n = basis.nao, matrix = n * n;
  std::vector<double> gradient(3 * points), vrho(points), vsigma(points);
  for (std::size_t p = 0; p < points; ++p) {
    vrho[p] = 0.13 + 0.01 * p;
    vsigma[p] = 0.02 + 0.001 * p;
    gradient[3 * p] = 0.03 * (p + 1);
    gradient[3 * p + 1] = -0.02 * (p + 1);
    gradient[3 * p + 2] = 0.01 * (p + 1);
  }
  const double nonlocal_energy = 0.123456789;
  double *d_weights{}, *d_gradient{}, *d_vrho{}, *d_vsigma{}, *d_energy{}, *d_separate{};
  try {
    check(cudaMalloc(&d_weights, points * sizeof(double)));
    check(cudaMalloc(&d_gradient, gradient.size() * sizeof(double)));
    check(cudaMalloc(&d_vrho, points * sizeof(double)));
    check(cudaMalloc(&d_vsigma, points * sizeof(double)));
    check(cudaMalloc(&d_energy, sizeof(double)));
    check(cudaMemcpyAsync(d_weights, grid.weights().data(), points * sizeof(double),
                          cudaMemcpyHostToDevice, fixture.stream));
    check(cudaMemcpyAsync(d_gradient, gradient.data(), gradient.size() * sizeof(double),
                          cudaMemcpyHostToDevice, fixture.stream));
    check(cudaMemcpyAsync(d_vrho, vrho.data(), points * sizeof(double), cudaMemcpyHostToDevice,
                          fixture.stream));
    check(cudaMemcpyAsync(d_vsigma, vsigma.data(), points * sizeof(double), cudaMemcpyHostToDevice,
                          fixture.stream));
    check(cudaMemcpyAsync(d_energy, &nonlocal_energy, sizeof(double), cudaMemcpyHostToDevice,
                          fixture.stream));
    check(cudaStreamSynchronize(fixture.stream));
    const auto transfers = fixture.plan->transfers();
    fixture.plan->enqueue_nonlocal_potential(fixture.generation, d_weights, d_gradient, d_vrho,
                                             d_vsigma, d_energy);
    const auto after_enqueue = fixture.plan->transfers();
    require(after_enqueue.output_d2h_bytes == transfers.output_d2h_bytes &&
                after_enqueue.setup_h2d_bytes == transfers.setup_h2d_bytes &&
                after_enqueue.synchronizations == transfers.synchronizations,
            "CUDA nonlocal AO enqueue staged data or synchronized");

    const auto after_scalars = fixture.scalars();
    const auto after = fixture.potential();
    close(after_scalars.energy - before_scalars.energy, nonlocal_energy,
          "CUDA nonlocal energy composition", 2e-13);

    std::vector<double> ao(4 * points * n), expected(matrix);
    basis.evaluate(grid.points().data(), points, 1, 0, n, ao.data(), ao.size());
    const auto phi = [&](unsigned jet, std::size_t p, std::size_t mu) {
      if (maps) {
        const auto tile = p / tile_points;
        if (!std::binary_search(maps->indices.begin() + maps->offsets[tile],
                                maps->indices.begin() + maps->offsets[tile + 1], mu))
          return 0.0;
      }
      return ao[(jet * points + p) * n + mu];
    };
    for (std::size_t p = 0; p < points; ++p)
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu < n; ++nu) {
          double weak = 0.0;
          for (unsigned k = 0; k < 3; ++k)
            weak += 2.0 * vsigma[p] * gradient[3 * p + k] *
                    (phi(k + 1, p, mu) * phi(0, p, nu) + phi(0, p, mu) * phi(k + 1, p, nu));
          expected[mu * n + nu] +=
              grid.weights()[p] * (vrho[p] * phi(0, p, mu) * phi(0, p, nu) + weak);
        }
    for (unsigned spin = 0; spin < (unrestricted ? 2U : 1U); ++spin)
      for (std::size_t i = 0; i < matrix; ++i)
        close(after[spin * matrix + i] - before[spin * matrix + i], expected[i],
              "CUDA nonlocal AO potential composition", 3e-12 + 2e-12 * std::abs(expected[i]));

    // A frozen-potential consumer retains the contribution itself, not the
    // difference of two large XC matrices. Check its independent AO oracle,
    // both spin planes, storage canaries and survival of a later generation.
    fixture.submit(d);
    const auto separate_before = fixture.potential();
    std::vector<double> isolated(before.size() + 2, 0.0);
    isolated.front() = isolated.back() = 987654.0;
    check(cudaMalloc(&d_separate, isolated.size() * sizeof(double)));
    check(cudaMemcpyAsync(d_separate, isolated.data(), isolated.size() * sizeof(double),
                          cudaMemcpyHostToDevice, fixture.stream));
    for (double* alias :
         {const_cast<double*>(fixture.plan->view(fixture.generation).potential), d_weights}) {
      bool refused = false;
      try {
        fixture.plan->enqueue_nonlocal_potential(fixture.generation, d_weights, d_gradient, d_vrho,
                                                 d_vsigma, d_energy, alias);
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      require(refused, "separate nonlocal matrix accepted a live input/output alias");
    }
    fixture.plan->enqueue_nonlocal_potential(fixture.generation, d_weights, d_gradient, d_vrho,
                                             d_vsigma, d_energy, d_separate + 1);
    const auto separate_semilocal = fixture.potential();
    for (std::size_t i = 0; i < before.size(); ++i)
      close(separate_semilocal[i], separate_before[i], "isolated assembly changed semilocal matrix",
            0.0);
    close(fixture.scalars().energy - before_scalars.energy, nonlocal_energy,
          "isolated nonlocal energy composition", 2e-13);
    fixture.submit(d);
    check(cudaMemcpyAsync(isolated.data(), d_separate, isolated.size() * sizeof(double),
                          cudaMemcpyDeviceToHost, fixture.stream));
    check(cudaStreamSynchronize(fixture.stream));
    require(isolated.front() == 987654.0 && isolated.back() == 987654.0,
            "isolated nonlocal matrix overwrote a canary");
    for (std::size_t i = 0; i < before.size(); ++i)
      close(isolated[i + 1], expected[i % matrix], "isolated nonlocal AO oracle",
            3e-12 + 2e-12 * std::abs(expected[i % matrix]));

    using fail_function = void (*)();
    const std::array<std::pair<fail_function, generativeqc_status>, 2> failures{{
        {&xc_cuda_fail_next_nonlocal_runtime_for_test_v1, GENERATIVEQC_STATUS_CUDA_ERROR},
        {&xc_cuda_fail_next_nonlocal_allocation_for_test_v1, GENERATIVEQC_STATUS_OUT_OF_MEMORY},
    }};
    for (const auto& [fail, expected_status] : failures) {
      // Establish a fresh published semilocal generation, then fail the
      // in-place nonlocal phase. That generation must be revoked rather than
      // exposing a partially accumulated potential/totals.
      fixture.submit(d);
      fail();
      bool mapped = false;
      try {
        fixture.plan->enqueue_nonlocal_potential(fixture.generation, d_weights, d_gradient, d_vrho,
                                                 d_vsigma, d_energy);
      } catch (const std::bad_alloc&) {
        mapped = expected_status == GENERATIVEQC_STATUS_OUT_OF_MEMORY;
      } catch (const generativeqc::Error& error) {
        mapped = error.status() == expected_status;
      }
      require(mapped, "CUDA nonlocal AO failure lost its typed status");

      bool revoked = false;
      try {
        (void)fixture.plan->read_scalars(fixture.generation);
      } catch (const std::invalid_argument&) {
        revoked = true;
      }
      require(revoked, "failed CUDA nonlocal AO phase left a partial generation readable");

      fixture.submit(d);
      require(fixture.scalars().error == 0,
              "CUDA nonlocal AO failure prevented the next semilocal generation");
    }
  } catch (...) {
    for (auto* pointer : {d_separate, d_energy, d_vsigma, d_vrho, d_gradient, d_weights})
      if (pointer) cudaFree(pointer);
    throw;
  }
  for (auto* pointer : {d_separate, d_energy, d_vsigma, d_vrho, d_gradient, d_weights})
    cudaFree(pointer);
  fixture.canary();
}

/** Check AO/features against independent host contractions, then evaluate
 * r2SCAN or WB97M-V on the captured device features. This distinguishes point
 * math disagreements from feature-rounding sensitivity without relaxing the
 * complete CPU endpoint gate. The independent r2SCAN boundary fixtures live
 * in test_r2scan_boundary_codegen.
 */
std::vector<double> empty_spin_reference(const AoBasis& basis, const MolecularGrid& grid,
                                         const std::vector<double>& d, std::uint32_t functional) {
  const auto count = grid.point_count(), n = basis.nao;
  // A test-only full tile retains the inputs after enqueue. Production and the
  // endpoint checked against this reference keep their bounded 257-point tile.
  Fixture capture(basis, grid, functional, true, count);
  capture.submit(d);
  require(capture.scalars().error == 0, "meta-GGA reference capture failed");
  const auto& l = capture.layout;
  std::vector<double> ao(l.jets * count * n), features(l.spins * l.feature_terms * count);
  std::vector<double> coefficients(functional == 4U ? features.size() : 0U);
  // Mirror the borrowed arena's packed basis/grid, AO, density-work, features
  // order. No production inspection API or host transfer is introduced.
  const auto* device = static_cast<const double*>(capture.arena) + l.packed_elements + 4 * count;
  check(cudaMemcpy(ao.data(), device, ao.size() * sizeof(double), cudaMemcpyDeviceToHost));
  device += (l.jets + l.spins * l.work_jets) * count * n;
  check(cudaMemcpy(features.data(), device, features.size() * sizeof(double),
                   cudaMemcpyDeviceToHost));
  if (functional == 4U)
    check(cudaMemcpy(coefficients.data(), device + features.size(),
                     coefficients.size() * sizeof(double), cudaMemcpyDeviceToHost));
  if (functional == 4U && std::getenv("GENERATIVEQC_WB97MV_DIAGNOSTIC_FILE")) {
    std::ofstream output(std::getenv("GENERATIVEQC_WB97MV_DIAGNOSTIC_FILE"), std::ios::binary);
    const std::uint64_t header[]{count, n};
    output.write(reinterpret_cast<const char*>(header), sizeof(header));
    for (const auto& values : {ao, features, coefficients, grid.weights()})
      output.write(reinterpret_cast<const char*>(values.data()),
                   static_cast<std::streamsize>(values.size() * sizeof(double)));
    require(static_cast<bool>(output), "unable to capture WB97M-V point diagnostics");
  }
  std::vector<double> cpu_ao(ao.size()), expected(l.spins * n * n);
  double max_point_difference = 0.0;
  std::size_t worst_point = 0;
  double worst_cpu = 0.0, worst_gpu = 0.0, worst_density = 0.0;
  double worst_sigma = 0.0, worst_tau = 0.0;
  basis.evaluate(grid.points().data(), count, 1, 0, n, cpu_ao.data(), cpu_ao.size());
  for (std::size_t i = 0; i < ao.size(); ++i)
    close(ao[i], cpu_ao[i], "captured meta-GGA AO", 2e-15 + 2e-13 * std::abs(cpu_ao[i]));
  for (std::size_t p = 0; p < count; ++p) {
    const auto phi = [&](unsigned jet, std::size_t mu) { return ao[(jet * count + p) * n + mu]; };
    double rho[2]{}, gradient[2][3]{}, tau[2]{};
    for (unsigned spin = 0; spin < 2; ++spin) {
      double reference[5]{};
      // Independent double AO-pair contraction checks the generated D*AO
      // feature path before its rounded inputs become the XC point reference.
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu < n; ++nu) {
          const double value = d[(spin * n + mu) * n + nu];
          reference[0] += phi(0, mu) * value * phi(0, nu);
          for (unsigned k = 0; k < 3; ++k) {
            reference[k + 1] += value * (phi(k + 1, mu) * phi(0, nu) + phi(0, mu) * phi(k + 1, nu));
            reference[4] += 0.5 * phi(k + 1, mu) * value * phi(k + 1, nu);
          }
        }
      for (unsigned k = 0; k < 5; ++k)
        close(features[(spin * 5 + k) * count + p], reference[k], "captured meta-GGA feature",
              2e-15 + 2e-13 * std::abs(reference[k]));
      rho[spin] = features[spin * 5 * count + p];
      for (unsigned k = 0; k < 3; ++k) gradient[spin][k] = features[(spin * 5 + k + 1) * count + p];
      tau[spin] = features[(spin * 5 + 4) * count + p];
    }
    const auto accumulate = [&](const auto& xc) {
      for (unsigned spin = 0; spin < 2; ++spin)
        for (std::size_t mu = 0; mu < n; ++mu)
          for (std::size_t nu = 0; nu < n; ++nu) {
            double value = xc.rho[spin] * phi(0, mu) * phi(0, nu);
            for (unsigned k = 0; k < 3; ++k) {
              value += xc.gradient[spin][k] *
                       (phi(k + 1, mu) * phi(0, nu) + phi(0, mu) * phi(k + 1, nu));
              value += xc.kinetic[spin] * phi(k + 1, mu) * phi(k + 1, nu);
            }
            expected[(spin * n + mu) * n + nu] += grid.weights()[p] * value;
          }
    };
    if (functional == 4U) {
      const auto xc = evaluate_wb97mv_point(rho, gradient, tau);
      const double gpu = coefficients[5 * count + p];
      const double difference = std::abs(gpu - xc.rho[1]);
      if (difference > max_point_difference) {
        max_point_difference = difference;
        worst_point = p;
        worst_cpu = xc.rho[1];
        worst_gpu = gpu;
        worst_density = rho[0];
        worst_sigma = gradient[0][0] * gradient[0][0] + gradient[0][1] * gradient[0][1] +
                      gradient[0][2] * gradient[0][2];
        worst_tau = tau[0];
      }
      accumulate(xc);
    } else {
      accumulate(evaluate_r2scan_point(rho, gradient, tau));
    }
  }
  if (functional == 4U && max_point_difference > 2e-11 + 2e-12 * std::abs(worst_cpu))
    std::cerr << std::setprecision(17) << "worst WB97M point=" << worst_point
              << " rho_a=" << worst_density << " v_b cpu=" << worst_cpu
              << " sigma_aa=" << worst_sigma << " tau_a=" << worst_tau << " gpu=" << worst_gpu
              << " diff=" << max_point_difference << '\n';
  capture.canary();
  return expected;
}

__global__ void halve_density(double* d, std::size_t n) {
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) d[i] *= 0.5;
}

void mixed_density_contraction(const AoBasis& basis, const MolecularGrid& grid,
                               std::uint32_t functional, bool uks, std::size_t tile = 13) {
  // Keep the strict reference on the scalar schedule; the candidate also
  // exercises tiled mixed arithmetic when the caller supplies a large tile.
  Fixture strict(basis, grid, functional, uks, 13), mixed(basis, grid, functional, uks, tile);
  if (tile >= 16)
    require(basis.nao >= 16 && mixed.layout.tile_points >= 16,
            "mixed tiled qualification must admit its target schedule");
  const auto d = density(basis.nao, uks ? 2 : 1);
  strict.submit(d);
  mixed.plan->prepare_density(generativeqc::runtime::fp32_compute_fp64_accumulation(
      "dft.cuda.auto/density-contraction-v1"));
  mixed.submit(d, generativeqc::runtime::PrecisionPhase::Admitted);
  const auto reference = strict.scalars(), candidate = mixed.scalars();
  require(reference.error == 0 && candidate.error == 0, "mixed-density XC rejected finite input");
  const auto tol = [](double x) { return 2e-6 + 2e-6 * std::abs(x); };
  close(candidate.energy, reference.energy, "mixed-density XC energy", tol(reference.energy));
  for (unsigned spin = 0; spin < 2; ++spin)
    close(candidate.electrons[spin], reference.electrons[spin], "mixed-density XC electrons",
          tol(reference.electrons[spin]));
  const auto expected = strict.potential(), actual = mixed.potential();
  require(expected.size() == actual.size(), "mixed-density XC potential shape changed");
  for (std::size_t i = 0; i < expected.size(); ++i)
    close(actual[i], expected[i], "mixed-density XC potential", tol(expected[i]));
  strict.canary();
  mixed.canary();
}

/** B3LYP and omegaB97M-V have no mixed-density qualification. Reject the request without
 * invalidating an existing FP64 result or consuming the next generation. */
void mixed_density_rejection(const AoBasis& basis, const MolecularGrid& grid, bool uks,
                             std::uint32_t functional) {
  Fixture test(basis, grid, functional, uks, 13);
  bool domain_rejected = false;
  try {
    test.plan->prepare_density(generativeqc::runtime::fp32_compute_fp64_accumulation(
        "dft.cuda.auto/density-contraction-v1"));
  } catch (const std::invalid_argument& error) {
    // Physical support and formal qualification independently gate preparation.
    const std::string detail = error.what();
    domain_rejected =
        detail == "mixed density contraction is not qualified for this domain" ||
        detail == "mixed CUDA XC density precision is not qualified for this point program";
  }
  require(domain_rejected, "unqualified density binding admitted during preparation");
  const auto d = density(basis.nao, uks ? 2 : 1);
  compare(test, basis, grid, d);
  const auto previous = test.scalars();
  const auto potential = test.potential();
  const auto before = test.plan->transfers();
  bool rejected = false;
  try {
    test.plan->prepare_density(generativeqc::runtime::fp32_compute_fp64_accumulation(
        "dft.cuda.auto/density-contraction-v1"));
  } catch (const std::invalid_argument& error) {
    rejected =
        std::string(error.what()).find("immutable after first evaluation") != std::string::npos;
  }
  require(rejected, "unqualified functional mixed density was not rejected");
  const auto after = test.plan->transfers();
  require(after.setup_h2d_bytes == before.setup_h2d_bytes &&
              after.output_d2h_bytes == before.output_d2h_bytes &&
              after.synchronizations == before.synchronizations &&
              after.evaluations == before.evaluations,
          "rejected mixed density request submitted XC work");
  const auto retained = test.scalars();
  require(retained.energy == previous.energy && retained.electrons == previous.electrons &&
              retained.error == previous.error && test.potential() == potential,
          "rejected mixed density request changed the published FP64 result");
  // Fixture's generation was not advanced by the rejected direct call. This
  // retries the same generation in FP64 and checks against the CPU integrator.
  compare(test, basis, grid, d);
}

void variational_and_state(const AoBasis& basis, const MolecularGrid& grid,
                           std::uint32_t functional, std::size_t tile = 7) {
  Fixture good(basis, grid, functional, true, tile), bad(basis, grid, functional, true, tile + 4);
  auto d = density(basis.nao, 2);
  good.submit(d);
  auto invalid = d;
  invalid[0] = std::numeric_limits<double>::quiet_NaN();
  bad.submit(invalid);
  require(bad.scalars().error != 0, "nonfinite spin density was accepted");
  require(good.scalars().error == 0, "one failed plan contaminated another stream");
  const auto v = good.potential();
  const std::size_t n = basis.nao, elements = n * n;
  for (unsigned spin = 0; spin < 2; ++spin) {
    std::vector<double> direction(d.size());
    // A symmetric off-diagonal perturbation tests both AO legs and spin isolation.
    direction[spin * elements + 1] = direction[spin * elements + n] = 0.1;
    direction[spin * elements] = -0.04;
    double contraction = 0;
    for (std::size_t i = 0; i < d.size(); ++i) contraction += v[i] * direction[i];
    for (double step : {1e-4, 3e-5}) {
      auto plus = d, minus = d;
      for (std::size_t i = 0; i < d.size(); ++i) {
        plus[i] += step * direction[i];
        minus[i] -= step * direction[i];
      }
      good.submit(plus);
      const auto ep = good.scalars();
      good.submit(minus);
      const auto em = good.scalars();
      require(ep.error == 0 && em.error == 0, "variational density was rejected");
      close((ep.energy - em.energy) / (2 * step), contraction, "GPU delta E = Tr(V delta D)", 2e-8);
    }
  }
  compare(bad, basis, grid, d);  // A new generation clears the preceding numerical failure.
  const auto old = bad.generation;
  halve_density<<<1, 32, 0, bad.stream>>>(bad.density, d.size());
  check(cudaGetLastError());
  bad.plan->enqueue(bad.density, d.size(), ++bad.generation);
  require(bad.scalars().error == 0, "device-produced density was rejected");
  for (auto& x : d) x *= 0.5;
  const std::vector<double> a(d.begin(), d.begin() + elements), b(d.begin() + elements, d.end());
  const auto ref = functional == 4U   ? integrate_wb97mv_uks(basis, grid, a, b)
                   : functional == 3U ? integrate_b3lyp_uks(basis, grid, a, b)
                   : functional == 2U ? integrate_r2scan_uks(basis, grid, a, b)
                   : functional == 1U ? integrate_pbe_uks(basis, grid, a, b)
                                      : integrate_lda_xc_pw_uks(basis, grid, a, b);
  close(bad.scalars().energy, ref.energy, "XC ignored the current device density");
  bool stale = false;
  try {
    (void)bad.plan->view(old);
  } catch (const std::invalid_argument&) {
    stale = true;
  }
  require(stale, "stale GPU XC result view was accepted");
  stale = false;
  try {
    bad.plan->enqueue(bad.density, d.size(), old);
  } catch (const std::invalid_argument&) {
    stale = true;
  }
  require(stale, "stale GPU density generation was accepted");
  good.canary();
  bad.canary();
}

void graph_capture(const AoBasis& basis, const MolecularGrid& grid, unsigned functional,
                   bool unrestricted, std::size_t tile = 9, const CudaXcAoTiles* maps = nullptr,
                   std::size_t point_batch_tiles = 1, bool compact = false, bool ragged = false,
                   unsigned spatial = 0, bool resident_ao = false) {
  Fixture captured(basis, grid, functional, unrestricted, tile, CudaXcAoPrecision::Fp64, false, 1.0,
                   1.0, maps, spatial, spatial);
  if (spatial) {
    const auto bytes = 4 * grid.point_count() * sizeof(double);
    const auto host_bytes =
        bytes + (2 * grid.point_count() + 4 * basis.natom) * sizeof(std::size_t);
    const auto before = captured.plan->grid_view();
    require(!captured.plan->prepare_spatial_grid(grid, host_bytes, bytes - 1, spatial == 2),
            "spatial grid admitted insufficient device allowance");
    require(!captured.plan->prepare_spatial_grid(grid, host_bytes - 1, bytes, spatial == 2),
            "spatial grid admitted insufficient host allowance");
    require(captured.plan->grid_view().points == before.points,
            "refused spatial preparation changed the original grid");
    require(captured.plan->prepare_spatial_grid(grid, host_bytes, bytes, spatial == 2),
            "spatial grid exact resource admission failed");
    require(captured.plan->spatial_grid_device_bytes() == bytes &&
                captured.plan->canonical_grid_view().points == before.points &&
                captured.plan->grid_view().points != before.points,
            "spatial grid did not retain distinct execution and canonical views");
    const auto budget = cuda_xc_ao_selection_resources(captured.plan->layout());
    require(captured.plan->select_local_ao(1e-16, budget.host_peak_bytes),
            "spatial grid AO selection failed");
    bool rejected = false;
    try {
      captured.plan->prepare_spatial_grid(grid, host_bytes, bytes, spatial == 2);
    } catch (const std::logic_error&) {
      rejected = true;
    }
    require(rejected, "spatial preparation mutated immutable maps");
  }
  captured.plan->prepare_point_batches(point_batch_tiles, 32 * 1024 * 1024, compact, ragged);
  if (resident_ao) {
    std::size_t expected_bytes{};
    for (std::size_t p = 0; p < grid.point_count(); ++p) {
      const auto t = p / tile;
      expected_bytes += (maps->offsets[t + 1] - maps->offsets[t]) * 4 * sizeof(double);
    }
    captured.plan->prepare_resident_ao(expected_bytes - 1);
    require(captured.plan->resident_ao_bytes() == 0, "AO panels exceeded their capacity");
    captured.plan->prepare_resident_ao(expected_bytes);
    require(captured.plan->resident_ao_bytes() == expected_bytes, "selected AO panel extent");
  }
  auto d = density(basis.nao, unrestricted ? 2 : 1);
  check(cudaMemcpyAsync(captured.density, d.data(), d.size() * sizeof(double),
                        cudaMemcpyHostToDevice, captured.stream));
  check(cudaStreamSynchronize(captured.stream));

  cudaGraph_t graph{};
  cudaGraphExec_t executable{};
  try {
    check(cudaStreamBeginCapture(captured.stream, cudaStreamCaptureModeGlobal));
    captured.plan->enqueue(captured.density, d.size(), ++captured.generation);
    check(cudaStreamEndCapture(captured.stream, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    for (unsigned replay = 0; replay < 2; ++replay) {
      // The immutable consumer survives graph replay, but the density does not.
      // Compare its complete outputs against a fresh independently checked plan.
      check(cudaMemcpyAsync(captured.density, d.data(), d.size() * sizeof(double),
                            cudaMemcpyHostToDevice, captured.stream));
      check(cudaGraphLaunch(executable, captured.stream));
      check(cudaStreamSynchronize(captured.stream));
      const auto result = captured.scalars();
      require(result.error == 0, "captured XC result was invalid");
      Fixture fresh(basis, grid, functional, unrestricted, maps ? tile : 7, CudaXcAoPrecision::Fp64,
                    false, 1.0, 1.0, maps);
      if (maps)
        fresh.submit(d);
      else
        compare(fresh, basis, grid, d);
      close(result.energy, fresh.scalars().energy, "captured XC energy");
      const auto actual = captured.potential(), expected = fresh.potential();
      for (std::size_t i = 0; i < actual.size(); ++i)
        close(actual[i], expected[i], "captured XC potential");
      captured.canary();
      for (double& value : d) value *= 0.7;
    }
  } catch (...) {
    if (executable) cudaGraphExecDestroy(executable);
    if (graph) cudaGraphDestroy(graph);
    throw;
  }
  check(cudaGraphExecDestroy(executable));
  check(cudaGraphDestroy(graph));
}

/** Exercise both response consumers through the production pipeline, including
 * a captured signed direction changed between replays. CPU physical-potential
 * differences at two steps provide an oracle independent of response AD. */
void matrix_response_case(const AoBasis& basis, const MolecularGrid& grid, unsigned functional,
                          bool unrestricted, std::size_t tile) {
  Fixture response(basis, grid, functional, unrestricted, tile, CudaXcAoPrecision::Fp64, true);
  const auto d = density(basis.nao, unrestricted ? 2 : 1);
  std::vector<double> direction(d.size());
  const auto n = basis.nao, matrix = n * n, spins = response.layout.spins;
  for (std::size_t spin = 0; spin < spins; ++spin) {
    direction[spin * matrix] = -0.013 * (spin + 1);
    direction[spin * matrix + 1] = direction[spin * matrix + n] = 0.007 * (spin + 1);
  }
  generativeqc::runtime::OwnedCudaBuffer<double> device_direction(0, d.size(), response.stream);
  check(cudaMemcpy(response.density, d.data(), d.size() * sizeof(double), cudaMemcpyHostToDevice));
  const auto independent = [&](double step) {
    auto perturbed = d;
    for (std::size_t i = 0; i < d.size(); ++i) perturbed[i] += step * direction[i];
    if (!unrestricted)
      return functional ? integrate_pbe_rks_with_tail(basis, grid, perturbed, 23).potential
                        : integrate_lda_xc_pw_rks(basis, grid, perturbed, 23).potential;
    const std::vector<double> a(perturbed.begin(), perturbed.begin() + matrix),
        b(perturbed.begin() + matrix, perturbed.end());
    const auto ref = functional ? integrate_pbe_uks(basis, grid, a, b, 23)
                                : integrate_lda_xc_pw_uks(basis, grid, a, b, 23);
    auto potential = ref.potential[0];
    potential.insert(potential.end(), ref.potential[1].begin(), ref.potential[1].end());
    return potential;
  };
  cudaGraph_t graph{};
  cudaGraphExec_t executable{};
  try {
    check(cudaStreamBeginCapture(response.stream, cudaStreamCaptureModeGlobal));
    response.plan->enqueue_response(response.density, device_direction.get(), d.size(),
                                    ++response.generation);
    check(cudaStreamEndCapture(response.stream, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    for (unsigned replay = 0; replay < 2; ++replay) {
      check(cudaMemcpyAsync(device_direction.get(), direction.data(), d.size() * sizeof(double),
                            cudaMemcpyHostToDevice, response.stream));
      check(cudaGraphLaunch(executable, response.stream));
      require(response.scalars().error == 0, "signed matrix response was rejected");
      const auto actual = response.potential();
      for (double step : {1e-4, 3e-5}) {
        const auto plus = independent(step), minus = independent(-step);
        for (std::size_t i = 0; i < actual.size(); ++i)
          close(actual[i], (plus[i] - minus[i]) / (2 * step),
                "signed matrix response versus independent potential difference", 1e-7);
      }
      response.canary();
      for (double& value : direction) value *= -0.4;
    }
    // Exact vacuum with zero tangent has an independently known zero response.
    // Reusing the same captured entry also catches stale point coefficients.
    check(cudaMemsetAsync(response.density, 0, d.size() * sizeof(double), response.stream));
    check(cudaMemsetAsync(device_direction.get(), 0, d.size() * sizeof(double), response.stream));
    check(cudaGraphLaunch(executable, response.stream));
    require(response.scalars().error == 0, "vacuum matrix response was rejected");
    for (double value : response.potential())
      require(value == 0.0, "vacuum matrix response retained a stale coefficient");
    response.canary();
  } catch (...) {
    if (executable) cudaGraphExecDestroy(executable);
    if (graph) cudaGraphDestroy(graph);
    throw;
  }
  check(cudaGraphExecDestroy(executable));
  check(cudaGraphDestroy(graph));
}

void matrix_schedule_cases() {
  // Cross the generated matrix-tile boundary with two distinct f shells.
  // Cartesian/spherical shapes and partial point tiles exercise both matrix
  // tails and the final scalar fallback, using the independent CPU integrator.
  for (bool cooperative : {false, true})
    for (bool spherical : {false, true}) {
      auto large = system(3, spherical);
      large.shells.push_back({0, 3, {{0.51, 1.0}}});
      large.shells.push_back({0, 0, {{0.22, 1.0}}});
      if (cooperative) {
        // Cross the warp-reduction boundary with partial final AO groups.
        large.shells.push_back({0, 3, {{0.39, 1.0}}});
        large.shells.push_back({1, 3, {{0.32, 1.0}}});
        large.shells.push_back({1, 2, {{0.27, 1.0}}});
      }
      const AoBasis large_basis(large);
      require(!cooperative || large_basis.nao > 32, "cooperative fixture must span a warp");
      require(large_basis.nao >= 16 && large_basis.nao % 16 != 0,
              "matrix schedule fixture must have a partial AO block");
      const MolecularGrid large_grid(large, {1, 3, 3, 4, 3, 1e-12});
      for (std::uint32_t functional : {0U, 1U, 2U})
        for (bool uks : {false, true})
          for (std::size_t tile : {17U, 31U, 64U}) {
            Fixture test(large_basis, large_grid, functional, uks, tile);
            compare(test, large_basis, large_grid, density(large_basis.nao, uks ? 2 : 1));
            mixed_density_contraction(large_basis, large_grid, functional, uks, tile);
          }
      graph_capture(large_basis, large_grid, 1U, false, 33);
      for (unsigned functional : {0U, 1U})
        matrix_response_case(large_basis, large_grid, functional, true, 19);
      for (std::uint32_t functional : {0U, 1U, 2U})
        variational_and_state(large_basis, large_grid, functional, 17);
    }
}
// Discovery tests reuse the independent bilinear oracle defined by local-map
// tests; these in-namespace test fragments must retain dependency order.
// clang-format off
#include "dft_local_ao_cases.cuh"
#include "dft_mixed_matrix_cases.cuh"
#include "dft_point_batch_cases.cuh"
#include "dft_ao_discovery_cases.cuh"
#include "dft_pbe0_ao_discovery_cases.cuh"
#include "dft_potential_lowering_cases.cuh"
#include "dft_indexed_potential_cases.cuh"
#include "dft_mapped_potential_benchmark.cuh"
#include "dft_density_provider_cases.cuh"
#include "dft_density_provider_benchmark.cuh"
#include "dft_indexed_density_cases.cuh"
#include "dft_mapped_density_benchmark.cuh"
#include "dft_r2scan_provider_benchmark.cuh"
#include "dft_point_batch_benchmark.cuh"
// clang-format on
}  // namespace

int main(int argc, char** argv) {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
  try {
    if (argc == 1 || (argc == 2 && std::string(argv[1]) == "--workspace-boundary"))
      workspace_boundary_cases();
    if (argc == 2 && std::string(argv[1]) == "--workspace-boundary") {
      std::cout << "CUDA XC exact-arena execution and one-byte refusal gates passed\n";
      return 0;
    }
    if (argc == 5 && std::string(argv[1]) == "--automatic-points-json") {
      automatic_point_record(static_cast<std::uint32_t>(std::stoul(argv[2], nullptr, 0)),
                             static_cast<unsigned>(std::stoul(argv[3])), std::stoull(argv[4]));
      return 0;
    }
    if (argc == 5 && std::string(argv[1]) == "--automatic-stationary-json") {
      automatic_stationary_point_record(static_cast<std::uint32_t>(std::stoul(argv[2], nullptr, 0)),
                                        static_cast<unsigned>(std::stoul(argv[3])),
                                        static_cast<unsigned>(std::stoul(argv[4])));
      return 0;
    }
    if (argc == 5 && std::string(argv[1]) == "--automatic-xc-json") {
      automatic_xc_record(static_cast<std::uint32_t>(std::stoul(argv[2], nullptr, 0)),
                          static_cast<unsigned>(std::stoul(argv[3])), std::stod(argv[4]));
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--mixed-matrix-contractions") {
      mixed_matrix_cases();
      std::cout << "CUDA shared FP32 products: independent E/V, maps, batches and strict handoff "
                   "passed\n";
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--spatial-grid") {
      const auto molecule = system(2, true);
      const AoBasis basis(molecule);
      const auto grid = MolecularGrid::from_cuda(molecule, {1, 5, 3, 7, 3, 1e-12}, 0, true);
      // Exact permutation and repeatability cover one-point leaves, tails and
      // an oversized tile independently of CUDA's numerical comparison below.
      for (const auto tile : {std::size_t{1}, std::size_t{33}, grid.point_count() + 1}) {
        auto order = bisected_grid_order(grid, tile);
        require(order == bisected_grid_order(grid, tile), "unstable spatial permutation");
        std::sort(order.begin(), order.end());
        for (std::size_t p = 0; p < order.size(); ++p)
          require(order[p] == p, "spatial permutation dropped or duplicated a point");
      }
      bool bad_tile = false;
      try {
        (void)bisected_grid_order(grid, 0);
      } catch (const std::invalid_argument&) {
        bad_tile = true;
      }
      require(bad_tile, "spatial permutation accepted a zero tile");
      for (unsigned functional : {1U, 2U})
        for (bool unrestricted : {false, true})
          for (unsigned spatial : {1U, 2U})
            graph_capture(basis, grid, functional, unrestricted, 33, nullptr, 3, true, true,
                          spatial);
      std::cout << "CUDA spatial grid: independent CPU E/V, changed-density replay, tails, "
                   "canonical force view and resource refusal passed\n";
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--point-batches") {
      point_batch_cases();
      std::cout
          << "CUDA XC point batches: independent E/V, ordered maps, tails and replay passed\n";
      return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "--point-batch-benchmark") {
      point_batch_benchmark(argv[2], argv[3]);
      return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "--r2scan-grid-benchmark") {
      r2scan_provider_benchmark(argv[2], argv[3], true);
      return EXIT_SUCCESS;
    }
    if (argc == 4 && std::string(argv[1]) == "--r2scan-provider-benchmark") {
      r2scan_provider_benchmark(argv[2], argv[3]);
      return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "--compact-batch-benchmark") {
      point_batch_benchmark(argv[2], argv[3], true);
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--ragged-batches") {
      point_batch_cases(true);
      std::cout << "CUDA XC ragged batches: independent E/V, cross-block maps and replay passed\n";
      return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "--ragged-batch-benchmark") {
      point_batch_benchmark(argv[2], argv[3], true, true);
      return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "--indexed-potential-benchmark") {
      mapped_potential_benchmark(argv[2], argv[3]);
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--indexed-potential") {
      indexed_potential_cases();
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--potential-benchmark") {
      potential_lowering_benchmark();
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--potential-large-benchmark") {
      potential_lowering_benchmark(true);
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--potential-lowering") {
      potential_lowering_cases();
      return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "--indexed-density-benchmark") {
      mapped_density_benchmark(argv[2], argv[3]);
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--indexed-density-provider") {
      indexed_density_provider_cases();
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qualified-indexed-density-provider") {
      qualified_indexed_density_provider_cases();
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--density-provider") {
      density_provider_cases();
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--density-provider-benchmark") {
      density_provider_benchmark();
      return 0;
    }
    pbe0_ao_discovery_cases();
    if (argc == 2 && std::string(argv[1]) == "--pbe0-local-ao") {
      std::cout << "CUDA scaled-PBE local-AO independent CPU E/V and budget gates passed\n";
      return 0;
    }
    ao_discovery_cases();
    if (argc == 2 && std::string(argv[1]) == "--ao-discovery") {
      std::cout << "CUDA XC AO discovery, independent CPU E/V and bounded fallback gates passed\n";
      return 0;
    }
    local_ao_cases();
    if (argc == 2 && std::string(argv[1]) == "--local-ao") {
      std::cout
          << "CUDA XC local-AO CPU E/V, feature, nonlocal, capture and resource gates passed\n";
      return 0;
    }
    matrix_schedule_cases();
    if (argc == 2 && std::string(argv[1]) == "--matrix-schedule") {
      std::cout << "CUDA XC matrix-tail, spin, functional, variational and capture gates passed\n";
      return 0;
    }
    const auto molecule = system();
    const AoBasis basis(molecule);
    resident_grid_borrow_case(molecule, basis);
    const MolecularGrid grid(molecule, {1, 2, 2, 4, 3, 1e-12});
    {
      const auto lda = cuda_xc_fast_path_capabilities(0U);
      const auto pbe = cuda_xc_fast_path_capabilities(1U);
      const auto r2scan = cuda_xc_fast_path_capabilities(2U);
      const auto b3lyp = cuda_xc_fast_path_capabilities(3U);
      const auto wb97mv = cuda_xc_fast_path_capabilities(4U);
      require(cuda_xc_capability_qualified(lda.mixed_ao_precision) &&
                  cuda_xc_capability_qualified(lda.mixed_density_precision) &&
                  cuda_xc_capability_qualified(lda.response) &&
                  cuda_xc_capability_qualified(lda.graph_replay),
              "LDA fast-path capability census regressed");
      require(cuda_xc_capability_qualified(pbe.component_scaling) &&
                  cuda_xc_capability_qualified(pbe.mixed_ao_precision) &&
                  cuda_xc_capability_qualified(pbe.mixed_density_precision) &&
                  cuda_xc_capability_qualified(pbe.response) &&
                  cuda_xc_capability_qualified(pbe.graph_replay),
              "PBE fast-path capability census regressed");
      require(r2scan.mixed_ao_precision == CudaXcCapability::QualificationRequired &&
                  cuda_xc_capability_qualified(r2scan.mixed_density_precision) &&
                  r2scan.response == CudaXcCapability::Unavailable &&
                  r2scan.graph_replay == CudaXcCapability::QualificationRequired,
              "r2SCAN fast-path capability census regressed");
      for (const auto caps : {b3lyp, wb97mv}) {
        require(caps.component_scaling == CudaXcCapability::Unavailable &&
                    caps.mixed_ao_precision == CudaXcCapability::QualificationRequired &&
                    caps.mixed_density_precision == CudaXcCapability::QualificationRequired &&
                    caps.response == CudaXcCapability::Unavailable &&
                    caps.graph_replay == CudaXcCapability::QualificationRequired,
                "hybrid fast-path capability census regressed");
      }
      for (const auto functional :
           {generated::kM062XFunctionalCode, generated::kMN15FunctionalCode}) {
        const auto caps = cuda_xc_fast_path_capabilities(functional);
        require(caps.component_scaling == CudaXcCapability::Unavailable &&
                    caps.mixed_ao_precision == CudaXcCapability::QualificationRequired &&
                    caps.mixed_density_precision == CudaXcCapability::QualificationRequired &&
                    caps.response == CudaXcCapability::Unavailable &&
                    caps.graph_replay == CudaXcCapability::QualificationRequired,
                "generated split-hybrid fast-path capability census regressed");
      }
    }
    for (bool unrestricted : {false, true}) density_feature_capture_case(basis, grid, unrestricted);
    for (bool unrestricted : {false, true}) nonlocal_potential_case(basis, grid, unrestricted);
    for (const auto functional :
         {generated::kM062XFunctionalCode, generated::kMN15FunctionalCode}) {
      const auto layout = cuda_xc_layout_shape(basis.natom, basis.nprimitive, basis.nao,
                                               grid.point_count(), functional, false, 17);
      require(layout.jets == 4 && layout.work_jets == 4 && layout.feature_terms == 5,
              "generated split-hybrid MGGA layout is inconsistent");
      require(cuda_xc_detail::resolve_point_binding(functional, false).launch != nullptr,
              "generated split-hybrid CUDA point launcher is missing");
    }
    bool unknown_split_hybrid_rejected = false;
    try {
      (void)cuda_xc_layout_shape(basis.natom, basis.nprimitive, basis.nao, grid.point_count(),
                                 generated::kSplitHybridMggaCodeBase | 0xffffU, false, 17);
    } catch (const std::invalid_argument&) {
      unknown_split_hybrid_rejected = true;
    }
    require(unknown_split_hybrid_rejected,
            "unregistered split-hybrid CUDA functional code was accepted");
    for (unsigned functional : {0U, 1U, 2U, 3U, 4U})
      for (bool unrestricted : {false, true}) {
        graph_capture(basis, grid, functional, unrestricted);
        if (functional < 2U)
          for (std::size_t tile : {1U, 7U, 129U})
            matrix_response_case(basis, grid, functional, unrestricted, tile);
      }
    {
      for (bool unrestricted : {false, true})
        for (std::uint32_t functional : {0U, 1U}) {
          Fixture strict(basis, grid, functional, unrestricted, 9, CudaXcAoPrecision::Fp64);
          Fixture mixed(basis, grid, functional, unrestricted, 9,
                        CudaXcAoPrecision::Fp32ComputeFp64Storage);
          require(strict.layout.device_bytes == mixed.layout.device_bytes,
                  "FP32 AO compute candidate changed FP64 XC workspace");
          const auto d = density(basis.nao, unrestricted ? 2 : 1);
          strict.submit(d);
          mixed.submit(d);
          const auto strict_scalars = strict.scalars();
          const auto mixed_scalars = mixed.scalars();
          require(strict_scalars.error == 0 && mixed_scalars.error == 0,
                  "mixed AO candidate failed device XC evaluation");
          const auto energy_error = std::abs(mixed_scalars.energy - strict_scalars.energy);
          const auto electron_error =
              std::abs((mixed_scalars.electrons[0] + mixed_scalars.electrons[1]) -
                       (strict_scalars.electrons[0] + strict_scalars.electrons[1]));
          require(energy_error < 5e-8,
                  "FP32-compute AO semilocal energy exceeded the qualification gate");
          require(electron_error < 1e-7,
                  "FP32-compute AO electron count exceeded the qualification gate");
          const auto strict_v = strict.potential();
          const auto mixed_v = mixed.potential();
          double max_v_error = 0.0;
          for (std::size_t i = 0; i < strict_v.size(); ++i)
            max_v_error = std::max(max_v_error, std::abs(mixed_v[i] - strict_v[i]));
          require(max_v_error < 1e-7,
                  "FP32-compute AO semilocal potential exceeded the qualification gate");
          strict.canary();
          mixed.canary();
        }
      bool r2scan_rejected = false;
      try {
        (void)cuda_xc_layout(basis, grid, 2U, false, 9, CudaXcAoPrecision::Fp32ComputeFp64Storage);
      } catch (const std::invalid_argument&) {
        r2scan_rejected = true;
      }
      require(r2scan_rejected, "unqualified r2SCAN FP32-compute AO candidate was accepted");
      bool response_rejected = false;
      try {
        (void)cuda_xc_layout_shape(basis.natom, basis.nprimitive, basis.nao, grid.point_count(), 1U,
                                   false, 9, true, CudaXcAoPrecision::Fp32ComputeFp64Storage);
      } catch (const std::invalid_argument&) {
        response_rejected = true;
      }
      require(response_rejected, "unqualified response FP32-compute AO candidate was accepted");
    }
    // PBE0's semilocal branch is 0.75 PBE exchange + full PBE correlation.
    // This gate isolates CUDA XC scaling from exact-K composition in the next stack layer.
    for (bool uks : {false, true}) {
      Fixture scaled_pbe(basis, grid, 1U, uks, 17, CudaXcAoPrecision::Fp64, false, 0.75, 1.0);
      compare(scaled_pbe, basis, grid, density(basis.nao, uks ? 2 : 1));
    }
    bool scaled_r2scan_rejected = false;
    try {
      (void)cuda_xc_layout(basis, grid, 2U, false, 17, CudaXcAoPrecision::Fp64, 0.75, 1.0);
    } catch (const std::invalid_argument&) {
      scaled_r2scan_rejected = true;
    }
    require(scaled_r2scan_rejected, "unqualified scaled meta-GGA CUDA XC was accepted");

    for (std::uint32_t functional : {0U, 1U, 2U, 3U, 4U}) {
      // Keep the complete regression unchanged; this selector isolates the
      // requested WB97M-V qualification from unrelated functional failures.
      if (argc == 2 && std::string(argv[1]) == "--wb97mv" && functional != 4U) continue;
      for (bool uks : {false, true}) {
        for (std::size_t tile : {1U, 7U, 64U}) {
          Fixture test(basis, grid, functional, uks, tile);
          require(test.layout.jets == (functional == 0U ? 1U : 4U),
                  "unused AO jets were allocated");
          require(test.layout.work_jets == ((functional == 2U || functional == 4U) ? 4U : 1U),
                  "unused density-work jets were allocated");
          require(test.layout.feature_terms ==
                      (functional == 0U ? 1U : ((functional == 2U || functional == 4U) ? 5U : 4U)),
                  "CUDA XC feature layout does not match the functional");
          compare(test, basis, grid, density(basis.nao, uks ? 2 : 1));
        }
      }
      for (bool uks : {false, true}) {
        if (functional > 2U)
          mixed_density_rejection(basis, grid, uks, functional);
        else
          mixed_density_contraction(basis, grid, functional, uks);
      }
      variational_and_state(basis, grid, functional);
      const MolecularGrid tail_grid(molecule);
      Fixture tail(basis, tail_grid, functional, true, 257);
      auto fully = density(basis.nao, 2);
      std::fill(fully.begin() + basis.nao * basis.nao, fully.end(), 0.0);
      const auto same_input = (functional == 2U || functional == 4U)
                                  ? empty_spin_reference(basis, tail_grid, fully, functional)
                                  : std::vector<double>{};
      compare(tail, basis, tail_grid, fully, same_input);
      if (functional == 2U) {
        // Exercise both minority channels; exchange the reference spin blocks.
        std::rotate(fully.begin(), fully.begin() + basis.nao * basis.nao, fully.end());
        auto flipped = same_input;
        std::rotate(flipped.begin(), flipped.begin() + basis.nao * basis.nao, flipped.end());
        compare(tail, basis, tail_grid, fully, flipped);
      }
      compare(tail, basis, tail_grid, std::vector<double>(fully.size()));
    }
    for (bool spherical : {false, true}) {
      const auto f = system(3, spherical);
      const AoBasis f_basis(f);
      const MolecularGrid f_grid(f, {1, 3, 3, 4, 3, 1e-12});
      Fixture f_test(f_basis, f_grid, 1U, true, 13);
      compare(f_test, f_basis, f_grid, density(f_basis.nao, 2));
    }
    // Independent PR #214 same-grid PySCF/Libxc fixture, not just CPU parity.
    Fixture independent(basis, grid, 1U, false, 9);
    independent.submit(
        {1.2007575959127958, 0.011302590336886256, 0.011302590336886256, 0.462144452714005});
    require(independent.scalars().error == 0, "independent reference density was rejected");
    close(independent.scalars().energy, -0.23010116952210713, "independent GPU PBE E", 1e-11);
    const double oracle[]{-0.1903934858683413, -0.07901244667607567, -0.07901244667607567,
                          -0.15198583764323192};
    const auto v = independent.potential();
    for (std::size_t i = 0; i < v.size(); ++i)
      close(v[i], oracle[i], "independent GPU PBE V", 1e-11);
    // Unequal-spin values from the same independent #214 h2.npz fixture.
    // Keep both potentials: equal-spin reduction alone cannot detect a spin
    // degeneracy or mixed-sigma factor error in a UKS consumer.
    const std::vector<double> spin_density{
        0.8754226489181763, 0.13425021134730328,  0.13425021134730328,  0.1929077645192876,
        0.3253349469946195, -0.12294762101041702, -0.12294762101041702, 0.2692366881947174};
    const double spin_energy[]{-0.23601166477391342, -0.23920047881983975};
    const double spin_oracle[2][8]{
        {-0.20988426234150148, -0.08482648070126539, -0.08482648070126539, -0.15648657460357385,
         -0.15888935561902634, -0.06989855886500512, -0.06989855886500512, -0.14358097629106337},
        {-0.21238938797091092, -0.08600503368570547, -0.08600503368570547, -0.15759933292601364,
         -0.15871394325917046, -0.06875820189039786, -0.06875820189039786, -0.14429309123882408}};
    for (unsigned pbe = 0; pbe < 2; ++pbe) {
      Fixture independent_spin(basis, grid, pbe, true, 9);
      independent_spin.submit(spin_density);
      const auto scalars = independent_spin.scalars();
      require(scalars.error == 0, "independent spin reference density was rejected");
      close(scalars.energy, spin_energy[pbe], "independent GPU UKS E", 1e-11);
      close(scalars.electrons[0], 0.3798061637510074, "independent alpha population", 1e-11);
      close(scalars.electrons[1], 0.15110624456362898, "independent beta population", 1e-11);
      const auto potential = independent_spin.potential();
      for (std::size_t i = 0; i < potential.size(); ++i)
        close(potential[i], spin_oracle[pbe][i], "independent GPU UKS V", 1e-11);
    }
    auto changed = molecule;
    changed.atoms[1].position[2] += 0.1;
    bool stale = false;
    try {
      (void)cuda_xc_layout(basis, MolecularGrid(changed), 1U, false);
    } catch (const std::invalid_argument&) {
      stale = true;
    }
    require(stale, "same-shape stale grid identity was accepted");
    std::cout << "Native device-buffer LDA/PBE/r2SCAN/WB97M-V semilocal RKS/UKS E/V and state "
                 "gates passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
