#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "dft/cuda_wb97mv_df_sweep.hpp"
#include "integrals/cuda_df_nuclear_response.hpp"
#include "molecule/basis.hpp"
#include "scf/cuda/df_source_domain.hpp"

namespace {
using namespace generativeqc;
using namespace generativeqc::integrals;
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
void check(cudaError_t error) { require(error == cudaSuccess, cudaGetErrorString(error)); }
template <class Value>
std::vector<Value> read(std::ifstream& input, std::size_t count) {
  require(count <= (1ULL << 24), "oversized fixture");
  std::vector<Value> values(count);
  require(
      static_cast<bool>(input.read(reinterpret_cast<char*>(values.data()), count * sizeof(Value))),
      "short fixture");
  return values;
}
struct Storage {
  cudaStream_t stream{};
  std::vector<void*> allocations;
  Storage() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
  ~Storage() {
    cudaStreamSynchronize(stream);
    for (auto* pointer : allocations) cudaFree(pointer);
    cudaStreamDestroy(stream);
  }
  double* allocate(std::size_t count) {
    void* pointer{};
    check(cudaMalloc(&pointer, count * sizeof(double)));
    allocations.push_back(pointer);
    return static_cast<double*>(pointer);
  }
  double* upload(const std::vector<double>& values) {
    auto* pointer = allocate(values.size());
    check(cudaMemcpyAsync(pointer, values.data(), values.size() * sizeof(double),
                          cudaMemcpyHostToDevice, stream));
    return pointer;
  }
  void set(double* pointer, double value) {
    check(cudaMemcpyAsync(pointer, &value, sizeof(value), cudaMemcpyHostToDevice, stream));
    check(cudaStreamSynchronize(stream));
  }
};
std::vector<double> download(const double* pointer, std::size_t count) {
  std::vector<double> values(count);
  check(cudaMemcpy(values.data(), pointer, count * sizeof(double), cudaMemcpyDeviceToHost));
  return values;
}
struct Owner {
  scf::CudaDensityFittingIntegralSource* source{};
  scf::CudaDfReadonlyBasis basis;
  unsigned remaining{UINT_MAX};
  ~Owner() { scf::destroy_cuda_density_fitting_integral_source(source); }
  static cudaError_t authenticate(void* context) noexcept {
    auto& owner = *static_cast<Owner*>(context);
    if (!owner.remaining || scf::cuda_density_fitting_readonly_basis(owner.source) != owner.basis)
      return cudaErrorInvalidResourceHandle;
    if (owner.remaining != UINT_MAX) --owner.remaining;
    return cudaSuccess;
  }
};
std::vector<CudaDfNuclearShell> topology(const core::System& system, std::size_t& primitive_begin) {
  std::vector<CudaDfNuclearShell> result;
  std::size_t ao_begin{}, cartesian_begin{};
  for (const auto& shell : system.shells) {
    const auto angular = static_cast<std::size_t>(shell.angular_momentum);
    const auto count = (angular + 1) * (angular + 2) / 2;
    const auto public_count =
        system.basis_representation == core::kSphericalBasis ? 2 * angular + 1 : count;
    result.push_back({shell.atom_index, angular, primitive_begin, shell.primitives.size(), ao_begin,
                      public_count, cartesian_begin});
    primitive_begin += shell.primitives.size();
    ao_begin += public_count;
    cartesian_begin += count;
  }
  return result;
}
void host_admission() {
  const CudaDfNuclearShape shape{2, 4, 1, 1, 1, 1};
  const std::array<CudaDfNuclearShell, 1> orbital{{{0, 0, 0, 2, 0, 1, 0}}},
      auxiliary{{{1, 0, 2, 2, 0, 1, 0}}};
  std::size_t bytes{};
  check(cuda_df_nuclear_workspace(shape, orbital, auxiliary, {}, bytes));
  // Optional batch windows may fall back while a mandatory scalar arena fits.
  std::size_t minimum = 1, maximum = bytes;
  while (minimum < maximum) {
    CudaDfNuclearOptions options;
    options.max_workspace_bytes = minimum + (maximum - minimum) / 2;
    if (cuda_df_nuclear_workspace(shape, orbital, auxiliary, options, bytes) == cudaSuccess)
      maximum = options.max_workspace_bytes;
    else
      minimum = options.max_workspace_bytes + 1;
  }
  for (unsigned gate = 0; gate < 6; ++gate) {
    CudaDfNuclearOptions options;
    if (gate == 0) options.max_workspace_bytes = minimum - 1;
    if (gate == 1) options.max_groups = 1;
    if (gate == 2) options.max_component_evaluations = 1;
    if (gate == 3) options.max_projection_terms = 1;
    if (gate == 4) options.max_reduction_terms_bound = 1;
    if (gate == 5) options.radial_tile = 65;
    require(cuda_df_nuclear_workspace(shape, orbital, auxiliary, options, bytes) != cudaSuccess &&
                !bytes,
            "host resource bound ignored");
  }
  auto overflowing = shape;
  overflowing.nao = SIZE_MAX;
  require(cuda_df_nuclear_workspace(overflowing, orbital, auxiliary, {}, bytes) != cudaSuccess,
          "overflow admitted");
  auto malformed = orbital;
  malformed[0].angular = 4;
  require(cuda_df_nuclear_workspace(shape, malformed, auxiliary, {}, bytes) != cudaSuccess,
          "orbital g admitted");
  malformed = orbital;
  malformed[0].primitive_begin = 1;
  require(cuda_df_nuclear_workspace(shape, malformed, auxiliary, {}, bytes) != cudaSuccess,
          "noncontiguous topology admitted");
  CudaDfNuclearResponse empty;
  require(empty.values(nullptr, {}, nullptr) == cudaErrorInvalidResourceHandle &&
              empty.contract(nullptr, {}, {}, nullptr) == cudaErrorInvalidResourceHandle,
          "unprepared source admitted");
}
void frozen_sweep_host_admission() {
  constexpr std::size_t large = 4097, budget = 20ULL << 30;
  const CudaDfNuclearShell first{0, 0, 0, 3, 0, 1, 0}, last{large - 1, 0, 3, 3, 0, 1, 0};
  const std::array orbital{first}, auxiliary{last};
  CudaDfNuclearShape shape{large, 6, 1, 1, 1, 1};
  std::size_t bytes{};
  const auto plan = [&](const auto& left, const auto& right, std::size_t cap) {
    return dft::cuda_wb97mv_df_frozen_sweep_workspace(shape, left, right, cap, bytes);
  };
  check(plan(orbital, auxiliary, budget));
  const auto exact = bytes;
  require(exact > 0 && plan(orbital, auxiliary, exact) == cudaSuccess && bytes == exact,
          "exact sweep scratch was not admitted");
  require(plan(orbital, auxiliary, exact - 1) == cudaErrorNotSupported && !bytes,
          "insufficient sweep scratch was admitted");
  shape.atoms = std::numeric_limits<unsigned>::max();
  require(plan(orbital, auxiliary, budget) == cudaErrorNotSupported && !bytes,
          "unrepresentable fold key was admitted");
  shape = {large, 6, SIZE_MAX, 1, SIZE_MAX, 1};
  require(plan(orbital, auxiliary, budget) == cudaErrorNotSupported && !bytes,
          "unrepresentable dense output was admitted");
  shape.atoms = 2;
  std::vector<CudaDfNuclearShell> wide;
  wide.reserve(6000);
  for (std::size_t index = 0; index < large; ++index)
    wide.push_back({1, 0, 3 * (index + 1), 3, index, 1, index});
  shape = {2, 3 * (large + 1), 1, large, 1, large};
  check(plan(orbital, wide, budget));
  std::swap(shape.nao, shape.naux);
  std::swap(shape.cartesian_nao, shape.cartesian_naux);
  check(plan(wide, orbital, budget));
  require(plan(wide, orbital, exact) == cudaErrorNotSupported && !bytes,
          "wide orbital jet records exceeded their budget");
  require(plan(wide, wide, budget) == cudaErrorNotSupported && !bytes,
          "oversized three-center sweep was admitted");
  auto p_shells = wide;
  for (auto& shell : p_shells) {
    shell.angular = 1;
    shell.ao_count = 3;
    shell.ao_begin *= 3;
    shell.cartesian_begin *= 3;
  }
  shape.nao = shape.cartesian_nao = 3 * large;
  require(plan(p_shells, orbital, SIZE_MAX) == cudaErrorNotSupported && !bytes,
          "unrepresentable generated pair fields were admitted");
  wide.resize(6000, first);
  shape.naux = shape.cartesian_naux = wide.size();
  require(plan(orbital, wide, budget) == cudaErrorNotSupported && !bytes,
          "oversized metric sweep was admitted");
}

void qualify_large_frozen_sweep(Storage& storage, scf::CudaDfReadonlyBasis basis,
                                std::vector<CudaDfNuclearShell> orbital,
                                std::vector<CudaDfNuclearShell> auxiliary, const double* density,
                                const double* charge, int* status,
                                const std::vector<double>& hessian, const std::vector<double>& fock,
                                const std::vector<double>& rhs) {
  const auto original_atoms = basis.atoms;
  const auto original_coordinates = 3 * original_atoms;
  basis.atoms = 4097;
  const auto coordinates = 3 * basis.atoms;
  const auto panel = basis.nao * basis.nao;
  const auto relabel = [&](std::size_t atom) {
    return atom + 1 == original_atoms ? basis.atoms - 1 : atom;
  };
  auto* positions = storage.allocate(coordinates);
  check(cudaMemsetAsync(positions, 0, coordinates * sizeof(double), storage.stream));
  for (std::size_t atom = 0; atom < original_atoms; ++atom)
    check(cudaMemcpyAsync(positions + 3 * relabel(atom), basis.positions + 3 * atom,
                          3 * sizeof(double), cudaMemcpyDeviceToDevice, storage.stream));
  // This is a private-leaf fixture, not a replacement for live-basis authentication.
  basis.positions = positions;
  for (auto& shell : orbital) shell.atom = relabel(shell.atom);
  for (auto& shell : auxiliary) shell.atom = relabel(shell.atom);
  const dft::CudaDfFrozenTables output{storage.allocate(coordinates * coordinates),
                                       storage.allocate(panel * coordinates),
                                       storage.allocate(basis.naux * coordinates)};
  const CudaDfNuclearShape shape{basis.atoms, basis.primitives,    basis.nao,
                                 basis.naux,  basis.cartesian_nao, basis.cartesian_naux};
  std::size_t bytes{};
  check(dft::cuda_wb97mv_df_frozen_sweep_workspace(shape, orbital, auxiliary, 96ULL << 20, bytes));
  check(dft::cuda_wb97mv_df_frozen_sweep(basis, orbital, auxiliary, density, charge, output, bytes,
                                         status, storage.stream));
  int device_status{};
  check(cudaMemcpy(&device_status, status, sizeof(int), cudaMemcpyDeviceToHost));
  require(!device_status, "wide fitted source audit rejected");
  const auto compare = [](double actual, double expected) {
    require(std::abs(actual - expected) <= 4e-11, "wide fitted source relabel changed the result");
  };
  const auto mapped = [&](std::size_t index) { return 3 * relabel(index / 3) + index % 3; };
  for (std::size_t column = 0; column < original_coordinates; ++column) {
    const auto target = mapped(column);
    const auto wide_hessian = download(output.hessian + target * coordinates, coordinates);
    const auto wide_fock = download(output.explicit_fock + target * panel, panel);
    const auto wide_rhs = download(output.auxiliary_rhs + target * basis.naux, basis.naux);
    for (std::size_t row = 0; row < original_coordinates; ++row)
      compare(wide_hessian[mapped(row)], hessian[column * original_coordinates + row]);
    compare(wide_hessian[coordinates / 2], 0.0);
    for (std::size_t row = 0; row < panel; ++row)
      compare(wide_fock[row], fock[column * panel + row]);
    for (std::size_t row = 0; row < basis.naux; ++row)
      compare(wide_rhs[row], rhs[column * basis.naux + row]);
  }
}

void qualify_frozen_sweep(Storage& storage, const scf::CudaDfReadonlyBasis& basis,
                          const std::vector<CudaDfNuclearShell>& orbital,
                          const std::vector<CudaDfNuclearShell>& auxiliary,
                          CudaDfNuclearResponse& response, bool large_sweep) {
  const auto nao = basis.nao, naux = basis.naux, coordinates = 3 * basis.atoms;
  const auto panel = nao * nao, raw = panel * naux, metric = naux * naux;
  std::vector<double> density(panel), charge(naux), pair_weights(raw), metric_weights(metric);
  for (std::size_t aux = 0; aux < naux; ++aux)
    charge[aux] = 0.2 * std::cos(static_cast<double>(aux + 1));
  for (std::size_t pair = 0; pair < panel; ++pair) {
    density[pair] = 0.15 * std::cos(static_cast<double>(pair % nao + pair / nao + 1));
    for (std::size_t aux = 0; aux < naux; ++aux)
      pair_weights[pair * naux + aux] = density[pair] * charge[aux];
  }
  for (std::size_t index = 0; index < metric; ++index)
    metric_weights[index] = -0.5 * charge[index / naux] * charge[index % naux];
  const auto* device_density = storage.upload(density);
  const auto* device_charge = storage.upload(charge);
  const auto* device_pair_weights = storage.upload(pair_weights);
  const auto* device_metric_weights = storage.upload(metric_weights);
  auto* zero_weights = storage.allocate(raw + metric);
  check(cudaMemsetAsync(zero_weights, 0, (raw + metric) * sizeof(double), storage.stream));
  auto* status = reinterpret_cast<int*>(storage.allocate(1));
  check(cudaMemsetAsync(status, 0, sizeof(int), storage.stream));
  const dft::CudaDfFrozenTables output{storage.allocate(coordinates * coordinates),
                                       storage.allocate(panel * coordinates),
                                       storage.allocate(naux * coordinates)};
  storage.set(output.hessian, 7);
  const auto sweep = [&](std::size_t bytes) {
    return dft::cuda_wb97mv_df_frozen_sweep(basis, orbital, auxiliary, device_density,
                                            device_charge, output, bytes, status, storage.stream);
  };
  require(sweep(0) == cudaErrorNotSupported && download(output.hessian, 1).front() == 7,
          "unadmitted dense sweep touched caller storage");
  require(sweep(96ULL << 20) == cudaSuccess, "supported contracted sweep was not admitted");
  int device_status{};
  check(cudaMemcpy(&device_status, status, sizeof(int), cudaMemcpyDeviceToHost));
  require(!device_status, "contracted frozen source audit rejected");
  const auto hessian = download(output.hessian, coordinates * coordinates);
  const auto fock = download(output.explicit_fock, panel * coordinates);
  const auto rhs = download(output.auxiliary_rhs, naux * coordinates);
  auto* direction = storage.allocate(coordinates);
  auto* derivatives = storage.allocate(raw + metric);
  auto* column_gradient = storage.allocate(2 * coordinates);
  const auto same = [](double actual, double expected, const char* detail) {
    require(std::abs(actual - expected) <= 4e-11, detail);
  };
  std::vector<double> unit(coordinates);
  for (std::size_t column = 0; column < coordinates; ++column) {
    unit[column] = 1;
    check(cudaMemcpy(direction, unit.data(), coordinates * sizeof(double), cudaMemcpyHostToDevice));
    unit[column] = 0;
    check(response.values(direction, {nullptr, nullptr, derivatives, derivatives + raw},
                          storage.stream));
    check(response.contract(
        direction, {device_pair_weights, device_metric_weights, zero_weights, zero_weights + raw},
        {column_gradient, column_gradient + coordinates}, storage.stream));
    const auto motion = download(derivatives, raw + metric);
    const auto frozen = download(column_gradient + coordinates, coordinates);
    for (std::size_t row = 0; row < coordinates; ++row)
      same(hessian[column * coordinates + row], frozen[row], "mixed fitted source mismatch");
    for (std::size_t pair = 0; pair < panel; ++pair) {
      double expected{};
      for (std::size_t aux = 0; aux < naux; ++aux)
        expected += motion[pair * naux + aux] * charge[aux];
      same(fock[column * panel + pair], expected, "explicit fitted Fock source mismatch");
    }
    for (std::size_t aux = 0; aux < naux; ++aux) {
      double expected{};
      for (std::size_t pair = 0; pair < panel; ++pair)
        expected += motion[pair * naux + aux] * density[pair];
      for (std::size_t other = 0; other < naux; ++other)
        expected -= motion[raw + other * naux + aux] * charge[other];
      same(rhs[column * naux + aux], expected, "auxiliary response RHS mismatch");
    }
  }
  if (large_sweep)
    qualify_large_frozen_sweep(storage, basis, orbital, auxiliary, device_density, device_charge,
                               status, hessian, fock, rhs);
}
void run(const char* source, const char* result, bool retain_tape, bool batch_sp,
         bool contracted_sweep, bool large_sweep) {
  std::ifstream file(source, std::ios::binary);
  const auto header = read<std::uint64_t>(file, 8);
  const std::uint64_t shell_limit = batch_sp ? 32 : 8;
  constexpr std::uint64_t position_limit = (1ULL << 24) / 3;
  require(header[0] >= 2 && header[0] <= position_limit && header[1] > 0 &&
              header[1] <= shell_limit && header[2] > 0 && header[2] <= shell_limit &&
              header[3] <= 1 && header[4] <= 1 && header[6] <= 5 && header[7] <= 2,
          "invalid fixture metadata");
  core::System orbital, auxiliary;
  const double omega = header[7] == 2 ? read<double>(file, 1)[0] : header[7] ? 0.3 : 0;
  const auto positions = read<double>(file, 3 * header[0]);
  for (std::size_t atom = 0; atom < header[0]; ++atom)
    orbital.atoms.push_back(
        {1, {positions[3 * atom], positions[3 * atom + 1], positions[3 * atom + 2]}});
  orbital.multiplicity = header[0] % 2 ? 2 : 1;
  auxiliary = orbital;
  orbital.basis_representation = header[3] ? core::kSphericalBasis : core::kCartesianBasis;
  auxiliary.basis_representation = header[4] ? core::kSphericalBasis : core::kCartesianBasis;
  for (unsigned kind = 0; kind < 2; ++kind) {
    auto& system = kind ? auxiliary : orbital;
    for (std::size_t index = 0; index < header[1 + kind]; ++index) {
      const auto metadata = read<std::uint64_t>(file, 3);
      require(metadata[0] < header[0] &&
                  metadata[1] <= (batch_sp ? 1
                                  : kind   ? 4
                                           : 3) &&
                  metadata[2] > 0 && metadata[2] <= 8,
              "invalid shell");
      const auto radial = read<double>(file, 2 * metadata[2]);
      core::Shell shell{static_cast<unsigned>(metadata[0]), static_cast<unsigned>(metadata[1]), {}};
      for (std::size_t primitive = 0; primitive < metadata[2]; ++primitive)
        shell.primitives.push_back({radial[2 * primitive], radial[2 * primitive + 1]});
      system.shells.push_back(std::move(shell));
    }
  }
  std::string detail;
  require(molecule::validate_and_normalize(orbital, detail) == GENERATIVEQC_STATUS_SUCCESS &&
              molecule::validate_and_normalize(auxiliary, detail) == GENERATIVEQC_STATUS_SUCCESS,
          detail.c_str());
  Storage storage;
  Owner owner;
  int device{-1};
  check(cudaGetDevice(&device));
  std::vector<double> source_metric;
  std::size_t nao{}, naux{};
  scf::cuda_execution::CudaDfSourcePolicy policy;
  const bool resolved = scf::cuda_execution::resolve_cuda_df_source_policy(policy, detail);
  require(resolved, detail.c_str());
  policy.range_omega = omega;
  require(scf::create_cuda_density_fitting_integral_source(
              device, {orbital}, {auxiliary}, &owner.source, source_metric, nao, naux, detail,
              &policy) == GENERATIVEQC_STATUS_SUCCESS,
          detail.c_str());
  owner.basis = scf::cuda_density_fitting_readonly_basis(owner.source);
  require(static_cast<bool>(owner.basis), "no actual readonly DF basis");
  const auto& basis = owner.basis;
  const CudaDfNuclearShape shape{basis.atoms, basis.primitives,    nao,
                                 naux,        basis.cartesian_nao, basis.cartesian_naux};
  std::size_t primitive_begin{};
  auto orbital_shells = topology(orbital, primitive_begin),
       auxiliary_shells = topology(auxiliary, primitive_begin);
  const auto raw_count = nao * nao * naux, metric_count = naux * naux;
  auto* direction = storage.upload(read<double>(file, 3 * shape.atoms));
  auto* weight_storage = storage.upload(read<double>(file, 2 * (raw_count + metric_count)));
  const CudaDfNuclearWeights weights{weight_storage, weight_storage + raw_count,
                                     weight_storage + raw_count + metric_count,
                                     weight_storage + 2 * raw_count + metric_count};
  CudaDfNuclearOptions options;
  options.radial_tile = header[5];
  options.range_omega = header[6] == 5 ? 0.3 : policy.range_omega;
  options.retain_directional_source = batch_sp;
  options.batch_cartesian_sp = batch_sp;
  std::size_t bytes{};
  check(cuda_df_nuclear_workspace(shape, orbital_shells, auxiliary_shells, options, bytes));
  auto* arena = storage.allocate((bytes + sizeof(double) - 1) / sizeof(double));
  CudaDfNuclearReference reference{owner.basis, storage.stream, Owner::authenticate, &owner};
  if (header[6] == 1) --bytes;
  if (header[6] == 2)
    reference.basis.exponents = reinterpret_cast<const double*>(
        reinterpret_cast<const char*>(reference.basis.exponents) + 1);
  if (header[6] == 3) orbital_shells[0].atom = (orbital_shells[0].atom + 1) % shape.atoms;
  if (header[6] == 4) ++reference.basis.orbital_shells;
  CudaDfNuclearResponse response;
  const auto prepared =
      response.prepare(shape, orbital_shells, auxiliary_shells, options, reference, arena, bytes);
  if (header[6]) {
    require(prepared != cudaSuccess, "malformed source admitted");
    std::cout << "{\"prepare_rejected\":true}\n";
    return;
  }
  check(prepared);
  if (retain_tape && !batch_sp) {
    const auto tape_bytes = response.directional_source_workspace();
    require(tape_bytes != 0, "all-s direction tape unavailable after streamed prepare");
    auto* tape = storage.allocate((tape_bytes + sizeof(double) - 1) / sizeof(double));
    require(response.bind_directional_source(tape, tape_bytes - 1) == cudaErrorInvalidValue,
            "undersized direction tape was admitted");
    check(response.bind_directional_source(tape, tape_bytes));
    require(response.work().workspace_bytes == bytes + tape_bytes,
            "separate direction tape missing from workspace receipt");
  }
  if (contracted_sweep)
    qualify_frozen_sweep(storage, basis, orbital_shells, auxiliary_shells, response, large_sweep);
  auto* value_storage = storage.allocate(2 * (raw_count + metric_count));
  auto* vector_storage = storage.allocate(6 * shape.atoms);
  const CudaDfNuclearValues values{value_storage, value_storage + raw_count,
                                   value_storage + raw_count + metric_count,
                                   value_storage + 2 * raw_count + metric_count};
  const CudaDfNuclearVectors vectors{vector_storage, vector_storage + 3 * shape.atoms};
  check(response.values(direction, values, storage.stream));
  check(response.contract(direction, weights, vectors, storage.stream));
  const auto expected_values = download(value_storage, 2 * (raw_count + metric_count));
  const auto expected_vectors = download(vector_storage, 6 * shape.atoms);
  check(response.values(direction, values, storage.stream));
  check(response.contract(direction, weights, vectors, storage.stream));
  const auto preserved = [&] {
    require(download(value_storage, expected_values.size()) == expected_values &&
                download(vector_storage, expected_vectors.size()) == expected_vectors,
            "replay or rejected pass changed published outputs");
  };
  preserved();
  if (retain_tape) {
    const auto original_motion = download(direction, 3 * shape.atoms);
    auto different_motion = original_motion;
    different_motion.front() += 0.125;
    check(response.values(direction, values, storage.stream));
    check(cudaMemcpy(direction, different_motion.data(), different_motion.size() * sizeof(double),
                     cudaMemcpyHostToDevice));
    check(response.contract(direction, weights, vectors, storage.stream));
    const auto without_matching_tape = download(vector_storage, expected_vectors.size());
    check(response.contract(direction, weights, vectors, storage.stream));
    require(download(vector_storage, expected_vectors.size()) == without_matching_tape,
            "contract reused a tape after overwriting the device direction");
    // Move different atoms in successive values passes. The latter pass must
    // not confuse a prior moving group's second jet with its fixed first jet.
    for (std::size_t coordinate : {std::size_t{0}, original_motion.size() - 1}) {
      std::vector<double> unit_motion(original_motion.size());
      unit_motion[coordinate] = 1;
      check(cudaMemcpy(direction, unit_motion.data(), unit_motion.size() * sizeof(double),
                       cudaMemcpyHostToDevice));
      const auto before = response.work();
      check(response.values(direction, values, storage.stream));
      const auto directional_count = raw_count + metric_count;
      const auto full_direction = download(values.direction_three_center, directional_count);
      check(response.contract(direction, weights, vectors, storage.stream));
      const auto after = response.work();
      require(after.component_evaluations - before.component_evaluations <
                  before.component_evaluations_per_pass,
              "resident replay did not avoid a full primitive pass");
      const auto replayed = download(vector_storage, expected_vectors.size());
      check(response.values(
          direction, {nullptr, nullptr, values.direction_three_center, values.direction_metric},
          storage.stream));
      require(download(values.direction_three_center, directional_count) == full_direction,
              "omitting the stationary panels changed their directional derivatives");
      check(response.contract(direction, weights, vectors, storage.stream));
      require(download(vector_storage, expected_vectors.size()) == replayed,
              "JVP-only publication did not retain the matching contraction tape");
      check(response.contract(direction, weights, vectors, storage.stream));
      const auto streamed = download(vector_storage, expected_vectors.size());
      for (std::size_t index = 0; index < streamed.size(); ++index)
        require(std::abs(replayed[index] - streamed[index]) <= 2e-11,
                "cross-column source reuse changed the contraction");
    }
    check(cudaMemcpy(direction, original_motion.data(), original_motion.size() * sizeof(double),
                     cudaMemcpyHostToDevice));
    check(response.values(direction, values, storage.stream));
    check(response.contract(direction, weights, vectors, storage.stream));
    preserved();
  }
  if (batch_sp) {
    const auto coordinates = 3 * shape.atoms;
    const auto original_motion = download(direction, coordinates);
    auto* zero = storage.allocate(raw_count + metric_count);
    check(cudaMemsetAsync(zero, 0, (raw_count + metric_count) * sizeof(double), storage.stream));
    auto* comparison = storage.allocate(3 * coordinates);
    const CudaDfNuclearWeights fixed{weights.three_center, weights.metric, zero, zero + raw_count};
    const CudaDfNuclearVectors expanded{comparison, comparison + coordinates};
    auto* compact = comparison + 2 * coordinates;
    for (const auto coordinate : {std::size_t{0}, coordinates - 1, coordinates}) {
      auto motion = original_motion;
      if (coordinate < coordinates) {
        std::fill(motion.begin(), motion.end(), 0);
        motion[coordinate] = 1;
      }
      check(cudaMemcpy(direction, motion.data(), coordinates * sizeof(double),
                       cudaMemcpyHostToDevice));
      check(response.contract(direction, fixed, expanded, storage.stream));
      check(response.values(
          direction, {nullptr, nullptr, values.direction_three_center, values.direction_metric},
          storage.stream));
      check(response.contract_fixed_weights(direction, fixed.three_center, fixed.metric, compact,
                                            storage.stream));
      const auto expected = download(expanded.hvp, coordinates);
      const auto actual = download(compact, coordinates);
      for (std::size_t index = 0; index < coordinates; ++index)
        require(std::abs(expected[index] - actual[index]) <= 2e-11,
                "fixed-weight replay changed mixed source curvature");
    }
    check(cudaMemcpy(direction, original_motion.data(), coordinates * sizeof(double),
                     cudaMemcpyHostToDevice));
    check(response.values(direction, values, storage.stream));
    preserved();
  }
  const auto successful = response.work();
  auto alias = values;
  alias.metric = alias.three_center;
  require(response.values(direction, alias, storage.stream) != cudaSuccess,
          "aliased value outputs admitted");
  alias = values;
  // Value evaluation does not read weights: use a real immutable basis alias.
  alias.three_center = const_cast<double*>(basis.exponents);
  require(response.values(direction, alias, storage.stream) != cudaSuccess,
          "immutable basis output alias admitted");
  alias.three_center = arena;
  require(response.values(direction, alias, storage.stream) != cudaSuccess,
          "arena output alias admitted");
  require(response.contract(direction, weights, {weight_storage, vectors.hvp}, storage.stream) !=
              cudaSuccess,
          "weight/output alias admitted");
  require(response.values(nullptr, values, storage.stream) != cudaSuccess &&
              response.contract(arena, weights, vectors, storage.stream) != cudaSuccess,
          "null or arena direction admitted");
  const auto saved_direction = download(direction, 1)[0];
  storage.set(direction, std::numeric_limits<double>::quiet_NaN());
  require(response.values(direction, values, storage.stream) != cudaSuccess &&
              response.contract(direction, weights, vectors, storage.stream) != cudaSuccess,
          "nonfinite direction admitted");
  storage.set(direction, saved_direction);
  const std::array<const double*, 4> panels{weights.three_center, weights.metric,
                                            weights.direction_three_center,
                                            weights.direction_metric};
  for (unsigned index = 0; index < panels.size(); ++index) {
    auto* pointer = const_cast<double*>(panels[index]);
    const auto extent = index % 2 == 0 ? nao : naux;
    const auto offset = extent > 1 ? (index % 2 == 0 ? naux : 1) : 0;
    const auto saved = download(pointer, offset + 1);
    storage.set(pointer, std::numeric_limits<double>::infinity());
    require(response.contract(direction, weights, vectors, storage.stream) != cudaSuccess,
            "nonfinite weight admitted");
    storage.set(pointer, saved[0]);
    if ((index % 2 == 0 ? nao : naux) > 1) {
      storage.set(pointer + offset, saved[offset] + 1);
      require(response.contract(direction, weights, vectors, storage.stream) != cudaSuccess,
              "nonsymmetric weight admitted");
      storage.set(pointer + offset, saved[offset]);
    }
  }
  cudaStream_t other{};
  check(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking));
  require(response.values(direction, values, other) != cudaSuccess &&
              response.contract(direction, weights, vectors, other) != cudaSuccess,
          "foreign stream admitted");
  check(cudaStreamDestroy(other));
  check(cudaStreamBeginCapture(storage.stream, cudaStreamCaptureModeThreadLocal));
  require(response.values(direction, values, storage.stream) == cudaErrorStreamCaptureUnsupported &&
              response.contract(direction, weights, vectors, storage.stream) ==
                  cudaErrorStreamCaptureUnsupported,
          "capture admitted");
  cudaGraph_t graph{};
  check(cudaStreamEndCapture(storage.stream, &graph));
  check(cudaGraphDestroy(graph));
  owner.remaining = 1;
  require(response.values(direction, values, storage.stream) == cudaErrorInvalidResourceHandle,
          "late value revocation admitted");
  owner.remaining = 1;
  require(response.contract(direction, weights, vectors, storage.stream) ==
              cudaErrorInvalidResourceHandle,
          "late contraction revocation admitted");
  require(response.values(direction, values, storage.stream) == cudaErrorInvalidResourceHandle &&
              response.contract(direction, weights, vectors, storage.stream) ==
                  cudaErrorInvalidResourceHandle,
          "stale owner admitted");
  preserved();
  const auto work = response.work();
  require(work.value_passes == successful.value_passes &&
              work.contraction_passes == successful.contraction_passes,
          "failed pass reported completed");
  std::ofstream output(result, std::ios::binary);
  output.write(reinterpret_cast<const char*>(expected_values.data()),
               expected_values.size() * sizeof(double));
  output.write(reinterpret_cast<const char*>(expected_vectors.data()),
               expected_vectors.size() * sizeof(double));
  std::cout << "{\"lifecycle\":true,\"workspace_bytes\":" << work.workspace_bytes
            << ",\"groups\":" << work.groups
            << ",\"records_per_pass\":" << work.radial_records_per_pass
            << ",\"components_per_pass\":" << work.component_evaluations_per_pass
            << ",\"projection_terms_bound\":" << work.projection_terms_bound_per_pass
            << ",\"reduction_terms_bound\":" << work.reduction_terms_bound_per_pass
            << ",\"submitted_records\":" << work.radial_records
            << ",\"submitted_components\":" << work.component_evaluations << "}\n";
}
}  // namespace
int main(int argc, char** argv) {
  try {
    host_admission();
    if (argc == 2 && std::string(argv[1]) == "--host-only") {
      frozen_sweep_host_admission();
      return 0;
    }
    const auto mode = argc == 4 ? std::string(argv[3]) : "";
    require(argc == 3 || mode == "--retain-tape" || mode == "--batch-sp" ||
                mode == "--contracted-sweep" || mode == "--contracted-sweep-large",
            "usage: probe fixture.bin result.bin [--retain-tape|--batch-sp|--contracted-sweep|"
            "--contracted-sweep-large]"
            " | --host-only");
    run(argv[1], argv[2], mode == "--retain-tape" || mode == "--batch-sp", mode == "--batch-sp",
        mode == "--contracted-sweep" || mode == "--contracted-sweep-large",
        mode == "--contracted-sweep-large");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
