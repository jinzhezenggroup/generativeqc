#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "d4_eeq_oracle_fixtures.hpp"
#include "dft/dispersion/d4_eeq_response.hpp"
#include "dft/dispersion/d4_second_order.hpp"

using namespace d4_eeq_tests;

namespace {
bool near(double a, double b, double tolerance) { return std::fabs(a - b) <= tolerance; }

void checked(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

template <class T>
struct Buffer {
  T* ptr = nullptr;
  std::size_t count = 0;
  explicit Buffer(std::size_t n) : count(n) {
    checked(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
  }
  ~Buffer() {
    if (ptr) cudaFree(ptr);
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void upload(const T* data, std::size_t n) {
    if (n > count) throw std::runtime_error("oversize upload");
    if (n) checked(cudaMemcpy(ptr, data, n * sizeof(T), cudaMemcpyHostToDevice));
  }
  void download(T* data, std::size_t n) {
    if (n > count) throw std::runtime_error("oversize download");
    if (n) checked(cudaMemcpy(data, ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

__global__ void complete_kernel(int n, const std::int32_t* z, const double* xyz, double charge,
                                D4Parameters p, D4EEQProfile profile, D4Tables d4_tables,
                                EEQTables eeq_tables, double* workspace, double* energy,
                                double* gradient, double* charges, D4Status* status) {
  *status = evaluate_complete_d4_eeq_with_tables(
      n, z, xyz, charge, p, profile, d4_tables, eeq_tables, workspace,
      complete_d4_eeq_workspace_elements(n), energy, gradient, charges);
}

struct QuadraticChargeSeeds {
  int atoms;
  __host__ __device__ D4Status operator()(const double* charge, const double* response,
                                          double* cotangent, double* tangent) const {
    for (int atom = 0; atom < atoms; ++atom) {
      const double weight = 1 + 0.25 * atom;
      cotangent[atom] = weight * charge[atom];
      tangent[atom] = weight * response[atom];
    }
    return D4Status::success;
  }
};

__global__ void pullback_kernel(int atoms, const std::int32_t* numbers, const double* xyz,
                                double charge, EEQTables tables, const double* direction,
                                double* scratch, double* gradient, double* action,
                                D4Status* status) {
  *status = eeq_directional_pullback(atoms, numbers, xyz, charge, tables, direction, scratch,
                                     eeq_direction_workspace_elements(atoms),
                                     QuadraticChargeSeeds{atoms}, gradient, action);
}

__global__ void d4_hessian_kernel(int atoms, const std::int32_t* numbers, const double* xyz,
                                  const double* direction, double charge, D4Parameters parameters,
                                  D4Tables tables, EEQTables eeq_tables, double* scratch,
                                  std::size_t scratch_count, double* gradient, double* action,
                                  D4Status* status) {
  *status = d4_eeq_direction(atoms, numbers, xyz, direction, charge, parameters, tables, eeq_tables,
                             scratch, scratch_count, gradient, action);
}

__global__ void ragged_kernel(const std::int32_t* z, const double* xyz, const double* total_charge,
                              const D4Parameters* parameters, const D4EEQProfile* profiles,
                              D4Tables standard_tables, D4Tables r2scan_tables,
                              EEQTables eeq_tables, double* workspace, std::size_t workspace_stride,
                              double* energy, double* gradient, double* charges, D4Status* status) {
  constexpr int offsets[] = {0, 3, 7, 12};
  const int row = blockIdx.x;
  const int begin = offsets[row];
  const int n = offsets[row + 1] - begin;
  const auto profile = profiles[row];
  const auto tables = profile == D4EEQProfile::r2scan3c ? r2scan_tables : standard_tables;
  status[row] = evaluate_complete_d4_eeq_with_tables(
      n, z + begin, xyz + 3 * begin, total_charge[row], parameters[row], profile, tables,
      eeq_tables, workspace + row * workspace_stride, workspace_stride, energy + 2 * row,
      gradient + 3 * begin, charges + begin);
}

struct GpuEval {
  static constexpr std::size_t c6_count = kD4PackedReferenceC6Count;
  Buffer<data::D4ElementData> elements{kD4TableElementCount};
  Buffer<data::D4ReferenceData> references{kD4TableReferenceCount};
  Buffer<D4EEQChargeElementData> charge_elements{kD4TableElementCount};
  Buffer<double> c6_standard{c6_count};
  Buffer<double> c6_r2scan{c6_count};
  Buffer<std::int32_t> z{kMaxAtoms};
  Buffer<double> xyz{3 * kMaxAtoms};
  Buffer<double> workspace{complete_d4_eeq_workspace_elements(kMaxAtoms)};
  Buffer<double> energy{6};
  Buffer<double> gradient{3 * 12};
  Buffer<double> charges{12};
  Buffer<D4Status> status{3};

  GpuEval() {
    const auto eeq_tables = eeq2019_host_tables();
    const auto standard_tables = eeq_d4_host_tables(D4EEQProfile::standard);
    const auto r2scan_tables = eeq_d4_host_tables(D4EEQProfile::r2scan3c);
    elements.upload(standard_tables.elements, elements.count);
    references.upload(standard_tables.references, references.count);
    charge_elements.upload(eeq_tables.charge_elements, charge_elements.count);
    c6_standard.upload(standard_tables.reference_c6, c6_standard.count);
    c6_r2scan.upload(r2scan_tables.reference_c6, c6_r2scan.count);
  }

  EEQTables eeq_tables() const { return {elements.ptr, charge_elements.ptr, kD4TableElementCount}; }
  D4Tables d4_tables(D4EEQProfile profile) const {
    return {D4ReferenceModel::eeq,
            elements.ptr,
            references.ptr,
            profile == D4EEQProfile::r2scan3c ? c6_r2scan.ptr : c6_standard.ptr,
            kD4TableElementCount,
            kD4TableReferenceCount,
            c6_count,
            profile == D4EEQProfile::r2scan3c ? 2.0 : 3.0,
            profile == D4EEQProfile::r2scan3c ? 1.0 : 2.0};
  }

  int directional_cases() {
    Buffer<double> direction_device(3 * kMaxAtoms), action_device(3 * kMaxAtoms);
    for (const auto& fixture : kEEQOracleFixtures) {
      const auto count = 3 * fixture.atoms;
      std::vector<double> direction(count), actual_gradient(count), actual_action(count),
          reference_gradient(count), reference_action(count);
      for (int coordinate = 0; coordinate < count; ++coordinate)
        direction[coordinate] = 0.3 * std::sin(0.23 + 0.65 * coordinate);
      std::vector<double> scratch(eeq_direction_workspace_elements(fixture.atoms));
      if (eeq_directional_pullback(fixture.atoms, fixture.z.data(), fixture.xyz.data(),
                                   fixture.total_charge, eeq2019_host_tables(), direction.data(),
                                   scratch.data(), scratch.size(),
                                   QuadraticChargeSeeds{fixture.atoms}, reference_gradient.data(),
                                   reference_action.data()) != D4Status::success)
        return 11;
      z.upload(fixture.z.data(), fixture.atoms);
      xyz.upload(fixture.xyz.data(), count);
      direction_device.upload(direction.data(), count);
      pullback_kernel<<<1, 1>>>(fixture.atoms, z.ptr, xyz.ptr, fixture.total_charge, eeq_tables(),
                                direction_device.ptr, workspace.ptr, gradient.ptr,
                                action_device.ptr, status.ptr);
      checked(cudaGetLastError());
      D4Status result{};
      status.download(&result, 1);
      if (result != D4Status::success) return 12;
      gradient.download(actual_gradient.data(), count);
      action_device.download(actual_action.data(), count);
      for (int coordinate = 0; coordinate < count; ++coordinate)
        if (!near(actual_gradient[coordinate], reference_gradient[coordinate], 2e-12) ||
            !near(actual_action[coordinate], reference_action[coordinate], 2e-12))
          return 13;
    }
    std::puts("CUDA EEQ directional charge pullback tests passed");
    return 0;
  }

  int complete_hessian_cases() {
    Buffer<double> direction_device(3 * kMaxAtoms), action_device(3 * kMaxAtoms);
    Buffer<double> scratch_device(d4_eeq_direction_workspace_elements(kMaxAtoms));
    for (const auto& fixture : kEEQOracleFixtures) {
      const auto coordinates = 3 * fixture.atoms;
      std::vector<double> direction(coordinates), actual_gradient(coordinates),
          actual_action(coordinates), reference_gradient(coordinates),
          reference_action(coordinates);
      for (int coordinate = 0; coordinate < coordinates; ++coordinate)
        direction[coordinate] = 0.37 * std::sin(0.13 + 0.71 * coordinate);
      std::vector<double> scratch(d4_eeq_direction_workspace_elements(fixture.atoms));
      if (d4_eeq_direction(fixture.atoms, fixture.z.data(), fixture.xyz.data(), direction.data(),
                           fixture.total_charge, fixture.parameters,
                           eeq_d4_host_tables(fixture.profile), eeq2019_host_tables(),
                           scratch.data(), scratch.size(), reference_gradient.data(),
                           reference_action.data()) != D4Status::success)
        return 14;
      z.upload(fixture.z.data(), fixture.atoms);
      xyz.upload(fixture.xyz.data(), coordinates);
      direction_device.upload(direction.data(), coordinates);
      d4_hessian_kernel<<<1, 1>>>(fixture.atoms, z.ptr, xyz.ptr, direction_device.ptr,
                                  fixture.total_charge, fixture.parameters,
                                  d4_tables(fixture.profile), eeq_tables(), scratch_device.ptr,
                                  scratch.size(), gradient.ptr, action_device.ptr, status.ptr);
      checked(cudaGetLastError());
      D4Status result{};
      status.download(&result, 1);
      if (result != D4Status::success) return 15;
      gradient.download(actual_gradient.data(), coordinates);
      action_device.download(actual_action.data(), coordinates);
      for (int coordinate = 0; coordinate < coordinates; ++coordinate)
        if (!near(actual_gradient[coordinate], fixture.gradient[coordinate], 2e-12) ||
            !near(actual_action[coordinate], reference_action[coordinate], 2e-12))
          return 16;
    }
    std::puts("CUDA complete D4-BJ/ATM/EEQ Hessian action tests passed");
    return 0;
  }

  int large_hessian_case() {
    const auto& water = kEEQOracleFixtures.front();
    const auto& pbe = kEEQOracleFixtures[1];
    constexpr int count = 258, coordinates = 3 * count;
    std::vector<std::int32_t> numbers(count);
    std::vector<double> xyz(coordinates), direction(coordinates);
    for (int copy = 0; copy < count / water.atoms; ++copy) {
      const double shift[]{73.17 * (copy % 6), 75.21 * ((copy / 6) % 5), 78.43 * (copy / 30)};
      for (int atom = 0; atom < water.atoms; ++atom) {
        const int index = copy * water.atoms + atom;
        numbers[index] = water.z[atom];
        for (int axis = 0; axis < 3; ++axis) {
          const int coordinate = 3 * index + axis;
          xyz[coordinate] = shift[axis] + water.xyz[3 * atom + axis];
          direction[coordinate] = 0.37 * std::sin(0.13 + 0.71 * coordinate);
        }
      }
    }
    const auto capacity = d4_eeq_direction_workspace_elements(count);
    if (!capacity) return 20;
    std::vector<double> cpu_gradient(coordinates), cpu_action(coordinates), scratch(capacity);
    if (d4_eeq_direction(count, numbers.data(), xyz.data(), direction.data(), 0.0, pbe.parameters,
                         eeq_d4_host_tables(pbe.profile), eeq2019_host_tables(), scratch.data(),
                         capacity, cpu_gradient.data(), cpu_action.data()) != D4Status::success)
      return 21;
    Buffer<std::int32_t> numbers_device(count);
    Buffer<double> xyz_device(coordinates), direction_device(coordinates), scratch_device(capacity),
        gradient_device(coordinates), action_device(coordinates);
    numbers_device.upload(numbers.data(), count);
    xyz_device.upload(xyz.data(), coordinates);
    direction_device.upload(direction.data(), coordinates);
    const auto run = [&](std::size_t elements) {
      d4_hessian_kernel<<<1, 1>>>(count, numbers_device.ptr, xyz_device.ptr, direction_device.ptr,
                                  0.0, pbe.parameters, d4_tables(pbe.profile), eeq_tables(),
                                  scratch_device.ptr, elements, gradient_device.ptr,
                                  action_device.ptr, status.ptr);
      checked(cudaGetLastError());
      D4Status result{};
      status.download(&result, 1);
      return result;
    };
    std::vector<double> gpu_gradient(coordinates, 17.0), gpu_action(coordinates, 19.0);
    gradient_device.upload(gpu_gradient.data(), coordinates);
    action_device.upload(gpu_action.data(), coordinates);
    if (run(capacity - 1) != D4Status::invalid_argument) return 22;
    gradient_device.download(gpu_gradient.data(), coordinates);
    action_device.download(gpu_action.data(), coordinates);
    if (!std::all_of(gpu_gradient.begin(), gpu_gradient.end(),
                     [](double value) { return value == 17.0; }) ||
        !std::all_of(gpu_action.begin(), gpu_action.end(),
                     [](double value) { return value == 19.0; }))
      return 23;
    if (run(capacity) != D4Status::success) return 24;
    gradient_device.download(gpu_gradient.data(), coordinates);
    action_device.download(gpu_action.data(), coordinates);
    for (int coordinate = 0; coordinate < coordinates; ++coordinate)
      if (!near(gpu_gradient[coordinate], cpu_gradient[coordinate], 2e-12) ||
          !near(gpu_action[coordinate], cpu_action[coordinate], 2e-12))
        return 25;
    // dftd4 3.7.0 PBE + ATM, centered differences of analytic gradients (step 5e-5 bohr).
    // Include the last center so a truncated scatter cannot pass the boundary case.
    if (!near(gpu_gradient[2], 5.9008393355207335e-05, 2e-12) ||
        !near(gpu_gradient[773], -2.9563756479696875e-05, 2e-12) ||
        !near(gpu_action[2], -1.5230081049257124e-05, 2e-10) ||
        !near(gpu_action[773], -4.8055361439482808e-06, 2e-10))
      return 26;
    std::puts("258-atom CUDA D4 Hessian action and workspace boundary passed");
    return 0;
  }

  int individual_cases() {
    for (const auto& f : kEEQOracleFixtures) {
      z.upload(f.z.data(), f.atoms);
      xyz.upload(f.xyz.data(), 3 * f.atoms);
      std::array<double, 2> e{17.0, 19.0};
      std::vector<double> g(3 * f.atoms, 23.0), q(f.atoms, 29.0);
      energy.upload(e.data(), 2);
      gradient.upload(g.data(), g.size());
      charges.upload(q.data(), q.size());
      complete_kernel<<<1, 1>>>(f.atoms, z.ptr, xyz.ptr, f.total_charge, f.parameters, f.profile,
                                d4_tables(f.profile), eeq_tables(), workspace.ptr, energy.ptr,
                                gradient.ptr, charges.ptr, status.ptr);
      checked(cudaGetLastError());
      checked(cudaDeviceSynchronize());
      D4Status st{};
      status.download(&st, 1);
      energy.download(e.data(), 2);
      gradient.download(g.data(), g.size());
      charges.download(q.data(), q.size());
      if (st != D4Status::success || !near(e[0] + e[1], f.energy, 2e-13)) return 1;
      for (int i = 0; i < f.atoms; ++i)
        if (!near(q[i], f.charges[i], 1e-10)) return 2;
      for (int i = 0; i < 3 * f.atoms; ++i)
        if (!near(g[i], f.gradient[i], 2e-12)) return 3;
    }
    return 0;
  }

  int ragged_cases() {
    constexpr int rows = 3;
    constexpr int total_atoms = 12;
    const std::size_t stride = complete_d4_eeq_workspace_elements(kMaxAtoms);
    Buffer<std::int32_t> packed_z{total_atoms};
    Buffer<double> packed_xyz{3 * total_atoms};
    Buffer<double> packed_charge{rows};
    Buffer<D4Parameters> packed_parameters{rows};
    Buffer<D4EEQProfile> packed_profiles{rows};
    Buffer<double> packed_workspace{rows * stride};

    std::array<std::int32_t, total_atoms> hz{};
    std::array<double, 3 * total_atoms> hx{};
    std::array<double, rows> hc{};
    std::array<D4Parameters, rows> hp{};
    std::array<D4EEQProfile, rows> hprof{};
    int offset = 0;
    for (int row = 0; row < rows; ++row) {
      const auto& f = kEEQOracleFixtures[row];
      std::copy_n(f.z.begin(), f.atoms, hz.begin() + offset);
      std::copy_n(f.xyz.begin(), 3 * f.atoms, hx.begin() + 3 * offset);
      hc[row] = f.total_charge;
      hp[row] = f.parameters;
      hprof[row] = f.profile;
      offset += f.atoms;
    }
    packed_z.upload(hz.data(), hz.size());
    packed_charge.upload(hc.data(), hc.size());
    packed_parameters.upload(hp.data(), hp.size());
    packed_profiles.upload(hprof.data(), hprof.size());

    for (bool poison : {false, true}) {
      auto coords = hx;
      if (poison) coords.back() = std::numeric_limits<double>::quiet_NaN();
      packed_xyz.upload(coords.data(), coords.size());
      std::array<double, 2 * rows> e{17, 19, 17, 19, 17, 19};
      std::array<double, 3 * total_atoms> g;
      std::array<double, total_atoms> q;
      g.fill(23.0);
      q.fill(29.0);
      energy.upload(e.data(), e.size());
      gradient.upload(g.data(), g.size());
      charges.upload(q.data(), q.size());
      ragged_kernel<<<rows, 1>>>(
          packed_z.ptr, packed_xyz.ptr, packed_charge.ptr, packed_parameters.ptr,
          packed_profiles.ptr, d4_tables(D4EEQProfile::standard), d4_tables(D4EEQProfile::r2scan3c),
          eeq_tables(), packed_workspace.ptr, stride, energy.ptr, gradient.ptr, charges.ptr,
          status.ptr);
      checked(cudaGetLastError());
      checked(cudaDeviceSynchronize());
      std::array<D4Status, rows> st{};
      energy.download(e.data(), e.size());
      gradient.download(g.data(), g.size());
      charges.download(q.data(), q.size());
      status.download(st.data(), st.size());
      offset = 0;
      for (int row = 0; row < rows; ++row) {
        const auto& f = kEEQOracleFixtures[row];
        if (poison && row == rows - 1) {
          if (st[row] != D4Status::invalid_argument || e[2 * row] != 17 || e[2 * row + 1] != 19)
            return 4;
          for (int i = 0; i < f.atoms; ++i)
            if (q[offset + i] != 29.0) return 5;
          for (int i = 0; i < 3 * f.atoms; ++i)
            if (g[3 * offset + i] != 23.0) return 6;
        } else {
          if (st[row] != D4Status::success || !near(e[2 * row] + e[2 * row + 1], f.energy, 2e-13))
            return 7;
          for (int i = 0; i < f.atoms; ++i)
            if (!near(q[offset + i], f.charges[i], 1e-10)) return 8;
          for (int i = 0; i < 3 * f.atoms; ++i)
            if (!near(g[3 * offset + i], f.gradient[i], 2e-12)) return 9;
        }
        offset += f.atoms;
      }
    }
    std::puts("CUDA complete D4-EEQ oracle/ragged/failure-isolation tests passed");
    return 0;
  }
};
}  // namespace

int main(int argc, char** argv) {
  // CTest runs the small independent oracles without arguments; the large
  // workspace boundary is a separate invocation of the same executable.
  const bool large_only = argc == 2 && std::string_view(argv[1]) == "--large-capacity";
  if (argc != 1 && !large_only) {
    std::fprintf(stderr, "usage: %s [--large-capacity]\n", argv[0]);
    return 1;
  }
  int devices = 0;
  const auto error = cudaGetDeviceCount(&devices);
  if (error == cudaErrorNoDevice || error == cudaErrorInsufficientDriver ||
      (error == cudaSuccess && devices == 0))
    return 77;
  try {
    checked(error);
    GpuEval evaluate;
    if (large_only) return evaluate.large_hessian_case();
    if (const int rc = evaluate.individual_cases()) return rc;
    if (const int rc = evaluate.directional_cases()) return rc;
    if (const int rc = evaluate.complete_hessian_cases()) return rc;
    return evaluate.ragged_cases();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "CUDA D4 EEQ test: %s\n", error.what());
    return 1;
  }
}
