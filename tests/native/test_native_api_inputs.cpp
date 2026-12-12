#include "core/types.hpp"

#ifdef GENERATIVEQC_ABI_VERSION
#error "native core must not include the public C ABI"
#endif

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "api/error.hpp"
#include "api/native_method_inputs.hpp"
#include "core/work_budget.hpp"
#include "generativeqc/electronic_properties.h"
#include "generativeqc/ks_hessian.h"

namespace {
using namespace generativeqc;
static_assert(std::is_same_v<core::Backend, generativeqc_backend>);
static_assert(std::is_same_v<core::BasisRepresentation, generativeqc_basis_representation>);
static_assert(api::native_backend(GENERATIVEQC_BACKEND_CUDA) == core::kCudaBackend);
static_assert(api::native_basis_representation(GENERATIVEQC_BASIS_SPHERICAL) ==
              core::kSphericalBasis);

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
using Context = std::unique_ptr<generativeqc_context, decltype(&generativeqc_context_destroy)>;
using System = std::unique_ptr<generativeqc_system, decltype(&generativeqc_system_destroy)>;
using Calculation =
    std::unique_ptr<generativeqc_calculation, decltype(&generativeqc_calculation_destroy)>;
using Batch = std::unique_ptr<generativeqc_batch, decltype(&generativeqc_batch_destroy)>;

System system(generativeqc_context* context, double exponent, double half_distance = 0.7,
              int atomic_number = 1) {
  const std::array<generativeqc_atom, 2> atoms{
      {{atomic_number, 0, 0, -half_distance}, {atomic_number, 0, 0, half_distance}}};
  const std::array<generativeqc_primitive, 2> primitives{{{exponent, 1}, {exponent, 1}}};
  const std::array<generativeqc_shell, 2> shells{{{0, 0, 0, 1}, {1, 0, 1, 1}}};
  generativeqc_system_descriptor descriptor{};
  descriptor.struct_size = sizeof(descriptor);
  descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
  descriptor.atoms = atoms.data();
  descriptor.atom_count = atoms.size();
  descriptor.shells = shells.data();
  descriptor.shell_count = shells.size();
  descriptor.primitives = primitives.data();
  descriptor.primitive_count = primitives.size();
  descriptor.multiplicity = 1;
  descriptor.basis_representation = GENERATIVEQC_BASIS_CARTESIAN;
  generativeqc_system* out = nullptr;
  require(generativeqc_system_create(context, &descriptor, &out) == GENERATIVEQC_STATUS_SUCCESS,
          "system conversion failed");
  return {out, generativeqc_system_destroy};
}

generativeqc_method_descriptor descriptor(generativeqc_method method,
                                          const generativeqc_system* auxiliary) {
  generativeqc_method_descriptor value{};
  value.struct_size = sizeof(value);
  value.abi_version = GENERATIVEQC_ABI_VERSION;
  value.method = method;
  value.max_iterations = 200;
  value.diis_history = 8;
  value.energy_tolerance = 1e-12;
  value.density_tolerance = 1e-10;
  value.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
  value.density_fitting_auxiliary_basis = auxiliary;
  value.density_fitting_relative_threshold = 1e-10;
  value.precision_mode = GENERATIVEQC_PRECISION_FP64;
  return value;
}

Calculation prepare(generativeqc_context* context, const generativeqc_system* orbital,
                    const generativeqc_method_descriptor& method) {
  generativeqc_calculation* out = nullptr;
  require(generativeqc_calculation_prepare(context, orbital, &method, &out) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "single preparation failed");
  return {out, generativeqc_calculation_destroy};
}

double energy(generativeqc_calculation* calculation) {
  generativeqc_result_descriptor result{};
  result.struct_size = sizeof(result);
  result.abi_version = GENERATIVEQC_ABI_VERSION;
  require(generativeqc_calculation_execute(calculation, &result) == GENERATIVEQC_STATUS_SUCCESS &&
              result.converged && std::isfinite(result.energy),
          "single execution failed");
  require(result.executed_backend == GENERATIVEQC_BACKEND_CPU_REFERENCE,
          "backend conversion changed");
  return result.energy;
}

double batch_energy(generativeqc_batch* batch, const double* coordinates = nullptr) {
  generativeqc_batch_item_result_descriptor result{};
  result.struct_size = sizeof(result);
  result.abi_version = GENERATIVEQC_ABI_VERSION;
  generativeqc_batch_input_descriptor input{};
  input.struct_size = sizeof(input);
  input.abi_version = GENERATIVEQC_ABI_VERSION;
  input.coordinates = coordinates;
  input.coordinate_count = coordinates ? 6 : 0;
  require(generativeqc_batch_execute(batch, &input, 1, &result, 1) == GENERATIVEQC_STATUS_SUCCESS &&
              result.status == GENERATIVEQC_STATUS_SUCCESS && result.converged &&
              std::isfinite(result.energy),
          "batch execution failed");
  return result.energy;
}

void invalid_inputs(generativeqc_context* context, generativeqc_method method) {
  auto orbital = system(context, 0.8);
  auto mismatch = system(context, 0.3, 0.9);
  auto request = descriptor(method, mismatch.get());
  generativeqc_calculation* calculation = nullptr;
  require(generativeqc_calculation_prepare(context, orbital.get(), &request, &calculation) ==
                  GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              !calculation,
          "mismatched auxiliary geometry was accepted");
  request = descriptor(method, nullptr);
  require(generativeqc_calculation_prepare(context, nullptr, &request, &calculation) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "null orbital was accepted");
  require(generativeqc_calculation_prepare(nullptr, orbital.get(), &request, &calculation) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "null context was accepted");
  --request.struct_size;
  require(generativeqc_calculation_prepare(context, orbital.get(), &request, &calculation) ==
                  GENERATIVEQC_STATUS_ABI_MISMATCH &&
              !calculation,
          "short method descriptor was accepted");
  if (method != GENERATIVEQC_METHOD_MP2) {
    const generativeqc_system* items[]{orbital.get()};
    generativeqc_batch* batch = nullptr;
    require(generativeqc_batch_prepare(context, items, 1, &request, 0, &batch) ==
                    GENERATIVEQC_STATUS_ABI_MISMATCH &&
                !batch,
            "short batch descriptor was accepted");
    mismatch = system(context, 0.3, 0.7, 2);
    request = descriptor(method, mismatch.get());
    require(generativeqc_batch_prepare(context, items, 1, &request, 0, &batch) ==
                    GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
                !batch,
            "batch accepted mismatched auxiliary topology");
    items[0] = nullptr;
    require(generativeqc_batch_prepare(context, items, 1, &request, 0, &batch) ==
                    GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
                !batch,
            "null batch member was accepted");
  }
}

void auxiliary_lifetime(generativeqc_context* context, generativeqc_method method) {
  auto orbital = system(context, 0.8);
  auto auxiliary = system(context, 0.3);
  auto request = descriptor(method, auxiliary.get());
  auto single = prepare(context, orbital.get(), request);
  const auto expected = energy(single.get());
  const auto implicit = energy(prepare(context, orbital.get(), descriptor(method, nullptr)).get());
  require(std::abs(expected - implicit) > 1e-8, "distinct auxiliary input was ignored");

  Batch batch(nullptr, generativeqc_batch_destroy);
  if (method != GENERATIVEQC_METHOD_MP2) {
    const generativeqc_system* items[]{orbital.get()};
    generativeqc_batch* out = nullptr;
    require(generativeqc_batch_prepare(context, items, 1, &request, 0, &out) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "batch preparation failed");
    batch.reset(out);
    require(std::abs(batch_energy(batch.get()) - expected) < 1e-10, "batch input mismatch");
  }

  // Mutate the actual source handle before destruction to deterministically
  // expose a borrowed System, then release both public systems and descriptor.
  auxiliary->data = {};
  orbital->data = {};
  auxiliary.reset();
  orbital.reset();
  request = {};
  for (int replay = 0; replay < 2; ++replay) {
    require(std::abs(energy(single.get()) - expected) < 1e-10, "single retained caller input");
    if (batch)
      require(std::abs(batch_energy(batch.get()) - expected) < 1e-10,
              "batch retained caller input");
  }
  if (batch) {
    auto moved_orbital = system(context, 0.8, 0.8);
    auto moved_auxiliary = system(context, 0.3, 0.8);
    const auto oracle = energy(
        prepare(context, moved_orbital.get(), descriptor(method, moved_auxiliary.get())).get());
    const double coordinates[]{0, 0, -0.8, 0, 0, 0.8};
    require(std::abs(batch_energy(batch.get(), coordinates) - oracle) < 1e-10,
            "batch failed to rebind the owned auxiliary geometry");
  }
}

void correlation_auxiliary_forwarding(generativeqc_context* cpu_context) {
  auto orbital = system(cpu_context, 0.8);
  auto auxiliary = system(cpu_context, 0.3);
  auxiliary->correlation_auxiliary = true;
  // Preparation only copies host metadata. Supply CUDA intent without creating
  // a device context or executing the prepared calculation.
  generativeqc_context metadata_context{};
  metadata_context.state.requested_backend = core::kCudaBackend;
  auto request = descriptor(GENERATIVEQC_METHOD_MP2, auxiliary.get());
  request.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CORRELATION_CUDA;
  generativeqc_calculation* out = nullptr;
  const auto status =
      generativeqc_calculation_prepare(&metadata_context, orbital.get(), &request, &out);
  if (status != GENERATIVEQC_STATUS_SUCCESS)
    throw std::runtime_error("correlation MP2 auxiliary forwarding: " +
                             metadata_context.last_detail);
  Calculation prepared(out, generativeqc_calculation_destroy);
  require(!prepared->plan->capabilities().supports_batch,
          "correlation-only MP2 unexpectedly admitted batches");

  out = nullptr;
  request.density_fitting_auxiliary_basis = nullptr;
  require(generativeqc_calculation_prepare(&metadata_context, orbital.get(), &request, &out) ==
                  GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              !out,
          "correlation-only MP2 accepted an implicit auxiliary");
  auto mismatch = system(cpu_context, 0.3, 0.9);
  request.density_fitting_auxiliary_basis = mismatch.get();
  require(generativeqc_calculation_prepare(&metadata_context, orbital.get(), &request, &out) ==
                  GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              !out,
          "correlation-only MP2 accepted mismatched auxiliary geometry");
  request = descriptor(GENERATIVEQC_METHOD_MP2, auxiliary.get());
  require(generativeqc_calculation_prepare(&metadata_context, orbital.get(), &request, &out) ==
                  GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
              !out,
          "legacy RI-MP2 accepted a correlation-only auxiliary handle");
}

void dual_auxiliary_basis_contracts(generativeqc_context* cpu_context) {
  auto orbital = system(cpu_context, 0.8);
  auto jk_aux = system(cpu_context, 0.3);
  auto ri_aux = system(cpu_context, 0.5);
  auto mismatch = system(cpu_context, 0.5, 0.9);

  auto make_dual_req = [&](generativeqc_method method, const generativeqc_system* jk,
                           const generativeqc_system* ri) {
    methods::detail::CorrelationAuxiliaryMethodOptions ext{};
    ext.base.base.base = descriptor(method, jk);
    ext.base.base.base.struct_size = sizeof(ext);
    ext.correlation_auxiliary_basis = ri;
    return ext;
  };

  // 1. CPU RI-MP2 dual-aux: deep-copy lifetime + distinct energy vs single-aux + forces.
  auto single_req = descriptor(GENERATIVEQC_METHOD_MP2, jk_aux.get());
  auto single_calc = prepare(cpu_context, orbital.get(), single_req);
  const double single_energy = energy(single_calc.get());

  auto dual_req = make_dual_req(GENERATIVEQC_METHOD_MP2, jk_aux.get(), ri_aux.get());
  auto dual_calc = prepare(cpu_context, orbital.get(), dual_req.base.base.base);

  std::array<double, 6> dual_forces{};
  generativeqc_result_descriptor dual_res{};
  dual_res.struct_size = sizeof(dual_res);
  dual_res.abi_version = GENERATIVEQC_ABI_VERSION;
  dual_res.forces = dual_forces.data();
  dual_res.force_count = dual_forces.size();
  require(
      generativeqc_calculation_execute(dual_calc.get(), &dual_res) == GENERATIVEQC_STATUS_SUCCESS &&
          dual_res.converged && std::isfinite(dual_res.energy),
      "dual-aux CPU RI-MP2 execution failed");
  require(std::abs(dual_res.energy - single_energy) > 1e-8,
          "dual-aux CPU RI-MP2 ignored separate correlation_auxiliary_basis");

  // Mutate and destroy caller handles to verify prepared owner deep-copied RIFIT too.
  ri_aux->data = {};
  jk_aux->data = {};
  ri_aux.reset();
  jk_aux.reset();
  dual_req = {};
  std::array<double, 6> replay_forces{};
  generativeqc_result_descriptor replay_res{};
  replay_res.struct_size = sizeof(replay_res);
  replay_res.abi_version = GENERATIVEQC_ABI_VERSION;
  replay_res.forces = replay_forces.data();
  replay_res.force_count = replay_forces.size();
  require(generativeqc_calculation_execute(dual_calc.get(), &replay_res) ==
                  GENERATIVEQC_STATUS_SUCCESS &&
              std::abs(replay_res.energy - dual_res.energy) < 1e-12,
          "dual-aux CPU RI-MP2 retained a dangling correlation auxiliary pointer");
  for (std::size_t i = 0; i < dual_forces.size(); ++i)
    require(std::abs(replay_forces[i] - dual_forces[i]) < 1e-12,
            "dual-aux CPU RI-MP2 replay forces drifted after handle release");

  // 2. Reject invalid dual-aux combinations at C API boundary.
  jk_aux = system(cpu_context, 0.3);
  ri_aux = system(cpu_context, 0.5);
  generativeqc_calculation* out = nullptr;
  auto bad_geom = make_dual_req(GENERATIVEQC_METHOD_MP2, jk_aux.get(), mismatch.get());
  require(generativeqc_calculation_prepare(cpu_context, orbital.get(), &bad_geom.base.base.base,
                                           &out) == GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              !out,
          "dual-aux RI-MP2 accepted mismatched correlation auxiliary geometry");

  auto missing_jk = make_dual_req(GENERATIVEQC_METHOD_MP2, nullptr, ri_aux.get());
  require(generativeqc_calculation_prepare(cpu_context, orbital.get(), &missing_jk.base.base.base,
                                           &out) == GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              !out,
          "dual-aux RI-MP2 accepted correlation_auxiliary_basis without primary JK auxiliary");

  auto rhf_req = make_dual_req(GENERATIVEQC_METHOD_RHF, jk_aux.get(), ri_aux.get());
  require(generativeqc_calculation_prepare(cpu_context, orbital.get(), &rhf_req.base.base.base,
                                           &out) == GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              !out,
          "RHF accepted correlation_auxiliary_basis");

  auto no_df = make_dual_req(GENERATIVEQC_METHOD_MP2, nullptr, ri_aux.get());
  no_df.base.base.base.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
  require(generativeqc_calculation_prepare(cpu_context, orbital.get(), &no_df.base.base.base,
                                           &out) == GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              !out,
          "conventional MP2 accepted correlation_auxiliary_basis");

  // 2b. Legacy ApplicationPrecisionMethodOptions with positive energy allowance must
  // keep its original offset and never be dereferenced as a correlation_auxiliary_basis
  // pointer; truncated extension sizes must return ABI_MISMATCH before field inspection.
  methods::detail::ApplicationPrecisionMethodOptions legacy_precision{};
  legacy_precision.base = descriptor(GENERATIVEQC_METHOD_RHF, jk_aux.get());
  legacy_precision.base.struct_size = sizeof(legacy_precision);
  legacy_precision.energy = 1e-4;
  out = nullptr;
  const auto legacy_status =
      generativeqc_calculation_prepare(cpu_context, orbital.get(), &legacy_precision.base, &out);
  if (out) generativeqc_calculation_destroy(out);
  require(legacy_status == GENERATIVEQC_STATUS_SUCCESS ||
              legacy_status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED ||
              legacy_status == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "legacy ApplicationPrecisionMethodOptions returned unexpected status");
  legacy_precision.base.struct_size = sizeof(generativeqc_method_descriptor) + sizeof(double);
  out = nullptr;
  require(generativeqc_calculation_prepare(cpu_context, orbital.get(), &legacy_precision.base,
                                           &out) == GENERATIVEQC_STATUS_ABI_MISMATCH &&
              !out,
          "truncated method descriptor extension did not return ABI_MISMATCH");

  // 3. CUDA full-DF metadata preparation for DF-RCCSD(T) and MP2 (no GPU needed).
  generativeqc_context cuda_meta{};
  cuda_meta.state.requested_backend = core::kCudaBackend;
  cuda_meta.state.executed_backend = core::kCudaBackend;
  auto cuda_jk = system(cpu_context, 0.3);
  auto cuda_ri = system(cpu_context, 0.5);
  cuda_jk->correlation_auxiliary = true;
  cuda_ri->correlation_auxiliary = true;
  for (const auto method : {GENERATIVEQC_METHOD_DF_RCCSD_T, GENERATIVEQC_METHOD_MP2}) {
    auto full_req = make_dual_req(method, cuda_jk.get(), cuda_ri.get());
    full_req.base.base.base.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_FULL_CUDA;
    out = nullptr;
    require(generativeqc_calculation_prepare(&cuda_meta, orbital.get(), &full_req.base.base.base,
                                             &out) == GENERATIVEQC_STATUS_SUCCESS &&
                out != nullptr,
            "CUDA full-DF dual-aux metadata preparation failed");
    Calculation prepared(out, generativeqc_calculation_destroy);

    // Non-full_cuda DF modes must reject separate correlation_auxiliary_basis:
    // untyped handle hits semantic INVALID_ARGUMENT; typed CUDA handle hits role NOT_IMPLEMENTED.
    auto corr_only = full_req;
    corr_only.base.base.base.density_fitting_mode =
        method == GENERATIVEQC_METHOD_MP2 ? GENERATIVEQC_DENSITY_FITTING_CORRELATION_CUDA
                                          : GENERATIVEQC_DENSITY_FITTING_CUDA;
    corr_only.correlation_auxiliary_basis = ri_aux.get();
    out = nullptr;
    require(generativeqc_calculation_prepare(&cuda_meta, orbital.get(), &corr_only.base.base.base,
                                             &out) == GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
                !out,
            "correlation-only DF accepted separate untyped correlation_auxiliary_basis");
    corr_only.correlation_auxiliary_basis = cuda_ri.get();
    out = nullptr;
    require(generativeqc_calculation_prepare(&cuda_meta, orbital.get(), &corr_only.base.base.base,
                                             &out) == GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
                !out,
            "correlation-only DF accepted separate typed correlation_auxiliary_basis");
  }
  // SCF-only auxiliary role must be rejected in the correlation_auxiliary_basis slot.
  auto bad_role = system(cpu_context, 0.5);
  bad_role->scf_auxiliary = true;
  auto role_req = make_dual_req(GENERATIVEQC_METHOD_DF_RCCSD_T, cuda_jk.get(), bad_role.get());
  role_req.base.base.base.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_FULL_CUDA;
  require(!api::valid_system_roles(*orbital, role_req.base.base.base, core::kCudaBackend),
          "scf_auxiliary handle was accepted in correlation_auxiliary_basis slot");
}

void scf_auxiliary_roles(generativeqc_context* context) {
  auto orbital = system(context, 0.8);
  auto auxiliary = system(context, 0.3);
  auxiliary->scf_auxiliary = true;
  auto request = descriptor(GENERATIVEQC_METHOD_RHF, auxiliary.get());
  request.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CUDA;
  generativeqc_ks_options options{};
  request.ks_options = &options;
  for (const auto method : {GENERATIVEQC_METHOD_RHF, GENERATIVEQC_METHOD_UHF,
                            GENERATIVEQC_METHOD_PBE_RKS, GENERATIVEQC_METHOD_PBE_UKS}) {
    request.method = method;
    for (const auto mode : {GENERATIVEQC_DENSITY_FITTING_CUDA, GENERATIVEQC_DENSITY_FITTING_AUTO}) {
      request.density_fitting_mode = mode;
      require(api::valid_system_roles(*orbital, request, core::kCudaBackend),
              "complete SCF DF role rejected");
      require(!api::valid_system_roles(*orbital, request, core::kCpuReferenceBackend),
              "SCF CUDA auxiliary entered CPU provider");
    }
    require(!api::valid_system_roles(*auxiliary, request, core::kCudaBackend),
            "SCF auxiliary became orbital");
  }
  request.method = GENERATIVEQC_METHOD_MP2;
  require(!api::valid_system_roles(*orbital, request, core::kCudaBackend),
          "SCF auxiliary entered correlation");
  request.method = GENERATIVEQC_METHOD_RHF;
  for (const auto mode :
       {GENERATIVEQC_DENSITY_FITTING_NONE, GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE,
        GENERATIVEQC_DENSITY_FITTING_FULL_CUDA}) {
    request.density_fitting_mode = mode;
    require(!api::valid_system_roles(*orbital, request, core::kCudaBackend),
            "SCF auxiliary entered another provider");
  }
}

void ks_auxiliary_roles(generativeqc_context* context) {
  auto orbital = system(context, 0.8);
  auto auxiliary = system(context, 0.3);
  auxiliary->ks_auxiliary = true;
  auto request = descriptor(GENERATIVEQC_METHOD_RHF, auxiliary.get());
  request.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CUDA;
  require(!api::valid_system_roles(*orbital, request, core::kCudaBackend),
          "HF accepted a KS-only auxiliary");
  request.method = GENERATIVEQC_METHOD_PBE_RKS;
  require(!api::valid_system_roles(*orbital, request, core::kCudaBackend),
          "KS-only auxiliary accepted absent KS options");
  generativeqc_ks_options options{};
  request.ks_options = &options;
  for (const auto mode : {GENERATIVEQC_DENSITY_FITTING_CUDA, GENERATIVEQC_DENSITY_FITTING_AUTO}) {
    request.density_fitting_mode = mode;
    require(api::valid_system_roles(*orbital, request, core::kCudaBackend),
            "CUDA KS DF source role was rejected");
    require(!api::valid_system_roles(*orbital, request, core::kCpuReferenceBackend),
            "KS CUDA auxiliary entered CPU provider");
    // Both public preparation entry points must consult the actual context.
    generativeqc_calculation* single = nullptr;
    generativeqc_batch* batch = nullptr;
    const generativeqc_system* items[]{orbital.get()};
    require(generativeqc_calculation_prepare(context, orbital.get(), &request, &single) ==
                    GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
                !single,
            "CPU single preparation accepted a CUDA-only auxiliary");
    require(generativeqc_batch_prepare(context, items, 1, &request, 0, &batch) ==
                    GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
                !batch,
            "CPU batch preparation accepted a CUDA-only auxiliary");
  }
  require(!api::valid_system_roles(*auxiliary, request, core::kCudaBackend),
          "KS-only auxiliary became an orbital");
  request.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
  require(!api::valid_system_roles(*orbital, request, core::kCudaBackend),
          "KS-only CUDA auxiliary entered another provider");

  double published = 7;
  generativeqc_ks_hessian_options_v2 policy{};
  require(generativeqc_ks_hessian_default_options_v2(&policy) == GENERATIVEQC_STATUS_SUCCESS,
          "could not initialize CUDA Hessian controls");
  generativeqc_ks_hessian_receipt_v2 receipt{};
  receipt.struct_size = sizeof(receipt);
  receipt.abi_version = GENERATIVEQC_ABI_VERSION;
  receipt.completed_directions = 99;
  const auto version = generativeqc_ks_hessian_cuda_version_v2();
  require(version == 0 || version == 2, "unknown native Hessian bridge version");
  require(generativeqc_ks_hessian_cuda_v2(nullptr, 0, &policy, nullptr, 0, &published, 1,
                                          &receipt) == GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              published == 7 && receipt.completed_directions == 99,
          "rejected Hessian call modified caller publication");

  request = descriptor(GENERATIVEQC_METHOD_PBE_RKS, nullptr);
  const generativeqc_system* items[]{orbital.get()};
  generativeqc_batch* output = nullptr;
  require(generativeqc_batch_prepare(context, items, 1, &request, 0, &output) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "CPU KS preparation for CUDA Hessian refusal failed");
  Batch batch(output, generativeqc_batch_destroy);
  (void)batch_energy(batch.get());
  std::array<double, 36> matrix;
  matrix.fill(7);
  require(generativeqc_ks_hessian_cuda_v2(batch.get(), 0, &policy, nullptr, 0, matrix.data(),
                                          matrix.size(),
                                          &receipt) == GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
              receipt.completed_directions == 99,
          "CPU KS state entered CUDA Hessian execution");
  for (double component : matrix)
    require(component == 7, "CPU KS refusal modified caller publication");
}

void error_and_api_safety_checks(generativeqc_context* context) {
  static_assert(noexcept(api::set_detail_nothrow(nullptr, nullptr)));
  static_assert(noexcept(api::map_exception(nullptr)));

  std::string detail;
  api::set_detail_nothrow(nullptr, "ignored");
  api::set_detail_nothrow(&detail, nullptr);
  require(detail.empty(), "null detail message was not cleared");
  api::set_detail_nothrow(&detail, "recorded");
  require(detail == "recorded", "detail message was not stored");

  const auto check_mapped = [&](auto thrower, generativeqc_status expected) {
    detail.clear();
    generativeqc_status mapped = GENERATIVEQC_STATUS_SUCCESS;
    try {
      thrower();
    } catch (...) {
      mapped = api::map_exception(&detail);
    }
    require(mapped == expected, "map_exception returned unexpected status");
    require(!detail.empty(), "map_exception omitted error detail");
  };
  check_mapped([] { throw std::bad_alloc{}; }, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
  check_mapped([] { throw core::WorkLimitError("limit"); }, GENERATIVEQC_STATUS_RESOURCE_LIMIT);
  check_mapped([] { throw std::invalid_argument("bad arg"); },
               GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  check_mapped([] { throw std::runtime_error("runtime"); }, GENERATIVEQC_STATUS_NUMERICAL_FAILURE);
  check_mapped([] { throw 42; }, GENERATIVEQC_STATUS_INTERNAL_ERROR);

  // D4 batch prepare must lock and safely report invalid profile values.
  const std::array<int32_t, 2> atomic_numbers{1, 1};
  const std::array<double, 6> d4_coords{0.0, 0.0, -0.7, 0.0, 0.0, 0.7};
  generativeqc_d4_system_descriptor d4_system{};
  d4_system.struct_size = sizeof(d4_system);
  d4_system.abi_version = GENERATIVEQC_ABI_VERSION;
  d4_system.atomic_numbers = atomic_numbers.data();
  d4_system.coordinates = d4_coords.data();
  d4_system.atom_count = 2;
  generativeqc_d4_bj_eeq_descriptor d4_model{};
  d4_model.struct_size = sizeof(d4_model);
  d4_model.abi_version = GENERATIVEQC_ABI_VERSION;
  d4_model.profile = static_cast<generativeqc_d4_profile>(999);
  d4_model.maximum_bytes = 1u << 20;
  generativeqc_d4_batch* d4_batch = nullptr;
  require(generativeqc_d4_batch_prepare(context, &d4_system, 1, &d4_model, &d4_batch) ==
                  GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
              !d4_batch,
          "unsupported D4 profile was accepted");
  require(std::string(generativeqc_context_get_last_detail(context)).find("EEQ profile") !=
              std::string::npos,
          "unsupported D4 profile did not record context detail");

  // Electronic properties C API must reject null handles cleanly on CPU.
  double dipole[3]{};
  double sample_point[3]{0.0, 0.0, 0.0};
  double sample_out = 0.0;
  require(
      generativeqc_electronic_properties_cuda_analyze_v1(context, nullptr, dipole, nullptr, nullptr,
                                                         0) == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
      "null properties accepted by analyze");
  require(generativeqc_electronic_properties_cuda_evaluate_v1(context, nullptr, sample_point, 1, 0,
                                                              &sample_out, 1) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "null properties accepted by evaluate");
  auto orbital = system(context, 0.8);
  const std::array<double, 4> density{1.0, 0.0, 0.0, 1.0};
  generativeqc_electronic_properties* props = nullptr;
  require(generativeqc_electronic_properties_cuda_create_v1(context, orbital.get(), density.data(),
                                                            density.size(), 16, &props) ==
                  GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
              !props,
          "CPU context created CUDA electronic properties");

  // Multi-worker CPU FleetPlan execution isolates per-item failures cleanly.
  auto s0 = system(context, 0.8, 0.7);
  auto s1 = system(context, 0.8, 0.75);
  auto s2 = system(context, 0.8, 0.8);
  auto s3 = system(context, 0.8, 0.85);
  const std::array<const generativeqc_system*, 4> items{s0.get(), s1.get(), s2.get(), s3.get()};
  auto req = descriptor(GENERATIVEQC_METHOD_RHF, nullptr);
  req.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
  generativeqc_batch* raw_batch = nullptr;
  require(generativeqc_batch_prepare(context, items.data(), items.size(), &req, 0, &raw_batch) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "multi-item CPU RHF batch prepare failed");
  Batch batch(raw_batch, generativeqc_batch_destroy);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::array<double, 6> bad_nan{0.0, 0.0, nan, 0.0, 0.0, 0.75};
  const std::array<double, 3> bad_short{0.0, 0.0, 0.8};
  std::array<generativeqc_batch_input_descriptor, 4> inputs{};
  std::array<generativeqc_batch_item_result_descriptor, 4> results{};
  for (std::size_t i = 0; i < 4; ++i) {
    inputs[i].struct_size = sizeof(inputs[i]);
    inputs[i].abi_version = GENERATIVEQC_ABI_VERSION;
    results[i].struct_size = sizeof(results[i]);
    results[i].abi_version = GENERATIVEQC_ABI_VERSION;
  }
  inputs[1].coordinates = bad_nan.data();
  inputs[1].coordinate_count = bad_nan.size();
  inputs[2].coordinates = bad_short.data();
  inputs[2].coordinate_count = bad_short.size();
  require(generativeqc_batch_execute(batch.get(), inputs.data(), inputs.size(), results.data(),
                                     results.size()) == GENERATIVEQC_STATUS_SUCCESS,
          "multi-worker CPU batch execute failed");
  require(results[0].status == GENERATIVEQC_STATUS_SUCCESS && results[0].converged &&
              std::isfinite(results[0].energy),
          "valid fleet item 0 failed");
  require(results[1].status == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "NaN coordinate item 1 was not isolated");
  require(results[2].status == GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "short coordinate item 2 was not isolated");
  require(results[3].status == GENERATIVEQC_STATUS_SUCCESS && results[3].converged &&
              std::isfinite(results[3].energy),
          "valid fleet item 3 failed");
}
}  // namespace

int main() {
  try {
    generativeqc_context_descriptor descriptor{};
    descriptor.struct_size = sizeof(descriptor);
    descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
    descriptor.backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
    generativeqc_context* out = nullptr;
    require(generativeqc_context_create(&descriptor, &out) == GENERATIVEQC_STATUS_SUCCESS,
            "CPU context conversion failed");
    Context context(out, generativeqc_context_destroy);
    for (const auto method :
         {GENERATIVEQC_METHOD_RHF, GENERATIVEQC_METHOD_PBE_RKS, GENERATIVEQC_METHOD_MP2}) {
      invalid_inputs(context.get(), method);
      auxiliary_lifetime(context.get(), method);
    }
    correlation_auxiliary_forwarding(context.get());
    dual_auxiliary_basis_contracts(context.get());
    ks_auxiliary_roles(context.get());
    scf_auxiliary_roles(context.get());
    error_and_api_safety_checks(context.get());
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
