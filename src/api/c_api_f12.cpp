#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <span>

#include "api/error.hpp"
#include "api/handles.hpp"
#include "generativeqc/f12.h"
#include "posthf/f12_molecular.hpp"
#include "posthf/f12_runtime.hpp"

extern "C" {

generativeqc_status generativeqc_df_mp2_f12_energy_v1(
    generativeqc_context* context, const generativeqc_df_mp2_f12_descriptor_v1* descriptor,
    generativeqc_df_mp2_f12_result_v1* output) {
  if (context == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> lock(context->mutex);
  if (descriptor == nullptr || output == nullptr) {
    generativeqc::api::set_detail_nothrow(&context->last_detail,
                                          "DF-MP2-F12 descriptor and output must be non-null");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!generativeqc::api::valid_descriptor(descriptor) ||
      !generativeqc::api::valid_descriptor(output)) {
    generativeqc::api::set_detail_nothrow(&context->last_detail,
                                          "DF-MP2-F12 descriptor or result ABI mismatch");
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (descriptor->orbital_system == nullptr || descriptor->cabs_system == nullptr ||
      descriptor->auxiliary_system == nullptr) {
    generativeqc::api::set_detail_nothrow(
        &context->last_detail, "DF-MP2-F12 requires orbital, CABS, and DF auxiliary systems");
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  try {
    generativeqc::f12::MolecularDfMp2F12Options options{};
    if (descriptor->slater_beta != 0.0) {
      options.slater_beta = descriptor->slater_beta;
    }
    if (descriptor->metric_relative_threshold != 0.0) {
      options.metric_relative_threshold = descriptor->metric_relative_threshold;
    }
    if (descriptor->cabs_eigenvalue_threshold != 0.0) {
      options.cabs_eigenvalue_threshold = descriptor->cabs_eigenvalue_threshold;
    }

    const bool use_cuda =
        context->state.requested_backend == generativeqc::core::kCudaBackend ||
        context->state.requested_backend == generativeqc::core::kHybridCudaBackend;

    generativeqc::f12::MolecularDfMp2F12Result res{};
    generativeqc_backend executed = GENERATIVEQC_BACKEND_CPU_REFERENCE;
    if (use_cuda) {
#if GENERATIVEQC_HAS_CUDA
      res = generativeqc::f12::compute_molecular_df_mp2_f12_cuda_device(
          descriptor->orbital_system->data, descriptor->cabs_system->data,
          descriptor->auxiliary_system->data, context->state.device_id, options);
      executed = GENERATIVEQC_BACKEND_CUDA;
#else
      generativeqc::api::set_detail_nothrow(
          &context->last_detail, "CUDA DF-MP2-F12 requested on a CPU-only GenerativeQC build");
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
    } else {
      res = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(
          descriptor->orbital_system->data, descriptor->cabs_system->data,
          descriptor->auxiliary_system->data, options);
      executed = GENERATIVEQC_BACKEND_CPU_REFERENCE;
    }

    output->executed_backend = executed;
    output->scf_iterations = static_cast<uint32_t>(res.scf_iterations);
    output->hf_energy = res.hf_energy;
    output->cabs_singles_energy = res.cabs_singles_energy;
    output->mp2_ordinary_energy = res.mp2_ordinary_energy;
    output->f12_correction_energy = res.f12_correction_energy;
    output->total_energy = res.total_energy;
    output->cabs_max_residual = res.cabs_max_residual;
    output->n_occ = static_cast<uint64_t>(res.n_occ);
    output->n_vir = static_cast<uint64_t>(res.n_vir);
    output->n_cabs = static_cast<uint64_t>(res.n_cabs);
    output->n_aux = static_cast<uint64_t>(res.n_aux);
    output->contraction_work = static_cast<uint64_t>(res.contraction_work);
    context->last_detail.clear();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

generativeqc_status generativeqc_f12_tplus_v1(size_t channel_count, const double* mp2,
                                              const double* f12_increment, const double* triples,
                                              const uint8_t* inactive,
                                              generativeqc_f12_tplus_result_v1* output) {
  if (output == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!generativeqc::api::valid_descriptor(output)) {
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (channel_count == 0 || mp2 == nullptr || f12_increment == nullptr || triples == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  try {
    const std::span<const std::uint8_t> inactive_span =
        inactive != nullptr ? std::span<const std::uint8_t>(inactive, channel_count)
                            : std::span<const std::uint8_t>{};
    const bool need_cotangents = output->mp2_cotangent != nullptr ||
                                 output->f12_cotangent != nullptr ||
                                 output->triples_cotangent != nullptr;
    const auto res = generativeqc::f12::evaluate_tplus_cpu(
        std::span<const double>(mp2, channel_count),
        std::span<const double>(f12_increment, channel_count),
        std::span<const double>(triples, channel_count), inactive_span, need_cotangents);
    output->energy = res.energy;
    output->active_channels = static_cast<uint64_t>(res.active_channels);
    output->contraction_work = static_cast<uint64_t>(res.contraction_work);
    if (output->mp2_cotangent != nullptr) {
      std::copy_n(res.mp2_cotangent.data(), channel_count, output->mp2_cotangent);
    }
    if (output->f12_cotangent != nullptr) {
      std::copy_n(res.f12_cotangent.data(), channel_count, output->f12_cotangent);
    }
    if (output->triples_cotangent != nullptr) {
      std::copy_n(res.triples_cotangent.data(), channel_count, output->triples_cotangent);
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(nullptr);
  }
}

generativeqc_status generativeqc_f12_focal_combine_v1(size_t component_count, size_t coord_count,
                                                      const double* weights,
                                                      const double* component_energies,
                                                      const double* component_forces,
                                                      double* total_energy, double* total_force) {
  if (component_count == 0 || coord_count == 0 || weights == nullptr ||
      component_energies == nullptr || component_forces == nullptr || total_energy == nullptr ||
      total_force == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (coord_count > std::numeric_limits<std::size_t>::max() / component_count) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  try {
    const auto res = generativeqc::f12::combine_focal_components_cpu(
        std::span<const double>(weights, component_count),
        std::span<const double>(component_energies, component_count),
        std::span<const double>(component_forces, component_count * coord_count), coord_count);
    *total_energy = res.total_energy;
    std::copy_n(res.total_force.data(), coord_count, total_force);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(nullptr);
  }
}

}  // extern "C"
