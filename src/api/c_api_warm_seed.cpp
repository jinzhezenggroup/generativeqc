#include <algorithm>
#include <cmath>
#include <mutex>
#include <string_view>
#include <utility>
#include <vector>

#include "api/error.hpp"
#include "api/handles.hpp"
#include "api/precision_paired_seed_lease.h"
#include "api/precision_paired_seed_lease.hpp"
#include "generativeqc/warm_seed.h"
#include "methods/dft_method_preparation.hpp"
#include "methods/hf_method.hpp"
#include "methods/warm_seed_capacity.hpp"
#include "methods/warm_seed_snapshot.hpp"
#include "runtime/host_resource_ledger.hpp"
#include "runtime/resource_ledger.hpp"

/** C handle owns only the detached method-level host snapshot. */
struct generativeqc_warm_seed_snapshot {
  generativeqc::methods::WarmSeedSnapshot value;
};

extern "C" generativeqc_status generativeqc_batch_query_warm_seed_capacity_v1(
    const generativeqc_batch* batch, generativeqc_warm_seed_capacity_v1* output) {
  if (!batch || !output) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(output)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    const auto* owner =
        dynamic_cast<const generativeqc::methods::BatchWarmStarts*>(batch->plan.get());
    if (!owner) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const auto capacity = generativeqc::methods::warm_seed_capacity(*owner, batch->atom_counts);
    *output = {sizeof(*output),           GENERATIVEQC_ABI_VERSION, capacity.density_bytes,
               capacity.coordinate_bytes, capacity.total_bytes,     capacity.largest_density_bytes};
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const std::overflow_error&) {
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

extern "C" generativeqc_status generativeqc_batch_capture_warm_seeds_v1(
    const generativeqc_batch* batch, uint64_t maximum_numeric_bytes,
    generativeqc_warm_seed_snapshot_info_v1* info, generativeqc_warm_seed_snapshot** output) {
  if (!batch || !info || !output || !(batch->flags & GENERATIVEQC_BATCH_ENABLE_WARM_STARTS))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(info)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    const auto* owner =
        dynamic_cast<const generativeqc::methods::BatchWarmStarts*>(batch->plan.get());
    if (!owner) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    auto host_workspace =
        batch->host_lease ? batch->host_lease->use_workspace() : std::unique_lock<std::mutex>{};
    auto snapshot = std::make_unique<generativeqc_warm_seed_snapshot>();
    snapshot->value = generativeqc::methods::capture_warm_seeds(*owner, batch->atom_counts,
                                                                maximum_numeric_bytes);
    const auto& value = snapshot->value;
    *info = {sizeof(*info),
             GENERATIVEQC_ABI_VERSION,
             static_cast<uint32_t>(value.states.size()),
             0,
             value.numeric_bytes,
             value.largest_density_bytes};
    *output = snapshot.release();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const std::overflow_error&) {
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

extern "C" generativeqc_status generativeqc_batch_restore_warm_seeds_v1(
    generativeqc_batch* batch, const generativeqc_warm_seed_snapshot* snapshot) {
  if (!batch || !snapshot || !(batch->flags & GENERATIVEQC_BATCH_ENABLE_WARM_STARTS))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto* owner = dynamic_cast<generativeqc::methods::BatchWarmStarts*>(batch->plan.get());
    if (!owner) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    auto host_workspace =
        batch->host_lease ? batch->host_lease->use_workspace() : std::unique_lock<std::mutex>{};
    // Physical restoration may allocate eigensolver/provider scratch. The SDK
    // must retain the target's admission even without a Python observation.
    generativeqc::runtime::DeviceResourceScope resources(batch->resource_ledger);
    generativeqc::methods::restore_warm_seeds(*owner, batch->atom_counts, snapshot->value);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

extern "C" generativeqc_status generativeqc_warm_seed_snapshot_read_v1(
    const generativeqc_warm_seed_snapshot* snapshot, uint32_t index,
    generativeqc_warm_seed_view_v1* view) {
  if (!snapshot || !view || index >= snapshot->value.states.size())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(view)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  generativeqc_warm_seed_view_v1 result{};
  result.struct_size = sizeof(result);
  result.abi_version = GENERATIVEQC_ABI_VERSION;
  if (const auto& state = snapshot->value.states[index]) {
    result.density = state->density.data();
    result.density_count = state->density.size();
    result.coordinates = state->coordinates.data();
    result.coordinate_count = state->coordinates.size();
    result.energy = state->energy;
    result.energy_change = state->energy_change;
    result.density_rms = state->density_rms;
    result.iterations = state->iterations;
    result.present = 1;
  }
  *view = result;
  return GENERATIVEQC_STATUS_SUCCESS;
}

extern "C" void generativeqc_warm_seed_snapshot_destroy(generativeqc_warm_seed_snapshot* snapshot) {
  delete snapshot;
}

namespace {
struct PrecisionCandidateReplay {
  generativeqc_context* context{};
  generativeqc_batch_flags flags{};
  std::shared_ptr<generativeqc::runtime::DeviceResourceLedger> ledger;
  std::vector<uint32_t> atom_counts;
  std::vector<std::optional<generativeqc_property_flags>> properties;
  std::string identity;
  std::function<std::unique_ptr<generativeqc::methods::PreparedBatch>()> prepare;
  std::function<std::unique_ptr<generativeqc::methods::PreparedBatch>(
      std::size_t, std::uint32_t, std::span<const double>,
      generativeqc::methods::detail::KsAuditControls&)>
      prepare_auditor;
};

std::size_t candidate_replay_bytes(const generativeqc_batch* batch) noexcept {
  if (!batch || !batch->context || !batch->plan || batch->context->state.workspace ||
      batch->host_lease || batch->cuda_ks_host_budgeted || batch->cpu_direct_host_properties ||
      batch->cpu_df_host_properties || batch->cpu_hessian_host_properties ||
      batch->cpu_hessian_workspace_bytes)
    return 0;
  auto method = generativeqc::methods::detail::ks_batch_replay_bytes(*batch->plan);
  if (!method) method = generativeqc::methods::detail::hf_batch_replay_bytes(*batch->plan);
  if (!method) return 0;
  constexpr auto fixed = sizeof(PrecisionCandidateReplay) + 65;
  constexpr auto per_item = sizeof(uint32_t) + sizeof(std::optional<generativeqc_property_flags>);
  if (method > SIZE_MAX - fixed ||
      batch->atom_counts.size() > (SIZE_MAX - fixed - method) / per_item)
    return 0;
  return method + fixed + batch->atom_counts.size() * per_item;
}
}  // namespace

struct generativeqc_precision_seed_history {
  generativeqc::api::PrecisionPairedSeedLease value;
  std::unique_ptr<PrecisionCandidateReplay> replay;
};

extern "C" generativeqc_status generativeqc_internal_precision_seed_history_create_v1(
    uint32_t audit_slots, uint64_t maximum_numeric_bytes,
    generativeqc_precision_seed_history** out) {
  if (!out) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  try {
    *out = new generativeqc_precision_seed_history{{audit_slots, maximum_numeric_bytes}, {}};
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(nullptr);
  }
}

extern "C" generativeqc_status generativeqc_internal_precision_seed_history_apply_v1(
    generativeqc_precision_seed_history* history, uint32_t action, uint32_t slot,
    generativeqc_batch* batch, const char* identity, uint64_t capture_envelope,
    generativeqc_precision_seed_receipt_v1* receipt) {
  if (!history || !history->value.valid(slot) || !receipt)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(receipt)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  const std::string_view key = identity ? identity : "";
  auto& lease = history->value;
  try {
    generativeqc_status status = GENERATIVEQC_STATUS_SUCCESS;
    switch (action) {
      case GENERATIVEQC_PRECISION_SEED_QUERY:
        break;
      case GENERATIVEQC_PRECISION_SEED_CAPTURE:
        status = lease.capture(slot, batch, key, capture_envelope);
        break;
      case GENERATIVEQC_PRECISION_SEED_RESTORE:
        status = lease.restore(slot, batch, key);
        break;
      case GENERATIVEQC_PRECISION_SEED_DROP:
        lease.drop(slot);
        break;
      default:
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto* entry = lease.entry(slot);
    *receipt = {sizeof(*receipt),
                GENERATIVEQC_ABI_VERSION,
                entry ? entry->numeric_bytes : 0,
                entry ? entry->largest_density_bytes : 0,
                lease.total_numeric_bytes(),
                entry != nullptr,
                entry && entry->identity == key};
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(nullptr);
  }
}

extern "C" generativeqc_status
generativeqc_internal_precision_seed_history_restore_candidate_consume_v1(
    generativeqc_precision_seed_history* history, generativeqc_batch* batch, const char* identity,
    uint32_t expected_present) {
  if (!history || !batch || !identity || identity[0] == '\0' || expected_present > 1 ||
      !history->value.valid(0) || !batch->context || !batch->plan ||
      !(batch->flags & GENERATIVEQC_BATCH_ENABLE_WARM_STARTS))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  auto* context = batch->context;
  try {
    std::lock_guard<std::recursive_mutex> lock(context->mutex);
    return history->value.restore_candidate_and_consume(batch, identity, expected_present != 0);
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

namespace {
generativeqc_status suspend_precision_seed_batch(generativeqc_precision_seed_history* history,
                                                 uint32_t slot, generativeqc_batch** batch,
                                                 const char* identity, uint64_t capture_envelope,
                                                 generativeqc_precision_seed_receipt_v1* receipt,
                                                 generativeqc_ks_transport_diagnostic* transport,
                                                 uint32_t count, uint64_t replay_envelope = 0) {
  if (!history || !batch || !*batch || !identity || identity[0] == '\0' || !receipt || count == 0 ||
      (transport == nullptr && count != 1))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(receipt)) return GENERATIVEQC_STATUS_ABI_MISMATCH;

  auto* owner = *batch;
  const bool warm_enabled = (owner->flags & GENERATIVEQC_BATCH_ENABLE_WARM_STARTS) != 0;
  if (!owner->context || !owner->plan || (!warm_enabled && !replay_envelope) ||
      count != owner->plan->size() || !history->value.valid(slot))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (transport) {
    for (uint32_t index = 0; index < count; ++index)
      if (!generativeqc::api::valid_descriptor(&transport[index]))
        return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }

  auto* context = owner->context;
  try {
    std::lock_guard<std::recursive_mutex> lock(context->mutex);
    std::unique_ptr<PrecisionCandidateReplay> replay;
    if (replay_envelope) {
      const auto bytes = candidate_replay_bytes(owner);
      if (history->replay || slot != 0 || std::string_view(identity).size() != 64)
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      if (!bytes) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
      if (bytes > replay_envelope) return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
      replay = std::make_unique<PrecisionCandidateReplay>();
      replay->context = context;
      replay->flags = owner->flags;
      replay->ledger = owner->resource_ledger;
      replay->atom_counts = owner->atom_counts;
      replay->identity = identity;
      replay->properties.reserve(count);
      for (uint32_t index = 0; index < count; ++index)
        replay->properties.push_back(owner->plan->supported_properties(index));
      auto recipe = generativeqc::methods::detail::stage_ks_batch_replay(*owner->plan);
      if (!recipe) recipe = generativeqc::methods::detail::stage_hf_batch_replay(*owner->plan);
      replay->prepare = std::move(recipe.prepare);
      replay->prepare_auditor = std::move(recipe.prepare_auditor);
    }
    std::vector<generativeqc_ks_transport_diagnostic> staged_transport;
    if (transport) staged_transport.resize(count);
    generativeqc::api::PrecisionPairedSeedLease::CaptureStage staged_capture;
    const std::string_view key(identity);
    if (warm_enabled) {
      const auto status =
          history->value.stage_capture(slot, owner, key, capture_envelope, staged_capture);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    }

    if (transport) {
      for (uint32_t index = 0; index < count; ++index) {
        generativeqc_ks_transport_diagnostic diagnostic{};
        diagnostic.struct_size = sizeof(diagnostic);
        diagnostic.abi_version = GENERATIVEQC_ABI_VERSION;
        const auto status =
            generativeqc_batch_get_ks_transport_diagnostic(owner, index, &diagnostic);
        if (status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED) {
          staged_transport[index] = {};
        } else if (status != GENERATIVEQC_STATUS_SUCCESS) {
          return status;
        } else {
          staged_transport[index] = diagnostic;
        }
      }
    }

    generativeqc_precision_seed_receipt_v1 staged_receipt{
        sizeof(generativeqc_precision_seed_receipt_v1),
        GENERATIVEQC_ABI_VERSION,
        0,
        0,
        history->value.total_numeric_bytes(),
        0,
        0};
    if (warm_enabled) {
      history->value.commit_capture(slot, std::move(staged_capture));
      const auto* entry = history->value.entry(slot);
      staged_receipt = {sizeof(generativeqc_precision_seed_receipt_v1),
                        GENERATIVEQC_ABI_VERSION,
                        entry->numeric_bytes,
                        entry->largest_density_bytes,
                        history->value.total_numeric_bytes(),
                        1,
                        entry->identity == key};
    } else {
      history->value.drop(slot);
      staged_receipt.total_numeric_bytes = history->value.total_numeric_bytes();
    }
    generativeqc_batch_destroy(owner);
    *batch = nullptr;
    if (replay) history->replay = std::move(replay);
    *receipt = staged_receipt;
    if (transport) std::copy(staged_transport.begin(), staged_transport.end(), transport);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}
}  // namespace

extern "C" uint64_t generativeqc_internal_precision_seed_history_replay_bytes_v1(
    const generativeqc_batch* batch) {
  if (!batch || !batch->context) return 0;
  try {
    std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
    return candidate_replay_bytes(batch);
  } catch (...) {
    return 0;
  }
}

extern "C" generativeqc_status generativeqc_internal_precision_seed_history_suspend_replay_v1(
    generativeqc_precision_seed_history* history, generativeqc_batch** batch, const char* identity,
    uint64_t capture_envelope, uint64_t replay_envelope,
    generativeqc_precision_seed_receipt_v1* receipt,
    generativeqc_ks_transport_diagnostic* transport, uint32_t count) {
  if (!transport || !count || !replay_envelope) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  return suspend_precision_seed_batch(history, 0, batch, identity, capture_envelope, receipt,
                                      transport, count, replay_envelope);
}

extern "C" generativeqc_status generativeqc_internal_precision_seed_history_resume_v1(
    generativeqc_precision_seed_history* history, generativeqc_context* context,
    const char* identity, uint32_t expected_present, uint32_t warm_updates,
    generativeqc_batch** batch) {
  if (!history || !history->replay || !context || !identity || !batch || *batch ||
      expected_present > 1 || warm_updates > 1)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto& replay = *history->replay;
  if (replay.context != context || replay.identity != identity)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  try {
    std::lock_guard<std::recursive_mutex> lock(context->mutex);
    const auto* seed = history->value.entry(0);
    if ((seed != nullptr) != (expected_present != 0) || (seed && seed->identity != identity))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    generativeqc::runtime::DeviceResourceScope scope(replay.ledger);
    auto owner = std::make_unique<generativeqc_batch>();
    owner->context = context;
    owner->flags = replay.flags;
    owner->resource_ledger = replay.ledger;
    owner->atom_counts = replay.atom_counts;
    const auto count = owner->atom_counts.size();
    owner->last_fock_builds.resize(count);
    owner->item_failure_details.resize(count);
    owner->precision.resize(count);
    owner->incremental_direct_jk.resize(count);
    owner->precision_work.resize(count);
    owner->scf_diagnostics.resize(count);
    owner->spin_squared.resize(count);
    owner->gfn2_periodic_energy_diagnostics.resize(count);
    owner->gfn2_scc_states.resize(count);
    owner->ks_diagnostics.resize(count);
    owner->initial_guesses.resize(count);
    owner->dispersion.resize(count);
    owner->external_point_forces.resize(count);
    owner->mulliken_charges.resize(count);
    owner->qmmm_result_available.assign(count, 0u);
    owner->plan = replay.prepare();
    for (std::size_t index = 0; index < count; ++index)
      if (owner->plan->supported_properties(index) != replay.properties[index])
        return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    auto status = generativeqc_batch_set_warm_start_updates(owner.get(), warm_updates);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (replay.flags & GENERATIVEQC_BATCH_ENABLE_WARM_STARTS) {
      status =
          history->value.restore_candidate_and_consume(owner.get(), identity, expected_present);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    } else if (expected_present) {
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    history->replay.reset();
    *batch = owner.release();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

extern "C" generativeqc_status generativeqc_internal_precision_seed_history_prepare_auditor_v1(
    generativeqc_precision_seed_history* history, generativeqc_context* context,
    const char* candidate_identity, uint32_t index, uint32_t role, const double* coordinates,
    uint64_t coordinate_count, generativeqc_precision_audit_controls_v1* controls,
    generativeqc_batch** batch) {
  if (!history || !context || !candidate_identity || !batch || *batch || !coordinates ||
      !coordinate_count || !controls ||
      role > GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_FALLBACK_VERIFICATION)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(controls)) return GENERATIVEQC_STATUS_ABI_MISMATCH;

  try {
    std::lock_guard<std::recursive_mutex> lock(context->mutex);
    const auto& replay = history->replay;
    if (!replay || !replay->prepare_auditor) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    if (replay->context != context || replay->identity != candidate_identity)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    if (index >= replay->atom_counts.size()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    const auto expected_coordinates =
        static_cast<uint64_t>(replay->atom_counts[index]) * uint64_t{3};
    if (coordinate_count != expected_coordinates || coordinate_count > SIZE_MAX / sizeof(double))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    const auto expected_properties = replay->properties[index];
    if (expected_properties && !(*expected_properties & GENERATIVEQC_PROPERTY_ENERGY))
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    generativeqc::runtime::DeviceResourceScope resources(replay->ledger);
    generativeqc::methods::detail::KsAuditControls staged_controls{};
    auto staged_plan = replay->prepare_auditor(
        index, role,
        std::span<const double>(coordinates, static_cast<std::size_t>(coordinate_count)),
        staged_controls);
    if (!staged_plan || staged_plan->size() != 1) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const auto staged_properties = staged_plan->supported_properties(0);
    if (expected_properties) {
      if (!staged_properties || (*staged_properties & *expected_properties) != *expected_properties)
        return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    } else if (staged_properties.has_value()) {
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    if (staged_controls.role != role || !std::isfinite(staged_controls.energy_tolerance) ||
        !std::isfinite(staged_controls.density_tolerance) ||
        !std::isfinite(staged_controls.screening_tolerance) ||
        staged_controls.energy_tolerance <= 0.0 || staged_controls.density_tolerance <= 0.0 ||
        staged_controls.screening_tolerance <= 0.0)
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;

    auto owner = std::make_unique<generativeqc_batch>();
    owner->context = context;
    owner->resource_ledger = replay->ledger;
    owner->flags = replay->flags;
    owner->atom_counts = {replay->atom_counts[index]};
    owner->last_fock_builds.resize(1);
    owner->item_failure_details.resize(1);
    owner->precision.resize(1);
    owner->incremental_direct_jk.resize(1);
    owner->precision_work.resize(1);
    owner->scf_diagnostics.resize(1);
    owner->spin_squared.resize(1);
    owner->gfn2_periodic_energy_diagnostics.resize(1);
    owner->gfn2_scc_states.resize(1);
    owner->ks_diagnostics.resize(1);
    owner->initial_guesses.resize(1);
    owner->dispersion.resize(1);
    owner->external_point_forces.resize(1);
    owner->mulliken_charges.resize(1);
    owner->qmmm_result_available.assign(1, 0u);
    owner->plan = std::move(staged_plan);

    const generativeqc_precision_audit_controls_v1 staged_descriptor{
        sizeof(generativeqc_precision_audit_controls_v1),
        GENERATIVEQC_ABI_VERSION,
        staged_controls.role,
        0,
        staged_controls.energy_tolerance,
        staged_controls.density_tolerance,
        staged_controls.screening_tolerance};
    *controls = staged_descriptor;
    *batch = owner.release();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

extern "C" generativeqc_status generativeqc_internal_precision_seed_history_suspend_v1(
    generativeqc_precision_seed_history* history, generativeqc_batch** batch, const char* identity,
    uint64_t capture_envelope, generativeqc_precision_seed_receipt_v1* receipt,
    generativeqc_ks_transport_diagnostic* transport, uint32_t count) {
  if (!transport || count == 0) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  return suspend_precision_seed_batch(history, 0, batch, identity, capture_envelope, receipt,
                                      transport, count);
}

extern "C" generativeqc_status generativeqc_internal_precision_seed_history_suspend_audit_v1(
    generativeqc_precision_seed_history* history, uint32_t slot, generativeqc_batch** batch,
    const char* identity, uint64_t capture_envelope,
    generativeqc_precision_seed_receipt_v1* receipt) {
  if (slot == 0) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  return suspend_precision_seed_batch(history, slot, batch, identity, capture_envelope, receipt,
                                      nullptr, 1);
}

extern "C" generativeqc_status generativeqc_internal_precision_seed_history_audit_action_v1(
    generativeqc_precision_seed_history* history, uint32_t slot, uint32_t role,
    const char* identity, generativeqc_precision_audit_seed_action_v1* output) {
  if (!history || !identity || !output || slot == 0 || !history->value.valid(slot) ||
      identity[0] == '\0' || role > GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_FALLBACK_VERIFICATION)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(output)) return GENERATIVEQC_STATUS_ABI_MISMATCH;

  const auto result = history->value.audit_action(slot, role, identity);
  *output = result;
  return GENERATIVEQC_STATUS_SUCCESS;
}

extern "C" void generativeqc_internal_precision_seed_history_destroy_v1(
    generativeqc_precision_seed_history* history) {
  delete history;
}
