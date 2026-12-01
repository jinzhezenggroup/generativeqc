#include <array>
#include <cstring>
#include <memory>
#include <optional>
#include <thread>

#include "api/handles.hpp"
#include "api/precision_paired_seed_lease.h"
#include "generativeqc/warm_seed.h"
#include "methods/batch_capabilities.hpp"
#include "native_test_require.hpp"
#include "runtime/resource_ledger.hpp"

namespace {
using namespace generativeqc;

struct WithoutSeeds : methods::PreparedBatch {
  std::size_t size() const noexcept override { return 2; }
  std::vector<methods::BatchItemResult> execute_impl(const methods::Coordinates&, bool) override {
    throw std::runtime_error("snapshot transport executed science");
  }
};

/** Failures exercise publication/ownership boundaries, not implementation spelling. */
struct WithSeeds : WithoutSeeds, methods::BatchWarmStarts {
  std::size_t dimensions[2]{4, 18};
  std::vector<std::optional<scf::HfWarmState>> states{
      scf::HfWarmState{{1, 0, 0, 1}, {0, 0, -0.7, 0, 0, 0.7}, -1, 1e-12, 1e-9, 8}, std::nullopt};
  bool forbid_export{}, fail_first_export{}, fail_second_export{}, reject_restore{};
  std::size_t validation_allowance{};
  std::size_t warm_density_size(std::size_t i) const override { return dimensions[i]; }
  const std::optional<scf::HfWarmState>& warm_state(std::size_t i) const override {
    if (forbid_export) throw std::runtime_error("unadmitted seed materialization");
    if (fail_first_export && i == 0) throw std::bad_alloc();
    if (fail_second_export && i == 1) throw std::bad_alloc();
    return states.at(i);
  }
  void clear_warm_starts() override { states.assign(2, std::nullopt); }
  void restore_warm_states(std::vector<std::optional<scf::HfWarmState>> value) override {
    // A shape-only provider lease exercises real admission without a GPU.
    std::optional<runtime::DeviceProviderAllowance> allowance;
    if (validation_allowance) allowance.emplace(0, validation_allowance);
    if (reject_restore) throw std::invalid_argument("physical seed validation failed");
    for (std::size_t i = 0; i < value.size(); ++i)
      if (value[i]) states[i].swap(value[i]);
  }
  void set_warm_start_updates(bool) override {
    throw std::runtime_error("unexpected policy change");
  }
};

struct WithTransport : WithSeeds, methods::BatchKsTransportDiagnostics {
  std::array<std::optional<methods::KsTransportDiagnostic>, 2> diagnostics;
  std::size_t throw_index{2};

  std::optional<methods::KsTransportDiagnostic> ks_transport_diagnostic(
      std::size_t index) const override {
    if (index == throw_index) throw std::runtime_error("transport query failed");
    return diagnostics.at(index);
  }
};

struct SingleWithSeeds : WithSeeds {
  std::size_t size() const noexcept override { return 1; }
};

using Snapshot = std::unique_ptr<generativeqc_warm_seed_snapshot,
                                 decltype(&generativeqc_warm_seed_snapshot_destroy)>;
}  // namespace

int main() {
  Snapshot snapshot(nullptr, generativeqc_warm_seed_snapshot_destroy);
  {
    generativeqc_context context;
    generativeqc_batch source;
    source.context = &context;
    source.atom_counts = {2, 3};
    source.flags = GENERATIVEQC_BATCH_ENABLE_WARM_STARTS;
    auto plan = std::make_unique<WithSeeds>();
    auto* owner = plan.get();
    source.plan = std::move(plan);
    generativeqc_warm_seed_snapshot_info_v1 info{sizeof(info), GENERATIVEQC_ABI_VERSION};
    info.numeric_bytes = 991;
    const auto before = info;
    auto* sentinel = reinterpret_cast<generativeqc_warm_seed_snapshot*>(std::uintptr_t{1});
    auto* output = sentinel;
    owner->forbid_export = true;
    require_test(generativeqc_batch_capture_warm_seeds_v1(&source, 295, &info, &output) ==
                 GENERATIVEQC_STATUS_OUT_OF_MEMORY);
    require_test(output == sentinel && std::memcmp(&info, &before, sizeof(info)) == 0);
    owner->forbid_export = false;
    owner->fail_second_export = true;
    require_test(generativeqc_batch_capture_warm_seeds_v1(&source, 296, &info, &output) ==
                 GENERATIVEQC_STATUS_OUT_OF_MEMORY);
    require_test(output == sentinel && std::memcmp(&info, &before, sizeof(info)) == 0);
    owner->fail_second_export = false;
    require_test(generativeqc_batch_capture_warm_seeds_v1(&source, 296, &info, &output) == 0);
    snapshot.reset(output);
    require_test(info.system_count == 2 && info.numeric_bytes == 80 &&
                 info.largest_density_bytes == 32);
    owner->states[0]->density[0] = 9;
    owner->clear_warm_starts();
    // A cold capture still requires the conservative all-slot envelope, while
    // its actual retained numeric receipt correctly reports zero.
    generativeqc_warm_seed_snapshot* cold{};
    require_test(generativeqc_batch_capture_warm_seeds_v1(&source, 296, &info, &cold) == 0);
    require_test(info.numeric_bytes == 0 && info.largest_density_bytes == 0);
    generativeqc_warm_seed_snapshot_destroy(cold);
    info.abi_version += 1;
    require_test(generativeqc_batch_capture_warm_seeds_v1(&source, 296, &info, &output) ==
                 GENERATIVEQC_STATUS_ABI_MISMATCH);
    info.abi_version -= 1;
    source.plan = std::make_unique<WithoutSeeds>();
    require_test(generativeqc_batch_capture_warm_seeds_v1(&source, 296, &info, &output) ==
                 GENERATIVEQC_STATUS_NOT_IMPLEMENTED);
  }
  // Source plan and context are gone. Read-only views are independently owned.
  generativeqc_warm_seed_view_v1 view{sizeof(view), GENERATIVEQC_ABI_VERSION};
  require_test(generativeqc_warm_seed_snapshot_read_v1(snapshot.get(), 0, &view) == 0);
  require_test(view.present && view.density_count == 4 && view.coordinate_count == 6);
  require_test(view.density[0] == 1 && view.coordinates[2] == -0.7 && view.energy == -1);
  const auto before = view;
  require_test(generativeqc_warm_seed_snapshot_read_v1(snapshot.get(), 2, &view) ==
               GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  require_test(std::memcmp(&view, &before, sizeof(view)) == 0);
  require_test(generativeqc_warm_seed_snapshot_read_v1(snapshot.get(), 1, &view) == 0);
  require_test(!view.present && !view.density && !view.coordinates && !view.density_count);
  auto reader = [&] {
    for (int i = 0; i != 64; ++i) {
      generativeqc_warm_seed_view_v1 local{sizeof(local), GENERATIVEQC_ABI_VERSION};
      require_test(generativeqc_warm_seed_snapshot_read_v1(snapshot.get(), 0, &local) == 0);
      require_test(local.density[0] == 1);
    }
  };
  std::thread first(reader), second(reader);
  first.join();
  second.join();

  generativeqc_context context;
  generativeqc_batch target;
  target.context = &context;
  target.atom_counts = {2, 3};
  target.flags = GENERATIVEQC_BATCH_ENABLE_WARM_STARTS;
  auto plan = std::make_unique<WithSeeds>();
  auto* owner = plan.get();
  owner->states[0]->density[0] = 7;
  target.plan = std::move(plan);
  owner->dimensions[0] = 9;
  require_test(generativeqc_batch_restore_warm_seeds_v1(&target, snapshot.get()) ==
               GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  require_test(owner->states[0]->density[0] == 7);
  owner->dimensions[0] = 4;
  owner->reject_restore = true;
  require_test(generativeqc_batch_restore_warm_seeds_v1(&target, snapshot.get()) ==
               GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  require_test(owner->states[0]->density[0] == 7);
  owner->reject_restore = false;
  target.resource_ledger = std::make_shared<runtime::DeviceResourceLedger>();
  target.resource_ledger->limit = 15;
  owner->validation_allowance = 16;
  require_test(generativeqc_batch_restore_warm_seeds_v1(&target, snapshot.get()) ==
               GENERATIVEQC_STATUS_OUT_OF_MEMORY);
  require_test(owner->states[0]->density[0] == 7 && target.resource_ledger->rejected > 0);
  require_test(target.resource_ledger->provider_reserved == 0 && !target.resource_ledger->active);
  target.resource_ledger->limit = 16;
  for (int replay = 0; replay != 2; ++replay) {
    require_test(generativeqc_batch_restore_warm_seeds_v1(&target, snapshot.get()) == 0);
    require_test(owner->states[0]->density[0] == 1);
    require_test(target.resource_ledger->provider_reservation_peak == 16);
    require_test(target.resource_ledger->provider_reserved == 0 && !target.resource_ledger->active);
    owner->clear_warm_starts();
  }
  require_test(generativeqc_batch_restore_warm_seeds_v1(nullptr, snapshot.get()) ==
               GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  generativeqc_warm_seed_snapshot_destroy(nullptr);

  {
    generativeqc_context source_context;
    generativeqc_batch source;
    source.context = &source_context;
    source.atom_counts = {2, 3};
    source.flags = GENERATIVEQC_BATCH_ENABLE_WARM_STARTS;
    auto plan = std::make_unique<WithSeeds>();
    auto* provider = plan.get();
    source.plan = std::move(plan);

    using History =
        std::unique_ptr<generativeqc_precision_seed_history,
                        decltype(&generativeqc_internal_precision_seed_history_destroy_v1)>;
    const auto make_history = [](uint64_t capacity) {
      generativeqc_precision_seed_history* handle = nullptr;
      require_test(generativeqc_internal_precision_seed_history_create_v1(1, capacity, &handle) ==
                   0);
      return History(handle, generativeqc_internal_precision_seed_history_destroy_v1);
    };
    generativeqc_precision_seed_receipt_v1 receipt{sizeof(receipt), GENERATIVEQC_ABI_VERSION};
    const auto apply = [&](const History& history, uint32_t action, uint32_t slot,
                           const char* identity) {
      return generativeqc_internal_precision_seed_history_apply_v1(
          history.get(), action, slot, &source, identity, 296, &receipt);
    };
    constexpr auto capture = GENERATIVEQC_PRECISION_SEED_CAPTURE;
    constexpr auto query = GENERATIVEQC_PRECISION_SEED_QUERY;
    constexpr auto restore = GENERATIVEQC_PRECISION_SEED_RESTORE;
    constexpr auto drop = GENERATIVEQC_PRECISION_SEED_DROP;

    for (uint64_t capacity : {591, 592}) {
      auto history = make_history(capacity);
      require_test(apply(history, capture, 0, "candidate/topology") == 0);
      require_test(receipt.numeric_bytes == 80 && receipt.identity_matches);
      provider->forbid_export = capacity == 591;
      require_test(
          apply(history, capture, 1, "audit/topology") ==
          (capacity == 591 ? GENERATIVEQC_STATUS_OUT_OF_MEMORY : GENERATIVEQC_STATUS_SUCCESS));
      provider->forbid_export = false;
      require_test(apply(history, query, 1, "audit/topology") == 0);
      require_test(receipt.present == (capacity == 592));
      if (capacity == 592) {
        // Replacing the optional lease cannot borrow its live 80 bytes.
        provider->forbid_export = true;
        require_test(apply(history, capture, 1, "audit/new") == GENERATIVEQC_STATUS_OUT_OF_MEMORY);
        provider->forbid_export = false;
        require_test(apply(history, query, 1, "audit/topology") == 0 && receipt.identity_matches);
        require_test(apply(history, drop, 0, nullptr) == 0 && receipt.total_numeric_bytes == 80);
        require_test(apply(history, capture, 0, "candidate/topology") == 0);
      }
    }

    auto history = make_history(672);
    require_test(apply(history, capture, 0, "candidate/topology") == 0);
    provider->states[0]->density[0] = 2;
    require_test(apply(history, capture, 1, "audit/topology") == 0);
    provider->fail_second_export = true;
    require_test(apply(history, capture, 1, "audit/new") == GENERATIVEQC_STATUS_OUT_OF_MEMORY);
    provider->fail_second_export = false;
    require_test(apply(history, restore, 0, "audit/topology") ==
                 GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    require_test(apply(history, restore, 1, "audit/different-topology") ==
                 GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    provider->reject_restore = true;
    require_test(apply(history, restore, 1, "audit/topology") ==
                 GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    require_test(apply(history, query, 1, "audit/topology") == 0 && receipt.identity_matches);
    provider->reject_restore = false;
    require_test(apply(history, restore, 0, "candidate/topology") == 0);
    require_test(provider->states[0]->density[0] == 1);
    require_test(apply(history, restore, 1, "audit/topology") == 0);
    require_test(provider->states[0]->density[0] == 2 && receipt.total_numeric_bytes == 160);
  }

  {
    generativeqc_context source_context;
    generativeqc_batch source;
    source.context = &source_context;
    source.atom_counts = {2, 3};
    source.flags = GENERATIVEQC_BATCH_ENABLE_WARM_STARTS;
    auto plan = std::make_unique<WithSeeds>();
    auto* provider = plan.get();
    source.plan = std::move(plan);

    generativeqc_precision_seed_history* raw_history = nullptr;
    require_test(generativeqc_internal_precision_seed_history_create_v1(1, 672, &raw_history) == 0);
    using History =
        std::unique_ptr<generativeqc_precision_seed_history,
                        decltype(&generativeqc_internal_precision_seed_history_destroy_v1)>;
    History history(raw_history, generativeqc_internal_precision_seed_history_destroy_v1);
    generativeqc_precision_seed_receipt_v1 seed_receipt{sizeof(seed_receipt),
                                                        GENERATIVEQC_ABI_VERSION};
    require_test(generativeqc_internal_precision_seed_history_apply_v1(
                     history.get(), GENERATIVEQC_PRECISION_SEED_CAPTURE, 0, &source,
                     "candidate/model", 296, &seed_receipt) == GENERATIVEQC_STATUS_SUCCESS);

    generativeqc_precision_audit_seed_action_v1 action{sizeof(action), GENERATIVEQC_ABI_VERSION};
    const auto query_action = [&](std::uint32_t slot, std::uint32_t role, const char* identity,
                                  generativeqc_precision_audit_seed_action_v1* output) {
      return generativeqc_internal_precision_seed_history_audit_action_v1(history.get(), slot, role,
                                                                          identity, output);
    };
    require_test(query_action(1, GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_AUDIT, "audit/model",
                              &action) == GENERATIVEQC_STATUS_SUCCESS);
    require_test(action.policy_version == 1 &&
                 action.action == GENERATIVEQC_PRECISION_AUDIT_SEED_ACTION_COLD);

    provider->states[0]->density[0] = 2;
    require_test(generativeqc_internal_precision_seed_history_apply_v1(
                     history.get(), GENERATIVEQC_PRECISION_SEED_CAPTURE, 1, &source, "audit/model",
                     296, &seed_receipt) == GENERATIVEQC_STATUS_SUCCESS);
    provider->states[0]->density[0] = 7;

    require_test(query_action(1, GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_AUDIT, "audit/model",
                              &action) == GENERATIVEQC_STATUS_SUCCESS);
    require_test(action.action == GENERATIVEQC_PRECISION_AUDIT_SEED_ACTION_RESTORE);
    require_test(provider->states[0]->density[0] == 7);
    require_test(query_action(1, GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_FALLBACK_VERIFICATION,
                              "audit/model", &action) == GENERATIVEQC_STATUS_SUCCESS);
    require_test(action.action == GENERATIVEQC_PRECISION_AUDIT_SEED_ACTION_KEEP_COLD);
    require_test(provider->states[0]->density[0] == 7);
    require_test(query_action(1, GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_AUDIT, "audit/other-model",
                              &action) == GENERATIVEQC_STATUS_SUCCESS);
    require_test(action.action == GENERATIVEQC_PRECISION_AUDIT_SEED_ACTION_DROP_STALE);
    require_test(provider->states[0]->density[0] == 7);

    require_test(generativeqc_internal_precision_seed_history_apply_v1(
                     history.get(), GENERATIVEQC_PRECISION_SEED_QUERY, 1, nullptr, "audit/model", 0,
                     &seed_receipt) == GENERATIVEQC_STATUS_SUCCESS);
    require_test(seed_receipt.present && seed_receipt.identity_matches &&
                 seed_receipt.numeric_bytes == 80 && seed_receipt.total_numeric_bytes == 160);
    require_test(generativeqc_internal_precision_seed_history_apply_v1(
                     history.get(), GENERATIVEQC_PRECISION_SEED_RESTORE, 1, &source, "audit/model",
                     0, &seed_receipt) == GENERATIVEQC_STATUS_SUCCESS);
    require_test(provider->states[0]->density[0] == 2);

    const auto before_error = action;
    require_test(query_action(0, GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_AUDIT, "candidate/model",
                              &action) == GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    require_test(std::memcmp(&action, &before_error, sizeof(action)) == 0);
    require_test(query_action(2, GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_AUDIT, "audit/model",
                              &action) == GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    require_test(std::memcmp(&action, &before_error, sizeof(action)) == 0);
    require_test(query_action(1, 99, "audit/model", &action) ==
                 GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    require_test(std::memcmp(&action, &before_error, sizeof(action)) == 0);
    require_test(query_action(1, GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_AUDIT, "", &action) ==
                 GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    require_test(std::memcmp(&action, &before_error, sizeof(action)) == 0);
    require_test(query_action(1, GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_AUDIT, nullptr, &action) ==
                 GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    require_test(std::memcmp(&action, &before_error, sizeof(action)) == 0);
    auto incompatible = before_error;
    ++incompatible.abi_version;
    const auto before_incompatible = incompatible;
    require_test(query_action(1, GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_AUDIT, "audit/model",
                              &incompatible) == GENERATIVEQC_STATUS_ABI_MISMATCH);
    require_test(std::memcmp(&incompatible, &before_incompatible, sizeof(incompatible)) == 0);
  }

  {
    generativeqc_context context;
    generativeqc_batch prior;
    prior.context = &context;
    prior.atom_counts = {2, 3};
    prior.flags = GENERATIVEQC_BATCH_ENABLE_WARM_STARTS;
    auto prior_plan = std::make_unique<WithSeeds>();
    prior_plan->states[0]->density[0] = 4;
    prior.plan = std::move(prior_plan);

    using History =
        std::unique_ptr<generativeqc_precision_seed_history,
                        decltype(&generativeqc_internal_precision_seed_history_destroy_v1)>;
    generativeqc_precision_seed_history* raw_history = nullptr;
    require_test(generativeqc_internal_precision_seed_history_create_v1(1, 672, &raw_history) ==
                 GENERATIVEQC_STATUS_SUCCESS);
    History history(raw_history, generativeqc_internal_precision_seed_history_destroy_v1);
    generativeqc_precision_seed_receipt_v1 receipt{sizeof(receipt), GENERATIVEQC_ABI_VERSION};
    require_test(generativeqc_internal_precision_seed_history_apply_v1(
                     history.get(), GENERATIVEQC_PRECISION_SEED_CAPTURE, 0, &prior, "candidate/old",
                     296, &receipt) == GENERATIVEQC_STATUS_SUCCESS);

    const auto make_transport_batch = [&](double first_density, bool throw_on_query) {
      auto* batch = new generativeqc_batch();
      batch->context = &context;
      batch->atom_counts = {2, 3};
      batch->flags = GENERATIVEQC_BATCH_ENABLE_WARM_STARTS;
      auto plan = std::make_unique<WithTransport>();
      plan->states[0]->density[0] = first_density;
      if (throw_on_query)
        plan->throw_index = 1;
      else {
        plan->diagnostics[0] = methods::KsTransportDiagnostic{11, 12, 13, 14, 0, 0, 15, 16, 17};
      }
      batch->plan = std::move(plan);
      return batch;
    };
    const auto initialize_outputs =
        [](generativeqc_precision_seed_receipt_v1& output_receipt,
           std::array<generativeqc_ks_transport_diagnostic, 2>& output) {
          output_receipt = {sizeof(output_receipt), GENERATIVEQC_ABI_VERSION, 101, 102, 103, 1, 1};
          for (auto& item : output) {
            item = {sizeof(item), GENERATIVEQC_ABI_VERSION, 201, 202, 203, 204, 205, 206, 207};
          }
        };
    const auto require_old_history = [&] {
      generativeqc_precision_seed_receipt_v1 query{sizeof(query), GENERATIVEQC_ABI_VERSION};
      require_test(generativeqc_internal_precision_seed_history_apply_v1(
                       history.get(), GENERATIVEQC_PRECISION_SEED_QUERY, 0, nullptr,
                       "candidate/old", 0, &query) == GENERATIVEQC_STATUS_SUCCESS);
      require_test(query.present && query.identity_matches && query.numeric_bytes == 80 &&
                   query.total_numeric_bytes == 80);
    };

    {
      auto* candidate = make_transport_batch(7, false);
      receipt = {sizeof(receipt), GENERATIVEQC_ABI_VERSION, 91, 92, 93, 1, 1};
      const auto before_receipt = receipt;
      require_test(generativeqc_internal_precision_seed_history_suspend_v1(
                       history.get(), &candidate, "candidate/null-transport", 296, &receipt,
                       nullptr, 2) == GENERATIVEQC_STATUS_INVALID_ARGUMENT);
      require_test(candidate != nullptr &&
                   std::memcmp(&receipt, &before_receipt, sizeof(receipt)) == 0);
      generativeqc_batch_destroy(candidate);
    }

    {
      auto* candidate = make_transport_batch(8, false);
      std::array<generativeqc_ks_transport_diagnostic, 2> transport{};
      initialize_outputs(receipt, transport);
      const auto before_receipt = receipt;
      const auto before_transport = transport;
      require_test(generativeqc_internal_precision_seed_history_suspend_v1(
                       history.get(), &candidate, "candidate/capacity-failure", 295, &receipt,
                       transport.data(), static_cast<std::uint32_t>(transport.size())) ==
                   GENERATIVEQC_STATUS_OUT_OF_MEMORY);
      require_test(candidate != nullptr &&
                   std::memcmp(&receipt, &before_receipt, sizeof(receipt)) == 0 &&
                   std::memcmp(transport.data(), before_transport.data(), sizeof(transport)) == 0);
      generativeqc_warm_seed_capacity_v1 capacity{sizeof(capacity), GENERATIVEQC_ABI_VERSION};
      require_test(generativeqc_batch_query_warm_seed_capacity_v1(candidate, &capacity) ==
                   GENERATIVEQC_STATUS_SUCCESS);
      require_old_history();
      generativeqc_batch_destroy(candidate);
    }

    {
      auto* candidate = make_transport_batch(9, true);
      std::array<generativeqc_ks_transport_diagnostic, 2> transport{};
      initialize_outputs(receipt, transport);
      const auto before_receipt = receipt;
      const auto before_transport = transport;
      const auto status = generativeqc_internal_precision_seed_history_suspend_v1(
          history.get(), &candidate, "candidate/diagnostic-failure", 296, &receipt,
          transport.data(), static_cast<std::uint32_t>(transport.size()));
      require_test(status != GENERATIVEQC_STATUS_SUCCESS);
      require_test(candidate != nullptr &&
                   std::memcmp(&receipt, &before_receipt, sizeof(receipt)) == 0 &&
                   std::memcmp(transport.data(), before_transport.data(), sizeof(transport)) == 0);
      generativeqc_warm_seed_capacity_v1 capacity{sizeof(capacity), GENERATIVEQC_ABI_VERSION};
      require_test(generativeqc_batch_query_warm_seed_capacity_v1(candidate, &capacity) ==
                   GENERATIVEQC_STATUS_SUCCESS);
      require_old_history();
      generativeqc_batch_destroy(candidate);
    }

    auto* candidate = make_transport_batch(10, false);
    std::array<generativeqc_ks_transport_diagnostic, 2> transport{};
    initialize_outputs(receipt, transport);
    require_test(generativeqc_internal_precision_seed_history_suspend_v1(
                     history.get(), &candidate, "candidate/new", 296, &receipt, transport.data(),
                     static_cast<std::uint32_t>(transport.size())) == GENERATIVEQC_STATUS_SUCCESS);
    require_test(candidate == nullptr && receipt.present && receipt.identity_matches &&
                 receipt.numeric_bytes == 80 && receipt.total_numeric_bytes == 80);
    require_test(transport[0].abi_version == GENERATIVEQC_ABI_VERSION &&
                 transport[0].setup_h2d_bytes == 11 && transport[0].density_h2d_bytes == 12 &&
                 transport[0].scalar_d2h_bytes == 13 && transport[0].matrix_d2h_bytes == 14 &&
                 transport[0].synchronizations == 15 && transport[0].iterations == 16 &&
                 transport[0].occupation_stabilized_proposals == 17);
    require_test(transport[1].abi_version == 0 && transport[1].struct_size == 0);

    generativeqc_batch target;
    target.context = &context;
    target.atom_counts = {2, 3};
    target.flags = GENERATIVEQC_BATCH_ENABLE_WARM_STARTS;
    auto target_plan = std::make_unique<WithSeeds>();
    auto* target_owner = target_plan.get();
    target_owner->states[0]->density[0] = 7;
    target.plan = std::move(target_plan);
    require_test(generativeqc_internal_precision_seed_history_apply_v1(
                     history.get(), GENERATIVEQC_PRECISION_SEED_RESTORE, 0, &target,
                     "candidate/new", 0, &receipt) == GENERATIVEQC_STATUS_SUCCESS);
    require_test(target_owner->states[0]->density[0] == 10);

    const auto before_receipt = receipt;
    const auto before_transport = transport;
    require_test(generativeqc_internal_precision_seed_history_suspend_v1(
                     history.get(), &candidate, "candidate/new", 296, &receipt, transport.data(),
                     static_cast<std::uint32_t>(transport.size())) ==
                 GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    require_test(candidate == nullptr &&
                 std::memcmp(&receipt, &before_receipt, sizeof(receipt)) == 0 &&
                 std::memcmp(transport.data(), before_transport.data(), sizeof(transport)) == 0);
  }

  {
    generativeqc_context context;
    generativeqc_batch candidate;
    candidate.context = &context;
    candidate.atom_counts = {2, 3};
    candidate.flags = GENERATIVEQC_BATCH_ENABLE_WARM_STARTS;
    candidate.plan = std::make_unique<WithSeeds>();

    using History =
        std::unique_ptr<generativeqc_precision_seed_history,
                        decltype(&generativeqc_internal_precision_seed_history_destroy_v1)>;
    generativeqc_precision_seed_history* raw_history = nullptr;
    require_test(generativeqc_internal_precision_seed_history_create_v1(1, 456, &raw_history) ==
                 GENERATIVEQC_STATUS_SUCCESS);
    History history(raw_history, generativeqc_internal_precision_seed_history_destroy_v1);
    generativeqc_precision_seed_receipt_v1 receipt{sizeof(receipt), GENERATIVEQC_ABI_VERSION};
    require_test(generativeqc_internal_precision_seed_history_apply_v1(
                     history.get(), GENERATIVEQC_PRECISION_SEED_CAPTURE, 0, &candidate,
                     "candidate/model", 296, &receipt) == GENERATIVEQC_STATUS_SUCCESS);

    const auto make_audit_batch = [&](double density, bool fail_export) {
      auto* batch = new generativeqc_batch();
      batch->context = &context;
      batch->atom_counts = {2};
      batch->flags = GENERATIVEQC_BATCH_ENABLE_WARM_STARTS;
      auto plan = std::make_unique<SingleWithSeeds>();
      plan->states[0]->density[0] = density;
      plan->fail_first_export = fail_export;
      batch->plan = std::move(plan);
      return batch;
    };
    const auto query_audit = [&](const char* identity,
                                 generativeqc_precision_seed_receipt_v1* output) {
      return generativeqc_internal_precision_seed_history_apply_v1(
          history.get(), GENERATIVEQC_PRECISION_SEED_QUERY, 1, nullptr, identity, 0, output);
    };

    auto* first_audit = make_audit_batch(2, false);
    require_test(generativeqc_internal_precision_seed_history_suspend_audit_v1(
                     history.get(), 1, &first_audit, "audit/old-model", 80, &receipt) ==
                 GENERATIVEQC_STATUS_SUCCESS);
    require_test(first_audit == nullptr && receipt.present && receipt.identity_matches &&
                 receipt.numeric_bytes == 80 && receipt.total_numeric_bytes == 160);

    auto* capacity_refused = make_audit_batch(3, false);
    receipt = {sizeof(receipt), GENERATIVEQC_ABI_VERSION, 901, 902, 903, 1, 1};
    const auto before_capacity_receipt = receipt;
    require_test(generativeqc_internal_precision_seed_history_suspend_audit_v1(
                     history.get(), 1, &capacity_refused, "audit/new-model", 79, &receipt) ==
                 GENERATIVEQC_STATUS_OUT_OF_MEMORY);
    require_test(capacity_refused != nullptr &&
                 std::memcmp(&receipt, &before_capacity_receipt, sizeof(receipt)) == 0);
    require_test(query_audit("audit/old-model", &receipt) == GENERATIVEQC_STATUS_SUCCESS &&
                 receipt.present && receipt.identity_matches && receipt.numeric_bytes == 80 &&
                 receipt.total_numeric_bytes == 160);
    generativeqc_batch_destroy(capacity_refused);

    auto* provider_refused = make_audit_batch(3, true);
    receipt = {sizeof(receipt), GENERATIVEQC_ABI_VERSION, 911, 912, 913, 1, 1};
    const auto before_provider_receipt = receipt;
    require_test(generativeqc_internal_precision_seed_history_suspend_audit_v1(
                     history.get(), 1, &provider_refused, "audit/new-model", 80, &receipt) ==
                 GENERATIVEQC_STATUS_OUT_OF_MEMORY);
    require_test(provider_refused != nullptr &&
                 std::memcmp(&receipt, &before_provider_receipt, sizeof(receipt)) == 0);
    require_test(query_audit("audit/old-model", &receipt) == GENERATIVEQC_STATUS_SUCCESS &&
                 receipt.present && receipt.identity_matches && receipt.numeric_bytes == 80 &&
                 receipt.total_numeric_bytes == 160);
    generativeqc_batch_destroy(provider_refused);

    auto* replacement = make_audit_batch(4, false);
    require_test(generativeqc_internal_precision_seed_history_suspend_audit_v1(
                     history.get(), 1, &replacement, "audit/new-model", 80, &receipt) ==
                 GENERATIVEQC_STATUS_SUCCESS);
    require_test(replacement == nullptr && receipt.present && receipt.identity_matches &&
                 receipt.numeric_bytes == 80 && receipt.total_numeric_bytes == 160);
    require_test(query_audit("audit/old-model", &receipt) == GENERATIVEQC_STATUS_SUCCESS &&
                 receipt.present && !receipt.identity_matches && receipt.numeric_bytes == 80);
    require_test(query_audit("audit/new-model", &receipt) == GENERATIVEQC_STATUS_SUCCESS &&
                 receipt.present && receipt.identity_matches && receipt.total_numeric_bytes == 160);

    auto* invalid_slot_batch = make_audit_batch(5, false);
    receipt = {sizeof(receipt), GENERATIVEQC_ABI_VERSION, 921, 922, 923, 1, 1};
    const auto before_invalid_slot_receipt = receipt;
    require_test(generativeqc_internal_precision_seed_history_suspend_audit_v1(
                     history.get(), 0, &invalid_slot_batch, "audit/other", 80, &receipt) ==
                 GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    require_test(invalid_slot_batch != nullptr &&
                 std::memcmp(&receipt, &before_invalid_slot_receipt, sizeof(receipt)) == 0);
    generativeqc_batch_destroy(invalid_slot_batch);

    generativeqc_batch restored;
    restored.context = &context;
    restored.atom_counts = {2};
    restored.flags = GENERATIVEQC_BATCH_ENABLE_WARM_STARTS;
    auto restored_plan = std::make_unique<SingleWithSeeds>();
    auto* restored_owner = restored_plan.get();
    restored_owner->states[0]->density[0] = 7;
    restored.plan = std::move(restored_plan);
    require_test(generativeqc_internal_precision_seed_history_apply_v1(
                     history.get(), GENERATIVEQC_PRECISION_SEED_RESTORE, 1, &restored,
                     "audit/new-model", 0, &receipt) == GENERATIVEQC_STATUS_SUCCESS);
    require_test(restored_owner->states[0]->density[0] == 4);
    require_test(generativeqc_internal_precision_seed_history_apply_v1(
                     history.get(), GENERATIVEQC_PRECISION_SEED_RESTORE, 1, &restored,
                     "candidate/model", 0, &receipt) == GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    require_test(restored_owner->states[0]->density[0] == 4);

    generativeqc_precision_seed_history* raw_tight_history = nullptr;
    require_test(generativeqc_internal_precision_seed_history_create_v1(
                     1, 375, &raw_tight_history) == GENERATIVEQC_STATUS_SUCCESS);
    History tight_history(raw_tight_history,
                          generativeqc_internal_precision_seed_history_destroy_v1);
    require_test(generativeqc_internal_precision_seed_history_apply_v1(
                     tight_history.get(), GENERATIVEQC_PRECISION_SEED_CAPTURE, 0, &candidate,
                     "candidate/model", 296, &receipt) == GENERATIVEQC_STATUS_SUCCESS);
    auto* over_combined_capacity = make_audit_batch(6, false);
    receipt = {sizeof(receipt), GENERATIVEQC_ABI_VERSION, 931, 932, 933, 1, 1};
    const auto before_combined_capacity = receipt;
    require_test(generativeqc_internal_precision_seed_history_suspend_audit_v1(
                     tight_history.get(), 1, &over_combined_capacity, "audit/model", 80,
                     &receipt) == GENERATIVEQC_STATUS_OUT_OF_MEMORY);
    require_test(over_combined_capacity != nullptr &&
                 std::memcmp(&receipt, &before_combined_capacity, sizeof(receipt)) == 0);
    require_test(generativeqc_internal_precision_seed_history_apply_v1(
                     tight_history.get(), GENERATIVEQC_PRECISION_SEED_QUERY, 0, nullptr,
                     "candidate/model", 0, &receipt) == GENERATIVEQC_STATUS_SUCCESS);
    require_test(receipt.present && receipt.identity_matches && receipt.total_numeric_bytes == 80);
    require_test(generativeqc_internal_precision_seed_history_apply_v1(
                     tight_history.get(), GENERATIVEQC_PRECISION_SEED_QUERY, 1, nullptr,
                     "audit/model", 0, &receipt) == GENERATIVEQC_STATUS_SUCCESS);
    require_test(!receipt.present && !receipt.identity_matches &&
                 receipt.total_numeric_bytes == 80);
    generativeqc_batch_destroy(over_combined_capacity);
  }
}
