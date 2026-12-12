#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "generativeqc/generativeqc.hpp"
#include "scf/progressive_adaptive.hpp"
#include "scf/progressive_hf.hpp"

extern "C" generativeqc_status generativeqc_progressive_hf_run_v1(
    generativeqc::scf::ProgressiveHFCallback, void*, std::uint64_t*, std::size_t);

namespace {
using Event = generativeqc::scf::ProgressiveHFEvent;
using OperationV2 = generativeqc::scf::ProgressiveHFOperationResultV2;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct Run {
  std::vector<Event> events;
  std::uint32_t source{1}, target{3}, retained{1};
  int failure{-1}, malformed{-1};
};

int callback(void* opaque, std::uint32_t operation, std::uint32_t* output) {
  auto& state = *static_cast<Run*>(opaque);
  const auto event = static_cast<Event>(operation);
  state.events.push_back(event);
  if (static_cast<int>(operation) == state.failure) return 1;
  *output = event == Event::execute_source   ? state.source
            : event == Event::execute_target ? state.target
            : event == Event::retain_target  ? state.retained
                                             : 0;
  if (static_cast<int>(operation) == state.malformed) *output = 32;
  return 0;
}

struct AdoptedRun {
  std::vector<Event> events;
  std::vector<std::string> destroyed;
  std::uint32_t source{1}, target{3}, retained{1};
  int failure{-1};
  bool share_context{};
  bool cleanup_order_valid{true};
};

generativeqc_batch* batch_handle(std::uintptr_t value) {
  return reinterpret_cast<generativeqc_batch*>(value);
}

generativeqc_context* context_handle(std::uintptr_t value) {
  return reinterpret_cast<generativeqc_context*>(value);
}

int callback_v2(void* opaque, std::uint32_t operation, OperationV2* output) {
  auto& state = *static_cast<AdoptedRun*>(opaque);
  const auto event = static_cast<Event>(operation);
  state.events.push_back(event);
  if (event == Event::prepare_source) {
    output->batch = batch_handle(0x101);
    output->context = context_handle(0x102);
  } else if (event == Event::prepare_target) {
    output->batch = batch_handle(0x201);
    output->context = context_handle(state.share_context ? 0x102 : 0x202);
  } else if (event == Event::close_target) {
    state.cleanup_order_valid &= state.destroyed.empty();
  } else if (event == Event::close_source) {
    state.cleanup_order_valid &=
        state.destroyed == (state.share_context
                                ? std::vector<std::string>{"target_batch"}
                                : std::vector<std::string>{"target_batch", "target_context"});
  } else if (event == Event::audit_target) {
    state.cleanup_order_valid &=
        state.destroyed == std::vector<std::string>{"target_batch", "target_context",
                                                    "source_batch", "source_context"};
  }
  if (static_cast<int>(operation) == state.failure) return 1;
  output->flags = event == Event::execute_source   ? state.source
                  : event == Event::execute_target ? state.target
                  : event == Event::retain_target  ? state.retained
                                                   : 0;
  return 0;
}

void destroy_adopted_batch(void* opaque, generativeqc_batch* batch) noexcept {
  auto& state = *static_cast<AdoptedRun*>(opaque);
  const auto value = reinterpret_cast<std::uintptr_t>(batch);
  state.destroyed.push_back(value == 0x101 ? "source_batch" : "target_batch");
}

void destroy_adopted_context(void* opaque, generativeqc_context* context) noexcept {
  auto& state = *static_cast<AdoptedRun*>(opaque);
  const auto value = reinterpret_cast<std::uintptr_t>(context);
  state.destroyed.push_back(value == 0x102 ? "source_context" : "target_context");
}

generativeqc::scf::ProgressiveHFHandleDeleters deleters(AdoptedRun& state) {
  return {&state, destroy_adopted_batch, destroy_adopted_context};
}

bool contains(const Run& run, Event event) {
  for (const auto seen : run.events)
    if (seen == event) return true;
  return false;
}

std::uint64_t event_mask(const std::vector<Event>& events) {
  std::uint64_t mask{};
  for (const auto event : events) mask |= std::uint64_t{1} << static_cast<unsigned>(event);
  return mask;
}

void test_schedules() {
  for (const auto source : {0u, 1u}) {
    for (const auto target : {0u, 1u, 3u}) {
      for (const auto retained : {0u, 1u}) {
        Run run{{}, source, target, retained};
        std::array<std::uint64_t, 2> receipt{99, 98};
        require(generativeqc_progressive_hf_run_v1(callback, &run, receipt.data(), 2) == 0,
                "valid schedule failed");
        std::vector<Event> expected{Event::prepare_source, Event::execute_source,
                                    Event::prepare_target};
        if (source) expected.push_back(Event::project);
        expected.push_back(Event::execute_target);
        if (target == 3) expected.push_back(Event::retain_target);
        expected.push_back(Event::close_target);
        expected.push_back(Event::close_source);
        if (target == 3 && retained) expected.push_back(Event::audit_target);
        require(run.events == expected, "source replaced target or audit preceded cleanup");
        std::uint64_t mask{};
        for (const auto event : expected) mask |= std::uint64_t{1} << static_cast<unsigned>(event);
        require(receipt[0] == mask, "completed-operation receipt is inconsistent");
      }
    }
  }
}

void test_v2_receipts_match_v1_schedule() {
  for (const auto source : {0u, 1u}) {
    for (const auto target : {0u, 1u, 3u}) {
      for (const auto retained : {0u, 1u}) {
        Run v1{{}, source, target, retained};
        AdoptedRun v2;
        v2.source = source;
        v2.target = target;
        v2.retained = retained;
        std::array<std::uint64_t, 2> receipt_v1{};
        std::array<std::uint64_t, 2> receipt_v2{};
        const auto status_v1 =
            generativeqc_progressive_hf_run_v1(callback, &v1, receipt_v1.data(), 2);
        const auto status_v2 = generativeqc::scf::run_progressive_hf_v2(
            callback_v2, &v2, receipt_v2.data(), deleters(v2));
        require(status_v1 == status_v2, "v1/v2 success statuses diverged");
        require(v1.events == v2.events, "v1/v2 event schedules diverged");
        require(receipt_v1 == receipt_v2, "v1/v2 success receipts diverged");
      }
    }
  }
}

void test_failure_cleanup() {
  for (int failure = 0; failure != 9; ++failure) {
    for (const auto malformed : {false, true}) {
      Run run;
      if (malformed)
        run.malformed = failure;
      else
        run.failure = failure;
      std::array<std::uint64_t, 2> receipt{};
      const auto status = generativeqc_progressive_hf_run_v1(callback, &run, receipt.data(), 2);
      require(status != 0, "failed callback was silently accepted");
      require(contains(run, Event::close_source) == (failure != 0 || malformed),
              "source lifetime was lost");
      require(contains(run, Event::close_target) == (failure > 2 || (failure == 2 && malformed)),
              "target lifetime was lost");
      require(!contains(run, Event::audit_target) || failure == 8,
              "failure admitted a physical audit");
      if (contains(run, Event::close_target))
        require(run.events.back() == Event::close_source || failure == 8,
                "cleanup did not close source last");
    }
  }
  Run run;
  run.target = 2;
  std::array<std::uint64_t, 2> receipt{};
  require(generativeqc_progressive_hf_run_v1(callback, &run, receipt.data(), 2) != 0 &&
              !contains(run, Event::retain_target) && contains(run, Event::close_source),
          "convergence without target success was admitted");
}

void test_transactional_arguments_and_recovery() {
  Run run;
  std::array<std::uint64_t, 2> receipt{91, 92};
  require(generativeqc_progressive_hf_run_v1(nullptr, &run, receipt.data(), 2) != 0 &&
              receipt == std::array<std::uint64_t, 2>{91, 92},
          "null callback changed publication");
  require(generativeqc_progressive_hf_run_v1(callback, &run, receipt.data(), 1) != 0 &&
              receipt == std::array<std::uint64_t, 2>{91, 92} && run.events.empty(),
          "invalid count executed work or changed publication");
  require(generativeqc_progressive_hf_run_v1(callback, &run, nullptr, 2) != 0 && run.events.empty(),
          "null receipt executed work");
  for (int round = 0; round != 1000; ++round) {
    run = Run{};
    run.failure = 4;
    require(generativeqc_progressive_hf_run_v1(callback, &run, receipt.data(), 2) != 0,
            "injected failure succeeded");
    run = Run{};
    require(generativeqc_progressive_hf_run_v1(callback, &run, receipt.data(), 2) == 0 &&
                run.events.back() == Event::audit_target,
            "prior failure contaminated a fresh controller");
  }
}

void test_adopted_handles_close_after_python_owner_callbacks() {
  AdoptedRun run;
  std::array<std::uint64_t, 2> receipt{};
  require(generativeqc::scf::run_progressive_hf_v2(callback_v2, &run, receipt.data(),
                                                   deleters(run)) == 0,
          "adopted schedule failed");
  require(run.cleanup_order_valid, "native handles did not close in reverse owner order");
  require(run.destroyed == std::vector<std::string>{"target_batch", "target_context",
                                                    "source_batch", "source_context"},
          "transferred handles were not destroyed exactly once");
  require(run.events.back() == Event::audit_target,
          "physical audit preceded destruction of transferred owners");
}

void test_failed_prepare_rolls_back_transferred_target_and_source() {
  AdoptedRun run;
  run.failure = static_cast<int>(Event::prepare_target);
  std::array<std::uint64_t, 2> receipt{};
  const auto status =
      generativeqc::scf::run_progressive_hf_v2(callback_v2, &run, receipt.data(), deleters(run));
  require(status == GENERATIVEQC_STATUS_INTERNAL_ERROR,
          "injected target preparation failure was accepted");
  require(run.cleanup_order_valid, "failed preparation skipped reverse cleanup");
  require(run.events == std::vector<Event>{Event::prepare_source, Event::execute_source,
                                           Event::prepare_target, Event::close_target,
                                           Event::close_source},
          "failed adopted preparation did not close acquired stages");
  require(run.destroyed == std::vector<std::string>{"target_batch", "target_context",
                                                    "source_batch", "source_context"},
          "failed preparation leaked or double-destroyed a transferred handle");
  require(receipt[0] == event_mask(run.events) && receipt[1] == 1,
          "failed transferred preparation receipt lost stage ownership or source status");
}

void test_failed_execution_rolls_back_each_adopted_handle_once() {
  AdoptedRun run;
  run.failure = static_cast<int>(Event::execute_target);
  std::array<std::uint64_t, 2> receipt{};
  const auto status =
      generativeqc::scf::run_progressive_hf_v2(callback_v2, &run, receipt.data(), deleters(run));
  require(status == GENERATIVEQC_STATUS_INTERNAL_ERROR,
          "injected target execution failure was accepted");
  require(run.cleanup_order_valid, "failed execution skipped reverse cleanup");
  require(run.destroyed == std::vector<std::string>{"target_batch", "target_context",
                                                    "source_batch", "source_context"},
          "failed execution leaked or double-destroyed an adopted handle");
  require(std::find(run.events.begin(), run.events.end(), Event::audit_target) == run.events.end(),
          "failed execution scheduled a physical audit");
  require(receipt[0] == (event_mask(run.events) &
                         ~(std::uint64_t{1} << static_cast<unsigned>(Event::execute_target))) &&
              receipt[1] == 1,
          "failed execution receipt lost callback completion or source status");
}

void test_shared_context_is_destroyed_once_after_both_batches() {
  AdoptedRun run;
  run.failure = static_cast<int>(Event::execute_target);
  run.share_context = true;

  std::array<std::uint64_t, 2> receipt{};
  require(generativeqc::scf::run_progressive_hf_v2(callback_v2, &run, receipt.data(),
                                                   deleters(run)) != 0,
          "injected failure with aliased context was accepted");
  require(
      run.destroyed == std::vector<std::string>{"target_batch", "source_batch", "source_context"},
      "aliased context was not retained until both batches closed exactly once");
}

void test_execute_v1_end_to_end_and_transactional_guards() {
  generativeqc_context_descriptor ctx_desc{};
  ctx_desc.struct_size = sizeof(ctx_desc);
  ctx_desc.abi_version = GENERATIVEQC_ABI_VERSION;
  ctx_desc.backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
  generativeqc::Context meta_context(ctx_desc);

  std::array<generativeqc_atom, 2> atoms{{{1, 0.0, 0.0, -0.7}, {1, 0.1, 0.0, 0.7}}};
  const std::array<double, 6> coords{0.0, 0.0, -0.7, 0.1, 0.0, 0.7};

  auto make_system = [&](const char* basis, int charge, int mult) {
    generativeqc_system_descriptor desc{};
    desc.struct_size = sizeof(desc);
    desc.abi_version = GENERATIVEQC_ABI_VERSION;
    desc.atoms = atoms.data();
    desc.atom_count = atoms.size();
    desc.charge = charge;
    desc.multiplicity = mult;
    desc.basis_representation = GENERATIVEQC_BASIS_CARTESIAN;
    generativeqc_system* raw = nullptr;
    require(generativeqc_system_create_bundled(meta_context.get(), &desc, basis, nullptr, &raw) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "bundled system creation failed");
    return std::unique_ptr<generativeqc_system, decltype(&generativeqc_system_destroy)>(
        raw, generativeqc_system_destroy);
  };

  auto make_method = [](generativeqc_method method, bool fitted, int max_iter, double etol,
                        double dtol) {
    generativeqc_method_descriptor desc{};
    desc.struct_size = sizeof(desc);
    desc.abi_version = GENERATIVEQC_ABI_VERSION;
    desc.method = method;
    desc.max_iterations = max_iter;
    desc.energy_tolerance = etol;
    desc.density_tolerance = dtol;
    desc.diis_history = 8;
    desc.screening_tolerance = 1e-14;
    desc.density_fitting_mode =
        fitted ? GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE : GENERATIVEQC_DENSITY_FITTING_NONE;
    desc.density_fitting_relative_threshold = 1e-10;
    desc.precision_mode = GENERATIVEQC_PRECISION_FP64;
    return desc;
  };

  // 1. Transactional invalid-argument / ABI checks must leave output untouched.
  {
    generativeqc_progressive_hf_result_v1 out{};
    out.struct_size = sizeof(out);
    out.abi_version = GENERATIVEQC_ABI_VERSION;
    out.projection_status = 77u;
    std::array<unsigned char, sizeof(out)> before{};
    std::memcpy(before.data(), &out, sizeof(out));
    require(generativeqc_progressive_hf_execute_v1(nullptr, &out) ==
                GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "null request was accepted");
    require(std::memcmp(before.data(), &out, sizeof(out)) == 0, "null request mutated output");

    generativeqc_progressive_hf_request_v1 bad_abi{};
    bad_abi.struct_size = sizeof(bad_abi);
    bad_abi.abi_version = GENERATIVEQC_ABI_VERSION + 1u;
    require(
        generativeqc_progressive_hf_execute_v1(&bad_abi, &out) == GENERATIVEQC_STATUS_ABI_MISMATCH,
        "ABI mismatch was accepted");
    require(std::memcmp(before.data(), &out, sizeof(out)) == 0, "ABI mismatch mutated output");
  }

  // 2. Direct & DF, RHF & UHF full native pipeline including projection and physical audit.
  for (const auto method : {GENERATIVEQC_METHOD_RHF, GENERATIVEQC_METHOD_UHF}) {
    const int charge = method == GENERATIVEQC_METHOD_UHF ? 1 : 0;
    const int mult = method == GENERATIVEQC_METHOD_UHF ? 2 : 1;
    const std::size_t spins = method == GENERATIVEQC_METHOD_UHF ? 2u : 1u;
    auto source_sys = make_system("sto-3g", charge, mult);
    auto target_sys = make_system("def2-svp", charge, mult);
    // H2 def2-svp Cartesian has 10 AOs (2*(2s + 1p)).
    const std::size_t nao = 10u;

    for (const bool fitted : {false, true}) {
      auto source_method = make_method(method, false, 20, 1e-7, 1e-6);
      auto target_method = make_method(method, fitted, 100, 1e-12, 1e-10);
      generativeqc_hf_fleet_projection_controls_v1 proj_ctrl{
          sizeof(proj_ctrl), GENERATIVEQC_ABI_VERSION, 0u, 0u, 1024u, 256u << 20, 1e-10, 1e-8, 1.0};
      generativeqc_hf_physical_audit_controls_v1 audit_ctrl{
          sizeof(audit_ctrl),
          GENERATIVEQC_ABI_VERSION,
          method == GENERATIVEQC_METHOD_UHF ? 1u : 0u,
          fitted ? 1u : 0u,
          8u,
          0u,
          256u << 20,
          1e-14,
          1e-10};

      std::vector<double> forces(6, -99.0);
      std::vector<double> density(spins * nao * nao, -99.0);
      std::vector<double> overlap(nao * nao, -99.0);

      generativeqc_progressive_hf_request_v1 req{};
      req.struct_size = sizeof(req);
      req.abi_version = GENERATIVEQC_ABI_VERSION;
      req.flags = GENERATIVEQC_PROGRESSIVE_HF_COMPUTE_TARGET_FORCES |
                  GENERATIVEQC_PROGRESSIVE_HF_RUN_PHYSICAL_AUDIT;
      req.source_context = &ctx_desc;
      req.source_system = source_sys.get();
      req.source_method = &source_method;
      req.target_context = &ctx_desc;
      req.target_system = target_sys.get();
      req.target_method = &target_method;
      req.target_coordinates = coords.data();
      req.target_coordinate_count = coords.size();
      req.projection_controls = &proj_ctrl;
      req.audit_controls = &audit_ctrl;
      req.target_forces = forces.data();
      req.target_force_capacity = forces.size();
      req.target_density = density.data();
      req.target_density_capacity = density.size();
      req.audit_overlap = overlap.data();
      req.audit_overlap_capacity = overlap.size();

      generativeqc_progressive_hf_result_v1 result{};
      result.struct_size = sizeof(result);
      result.abi_version = GENERATIVEQC_ABI_VERSION;
      require(generativeqc_progressive_hf_execute_v1(&req, &result) == GENERATIVEQC_STATUS_SUCCESS,
              "native progressive HF execute_v1 failed");
      require(result.source.status == GENERATIVEQC_STATUS_SUCCESS && result.source.converged == 1u,
              "source stage did not converge");
      require(result.projection_status == GENERATIVEQC_PROGRESSIVE_PROJECTION_ACCEPTED &&
                  result.projection_item.accepted == 1u,
              "native projection was not accepted");
      require(result.target.status == GENERATIVEQC_STATUS_SUCCESS && result.target.converged == 1u,
              "target stage did not converge");
      require(result.target.warm_start_used == 1u && result.target.warm_start_fallback == 0u,
              "target did not use projected warm start");
      require(result.target_density_retained == 1u && result.target_ao_count == nao &&
                  result.target_spin_count == spins,
              "target density was not retained");
      require(result.audit_status == GENERATIVEQC_PROGRESSIVE_AUDIT_SUCCEEDED &&
                  result.audit_fock_builds == 1u && result.audit_maximum_commutator < 1e-10 &&
                  result.audit_energy_difference < 1e-10,
              "native physical audit failed");
      require(result.receipt[0] == ((std::uint64_t{1} << 9u) - 1u) && result.receipt[1] == 15u,
              "unexpected complete native progressive receipt");
      require(std::all_of(forces.begin(), forces.end(), [](double v) { return std::isfinite(v); }),
              "nonfinite target forces");
    }
  }

  // 3. Failed source falls back cold; verification budget exhaustion refuses before Fock rebuild.
  {
    auto source_sys = make_system("sto-3g", 0, 1);
    auto target_sys = make_system("def2-svp", 0, 1);
    auto source_method = make_method(GENERATIVEQC_METHOD_RHF, false, 1, 1e-12, 1e-12);
    auto target_method = make_method(GENERATIVEQC_METHOD_RHF, false, 100, 1e-12, 1e-10);
    generativeqc_hf_fleet_projection_controls_v1 proj_ctrl{
        sizeof(proj_ctrl), GENERATIVEQC_ABI_VERSION, 0u, 0u, 1024u, 256u << 20, 1e-10, 1e-8, 1.0};
    generativeqc_hf_physical_audit_controls_v1 audit_ctrl{
        sizeof(audit_ctrl), GENERATIVEQC_ABI_VERSION, 0u, 0u, 8u, 0u, 1u, 1e-14, 1e-10};

    std::vector<double> density(100, 0.0);
    std::vector<double> overlap(100, -77.0);
    generativeqc_progressive_hf_request_v1 req{};
    req.struct_size = sizeof(req);
    req.abi_version = GENERATIVEQC_ABI_VERSION;
    req.flags = GENERATIVEQC_PROGRESSIVE_HF_RUN_PHYSICAL_AUDIT;
    req.source_context = &ctx_desc;
    req.source_system = source_sys.get();
    req.source_method = &source_method;
    req.target_context = &ctx_desc;
    req.target_system = target_sys.get();
    req.target_method = &target_method;
    req.projection_controls = &proj_ctrl;
    req.audit_controls = &audit_ctrl;
    req.target_density = density.data();
    req.target_density_capacity = density.size();
    req.audit_overlap = overlap.data();
    req.audit_overlap_capacity = overlap.size();

    generativeqc_progressive_hf_result_v1 result{};
    result.struct_size = sizeof(result);
    result.abi_version = GENERATIVEQC_ABI_VERSION;
    require(generativeqc_progressive_hf_execute_v1(&req, &result) == GENERATIVEQC_STATUS_SUCCESS,
            "failed-source progressive execute_v1 failed");
    require(result.source.status != GENERATIVEQC_STATUS_SUCCESS,
            "1-iteration source unexpectedly converged");
    require(result.projection_status == GENERATIVEQC_PROGRESSIVE_PROJECTION_SKIPPED_FAILED_SOURCE,
            "failed source did not skip projection");
    require(result.target.status == GENERATIVEQC_STATUS_SUCCESS && result.target.converged == 1u &&
                result.target.warm_start_used == 0u,
            "target did not converge cold after failed source");
    require(result.audit_status == GENERATIVEQC_PROGRESSIVE_AUDIT_BUDGET_EXHAUSTED,
            "1-byte verification cap did not report budget exhaustion");
    require(std::all_of(overlap.begin(), overlap.end(), [](double v) { return v == -77.0; }),
            "exhausted audit modified overlap buffer");
  }
}

void test_adaptive_helpers_unit() {
  namespace adaptive = generativeqc::scf::adaptive;
  adaptive::Controls ctrl{};
  require(adaptive::valid_controls(ctrl), "default adaptive controls were rejected");

  {
    auto bad = ctrl;
    bad.enter_ratio = 1.0;
    require(!adaptive::valid_controls(bad), "enter_ratio == 1.0 was accepted");
    bad = ctrl;
    bad.release_ratio = 1.0;
    require(!adaptive::valid_controls(bad), "release_ratio == 1.0 was accepted");
    bad = ctrl;
    bad.maximum_overlap_condition = 1.0;
    require(!adaptive::valid_controls(bad), "maximum_overlap_condition == 1.0 was accepted");
    bad = ctrl;
    bad.reserved_target_iterations = bad.maximum_total_iterations + 1u;
    require(!adaptive::valid_controls(bad), "reserved > total iterations was accepted");
  }

  // Hysteresis enter/release semantics matching RefinementGuard.
  const auto inactive_below = adaptive::evaluate_hysteresis(1.1, false, ctrl);
  require(!inactive_below.promote && !inactive_below.next_active,
          "inactive hysteresis promoted below enter_ratio");
  const auto inactive_above = adaptive::evaluate_hysteresis(1.3, false, ctrl);
  require(inactive_above.promote && inactive_above.next_active,
          "inactive hysteresis did not promote above enter_ratio");
  const auto active_band = adaptive::evaluate_hysteresis(0.95, true, ctrl);
  require(active_band.promote && active_band.next_active,
          "active hysteresis released inside hysteresis band");
  const auto active_below = adaptive::evaluate_hysteresis(0.8, true, ctrl);
  require(!active_below.promote && !active_below.next_active,
          "active hysteresis did not release at release_ratio");

  // Estimator conditioning check.
  adaptive::SourceEvidence ev{};
  ev.error_present = true;
  ev.evidence_observed = false;
  ev.condition_present = false;
  require(!adaptive::check_estimator_conditioning(ev, ctrl).usable,
          "estimated evidence without condition was accepted");
  ev.condition_present = true;
  ev.estimator_condition = 10.1;
  require(!adaptive::check_estimator_conditioning(ev, ctrl).usable,
          "over-limit estimator condition was accepted");
  ev.estimator_condition = 10.0;
  require(adaptive::check_estimator_conditioning(ev, ctrl).usable,
          "within-limit estimator condition was rejected");
  ev.evidence_observed = true;
  ev.condition_present = false;
  require(adaptive::check_estimator_conditioning(ev, ctrl).usable,
          "observed evidence unnecessarily required condition estimate");

  // Budget check with reserved target headroom and cost budget.
  adaptive::BudgetUsage usage{};
  usage.iterations = 15;
  usage.fock_builds = 17;
  ctrl.maximum_total_iterations = 40;
  ctrl.reserved_target_iterations = 10;
  require(adaptive::check_source_budget(usage, 15, ev, ctrl, true).admitted,
          "exact iteration budget boundary was rejected");
  require(!adaptive::check_source_budget(usage, 16, ev, ctrl, true).admitted,
          "over-budget iteration request was accepted");
  ctrl.fock_budget_present = true;
  ctrl.maximum_total_fock_builds = 28;
  require(!adaptive::check_source_budget(usage, 10, ev, ctrl, true).admitted,
          "over-budget Fock request was accepted");
  ctrl.maximum_total_fock_builds = 29;
  require(adaptive::check_source_budget(usage, 10, ev, ctrl, true).admitted,
          "within-budget Fock request was rejected");
}

void test_execute_adaptive_v1_end_to_end() {
  generativeqc_context_descriptor ctx_desc{};
  ctx_desc.struct_size = sizeof(ctx_desc);
  ctx_desc.abi_version = GENERATIVEQC_ABI_VERSION;
  ctx_desc.backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
  generativeqc::Context meta_context(ctx_desc);

  const std::array<generativeqc_atom, 2> h2_atoms{{{1, 0.0, 0.0, -0.7}, {1, 0.1, 0.0, 0.7}}};
  const std::array<double, 6> h2_coords{0.0, 0.0, -0.7, 0.1, 0.0, 0.7};
  const std::array<generativeqc_atom, 3> h2o_atoms{
      {{8, 0.0, 0.0, 0.0}, {1, 0.0, 1.43, 1.11}, {1, 0.0, -1.43, 1.11}}};
  const std::array<double, 9> h2o_coords{0.0, 0.0, 0.0, 0.0, 1.43, 1.11, 0.0, -1.43, 1.11};

  auto make_system = [&](const generativeqc_atom* atoms, std::size_t count, const char* basis,
                         int charge, int mult) {
    generativeqc_system_descriptor desc{};
    desc.struct_size = sizeof(desc);
    desc.abi_version = GENERATIVEQC_ABI_VERSION;
    desc.atoms = atoms;
    desc.atom_count = static_cast<std::uint32_t>(count);
    desc.charge = charge;
    desc.multiplicity = mult;
    desc.basis_representation = GENERATIVEQC_BASIS_CARTESIAN;
    generativeqc_system* raw = nullptr;
    require(generativeqc_system_create_bundled(meta_context.get(), &desc, basis, nullptr, &raw) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "bundled system creation failed");
    return std::unique_ptr<generativeqc_system, decltype(&generativeqc_system_destroy)>(
        raw, generativeqc_system_destroy);
  };

  auto make_method = [](generativeqc_method method, bool fitted, int max_iter, double etol,
                        double dtol) {
    generativeqc_method_descriptor desc{};
    desc.struct_size = sizeof(desc);
    desc.abi_version = GENERATIVEQC_ABI_VERSION;
    desc.method = method;
    desc.max_iterations = max_iter;
    desc.energy_tolerance = etol;
    desc.density_tolerance = dtol;
    desc.diis_history = 8;
    desc.screening_tolerance = 1e-14;
    desc.density_fitting_mode =
        fitted ? GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE : GENERATIVEQC_DENSITY_FITTING_NONE;
    desc.density_fitting_relative_threshold = 1e-10;
    desc.precision_mode = GENERATIVEQC_PRECISION_FP64;
    return desc;
  };

  auto default_controls = []() {
    generativeqc_progressive_hf_adaptive_controls_v1 c{};
    c.struct_size = sizeof(c);
    c.abi_version = GENERATIVEQC_ABI_VERSION;
    c.minimum_target_ao = 16u;
    c.maximum_total_iterations = 200u;
    c.reserved_target_iterations = 10u;
    c.maximum_source_cost_fraction = 0.35;
    c.maximum_overlap_condition = 1.0e6;
    c.maximum_condition_estimate = 10.0;
    c.enter_ratio = 1.2;
    c.release_ratio = 0.8;
    c.promotion_residual_target = 0.08;
    return c;
  };

  // 1. Transactional validation: invalid args & ABI mismatch must not modify output.
  {
    generativeqc_progressive_hf_adaptive_result_v1 out{};
    out.struct_size = sizeof(out);
    out.abi_version = GENERATIVEQC_ABI_VERSION;
    out.decision = 99u;
    std::array<unsigned char, sizeof(out)> before{};
    std::memcpy(before.data(), &out, sizeof(out));
    require(generativeqc_progressive_hf_execute_adaptive_v1(nullptr, &out) ==
                GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "null adaptive request was accepted");
    require(std::memcmp(before.data(), &out, sizeof(out)) == 0,
            "null adaptive request mutated output");

    generativeqc_progressive_hf_adaptive_request_v1 bad_count{};
    bad_count.struct_size = sizeof(bad_count);
    bad_count.abi_version = GENERATIVEQC_ABI_VERSION;
    bad_count.source_count = GENERATIVEQC_PROGRESSIVE_ADAPTIVE_MAX_SOURCES + 1u;
    require(generativeqc_progressive_hf_execute_adaptive_v1(&bad_count, &out) ==
                GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "excessive adaptive source_count was accepted");
    require(std::memcmp(before.data(), &out, sizeof(out)) == 0,
            "excessive source_count mutated output");
  }

  // 2. Tiny target skip (H2 def2-svp nao=10 < 16) vs single-source staging (minimum_target_ao=0).
  {
    auto src_sys = make_system(h2_atoms.data(), h2_atoms.size(), "sto-3g", 0, 1);
    auto tgt_sys = make_system(h2_atoms.data(), h2_atoms.size(), "def2-svp", 0, 1);
    auto src_method = make_method(GENERATIVEQC_METHOD_RHF, false, 20, 1e-7, 1e-6);
    auto tgt_method = make_method(GENERATIVEQC_METHOD_RHF, false, 100, 1e-12, 1e-10);
    generativeqc_hf_fleet_projection_controls_v1 proj_ctrl{
        sizeof(proj_ctrl), GENERATIVEQC_ABI_VERSION, 0u, 0u, 1024u, 256u << 20, 1e-10, 1e-8, 1.0};
    generativeqc_hf_physical_audit_controls_v1 audit_ctrl{
        sizeof(audit_ctrl), GENERATIVEQC_ABI_VERSION, 0u, 0u, 8u, 0u, 256u << 20, 1e-14, 1e-10};

    generativeqc_progressive_hf_source_spec_v1 src_spec{};
    src_spec.struct_size = sizeof(src_spec);
    src_spec.abi_version = GENERATIVEQC_ABI_VERSION;
    src_spec.context = &ctx_desc;
    src_spec.system = src_sys.get();
    src_spec.method = &src_method;

    auto ctrl = default_controls();
    std::vector<double> forces(6, 0.0), density(100, 0.0), overlap(100, 0.0);
    generativeqc_progressive_hf_adaptive_request_v1 req{};
    req.struct_size = sizeof(req);
    req.abi_version = GENERATIVEQC_ABI_VERSION;
    req.flags = GENERATIVEQC_PROGRESSIVE_HF_COMPUTE_TARGET_FORCES |
                GENERATIVEQC_PROGRESSIVE_HF_RUN_PHYSICAL_AUDIT;
    req.source_count = 1u;
    req.sources = &src_spec;
    req.adaptive_controls = &ctrl;
    req.target_context = &ctx_desc;
    req.target_system = tgt_sys.get();
    req.target_method = &tgt_method;
    req.target_coordinates = h2_coords.data();
    req.target_coordinate_count = h2_coords.size();
    req.projection_controls = &proj_ctrl;
    req.audit_controls = &audit_ctrl;
    req.target_forces = forces.data();
    req.target_force_capacity = forces.size();
    req.target_density = density.data();
    req.target_density_capacity = density.size();
    req.audit_overlap = overlap.data();
    req.audit_overlap_capacity = overlap.size();

    generativeqc_progressive_hf_adaptive_result_v1 res_tiny{};
    res_tiny.struct_size = sizeof(res_tiny);
    res_tiny.abi_version = GENERATIVEQC_ABI_VERSION;
    require(generativeqc_progressive_hf_execute_adaptive_v1(&req, &res_tiny) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "tiny-target adaptive run failed");
    require(res_tiny.decision == GENERATIVEQC_PROGRESSIVE_ADAPTIVE_TARGET_ONLY &&
                res_tiny.reason_code == GENERATIVEQC_PROGRESSIVE_REASON_TINY_TARGET &&
                res_tiny.executed_source_count == 0u && res_tiny.selected_source_index == -1 &&
                res_tiny.target.warm_start_used == 0u &&
                res_tiny.audit_status == GENERATIVEQC_PROGRESSIVE_AUDIT_SUCCEEDED &&
                res_tiny.audit_maximum_commutator < 1e-10,
            "tiny-target adaptive run did not skip cleanly to verified target-only");

    // Disable tiny-target skip -> single source runs and matches cold energy to <1e-10 Ha.
    ctrl.minimum_target_ao = 0u;
    generativeqc_progressive_hf_adaptive_result_v1 res_single{};
    res_single.struct_size = sizeof(res_single);
    res_single.abi_version = GENERATIVEQC_ABI_VERSION;
    require(generativeqc_progressive_hf_execute_adaptive_v1(&req, &res_single) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "single-source adaptive run failed");
    require(res_single.decision == GENERATIVEQC_PROGRESSIVE_ADAPTIVE_SINGLE_SOURCE &&
                res_single.executed_source_count == 1u && res_single.selected_source_index == 0 &&
                res_single.target.warm_start_used == 1u &&
                res_single.audit_status == GENERATIVEQC_PROGRESSIVE_AUDIT_SUCCEEDED &&
                std::abs(res_single.target.energy - res_tiny.target.energy) < 1e-10 &&
                res_single.total_fock_builds ==
                    res_single.sources[0].stage.fock_builds + res_single.target.fock_builds + 1u,
            "single-source adaptive run did not match verified cold target");

    // Conditioning refusal -> strict cold fallback.
    ctrl.maximum_overlap_condition = 10.0;
    generativeqc_progressive_hf_adaptive_result_v1 res_cond{};
    res_cond.struct_size = sizeof(res_cond);
    res_cond.abi_version = GENERATIVEQC_ABI_VERSION;
    require(generativeqc_progressive_hf_execute_adaptive_v1(&req, &res_cond) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "conditioning-refusal adaptive run failed");
    require(res_cond.decision == GENERATIVEQC_PROGRESSIVE_ADAPTIVE_FALLBACK_TARGET_ONLY &&
                res_cond.reason_code == GENERATIVEQC_PROGRESSIVE_REASON_OVERLAP_CONDITIONING &&
                res_cond.executed_source_count == 0u && res_cond.selected_source_index == -1 &&
                res_cond.target_overlap_condition_number > 10.0 &&
                res_cond.audit_status == GENERATIVEQC_PROGRESSIVE_AUDIT_SUCCEEDED &&
                std::abs(res_cond.target.energy - res_tiny.target.energy) < 1e-10,
            "overlap conditioning refusal did not fall back to verified target-only");

    // Runtime projection rejection (impossible maximum_residual) -> strict cold fallback.
    ctrl.maximum_overlap_condition = 1.0e6;
    proj_ctrl.maximum_residual = 1.0e-6;
    generativeqc_progressive_hf_adaptive_result_v1 res_rej{};
    res_rej.struct_size = sizeof(res_rej);
    res_rej.abi_version = GENERATIVEQC_ABI_VERSION;
    require(generativeqc_progressive_hf_execute_adaptive_v1(&req, &res_rej) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "projection-rejection adaptive run failed");
    require(res_rej.decision == GENERATIVEQC_PROGRESSIVE_ADAPTIVE_FALLBACK_TARGET_ONLY &&
                res_rej.reason_code == GENERATIVEQC_PROGRESSIVE_REASON_PROJECTION_REJECTED &&
                res_rej.executed_source_count == 1u && res_rej.selected_source_index == -1 &&
                res_rej.target.warm_start_used == 0u &&
                res_rej.audit_status == GENERATIVEQC_PROGRESSIVE_AUDIT_SUCCEEDED &&
                std::abs(res_rej.target.energy - res_tiny.target.energy) < 1e-10,
            "projection rejection did not fall back cleanly to cold target");
  }

  // 3. Multi-source hysteresis stop vs promote on H2O DF-RHF.
  {
    auto s0_sys = make_system(h2o_atoms.data(), h2o_atoms.size(), "sto-3g", 0, 1);
    auto s1_sys = make_system(h2o_atoms.data(), h2o_atoms.size(), "6-31g", 0, 1);
    auto tgt_sys = make_system(h2o_atoms.data(), h2o_atoms.size(), "def2-svp", 0, 1);
    auto s0_method = make_method(GENERATIVEQC_METHOD_RHF, true, 25, 1e-7, 1e-6);
    auto s1_method = make_method(GENERATIVEQC_METHOD_RHF, true, 30, 1e-8, 1e-7);
    auto tgt_method = make_method(GENERATIVEQC_METHOD_RHF, true, 100, 1e-12, 1e-10);
    generativeqc_hf_fleet_projection_controls_v1 proj_ctrl{
        sizeof(proj_ctrl), GENERATIVEQC_ABI_VERSION, 0u, 0u, 1024u, 256u << 20, 1e-10, 1e-8, 1.0};
    generativeqc_hf_physical_audit_controls_v1 audit_ctrl{
        sizeof(audit_ctrl), GENERATIVEQC_ABI_VERSION, 0u, 1u, 8u, 0u, 256u << 20, 1e-14, 1e-10};

    std::array<generativeqc_progressive_hf_source_spec_v1, 2> specs{};
    for (auto& spec : specs) {
      spec.struct_size = sizeof(spec);
      spec.abi_version = GENERATIVEQC_ABI_VERSION;
      spec.context = &ctx_desc;
    }
    specs[0].system = s0_sys.get();
    specs[0].method = &s0_method;
    specs[1].system = s1_sys.get();
    specs[1].method = &s1_method;

    // Put explicit error evidence inside the hysteresis band (ratio = 1.0 in (0.8, 1.2]):
    // start_active=false must STOP at source 0; start_active=true must PROMOTE to source 1!
    specs[0].flags = GENERATIVEQC_PROGRESSIVE_SOURCE_ERROR_PRESENT |
                     GENERATIVEQC_PROGRESSIVE_SOURCE_EVIDENCE_OBSERVED;
    specs[0].error_estimate = 1.0e-5;
    specs[0].error_allowance = 1.0e-5;

    auto ctrl = default_controls();
    ctrl.maximum_source_cost_fraction = 0.5;
    const std::size_t nao = 25u;
    std::vector<double> density(nao * nao, 0.0), overlap(nao * nao, 0.0);

    generativeqc_progressive_hf_adaptive_request_v1 req{};
    req.struct_size = sizeof(req);
    req.abi_version = GENERATIVEQC_ABI_VERSION;
    req.flags = GENERATIVEQC_PROGRESSIVE_HF_RUN_PHYSICAL_AUDIT;
    req.source_count = 2u;
    req.sources = specs.data();
    req.adaptive_controls = &ctrl;
    req.target_context = &ctx_desc;
    req.target_system = tgt_sys.get();
    req.target_method = &tgt_method;
    req.target_coordinates = h2o_coords.data();
    req.target_coordinate_count = h2o_coords.size();
    req.projection_controls = &proj_ctrl;
    req.audit_controls = &audit_ctrl;
    req.target_density = density.data();
    req.target_density_capacity = density.size();
    req.audit_overlap = overlap.data();
    req.audit_overlap_capacity = overlap.size();

    generativeqc_progressive_hf_adaptive_result_v1 res_stop{};
    res_stop.struct_size = sizeof(res_stop);
    res_stop.abi_version = GENERATIVEQC_ABI_VERSION;
    require(generativeqc_progressive_hf_execute_adaptive_v1(&req, &res_stop) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "hysteresis-stop adaptive run failed");
    require(res_stop.decision == GENERATIVEQC_PROGRESSIVE_ADAPTIVE_SINGLE_SOURCE &&
                res_stop.reason_code == GENERATIVEQC_PROGRESSIVE_REASON_STOPPED_WITHIN_HYSTERESIS &&
                res_stop.executed_source_count == 1u && res_stop.selected_source_index == 0 &&
                res_stop.sources[1].disposition ==
                    GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_STOPPED_EARLIER &&
                res_stop.hysteresis_active_final == 0u &&
                res_stop.audit_status == GENERATIVEQC_PROGRESSIVE_AUDIT_SUCCEEDED,
            "inactive hysteresis band did not stop at source 0");

    ctrl.flags = GENERATIVEQC_PROGRESSIVE_ADAPTIVE_START_ACTIVE;
    generativeqc_progressive_hf_adaptive_result_v1 res_promote{};
    res_promote.struct_size = sizeof(res_promote);
    res_promote.abi_version = GENERATIVEQC_ABI_VERSION;
    require(generativeqc_progressive_hf_execute_adaptive_v1(&req, &res_promote) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "hysteresis-promote adaptive run failed");
    require(res_promote.decision == GENERATIVEQC_PROGRESSIVE_ADAPTIVE_PROMOTED_SOURCE &&
                res_promote.executed_source_count == 2u && res_promote.selected_source_index == 1 &&
                res_promote.sources[0].disposition ==
                    GENERATIVEQC_PROGRESSIVE_SOURCE_EXECUTED_PROMOTED &&
                res_promote.sources[1].disposition ==
                    GENERATIVEQC_PROGRESSIVE_SOURCE_EXECUTED_SEEDED_TARGET &&
                res_promote.audit_status == GENERATIVEQC_PROGRESSIVE_AUDIT_SUCCEEDED &&
                std::abs(res_promote.target.energy - res_stop.target.energy) < 1e-10,
            "active hysteresis band did not promote through source 1 to matching target");
  }
}
}  // namespace

int main() {
  try {
    test_schedules();
    test_v2_receipts_match_v1_schedule();
    test_failure_cleanup();
    test_transactional_arguments_and_recovery();
    test_adopted_handles_close_after_python_owner_callbacks();
    test_failed_prepare_rolls_back_transferred_target_and_source();
    test_failed_execution_rolls_back_each_adopted_handle_once();
    test_shared_context_is_destroyed_once_after_both_batches();
    test_execute_v1_end_to_end_and_transactional_guards();
    test_adaptive_helpers_unit();
    test_execute_adaptive_v1_end_to_end();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
