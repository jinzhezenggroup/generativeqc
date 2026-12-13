#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "generativeqc/generativeqc.h"
#include "methods/gfn2_runtime_bridge.hpp"

extern "C" generativeqc_status generativeqc_internal_batch_get_gfn2_scc_state_v1(
    const generativeqc_batch* batch, uint32_t index, uint32_t* values, size_t count);

namespace {

using generativeqc::methods::detail::Gfn2RuntimeBackend;
using generativeqc::methods::detail::Gfn2RuntimeBatchItemRequest;
using generativeqc::methods::detail::Gfn2RuntimeBatchRequest;
using generativeqc::methods::detail::Gfn2RuntimeBridge;
using generativeqc::methods::detail::Gfn2RuntimeRequest;
using generativeqc::methods::detail::Gfn2RuntimeStatus;
using generativeqc::methods::detail::Gfn2SccStartMode;
using generativeqc::methods::detail::Gfn2SccStateDisposition;

struct SkipTest : std::runtime_error {
  using std::runtime_error::runtime_error;
};

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

struct Molecule {
  std::vector<std::int32_t> numbers;
  std::vector<double> positions;
  int charge = 0;
  unsigned multiplicity = 1u;
};

Molecule water() {
  return {{8, 1, 1}, {0.0, 0.0, 0.0, 0.0, 1.430, 1.107, 0.0, -1.430, 1.107}, 0, 1u};
}

Molecule methane() {
  return {{6, 1, 1, 1, 1},
          {0.0, 0.0, 0.0, 1.189, 1.189, 1.189, -1.189, -1.189, 1.189, -1.189, 1.189, -1.189, 1.189,
           -1.189, -1.189},
          0,
          1u};
}

Molecule ethanol() {
  return {{6, 6, 8, 1, 1, 1, 1, 1, 1},
          {
              -2.20, 0.05,  0.00,   // C1
              0.65,  0.00,  0.00,   // C2
              1.65,  2.48,  0.00,   // O
              -2.95, -1.87, 0.00,   // H
              -2.95, 1.00,  1.66,   // H
              -2.95, 1.00,  -1.66,  // H
              1.38,  -0.95, 1.66,   // H
              1.38,  -0.95, -1.66,  // H
              3.45,  2.40,  0.00,   // H(O)
          },
          0,
          1u};
}

Molecule displaced(const Molecule& base, double delta) {
  Molecule copy = base;
  for (std::size_t i = 0; i < copy.positions.size(); ++i) {
    const double sign = (i % 2u == 0u) ? 1.0 : -1.0;
    copy.positions[i] += sign * delta * (1.0 + 0.1 * static_cast<double>(i % 3u));
  }
  return copy;
}

generativeqc_system* create_xtb_system(generativeqc_context* context, const Molecule& mol) {
  std::vector<generativeqc_atom> atoms(mol.numbers.size());
  for (std::size_t i = 0; i < mol.numbers.size(); ++i) {
    atoms[i] = {mol.numbers[i], mol.positions[3 * i], mol.positions[3 * i + 1],
                mol.positions[3 * i + 2]};
  }
  generativeqc_system_descriptor desc{};
  desc.struct_size = sizeof(desc);
  desc.abi_version = GENERATIVEQC_ABI_VERSION;
  desc.atoms = atoms.data();
  desc.atom_count = static_cast<uint32_t>(atoms.size());
  desc.charge = mol.charge;
  desc.multiplicity = mol.multiplicity;
  desc.basis_representation = GENERATIVEQC_BASIS_CARTESIAN;
  generativeqc_system* system = nullptr;
  require(generativeqc_system_create(context, &desc, &system) == GENERATIVEQC_STATUS_SUCCESS &&
              system != nullptr,
          "failed to create GFN2 system");
  return system;
}

void test_bridge_ragged_and_warm_invalidation() {
  const Molecule h2o = water();
  const Molecule ch4 = methane();
  const Molecule etoh = ethanol();
  const std::vector<Molecule> mols{h2o, ch4, etoh};

  // Single-molecule FRESH reference via bridge.
  Gfn2RuntimeBridge single_bridge(Gfn2RuntimeBackend::kCpu, 0);
  std::vector<double> ref_energies(mols.size());
  std::vector<std::vector<double>> ref_forces(mols.size());
  for (std::size_t i = 0; i < mols.size(); ++i) {
    Gfn2RuntimeRequest req;
    req.atomic_numbers = mols[i].numbers;
    req.positions = mols[i].positions;
    req.charge = mols[i].charge;
    req.multiplicity = mols[i].multiplicity;
    req.compute_forces = true;
    req.scc_start_mode = Gfn2SccStartMode::kFresh;
    req.maximum_iterations = 250;
    req.mixer_history = 8;
    req.energy_tolerance = 1.0e-12;
    req.charge_tolerance = 1.0e-10;
    auto res = single_bridge.execute(req);
    if (res.status == Gfn2RuntimeStatus::kBackendUnavailable) {
      // Standalone CPU CTest environments without a local-thread LP64 BLAS
      // runtime provider cannot execute GFN2 CPU SCC; Python wheel CI covers
      // full execution with the bundled OpenBLAS provider.
      throw SkipTest("CPU GFN2 LP64 runtime backend unavailable: " + res.detail);
    }
    require(res.status == Gfn2RuntimeStatus::kSuccess && res.converged,
            "single reference failed: " + res.detail);
    require(!res.warm_scc_state_used, "single fresh must not report warm SCC reuse");
    ref_energies[i] = res.energy;
    ref_forces[i] = std::move(res.forces);
  }

  // Lane 1 + Lane 2 on ragged batch bridge.
  Gfn2RuntimeBridge batch_bridge(Gfn2RuntimeBackend::kCpu, 0);
  auto run_batch = [&](const std::vector<Molecule>& current, bool warm_start,
                       bool update_warm = true, std::int32_t max_iter = 250) {
    std::vector<Gfn2RuntimeBatchItemRequest> items(current.size());
    for (std::size_t i = 0; i < current.size(); ++i) {
      items[i] = {current[i].numbers,
                  current[i].positions,
                  current[i].charge,
                  current[i].multiplicity,
                  true,
                  warm_start,
                  update_warm};
    }
    Gfn2RuntimeBatchRequest req;
    req.items = items;
    req.compute_forces = true;
    req.maximum_iterations = max_iter;
    req.mixer_history = 8;
    req.energy_tolerance = 1.0e-12;
    req.charge_tolerance = 1.0e-10;
    return batch_bridge.execute_batch(req);
  };

  auto cold = run_batch(mols, /*warm_start=*/true);
  require(cold.status == Gfn2RuntimeStatus::kSuccess && cold.items.size() == mols.size(),
          "initial ragged batch failed");
  for (std::size_t i = 0; i < mols.size(); ++i) {
    require(cold.items[i].status == Gfn2RuntimeStatus::kSuccess && cold.items[i].converged,
            "cold ragged item did not converge");
    require(!cold.items[i].workspace_reused, "first call must not claim workspace reuse");
    require(!cold.items[i].warm_scc_state_used, "first call must not claim warm SCC reuse");
    require(cold.items[i].scc_state_disposition == Gfn2SccStateDisposition::kFreshNoPriorState,
            "first call disposition should be kFreshNoPriorState");
    require(std::abs(cold.items[i].energy - ref_energies[i]) < 1.0e-12,
            "ragged batch energy parity mismatch");
    require(cold.items[i].forces.size() == ref_forces[i].size(), "force size mismatch");
    for (std::size_t k = 0; k < ref_forces[i].size(); ++k) {
      require(std::abs(cold.items[i].forces[k] - ref_forces[i][k]) < 1.0e-10,
              "ragged batch force parity mismatch");
    }
  }

  // Displaced geometry: compare WARM vs FRESH on exact same coordinates.
  const std::vector<Molecule> moved{displaced(h2o, 0.03), displaced(ch4, 0.03),
                                    displaced(etoh, 0.03)};
  auto warm = run_batch(moved, /*warm_start=*/true);
  require(warm.status == Gfn2RuntimeStatus::kSuccess, "warm displaced batch failed");

  Gfn2RuntimeBridge fresh_bridge(Gfn2RuntimeBackend::kCpu, 0);
  std::vector<Gfn2RuntimeBatchItemRequest> fresh_items(moved.size());
  for (std::size_t i = 0; i < moved.size(); ++i) {
    fresh_items[i] = {moved[i].numbers,
                      moved[i].positions,
                      moved[i].charge,
                      moved[i].multiplicity,
                      true,
                      false,
                      false};
  }
  Gfn2RuntimeBatchRequest fresh_req;
  fresh_req.items = fresh_items;
  fresh_req.compute_forces = true;
  fresh_req.maximum_iterations = 250;
  fresh_req.mixer_history = 8;
  fresh_req.energy_tolerance = 1.0e-12;
  fresh_req.charge_tolerance = 1.0e-10;
  auto fresh = fresh_bridge.execute_batch(fresh_req);
  require(fresh.status == Gfn2RuntimeStatus::kSuccess, "fresh displaced batch failed");

  unsigned warm_total_iters = 0;
  unsigned fresh_total_iters = 0;
  for (std::size_t i = 0; i < moved.size(); ++i) {
    require(warm.items[i].status == Gfn2RuntimeStatus::kSuccess && warm.items[i].converged,
            "warm item did not converge");
    require(warm.items[i].workspace_reused, "warm call should reuse workspace");
    require(warm.items[i].warm_scc_state_used, "warm call should reuse warm SCC state");
    require(!warm.items[i].warm_scc_fallback, "warm call should not fall back");
    require(warm.items[i].scc_state_disposition == Gfn2SccStateDisposition::kWarmStateReused,
            "warm call disposition should be kWarmStateReused");
    require(std::abs(warm.items[i].energy - fresh.items[i].energy) < 1.0e-10,
            "warm vs fresh energy mismatch");
    for (std::size_t k = 0; k < fresh.items[i].forces.size(); ++k) {
      require(std::abs(warm.items[i].forces[k] - fresh.items[i].forces[k]) < 1.0e-8,
              "warm vs fresh force mismatch");
    }
    warm_total_iters += warm.items[i].iterations;
    fresh_total_iters += fresh.items[i].iterations;
  }
  require(warm_total_iters < fresh_total_iters,
          "WARM SCC should measurably reduce total SCC iterations vs FRESH");

  // Explicit FRESH request on same bridge: workspace reused, SCC state NOT reused.
  auto explicit_fresh = run_batch(moved, /*warm_start=*/false, /*update_warm=*/false);
  for (std::size_t i = 0; i < moved.size(); ++i) {
    require(explicit_fresh.items[i].workspace_reused, "explicit fresh should reuse workspace");
    require(!explicit_fresh.items[i].warm_scc_state_used,
            "explicit fresh must not reuse warm SCC state");
    require(
        explicit_fresh.items[i].scc_state_disposition == Gfn2SccStateDisposition::kFreshRequested,
        "explicit fresh disposition mismatch");
    require(explicit_fresh.items[i].iterations == fresh.items[i].iterations,
            "explicit fresh iterations must match cold fresh");
  }

  // Clear warm states: workspace still reused, SCC starts fresh with kFreshCleared.
  batch_bridge.clear_warm_states();
  auto after_clear = run_batch(moved, /*warm_start=*/true);
  for (std::size_t i = 0; i < moved.size(); ++i) {
    require(after_clear.items[i].workspace_reused, "after clear should still reuse workspace");
    require(!after_clear.items[i].warm_scc_state_used, "after clear must not reuse warm SCC state");
    require(after_clear.items[i].scc_state_disposition == Gfn2SccStateDisposition::kFreshCleared,
            "after clear disposition should be kFreshCleared");
  }

  // Topology / charge change invalidation on bridge: workspace rebuilt, SCC fresh.
  std::vector<Molecule> changed_charge = moved;
  changed_charge[0].charge = 2;
  auto after_charge = run_batch(changed_charge, /*warm_start=*/true);
  for (std::size_t i = 0; i < changed_charge.size(); ++i) {
    require(!after_charge.items[i].workspace_reused, "charge change must rebuild workspace");
    require(!after_charge.items[i].warm_scc_state_used, "charge change must invalidate warm SCC");
    require(after_charge.items[i].scc_state_disposition ==
                Gfn2SccStateDisposition::kFreshTopologyOrPolicyChanged,
            "charge change disposition should be kFreshTopologyOrPolicyChanged");
  }

  // Non-converged solve invalidates checkpoint -> next solve sees kFreshPriorSolveFailed.
  auto unconverged = run_batch(moved, /*warm_start=*/true, /*update_warm=*/true, /*max_iter=*/1);
  require(unconverged.status == Gfn2RuntimeStatus::kSuccess, "nonconverged batch returns per-item");
  require(unconverged.items[2].status == Gfn2RuntimeStatus::kNotConverged,
          "1-iteration ethanol must not converge");
  auto after_fail = run_batch(moved, /*warm_start=*/true, /*update_warm=*/true, /*max_iter=*/1);
  require(after_fail.items[2].workspace_reused, "same max_iter keeps workspace");
  require(!after_fail.items[2].warm_scc_state_used, "failed prior solve must not reuse SCC state");
  require(
      after_fail.items[2].scc_state_disposition == Gfn2SccStateDisposition::kFreshPriorSolveFailed,
      "failed prior solve disposition should be kFreshPriorSolveFailed");
}

void test_c_api_batch_lifecycle_and_isolation() {
  generativeqc_context_descriptor ctx_desc{};
  ctx_desc.struct_size = sizeof(ctx_desc);
  ctx_desc.abi_version = GENERATIVEQC_ABI_VERSION;
  ctx_desc.backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
  generativeqc_context* context = nullptr;
  require(generativeqc_context_create(&ctx_desc, &context) == GENERATIVEQC_STATUS_SUCCESS &&
              context != nullptr,
          "failed to create CPU context");

  const Molecule h2o = water();
  const Molecule ch4 = methane();
  generativeqc_system* sys0 = create_xtb_system(context, h2o);
  generativeqc_system* sys1 = create_xtb_system(context, ch4);
  const generativeqc_system* systems[2] = {sys0, sys1};

  generativeqc_method_descriptor method{};
  method.struct_size = sizeof(method);
  method.abi_version = GENERATIVEQC_ABI_VERSION;
  method.method = GENERATIVEQC_METHOD_GFN2_XTB;
  method.precision_mode = GENERATIVEQC_PRECISION_FP64;
  method.max_iterations = 250;
  method.diis_history = 8;
  method.energy_tolerance = 1.0e-12;
  method.density_tolerance = 1.0e-10;

  generativeqc_batch* batch = nullptr;
  require(generativeqc_batch_prepare(context, systems, 2, &method,
                                     GENERATIVEQC_BATCH_ENABLE_WARM_STARTS,
                                     &batch) == GENERATIVEQC_STATUS_SUCCESS &&
              batch != nullptr,
          "generativeqc_batch_prepare failed for GFN2-xTB");

  std::vector<double> f0(3 * h2o.numbers.size(), 0.0);
  std::vector<double> f1(3 * ch4.numbers.size(), 0.0);
  auto make_results = [&]() {
    std::vector<generativeqc_batch_item_result_descriptor> res(2);
    for (auto& r : res) {
      r.struct_size = sizeof(r);
      r.abi_version = GENERATIVEQC_ABI_VERSION;
    }
    res[0].forces = f0.data();
    res[0].force_count = static_cast<uint32_t>(f0.size());
    res[1].forces = f1.data();
    res[1].force_count = static_cast<uint32_t>(f1.size());
    return res;
  };

  auto res_cold = make_results();
  require(generativeqc_batch_execute(batch, nullptr, 0, res_cold.data(), 2) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "C API cold execute failed");
  require(res_cold[0].status == GENERATIVEQC_STATUS_SUCCESS && res_cold[0].warm_start_used == 0,
          "C API cold item 0 status/warm mismatch");
  require(res_cold[1].status == GENERATIVEQC_STATUS_SUCCESS && res_cold[1].warm_start_used == 0,
          "C API cold item 1 status/warm mismatch");

  // Isolate malformed coordinate item 1 while warm-starting moved item 0.
  const Molecule h2o_moved = displaced(h2o, 0.03);
  const double bad_coord[1] = {0.0};
  generativeqc_batch_input_descriptor inputs[2]{};
  inputs[0].struct_size = sizeof(inputs[0]);
  inputs[0].abi_version = GENERATIVEQC_ABI_VERSION;
  inputs[0].coordinates = h2o_moved.positions.data();
  inputs[0].coordinate_count = static_cast<uint32_t>(h2o_moved.positions.size());
  inputs[1].struct_size = sizeof(inputs[1]);
  inputs[1].abi_version = GENERATIVEQC_ABI_VERSION;
  inputs[1].coordinates = bad_coord;
  inputs[1].coordinate_count = 1;

  auto res_iso = make_results();
  require(generativeqc_batch_execute(batch, inputs, 2, res_iso.data(), 2) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "C API isolated execute failed");
  require(res_iso[0].status == GENERATIVEQC_STATUS_SUCCESS && res_iso[0].warm_start_used == 1 &&
              res_iso[0].warm_start_fallback == 0,
          "healthy neighbor should succeed with warm SCC");
  require(
      res_iso[1].status == GENERATIVEQC_STATUS_INVALID_ARGUMENT && res_iso[1].warm_start_used == 0,
      "malformed item should be isolated with INVALID_ARGUMENT");

  uint32_t diag0[4]{};
  require(generativeqc_internal_batch_get_gfn2_scc_state_v1(batch, 0, diag0, 4) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "failed to read GFN2 SCC diagnostic for item 0");
  require(diag0[0] == 1u && diag0[1] == 1u && diag0[2] == 0u && diag0[3] == 1u,
          "item 0 diagnostic should report workspace_reused=1, warm_scc=1, disposition=warm");

  // Replay with valid coords for both: item 1's valid warm checkpoint survived!
  auto res_recover = make_results();
  require(generativeqc_batch_execute(batch, nullptr, 0, res_recover.data(), 2) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "C API recovery execute failed");
  require(res_recover[0].status == GENERATIVEQC_STATUS_SUCCESS &&
              res_recover[0].warm_start_used == 1 &&
              res_recover[1].status == GENERATIVEQC_STATUS_SUCCESS &&
              res_recover[1].warm_start_used == 1,
          "both items should reuse warm SCC state after isolated malformed neighbor");

  // Clear warm starts via C API and verify workspace_reused=1, warm_scc_state_used=0.
  require(generativeqc_batch_clear_warm_starts(batch) == GENERATIVEQC_STATUS_SUCCESS,
          "clear warm starts failed");
  auto res_cleared = make_results();
  require(generativeqc_batch_execute(batch, nullptr, 0, res_cleared.data(), 2) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "post-clear execute failed");
  require(res_cleared[0].warm_start_used == 0 && res_cleared[1].warm_start_used == 0,
          "post-clear warm_start_used must be 0");
  uint32_t diag_cleared[4]{};
  require(generativeqc_internal_batch_get_gfn2_scc_state_v1(batch, 0, diag_cleared, 4) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "failed to read post-clear diagnostic");
  require(diag_cleared[0] == 1u && diag_cleared[1] == 0u && diag_cleared[2] == 0u &&
              diag_cleared[3] == 4u,
          "post-clear should report workspace_reused=1, warm_scc=0, disposition=fresh_cleared");

  // Frozen warm updates via C API.
  require(generativeqc_batch_set_warm_start_updates(batch, 0) == GENERATIVEQC_STATUS_SUCCESS,
          "set_warm_start_updates(0) failed");

  generativeqc_batch_destroy(batch);
  generativeqc_system_destroy(sys0);
  generativeqc_system_destroy(sys1);
  generativeqc_context_destroy(context);
}

}  // namespace

int main() {
  try {
    test_bridge_ragged_and_warm_invalidation();
    test_c_api_batch_lifecycle_and_isolation();
    std::cout << "GFN2 ragged batch and warm SCC native tests passed.\n";
    return 0;
  } catch (const SkipTest& skip) {
    std::cout << "SKIP: " << skip.what() << '\n';
    return 77;
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
